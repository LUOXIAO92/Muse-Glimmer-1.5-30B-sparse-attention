#!/usr/bin/env python3
"""Reproducibly generate visual benchmark and architecture charts for README.md.

Reads verified empirical metrics directly from ``results/t10_final_pareto_metrics.json``
and ``results/head_to_head_benchmarks.json`` and renders four high-DPI,
GitHub Light/Dark-compatible PNG figures into ``assets/``:
  1. ``assets/architecture_overview.png``
  2. ``assets/pareto_quality_vs_budget.png``
  3. ``assets/scaling_speed_and_vram.png``
  4. ``assets/head_to_head_benchmarks.png``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS_JSON = REPO_ROOT / "results" / "t10_final_pareto_metrics.json"
DEFAULT_H2H_JSON = REPO_ROOT / "results" / "head_to_head_benchmarks.json"
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"

# Colorblind-safe, high-contrast publication palette (opaque light canvas for GitHub Light & Dark)
FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

C_HNSAR_BF16 = "#1D4ED8"   # Deep Indigo / Royal Blue
C_HNSAR_16K = "#7C3AED"    # Rich Violet (H-NSAR @ 16,384 max budget cap)
C_HNSAR_FP4 = "#0D9488"    # Teal
C_QUEST_FP4 = "#D97706"    # Amber
C_QUEST_BF16 = "#EA580C"   # Burnt Orange
C_QUEST_FREE = "#64748B"   # Slate
C_DENSE_REF = "#059669"    # Emerald Reference
C_DENSE_BAR = "#475569"    # Dark Slate for Dense Latency/VRAM
C_LIMIT_RED = "#DC2626"    # Crimson Limit / OOM


def _configure_rc() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FIG_BG,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": FIG_BG,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "text.color": TEXT_DARK,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.85,
            "grid.alpha": 0.9,
        }
    )


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.set_axisbelow(True)


def _draw_card(
    ax: plt.Axes,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    accent: str,
    fill: str = "#FFFFFF",
    title_size: float = 10.2,
    body_size: float = 8.6,
    badge: str | None = None,
) -> None:
    # Subtle drop shadow
    shadow = mpatches.FancyBboxPatch(
        (x + 0.003, y - 0.006),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0,
        facecolor="#E2E8F0",
        zorder=1,
    )
    ax.add_patch(shadow)

    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6,
        edgecolor=accent,
        facecolor=fill,
        zorder=2,
    )
    ax.add_patch(card)

    # Top accent header bar strip
    strip_h = min(0.048, h * 0.24)
    header_bar = mpatches.FancyBboxPatch(
        (x + 0.004, y + h - strip_h + 0.002),
        w - 0.008,
        strip_h - 0.004,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=0,
        facecolor=accent,
        alpha=0.12,
        zorder=3,
    )
    ax.add_patch(header_bar)

    ax.text(
        x + 0.014,
        y + h - strip_h * 0.52,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=accent if fill == "#FFFFFF" else TEXT_DARK,
        va="center",
        ha="left",
        zorder=4,
    )

    if badge:
        ax.text(
            x + w - 0.012,
            y + h - strip_h * 0.52,
            badge,
            fontsize=7.8,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            ha="right",
            bbox={
                "boxstyle": "round,pad=0.24,rounding_size=0.15",
                "facecolor": accent,
                "edgecolor": "none",
            },
            zorder=5,
        )

    body_top = y + h - strip_h - 0.016
    body_text = "\n".join(lines)
    ax.text(
        x + 0.014,
        body_top,
        body_text,
        fontsize=body_size,
        color=TEXT_DARK,
        va="top",
        ha="left",
        linespacing=1.36,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#475569",
    lw: float = 1.9,
    rad: float = 0.0,
) -> None:
    arrow = mpatches.FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7,head_width=4.2",
        linewidth=lw,
        color=color,
        zorder=6,
    )
    ax.add_patch(arrow)


def generate_architecture_overview(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.4, 6.5), dpi=220)
    fig.patch.set_facecolor(FIG_BG)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(
        0.50,
        0.955,
        "Muse-Glimmer-1.5-30B-NVFP4  ·  Hybrid NoPE Sparse Attention Retrofit (H-NSAR)",
        fontsize=15.0,
        fontweight="bold",
        color=TEXT_DARK,
        ha="center",
        va="center",
    )
    ax.text(
        0.50,
        0.912,
        "39 Sliding-Window RoPE Layers Remain 100% Untouched  |  Only 13 Global NoPE 32Q:2KV Layers Route Sparse Paged KV in vLLM V1",
        fontsize=10.2,
        color=TEXT_MUTED,
        ha="center",
        va="center",
    )

    # Outer stage column containers
    col_specs = [
        (0.02, 0.285, "1. Frozen 52-Layer 30.5B Backbone (14.59 GiB)"),
        (0.34, 0.275, "2. vLLM V1 Paged KV & O(1) Summaries"),
        (0.65, 0.330, "3. muse_sparse Global NoPE Execution"),
    ]
    for cx, cw, clabel in col_specs:
        panel = mpatches.FancyBboxPatch(
            (cx, 0.125),
            cw,
            0.735,
            boxstyle="round,pad=0.010,rounding_size=0.020",
            linewidth=1.1,
            edgecolor=SPINE_COLOR,
            facecolor=PANEL_BG,
            zorder=0,
        )
        ax.add_patch(panel)
        ax.text(
            cx + cw / 2.0,
            0.835,
            clabel,
            fontsize=9.8,
            fontweight="bold",
            color=TEXT_DARK,
            ha="center",
            va="center",
            zorder=3,
        )

    # Column 1 Cards
    _draw_card(
        ax,
        x=0.035,
        y=0.535,
        w=0.255,
        h=0.255,
        title="39 × SWA-2048 RoPE Layers",
        badge="UNTOUCHED",
        accent=C_DENSE_REF,
        lines=[
            "• Pattern: [Local, Local, Local, Global] × 13",
            "• sliding_attention (window = 2,048, RoPE 500k)",
            "• Fixed 78.0 MiB BF16 KV at ANY context length",
            "• Runs unmodified native vLLM SWA kernel",
        ],
    )
    _draw_card(
        ax,
        x=0.035,
        y=0.160,
        w=0.255,
        h=0.330,
        title="13 × Global NoPE 32Q:2KV",
        badge="SPARSE TARGET",
        accent=C_HNSAR_BF16,
        fill="#EFF6FF",
        lines=[
            "• Layers 3, 7, 11, 15, ..., 47, 51 (rope_theta = 0)",
            "• 16:1 GQA (32 Q : 2 KV, head_dim = 128)",
            "• Parameter-free qk_norm (scale = 3.87)",
            "• Pre-o_proj sigmoid output_gate_proj",
            "• 42.9% mass > 2k tokens; KV0/KV1 Jaccard 0.51",
        ],
    )

    # Column 2 Cards
    _draw_card(
        ax,
        x=0.355,
        y=0.510,
        w=0.245,
        h=0.280,
        title="vLLM V1 Paged KV (P = 16)",
        badge="3.56× NVFP4",
        accent=C_HNSAR_FP4,
        lines=[
            "• Physical 16-token KV pages (block_size = 16)",
            "• BF16 (1,024 B/tok) or Unit-Scale NVFP4 (288 B)",
            "• Independent 2×B (16Q:1KV) per-KV-head tables",
            "• Zero duplicate dense global KV buffers",
        ],
    )
    _draw_card(
        ax,
        x=0.355,
        y=0.160,
        w=0.245,
        h=0.305,
        title="O(1) Slot-Mapped Summaries",
        badge="INCREMENTAL",
        accent=C_QUEST_FP4,
        lines=[
            "• Updated in-place on new 16-token page slots:",
            "• Post-dequant Quest (k_min, k_max) bounds",
            "• B=64 block AttnGate K_gate features (d_g = 64)",
            "• Dyadic 2^m cmp coarse summary pyramid",
        ],
    )

    # Column 3 Cards
    _draw_card(
        ax,
        x=0.665,
        y=0.640,
        w=0.300,
        h=0.150,
        title="Short-Context Fastpath",
        badge="seq_len <= B",
        accent=C_DENSE_REF,
        lines=[
            "• Zero-overhead passthrough to native vLLM FlashAttn",
            "• Guarantees 0% short-prompt latency or quality tax",
        ],
    )
    _draw_card(
        ax,
        x=0.665,
        y=0.345,
        w=0.300,
        h=0.265,
        title="H-NSAR (Default Learned Mode)",
        badge="6.29M PARAMS",
        accent=C_HNSAR_BF16,
        fill="#EFF6FF",
        title_size=9.7,
        lines=[
            "• SeerAttention-R AttnGate + XAttention B=64 prefill",
            "• gate_proj-weighted Quest P=16 sub-page vote",
            "• Retrofitted 2-branch NSA / InfLLM-v2 dyadic cmp",
            "• Convex Online-LSE Disjoint Merge (0 double-count)",
        ],
    )
    _draw_card(
        ax,
        x=0.665,
        y=0.155,
        w=0.300,
        h=0.160,
        title="Quest-Calibrated / Quest-Free (Router-Free)",
        badge=None,
        accent=C_QUEST_FP4,
        title_size=9.3,
        lines=[
            "• Gate-Weighted Quest P=16 + XAttention B=64 (832 / 0 weights)",
            "• 2.43 ms 13-layer 1M-token CUDAGraph decode",
        ],
    )

    # Connecting Arrows
    _draw_arrow(ax, (0.162, 0.530), (0.162, 0.495), color=C_DENSE_REF, lw=1.8)
    _draw_arrow(ax, (0.295, 0.365), (0.350, 0.610), color=C_HNSAR_FP4, lw=2.1, rad=0.12)
    _draw_arrow(ax, (0.295, 0.310), (0.350, 0.310), color=C_QUEST_FP4, lw=2.1)
    _draw_arrow(ax, (0.477, 0.505), (0.477, 0.470), color=C_HNSAR_FP4, lw=1.7)

    _draw_arrow(ax, (0.605, 0.660), (0.660, 0.715), color=C_DENSE_REF, lw=1.9, rad=-0.06)
    _draw_arrow(ax, (0.605, 0.575), (0.660, 0.485), color=C_HNSAR_BF16, lw=2.2, rad=0.06)
    _draw_arrow(ax, (0.605, 0.340), (0.660, 0.455), color=C_HNSAR_BF16, lw=2.2, rad=-0.08)
    _draw_arrow(ax, (0.605, 0.255), (0.660, 0.235), color=C_QUEST_FP4, lw=1.9)

    # Bottom Design Lineage Strip
    footer = mpatches.FancyBboxPatch(
        (0.02, 0.022),
        0.96,
        0.072,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.0,
        edgecolor="#CBD5E1",
        facecolor="#F1F5F9",
        zorder=1,
    )
    ax.add_patch(footer)
    ax.text(
        0.50,
        0.058,
        "H-NSAR Design Lineage  —  Reused Foundations: Quest / LServe (P=16 min/max bounds) · XAttention (B=64 antidiagonal prefill) · SeerAttention-R (AttnGate) · NSA / InfLLM-v2 (slc + cmp)\n"
        "Frozen-Backbone Adaptations: Convex Online-LSE Disjoint Partition Merge (scale_rem length stabilization, 0 double-counting) · output_gate_proj-Weighted 16:1 GQA P=16 Sub-Page Routing",
        fontsize=8.3,
        color=TEXT_MUTED,
        ha="center",
        va="center",
        linespacing=1.35,
        zorder=3,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_pareto_quality_vs_budget(metrics: dict[str, Any], out_path: Path) -> None:
    pt = metrics["pareto_table"]
    bf16 = pt["bf16_kv"]
    fp4 = pt["nvfp4_kv"]

    budgets = ["16384", "8192", "4096", "2048"]
    x = np.arange(len(budgets), dtype=float)
    x_labels = [
        "16,384\n(8× BF16 / 28× FP4)",
        "8,192 [Default]\n(16× BF16 / 57× FP4)",
        "4,096\n(32× BF16 / 114× FP4)",
        "2,048\n(64× BF16 / 228× FP4)",
    ]

    dense_kl = float(bf16["full"]["dense"]["mean_forward_kl"])
    dense_top1 = round(float(bf16["full"]["dense"]["mean_top1_agreement"]) * 100.0 + 1e-9, 2)

    hnsar_bf16_kl = [float(bf16[b]["stage3_hnsar"]["mean_forward_kl"]) for b in budgets]
    hnsar_fp4_kl = [float(fp4[b]["stage3_hnsar"]["mean_forward_kl"]) for b in budgets]
    t1_cal_fp4_kl = [float(fp4[b]["tier1_calibrated"]["mean_forward_kl"]) for b in budgets]
    t1_cal_bf16_kl = [float(bf16[b]["tier1_calibrated"]["mean_forward_kl"]) for b in budgets]
    t1_free_bf16_kl = [float(bf16[b]["tier1_training_free"]["mean_forward_kl"]) for b in budgets]

    hnsar_bf16_t1 = [float(bf16[b]["stage3_hnsar"]["mean_top1_agreement"]) * 100.0 for b in budgets]
    hnsar_fp4_t1 = [float(fp4[b]["stage3_hnsar"]["mean_top1_agreement"]) * 100.0 for b in budgets]
    t1_cal_fp4_t1 = [float(fp4[b]["tier1_calibrated"]["mean_top1_agreement"]) * 100.0 for b in budgets]
    t1_free_bf16_t1 = [float(bf16[b]["tier1_training_free"]["mean_top1_agreement"]) * 100.0 for b in budgets]

    kl_red_8k = (1.0 - hnsar_bf16_kl[1] / t1_free_bf16_kl[1]) * 100.0
    comp_4k_fp4 = float(fp4["4096"]["stage3_hnsar"]["global_kv_compression_vs_dense_bf16_at_128k"])
    comp_2k_fp4 = float(fp4["2048"]["tier1_calibrated"]["global_kv_compression_vs_dense_bf16_at_128k"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=220)
    fig.patch.set_facecolor(FIG_BG)
    _style_axis(ax1)
    _style_axis(ax2)

    fig.suptitle(
        "Quality-vs-Sparsity Pareto Frontier on Held-Out Long-Context Self-Replay Suite (16k–128k, 0 Train Overlap)",
        fontsize=13.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.965,
    )

    # ---------------- Panel A: Forward Softcapped KL ----------------
    ax1.axhline(
        dense_kl,
        color=C_DENSE_REF,
        linestyle="--",
        linewidth=1.8,
        label=f"Dense BF16 Reference ({dense_kl:.4f})",
        zorder=2,
    )
    ax1.plot(
        x,
        hnsar_bf16_kl,
        color=C_HNSAR_BF16,
        linewidth=2.6,
        marker="o",
        markersize=7.5,
        label="H-NSAR (BF16 KV)",
        zorder=5,
    )
    ax1.plot(
        x,
        hnsar_fp4_kl,
        color=C_HNSAR_FP4,
        linewidth=2.4,
        marker="s",
        markersize=7.0,
        label="H-NSAR (NVFP4 KV)",
        zorder=5,
    )
    ax1.plot(
        x,
        t1_cal_fp4_kl,
        color=C_QUEST_FP4,
        linewidth=2.2,
        marker="^",
        markersize=7.2,
        label="Quest-Calibrated (NVFP4 KV)",
        zorder=4,
    )
    ax1.plot(
        x,
        t1_cal_bf16_kl,
        color=C_QUEST_BF16,
        linewidth=1.8,
        linestyle="-.",
        marker="D",
        markersize=5.8,
        label="Quest-Calibrated (BF16 KV)",
        zorder=3,
    )
    ax1.plot(
        x,
        t1_free_bf16_kl,
        color=C_QUEST_FREE,
        linewidth=1.9,
        linestyle="--",
        marker="v",
        markersize=6.2,
        label="Quest-Free (Training-Free BF16 KV)",
        zorder=3,
    )

    ax1.set_title(
        "A. Forward Softcapped Logit KL Divergence ↓ (Lower is Better)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.0)
    ax1.set_xlabel("Active Global Token Budget per Layer (128k KV Compression)", fontsize=9.8, labelpad=8)
    ax1.set_ylabel("Forward Softcapped KL (nats) ↓", fontsize=10.0)
    ax1.set_xlim(-0.46, 3.68)
    ax1.set_ylim(0.0, 0.115)

    # Non-overlapping direct labels on Panel A
    ax1.text(-0.38, dense_kl - 0.0048, f"Dense BF16: {dense_kl:.4f}", fontsize=8.3, fontweight="bold", color=C_DENSE_REF, ha="left")
    ax1.text(-0.08, hnsar_bf16_kl[0] + 0.0008, f"{hnsar_bf16_kl[0]:.4f}", fontsize=8.4, fontweight="bold", color=C_HNSAR_BF16, ha="right", va="center")
    ax1.text(0.0, t1_free_bf16_kl[0] + 0.0042, f"{t1_free_bf16_kl[0]:.4f}", fontsize=8.1, color=C_QUEST_FREE, ha="center")
    ax1.text(1.0, t1_free_bf16_kl[1] - 0.0068, f"Quest-Free: {t1_free_bf16_kl[1]:.4f}", fontsize=8.0, color=C_QUEST_FREE, ha="center")
    ax1.text(2.0, t1_cal_bf16_kl[2] + 0.0040, f"{t1_cal_bf16_kl[2]:.4f}", fontsize=8.1, color=C_QUEST_BF16, ha="center")
    ax1.text(3.06, t1_cal_fp4_kl[3] - 0.0015, f"Quest-Calib FP4:\n{t1_cal_fp4_kl[3]:.4f}", fontsize=8.0, fontweight="bold", color=C_QUEST_FP4, ha="left", va="top")
    ax1.text(2.94, hnsar_fp4_kl[3] + 0.0038, f"H-NSAR FP4: {hnsar_fp4_kl[3]:.4f}", fontsize=8.2, fontweight="bold", color=C_HNSAR_FP4, ha="right")

    # Callout badges on Panel A
    ax1.annotate(
        f"8k Default: {hnsar_bf16_kl[1]:.4f} KL\n(-{kl_red_8k:.0f}% KL vs. Quest-Free)",
        xy=(1.0, hnsar_bf16_kl[1]),
        xytext=(0.88, 0.0038),
        fontsize=8.4,
        fontweight="bold",
        color=C_HNSAR_BF16,
        ha="left",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.18",
            "facecolor": "#EFF6FF",
            "edgecolor": C_HNSAR_BF16,
            "linewidth": 1.2,
        },
        arrowprops={"arrowstyle": "->", "color": C_HNSAR_BF16, "lw": 1.4, "connectionstyle": "arc3,rad=-0.12"},
        zorder=7,
    )
    ax1.annotate(
        f"4k NVFP4: {hnsar_fp4_kl[2]:.4f} KL\n@ {comp_4k_fp4:.0f}× Global KV Compression",
        xy=(2.0, hnsar_fp4_kl[2]),
        xytext=(1.78, 0.0285),
        fontsize=8.4,
        fontweight="bold",
        color=C_HNSAR_FP4,
        ha="left",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.18",
            "facecolor": "#F0FDFA",
            "edgecolor": C_HNSAR_FP4,
            "linewidth": 1.2,
        },
        arrowprops={"arrowstyle": "->", "color": C_HNSAR_FP4, "lw": 1.4, "connectionstyle": "arc3,rad=0.12"},
        zorder=7,
    )

    ax1.legend(
        loc="upper left",
        fontsize=8.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        framealpha=0.96,
    )

    # ---------------- Panel B: Next-Token Top-1 Agreement ----------------
    ax2.axhline(
        dense_top1,
        color=C_DENSE_REF,
        linestyle="--",
        linewidth=1.8,
        label=f"Dense BF16 Reference ({dense_top1:.2f}%)",
        zorder=2,
    )
    ax2.plot(
        x,
        hnsar_bf16_t1,
        color=C_HNSAR_BF16,
        linewidth=2.6,
        marker="o",
        markersize=7.5,
        label="H-NSAR (BF16 KV)",
        zorder=5,
    )
    ax2.plot(
        x,
        hnsar_fp4_t1,
        color=C_HNSAR_FP4,
        linewidth=2.4,
        marker="s",
        markersize=7.0,
        label="H-NSAR (NVFP4 KV)",
        zorder=5,
    )
    ax2.plot(
        x,
        t1_cal_fp4_t1,
        color=C_QUEST_FP4,
        linewidth=2.2,
        marker="^",
        markersize=7.2,
        label="Quest-Calibrated (NVFP4 KV)",
        zorder=4,
    )
    ax2.plot(
        x,
        t1_free_bf16_t1,
        color=C_QUEST_FREE,
        linewidth=1.9,
        linestyle="--",
        marker="v",
        markersize=6.2,
        label="Quest-Free (Training-Free BF16 KV)",
        zorder=3,
    )

    ax2.set_title(
        "B. Next-Token Top-1 Agreement (%) ↑ & Exact Multi-Needle Recall",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.0)
    ax2.set_xlabel("Active Global Token Budget per Layer (128k KV Compression)", fontsize=9.8, labelpad=8)
    ax2.set_ylabel("Next-Token Top-1 Agreement with Dense (%) ↑", fontsize=10.0)
    ax2.set_xlim(-0.46, 3.72)
    ax2.set_ylim(92.4, 97.75)

    # Non-overlapping direct value callouts on Panel B
    ax2.text(3.64, dense_top1 + 0.11, f"Dense: {dense_top1:.2f}%", fontsize=8.3, fontweight="bold", color=C_DENSE_REF, ha="right")
    ax2.text(-0.06, hnsar_bf16_t1[0] + 0.18, f"{hnsar_bf16_t1[0]:.2f}%", fontsize=8.4, fontweight="bold", color=C_HNSAR_BF16, ha="right")
    ax2.text(1.0, hnsar_fp4_t1[1] - 0.34, f"H-NSAR: {hnsar_bf16_t1[1]:.2f}%", fontsize=8.4, fontweight="bold", color=C_HNSAR_BF16, ha="center")
    ax2.text(1.0, t1_cal_fp4_t1[1] + 0.22, f"{t1_cal_fp4_t1[1]:.2f}%", fontsize=8.2, fontweight="bold", color=C_QUEST_FP4, ha="center")
    ax2.text(2.0, hnsar_bf16_t1[2] + 0.22, f"{hnsar_bf16_t1[2]:.2f}%", fontsize=8.5, fontweight="bold", color=C_HNSAR_BF16, ha="center")
    ax2.text(3.07, hnsar_bf16_t1[3] + 0.04, f"H-NSAR:\n{hnsar_bf16_t1[3]:.2f}%", fontsize=8.1, fontweight="bold", color=C_HNSAR_BF16, ha="left", va="center")

    ax2.text(-0.40, t1_free_bf16_t1[0] - 0.35, f"Quest-Free: {t1_free_bf16_t1[0]:.2f}%", fontsize=8.0, color=C_QUEST_FREE, ha="left")
    ax2.text(1.0, t1_free_bf16_t1[1] - 0.33, f"{t1_free_bf16_t1[1]:.2f}%", fontsize=8.1, color=C_QUEST_FREE, ha="center")
    ax2.text(2.0, t1_free_bf16_t1[2] - 0.33, f"{t1_free_bf16_t1[2]:.2f}%", fontsize=8.1, color=C_QUEST_FREE, ha="center")
    ax2.text(3.07, t1_cal_fp4_t1[3] + 0.05, f"Quest-Calib FP4:\n{t1_cal_fp4_t1[3]:.2f}%", fontsize=8.0, fontweight="bold", color=C_QUEST_FP4, ha="left", va="center")

    # Retrieval callout badges on Panel B
    ax2.annotate(
        "100% 8-Needle & 100% 3-Hop\nExact Retrieval @ 16k & 4k (H-NSAR)",
        xy=(2.0, hnsar_bf16_t1[2]),
        xytext=(0.72, 95.32),
        fontsize=8.4,
        fontweight="bold",
        color=C_HNSAR_BF16,
        ha="left",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.18",
            "facecolor": "#EFF6FF",
            "edgecolor": C_HNSAR_BF16,
            "linewidth": 1.2,
        },
        arrowprops={"arrowstyle": "->", "color": C_HNSAR_BF16, "lw": 1.35, "connectionstyle": "arc3,rad=-0.12"},
        zorder=7,
    )
    ax2.annotate(
        f"2k Extreme Knee (Quest-Calib FP4):\n100% 8-Needle & 3-Hop @ {comp_2k_fp4:.0f}×",
        xy=(3.0, t1_cal_fp4_t1[3]),
        xytext=(1.34, 93.02),
        fontsize=8.2,
        fontweight="bold",
        color=C_QUEST_FP4,
        ha="left",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.30,rounding_size=0.18",
            "facecolor": "#FFFBEB",
            "edgecolor": C_QUEST_FP4,
            "linewidth": 1.2,
        },
        arrowprops={"arrowstyle": "->", "color": C_QUEST_FP4, "lw": 1.35, "connectionstyle": "arc3,rad=0.15"},
        zorder=7,
    )

    ax2.legend(
        loc="lower left",
        fontsize=8.1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        framealpha=0.96,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.145, wspace=0.19)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_scaling_speed_and_vram(metrics: dict[str, Any], out_path: Path) -> None:
    sb = metrics["scaling_benchmarks"]
    sweeps = sb["e2e_52layer_scaling_32k_to_256k"]["sweeps"]
    dense_sw = sweeps["dense_bf16_kv"]
    hnsar_sw = sweeps["stage3_hnsar_nvfp4_kv_fast_attngate_prefill_4k"]
    proof_1m = sb["global_13layer_cudagraph_and_1m_kv_scaling"][
        "live_1m_13layer_nvfp4_with_30b_backbone_proof"
    ]

    horizons_pf = ["64k", "128k", "256k"]
    x_pf = np.arange(len(horizons_pf), dtype=float)

    dense_ttft_s = [float(dense_sw[h]["prefill_ttft_ms"]) / 1000.0 for h in horizons_pf]
    hnsar_ttft_s = [float(hnsar_sw[h]["prefill_ttft_ms"]) / 1000.0 for h in horizons_pf]

    dense_tail_ms = [float(dense_sw[h]["tail_4k_chunk_52layer_ms"]) for h in horizons_pf]
    hnsar_tail_ms = [float(hnsar_sw[h]["tail_4k_chunk_52layer_ms"]) for h in horizons_pf]

    # VRAM scaling 64k -> 128k -> 256k -> 1M
    vram_labels = ["64k\n(65,536)", "128k\n(131,072)", "256k\n(262,144)", "1M\n(1,048,576)"]
    x_vram = np.arange(len(vram_labels), dtype=float)

    hnsar_vram = [
        float(hnsar_sw["64k"]["resident_vram_gib"]),
        float(hnsar_sw["128k"]["resident_vram_gib"]),
        float(hnsar_sw["256k"]["resident_vram_gib"]),
        float(proof_1m["total_resident_vram_with_52layer_30b_plus_13layer_1m_nvfp4_kv_gib"]),
    ]
    peak_1m_vram = float(proof_1m["peak_allocated_vram_during_13layer_1m_decode_gib"])

    # Dense BF16 measured 64k..256k + exact linear KV projection to 1M (weights + 13.0 GiB 13L BF16 KV)
    dense_vram_measured = [
        float(dense_sw["64k"]["resident_vram_gib"]),
        float(dense_sw["128k"]["resident_vram_gib"]),
        float(dense_sw["256k"]["resident_vram_gib"]),
    ]
    # Exact linear extrapolation from 128k -> 256k (+1.625 GiB per +128k tokens -> +9.75 GiB from 256k to 1M)
    kv_per_128k_gib = dense_vram_measured[2] - dense_vram_measured[1]
    dense_vram_1m_proj = dense_vram_measured[2] + 6.0 * kv_per_128k_gib  # 28.059 GiB (~28.1 GiB)

    fig = plt.figure(figsize=(15.5, 6.6), dpi=220)
    fig.patch.set_facecolor(FIG_BG)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.05], height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.19)

    ax_ttft = fig.add_subplot(gs[0, 0])
    ax_tail = fig.add_subplot(gs[1, 0])
    ax_vram = fig.add_subplot(gs[:, 1])

    _style_axis(ax_ttft)
    _style_axis(ax_tail)
    _style_axis(ax_vram)

    fig.suptitle(
        "Long-Context Prefill Acceleration & Single-32 GB-GPU VRAM Scaling up to 1,048,576 (1M) Tokens",
        fontsize=13.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.965,
    )

    # ---------------- Panel A1 (Top-Left): 52-Layer End-to-End Prefill TTFT ----------------
    bar_w = 0.34
    b1 = ax_ttft.bar(
        x_pf - bar_w / 2,
        dense_ttft_s,
        width=bar_w,
        color=C_DENSE_BAR,
        alpha=0.88,
        label="Dense BF16",
        zorder=3,
    )
    b2 = ax_ttft.bar(
        x_pf + bar_w / 2,
        hnsar_ttft_s,
        width=bar_w,
        color=C_HNSAR_FP4,
        label="H-NSAR @ 4k (NVFP4 KV)",
        zorder=4,
    )
    ax_ttft.set_title(
        "A1. 52-Layer End-to-End Prefill TTFT (s) ↓",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
    )
    ax_ttft.set_xticks(x_pf)
    ax_ttft.set_xticklabels(["64k Tokens", "128k Tokens", "256k Tokens"], fontsize=9.2)
    ax_ttft.set_ylabel("Prefill TTFT (s) ↓", fontsize=9.5)
    ax_ttft.set_ylim(0.0, 86.0)

    for idx, (rect_d, rect_h) in enumerate(zip(b1, b2)):
        vd = dense_ttft_s[idx]
        vh = hnsar_ttft_s[idx]
        ax_ttft.text(
            rect_d.get_x() + rect_d.get_width() / 2.0,
            vd + 1.8,
            f"{vd:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_DENSE_BAR,
        )
        speedup = vd / vh
        lbl_h = f"{vh:.1f}s" if idx == 0 else f"{vh:.1f}s\n({speedup:.2f}×)"
        ax_ttft.text(
            rect_h.get_x() + rect_h.get_width() / 2.0 + (0.04 if idx > 0 else 0.0),
            vh + 1.8,
            lbl_h,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_HNSAR_FP4,
        )

    ax_ttft.legend(
        loc="upper left",
        fontsize=8.4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ---------------- Panel A2 (Bottom-Left): Tail 4k-Chunk Latency (Quadratic vs Flat O(1)) ----------------
    ax_tail.plot(
        x_pf,
        dense_tail_ms,
        color=C_DENSE_BAR,
        linewidth=2.4,
        marker="o",
        markersize=7.2,
        label="Dense BF16 (Quadratic O(N) Climb)",
        zorder=4,
    )
    ax_tail.plot(
        x_pf,
        hnsar_tail_ms,
        color=C_HNSAR_FP4,
        linewidth=2.6,
        marker="s",
        markersize=7.5,
        label="H-NSAR @ 4k (Flat O(1) Tail Chunk)",
        zorder=5,
    )
    ax_tail.fill_between(
        x_pf,
        hnsar_tail_ms,
        dense_tail_ms,
        color=C_HNSAR_FP4,
        alpha=0.10,
        zorder=2,
    )
    ax_tail.set_title(
        "A2. Tail 4k-Chunk 52-Layer Latency (ms) ↓ — Flat O(1) Scaling",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
    )
    ax_tail.set_xticks(x_pf)
    ax_tail.set_xticklabels(["64k Context", "128k Context", "256k Context"], fontsize=9.2)
    ax_tail.set_xlabel("Prefill Context Horizon", fontsize=9.6, labelpad=6)
    ax_tail.set_ylabel("Tail 4k-Chunk (ms) ↓", fontsize=9.5)
    ax_tail.set_xlim(-0.25, 2.30)
    ax_tail.set_ylim(470.0, 1940.0)

    for idx in range(len(x_pf)):
        x_off = -0.08 if idx == 1 else 0.0
        y_off = 72.0 if idx == 1 else 62.0
        ha_d = "right" if idx == 1 else "center"
        ax_tail.text(
            x_pf[idx] + x_off,
            dense_tail_ms[idx] + y_off,
            f"{dense_tail_ms[idx]:,.0f} ms",
            ha=ha_d,
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_DENSE_BAR,
        )
        ax_tail.text(
            x_pf[idx],
            hnsar_tail_ms[idx] - 78.0,
            f"{hnsar_tail_ms[idx]:,.0f} ms",
            ha="center",
            va="top",
            fontsize=8.7,
            fontweight="bold",
            color=C_HNSAR_FP4,
        )

    tail_speedup_256k = dense_tail_ms[2] / hnsar_tail_ms[2]
    ax_tail.annotate(
        f"{tail_speedup_256k:.2f}× Faster @ 256k\n(Flat ~733–778 ms O(1))",
        xy=(2.0, hnsar_tail_ms[2]),
        xytext=(1.40, 1020.0),
        fontsize=8.4,
        fontweight="bold",
        color=C_HNSAR_FP4,
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.28,rounding_size=0.18",
            "facecolor": "#F0FDFA",
            "edgecolor": C_HNSAR_FP4,
            "linewidth": 1.2,
        },
        arrowprops={"arrowstyle": "->", "color": C_HNSAR_FP4, "lw": 1.4, "connectionstyle": "arc3,rad=-0.10"},
        zorder=7,
    )
    ax_tail.legend(
        loc="upper left",
        fontsize=8.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ---------------- Panel B (Right): Single-32GB-GPU Resident VRAM Scaling (64k -> 1M) ----------------
    ax_vram.axhspan(32.0, 35.8, color="#FEE2E2", alpha=0.65, zorder=1)
    ax_vram.axhline(
        32.0,
        color=C_LIMIT_RED,
        linestyle="--",
        linewidth=2.0,
        label="32.0 GiB Single-GPU VRAM Ceiling",
        zorder=3,
    )
    ax_vram.axhline(
        14.594,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.5,
        label="Frozen 30.5B NVFP4 Weights (14.59 GiB)",
        zorder=2,
    )

    # Dense BF16 measured (64k..256k) + projected (256k..1M)
    ax_vram.plot(
        x_vram[:3],
        dense_vram_measured,
        color=C_DENSE_BAR,
        linewidth=2.3,
        marker="o",
        markersize=7.2,
        label="Dense BF16 Global KV (Measured 64k–256k)",
        zorder=4,
    )
    ax_vram.plot(
        [2.0, 3.0],
        [dense_vram_measured[2], dense_vram_1m_proj],
        color=C_LIMIT_RED,
        linewidth=2.1,
        linestyle="--",
        marker="X",
        markersize=8.0,
        label="Dense BF16 @ 1M (~28.1 GiB KV+Weights -> Workspace OOM)",
        zorder=4,
    )

    # H-NSAR / Paged NVFP4 Global KV (64k..1M live proof)
    ax_vram.plot(
        x_vram,
        hnsar_vram,
        color=C_HNSAR_BF16,
        linewidth=2.8,
        marker="s",
        markersize=7.8,
        label="H-NSAR @ 4k (Paged NVFP4 Global KV, Live up to 1M)",
        zorder=6,
    )
    ax_vram.fill_between(
        x_vram,
        14.594,
        hnsar_vram,
        color=C_HNSAR_BF16,
        alpha=0.10,
        zorder=2,
    )

    ax_vram.set_title(
        "B. Single-32 GB-GPU Resident VRAM Scaling (64k → 1M Tokens)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_vram.set_xticks(x_vram)
    ax_vram.set_xticklabels(vram_labels, fontsize=9.3)
    ax_vram.set_xlabel("Sequence Context Length (Tokens)", fontsize=9.8, labelpad=8)
    ax_vram.set_ylabel("Resident GPU Memory: 30.5B Backbone + KV (GiB) ↓", fontsize=10.0)
    ax_vram.set_xlim(-0.28, 3.38)
    ax_vram.set_ylim(13.0, 35.4)

    ax_vram.text(
        1.55,
        33.6,
        "SINGLE 32 GB GPU OOM ZONE (> 32.0 GiB)",
        fontsize=8.6,
        fontweight="bold",
        color=C_LIMIT_RED,
        ha="center",
        va="center",
    )

    # Direct labels for Dense BF16 vs H-NSAR NVFP4 (carefully offset to prevent any collision)
    for idx in range(3):
        dv = dense_vram_measured[idx]
        hv = hnsar_vram[idx]
        if dv < hv:
            ax_vram.text(x_vram[idx], dv - 0.52, f"Dense: {dv:.2f}", ha="center", va="top", fontsize=8.1, color=C_DENSE_BAR)
            ax_vram.text(x_vram[idx], hv + 0.45, f"{hv:.2f} GiB", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_HNSAR_BF16)
        else:
            ax_vram.text(x_vram[idx] - 0.10, dv + 0.52, f"Dense: {dv:.2f}", ha="right", va="bottom", fontsize=8.1, color=C_DENSE_BAR)
            ax_vram.text(x_vram[idx] + 0.06, hv - 0.58, f"{hv:.2f} GiB", ha="center", va="top", fontsize=8.4, fontweight="bold", color=C_HNSAR_BF16)

    ax_vram.text(
        2.96,
        dense_vram_1m_proj + 0.55,
        f"~{dense_vram_1m_proj:.1f} GiB\n(Weights+KV -> OOM)",
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=C_LIMIT_RED,
    )
    ax_vram.text(
        3.0,
        hnsar_vram[3] - 0.62,
        f"{hnsar_vram[3]:.2f} GiB\n(Peak {peak_1m_vram:.2f})",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=C_HNSAR_BF16,
    )

    # Callout badge at 1M tokens
    ax_vram.annotate(
        f"Live 1,048,576-Token Single-GPU Proof:\n"
        f"{hnsar_vram[3]:.2f} GiB Resident ({32.0 - hnsar_vram[3]:.1f} GiB Margin Below 32 GiB!)\n"
        f"910× (4k) – 1,820× (2k) Global KV Read Compression",
        xy=(3.0, hnsar_vram[3]),
        xytext=(0.75, 23.3),
        fontsize=8.5,
        fontweight="bold",
        color=C_HNSAR_BF16,
        ha="left",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.36,rounding_size=0.18",
            "facecolor": "#EFF6FF",
            "edgecolor": C_HNSAR_BF16,
            "linewidth": 1.25,
        },
        arrowprops={"arrowstyle": "->", "color": C_HNSAR_BF16, "lw": 1.45, "connectionstyle": "arc3,rad=0.14"},
        zorder=7,
    )

    ax_vram.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.87),
        fontsize=8.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        framealpha=0.96,
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.875, bottom=0.13)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_head_to_head_benchmarks(
    h2h_metrics: dict[str, Any], out_path: Path
) -> None:
    """Render dual-panel 11-suite head-to-head accuracy + 4-config 12-point 2k-to-256k FULL CUDAGraph speed figure (220 DPI)."""
    configs = h2h_metrics.get("configurations", {})
    hnsar_b = configs.get("hnsar_8192", {}).get("benchmarks", {})
    hnsar16_b = configs.get("hnsar_16384", {}).get("benchmarks", {})
    full_b = configs.get("full_attn_nvfp4", {}).get("benchmarks", {})
    bf16_card = h2h_metrics.get("official_bf16_model_card_reference", {})
    sweeps = h2h_metrics.get("streaming_speed_sweep", {})

    # All 11 completed benchmarks ordered across 3 clear domain groups
    bench_specs: list[tuple[str, str, str]] = [
        ("aime_2025", "AIME\n2025", "reasoning"),
        ("gpqa_diamond", "GPQA\nDiamond", "reasoning"),
        ("ifeval", "IFEval\n(Strict)", "reasoning"),
        ("ruler_16k", "RULER\n16k*", "longctx"),
        ("ruler_32k", "RULER\n32k*", "longctx"),
        ("ruler_64k", "RULER\n64k*", "longctx"),
        ("ruler_128k", "RULER\n128k*", "longctx"),
        ("mm_long_multi_image_8k", ">8k Multi-\nImg VQA*", "multimodal"),
        ("ocrbench_100", "OCR\nBench", "multimodal"),
        ("mmmu_val_150", "MMMU\n(val)", "multimodal"),
        ("mathvista_100", "Math\nVista", "multimodal"),
    ]

    x_b = np.arange(len(bench_specs), dtype=float)
    x_labels_b = [lbl for _, lbl, _ in bench_specs]
    hnsar_vals = [float(hnsar_b[bid]["mean_score_pct"]) for bid, _, _ in bench_specs]
    hnsar16_vals: list[float | None] = [
        float(hnsar16_b[bid]["mean_score_pct"]) if bid in hnsar16_b else None
        for bid, _, _ in bench_specs
    ]
    full_vals = [float(full_b[bid]["mean_score_pct"]) for bid, _, _ in bench_specs]

    fig = plt.figure(figsize=(18.6, 7.9), dpi=220)
    fig.patch.set_facecolor(FIG_BG)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.48, 1.18],
        height_ratios=[1.08, 0.92],
        hspace=0.40,
        wspace=0.145,
    )

    ax_acc = fig.add_subplot(gs[:, 0])
    ax_dec = fig.add_subplot(gs[0, 1])
    ax_pf = fig.add_subplot(gs[1, 1])

    _style_axis(ax_acc)
    _style_axis(ax_dec)
    _style_axis(ax_pf)

    fig.suptitle(
        "Muse-Glimmer-1.5-30B-NVFP4  ·  Multimodal vLLM Accuracy (11 Suites) & 2k–256k FULL CUDAGraph Streaming Speed",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.968,
    )
    fig.text(
        0.50,
        0.925,
        "Full Vision + Text Server (LANGUAGE_MODEL_ONLY=0, 1× 32 GB Blackwell GPU)  |  "
        "All 11 Benchmarks Complete (1,699 Items) + H-NSAR @ 16k Scaling (32k–128k)  |  12-Point 2k → 256k FULL CUDAGraph Sweep",
        fontsize=9.4,
        color=TEXT_MUTED,
        ha="center",
        va="center",
    )

    # ---------------- Panel A (Left): 11-Suite Head-to-Head Benchmark Accuracy ----------------
    band_specs = [
        (-0.55, 2.50, "#F1F5F9", 0.65, "Reasoning & Instruction", "#334155"),
        (2.50, 6.50, "#EFF6FF", 0.90, "Long-Context RULER (100% Sparse)", C_HNSAR_BF16),
        (6.50, 10.55, "#F0FDFA", 0.85, "Multimodal Vision (ViT-G/14)", C_HNSAR_FP4),
    ]
    for x0, x1, bcol, balpha, blbl, tcol in band_specs:
        ax_acc.axvspan(x0, x1, color=bcol, alpha=balpha, zorder=0)
        ax_acc.text(
            0.5 * (x0 + x1),
            114.2,
            blbl,
            fontsize=8.3,
            fontweight="bold",
            color=tcol,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.28,rounding_size=0.16",
                "facecolor": "#FFFFFF",
                "edgecolor": tcol,
                "linewidth": 0.95,
                "alpha": 0.94,
            },
            zorder=5,
        )
    ax_acc.axvline(2.50, color=SPINE_COLOR, linestyle="--", linewidth=1.1, zorder=1)
    ax_acc.axvline(6.50, color=SPINE_COLOR, linestyle="--", linewidth=1.1, zorder=1)

    h8_labeled = False
    h16_labeled = False
    full_labeled = False
    w2 = 0.34
    off2 = 0.185
    w3 = 0.255
    off3 = 0.27

    for idx in range(len(bench_specs)):
        hv = hnsar_vals[idx]
        h16v = hnsar16_vals[idx]
        fv = full_vals[idx]
        cx = x_b[idx]

        if h16v is not None:
            # 3-bar cluster: H-NSAR @ 8,192 | H-NSAR @ 16,384 | Full Attention NVFP4
            bx_h8 = cx - off3
            bx_h16 = cx
            bx_f = cx + off3
            ax_acc.bar(
                bx_h8,
                hv,
                width=w3,
                color=C_HNSAR_BF16,
                edgecolor="#FFFFFF",
                linewidth=0.55,
                label="H-NSAR @ 8,192 (NVFP4)" if not h8_labeled else None,
                zorder=3,
            )
            h8_labeled = True
            ax_acc.bar(
                bx_h16,
                h16v,
                width=w3,
                color=C_HNSAR_16K,
                edgecolor="#FFFFFF",
                linewidth=0.55,
                label="H-NSAR @ 16,384 (RULER 32k–128k)" if not h16_labeled else None,
                zorder=3,
            )
            h16_labeled = True
            ax_acc.bar(
                bx_f,
                fv,
                width=w3,
                color=C_DENSE_BAR,
                alpha=0.90,
                edgecolor="#FFFFFF",
                linewidth=0.55,
                label="Full Attention NVFP4" if not full_labeled else None,
                zorder=3,
            )
            full_labeled = True

            for bx, val, col in (
                (bx_h8, hv, C_HNSAR_BF16),
                (bx_h16, h16v, C_HNSAR_16K),
                (bx_f, fv, C_DENSE_BAR),
            ):
                ax_acc.text(
                    bx,
                    val + 1.35,
                    f"{val + 1e-9:.1f}%",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.0,
                    fontweight="bold",
                    color=col,
                    zorder=6,
                )
        else:
            # 2-bar pair: H-NSAR @ 8,192 | Full Attention NVFP4
            bx_h8 = cx - off2
            bx_f = cx + off2
            ax_acc.bar(
                bx_h8,
                hv,
                width=w2,
                color=C_HNSAR_BF16,
                edgecolor="#FFFFFF",
                linewidth=0.6,
                label="H-NSAR @ 8,192 (NVFP4)" if not h8_labeled else None,
                zorder=3,
            )
            h8_labeled = True
            ax_acc.bar(
                bx_f,
                fv,
                width=w2,
                color=C_DENSE_BAR,
                alpha=0.90,
                edgecolor="#FFFFFF",
                linewidth=0.6,
                label="Full Attention NVFP4" if not full_labeled else None,
                zorder=3,
            )
            full_labeled = True

            for bx, val, col in ((bx_h8, hv, C_HNSAR_BF16), (bx_f, fv, C_DENSE_BAR)):
                ax_acc.text(
                    bx,
                    val + 1.35,
                    f"{val + 1e-9:.1f}%",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.1,
                    fontweight="bold",
                    color=col,
                    zorder=6,
                )

    # Official BF16 Model Card reference marker (MMMU-Pro = 80.0% on MMMU slot, index 9)
    mmmu_pro_ref = float(bf16_card.get("mmmu_pro_pct", 80.0))
    mmmu_idx = 9
    ax_acc.scatter(
        [mmmu_idx],
        [mmmu_pro_ref],
        marker="D",
        s=66,
        color=C_DENSE_REF,
        edgecolors="#FFFFFF",
        linewidths=1.2,
        label="Official BF16 Card (MMMU-Pro)",
        zorder=8,
    )
    ax_acc.annotate(
        f"BF16 Card\nMMMU-Pro: {mmmu_pro_ref:.0f}%",
        xy=(mmmu_idx, mmmu_pro_ref),
        xytext=(8.85, 52.0),
        fontsize=7.5,
        fontweight="bold",
        color=C_DENSE_REF,
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.25,rounding_size=0.14",
            "facecolor": "#ECFDF5",
            "edgecolor": C_DENSE_REF,
            "linewidth": 1.1,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": C_DENSE_REF,
            "lw": 1.3,
            "connectionstyle": "arc3,rad=0.05",
        },
        zorder=9,
    )

    ax_acc.set_title(
        "A. Head-to-Head Benchmark Accuracy across All 11 Suites (%) ↑",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_acc.set_xticks(x_b)
    ax_acc.set_xticklabels(x_labels_b, fontsize=8.3)
    ax_acc.set_ylabel("Accuracy / Exact-Match Score (%) ↑", fontsize=9.8)
    ax_acc.set_xlim(-0.55, 10.55)
    ax_acc.set_ylim(0.0, 131.5)
    ax_acc.set_yticks([0, 20, 40, 60, 80, 100])
    ax_acc.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.8)
    ax_acc.grid(axis="x", visible=False)
    ax_acc.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        fontsize=7.9,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        framealpha=0.97,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    # Clean full-width footer note centered on figure (zero edge clipping)
    fig.text(
        0.50,
        0.019,
        "*100% sparse-active (>8,192 tokens; H-NSAR @ 16,384 adds +10.6% at 64k and +22.1% at 128k).  AIME 2025 (30%) & GPQA Diamond (17%) trigger sparse routing on >8k CoT traces.  "
        "Official NVFP4 card copies BF16 benchmarks while disclosing -1.3% avg quantization delta.",
        fontsize=7.8,
        color=TEXT_MUTED,
        ha="center",
        va="center",
    )

    # ---------------- Panel B1 (Top-Right): 12-Point 2k -> 256k FULL CUDAGraph Decode (c=1) ----------------
    horizons_12 = [
        "2k",
        "4k",
        "8k",
        "16k",
        "32k",
        "64k",
        "96k",
        "128k",
        "160k",
        "192k",
        "224k",
        "256k",
    ]
    x_h = np.arange(len(horizons_12), dtype=float)

    cfg_styles: list[tuple[str, str, str, str, str, float]] = [
        ("full_attn_nvfp4", "Full Attention NVFP4", C_DENSE_BAR, "--", "o", 2.2),
        ("quest_calibrated_2048", "Quest-Calibrated @ 2,048", C_QUEST_FP4, "-", "^", 2.5),
        ("hnsar_4096", "H-NSAR @ 4,096", C_HNSAR_FP4, "-", "s", 2.3),
        ("hnsar_8192", "H-NSAR @ 8,192 (Default)", C_HNSAR_BF16, "-", "o", 2.4),
    ]

    dec_series: dict[str, list[float]] = {}
    pf_series: dict[str, list[float]] = {}
    for cid, label, col, ls, mk, lw in cfg_styles:
        sw = sweeps.get(cid, {})
        if not all(h in sw and "c1" in sw[h] for h in horizons_12):
            continue
        dec_vals = [float(sw[h]["c1"]["mean_per_stream_decode_tok_per_s"]) for h in horizons_12]
        pf_vals = [float(sw[h]["c1"]["mean_ttft_s"]) for h in horizons_12]
        dec_series[cid] = dec_vals
        pf_series[cid] = pf_vals

        ax_dec.plot(
            x_h,
            dec_vals,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=5.4,
            label=label,
            zorder=6 if cid == "quest_calibrated_2048" else 5,
        )
        ax_pf.plot(
            x_h,
            pf_vals,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=5.2,
            label=label,
            zorder=5,
        )

    # Shade long-context sparse decode crossover zone (>= 64k):
    ax_dec.axvspan(5.0, 11.4, color="#FFFBEB", alpha=0.55, zorder=0)
    ax_dec.axvline(5.0, color="#F59E0B", linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)

    # Clean non-overlapping right-side endpoint values at 256k (x=11) on Panel B1:
    if "quest_calibrated_2048" in dec_series and "full_attn_nvfp4" in dec_series:
        q2k_256 = dec_series["quest_calibrated_2048"][-1]
        h4k_256 = dec_series.get("hnsar_4096", [0.0])[-1]
        h8k_256 = dec_series.get("hnsar_8192", [0.0])[-1]
        full_256 = dec_series["full_attn_nvfp4"][-1]
        full_2k = dec_series["full_attn_nvfp4"][0]
        pct_q2k = ((q2k_256 / full_256) - 1.0) * 100.0
        pct_h4k = ((h4k_256 / full_256) - 1.0) * 100.0
        pct_h8k = ((h8k_256 / full_256) - 1.0) * 100.0

        ax_dec.text(
            11.18,
            q2k_256 + 0.35,
            f"{q2k_256:.1f} (+{pct_q2k:.0f}%)",
            fontsize=7.6,
            fontweight="bold",
            color=C_QUEST_FP4,
            ha="left",
            va="center",
        )
        ax_dec.text(
            11.18,
            h4k_256 + 0.85,
            f"{h4k_256:.1f} (+{pct_h4k:.0f}%, 4k)",
            fontsize=7.1,
            fontweight="bold",
            color=C_HNSAR_FP4,
            ha="left",
            va="center",
        )
        ax_dec.text(
            11.18,
            h8k_256 - 0.95,
            f"{h8k_256:.1f} (+{pct_h8k:.0f}%, 8k)",
            fontsize=7.1,
            fontweight="bold",
            color=C_HNSAR_BF16,
            ha="left",
            va="center",
        )
        ax_dec.text(
            11.18,
            full_256 - 0.15,
            f"{full_256:.1f} (Full)",
            fontsize=7.2,
            fontweight="bold",
            color=C_DENSE_BAR,
            ha="left",
            va="center",
        )
        ax_dec.text(
            0.0,
            full_2k + 1.15,
            f"{full_2k:.1f}",
            fontsize=7.3,
            fontweight="bold",
            color=C_DENSE_BAR,
            ha="center",
            va="bottom",
        )

        # Callout badge highlighting batched crossover & 3.3x FULL CUDAGraph speedup:
        q_c4_96 = float(sweeps["quest_calibrated_2048"]["96k"]["c4"]["aggregate_decode_tok_per_s"])
        h4_c4_96 = float(sweeps["hnsar_4096"]["96k"]["c4"]["aggregate_decode_tok_per_s"])
        h8_c4_96 = float(sweeps["hnsar_8192"]["96k"]["c4"]["aggregate_decode_tok_per_s"])
        f_c4_96 = float(sweeps["full_attn_nvfp4"]["96k"]["c4"]["aggregate_decode_tok_per_s"])
        c4_gain = ((q_c4_96 / f_c4_96) - 1.0) * 100.0
        ax_dec.text(
            0.025,
            0.06,
            f"Fused 5-Kernel FULL CUDAGraphs: 3.3× faster than eager (~18.7 tok/s)\n"
            f"Batched 96k c=4: Quest {q_c4_96:.0f} · H-NSAR {h4_c4_96:.0f}/{h8_c4_96:.0f} vs Full {f_c4_96:.0f} tok/s (+{c4_gain:.0f}%)",
            transform=ax_dec.transAxes,
            fontsize=7.1,
            fontweight="bold",
            color=TEXT_DARK,
            ha="left",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.26,rounding_size=0.14",
                "facecolor": "#FFFFFF",
                "edgecolor": "#94A3B8",
                "linewidth": 0.95,
                "alpha": 0.95,
            },
            zorder=8,
        )

    ax_dec.set_title(
        "B1. FULL CUDAGraph Decode Speed (c=1, 2k → 256k, tok/s) ↑",
        fontsize=10.7,
        fontweight="bold",
        pad=8,
    )
    ax_dec.set_xticks(x_h)
    ax_dec.set_xticklabels(horizons_12, fontsize=7.8)
    ax_dec.set_ylabel("Decode Speed (tok/s) ↑", fontsize=9.2)
    ax_dec.set_xlim(-0.35, 13.55)
    ax_dec.set_ylim(49.0, 74.5)
    ax_dec.set_yticks([50, 55, 60, 65, 70])
    ax_dec.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 0.995),
        ncol=2,
        fontsize=7.3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
        framealpha=0.96,
        columnspacing=0.9,
        handletextpad=0.45,
    )

    # ---------------- Panel B2 (Bottom-Right): 12-Point 2k -> 256k Cold Prefill TTFT (c=1, s) ----------------
    # Shade long-context sparse prefill win zone (>= 64k, where all 3 sparse configs beat Full Attention):
    ax_pf.axvspan(5.0, 11.4, color="#ECFDF5", alpha=0.55, zorder=0)
    ax_pf.axvline(5.0, color="#10B981", linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)

    if "full_attn_nvfp4" in pf_series and "hnsar_8192" in pf_series:
        full_pf_256 = pf_series["full_attn_nvfp4"][-1]
        h4_pf_256 = pf_series.get("hnsar_4096", [0.0])[-1]
        h8_pf_256 = pf_series["hnsar_8192"][-1]
        q2_pf_256 = pf_series.get("quest_calibrated_2048", [0.0])[-1]
        sp_q2 = full_pf_256 / max(q2_pf_256, 1e-6)
        sp_h8 = full_pf_256 / max(h8_pf_256, 1e-6)
        sp_h4 = full_pf_256 / max(h4_pf_256, 1e-6)

        ax_pf.text(
            11.18,
            full_pf_256,
            f"{full_pf_256:.1f}s (Full)",
            fontsize=7.4,
            fontweight="bold",
            color=C_DENSE_BAR,
            ha="left",
            va="center",
        )
        ax_pf.text(
            11.18,
            q2_pf_256 + 6.2,
            f"{q2_pf_256:.1f}s ({sp_q2:.2f}×, 2k)",
            fontsize=7.1,
            fontweight="bold",
            color=C_QUEST_FP4,
            ha="left",
            va="center",
        )
        ax_pf.text(
            11.18,
            h8_pf_256 - 0.2,
            f"{h8_pf_256:.1f}s ({sp_h8:.2f}×, 8k)",
            fontsize=7.1,
            fontweight="bold",
            color=C_HNSAR_BF16,
            ha="left",
            va="center",
        )
        ax_pf.text(
            11.18,
            h4_pf_256 - 6.0,
            f"{h4_pf_256:.1f}s ({sp_h4:.2f}×, 4k)",
            fontsize=7.1,
            fontweight="bold",
            color=C_HNSAR_FP4,
            ha="left",
            va="center",
        )

    ax_pf.text(
        0.025,
        0.92,
        "Zero-Copy Triton Prefill: Flat O(N) ~8.6–9.0k tok/s (2.23–2.33× faster @ 256k)\n"
        "Dense Full Attn: 10.9k (4k) → 3.85k tok/s (256k, quadratic climb)",
        transform=ax_pf.transAxes,
        fontsize=7.2,
        fontweight="bold",
        color=TEXT_DARK,
        ha="left",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.26,rounding_size=0.14",
            "facecolor": "#FFFFFF",
            "edgecolor": "#10B981",
            "linewidth": 0.95,
            "alpha": 0.95,
        },
        zorder=7,
    )

    ax_pf.set_title(
        "B2. Cold Prefill TTFT (c=1, 2k → 256k, seconds) ↓",
        fontsize=10.7,
        fontweight="bold",
        pad=8,
    )
    ax_pf.set_xticks(x_h)
    ax_pf.set_xticklabels(horizons_12, fontsize=7.8)
    ax_pf.set_xlabel("Context Horizon (12-Point Grid: ×2 to 64k, +32k Steps to 256k)", fontsize=8.8, labelpad=6)
    ax_pf.set_ylabel("Cold Prefill TTFT (s) ↓", fontsize=9.2)
    ax_pf.set_xlim(-0.35, 13.55)
    ax_pf.set_ylim(0.0, 78.0)
    ax_pf.set_yticks([0, 15, 30, 45, 60, 75])

    fig.subplots_adjust(left=0.048, right=0.985, top=0.858, bottom=0.135)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=DEFAULT_METRICS_JSON,
        help="Path to verified Pareto & scaling JSON metrics.",
    )
    parser.add_argument(
        "--head-to-head-json",
        type=Path,
        default=DEFAULT_H2H_JSON,
        help="Path to verified multimodal & long-context head-to-head JSON metrics.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Output directory for generated README PNG charts.",
    )
    args = parser.parse_args()

    _configure_rc()
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arch_png = out_dir / "architecture_overview.png"
    pareto_png = out_dir / "pareto_quality_vs_budget.png"
    scaling_png = out_dir / "scaling_speed_and_vram.png"
    h2h_png = out_dir / "head_to_head_benchmarks.png"

    generate_architecture_overview(arch_png)
    generate_pareto_quality_vs_budget(metrics, pareto_png)
    generate_scaling_speed_and_vram(metrics, scaling_png)
    generated = [arch_png, pareto_png, scaling_png]

    if args.head_to_head_json.is_file():
        h2h_metrics = json.loads(args.head_to_head_json.read_text(encoding="utf-8"))
        generate_head_to_head_benchmarks(h2h_metrics, h2h_png)
        generated.append(h2h_png)

    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated {p.relative_to(REPO_ROOT)} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
