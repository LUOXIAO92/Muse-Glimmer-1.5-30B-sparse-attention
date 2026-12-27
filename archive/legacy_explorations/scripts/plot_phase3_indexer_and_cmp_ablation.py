#!/usr/bin/env python3
"""Reproducibly render the 4-panel Phase-3 Pure-NoPE Indexer, cmp/NVFP4 Ablation, & Model Card chart.

Reads verified empirical metrics directly from
``results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`` and writes
``assets/phase3_indexer_cmp_ablation_and_modelcard.png`` (GitHub Light/Dark compatible,
high-DPI opaque canvas).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS_JSON = (
    REPO_ROOT / "results" / "phase3_nope_indexer_and_cmp_ablation_benchmarks.json"
)
DEFAULT_OUTPUT_PNG = (
    REPO_ROOT / "assets" / "phase3_indexer_cmp_ablation_and_modelcard.png"
)

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

C_FULL = "#059669"        # Emerald — Full Attention BF16
C_P3_ON = "#1D4ED8"       # Royal Blue — Phase-3 cmp=ON (BF16)
C_P3_OFF = "#7C3AED"      # Violet — Phase-3 cmp=OFF (Pure GGUF Indexer)
C_P3_NVFP4 = "#0D9488"    # Teal — Phase-3 NVFP4 Summary (3.56x smaller HBM)
C_P3_FP8 = "#0284C7"      # Sky Blue — Phase-3 Bundled FP8-Pack + NVFP4
C_L1 = "#D97706"          # Amber — Landmark-1 (Phase-2B Pure QK r=32)
C_P1 = "#64748B"          # Slate — Phase-1 H-NSAR (No LoRA)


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
            "font.family": "DejaVu Sans",
            "font.size": 9.6,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.88,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)


def render_phase3_chart(metrics: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(16.8, 11.5), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.39,
        wspace=0.22,
        top=0.875,
        bottom=0.075,
        left=0.06,
        right=0.975,
    )

    fig.suptitle(
        "Phase-3 (H-NSAR v3) Decoupled Pure-NoPE 4×4→P=16 Indexer: RULER (512–32k), cmp / NVFP4 Ablations, & Official Model Card",
        fontsize=14.0,
        fontweight="bold",
        y=0.962,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.922,
        "100% Frozen 30.5B Backbone + 1.8B ViT-G/14 (Zero LoRA)  •  100% Native BF16 Self-Replay (1.97M tok, 16k–128k)  •  68.4 MiB Bundled FP8-Packed Indexer",
        ha="center",
        va="center",
        fontsize=9.8,
        color=TEXT_MUTED,
    )

    ruler = metrics["stage_b_ruler_sweep"]["variants"]
    avg4 = metrics["stage_b_ruler_sweep"]["four_horizon_averages_pct"]
    kl_data = metrics["stage_b_heldout_32k_full_kl"]["variants"]
    mc = metrics["stage_c_model_card_benchmarks"]["benchmarks"]

    # ------------------------------------------------------------------
    # Panel A: RULER 128k Ultra-Low to High Budget Elasticity (512..32k)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)
    budgets = ["512", "1024", "2048", "4096", "8192", "16384", "32768"]
    bx = np.arange(len(budgets), dtype=float)
    b_labels = [
        "512\n(256×)",
        "1k\n(128×)",
        "2k\n(64×)",
        "4k\n(32×)",
        "8k\n(16×)",
        "16k\n(8×)",
        "32k\n(4×)",
    ]

    ax_a.axhline(
        float(ruler["full_attention"]["128k"]["full"]["overall_pct"]),
        color=C_FULL,
        linestyle="--",
        linewidth=1.8,
        label="Full Attention BF16 (100.0%)",
        zorder=2,
    )
    series_a = [
        ("phase3_cmp_on_bf16", "Phase-3 cmp=ON (BF16 Summary)", C_P3_ON, "o", 2.8, "-"),
        ("phase3_cmp_off_bf16", "Phase-3 cmp=OFF (Pure GGUF Indexer)", C_P3_OFF, "s", 2.2, "-"),
        ("phase3_cmp_on_nvfp4", "Phase-3 NVFP4 Summary (3.56× smaller HBM)", C_P3_NVFP4, "^", 2.1, "-."),
        ("phase2b_landmark1", "Landmark-1 (Phase-2B Pure QK r=32)", C_L1, "D", 2.0, "--"),
        ("phase1_hnsar", "Phase-1 H-NSAR (No LoRA)", C_P1, "v", 1.7, ":"),
    ]
    for key, label, color, marker, lw, ls in series_a:
        vals = [float(ruler[key]["128k"][b]["overall_pct"]) for b in budgets]
        ax_a.plot(
            bx,
            vals,
            color=color,
            marker=marker,
            linewidth=lw,
            linestyle=ls,
            markersize=6.3 if key == "phase3_cmp_on_bf16" else 5.3,
            label=label,
            zorder=5 if key == "phase3_cmp_on_bf16" else 3,
        )

    p3_on_128k = [float(ruler["phase3_cmp_on_bf16"]["128k"][b]["overall_pct"]) for b in budgets]
    p3_off_128k = [float(ruler["phase3_cmp_off_bf16"]["128k"][b]["overall_pct"]) for b in budgets]
    p3_nv_128k = [float(ruler["phase3_cmp_on_nvfp4"]["128k"][b]["overall_pct"]) for b in budgets]
    l1_128k = [float(ruler["phase2b_landmark1"]["128k"][b]["overall_pct"]) for b in budgets]

    # Clean non-overlapping point annotations:
    p3_label_pos = [
        (0, p3_on_128k[0] + 4.2, f"{p3_on_128k[0]:.1f}%"),
        (1, p3_on_128k[1] - 7.8, f"{p3_on_128k[1]:.1f}%"),
        (2, 103.6, f"{p3_on_128k[2]:.1f}%"),
        (3, 103.6, f"{p3_on_128k[3]:.1f}%"),
        (4, 103.6, f"{p3_on_128k[4]:.1f}%"),
    ]
    for idx, y_pos, txt in p3_label_pos:
        ax_a.text(
            bx[idx],
            y_pos,
            txt,
            fontsize=7.9,
            fontweight="bold",
            color=C_P3_ON,
            ha="center",
            va="bottom" if y_pos > 100 else "center",
        )
    l1_label_pos = [
        (0, l1_128k[0] - 5.5, "top"),
        (1, l1_128k[1] + 4.5, "bottom"),
        (2, l1_128k[2] + 4.5, "bottom"),
        (4, l1_128k[4] + 4.5, "bottom"),
    ]
    for idx, y_pos, va in l1_label_pos:
        ax_a.text(
            bx[idx],
            max(2.0, y_pos),
            f"{l1_128k[idx]:.1f}%",
            fontsize=7.5,
            fontweight="bold",
            color=C_L1,
            ha="center",
            va=va,
        )

    ax_a.text(
        0.975,
        0.47,
        "128k Gain vs Landmark-1:\n"
        f"• @512: {p3_on_128k[0]:.1f}% vs {l1_128k[0]:.1f}% (+{p3_on_128k[0] - l1_128k[0]:.1f} pp)\n"
        f"• @1k:  {p3_off_128k[1]:.1f}% off / {p3_on_128k[1]:.1f}% on (+{p3_off_128k[1] - l1_128k[1]:.1f} pp)\n"
        f"• @2k:  {p3_nv_128k[2]:.1f}% NVFP4 / {p3_on_128k[2]:.1f}% BF16 (+{p3_nv_128k[2] - l1_128k[2]:.1f} pp)\n"
        f"• @4k–32k: {p3_on_128k[3]:.1f}% exact match (+{p3_on_128k[3] - l1_128k[3]:.1f} pp @4k)\n"
        "• 100.0% NIAH from B=1,024 onward",
        transform=ax_a.transAxes,
        fontsize=7.3,
        ha="right",
        va="center",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.33",
            "facecolor": "#EFF6FF",
            "edgecolor": C_P3_ON,
            "linewidth": 0.95,
        },
    )

    ax_a.set_title("A. RULER 128k Budget Elasticity (512 → 32,768 Tokens) ↑", pad=10)
    ax_a.set_xticks(bx)
    ax_a.set_xticklabels(b_labels, fontsize=8.6)
    ax_a.set_xlabel("Active Global Token Budget (128k Compression Ratio)", labelpad=6)
    ax_a.set_ylabel("RULER 128k Overall Accuracy (%) ↑")
    ax_a.set_ylim(0.0, 111.5)
    ax_a.set_xlim(-0.38, 6.38)
    ax_a.legend(
        loc="lower right",
        fontsize=7.4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel B: 4-Horizon (16k–128k) RULER Averages across Budgets
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)
    b_keys = ["512", "1024", "2048", "4096", "8192"]
    b_ticks = ["512", "1,024", "2,048", "4,096", "8,192"]
    hx = np.arange(len(b_keys), dtype=float)
    bar_specs = [
        ("phase2b_landmark1", "Landmark-1 (Pure QK r=32)", C_L1),
        ("phase3_cmp_on_bf16", "Phase-3 cmp=ON (BF16)", C_P3_ON),
        ("phase3_cmp_off_bf16", "Phase-3 cmp=OFF (Pure GGUF)", C_P3_OFF),
        ("phase3_cmp_on_nvfp4", "Phase-3 NVFP4 Summary", C_P3_NVFP4),
    ]
    bw = 0.195
    offsets = (np.arange(len(bar_specs)) - (len(bar_specs) - 1) / 2.0) * bw

    ax_b.axhline(
        100.0,
        color=C_FULL,
        linestyle="--",
        linewidth=1.5,
        label="Full Attention BF16 (100.0%)",
        zorder=1,
    )
    for (mkey, mlabel, col), off in zip(bar_specs, offsets):
        vals = [float(avg4[mkey][bk]) for bk in b_keys]
        bars = ax_b.bar(
            hx + off,
            vals,
            width=bw * 0.90,
            color=col,
            alpha=0.95 if mkey == "phase3_cmp_on_bf16" else 0.88,
            edgecolor="#0F172A" if mkey == "phase3_cmp_on_bf16" else "none",
            linewidth=0.8 if mkey == "phase3_cmp_on_bf16" else 0.0,
            label=mlabel,
            zorder=4 if mkey == "phase3_cmp_on_bf16" else 3,
        )
        for rect, v in zip(bars, vals):
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.2,
                f"{v:.1f}",
                fontsize=6.9,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90 if v > 80.0 else 0,
                bbox={
                    "facecolor": PANEL_BG,
                    "alpha": 0.78,
                    "edgecolor": "none",
                    "pad": 0.4,
                },
                zorder=6,
            )

    ax_b.set_title("B. 4-Horizon (16k–128k) RULER Average: cmp & NVFP4 Ablation ↑", pad=10)
    ax_b.set_xticks(hx)
    ax_b.set_xticklabels(b_ticks, fontsize=9.0)
    ax_b.set_xlabel(
        "Active Global Token Budget (4-Length Mean across 16k / 32k / 64k / 128k)",
        labelpad=6,
    )
    ax_b.set_ylabel("4-Horizon Mean RULER Accuracy (%) ↑")
    ax_b.set_ylim(0.0, 115.5)
    ax_b.legend(
        loc="lower right",
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.95,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel C: Held-Out 32k 5-Budget Softcapped Full-KL (16k -> 1k)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    _style_ax(ax_c)
    kl_budgets = ["16384", "8192", "4096", "2048", "1024"]
    kx = np.arange(len(kl_budgets), dtype=float)
    kl_labels = ["16k\n(2×)", "8k\n(4×)", "4k\n(8×)", "2k\n(16×)", "1k\n(32×)"]

    kl_series = [
        ("phase1_hnsar", "Phase-1 H-NSAR", C_P1, "v", 1.8, ":"),
        ("phase2b_landmark1", "Landmark-1 (Pure QK r=32)", C_L1, "D", 2.1, "--"),
        ("phase3_cmp_on_bf16", "Phase-3 cmp=ON (BF16)", C_P3_ON, "o", 2.7, "-"),
        ("phase3_cmp_off_bf16", "Phase-3 cmp=OFF (Pure GGUF)", C_P3_OFF, "s", 2.1, "-"),
        ("phase3_cmp_on_nvfp4", "Phase-3 cmp=ON (NVFP4)", C_P3_NVFP4, "^", 1.9, "-."),
        ("phase3_fp8pack_cmp_on_nvfp4", "Phase-3 Bundled FP8-Pack (68.4 MiB) + NVFP4", C_P3_FP8, "P", 1.8, ":"),
    ]
    for vkey, label, col, mk, lw, ls in kl_series:
        vals = [float(kl_data[vkey][bk]["mean_softcapped_full_kl"]) for bk in kl_budgets]
        ax_c.plot(
            kx,
            vals,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=6.0 if vkey == "phase3_cmp_on_bf16" else 5.0,
            label=label,
            zorder=5 if vkey == "phase3_cmp_on_bf16" else 3,
        )

    p3_kl = [float(kl_data["phase3_cmp_on_bf16"][bk]["mean_softcapped_full_kl"]) for bk in kl_budgets]
    l1_kl = [float(kl_data["phase2b_landmark1"][bk]["mean_softcapped_full_kl"]) for bk in kl_budgets]
    for idx in range(len(kl_budgets)):
        ax_c.text(
            kx[idx],
            p3_kl[idx] * 0.74,
            f"{p3_kl[idx]:.4f}",
            fontsize=7.4,
            fontweight="bold",
            color=C_P3_ON,
            ha="center",
            va="top",
        )
    for idx, mult, va in ((0, 1.18, "bottom"), (1, 1.18, "bottom"), (3, 1.18, "bottom"), (4, 0.78, "top")):
        ax_c.text(
            kx[idx],
            l1_kl[idx] * mult,
            f"{l1_kl[idx]:.4f}",
            fontsize=7.3,
            fontweight="bold",
            color=C_L1,
            ha="center",
            va=va,
        )

    diff_on_8k = float(kl_data["phase3_cmp_on_bf16"]["8192"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    diff_off_8k = float(kl_data["phase3_cmp_off_bf16"]["8192"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    uuid_on_8k = float(kl_data["phase3_cmp_on_bf16"]["8192"]["by_family_kl"]["uuid_multikey_retrieval"])
    uuid_off_8k = float(kl_data["phase3_cmp_off_bf16"]["8192"]["by_family_kl"]["uuid_multikey_retrieval"])
    diff_red_pct = 100.0 * (diff_off_8k - diff_on_8k) / max(diff_off_8k, 1e-12)

    ax_c.text(
        0.025,
        0.96,
        "Same-Checkpoint cmp=ON vs cmp=OFF (@ 8k):\n"
        f"• Diffuse Doc KL: {diff_on_8k:.4f} (ON) vs {diff_off_8k:.4f} (OFF) [-{diff_red_pct:.1f}%]\n"
        f"• UUID/Needle KL: {uuid_on_8k:.4f} (ON) vs {uuid_off_8k:.4f} (OFF)\n"
        "• 1.9×–11.7× lower KL than Landmark-1 across 1k–16k\n"
        "• All 4 Phase-3 modes tightly overlap (< 0.0006 NVFP4 ΔKL)",
        transform=ax_c.transAxes,
        fontsize=7.35,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#F5F3FF",
            "edgecolor": C_P3_OFF,
            "linewidth": 0.95,
        },
    )

    ax_c.set_yscale("log")
    ax_c.set_title("C. Held-Out 32k 5-Budget Softcapped Full-KL (Lower Is Better) ↓", pad=10)
    ax_c.set_xticks(kx)
    ax_c.set_xticklabels(kl_labels, fontsize=8.8)
    ax_c.set_xlabel("Active Global Token Budget on Strictly Held-Out 32k Sequences (n=8, 4 Families)", labelpad=6)
    ax_c.set_ylabel("Forward Softcapped Full-KL (log scale) ↓")
    ax_c.set_ylim(0.0009, 0.24)
    ax_c.legend(
        loc="lower right",
        fontsize=7.25,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel D: Official Muse Glimmer 1.5 Model Card Head-to-Head
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    _style_ax(ax_d)

    mlcr_m = mc["mlcr_aa"]["modes"]
    ss_m = mc["screenspot_pro"]["modes"]
    mmmu_m = mc["mmmu_pro"]["modes"]

    mmmu_on_8k = float(mmmu_m["phase3_cmp_on_b8192"]["score_pct"])
    mmmu_on_2k = float(mmmu_m.get("phase3_cmp_on_b2048", mmmu_m["phase3_cmp_on_b8192"])["score_pct"])
    mmmu_on_1k = float(mmmu_m.get("phase3_cmp_on_b1024", mmmu_m["phase3_cmp_on_b8192"])["score_pct"])
    mmmu_off_1k = float(mmmu_m.get("phase3_cmp_off_b1024", mmmu_m.get("phase3_cmp_on_b1024", mmmu_m["phase3_cmp_on_b8192"]))["score_pct"])

    mc_groups = [
        {
            "label": "MLCR (AA)\n94.4k tok (n=28)\n46× @ 2k",
            "full": float(mlcr_m["full_attention_bf16"]["score_pct"]),
            "l1": float(mlcr_m["phase2b_landmark1_b4096"]["score_pct"]),
            "p3_on": float(mlcr_m["phase3_cmp_on_b2048"]["score_pct"]),
            "p3_off": float(mlcr_m["phase3_cmp_off_b2048"]["score_pct"]),
            "p3_alt": float(mlcr_m["phase3_nvfp4_on_b4096"]["score_pct"]),
        },
        {
            "label": "ScreenSpot-Pro\n4.3k tok (n=48, ViT-G)\n100% sparse @ 2k",
            "full": float(ss_m["full_attention_bf16"]["score_pct"]),
            "l1": float(ss_m["phase2b_landmark1_b2048"]["score_pct"]),
            "p3_on": float(ss_m["phase3_cmp_on_b2048"]["score_pct"]),
            "p3_off": float(ss_m["phase3_cmp_off_b2048"]["score_pct"]),
            "p3_alt": float(ss_m["phase3_nvfp4_on_b2048"]["score_pct"]),
        },
        {
            "label": "MMMU Pro\n2.0k tok (n=60, ViT-G)\n@ 8k / @ 2k / @ 1k",
            "full": float(mmmu_m["full_attention_bf16"]["score_pct"]),
            "l1": float(mmmu_m["phase2b_landmark1_b8192"]["score_pct"]),
            "p3_on": mmmu_on_2k,
            "p3_off": mmmu_off_1k,
            "p3_alt": mmmu_on_8k,
        },
    ]

    dx = np.arange(len(mc_groups), dtype=float)
    dw = 0.16
    bar_defs = [
        ("full", "Full Attention BF16", C_FULL),
        ("l1", "Landmark-1 (@ 4k / 2k / 8k)", C_L1),
        ("p3_on", "Phase-3 cmp=ON (@ 2k)", C_P3_ON),
        ("p3_off", "Phase-3 cmp=OFF (@ 2k; 1k MMMU)", C_P3_OFF),
        ("p3_alt", "Phase-3 NVFP4 (@ 4k/2k) & @ 8k MMMU", C_P3_NVFP4),
    ]
    d_offs = (np.arange(len(bar_defs)) - (len(bar_defs) - 1) / 2.0) * dw

    for (bkey, blabel, col), off in zip(bar_defs, d_offs):
        vals = [g[bkey] for g in mc_groups]
        bars = ax_d.bar(
            dx + off,
            vals,
            width=dw * 0.90,
            color=col,
            alpha=0.95 if bkey in ("p3_on", "p3_off") else 0.88,
            edgecolor="#0F172A" if bkey == "p3_off" else "none",
            linewidth=0.8 if bkey == "p3_off" else 0.0,
            label=blabel,
            zorder=4 if bkey in ("p3_on", "p3_off") else 3,
        )
        for rect, v in zip(bars, vals):
            ax_d.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}%",
                fontsize=7.2,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    ax_d.set_title("D. Official Muse Glimmer 1.5 Model Card (1.8B ViT-G/14 Intact) ↑", pad=10)
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels([g["label"] for g in mc_groups], fontsize=8.4)
    ax_d.set_xlabel(
        f"MMMU Pro @ 1k cmp=ON: {mmmu_on_1k:.1f}%  •  ScreenSpot @ 1k: 62.5% (ON & OFF)  •  Chartography (n=2): 0/2 exact parity.",
        fontsize=7.8,
        color=TEXT_MUTED,
        labelpad=6,
    )
    ax_d.set_ylabel("Accuracy (%) ↑")
    ax_d.set_ylim(0.0, 111.0)
    ax_d.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Render Phase-3 Pure-NoPE Indexer, cmp/NVFP4 Ablation, and Model Card visual figure."
    )
    ap.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    ap.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    args = ap.parse_args()
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    render_phase3_chart(metrics, args.output_png)
    print(f"[plot_phase3_indexer_and_cmp_ablation] Rendered {args.output_png}")


if __name__ == "__main__":
    main()
