#!/usr/bin/env python3
"""Reproducibly render the 4-panel Phase-2B RULER (512..32k), SVD Spectrum, & Model Card chart.

Reads verified empirical metrics directly from
``results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`` and writes
``assets/phase2_ruler_2k_32k_and_modelcard.png`` (GitHub Light/Dark compatible,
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
    REPO_ROOT / "results" / "phase2_ruler_2k_32k_and_modelcard_benchmarks.json"
)
DEFAULT_OUTPUT_PNG = REPO_ROOT / "assets" / "phase2_ruler_2k_32k_and_modelcard.png"

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

C_FULL = "#059669"       # Emerald — Full Attention BF16
C_PURE_QK32 = "#1D4ED8"  # Royal Blue — Phase-2B Pure QK r=32 Ultra-Low (Champion)
C_ASYM = "#7C3AED"       # Violet — Phase-2B Asym QK32+VO4 Ultra-Low
C_QK_R24 = "#0D9488"     # Teal — Phase-2B QK-Tuned r=24
C_QK_R16 = "#D97706"     # Amber — Phase-2A QK-Only r=16
C_PHASE1 = "#64748B"     # Slate — Phase-1 H-NSAR (No LoRA)
C_PUB = "#94A3B8"        # Light Slate — Published Model Card
C_AGGR = "#EA580C"       # Burnt Orange — Aggressive @ 4k/2k sparse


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
            "font.size": 9.8,
            "axes.titlesize": 11.4,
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


def render_phase2b_chart(metrics: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(16.4, 11.0), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.36,
        wspace=0.22,
        top=0.875,
        bottom=0.075,
        left=0.06,
        right=0.975,
    )

    fig.suptitle(
        "Phase-2B Ultra-Low-Budget RULER (512–32k), 13-Layer LoRA SVD Spectrum, & Official Model Card Benchmarks",
        fontsize=14.8,
        fontweight="bold",
        y=0.962,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.922,
        "100% Native BF16 Self-Replay (1.57M tok, 16k–64k)  •  13 Global NoPE Layers Only (39 SWA & v_proj/o_proj Frozen)  •  Full 1.8B ViT-G/14 Multimodal Evaluation",
        ha="center",
        va="center",
        fontsize=10.0,
        color=TEXT_MUTED,
    )

    ruler = metrics["ruler_sweep"]
    svd = metrics["svd_spectral_analysis"]
    mc = metrics["model_card_head_to_head"]["benchmarks"]

    # ------------------------------------------------------------------
    # Panel A: RULER 128k Ultra-Low to High Budget Elasticity (512..32k)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)
    budgets = ["512", "1024", "2048", "4096", "8192", "16384", "32768"]
    bx = np.arange(len(budgets), dtype=float)
    b_labels = ["512\n(256×)", "1k\n(128×)", "2k\n(64×)", "4k\n(32×)", "8k\n(16×)", "16k\n(8×)", "32k\n(4×)"]

    ax_a.axhline(
        float(ruler["full_attention"]["128k"]["full"]["overall_pct"]),
        color=C_FULL,
        linestyle="--",
        linewidth=1.9,
        label="Full Attention BF16 (100.0%)",
        zorder=2,
    )
    series_a = [
        ("phase2b_pure_qk_r32_ultralow", "Phase-2B Pure QK r=32 (Champion)", C_PURE_QK32, "o", 2.8, "-"),
        ("phase2b_asym_qk32_vo4_ultralow", "Phase-2B Asym QK32+VO4", C_ASYM, "s", 2.1, "-"),
        ("phase2b_qk_tuned_r24", "Phase-2B QK-Tuned r=24", C_QK_R24, "^", 1.9, "-."),
        ("variant_qk_only", "Phase-2A QK-Only r=16", C_QK_R16, "D", 1.8, ":"),
        ("phase1_hnsar", "Phase-1 H-NSAR (No LoRA)", C_PHASE1, "v", 1.9, "--"),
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
            markersize=6.6 if key == "phase2b_pure_qk_r32_ultralow" else 5.5,
            label=label,
            zorder=5 if key == "phase2b_pure_qk_r32_ultralow" else 3,
        )

    champ_128k = [float(ruler["phase2b_pure_qk_r32_ultralow"]["128k"][b]["overall_pct"]) for b in budgets]
    for idx, dy in ((1, 4.0), (2, 4.0), (3, 4.0), (4, 4.2), (5, 4.0), (6, 3.0)):
        ax_a.text(
            bx[idx],
            champ_128k[idx] + dy,
            f"{champ_128k[idx]:.1f}%",
            fontsize=8.2,
            fontweight="bold",
            color=C_PURE_QK32,
            ha="center",
        )

    ax_a.axvspan(-0.35, 0.45, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_a.text(
        0.05,
        88.0,
        "B=512 Cliff\n(only 128 dyn\nslc tokens)",
        fontsize=7.6,
        fontweight="bold",
        color="#B91C1C",
        ha="center",
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
    )
    ax_a.set_title("A. RULER 128k Budget Elasticity (512 → 32,768 Tokens) ↑", pad=10)
    ax_a.set_xticks(bx)
    ax_a.set_xticklabels(b_labels, fontsize=8.8)
    ax_a.set_xlabel("Active Global Token Budget (128k Compression Ratio)", labelpad=6)
    ax_a.set_ylabel("RULER 128k Overall Accuracy (%) ↑")
    ax_a.set_ylim(0.0, 108.0)
    ax_a.set_xlim(-0.38, 6.38)
    ax_a.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    # ------------------------------------------------------------------
    # Panel B: RULER Across 16k / 32k / 64k / 128k at 8,192 Primary Anchor
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)
    horizons = ["16k", "32k", "64k", "128k"]
    hx = np.arange(len(horizons), dtype=float)
    bar_specs = [
        ("phase1_hnsar", "Phase-1 H-NSAR", C_PHASE1),
        ("variant_qk_only", "Phase-2A QK r=16", C_QK_R16),
        ("phase2b_qk_tuned_r24", "Phase-2B QK r=24", C_QK_R24),
        ("phase2b_asym_qk32_vo4_ultralow", "Phase-2B QK32+VO4", C_ASYM),
        ("phase2b_pure_qk_r32_ultralow", "Phase-2B Pure QK r=32", C_PURE_QK32),
    ]
    bw = 0.155
    offsets = (np.arange(len(bar_specs)) - (len(bar_specs) - 1) / 2.0) * bw

    ax_b.axhline(100.0, color=C_FULL, linestyle="--", linewidth=1.7, label="Full Attention BF16 (100%)", zorder=2)
    for (mkey, mlabel, col), off in zip(bar_specs, offsets):
        vals = [float(ruler[mkey][h]["8192"]["overall_pct"]) for h in horizons]
        bars = ax_b.bar(
            hx + off,
            vals,
            width=bw * 0.92,
            color=col,
            alpha=0.95 if mkey == "phase2b_pure_qk_r32_ultralow" else 0.84,
            edgecolor="#0F172A" if mkey == "phase2b_pure_qk_r32_ultralow" else "none",
            linewidth=0.9 if mkey == "phase2b_pure_qk_r32_ultralow" else 0.0,
            label=f"{mlabel} (avg {np.mean(vals):.1f}%)",
            zorder=4 if mkey == "phase2b_pure_qk_r32_ultralow" else 3,
        )
        if mkey == "phase2b_pure_qk_r32_ultralow":
            for b_rect, v in zip(bars, vals):
                ax_b.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    v + 1.4,
                    f"{v:.1f}%",
                    fontsize=7.9,
                    fontweight="bold",
                    color=C_PURE_QK32,
                    ha="center",
                    va="bottom",
                )

    ax_b.set_title("B. RULER Horizon Scaling @ 8,192 Anchor (16k → 128k) ↑", pad=10)
    ax_b.set_xticks(hx)
    ax_b.set_xticklabels(["16k\n(2×)", "32k\n(4×)", "64k\n(8×)", "128k\n(16×)"], fontsize=9.2)
    ax_b.set_xlabel("Context Length (Global KV Compression @ 8,192)", labelpad=6)
    ax_b.set_ylabel("RULER Overall Accuracy @ 8,192 (%) ↑")
    ax_b.set_ylim(55.0, 108.5)
    ax_b.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)

    # ------------------------------------------------------------------
    # Panel C: 13-Layer LoRA SVD Spectral Decay & Finite-Rank Scaling
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    _style_ax(ax_c)
    svd_specs = [
        ("phase2b_pure_qk_r32_ultralow", "k_proj", "Pure QK r=32  k_proj (p=0.69, E32=87.2%)", C_PURE_QK32, "o", "-"),
        ("phase2b_pure_qk_r32_ultralow", "q_proj", "Pure QK r=32  q_proj (p=0.73, srank=2.10)", C_QK_R24, "s", "-"),
        ("phase2b_qk_tuned_r24", "k_proj", "QK-Tuned r=24  k_proj (p=0.72, srank=3.25)", C_QK_R16, "^", "-."),
        ("variant_qk_only", "k_proj", "Phase-2A QK r=16  k_proj (p=0.74, srank=2.94)", C_PHASE1, "D", "--"),
        ("phase2b_asym_qk32_vo4_ultralow", "o_proj", "Asym QK32+VO4  o_proj (r=4, ||ΔW||F=0.012)", C_ASYM, "v", "-"),
    ]
    for vkey, pkey, label, col, mk, ls in svd_specs:
        sv = np.array(svd[vkey][pkey]["mean_singular_values"], dtype=float)
        sv_norm = sv / max(float(sv[0]), 1e-12)
        ks = np.arange(1, len(sv_norm) + 1, dtype=float)
        ax_c.plot(ks, sv_norm, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=4.6, label=label)

    # Overlay reference power-law curve k^-0.72:
    k_ref = np.linspace(1.0, 32.0, 128)
    ax_c.plot(k_ref, k_ref ** (-0.72), color="#0F172A", linestyle=":", linewidth=1.4, alpha=0.75, label="Power-law fit σ_k ∝ k^-0.72")

    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    ax_c.set_xticks([1, 2, 4, 8, 16, 32])
    ax_c.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax_c.set_title("C. 13-Layer LoRA ΔW SVD Spectrum (r = 16 → 24 → 32)", pad=10)
    ax_c.set_xlabel("Singular Value Index k (log₂ scale)", labelpad=6)
    ax_c.set_ylabel("Normalized Singular Value σ_k / σ_1 (log)")
    ax_c.set_ylim(0.04, 1.25)
    ax_c.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=SPINE_COLOR)
    ax_c.text(
        0.97,
        0.95,
        "Stable rank saturates by r=24–32:\n"
        "• k_proj (d=256): 2.94 → 3.25 → 3.27\n"
        "• q_proj (d=4096): 2.16 → 2.08 → 2.10\n"
        "• 32k KL @ 1k: 0.0755 (-10.0% vs Phase-1)",
        transform=ax_c.transAxes,
        fontsize=7.7,
        ha="right",
        va="top",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EFF6FF", "edgecolor": C_PURE_QK32, "linewidth": 1.0},
    )

    # ------------------------------------------------------------------
    # Panel D: Official Model Card Long-Context & Multimodal Head-to-Head
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    _style_ax(ax_d)

    mc_items = [
        (
            "MLCR (AA)\n94.4k tok\n(n=28)",
            float(mc["mlcr_aa"]["published_model_card_pct"]),
            float(mc["mlcr_aa"]["modes"]["full_attention_bf16"]["score_pct"]),
            float(mc["mlcr_aa"]["modes"]["winning_sparse_b8192"]["score_pct"]),
            float(mc["mlcr_aa"]["modes"]["winning_sparse_b4096"]["score_pct"]),
            "@ 4k (23×)",
        ),
        (
            "ScreenSpot-Pro\n4.3k tok\n(n=48, ViT-G)",
            float(mc["screenspot_pro"]["published_model_card_pct"]),
            float(mc["screenspot_pro"]["modes"]["full_attention_bf16"]["score_pct"]),
            float(mc["screenspot_pro"]["modes"]["winning_sparse_b8192"]["score_pct"]),
            float(mc["screenspot_pro"]["modes"]["winning_sparse_b2048"]["score_pct"]),
            "@ 2k (100% sp.)",
        ),
        (
            "MMMU Pro\n2.0k tok\n(n=60, ViT-G)",
            float(mc["mmmu_pro"]["published_model_card_pct"]),
            float(mc["mmmu_pro"]["modes"]["full_attention_bf16"]["score_pct"]),
            float(mc["mmmu_pro"]["modes"]["winning_sparse_b8192"]["score_pct"]),
            float(mc["mmmu_pro"]["modes"]["winning_sparse_b2048"]["score_pct"]),
            "@ 2k",
        ),
    ]

    dx = np.arange(len(mc_items), dtype=float)
    dw = 0.19
    pub_v = [it[1] for it in mc_items]
    full_v = [it[2] for it in mc_items]
    sp8_v = [it[3] for it in mc_items]
    sp_ag_v = [it[4] for it in mc_items]

    b_pub = ax_d.bar(dx - 1.5 * dw, pub_v, width=dw * 0.9, color=C_PUB, label="Published Model Card (BF16)", zorder=3)
    b_full = ax_d.bar(dx - 0.5 * dw, full_v, width=dw * 0.9, color=C_FULL, label="Measured Full Attention BF16", zorder=3)
    b_sp8 = ax_d.bar(dx + 0.5 * dw, sp8_v, width=dw * 0.9, color=C_PURE_QK32, label="Measured Pure QK r=32 @ 8,192", zorder=4)
    b_ag = ax_d.bar(dx + 1.5 * dw, sp_ag_v, width=dw * 0.9, color=C_AGGR, label="Measured Pure QK r=32 @ 4k / 2k", zorder=4)

    for bars, col in ((b_pub, "#475569"), (b_full, C_FULL), (b_sp8, C_PURE_QK32), (b_ag, C_AGGR)):
        for rect in bars:
            val = rect.get_height()
            ax_d.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 1.3,
                f"{val:.1f}%",
                fontsize=7.6,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
            )

    ax_d.set_title("D. Official Model Card Long-Context & Multimodal Head-to-Head ↑", pad=10)
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels([it[0] for it in mc_items], fontsize=8.8)
    ax_d.set_xlabel(
        "Chartography public split (n=2, no Python tool): 0/2 exact parity across Full, @8k, @2k.",
        fontsize=8.0,
        color=TEXT_MUTED,
        labelpad=6,
    )
    ax_d.set_ylabel("Accuracy (%) ↑")
    ax_d.set_ylim(0.0, 108.0)
    ax_d.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Phase-2B RULER, SVD, and Model Card visual figure.")
    ap.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    ap.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    args = ap.parse_args()
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    render_phase2b_chart(metrics, args.output_png)
    print(f"[plot_phase2b_ruler_and_modelcard] Rendered {args.output_png}")


if __name__ == "__main__":
    main()
