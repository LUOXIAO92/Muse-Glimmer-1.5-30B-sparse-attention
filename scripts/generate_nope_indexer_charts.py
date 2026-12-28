#!/usr/bin/env python3
"""Reproducibly render publication-grade NoPE-Indexer Architecture, Quantized Hero, and E2E Speed/Breakdown charts.

Reads verified empirical metrics directly from:
  - ``results/nope_indexer_quantized_benchmarks.json``
  - ``results/nope_indexer_e2e_speed_and_swa_breakdown.json``

Writes:
  1. ``assets/nope_indexer_architecture.png``
  2. ``assets/nope_indexer_quantized_hero.png`` (Linear-Y Panel A with zero ``log10``
     compression on speed/throughput + mandatory ±1σ statistical standard-error bars)
  3. ``assets/nope_indexer_e2e_speed_and_breakdown.png`` (4-panel all-linear-Y End-to-End
     TTFT, Prefilling Throughput, Decode TPS, and 3-way 39-SWA vs 13-Global vs 52-MLP
     breakdown with ±1σ SE error bars).
  4. ``assets/nope_indexer_e2e_speed_linear_x_comparison.png`` (Companion proportional
     Linear-X & Linear-Y ``0→256k`` / ``0→128k`` E2E speed & 39-SWA breakdown comparison).
  5. ``assets/nope_indexer_background_summary.svg`` (Standalone GitHub-CSP-safe vector SVG
     schematic of the 4-stage Adaptive Background Summary & Zero-Double-Counting Online-LSE merge).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS_JSON = REPO_ROOT / "results" / "nope_indexer_quantized_benchmarks.json"
DEFAULT_E2E_JSON = REPO_ROOT / "results" / "nope_indexer_e2e_speed_and_swa_breakdown.json"
DEFAULT_HERO_PNG = REPO_ROOT / "assets" / "nope_indexer_quantized_hero.png"
DEFAULT_E2E_PNG = REPO_ROOT / "assets" / "nope_indexer_e2e_speed_and_breakdown.png"
DEFAULT_E2E_LINEAR_X_PNG = REPO_ROOT / "assets" / "nope_indexer_e2e_speed_linear_x_comparison.png"
DEFAULT_ARCH_PNG = REPO_ROOT / "assets" / "nope_indexer_architecture.png"
DEFAULT_BG_SUMMARY_SVG = REPO_ROOT / "assets" / "nope_indexer_background_summary.svg"

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
ERR_COLOR = "#1E293B"

# Accessible, colorblind-friendly palette (light/dark GitHub canvas safe):
C_BF16 = "#059669"       # Emerald — BF16 Full Attention (Ref) / 39-SWA-2048
C_FULL_RED = "#B91C1C"   # Crimson — Full Attention quadratic baseline on E2E speed charts
C_NV_FULL = "#1E3A8A"    # Deep Navy — NVFP4 Full Attention
C_NV_4K = "#2563EB"      # Royal Blue — NVFP4 + NoPE-Indexer 4k (Default, BG ON)
C_NV_1K = "#0284C7"      # Sky Blue — NVFP4 + NoPE-Indexer 1k (Extreme, BG OFF)
C_NV_1K_ON = "#6366F1"   # Indigo — NVFP4 + NoPE-Indexer 1k (BG ON)
C_Q4_FULL = "#92400E"    # Deep Amber — GGUF Q4_K_M Full Attention
C_Q4_4K = "#EA580C"      # Vivid Orange — GGUF Q4_K_M + NoPE-Indexer 4k (Default, BG ON)
C_Q4_4K_OFF = "#D97706"  # Warm Gold — GGUF Q4_K_M + NoPE-Indexer 4k (BG OFF)
C_Q4_1K = "#7C3AED"      # Violet — GGUF Q4_K_M + NoPE-Indexer 1k (Extreme)
C_TEAL = "#0D9488"       # Teal — Background Summary OFF contrast
C_MLP_SLATE = "#64748B"  # Slate — 52-Layer Dense MLP / Norm / Other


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
            "font.size": 9.2,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.72,
            "grid.alpha": 0.88,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)


def _binom_se_pct(score_pct: float, n: int) -> float:
    """Standard error sqrt(p*(1-p)/n) in percentage points."""
    p = max(0.0, min(1.0, float(score_pct) / 100.0))
    return 100.0 * math.sqrt(p * (1.0 - p) / float(max(1, n)))


def _sample_sem(vals: list[float]) -> float:
    """Exact sample standard error of the mean across subtasks/families."""
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / float(n)
    var = sum((x - m) ** 2 for x in vals) / float(n - 1)
    return math.sqrt(var / float(n))


def _clipped_pct_yerr(
    vals: list[float], ses: list[float]
) -> tuple[np.ndarray, list[float]]:
    """Return asymmetric (2, K) yerr clipped to [0, 100] plus upper caps for label placement."""
    lo = [min(v, s) for v, s in zip(vals, ses)]
    hi = [min(100.0 - v, s) for v, s in zip(vals, ses)]
    return np.array([lo, hi], dtype=float), hi


def _ruler_cell_mean_sem(cell: dict[str, Any]) -> tuple[float, float]:
    subs = [float(v) for v in cell["subtasks_pct"].values()]
    return float(cell["overall_pct"]), _sample_sem(subs)


def _ruler_4len_mean_sem(variant_horizons: dict[str, Any], budget_key: str) -> tuple[float, float]:
    all_52: list[float] = []
    for h in ("16k", "32k", "64k", "128k"):
        all_52.extend(float(v) for v in variant_horizons[h][budget_key]["subtasks_pct"].values())
    mean = sum(all_52) / float(len(all_52))
    return mean, _sample_sem(all_52)


def _kl_mean_and_sem(entry: dict[str, Any]) -> tuple[float, float]:
    """Return mean 32k KL and family-stratified ±1σ SEM across the 4 balanced task families (n=8)."""
    fvals = [float(v) for v in entry["by_family_kl"].values()]
    return float(entry["mean_softcapped_full_kl"]), _sample_sem(fvals)


# ==============================================================================
# 1. Quantized Hero Figure (`assets/nope_indexer_quantized_hero.png`)
# ==============================================================================


def render_quantized_hero_chart(
    metrics: dict[str, Any], e2e_metrics: dict[str, Any], out_path: Path
) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(19.2, 13.0), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.42,
        wspace=0.22,
        top=0.848,
        bottom=0.066,
        left=0.052,
        right=0.980,
    )

    hw = metrics["hardware_and_protocol"]
    e2 = metrics["experiment_2_ruler_and_32k_kl"]
    e3 = metrics["experiment_3_model_card_benchmarks"]
    sa_cfgs = e2e_metrics["suite_a_vllm_1k_256k"]["configs"]
    sc_q4 = e2e_metrics["suite_c_gguf_q4_e2e_1k_256k"]["modes"]

    idx_mib = float(metrics["indexer_fairness_and_provenance"]["indexer_size_mib"])
    nv_gib = float(hw["native_nvfp4_backbone"]["parameter_gib"])
    q4_gib = float(hw["gguf_q4_backbone"]["packed_weight_gib"])
    pk_nv = float(hw["peak_vram_gib"]["nvfp4_prefill_1k_128k"])
    pk_q4_256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["peak_vram_gib"])

    fig.suptitle(
        "NoPE-Indexer on 4-Bit Muse-Glimmer-1.5-30B (1k→256k NVFP4 vLLM & GGUF Q4_K_M CUDAGraph) vs BF16 Full",
        fontsize=14.0,
        fontweight="bold",
        y=0.968,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.910,
        f"Identical {idx_mib:.2f} MiB FP8 NoPE-Indexer (0 Retraining)  •  1k→256k All-Linear E2E Speed (vLLM NVFP4 & 52-Layer CUDAGraph GGUF Q4_K_M) + 4-Bit Accuracy Parity\n"
        f"Uncompressed BF16 Main KV (1,664 MiB @ 128k, 78 MiB Bounded SWA-2048) + 4-Bit Index Cache (58.5 MiB @ 128k)  •  "
        f"NVFP4 ({nv_gib:.2f} GiB, {pk_nv:.1f} GiB @ 128k) & GGUF Q4 ({q4_gib:.2f} GiB, {pk_q4_256:.1f} GiB @ 256k)  •  ±1σ SE",
        ha="center",
        va="center",
        fontsize=8.55,
        linespacing=1.38,
        color=TEXT_MUTED,
    )

    # ------------------------------------------------------------------
    # Panel A: Nested All-Linear End-to-End Speed (1k -> 256k, BOTH NVFP4 & GGUF Q4_K_M!)
    #   A1: Linear-X & Linear-Y E2E TTFT (Seconds) — O(N²) Parabolas vs O(N) Rays
    #   A2: Linear-Y E2E Prefilling Throughput (tok/s) — Collapse vs Flat O(N) Plateaus
    # ------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.06, 1.0], wspace=0.28)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    _style_ax(ax_a1)
    _style_ax(ax_a2)

    v_horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k"]
    v_seq_k = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256], dtype=float)
    v_idx = np.arange(len(v_horizons), dtype=float)

    q4_hero_curves = [
        ("full_attention", "GGUF Q4 Full", C_Q4_FULL, "o", "--", 1.9),
        ("nope_indexer_4k_bg_on", "GGUF Q4 4k ON", C_Q4_4K, "s", "-", 2.0),
        ("nope_indexer_1k_bg_off", "GGUF Q4 1k OFF", C_Q4_1K, "^", ":", 1.8),
    ]
    v_curves = [
        ("full_attention", "vLLM NVFP4 Full", C_FULL_RED, "o", "--", 2.2),
        ("nope_indexer_4k_bg_on", "vLLM 4k (BG ON)", C_NV_4K, "s", "-", 2.3),
        ("nope_indexer_4k_bg_off", "vLLM 4k (BG OFF)", C_TEAL, "D", "-.", 1.9),
        ("nope_indexer_1k_bg_off", "vLLM 1k (BG OFF)", C_NV_1K, "^", ":", 1.9),
    ]

    q4_full_ttft = [float(sc_q4["full_attention"][h]["ttft_s"]) for h in v_horizons]
    q4_4on_ttft = [float(sc_q4["nope_indexer_4k_bg_on"][h]["ttft_s"]) for h in v_horizons]
    ax_a1.fill_between(v_seq_k[6:], q4_4on_ttft[6:], q4_full_ttft[6:], color=C_Q4_FULL, alpha=0.08, zorder=1)

    full_ttft = [float(sa_cfgs["full_attention"]["c1"][h]["ttft_s"]) for h in v_horizons]
    s4on_ttft = [float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"][h]["ttft_s"]) for h in v_horizons]
    ax_a1.fill_between(v_seq_k[6:], s4on_ttft[6:], full_ttft[6:], color=C_FULL_RED, alpha=0.10, zorder=2)

    for key, label, col, mk, ls, lw in q4_hero_curves:
        ys = [float(sc_q4[key][h]["ttft_s"]) for h in v_horizons]
        es = [float(sc_q4[key][h]["ttft_se_s"]) for h in v_horizons]
        ax_a1.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=3.9, capsize=2.1, capthick=0.85, elinewidth=0.9, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in v_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["ttft_s"]) for h in v_horizons]
        es = [float(c1[h]["ttft_se_s"]) for h in v_horizons]
        ax_a1.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.2, capsize=2.2, capthick=0.85, elinewidth=0.95, label=label, zorder=4,
        )

    qf256 = float(sc_q4["full_attention"]["256k"]["ttft_s"])
    q4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["ttft_s"])
    q1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["ttft_s"])
    f256 = sa_cfgs["full_attention"]["c1"]["256k"]
    s4on256 = sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]
    s4off256 = sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]
    s1off256 = sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]

    sp_4on = float(f256["ttft_s"]) / float(s4on256["ttft_s"])
    sp_4off = float(f256["ttft_s"]) / float(s4off256["ttft_s"])
    sp_1off = float(f256["ttft_s"]) / float(s1off256["ttft_s"])

    ax_a1.annotate(
        f"{qf256:.1f}s\n(Q4 Full)",
        xy=(256, qf256), xytext=(264, 108.5),
        fontsize=6.4, fontweight="bold", color=C_Q4_FULL, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_FULL, "lw": 0.8},
    )
    ax_a1.annotate(
        f"{q4on256:.1f}s / {q1off256:.1f}s\n({qf256/q4on256:.2f}× / {qf256/q1off256:.2f}×)",
        xy=(256, q4on256), xytext=(264, 83.5),
        fontsize=6.25, fontweight="bold", color=C_Q4_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.8},
    )
    ax_a1.annotate(
        f"{f256['ttft_s']:.1f}s\n(vLLM Full)",
        xy=(256, float(f256["ttft_s"])), xytext=(264, 62.5),
        fontsize=6.4, fontweight="bold", color=C_FULL_RED, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.8},
    )
    ax_a1.annotate(
        f"{s4on256['ttft_s']:.1f}s ({sp_4on:.2f}×)",
        xy=(256, float(s4on256["ttft_s"])), xytext=(264, 40.0),
        fontsize=6.35, fontweight="bold", color=C_NV_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.8},
    )
    ax_a1.annotate(
        f"{s4off256['ttft_s']:.1f}s / {s1off256['ttft_s']:.1f}s\n({sp_4off:.2f}× / {sp_1off:.2f}×)",
        xy=(256, float(s1off256["ttft_s"])), xytext=(264, 21.0),
        fontsize=6.2, fontweight="bold", color=C_TEAL, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.8},
    )

    ax_a1.set_title("A1. 1k→256k E2E TTFT (Linear X & Y) ↓", fontsize=9.7, pad=10)
    ax_a1.set_xticks([0, 64, 128, 192, 256])
    ax_a1.set_xticklabels(["0", "64k", "128k", "192k", "256k"], fontsize=8.1)
    ax_a1.set_xlim(-8, 382)
    ax_a1.set_ylim(0.0, 120.0)
    ax_a1.set_xlabel("Prompt Length (Linear Tokens, ±1σ SE)", fontsize=8.0, labelpad=6)
    ax_a1.set_ylabel("End-to-End TTFT (Seconds, Linear) ↓", fontsize=8.3)
    ax_a1.legend(
        loc="upper left",
        fontsize=6.05,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # Panel A2: 1k -> 256k E2E Prefilling Throughput (tok/s, Linear Y, BOTH NVFP4 & GGUF Q4_K_M!)
    for key, label, col, mk, ls, lw in v_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(c1[h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_a2.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.1, capsize=2.2, capthick=0.85, elinewidth=0.95, label=label, zorder=4,
        )
    for key, label, col, mk, ls, lw in q4_hero_curves:
        ys = [float(sc_q4[key][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(sc_q4[key][h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_a2.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=3.8, capsize=2.0, capthick=0.85, elinewidth=0.9, label=label, zorder=4,
        )

    f_p4 = float(sa_cfgs["full_attention"]["c1"]["4k"]["prefill_tok_per_s"]) / 1000.0
    f_p256 = float(f256["prefill_tok_per_s"]) / 1000.0
    drop_pct = 100.0 * (1.0 - f_p256 / f_p4)

    q_p8 = float(sc_q4["full_attention"]["8k"]["prefill_tok_per_s"]) / 1000.0
    q_p256 = float(sc_q4["full_attention"]["256k"]["prefill_tok_per_s"]) / 1000.0
    q_drop_pct = 100.0 * (1.0 - q_p256 / q_p8)

    d_f256 = float(f256["per_stream_decode_tps"])
    d_4on256 = float(s4on256["per_stream_decode_tps"])
    d_1off256 = float(s1off256["per_stream_decode_tps"])
    qd_f256 = float(sc_q4["full_attention"]["256k"]["decode_tok_per_s"])
    qd_4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["decode_tok_per_s"])
    qd_1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["decode_tok_per_s"])

    ax_a2.annotate(
        f"vLLM Full: -{drop_pct:.1f}%\n({f_p4:.1f}k→{f_p256:.2f}k)",
        xy=(8, f_p256), xytext=(4.55, 5.55),
        fontsize=6.5, fontweight="bold", color=C_FULL_RED, ha="center", va="center",
        arrowprops={"arrowstyle": "->", "color": C_FULL_RED, "lw": 0.9},
    )
    ax_a2.annotate(
        f"GGUF Full: -{q_drop_pct:.1f}% ({q_p256:.2f}k)",
        xy=(8, q_p256), xytext=(5.0, 2.25),
        fontsize=6.25, fontweight="bold", color=C_Q4_FULL, ha="center", va="center",
        arrowprops={"arrowstyle": "->", "color": C_Q4_FULL, "lw": 0.85},
    )
    ax_a2.text(
        0.025,
        0.025,
        "256k CUDAGraph Decode TPS (+vs Full):\n"
        f"• vLLM NVFP4: {d_f256:.1f}→{d_4on256:.1f}–{d_1off256:.1f} (+{100*(d_4on256/d_f256-1):.1f}%..+{100*(d_1off256/d_f256-1):.1f}%)\n"
        f"• GGUF Q4_K_M: {qd_f256:.1f}→{qd_4on256:.1f}–{qd_1off256:.1f} (+{100*(qd_4on256/qd_f256-1):.1f}%..+{100*(qd_1off256/qd_f256-1):.1f}%)",
        transform=ax_a2.transAxes,
        fontsize=6.2,
        ha="left",
        va="bottom",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#EFF6FF",
            "edgecolor": C_NV_4K,
            "linewidth": 0.8,
        },
    )

    ax_a2.set_title("A2. 1k→256k Prefill Speed (Linear Y) ↑", fontsize=9.7, pad=10)
    ax_a2.set_xticks(v_idx)
    ax_a2.set_xticklabels(v_horizons, fontsize=7.5, rotation=28, ha="right")
    ax_a2.set_xlim(-0.4, 8.55)
    ax_a2.set_ylim(0.0, 12.6)
    ax_a2.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_a2.set_yticklabels(["0", "2k", "4k", "6k", "8k", "10k", "12k"], fontsize=8.2)
    ax_a2.set_xlabel("Prompt Length (Tokens, ±1σ Repeat SE)", fontsize=8.0, labelpad=4)
    ax_a2.set_ylabel("Prefilling Throughput (tok/s, Linear) ↑", fontsize=8.3)

    # ------------------------------------------------------------------
    # Panel B: Horizontal Benchmark Comparison vs BF16 Full Attention (Ref ±1σ)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)

    mlcr_h = e3["mlcr_aa"]["horizontal_summary_score_pct"]
    mmmu_h = e3["mmmu_pro"]["horizontal_summary_score_pct"]
    ss_h = e3["screenspot_pro"]["horizontal_summary_score_pct"]
    r_vars = e2["variants"]
    r_bf16 = e2["bf16_reference_variants"]

    r128_bf_m, r128_bf_se = _ruler_cell_mean_sem(r_bf16["full_attention"]["128k"]["full"])
    r128_nvf_m, r128_nvf_se = _ruler_cell_mean_sem(r_vars["nvfp4_full_attention"]["128k"]["full"])
    r128_nv4_m, r128_nv4_se = _ruler_cell_mean_sem(r_vars["nvfp4_phase3_cmp_on_nvfp4"]["128k"]["4096"])
    r128_q4f_m, r128_q4f_se = _ruler_cell_mean_sem(r_vars["gguf_q4_full_attention"]["128k"]["full"])
    r128_q44_m, r128_q44_se = _ruler_cell_mean_sem(r_vars["gguf_q4_phase3_cmp_on_q4summary"]["128k"]["4096"])

    suites_b = [
        {
            "label": f"MLCR 94.4k\n(n=28, ±{_binom_se_pct(mlcr_h['bf16_full_attention'], 28):.1f}%)",
            "bf16": (mlcr_h["bf16_full_attention"], _binom_se_pct(mlcr_h["bf16_full_attention"], 28)),
            "nv_full": (mlcr_h["nvfp4"]["full"], _binom_se_pct(mlcr_h["nvfp4"]["full"], 28)),
            "nv_4k": (mlcr_h["nvfp4"]["4k_bg_on"], _binom_se_pct(mlcr_h["nvfp4"]["4k_bg_on"], 28)),
            "q4_full": (mlcr_h["gguf_q4_k_m"]["full"], _binom_se_pct(mlcr_h["gguf_q4_k_m"]["full"], 28)),
            "q4_4k": (mlcr_h["gguf_q4_k_m"]["4k_bg_on"], _binom_se_pct(mlcr_h["gguf_q4_k_m"]["4k_bg_on"], 28)),
        },
        {
            "label": f"MMMU Pro\n(n=60, ±{_binom_se_pct(mmmu_h['bf16_full_attention'], 60):.1f}%)",
            "bf16": (mmmu_h["bf16_full_attention"], _binom_se_pct(mmmu_h["bf16_full_attention"], 60)),
            "nv_full": (mmmu_h["nvfp4"]["full"], _binom_se_pct(mmmu_h["nvfp4"]["full"], 60)),
            "nv_4k": (mmmu_h["nvfp4"]["4k_bg_on"], _binom_se_pct(mmmu_h["nvfp4"]["4k_bg_on"], 60)),
            "q4_full": (mmmu_h["gguf_q4_k_m"]["full"], _binom_se_pct(mmmu_h["gguf_q4_k_m"]["full"], 60)),
            "q4_4k": (mmmu_h["gguf_q4_k_m"]["4k_bg_on"], _binom_se_pct(mmmu_h["gguf_q4_k_m"]["4k_bg_on"], 60)),
        },
        {
            "label": f"ScreenSpot-Pro\n(n=48, ±{_binom_se_pct(ss_h['bf16_full_attention'], 48):.1f}%)",
            "bf16": (ss_h["bf16_full_attention"], _binom_se_pct(ss_h["bf16_full_attention"], 48)),
            "nv_full": (ss_h["nvfp4"]["full"], _binom_se_pct(ss_h["nvfp4"]["full"], 48)),
            "nv_4k": (ss_h["nvfp4"]["4k_bg_on"], _binom_se_pct(ss_h["nvfp4"]["4k_bg_on"], 48)),
            "q4_full": (ss_h["gguf_q4_k_m"]["full"], _binom_se_pct(ss_h["gguf_q4_k_m"]["full"], 48)),
            "q4_4k": (ss_h["gguf_q4_k_m"]["4k_bg_on"], _binom_se_pct(ss_h["gguf_q4_k_m"]["4k_bg_on"], 48)),
        },
        {
            "label": "RULER 128k\n(n=13 subtasks)",
            "bf16": (r128_bf_m, r128_bf_se),
            "nv_full": (r128_nvf_m, r128_nvf_se),
            "nv_4k": (r128_nv4_m, r128_nv4_se),
            "q4_full": (r128_q4f_m, r128_q4f_se),
            "q4_4k": (r128_q44_m, r128_q44_se),
        },
    ]

    xb = np.arange(len(suites_b), dtype=float)
    bw_b = 0.155
    bar_series_b = [
        ("bf16", "BF16 Full Attention (Ref ±1σ)", C_BF16),
        ("nv_full", "NVFP4 Full Attention", C_NV_FULL),
        ("nv_4k", "NVFP4 + NoPE-Indexer 4k (Default)", C_NV_4K),
        ("q4_full", "GGUF Q4_K_M Full Attention", C_Q4_FULL),
        ("q4_4k", "GGUF Q4_K_M + NoPE-Indexer 4k (Default)", C_Q4_4K),
    ]
    offs_b = (np.arange(len(bar_series_b)) - (len(bar_series_b) - 1) / 2.0) * bw_b

    for gi, s_info in enumerate(suites_b):
        bf_m, bf_se = s_info["bf16"]
        ax_b.fill_between(
            [gi - 0.42, gi + 0.42],
            max(0.0, bf_m - bf_se),
            min(100.0, bf_m + bf_se),
            color=C_BF16,
            alpha=0.11,
            zorder=1,
        )
        ax_b.plot(
            [gi - 0.42, gi + 0.42],
            [bf_m, bf_m],
            color=C_BF16,
            linestyle=":",
            linewidth=1.1,
            alpha=0.85,
            zorder=2,
        )

    for (key, label, col), off in zip(bar_series_b, offs_b):
        vals = [s[key][0] for s in suites_b]
        ses = [s[key][1] for s in suites_b]
        yerr, hi_caps = _clipped_pct_yerr(vals, ses)
        bars = ax_b.bar(
            xb + off,
            vals,
            width=bw_b * 0.88,
            color=col,
            alpha=0.92,
            label=label,
            zorder=3,
        )
        ax_b.errorbar(
            xb + off,
            vals,
            yerr=yerr,
            fmt="none",
            ecolor=ERR_COLOR,
            elinewidth=1.15,
            capsize=2.8,
            capthick=1.0,
            zorder=5,
        )
        for rect, v, hi in zip(bars, vals, hi_caps):
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + hi + 2.0,
                f"{v:.1f}",
                fontsize=6.6,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    ax_b.set_title("B. Horizontal Benchmarks vs BF16 Full Attention (Ref ±1σ Band) ↑", pad=10)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([s["label"] for s in suites_b], fontsize=8.3)
    ax_b.set_xlabel("All 4-Bit & Sparse Scores Overlap BF16 Full Within ±1–1.5σ (Statistical Parity)", labelpad=6)
    ax_b.set_ylabel("Benchmark Accuracy (%) ± 1σ SE ↑")
    ax_b.set_ylim(0.0, 142.0)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    # Place legend cleanly in open upper-left headroom (zero overlap with ANY bar or label!):
    ax_b.legend(
        loc="upper left",
        ncol=2,
        fontsize=6.95,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.97,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel C: Nested Split — C1: Multi-Horizon RULER (16k→128k) | C2: 32k KL (262k tokens)
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.30)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    _style_ax(ax_c1)
    _style_ax(ax_c2)

    r_horizons = ["16k", "32k", "64k", "128k"]
    hx_c1 = np.arange(len(r_horizons), dtype=float)
    ruler_series = [
        (r_bf16["full_attention"], "full", "BF16 Full (Ref)", C_BF16, "o", "--", 2.0, -0.09),
        (r_vars["nvfp4_phase3_cmp_on_nvfp4"], "4096", "NVFP4 4k (Default)", C_NV_4K, "s", "-", 2.3, -0.045),
        (r_vars["gguf_q4_phase3_cmp_on_q4summary"], "4096", "GGUF Q4 4k (Default)", C_Q4_4K, "D", "-", 2.2, 0.0),
        (r_vars["nvfp4_phase3_cmp_on_nvfp4"], "1024", "NVFP4 1k (Extreme)", C_NV_1K, "^", "-.", 1.9, 0.045),
        (r_vars["gguf_q4_phase3_cmp_on_q4summary"], "1024", "GGUF Q4 1k (Extreme)", C_Q4_1K, "v", "-.", 1.9, 0.09),
    ]
    for vmap, bkey, label, col, mk, ls, lw, dx in ruler_series:
        ms, ses = zip(*(_ruler_cell_mean_sem(vmap[h][bkey]) for h in r_horizons))
        yerr, _ = _clipped_pct_yerr(list(ms), list(ses))
        ax_c1.errorbar(
            hx_c1 + dx,
            ms,
            yerr=yerr,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.0,
            capsize=2.6,
            capthick=0.95,
            elinewidth=1.05,
            label=label,
            zorder=4,
        )

    ax_c1.set_title("C1. RULER 16k→128k (n=13/pt, ±1σ) ↑", fontsize=9.9, pad=10)
    ax_c1.set_xticks(hx_c1)
    ax_c1.set_xticklabels(["16k", "32k", "64k", "128k"], fontsize=8.5)
    ax_c1.set_xlabel("Context Horizon (n=13 Subtasks Each)", fontsize=8.3, labelpad=6)
    ax_c1.set_ylabel("RULER Accuracy (%) ± 1σ SEM ↑", fontsize=8.5)
    ax_c1.set_ylim(72.0, 104.5)
    ax_c1.set_yticks([75, 80, 85, 90, 95, 100])
    ax_c1.legend(
        loc="lower left",
        fontsize=6.65,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    kl_data = e2["heldout_32k_kl"]
    kl_budgets = ["16384", "8192", "4096", "2048", "1024"]
    kx_c2 = np.arange(len(kl_budgets), dtype=float)
    kl_ticks = ["16k", "8k", "4k", "2k", "1k"]

    intra = kl_data["intra_backbone_sparse_kl"]
    floor = kl_data["dense_quantization_floor_vs_bf16"]
    bf16_kl = kl_data["bf16_reference_kl"]["phase3_fp8pack_cmp_on_nvfp4"]

    nv_floor = float(floor["nvfp4_full_attention"]["mean_softcapped_full_kl"])
    q4_floor = float(floor["gguf_q4_full_attention"]["mean_softcapped_full_kl"])

    ax_c2.axhline(
        nv_floor,
        color=C_NV_FULL,
        linestyle=":",
        linewidth=1.5,
        label=f"NVFP4 Dense Floor ({nv_floor:.4f})",
        zorder=2,
    )
    ax_c2.axhline(
        q4_floor,
        color=C_Q4_FULL,
        linestyle=":",
        linewidth=1.5,
        label=f"GGUF Q4 Dense Floor ({q4_floor:.4f})",
        zorder=2,
    )

    kl_curves = [
        (bf16_kl, "BF16 + NoPE-Indexer (Ref)", C_BF16, "o", "--", 2.0, -0.06),
        (intra["gguf_q4_phase3_cmp_on_q4summary"], "GGUF Q4 Intra-KL (INT4 Cache)", C_Q4_4K, "D", "-", 2.3, 0.0),
        (intra["nvfp4_phase3_cmp_on_nvfp4"], "NVFP4 Intra-KL (FP4 Cache)", C_NV_4K, "s", "-", 2.3, 0.06),
    ]
    for dmap, label, col, mk, ls, lw, dx in kl_curves:
        ms, ses = zip(*(_kl_mean_and_sem(dmap[b]) for b in kl_budgets))
        lo = [min(m * 0.72, s) for m, s in zip(ms, ses)]
        hi = list(ses)
        ax_c2.errorbar(
            kx_c2 + dx,
            ms,
            yerr=[lo, hi],
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=4.8,
            capsize=2.4,
            capthick=0.9,
            elinewidth=1.0,
            label=label,
            zorder=4,
        )
        ax_c2.fill_between(
            kx_c2 + dx,
            [max(0.0005, m - l) for m, l in zip(ms, lo)],
            [m + h for m, h in zip(ms, hi)],
            color=col,
            alpha=0.10,
            zorder=2,
        )

    ax_c2.text(
        0.03,
        0.97,
        f"262,144-Token Dense Floor:\n"
        f"Q4_K_M ({q4_floor:.4f}) is {nv_floor / q4_floor:.2f}× lower\n"
        f"than W4A4 NVFP4 ({nv_floor:.4f})",
        transform=ax_c2.transAxes,
        fontsize=6.85,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FFF7ED",
            "edgecolor": C_Q4_4K,
            "linewidth": 0.85,
        },
    )

    ax_c2.set_yscale("log")
    ax_c2.set_title("C2. 32k Sparse KL (n=8, 262k tok, ±1σ) ↓", fontsize=9.9, pad=10)
    ax_c2.set_xticks(kx_c2)
    ax_c2.set_xticklabels(kl_ticks, fontsize=8.5)
    ax_c2.set_xlabel("Active Token Budget (4 Families, n=8)", fontsize=8.3, labelpad=6)
    ax_c2.set_ylabel("Softcapped Logit KL [log] ↓", fontsize=8.5)
    ax_c2.set_ylim(0.0009, 0.55)
    ax_c2.legend(
        loc="lower right",
        fontsize=6.25,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel D: Extreme 1k (1,024 Budget) Background Summary ON vs OFF (±1σ SE)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    _style_ax(ax_d)

    r4_nv_on_m, r4_nv_on_se = _ruler_4len_mean_sem(r_vars["nvfp4_phase3_cmp_on_nvfp4"], "1024")
    r4_nv_off_m, r4_nv_off_se = _ruler_4len_mean_sem(r_vars["nvfp4_phase3_cmp_off_nvfp4"], "1024")
    r4_q4_on_m, r4_q4_on_se = _ruler_4len_mean_sem(r_vars["gguf_q4_phase3_cmp_on_q4summary"], "1024")
    r4_q4_off_m, r4_q4_off_se = _ruler_4len_mean_sem(r_vars["gguf_q4_phase3_cmp_off_q4summary"], "1024")

    suites_d = [
        {
            "label": "MMMU Pro\n(n=60)",
            "nv_on": (mmmu_h["nvfp4"]["1k_bg_on"], _binom_se_pct(mmmu_h["nvfp4"]["1k_bg_on"], 60)),
            "nv_off": (mmmu_h["nvfp4"]["1k_bg_off"], _binom_se_pct(mmmu_h["nvfp4"]["1k_bg_off"], 60)),
            "q4_on": (mmmu_h["gguf_q4_k_m"]["1k_bg_on"], _binom_se_pct(mmmu_h["gguf_q4_k_m"]["1k_bg_on"], 60)),
            "q4_off": (mmmu_h["gguf_q4_k_m"]["1k_bg_off"], _binom_se_pct(mmmu_h["gguf_q4_k_m"]["1k_bg_off"], 60)),
        },
        {
            "label": "ScreenSpot-Pro\n(n=48)",
            "nv_on": (ss_h["nvfp4"]["1k_bg_on"], _binom_se_pct(ss_h["nvfp4"]["1k_bg_on"], 48)),
            "nv_off": (ss_h["nvfp4"]["1k_bg_off"], _binom_se_pct(ss_h["nvfp4"]["1k_bg_off"], 48)),
            "q4_on": (ss_h["gguf_q4_k_m"]["1k_bg_on"], _binom_se_pct(ss_h["gguf_q4_k_m"]["1k_bg_on"], 48)),
            "q4_off": (ss_h["gguf_q4_k_m"]["1k_bg_off"], _binom_se_pct(ss_h["gguf_q4_k_m"]["1k_bg_off"], 48)),
        },
        {
            "label": "MLCR 94.4k\n(n=28)",
            "nv_on": (mlcr_h["nvfp4"]["1k_bg_on"], _binom_se_pct(mlcr_h["nvfp4"]["1k_bg_on"], 28)),
            "nv_off": (mlcr_h["nvfp4"]["1k_bg_off"], _binom_se_pct(mlcr_h["nvfp4"]["1k_bg_off"], 28)),
            "q4_on": (mlcr_h["gguf_q4_k_m"]["1k_bg_on"], _binom_se_pct(mlcr_h["gguf_q4_k_m"]["1k_bg_on"], 28)),
            "q4_off": (mlcr_h["gguf_q4_k_m"]["1k_bg_off"], _binom_se_pct(mlcr_h["gguf_q4_k_m"]["1k_bg_off"], 28)),
        },
        {
            "label": "RULER 4-Len\n(n=52 subtasks)",
            "nv_on": (r4_nv_on_m, r4_nv_on_se),
            "nv_off": (r4_nv_off_m, r4_nv_off_se),
            "q4_on": (r4_q4_on_m, r4_q4_on_se),
            "q4_off": (r4_q4_off_m, r4_q4_off_se),
        },
    ]

    xd = np.arange(len(suites_d), dtype=float)
    bw_d = 0.185
    bar_series_d = [
        ("nv_on", "NVFP4 @ 1k — Background Summary ON", C_NV_4K),
        ("nv_off", "NVFP4 @ 1k — Background Summary OFF", C_TEAL),
        ("q4_on", "GGUF Q4_K_M @ 1k — Background Summary ON", C_Q4_1K),
        ("q4_off", "GGUF Q4_K_M @ 1k — Background Summary OFF", C_Q4_4K),
    ]
    offs_d = (np.arange(len(bar_series_d)) - (len(bar_series_d) - 1) / 2.0) * bw_d

    for (key, label, col), off in zip(bar_series_d, offs_d):
        vals = [s[key][0] for s in suites_d]
        ses = [s[key][1] for s in suites_d]
        yerr, hi_caps = _clipped_pct_yerr(vals, ses)
        bars = ax_d.bar(
            xd + off,
            vals,
            width=bw_d * 0.86,
            color=col,
            alpha=0.92,
            label=label,
            zorder=3,
        )
        ax_d.errorbar(
            xd + off,
            vals,
            yerr=yerr,
            fmt="none",
            ecolor=ERR_COLOR,
            elinewidth=1.15,
            capsize=2.9,
            capthick=1.0,
            zorder=5,
        )
        for rect, v, hi in zip(bars, vals, hi_caps):
            ax_d.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + hi + 2.0,
                f"{v:.1f}",
                fontsize=6.7,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    dif_nv_on = float(intra["nvfp4_phase3_cmp_on_nvfp4"]["1024"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    dif_nv_off = float(intra["nvfp4_phase3_cmp_off_nvfp4"]["1024"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    dif_q4_on = float(intra["gguf_q4_phase3_cmp_on_q4summary"]["1024"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    dif_q4_off = float(intra["gguf_q4_phase3_cmp_off_q4summary"]["1024"]["by_family_kl"]["diffuse_long_doc_aggregation"])
    nv_pct_drop = 100.0 * (dif_nv_off - dif_nv_on) / dif_nv_off
    q4_pct_drop = 100.0 * (dif_q4_off - dif_q4_on) / dif_q4_off

    # Top strip: diffuse-doc KL note (y in [136, 152]) + legend right below it (y in [115, 133]) — zero bar overlap!
    ax_d.text(
        0.02,
        0.975,
        f"32k Diffuse-Doc KL @ 1k: BG ON cuts KL -{nv_pct_drop:.1f}% on NVFP4 ({dif_nv_on:.4f} vs {dif_nv_off:.4f}) & "
        f"-{q4_pct_drop:.1f}% on GGUF Q4 ({dif_q4_on:.4f} vs {dif_q4_off:.4f})  •  BG OFF gives 100% to exact P=16 pages",
        transform=ax_d.transAxes,
        fontsize=6.75,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#F5F3FF",
            "edgecolor": C_Q4_1K,
            "linewidth": 0.85,
        },
    )

    ax_d.set_title("D. Extreme 1k (1,024 Budget): Background Summary ON vs OFF (±1σ SE) ↑", pad=10)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([s["label"] for s in suites_d], fontsize=8.5)
    ax_d.set_xlabel("Same 68.38 MiB Checkpoint Toggled via MUSE_SPARSE_BACKGROUND_SUMMARY=1|0", labelpad=6)
    ax_d.set_ylabel("Accuracy (%) ± 1σ SE ↑")
    ax_d.set_ylim(0.0, 146.0)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.885),
        ncol=2,
        fontsize=6.85,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.97,
        edgecolor=SPINE_COLOR,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# 2. All-Linear End-to-End Speed & 3-Way SWA/Global/MLP Breakdown Figure
#    (`assets/nope_indexer_e2e_speed_and_breakdown.png`)
# ==============================================================================


def render_e2e_speed_and_breakdown_chart(e2e: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(20.8, 14.4), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.39,
        wspace=0.20,
        top=0.862,
        bottom=0.064,
        left=0.052,
        right=0.980,
    )

    sa_cfgs = e2e["suite_a_vllm_1k_256k"]["configs"]
    sb_nv = e2e["suite_b_dual_engine_1k_128k"]["backbones"]["nvfp4"]["modes"]
    sb_q4 = e2e["suite_b_dual_engine_1k_128k"]["backbones"]["gguf_q4_k_m"]["modes"]
    sc_q4 = e2e["suite_c_gguf_q4_e2e_1k_256k"]["modes"]

    fig.suptitle(
        "Muse-Glimmer-1.5-30B + NoPE-Indexer: All-Linear 1k→256k E2E Speed (NVFP4 & GGUF Q4_K_M) & 39-SWA Breakdown",
        fontsize=14.6,
        fontweight="bold",
        y=0.970,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.918,
        "Single 32.6 GiB RTX 5090 (Blackwell)  •  Production vLLM V1 + FULL CUDAGraph (NVFP4, 1k→256k) & Static-KV 52-Layer CUDAGraph (GGUF Q4_K_M, 1k→256k, Peak 21.7 GiB)\n"
        "Identical 68.38 MiB FP8 NoPE-Indexer (0 Retraining)  •  78 MiB Bounded SWA-2048  •  4-Bit Index Cache (58.5 MiB @ 128k)  •  100% Linear Y-Axes  •  All Error Bars: ±1σ SE",
        ha="center",
        va="center",
        fontsize=8.8,
        linespacing=1.38,
        color=TEXT_MUTED,
    )

    v_horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k"]
    v_seq_k = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256], dtype=float)
    v_idx = np.arange(len(v_horizons), dtype=float)

    d_horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    d_idx = np.arange(len(d_horizons), dtype=float)

    # ------------------------------------------------------------------
    # Panel A: End-to-End TTFT (Seconds, Linear X & Linear Y, 1k -> 256k BOTH Engines!)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)

    q4_ttft_curves = [
        ("full_attention", "GGUF Q4_K_M Full Attention (1k→256k)", C_Q4_FULL, "o", "--", 2.2),
        ("nope_indexer_4k_bg_on", "GGUF Q4_K_M + NoPE 4k (BG ON, Default)", C_Q4_4K, "s", "-", 2.3),
        ("nope_indexer_4k_bg_off", "GGUF Q4_K_M + NoPE 4k (BG OFF)", C_Q4_4K_OFF, "D", "-.", 1.9),
        ("nope_indexer_1k_bg_off", "GGUF Q4_K_M + NoPE 1k (BG OFF, Extreme)", C_Q4_1K, "^", ":", 2.0),
    ]
    v_ttft_curves = [
        ("full_attention", "vLLM (NVFP4) Full Attention (1k→256k)", C_FULL_RED, "o", "--", 2.5),
        ("nope_indexer_4k_bg_on", "vLLM + NoPE-Indexer 4k (BG ON, Default)", C_NV_4K, "s", "-", 2.6),
        ("nope_indexer_4k_bg_off", "vLLM + NoPE-Indexer 4k (BG OFF)", C_TEAL, "D", "-.", 2.1),
        ("nope_indexer_1k_bg_off", "vLLM + NoPE-Indexer 1k (BG OFF, Extreme)", C_NV_1K, "^", ":", 2.1),
    ]

    q4_full_y = [float(sc_q4["full_attention"][h]["ttft_s"]) for h in v_horizons]
    q4_4on_y = [float(sc_q4["nope_indexer_4k_bg_on"][h]["ttft_s"]) for h in v_horizons]
    ax_a.fill_between(v_seq_k[6:], q4_4on_y[6:], q4_full_y[6:], color=C_Q4_FULL, alpha=0.08, zorder=1)

    v_full_y = [float(sa_cfgs["full_attention"]["c1"][h]["ttft_s"]) for h in v_horizons]
    v_4on_y = [float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"][h]["ttft_s"]) for h in v_horizons]
    ax_a.fill_between(v_seq_k[6:], v_4on_y[6:], v_full_y[6:], color=C_FULL_RED, alpha=0.09, zorder=1)

    for key, label, col, mk, ls, lw in q4_ttft_curves:
        ys = [float(sc_q4[key][h]["ttft_s"]) for h in v_horizons]
        es = [float(sc_q4[key][h]["ttft_se_s"]) for h in v_horizons]
        ax_a.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.5, capsize=2.5, capthick=0.9, elinewidth=1.0, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in v_ttft_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["ttft_s"]) for h in v_horizons]
        es = [float(c1[h]["ttft_se_s"]) for h in v_horizons]
        ax_a.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.8, capsize=2.6, capthick=0.95, elinewidth=1.05, label=label, zorder=4,
        )

    # Non-overlapping right-margin endpoint annotations at 256k for BOTH engines:
    qf256 = float(sc_q4["full_attention"]["256k"]["ttft_s"])
    q4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["ttft_s"])
    q4off256 = float(sc_q4["nope_indexer_4k_bg_off"]["256k"]["ttft_s"])
    q1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["ttft_s"])

    vf256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["ttft_s"])
    v4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["ttft_s"])
    v4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["ttft_s"])
    v1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["ttft_s"])

    ax_a.text(261, qf256, f"GGUF Full: {qf256:.1f}s", fontsize=7.3, fontweight="bold", color=C_Q4_FULL, va="center", ha="left")
    ax_a.annotate(
        f"GGUF 4k ON: {q4on256:.1f}s ({qf256/q4on256:.2f}×)",
        xy=(256, q4on256), xytext=(261, 86.5),
        fontsize=7.0, fontweight="bold", color=C_Q4_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.85},
    )
    ax_a.annotate(
        f"GGUF 4k/1k OFF: {q4off256:.1f}s / {q1off256:.1f}s ({qf256/q1off256:.2f}×)",
        xy=(256, q1off256), xytext=(261, 76.5),
        fontsize=6.7, fontweight="bold", color=C_Q4_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_1K, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM Full: {vf256:.1f}s",
        xy=(256, vf256), xytext=(261, 64.0),
        fontsize=7.3, fontweight="bold", color=C_FULL_RED, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 4k ON: {v4on256:.1f}s ({vf256/v4on256:.2f}×)",
        xy=(256, v4on256), xytext=(261, 41.5),
        fontsize=7.0, fontweight="bold", color=C_NV_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 4k OFF: {v4off256:.1f}s ({vf256/v4off256:.2f}×)",
        xy=(256, v4off256), xytext=(261, 31.5),
        fontsize=7.0, fontweight="bold", color=C_TEAL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 1k OFF: {v1off256:.1f}s ({vf256/v1off256:.2f}×)",
        xy=(256, v1off256), xytext=(261, 21.5),
        fontsize=7.0, fontweight="bold", color=C_NV_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.85},
    )

    ax_a.text(
        0.44,
        0.035,
        f"256k E2E TTFT Savings (O(N²) Parabolas vs O(N) Rays):\n"
        f"• vLLM NVFP4: -{vf256-v4on256:.1f}s to -{vf256-v1off256:.1f}s ({vf256/v4on256:.2f}×–{vf256/v1off256:.2f}×)\n"
        f"• GGUF Q4_K_M: -{qf256-q4on256:.1f}s to -{qf256-q1off256:.1f}s ({qf256/q4on256:.2f}×–{qf256/q1off256:.2f}×)",
        transform=ax_a.transAxes,
        fontsize=6.9,
        ha="left",
        va="bottom",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": C_NV_4K, "linewidth": 0.85},
    )

    ax_a.set_title("A. End-to-End TTFT (1k→256k, Linear X & Y — Lower Is Better) ↓", pad=10)
    ax_a.set_xticks([0, 32, 64, 128, 192, 256])
    ax_a.set_xticklabels(["0", "32k", "64k", "128k", "192k", "256k"], fontsize=8.8)
    ax_a.set_xlim(-6, 354)
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_xlabel("Prompt Length (Linear Tokens; Error Bars: ±1σ Repeat SE)", labelpad=6)
    ax_a.set_ylabel("End-to-End TTFT (Seconds, Linear) ↓")
    ax_a.legend(
        loc="upper left",
        fontsize=6.65,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel B: End-to-End Prefilling Throughput (tok/s, Linear Y, 1k -> 256k BOTH Engines!)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)

    for key, label, col, mk, ls, lw in v_ttft_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(c1[h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_b.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.8, capsize=2.6, capthick=0.95, elinewidth=1.05, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in q4_ttft_curves:
        ys = [float(sc_q4[key][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(sc_q4[key][h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_b.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.4, capsize=2.4, capthick=0.9, elinewidth=1.0, label=label, zorder=4,
        )

    vp_f4 = float(sa_cfgs["full_attention"]["c1"]["4k"]["prefill_tok_per_s"]) / 1000.0
    vp_f256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    drop_v = 100.0 * (1.0 - vp_f256 / vp_f4)

    qp_f8 = float(sc_q4["full_attention"]["8k"]["prefill_tok_per_s"]) / 1000.0
    qp_f256 = float(sc_q4["full_attention"]["256k"]["prefill_tok_per_s"]) / 1000.0
    qp_4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["prefill_tok_per_s"]) / 1000.0
    qp_1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["prefill_tok_per_s"]) / 1000.0
    drop_q = 100.0 * (1.0 - qp_f256 / qp_f8)

    ax_b.annotate(
        f"vLLM 1k OFF: {vp_1off256:.2f}k ({vp_1off256/vp_f256:.2f}×)",
        xy=(8, vp_1off256), xytext=(8.20, 9.70),
        fontsize=7.0, fontweight="bold", color=C_NV_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM 4k OFF: {vp_4off256:.2f}k ({vp_4off256/vp_f256:.2f}×)",
        xy=(8, vp_4off256), xytext=(8.20, 8.55),
        fontsize=7.0, fontweight="bold", color=C_TEAL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM 4k ON: {vp_4on256:.2f}k ({vp_4on256/vp_f256:.2f}×)",
        xy=(8, vp_4on256), xytext=(8.20, 7.45),
        fontsize=7.0, fontweight="bold", color=C_NV_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM Full: {vp_f256:.2f}k (-{drop_v:.1f}%)",
        xy=(8, vp_f256), xytext=(8.20, 4.55),
        fontsize=7.1, fontweight="bold", color=C_FULL_RED, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.85},
    )
    ax_b.annotate(
        f"GGUF Sparse: {qp_4on256:.2f}k–{qp_1off256:.2f}k\n({qp_4on256/qp_f256:.2f}×–{qp_1off256/qp_f256:.2f}×)",
        xy=(8, qp_4on256), xytext=(8.20, 3.25),
        fontsize=6.7, fontweight="bold", color=C_Q4_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.85},
    )
    ax_b.annotate(
        f"GGUF Full: {qp_f256:.2f}k (-{drop_q:.1f}%)",
        xy=(8, qp_f256), xytext=(8.20, 2.00),
        fontsize=6.9, fontweight="bold", color=C_Q4_FULL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_FULL, "lw": 0.85},
    )

    ax_b.text(
        0.025,
        0.48,
        f"Full Attention collapses -{drop_v:.1f}% on vLLM ({vp_f4:.2f}k → {vp_f256:.2f}k) & -{drop_q:.1f}% on GGUF ({qp_f8:.2f}k → {qp_f256:.2f}k)\n"
        f"NoPE-Indexer holds flat O(N) plateaus to 256k ({vp_4on256:.2f}k–{vp_1off256:.2f}k vLLM; {qp_4on256:.2f}k–{qp_1off256:.2f}k GGUF)",
        transform=ax_b.transAxes,
        fontsize=7.0,
        ha="left",
        va="center",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": C_FULL_RED, "linewidth": 0.85},
    )

    ax_b.set_title("B. End-to-End Prefilling Throughput (1k→256k, Linear Y — Higher Is Better) ↑", pad=10)
    ax_b.set_xticks(v_idx)
    ax_b.set_xticklabels(v_horizons, fontsize=8.7)
    ax_b.set_xlim(-0.35, 10.75)
    ax_b.set_ylim(0.0, 12.6)
    ax_b.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_b.set_yticklabels(["0", "2k", "4k", "6k", "8k", "10k", "12k"], fontsize=8.6)
    ax_b.set_xlabel("Prompt Length (Tokens; Error Bars: ±1σ Repeat SE)", labelpad=6)
    ax_b.set_ylabel("Prefilling Throughput (tok/s, Linear) ↑")
    ax_b.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.45,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel C: Nested End-to-End 52-Layer CUDAGraph Decode TPS (Linear Y, Higher Is Better)
    #   C1: Single-Stream c=1 (1k -> 256k): BOTH vLLM NVFP4 (58-75) & GGUF Q4_K_M (49-56)!
    #   C2: Multi-Stream Concurrent Aggregate Decode TPS (vLLM c=4 & c=2)
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.44, 1.0], wspace=0.25)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    _style_ax(ax_c1)
    _style_ax(ax_c2)

    c_series = [
        ("full_attention", "vLLM Full", C_FULL_RED, "o", "--", 2.2),
        ("nope_indexer_4k_bg_on", "vLLM 4k ON", C_NV_4K, "s", "-", 2.2),
        ("nope_indexer_4k_bg_off", "vLLM 4k OFF", C_TEAL, "D", "-.", 1.95),
        ("nope_indexer_1k_bg_on", "vLLM 1k ON", C_NV_1K_ON, "P", ":", 1.8),
        ("nope_indexer_1k_bg_off", "vLLM 1k OFF", C_NV_1K, "^", "-", 1.95),
    ]
    c_q4_series = [
        ("full_attention", "GGUF Full", C_Q4_FULL, "o", "--", 2.0),
        ("nope_indexer_4k_bg_on", "GGUF 4k ON", C_Q4_4K, "s", "-", 2.1),
        ("nope_indexer_4k_bg_off", "GGUF 4k OFF", C_Q4_4K_OFF, "D", "-.", 1.75),
        ("nope_indexer_1k_bg_off", "GGUF 1k OFF", C_Q4_1K, "^", ":", 1.9),
    ]

    for key, label, col, mk, ls, lw in c_series:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["per_stream_decode_tps"]) for h in v_horizons]
        es = [float(c1[h]["per_stream_decode_tps_se"]) for h in v_horizons]
        ax_c1.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.1, capsize=2.2, capthick=0.85, elinewidth=0.95, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in c_q4_series:
        ys = [float(sc_q4[key][h]["decode_tok_per_s"]) for h in v_horizons]
        es = [float(sc_q4[key][h]["decode_tok_per_s_se"]) for h in v_horizons]
        ax_c1.errorbar(
            v_idx, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=3.9, capsize=2.1, capthick=0.85, elinewidth=0.9, label=label, zorder=4,
        )

    # Annotate 1k -> 2k SWA-2048 saturation step & crossover markers:
    f_d1 = float(sa_cfgs["full_attention"]["c1"]["1k"]["per_stream_decode_tps"])
    f_d2 = float(sa_cfgs["full_attention"]["c1"]["2k"]["per_stream_decode_tps"])
    ax_c1.annotate(
        f"39-SWA-2048 saturates\n({f_d1:.1f} → {f_d2:.1f} tok/s)",
        xy=(1.0, f_d2), xytext=(2.25, 75.5),
        fontsize=6.5, fontweight="bold", color=C_BF16, ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ECFDF5", "edgecolor": C_BF16, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": C_BF16, "lw": 0.9},
    )

    ax_c1.plot([6.0, 6.0], [58.2, 74.5], color=C_NV_4K, linestyle=":", linewidth=1.1, alpha=0.65, zorder=2)
    ax_c1.text(6.10, 71.8, "vLLM ≥64k:\nSparse > Full", fontsize=6.35, fontweight="bold", color=C_NV_4K, ha="left", va="center")

    d_f256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["per_stream_decode_tps"])
    d_4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["per_stream_decode_tps"])
    d_4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["per_stream_decode_tps"])
    d_1on256 = float(sa_cfgs["nope_indexer_1k_bg_on"]["c1"]["256k"]["per_stream_decode_tps"])
    d_1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["per_stream_decode_tps"])

    qd_f256 = float(sc_q4["full_attention"]["256k"]["decode_tok_per_s"])
    qd_4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["decode_tok_per_s"])
    qd_1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["decode_tok_per_s"])

    ax_c1.annotate(
        f"{d_1off256:.1f}/{d_4off256:.1f} (+{100*(d_1off256/d_f256-1):.1f}%)",
        xy=(8.0, d_1off256), xytext=(8.28, 68.0),
        fontsize=6.25, fontweight="bold", color=C_NV_1K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{d_4on256:.1f} (+{100*(d_4on256/d_f256-1):.1f}%)",
        xy=(8.0, d_4on256), xytext=(8.28, 64.2),
        fontsize=6.25, fontweight="bold", color=C_NV_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{d_1on256:.1f} (+{100*(d_1on256/d_f256-1):.1f}%)",
        xy=(8.0, d_1on256), xytext=(8.28, 60.8),
        fontsize=6.15, fontweight="bold", color=C_NV_1K_ON, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K_ON, "lw": 0.75},
    )
    ax_c1.text(8.28, 57.8, f"{d_f256:.1f} (vLLM Full)", fontsize=6.3, fontweight="bold", color=C_FULL_RED, ha="left", va="center")

    ax_c1.annotate(
        f"{qd_1off256:.1f}/{qd_4on256:.1f}\n(+{100*(qd_1off256/qd_f256-1):.1f}% / +{100*(qd_4on256/qd_f256-1):.1f}%)",
        xy=(8.0, qd_1off256), xytext=(8.28, 52.8),
        fontsize=6.1, fontweight="bold", color=C_Q4_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{qd_f256:.1f} (GGUF Full)",
        xy=(8.0, qd_f256), xytext=(8.28, 47.2),
        fontsize=6.25, fontweight="bold", color=C_Q4_FULL, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_FULL, "lw": 0.75},
    )

    ax_c1.set_title("C1. 1k→256k CUDAGraph Decode TPS (c=1) ↑", fontsize=9.7, pad=10)
    ax_c1.set_xticks(v_idx)
    ax_c1.set_xticklabels(v_horizons, fontsize=7.6, rotation=25, ha="right")
    ax_c1.set_xlim(-0.35, 11.45)
    ax_c1.set_ylim(38.0, 79.2)
    ax_c1.set_yticks([40, 45, 50, 55, 60, 65, 70, 75])
    ax_c1.set_xlabel("Context Length (Tokens, ±1σ SE; 32-Tok Truncated Q4)", fontsize=7.9, labelpad=4)
    ax_c1.set_ylabel("CUDAGraph Decode TPS (tok/s, Linear) ↑", fontsize=8.4)
    ax_c1.legend(
        loc="lower left",
        ncol=3,
        fontsize=5.75,
        columnspacing=0.75,
        handlelength=1.6,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # Panel C2: Concurrent Multi-Stream Aggregate Decode TPS (c=4 & c=2, Linear Y)
    conc_keys = ["16k_c4", "32k_c4", "64k_c4", "128k_c2"]
    conc_labels = ["16k\n(c=4)", "32k\n(c=4)", "64k\n(c=4)", "128k\n(c=2)"]
    xc2 = np.arange(len(conc_keys), dtype=float)
    bw_c2 = 0.155
    offs_c2 = (np.arange(len(c_series)) - (len(c_series) - 1) / 2.0) * bw_c2

    for (key, label, col, _mk, _ls, _lw), off in zip(c_series, offs_c2):
        conc = sa_cfgs[key]["concurrent"]
        vals = [float(conc[ck]["aggregate_decode_tps"]) for ck in conc_keys]
        ses = [float(conc[ck]["aggregate_decode_tps_se"]) for ck in conc_keys]
        bars = ax_c2.bar(
            xc2 + off,
            vals,
            width=bw_c2 * 0.88,
            color=col,
            alpha=0.92,
            label=label,
            zorder=3,
        )
        ax_c2.errorbar(
            xc2 + off,
            vals,
            yerr=ses,
            fmt="none",
            ecolor=ERR_COLOR,
            elinewidth=1.05,
            capsize=2.2,
            capthick=0.9,
            zorder=5,
        )
        for rect, v, s in zip(bars, vals, ses):
            ax_c2.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + s + 8.5,
                f"{v:.0f}",
                fontsize=6.2,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    c64_f = float(sa_cfgs["full_attention"]["concurrent"]["64k_c4"]["aggregate_decode_tps"])
    c64_4off = float(sa_cfgs["nope_indexer_4k_bg_off"]["concurrent"]["64k_c4"]["aggregate_decode_tps"])
    c128_f = float(sa_cfgs["full_attention"]["concurrent"]["128k_c2"]["aggregate_decode_tps"])
    c128_1off = float(sa_cfgs["nope_indexer_1k_bg_off"]["concurrent"]["128k_c2"]["aggregate_decode_tps"])

    ax_c2.text(
        2.0,
        294.0,
        f"+{100*(c64_4off/c64_f-1):.1f}% vs Full\n({c64_4off:.1f} vs {c64_f:.1f})",
        fontsize=6.55,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F0FDFA", "edgecolor": C_TEAL, "linewidth": 0.8},
    )
    ax_c2.text(
        3.0,
        172.0,
        f"+{100*(c128_1off/c128_f-1):.1f}% vs Full\n({c128_1off:.1f} vs {c128_f:.1f})",
        fontsize=6.55,
        fontweight="bold",
        color=C_NV_1K,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EFF6FF", "edgecolor": C_NV_1K, "linewidth": 0.8},
    )

    ax_c2.text(
        0.03,
        0.965,
        "Bar colors match C1 legend (Full / 4k ON / 4k OFF / 1k ON / 1k OFF)",
        transform=ax_c2.transAxes,
        fontsize=6.1,
        color=TEXT_MUTED,
        ha="left",
        va="top",
    )

    ax_c2.set_title("C2. Concurrent Aggregate Decode TPS ↑", fontsize=9.8, pad=10)
    ax_c2.set_xticks(xc2)
    ax_c2.set_xticklabels(conc_labels, fontsize=8.3)
    ax_c2.set_xlabel("vLLM Multi-Stream Regime (±1σ SE)", fontsize=8.3, labelpad=4)
    ax_c2.set_ylabel("Aggregate Decode TPS (tok/s, Linear) ↑", fontsize=8.4)
    ax_c2.set_ylim(0.0, 368.0)
    ax_c2.set_yticks([0, 50, 100, 150, 200, 250, 300])

    # ------------------------------------------------------------------
    # Panel D: 39-Layer SWA-2048 vs 13-Layer Global vs 52-Layer MLP Breakdown
    #   D1: NVFP4 Prefill Component Scaling (1k -> 128k, Linear Seconds, ±1σ SE)
    #   D2: 128k Prefill (NVFP4 vs GGUF Q4_K_M) & Decode 3-Way Share Breakdown (0–100%)
    # ------------------------------------------------------------------
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.10, 1.15], wspace=0.24)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])
    _style_ax(ax_d1)
    _style_ax(ax_d2)

    def _comp_s_and_se(mode_dict: dict[str, Any], comp_key: str) -> tuple[list[float], list[float]]:
        ys_out: list[float] = []
        es_out: list[float] = []
        for h in d_horizons:
            rec = mode_dict[h]
            val_s = float(rec["prefill_breakdown"][comp_key]) / 1000.0
            rel_se = float(rec["ttft_se_s"]) / max(1e-9, float(rec["ttft_s"]))
            ys_out.append(val_s)
            es_out.append(val_s * rel_se)
        return ys_out, es_out

    d1_curves = [
        (sb_nv["full_attention"], "global13_attn_ms", "13-Global: Full Attn (O(N²))", C_FULL_RED, "o", "-", 2.5),
        (sb_nv["full_attention"], "mlp52_and_other_ms", "52-MLP / Norm / Other", C_MLP_SLATE, "x", "--", 2.0),
        (sb_nv["full_attention"], "swa39_attn_ms", "39-SWA-2048 (78 MiB, O(N))", C_BF16, "s", "-", 2.3),
        (sb_nv["nope_indexer_4k_bg_on"], "global13_attn_ms", "13-Global: NoPE 4k ON", C_NV_4K, "s", "-", 2.1),
        (sb_nv["nope_indexer_4k_bg_off"], "global13_attn_ms", "13-Global: NoPE 4k OFF", C_TEAL, "D", "-.", 1.85),
        (sb_nv["nope_indexer_1k_bg_off"], "global13_attn_ms", "13-Global: NoPE 1k OFF", C_Q4_1K, "^", ":", 1.95),
    ]

    for mdict, ckey, label, col, mk, ls, lw in d1_curves:
        ys, es = _comp_s_and_se(mdict, ckey)
        ax_d1.errorbar(
            d_idx,
            ys,
            yerr=es,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=4.3,
            capsize=2.3,
            capthick=0.9,
            elinewidth=0.95,
            label=label,
            zorder=4,
        )

    g13_64 = float(sb_nv["full_attention"]["64k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    mlp_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["mlp52_and_other_ms"]) / 1000.0
    swa_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["swa39_attn_ms"]) / 1000.0
    g13_128_4on = float(sb_nv["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_4off = float(sb_nv["nope_indexer_4k_bg_off"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_1off = float(sb_nv["nope_indexer_1k_bg_off"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0

    ax_d1.scatter(
        [6.0],
        [g13_64],
        s=75,
        facecolors="none",
        edgecolors=C_FULL_RED,
        linewidths=1.6,
        zorder=6,
    )
    ax_d1.annotate(
        f"64k Tie: 13-Global = 39-SWA\n({g13_64:.2f}s each, 26.8%)",
        xy=(6.0, g13_64),
        xytext=(2.5, 4.95),
        fontsize=6.65,
        fontweight="bold",
        color=C_FULL_RED,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": C_FULL_RED, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": C_FULL_RED, "lw": 0.95},
    )

    ax_d1.annotate(
        f"{g13_128_f:.2f}s (#1, 39.2%)",
        xy=(7.0, g13_128_f),
        xytext=(7.22, 10.65),
        fontsize=6.65,
        fontweight="bold",
        color=C_FULL_RED,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{mlp_128_f:.2f}s (38.5%)",
        xy=(7.0, mlp_128_f),
        xytext=(7.22, 9.25),
        fontsize=6.55,
        fontweight="bold",
        color=C_MLP_SLATE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_MLP_SLATE, "lw": 0.8},
    )
    ax_d1.text(7.22, swa_128_f, f"{swa_128_f:.2f}s (SWA)", fontsize=6.65, fontweight="bold", color=C_BF16, ha="left", va="center")
    ax_d1.annotate(
        f"{g13_128_4on:.2f}s ({g13_128_f/g13_128_4on:.2f}×)",
        xy=(7.0, g13_128_4on),
        xytext=(7.22, 4.15),
        fontsize=6.55,
        fontweight="bold",
        color=C_NV_4K,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{g13_128_4off:.2f}s ({g13_128_f/g13_128_4off:.2f}×)",
        xy=(7.0, g13_128_4off),
        xytext=(7.22, 3.05),
        fontsize=6.5,
        fontweight="bold",
        color=C_TEAL,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{g13_128_1off:.2f}s ({g13_128_f/g13_128_1off:.2f}×)",
        xy=(7.0, g13_128_1off),
        xytext=(7.22, 1.95),
        fontsize=6.5,
        fontweight="bold",
        color=C_Q4_1K,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_1K, "lw": 0.8},
    )

    ax_d1.set_title("D1. NVFP4 Prefill: 39-SWA vs 13-Global vs 52-MLP ↓", fontsize=9.6, pad=10)
    ax_d1.set_xticks(d_idx)
    ax_d1.set_xticklabels(d_horizons, fontsize=8.0)
    ax_d1.set_xlim(-0.35, 9.65)
    ax_d1.set_ylim(0.0, 12.1)
    ax_d1.set_xlabel("Prompt Length (1k→128k, ±1σ Repeat SE)", fontsize=8.2, labelpad=4)
    ax_d1.set_ylabel("Component Time (Seconds, Linear) ↓", fontsize=8.4)
    ax_d1.legend(
        loc="upper left",
        fontsize=6.25,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # Panel D2: 3-Way Share Breakdown (128k Prefill NVFP4 vs GGUF & 128k Decode)
    bars_d2 = [
        ("NV\nFull", sb_nv["full_attention"]["128k"]["prefill_breakdown"], True, True),
        ("NV\n4k ON", sb_nv["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"], False, True),
        ("NV\n1k OFF", sb_nv["nope_indexer_1k_bg_off"]["128k"]["prefill_breakdown"], False, True),
        ("Q4\nFull", sb_q4["full_attention"]["128k"]["prefill_breakdown"], True, True),
        ("Q4\n4k ON", sb_q4["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"], False, True),
        ("NV\nFull", sb_nv["full_attention"]["128k"]["decode_breakdown"], True, False),
        ("NV\n4k ON", sb_nv["nope_indexer_4k_bg_on"]["128k"]["decode_breakdown"], False, False),
        ("Q4\nFull", sb_q4["full_attention"]["128k"]["decode_breakdown"], True, False),
        ("Q4\n4k ON", sb_q4["nope_indexer_4k_bg_on"]["128k"]["decode_breakdown"], False, False),
    ]
    xd2 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.45, 6.45, 7.45, 8.45], dtype=float)
    bw_d2 = 0.74

    for xi, (_lbl, bd, is_full, is_prefill) in zip(xd2, bars_d2):
        g_pct = float(bd["global13_share_pct"])
        s_pct = float(bd["swa39_share_pct"])
        m_pct = float(bd["mlp52_share_pct"])
        g_col = "#DC2626" if is_full else C_NV_4K

        ax_d2.bar(xi, g_pct, width=bw_d2, color=g_col, alpha=0.92, zorder=3)
        ax_d2.bar(xi, s_pct, bottom=g_pct, width=bw_d2, color="#10B981", alpha=0.90, zorder=3)
        ax_d2.bar(xi, m_pct, bottom=g_pct + s_pct, width=bw_d2, color="#94A3B8", alpha=0.88, zorder=3)

        ax_d2.text(xi, g_pct / 2.0, f"{g_pct:.1f}%", fontsize=5.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
        ax_d2.text(xi, g_pct + s_pct / 2.0, f"{s_pct:.1f}%", fontsize=5.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
        ax_d2.text(xi, g_pct + s_pct + m_pct / 2.0, f"{m_pct:.1f}%", fontsize=5.8, fontweight="bold", color=TEXT_DARK, ha="center", va="center", zorder=5)

        if is_prefill:
            tot_s = float(bd["total_inst_ms"]) / 1000.0
            ax_d2.text(xi, 102.0, f"{tot_s:.1f}s", fontsize=6.35, fontweight="bold", color=TEXT_DARK, ha="center", va="bottom")
        else:
            tot_ms = float(bd["total_inst_ms"])
            ax_d2.text(xi, 102.0, f"{tot_ms:.0f}ms", fontsize=6.0, fontweight="bold", color=TEXT_MUTED, ha="center", va="bottom")

    ax_d2.axvline(4.72, color=TEXT_MUTED, linestyle="--", linewidth=1.1, alpha=0.75, zorder=4)
    ax_d2.text(2.0, 113.0, "128k Prefill (NVFP4 vs GGUF Q4)", fontsize=7.15, fontweight="bold", color=TEXT_DARK, ha="center", va="center")
    ax_d2.text(6.95, 113.0, "128k Decode", fontsize=7.15, fontweight="bold", color=TEXT_DARK, ha="center", va="center")

    d2_handles = [
        Patch(facecolor="#DC2626", label="13-Global (Full)"),
        Patch(facecolor=C_NV_4K, label="13-Global (NoPE)"),
        Patch(facecolor="#10B981", label="39-SWA-2048"),
        Patch(facecolor="#94A3B8", label="52-MLP / Other"),
    ]
    ax_d2.legend(
        handles=d2_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        fontsize=6.35,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    ax_d2.set_title("D2. 3-Way Share (%): NVFP4 vs GGUF MLP Floor", fontsize=9.6, pad=10)
    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels([b[0] for b in bars_d2], fontsize=7.2)
    ax_d2.set_xlim(-0.55, 9.05)
    ax_d2.set_ylim(0.0, 143.0)
    ax_d2.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d2.set_xlabel("GGUF Q4 MLP = 65–76% (Amdahl Floor) vs NVFP4 39–54%", fontsize=7.8, labelpad=4)
    ax_d2.set_ylabel("Layer-Group Time Share (%, Linear)", fontsize=8.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# 2B. Companion All-Linear (Linear-X & Linear-Y) 0->256k / 0->128k Comparison
#     (`assets/nope_indexer_e2e_speed_linear_x_comparison.png`)
# ==============================================================================


def render_e2e_speed_linear_x_comparison_chart(e2e: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(20.8, 14.4), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.39,
        wspace=0.20,
        top=0.862,
        bottom=0.064,
        left=0.052,
        right=0.980,
    )

    sa_cfgs = e2e["suite_a_vllm_1k_256k"]["configs"]
    sb_nv = e2e["suite_b_dual_engine_1k_128k"]["backbones"]["nvfp4"]["modes"]
    sb_q4 = e2e["suite_b_dual_engine_1k_128k"]["backbones"]["gguf_q4_k_m"]["modes"]
    sc_q4 = e2e["suite_c_gguf_q4_e2e_1k_256k"]["modes"]

    fig.suptitle(
        "Muse-Glimmer-1.5-30B + NoPE-Indexer: Proportional Linear-X & Linear-Y (0→256k / 0→128k) E2E Speed Comparison",
        fontsize=14.5,
        fontweight="bold",
        y=0.970,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.918,
        "Single 32.6 GiB RTX 5090 (Blackwell)  •  True Proportional Token X-Axes (0→256k & 0→128k): ≥64k Spans 75% of Full 0–256k Context Range\n"
        "Identical 68.38 MiB FP8 NoPE-Indexer (0 Retraining)  •  78 MiB Bounded SWA-2048  •  4-Bit Index Cache (58.5 MiB @ 128k)  •  100% Linear X & Y Axes  •  ±1σ SE",
        ha="center",
        va="center",
        fontsize=8.8,
        linespacing=1.38,
        color=TEXT_MUTED,
    )

    v_horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k"]
    v_seq_k = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256], dtype=float)

    d_horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    d_seq_k = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=float)

    # ------------------------------------------------------------------
    # Panel A: End-to-End TTFT (1k->256k, Linear X & Linear Y)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)

    q4_ttft_curves = [
        ("full_attention", "GGUF Q4_K_M Full Attention (1k→256k)", C_Q4_FULL, "o", "--", 2.2),
        ("nope_indexer_4k_bg_on", "GGUF Q4_K_M + NoPE 4k (BG ON, Default)", C_Q4_4K, "s", "-", 2.3),
        ("nope_indexer_4k_bg_off", "GGUF Q4_K_M + NoPE 4k (BG OFF)", C_Q4_4K_OFF, "D", "-.", 1.9),
        ("nope_indexer_1k_bg_off", "GGUF Q4_K_M + NoPE 1k (BG OFF, Extreme)", C_Q4_1K, "^", ":", 2.0),
    ]
    v_ttft_curves = [
        ("full_attention", "vLLM (NVFP4) Full Attention (1k→256k)", C_FULL_RED, "o", "--", 2.5),
        ("nope_indexer_4k_bg_on", "vLLM + NoPE-Indexer 4k (BG ON, Default)", C_NV_4K, "s", "-", 2.6),
        ("nope_indexer_4k_bg_off", "vLLM + NoPE-Indexer 4k (BG OFF)", C_TEAL, "D", "-.", 2.1),
        ("nope_indexer_1k_bg_off", "vLLM + NoPE-Indexer 1k (BG OFF, Extreme)", C_NV_1K, "^", ":", 2.1),
    ]

    xg_256 = np.linspace(32.0, 256.0, 500)
    q4_full_y = np.array([float(sc_q4["full_attention"][h]["ttft_s"]) for h in v_horizons], dtype=float)
    q4_4on_y = np.array([float(sc_q4["nope_indexer_4k_bg_on"][h]["ttft_s"]) for h in v_horizons], dtype=float)
    q4_full_g = np.interp(xg_256, v_seq_k, q4_full_y)
    q4_4on_g = np.interp(xg_256, v_seq_k, q4_4on_y)
    ax_a.fill_between(
        xg_256, q4_4on_g, q4_full_g, where=(q4_full_g >= q4_4on_g), interpolate=True,
        color=C_Q4_FULL, alpha=0.085, zorder=1,
    )

    v_full_y = np.array([float(sa_cfgs["full_attention"]["c1"][h]["ttft_s"]) for h in v_horizons], dtype=float)
    v_4on_y = np.array([float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"][h]["ttft_s"]) for h in v_horizons], dtype=float)
    v_full_g = np.interp(xg_256, v_seq_k, v_full_y)
    v_4on_g = np.interp(xg_256, v_seq_k, v_4on_y)
    ax_a.fill_between(
        xg_256, v_4on_g, v_full_g, where=(v_full_g >= v_4on_g), interpolate=True,
        color=C_FULL_RED, alpha=0.095, zorder=1,
    )

    ax_a.axvline(64.0, color=C_NV_4K, linestyle=":", linewidth=1.15, alpha=0.65, zorder=2)
    ax_a.text(
        68.0,
        49.0,
        "64k Crossover\n(75% of 0–256k axis)",
        fontsize=6.55,
        fontweight="bold",
        color=C_NV_4K,
        ha="left",
        va="center",
    )

    for key, label, col, mk, ls, lw in q4_ttft_curves:
        ys = [float(sc_q4[key][h]["ttft_s"]) for h in v_horizons]
        es = [float(sc_q4[key][h]["ttft_se_s"]) for h in v_horizons]
        ax_a.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.5, capsize=2.5, capthick=0.9, elinewidth=1.0, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in v_ttft_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["ttft_s"]) for h in v_horizons]
        es = [float(c1[h]["ttft_se_s"]) for h in v_horizons]
        ax_a.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.8, capsize=2.6, capthick=0.95, elinewidth=1.05, label=label, zorder=4,
        )

    qf256 = float(sc_q4["full_attention"]["256k"]["ttft_s"])
    q4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["ttft_s"])
    q4off256 = float(sc_q4["nope_indexer_4k_bg_off"]["256k"]["ttft_s"])
    q1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["ttft_s"])

    vf256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["ttft_s"])
    v4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["ttft_s"])
    v4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["ttft_s"])
    v1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["ttft_s"])

    ax_a.text(261, qf256, f"GGUF Full: {qf256:.1f}s", fontsize=7.3, fontweight="bold", color=C_Q4_FULL, va="center", ha="left")
    ax_a.annotate(
        f"GGUF 4k ON: {q4on256:.1f}s ({qf256/q4on256:.2f}×)",
        xy=(256, q4on256), xytext=(261, 86.5),
        fontsize=7.0, fontweight="bold", color=C_Q4_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.85},
    )
    ax_a.annotate(
        f"GGUF 4k/1k OFF: {q4off256:.1f}s / {q1off256:.1f}s ({qf256/q1off256:.2f}×)",
        xy=(256, q1off256), xytext=(261, 76.5),
        fontsize=6.7, fontweight="bold", color=C_Q4_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_1K, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM Full: {vf256:.1f}s",
        xy=(256, vf256), xytext=(261, 64.0),
        fontsize=7.3, fontweight="bold", color=C_FULL_RED, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 4k ON: {v4on256:.1f}s ({vf256/v4on256:.2f}×)",
        xy=(256, v4on256), xytext=(261, 41.5),
        fontsize=7.0, fontweight="bold", color=C_NV_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 4k OFF: {v4off256:.1f}s ({vf256/v4off256:.2f}×)",
        xy=(256, v4off256), xytext=(261, 31.5),
        fontsize=7.0, fontweight="bold", color=C_TEAL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.85},
    )
    ax_a.annotate(
        f"vLLM 1k OFF: {v1off256:.1f}s ({vf256/v1off256:.2f}×)",
        xy=(256, v1off256), xytext=(261, 21.5),
        fontsize=7.0, fontweight="bold", color=C_NV_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.85},
    )

    ax_a.text(
        0.44,
        0.035,
        f"256k E2E TTFT Savings (O(N²) Parabolas vs O(N) Rays):\n"
        f"• vLLM NVFP4: -{vf256-v4on256:.1f}s to -{vf256-v1off256:.1f}s ({vf256/v4on256:.2f}×–{vf256/v1off256:.2f}×)\n"
        f"• GGUF Q4_K_M: -{qf256-q4on256:.1f}s to -{qf256-q1off256:.1f}s ({qf256/q4on256:.2f}×–{qf256/q1off256:.2f}×)",
        transform=ax_a.transAxes,
        fontsize=6.9,
        ha="left",
        va="bottom",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": C_NV_4K, "linewidth": 0.85},
    )

    ax_a.set_title("A. End-to-End TTFT (1k→256k, Linear X & Y — Lower Is Better) ↓", pad=10)
    ax_a.set_xticks([0, 32, 64, 128, 192, 256])
    ax_a.set_xticklabels(["0", "32k", "64k", "128k", "192k", "256k"], fontsize=8.8)
    ax_a.set_xlim(-6, 354)
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_xlabel("Prompt Length (Linear Tokens 0→256k; Error Bars: ±1σ Repeat SE)", labelpad=6)
    ax_a.set_ylabel("End-to-End TTFT (Seconds, Linear) ↓")
    ax_a.legend(
        loc="upper left",
        fontsize=6.65,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel B: End-to-End Prefilling Throughput (1k->256k, Linear X & Linear Y)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)

    vp_full_arr = np.array([float(sa_cfgs["full_attention"]["c1"][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons], dtype=float)
    vp_4on_arr = np.array([float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons], dtype=float)
    qp_full_arr = np.array([float(sc_q4["full_attention"][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons], dtype=float)
    qp_4on_arr = np.array([float(sc_q4["nope_indexer_4k_bg_on"][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons], dtype=float)

    vp_full_g = np.interp(xg_256, v_seq_k, vp_full_arr)
    vp_4on_g = np.interp(xg_256, v_seq_k, vp_4on_arr)
    qp_full_g = np.interp(xg_256, v_seq_k, qp_full_arr)
    qp_4on_g = np.interp(xg_256, v_seq_k, qp_4on_arr)

    ax_b.fill_between(
        xg_256, vp_full_g, vp_4on_g, where=(vp_4on_g >= vp_full_g), interpolate=True,
        color=C_NV_4K, alpha=0.10, zorder=1,
    )
    ax_b.fill_between(
        xg_256, qp_full_g, qp_4on_g, where=(qp_4on_g >= qp_full_g), interpolate=True,
        color=C_Q4_4K, alpha=0.09, zorder=1,
    )

    for key, label, col, mk, ls, lw in v_ttft_curves:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(c1[h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_b.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.5, capsize=2.5, capthick=0.95, elinewidth=1.05, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in q4_ttft_curves:
        ys = [float(sc_q4[key][h]["prefill_tok_per_s"]) / 1000.0 for h in v_horizons]
        es = [float(sc_q4[key][h]["prefill_tok_per_s_se"]) / 1000.0 for h in v_horizons]
        ax_b.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.2, capsize=2.3, capthick=0.9, elinewidth=1.0, label=label, zorder=4,
        )

    ax_b.plot([64.0, 64.0], [2.4, 9.5], color=C_NV_4K, linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)
    ax_b.text(
        68.0,
        4.95,
        "≤64k Crossover\n(75% of 0–256k range:\nNoPE-Indexer > Full)",
        fontsize=6.55,
        fontweight="bold",
        color=C_NV_4K,
        ha="left",
        va="center",
    )

    vp_f4 = float(sa_cfgs["full_attention"]["c1"]["4k"]["prefill_tok_per_s"]) / 1000.0
    vp_f256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    vp_1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["prefill_tok_per_s"]) / 1000.0
    drop_v = 100.0 * (1.0 - vp_f256 / vp_f4)

    qp_f8 = float(sc_q4["full_attention"]["8k"]["prefill_tok_per_s"]) / 1000.0
    qp_f256 = float(sc_q4["full_attention"]["256k"]["prefill_tok_per_s"]) / 1000.0
    qp_4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["prefill_tok_per_s"]) / 1000.0
    qp_1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["prefill_tok_per_s"]) / 1000.0
    drop_q = 100.0 * (1.0 - qp_f256 / qp_f8)

    ax_b.annotate(
        f"vLLM 1k OFF: {vp_1off256:.2f}k ({vp_1off256/vp_f256:.2f}×)",
        xy=(256, vp_1off256), xytext=(262, 9.70),
        fontsize=6.9, fontweight="bold", color=C_NV_1K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM 4k OFF: {vp_4off256:.2f}k ({vp_4off256/vp_f256:.2f}×)",
        xy=(256, vp_4off256), xytext=(262, 8.55),
        fontsize=6.9, fontweight="bold", color=C_TEAL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM 4k ON: {vp_4on256:.2f}k ({vp_4on256/vp_f256:.2f}×)",
        xy=(256, vp_4on256), xytext=(262, 7.45),
        fontsize=6.9, fontweight="bold", color=C_NV_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.85},
    )
    ax_b.annotate(
        f"vLLM Full: {vp_f256:.2f}k (-{drop_v:.1f}%)",
        xy=(256, vp_f256), xytext=(262, 4.55),
        fontsize=7.0, fontweight="bold", color=C_FULL_RED, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.85},
    )
    ax_b.annotate(
        f"GGUF Sparse: {qp_4on256:.2f}k–{qp_1off256:.2f}k\n({qp_4on256/qp_f256:.2f}×–{qp_1off256/qp_f256:.2f}×)",
        xy=(256, qp_4on256), xytext=(262, 3.30),
        fontsize=6.6, fontweight="bold", color=C_Q4_4K, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.85},
    )
    ax_b.annotate(
        f"GGUF Full: {qp_f256:.2f}k (-{drop_q:.1f}%)",
        xy=(256, qp_f256), xytext=(262, 2.05),
        fontsize=6.8, fontweight="bold", color=C_Q4_FULL, va="center", ha="left",
        arrowprops={"arrowstyle": "-", "color": C_Q4_FULL, "lw": 0.85},
    )

    ax_b.text(
        0.24,
        0.965,
        f"Full Attention collapses -{drop_v:.1f}% on vLLM ({vp_f4:.2f}k → {vp_f256:.2f}k) &\n"
        f"-{drop_q:.1f}% on GGUF ({qp_f8:.2f}k → {qp_f256:.2f}k); NoPE-Indexer holds\n"
        f"flat O(N) plateaus ({vp_4on256:.2f}k–{vp_1off256:.2f}k vLLM; {qp_4on256:.2f}k–{qp_1off256:.2f}k GGUF)",
        transform=ax_b.transAxes,
        fontsize=6.75,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": C_FULL_RED, "linewidth": 0.85},
    )

    ax_b.set_title("B. End-to-End Prefilling Throughput (1k→256k, Linear X & Y — Higher Is Better) ↑", pad=10)
    ax_b.set_xticks([0, 32, 64, 128, 192, 256])
    ax_b.set_xticklabels(["0", "32k", "64k", "128k", "192k", "256k"], fontsize=8.8)
    ax_b.set_xlim(-6, 354)
    ax_b.set_ylim(0.0, 12.6)
    ax_b.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_b.set_yticklabels(["0", "2k", "4k", "6k", "8k", "10k", "12k"], fontsize=8.6)
    ax_b.set_xlabel("Prompt Length (Linear Tokens 0→256k; Error Bars: ±1σ Repeat SE)", labelpad=6)
    ax_b.set_ylabel("Prefilling Throughput (tok/s, Linear) ↑")
    ax_b.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.2,
        labelspacing=0.28,
        columnspacing=0.9,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel C: Nested End-to-End 52-Layer CUDAGraph Decode TPS (Linear X & Linear Y)
    #   C1: Single-Stream c=1 (1k -> 256k, Linear X 0->256k & Linear Y)
    #   C2: Multi-Stream Concurrent Aggregate Decode TPS (vLLM c=4 & c=2)
    # ------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.44, 1.0], wspace=0.25)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    _style_ax(ax_c1)
    _style_ax(ax_c2)

    c_series = [
        ("full_attention", "vLLM Full", C_FULL_RED, "o", "--", 2.2),
        ("nope_indexer_4k_bg_on", "vLLM 4k ON", C_NV_4K, "s", "-", 2.2),
        ("nope_indexer_4k_bg_off", "vLLM 4k OFF", C_TEAL, "D", "-.", 1.95),
        ("nope_indexer_1k_bg_on", "vLLM 1k ON", C_NV_1K_ON, "P", ":", 1.8),
        ("nope_indexer_1k_bg_off", "vLLM 1k OFF", C_NV_1K, "^", "-", 1.95),
    ]
    c_q4_series = [
        ("full_attention", "GGUF Full", C_Q4_FULL, "o", "--", 2.0),
        ("nope_indexer_4k_bg_on", "GGUF 4k ON", C_Q4_4K, "s", "-", 2.1),
        ("nope_indexer_4k_bg_off", "GGUF 4k OFF", C_Q4_4K_OFF, "D", "-.", 1.75),
        ("nope_indexer_1k_bg_off", "GGUF 1k OFF", C_Q4_1K, "^", ":", 1.9),
    ]

    vd_full_arr = np.array([float(sa_cfgs["full_attention"]["c1"][h]["per_stream_decode_tps"]) for h in v_horizons], dtype=float)
    vd_4on_arr = np.array([float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"][h]["per_stream_decode_tps"]) for h in v_horizons], dtype=float)
    qd_full_arr = np.array([float(sc_q4["full_attention"][h]["decode_tok_per_s"]) for h in v_horizons], dtype=float)
    qd_4on_arr = np.array([float(sc_q4["nope_indexer_4k_bg_on"][h]["decode_tok_per_s"]) for h in v_horizons], dtype=float)

    vd_full_g = np.interp(xg_256, v_seq_k, vd_full_arr)
    vd_4on_g = np.interp(xg_256, v_seq_k, vd_4on_arr)
    qd_full_g = np.interp(xg_256, v_seq_k, qd_full_arr)
    qd_4on_g = np.interp(xg_256, v_seq_k, qd_4on_arr)

    ax_c1.fill_between(
        xg_256, vd_full_g, vd_4on_g, where=(vd_4on_g >= vd_full_g), interpolate=True,
        color=C_NV_4K, alpha=0.10, zorder=1,
    )
    ax_c1.fill_between(
        xg_256, qd_full_g, qd_4on_g, where=(qd_4on_g >= qd_full_g), interpolate=True,
        color=C_Q4_4K, alpha=0.10, zorder=1,
    )

    for key, label, col, mk, ls, lw in c_series:
        c1 = sa_cfgs[key]["c1"]
        ys = [float(c1[h]["per_stream_decode_tps"]) for h in v_horizons]
        es = [float(c1[h]["per_stream_decode_tps_se"]) for h in v_horizons]
        ax_c1.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=4.0, capsize=2.1, capthick=0.85, elinewidth=0.95, label=label, zorder=4,
        )

    for key, label, col, mk, ls, lw in c_q4_series:
        ys = [float(sc_q4[key][h]["decode_tok_per_s"]) for h in v_horizons]
        es = [float(sc_q4[key][h]["decode_tok_per_s_se"]) for h in v_horizons]
        ax_c1.errorbar(
            v_seq_k, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=3.8, capsize=2.0, capthick=0.85, elinewidth=0.9, label=label, zorder=4,
        )

    f_d1 = float(sa_cfgs["full_attention"]["c1"]["1k"]["per_stream_decode_tps"])
    f_d2 = float(sa_cfgs["full_attention"]["c1"]["2k"]["per_stream_decode_tps"])
    ax_c1.annotate(
        f"39-SWA-2048 saturates @ 2k ({f_d1:.1f} → {f_d2:.1f} tok/s)",
        xy=(2.0, f_d2), xytext=(30.0, 75.3),
        fontsize=6.2, fontweight="bold", color=C_BF16, ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ECFDF5", "edgecolor": C_BF16, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": C_BF16, "lw": 0.9},
    )

    ax_c1.plot([64.0, 64.0], [58.0, 71.8], color=C_NV_4K, linestyle=":", linewidth=1.15, alpha=0.70, zorder=2)
    ax_c1.text(
        68.0,
        70.2,
        "vLLM ≥64k (75% of axis):\nSparse > Full",
        fontsize=6.2,
        fontweight="bold",
        color=C_NV_4K,
        ha="left",
        va="center",
    )

    d_f256 = float(sa_cfgs["full_attention"]["c1"]["256k"]["per_stream_decode_tps"])
    d_4on256 = float(sa_cfgs["nope_indexer_4k_bg_on"]["c1"]["256k"]["per_stream_decode_tps"])
    d_4off256 = float(sa_cfgs["nope_indexer_4k_bg_off"]["c1"]["256k"]["per_stream_decode_tps"])
    d_1on256 = float(sa_cfgs["nope_indexer_1k_bg_on"]["c1"]["256k"]["per_stream_decode_tps"])
    d_1off256 = float(sa_cfgs["nope_indexer_1k_bg_off"]["c1"]["256k"]["per_stream_decode_tps"])

    qd_f256 = float(sc_q4["full_attention"]["256k"]["decode_tok_per_s"])
    qd_4on256 = float(sc_q4["nope_indexer_4k_bg_on"]["256k"]["decode_tok_per_s"])
    qd_1off256 = float(sc_q4["nope_indexer_1k_bg_off"]["256k"]["decode_tok_per_s"])

    ax_c1.annotate(
        f"{d_1off256:.1f}/{d_4off256:.1f} (+{100*(d_1off256/d_f256-1):.1f}%)",
        xy=(256.0, d_1off256), xytext=(263.0, 68.0),
        fontsize=6.2, fontweight="bold", color=C_NV_1K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{d_4on256:.1f} (+{100*(d_4on256/d_f256-1):.1f}%)",
        xy=(256.0, d_4on256), xytext=(263.0, 64.2),
        fontsize=6.2, fontweight="bold", color=C_NV_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{d_1on256:.1f} (+{100*(d_1on256/d_f256-1):.1f}%)",
        xy=(256.0, d_1on256), xytext=(263.0, 60.8),
        fontsize=6.1, fontweight="bold", color=C_NV_1K_ON, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_1K_ON, "lw": 0.75},
    )
    ax_c1.text(263.0, 57.8, f"{d_f256:.1f} (vLLM Full)", fontsize=6.25, fontweight="bold", color=C_FULL_RED, ha="left", va="center")

    ax_c1.annotate(
        f"{qd_1off256:.1f}/{qd_4on256:.1f}\n(+{100*(qd_1off256/qd_f256-1):.1f}% / +{100*(qd_4on256/qd_f256-1):.1f}%)",
        xy=(256.0, qd_1off256), xytext=(263.0, 52.8),
        fontsize=6.05, fontweight="bold", color=C_Q4_4K, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_4K, "lw": 0.75},
    )
    ax_c1.annotate(
        f"{qd_f256:.1f} (GGUF Full)",
        xy=(256.0, qd_f256), xytext=(263.0, 47.2),
        fontsize=6.2, fontweight="bold", color=C_Q4_FULL, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_FULL, "lw": 0.75},
    )

    ax_c1.set_title("C1. 1k→256k CUDAGraph Decode TPS (c=1, Linear X & Y) ↑", fontsize=9.5, pad=10)
    ax_c1.set_xticks([0, 64, 128, 192, 256])
    ax_c1.set_xticklabels(["0", "64k", "128k", "192k", "256k"], fontsize=8.0)
    ax_c1.set_xlim(-8, 368)
    ax_c1.set_ylim(38.0, 79.2)
    ax_c1.set_yticks([40, 45, 50, 55, 60, 65, 70, 75])
    ax_c1.set_xlabel("Context Length (Linear Tokens 0→256k, ±1σ SE)", fontsize=7.9, labelpad=4)
    ax_c1.set_ylabel("CUDAGraph Decode TPS (tok/s, Linear) ↑", fontsize=8.4)
    ax_c1.legend(
        loc="lower left",
        ncol=3,
        fontsize=5.75,
        columnspacing=0.75,
        handlelength=1.6,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # Panel C2: Concurrent Multi-Stream Aggregate Decode TPS (identical to primary chart)
    conc_keys = ["16k_c4", "32k_c4", "64k_c4", "128k_c2"]
    conc_labels = ["16k\n(c=4)", "32k\n(c=4)", "64k\n(c=4)", "128k\n(c=2)"]
    xc2 = np.arange(len(conc_keys), dtype=float)
    bw_c2 = 0.155
    offs_c2 = (np.arange(len(c_series)) - (len(c_series) - 1) / 2.0) * bw_c2

    for (key, label, col, _mk, _ls, _lw), off in zip(c_series, offs_c2):
        conc = sa_cfgs[key]["concurrent"]
        vals = [float(conc[ck]["aggregate_decode_tps"]) for ck in conc_keys]
        ses = [float(conc[ck]["aggregate_decode_tps_se"]) for ck in conc_keys]
        bars = ax_c2.bar(
            xc2 + off,
            vals,
            width=bw_c2 * 0.88,
            color=col,
            alpha=0.92,
            label=label,
            zorder=3,
        )
        ax_c2.errorbar(
            xc2 + off,
            vals,
            yerr=ses,
            fmt="none",
            ecolor=ERR_COLOR,
            elinewidth=1.05,
            capsize=2.2,
            capthick=0.9,
            zorder=5,
        )
        for rect, v, s in zip(bars, vals, ses):
            ax_c2.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + s + 8.5,
                f"{v:.0f}",
                fontsize=6.2,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    c64_f = float(sa_cfgs["full_attention"]["concurrent"]["64k_c4"]["aggregate_decode_tps"])
    c64_4off = float(sa_cfgs["nope_indexer_4k_bg_off"]["concurrent"]["64k_c4"]["aggregate_decode_tps"])
    c128_f = float(sa_cfgs["full_attention"]["concurrent"]["128k_c2"]["aggregate_decode_tps"])
    c128_1off = float(sa_cfgs["nope_indexer_1k_bg_off"]["concurrent"]["128k_c2"]["aggregate_decode_tps"])

    ax_c2.text(
        2.0,
        294.0,
        f"+{100*(c64_4off/c64_f-1):.1f}% vs Full\n({c64_4off:.1f} vs {c64_f:.1f})",
        fontsize=6.55,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F0FDFA", "edgecolor": C_TEAL, "linewidth": 0.8},
    )
    ax_c2.text(
        3.0,
        172.0,
        f"+{100*(c128_1off/c128_f-1):.1f}% vs Full\n({c128_1off:.1f} vs {c128_f:.1f})",
        fontsize=6.55,
        fontweight="bold",
        color=C_NV_1K,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#EFF6FF", "edgecolor": C_NV_1K, "linewidth": 0.8},
    )

    ax_c2.text(
        0.03,
        0.965,
        "Bar colors match C1 legend (Full / 4k ON / 4k OFF / 1k ON / 1k OFF)",
        transform=ax_c2.transAxes,
        fontsize=6.1,
        color=TEXT_MUTED,
        ha="left",
        va="top",
    )

    ax_c2.set_title("C2. Concurrent Aggregate Decode TPS ↑", fontsize=9.8, pad=10)
    ax_c2.set_xticks(xc2)
    ax_c2.set_xticklabels(conc_labels, fontsize=8.3)
    ax_c2.set_xlabel("vLLM Multi-Stream Regime (±1σ SE)", fontsize=8.3, labelpad=4)
    ax_c2.set_ylabel("Aggregate Decode TPS (tok/s, Linear) ↑", fontsize=8.4)
    ax_c2.set_ylim(0.0, 368.0)
    ax_c2.set_yticks([0, 50, 100, 150, 200, 250, 300])

    # ------------------------------------------------------------------
    # Panel D: 39-Layer SWA-2048 vs 13-Layer Global vs 52-Layer MLP Breakdown
    #   D1: NVFP4 Prefill Component Scaling (1k -> 128k, Proportional Linear X 0->128k & Linear Y)
    #   D2: 128k Prefill & Decode 3-Way Share Breakdown (identical to primary chart)
    # ------------------------------------------------------------------
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.10, 1.15], wspace=0.24)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])
    _style_ax(ax_d1)
    _style_ax(ax_d2)

    def _comp_s_and_se_lx(mode_dict: dict[str, Any], comp_key: str) -> tuple[list[float], list[float]]:
        ys_out: list[float] = []
        es_out: list[float] = []
        for h in d_horizons:
            rec = mode_dict[h]
            val_s = float(rec["prefill_breakdown"][comp_key]) / 1000.0
            rel_se = float(rec["ttft_se_s"]) / max(1e-9, float(rec["ttft_s"]))
            ys_out.append(val_s)
            es_out.append(val_s * rel_se)
        return ys_out, es_out

    g13_full_ys, _ = _comp_s_and_se_lx(sb_nv["full_attention"], "global13_attn_ms")
    g13_4on_ys, _ = _comp_s_and_se_lx(sb_nv["nope_indexer_4k_bg_on"], "global13_attn_ms")
    ax_d1.fill_between(
        d_seq_k[5:],
        g13_4on_ys[5:],
        g13_full_ys[5:],
        color=C_FULL_RED,
        alpha=0.10,
        zorder=1,
    )

    d1_curves = [
        (sb_nv["full_attention"], "global13_attn_ms", "13-Global: Full Attn (O(N²))", C_FULL_RED, "o", "-", 2.5),
        (sb_nv["full_attention"], "mlp52_and_other_ms", "52-MLP / Norm / Other", C_MLP_SLATE, "x", "--", 2.0),
        (sb_nv["full_attention"], "swa39_attn_ms", "39-SWA-2048 (78 MiB, O(N))", C_BF16, "s", "-", 2.3),
        (sb_nv["nope_indexer_4k_bg_on"], "global13_attn_ms", "13-Global: NoPE 4k ON", C_NV_4K, "s", "-", 2.1),
        (sb_nv["nope_indexer_4k_bg_off"], "global13_attn_ms", "13-Global: NoPE 4k OFF", C_TEAL, "D", "-.", 1.85),
        (sb_nv["nope_indexer_1k_bg_off"], "global13_attn_ms", "13-Global: NoPE 1k OFF", C_Q4_1K, "^", ":", 1.95),
    ]

    for mdict, ckey, label, col, mk, ls, lw in d1_curves:
        ys, es = _comp_s_and_se_lx(mdict, ckey)
        ax_d1.errorbar(
            d_seq_k,
            ys,
            yerr=es,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=4.2,
            capsize=2.2,
            capthick=0.9,
            elinewidth=0.95,
            label=label,
            zorder=4,
        )

    g13_64 = float(sb_nv["full_attention"]["64k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    mlp_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["mlp52_and_other_ms"]) / 1000.0
    swa_128_f = float(sb_nv["full_attention"]["128k"]["prefill_breakdown"]["swa39_attn_ms"]) / 1000.0
    g13_128_4on = float(sb_nv["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_4off = float(sb_nv["nope_indexer_4k_bg_off"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0
    g13_128_1off = float(sb_nv["nope_indexer_1k_bg_off"]["128k"]["prefill_breakdown"]["global13_attn_ms"]) / 1000.0

    ax_d1.scatter(
        [64.0],
        [g13_64],
        s=75,
        facecolors="none",
        edgecolors=C_FULL_RED,
        linewidths=1.6,
        zorder=6,
    )
    ax_d1.annotate(
        f"64k Tie: 13-Global = 39-SWA\n({g13_64:.2f}s each, 26.8%)",
        xy=(64.0, g13_64),
        xytext=(108.0, 0.80),
        fontsize=6.25,
        fontweight="bold",
        color=C_FULL_RED,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FEF2F2", "edgecolor": C_FULL_RED, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": C_FULL_RED, "lw": 0.95},
    )

    ax_d1.annotate(
        f"{g13_128_f:.2f}s (#1, 39.2%)",
        xy=(128.0, g13_128_f),
        xytext=(132.0, 10.65),
        fontsize=6.55,
        fontweight="bold",
        color=C_FULL_RED,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_FULL_RED, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{mlp_128_f:.2f}s (38.5%)",
        xy=(128.0, mlp_128_f),
        xytext=(132.0, 9.25),
        fontsize=6.45,
        fontweight="bold",
        color=C_MLP_SLATE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_MLP_SLATE, "lw": 0.8},
    )
    ax_d1.text(132.0, swa_128_f, f"{swa_128_f:.2f}s (SWA)", fontsize=6.55, fontweight="bold", color=C_BF16, ha="left", va="center")
    ax_d1.annotate(
        f"{g13_128_4on:.2f}s ({g13_128_f/g13_128_4on:.2f}×)",
        xy=(128.0, g13_128_4on),
        xytext=(132.0, 4.25),
        fontsize=6.45,
        fontweight="bold",
        color=C_NV_4K,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_NV_4K, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{g13_128_4off:.2f}s ({g13_128_f/g13_128_4off:.2f}×)",
        xy=(128.0, g13_128_4off),
        xytext=(132.0, 3.25),
        fontsize=6.4,
        fontweight="bold",
        color=C_TEAL,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_TEAL, "lw": 0.8},
    )
    ax_d1.annotate(
        f"{g13_128_1off:.2f}s ({g13_128_f/g13_128_1off:.2f}×)",
        xy=(128.0, g13_128_1off),
        xytext=(132.0, 2.20),
        fontsize=6.4,
        fontweight="bold",
        color=C_Q4_1K,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C_Q4_1K, "lw": 0.8},
    )

    ax_d1.set_title("D1. NVFP4 Prefill: 39-SWA vs 13-Global vs 52-MLP ↓", fontsize=9.6, pad=10)
    ax_d1.set_xticks([0, 32, 64, 96, 128])
    ax_d1.set_xticklabels(["0", "32k", "64k", "96k", "128k"], fontsize=8.0)
    ax_d1.set_xlim(-4, 186)
    ax_d1.set_ylim(0.0, 12.1)
    ax_d1.set_xlabel("Prompt Length (Linear Tokens 0→128k, ±1σ SE)", fontsize=8.1, labelpad=4)
    ax_d1.set_ylabel("Component Time (Seconds, Linear) ↓", fontsize=8.4)
    ax_d1.legend(
        loc="upper left",
        fontsize=6.25,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    # Panel D2: 3-Way Share Breakdown (identical to primary chart)
    bars_d2 = [
        ("NV\nFull", sb_nv["full_attention"]["128k"]["prefill_breakdown"], True, True),
        ("NV\n4k ON", sb_nv["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"], False, True),
        ("NV\n1k OFF", sb_nv["nope_indexer_1k_bg_off"]["128k"]["prefill_breakdown"], False, True),
        ("Q4\nFull", sb_q4["full_attention"]["128k"]["prefill_breakdown"], True, True),
        ("Q4\n4k ON", sb_q4["nope_indexer_4k_bg_on"]["128k"]["prefill_breakdown"], False, True),
        ("NV\nFull", sb_nv["full_attention"]["128k"]["decode_breakdown"], True, False),
        ("NV\n4k ON", sb_nv["nope_indexer_4k_bg_on"]["128k"]["decode_breakdown"], False, False),
        ("Q4\nFull", sb_q4["full_attention"]["128k"]["decode_breakdown"], True, False),
        ("Q4\n4k ON", sb_q4["nope_indexer_4k_bg_on"]["128k"]["decode_breakdown"], False, False),
    ]
    xd2 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.45, 6.45, 7.45, 8.45], dtype=float)
    bw_d2 = 0.74

    for xi, (_lbl, bd, is_full, is_prefill) in zip(xd2, bars_d2):
        g_pct = float(bd["global13_share_pct"])
        s_pct = float(bd["swa39_share_pct"])
        m_pct = float(bd["mlp52_share_pct"])
        g_col = "#DC2626" if is_full else C_NV_4K

        ax_d2.bar(xi, g_pct, width=bw_d2, color=g_col, alpha=0.92, zorder=3)
        ax_d2.bar(xi, s_pct, bottom=g_pct, width=bw_d2, color="#10B981", alpha=0.90, zorder=3)
        ax_d2.bar(xi, m_pct, bottom=g_pct + s_pct, width=bw_d2, color="#94A3B8", alpha=0.88, zorder=3)

        ax_d2.text(xi, g_pct / 2.0, f"{g_pct:.1f}%", fontsize=5.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
        ax_d2.text(xi, g_pct + s_pct / 2.0, f"{s_pct:.1f}%", fontsize=5.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
        ax_d2.text(xi, g_pct + s_pct + m_pct / 2.0, f"{m_pct:.1f}%", fontsize=5.8, fontweight="bold", color=TEXT_DARK, ha="center", va="center", zorder=5)

        if is_prefill:
            tot_s = float(bd["total_inst_ms"]) / 1000.0
            ax_d2.text(xi, 102.0, f"{tot_s:.1f}s", fontsize=6.35, fontweight="bold", color=TEXT_DARK, ha="center", va="bottom")
        else:
            tot_ms = float(bd["total_inst_ms"])
            ax_d2.text(xi, 102.0, f"{tot_ms:.0f}ms", fontsize=6.0, fontweight="bold", color=TEXT_MUTED, ha="center", va="bottom")

    ax_d2.axvline(4.72, color=TEXT_MUTED, linestyle="--", linewidth=1.1, alpha=0.75, zorder=4)
    ax_d2.text(2.0, 113.0, "128k Prefill (NVFP4 vs GGUF Q4)", fontsize=7.15, fontweight="bold", color=TEXT_DARK, ha="center", va="center")
    ax_d2.text(6.95, 113.0, "128k Decode", fontsize=7.15, fontweight="bold", color=TEXT_DARK, ha="center", va="center")

    d2_handles = [
        Patch(facecolor="#DC2626", label="13-Global (Full)"),
        Patch(facecolor=C_NV_4K, label="13-Global (NoPE)"),
        Patch(facecolor="#10B981", label="39-SWA-2048"),
        Patch(facecolor="#94A3B8", label="52-MLP / Other"),
    ]
    ax_d2.legend(
        handles=d2_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        fontsize=6.35,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

    ax_d2.set_title("D2. 3-Way Share (%): NVFP4 vs GGUF MLP Floor", fontsize=9.6, pad=10)
    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels([b[0] for b in bars_d2], fontsize=7.2)
    ax_d2.set_xlim(-0.55, 9.05)
    ax_d2.set_ylim(0.0, 143.0)
    ax_d2.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d2.set_xlabel("GGUF Q4 MLP = 65–76% (Amdahl Floor) vs NVFP4 39–54%", fontsize=7.8, labelpad=4)
    ax_d2.set_ylabel("Layer-Group Time Share (%, Linear)", fontsize=8.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# 3. Architecture Diagram (`assets/nope_indexer_architecture.png`)
# ==============================================================================


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str,
    edgecolor: str,
    title_color: str = TEXT_DARK,
    body_color: str = TEXT_MUTED,
    title_size: float = 9.2,
    body_size: float = 7.75,
    lw: float = 1.5,
    title_y_frac: float = 0.77,
    body_y_frac: float = 0.36,
) -> None:
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(rect)
    cx = x + w / 2.0
    if body:
        ax.text(
            cx,
            y + h * title_y_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            cx,
            y + h * body_y_frac,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.32,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            y + h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#475569",
    lw: float = 1.65,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def _pill_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    fontsize: float = 7.2,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.94},
        zorder=6,
    )


def render_architecture_diagram(out_path: Path) -> None:
    _configure_rc()
    fig, ax = plt.subplots(figsize=(16.8, 9.5), dpi=220)
    ax.set_xlim(0.01, 0.99)
    ax.set_ylim(0.03, 0.99)
    ax.axis("off")
    fig.patch.set_facecolor(FIG_BG)
    ax.set_facecolor(FIG_BG)

    # Header
    ax.text(
        0.5,
        0.960,
        "NoPE-Indexer Architecture for Muse-Glimmer-1.5-30B (100% Frozen 30.5B + 1.8B ViT-G/14)",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.text(
        0.5,
        0.922,
        "Zero LoRA  •  Zero Short-Context Drift (Dense Passthrough When seq_len <= Budget)  •  Identical 68.38 MiB FP8 Weights Across BF16, NVFP4, & GGUF Q4_K_M",
        ha="center",
        va="center",
        fontsize=8.9,
        color=TEXT_MUTED,
    )

    # Top Band: 52-Layer Hybrid Backbone Strip (generous vertical clearance between header and 3 boxes!)
    top_frame = FancyBboxPatch(
        (0.024, 0.765),
        0.952,
        0.130,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.2,
        zorder=1,
    )
    ax.add_patch(top_frame)
    ax.text(
        0.040,
        0.873,
        "52-Layer Hybrid Decoder Pattern:  [ 3 × Local Sliding-Window (RoPE)  +  1 × Global NoPE ] × 13",
        ha="left",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=TEXT_DARK,
        zorder=4,
    )

    _draw_box(
        ax, 0.038, 0.778, 0.168, 0.068,
        "1.8B ViT-G/14 Vision",
        "100% Frozen (Multimodal)",
        facecolor="#ECFDF5", edgecolor="#10B981", title_color="#065F46",
        title_size=8.5, body_size=7.4, title_y_frac=0.68, body_y_frac=0.28,
    )
    _draw_box(
        ax, 0.234, 0.778, 0.286, 0.068,
        "39 × Local SWA-2048 Layers (Untouched)",
        "Bounded Window = 2,048  •  78 MiB Fixed BF16 KV",
        facecolor="#F1F5F9", edgecolor="#94A3B8", title_color="#334155",
        title_size=8.5, body_size=7.4, title_y_frac=0.68, body_y_frac=0.28,
    )
    _draw_box(
        ax, 0.548, 0.778, 0.414, 0.068,
        "13 × Global NoPE Layers [3, 7, 11, ..., 51]  →  NoPE-Indexer",
        "32Q : 2KV (16:1 GQA) • No RoPE • Uncompressed BF16 Main KV (1,664 MiB @ 128k)",
        facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E3A8A",
        title_size=8.5, body_size=7.35, lw=1.8, title_y_frac=0.68, body_y_frac=0.28,
    )
    _draw_arrow(ax, (0.214, 0.812), (0.228, 0.812), color="#64748B")
    _draw_arrow(ax, (0.528, 0.812), (0.542, 0.812), color="#2563EB", lw=1.8)

    # Main Lower Container: Inside One Global NoPE Layer
    main_frame = FancyBboxPatch(
        (0.024, 0.050),
        0.952,
        0.690,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FFFFFF",
        edgecolor="#93C5FD",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(main_frame)
    ax.text(
        0.040,
        0.716,
        "Inside Each of the 13 Global NoPE Layers (Zero-Shot Transfer Across BF16 / NVFP4 / GGUF Q4_K_M Backbones)",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color="#1E3A8A",
        zorder=4,
    )

    # 4 well-spaced columns with wide arrow channels (gaps = 0.052–0.056!):
    # Col 1: x=0.040..0.195 (w=0.155)
    # Col 2: x=0.248..0.448 (w=0.200)
    # Col 3: x=0.512..0.716 (w=0.204)
    # Col 4: x=0.782..0.960 (w=0.178)

    _draw_box(
        ax, 0.040, 0.522, 0.155, 0.148,
        "Post-Norm Hidden",
        "h_t ∈ R^6656\nFrozen Base Backbone\n(NVFP4 / GGUF Q4_K_M)",
        facecolor="#F8FAFC", edgecolor="#64748B", title_size=8.8, body_size=7.6,
        title_y_frac=0.77, body_y_frac=0.36,
    )

    _draw_box(
        ax, 0.040, 0.245, 0.155, 0.158,
        "Frozen Q / K / V / Gate",
        "Base Projections Untouched\nUncompressed BF16 KV\n(P = 16 Physical Pages)",
        facecolor="#ECFDF5", edgecolor="#059669", title_color="#065F46",
        title_size=8.6, body_size=7.5, title_y_frac=0.77, body_y_frac=0.36,
    )

    _draw_box(
        ax, 0.248, 0.522, 0.200, 0.148,
        "Decoupled NoPE-Indexer",
        "Direct from Full 6,656-dim h_t\n(68.38 MiB FP8 • 2Q:1KV × 128d)\nZero RoPE • Zero Query Averaging",
        facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E3A8A",
        title_size=8.9, body_size=7.55, lw=1.7, title_y_frac=0.77, body_y_frac=0.36,
    )

    _draw_box(
        ax, 0.248, 0.312, 0.200, 0.148,
        "4-Bit Index Cache (FP4 / INT4)",
        "4-Token Linear Mean + RMS Norm\n72 B/vec (3.56× smaller vs BF16)\n58.5 MiB @ 128k • 468 MiB @ 1M",
        facecolor="#FFF7ED", edgecolor="#EA580C", title_color="#9A3412",
        title_size=8.8, body_size=7.55, lw=1.7, title_y_frac=0.77, body_y_frac=0.36,
    )

    _draw_box(
        ax, 0.512, 0.452, 0.204, 0.218,
        "Exact-Q 4×4 → P=16 Scoring",
        "Every token scores exact q_t\nagainst 4-token sub-blocks\n→ Max-pool 4 sub-blocks / page\n→ Causal Tile-Max (16-tok tiles)\n→ Top-K Pages per KV Head",
        facecolor="#EFF6FF", edgecolor="#0284C7", title_color="#0C4A6E",
        title_size=8.9, body_size=7.5, lw=1.7, title_y_frac=0.84, body_y_frac=0.39,
    )

    _draw_box(
        ax, 0.512, 0.228, 0.204, 0.155,
        "Fused Triton P=16 Kernel",
        "Block-Sparse Flash-Prefill &\nFULL-CUDAGraph Paged Decode\nBudget: 4,096 Default / 1,024 Extreme",
        facecolor="#EEF2FF", edgecolor="#4F46E5", title_color="#312E81",
        title_size=8.9, body_size=7.5, lw=1.7, title_y_frac=0.77, body_y_frac=0.36,
    )

    _draw_box(
        ax, 0.782, 0.452, 0.178, 0.218,
        "Background Summary",
        "Optional (ON / OFF Toggle)\nDyadic 64 × 2^m Summaries\nof Unselected Pages\nON: Cuts Diffuse-Doc KL\nOFF: 100% Exact P=16 Pages",
        facecolor="#F5F3FF", edgecolor="#7C3AED", title_color="#4C1D95",
        title_size=8.9, body_size=7.45, lw=1.6, title_y_frac=0.84, body_y_frac=0.39,
    )

    _draw_box(
        ax, 0.782, 0.228, 0.178, 0.155,
        "Online-LSE Merge & Gate",
        "Zero-Double-Counting Merge\n→ σ(gate_proj) ⊙ Output\n→ Frozen o_proj",
        facecolor="#ECFDF5", edgecolor="#059669", title_color="#065F46",
        title_size=8.8, body_size=7.5, lw=1.6, title_y_frac=0.77, body_y_frac=0.36,
    )

    # Bottom Summary Strip: Deployment & Memory
    _draw_box(
        ax, 0.040, 0.072, 0.920, 0.110,
        "Deployment & Memory Summary on a Single 32 GB GPU (e.g. RTX 5090)",
        "• Native NVFP4 (FP4 Index Cache): 14.59 GiB Weights + 1.63 GiB BF16 Global KV + 58.5 MiB Index Cache + 78 MiB SWA = 20.36 GiB Peak @ 128k (2.66×–3.71× Global-13 Speedup)\n"
        "• GGUF Q4_K_M (INT4 Index Cache): 15.74 GiB Weights + 1.63 GiB BF16 Global KV + 58.5 MiB Index Cache + 78 MiB SWA = 21.46 GiB Peak @ 128k (2.72×–3.63× Global-13 Speedup)",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", title_color=TEXT_DARK, body_color=TEXT_MUTED,
        title_size=8.9, body_size=7.65, lw=1.2, title_y_frac=0.76, body_y_frac=0.32,
    )

    # Clean, strictly non-crossing arrows across wide channels:
    _draw_arrow(ax, (0.118, 0.514), (0.118, 0.412), color="#059669", lw=1.7)
    _draw_arrow(ax, (0.203, 0.596), (0.240, 0.596), color="#2563EB", lw=1.8)
    _draw_arrow(ax, (0.348, 0.514), (0.348, 0.469), color="#EA580C", lw=1.7)
    _draw_arrow(ax, (0.456, 0.596), (0.504, 0.596), color="#0284C7", lw=1.8)
    _draw_arrow(ax, (0.456, 0.390), (0.504, 0.500), color="#EA580C", lw=1.7)
    _draw_arrow(ax, (0.614, 0.444), (0.614, 0.391), color="#4F46E5", lw=1.8)
    _draw_arrow(ax, (0.203, 0.268), (0.504, 0.268), color="#059669", lw=1.75)
    _draw_arrow(ax, (0.724, 0.305), (0.774, 0.305), color="#4F46E5", lw=1.8)
    _draw_arrow(ax, (0.724, 0.562), (0.774, 0.562), color="#7C3AED", lw=1.55, ls="--")
    _draw_arrow(ax, (0.871, 0.444), (0.871, 0.391), color="#7C3AED", lw=1.65, ls="--")

    # Crisp white-pill labels centered inside open channels (zero border touch!):
    _pill_label(ax, 0.480, 0.625, "Exact q_t", "#0284C7", fontsize=7.2)
    _pill_label(ax, 0.480, 0.422, "4-Bit k", "#EA580C", fontsize=7.0)
    _pill_label(ax, 0.749, 0.590, "Unselected", "#7C3AED", fontsize=7.0)
    _pill_label(ax, 0.354, 0.246, "Selected BF16 Main KV Pages (K, V)", "#065F46", fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ==============================================================================
# 4. Standalone Vector SVG (`assets/nope_indexer_background_summary.svg`)
# ==============================================================================

SVG_FONT_SANS = "'DejaVu Sans', 'Segoe UI', Arial, sans-serif"
SVG_FONT_MONO = "'DejaVu Sans Mono', 'Consolas', 'SFMono-Regular', monospace"


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    stroke: str = "none",
    sw: float = 1.0,
    rx: float = 8.0,
    dash: str | None = None,
) -> str:
    attrs = [
        f'x="{x:g}"',
        f'y="{y:g}"',
        f'width="{w:g}"',
        f'height="{h:g}"',
        f'rx="{rx:g}"',
        f'fill="{fill}"',
    ]
    if stroke != "none":
        attrs.append(f'stroke="{stroke}"')
        attrs.append(f'stroke-width="{sw:g}"')
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    return f"  <rect {' '.join(attrs)}/>"


def _svg_rich_inner(expr: str, base_size: float) -> str:
    """Convert ``_{sub}`` and ``^{sup}`` markup into baseline-exact SVG ``<tspan>`` runs."""
    out: list[str] = []
    cur_dy = 0.0
    i = 0
    n = len(expr)
    buf: list[str] = []

    def _flush_normal() -> None:
        nonlocal cur_dy
        if not buf:
            return
        raw_seg = "".join(buf)
        buf.clear()
        if abs(cur_dy) > 1e-6:
            n_lead = len(raw_seg) - len(raw_seg.lstrip(" "))
            trimmed = raw_seg[n_lead:]
            if not trimmed:
                # Trailing space only: carry baseline reset via zero-text or keep cur_dy for next span
                return
            dx_attr = f' dx="{n_lead * base_size * 0.31:.2f}"' if n_lead > 0 else ""
            out.append(f'<tspan{dx_attr} dy="{-cur_dy:g}">{_esc(trimmed)}</tspan>')
            cur_dy = 0.0
        else:
            out.append(_esc(raw_seg))

    while i < n:
        if i + 1 < n and expr[i] in ("_", "^") and expr[i + 1] == "{":
            end = expr.find("}", i + 2)
            if end != -1:
                _flush_normal()
                kind = expr[i]
                inner = _esc(expr[i + 2 : end])
                target_dy = 2.8 if kind == "_" else -3.8
                sub_sz = base_size * (0.76 if kind == "_" else 0.75)
                delta = target_dy - cur_dy
                dy_attr = f' dy="{delta:g}"' if abs(delta) > 1e-6 else ""
                out.append(f'<tspan{dy_attr} font-size="{sub_sz:.2f}">{inner}</tspan>')
                cur_dy = target_dy
                i = end + 1
                continue
        buf.append(expr[i])
        i += 1

    _flush_normal()
    return "".join(out)


def _svg_text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 10.5,
    fill: str = TEXT_DARK,
    weight: str = "normal",
    anchor: str = "start",
    family: str = SVG_FONT_SANS,
    rich: bool = False,
) -> str:
    body = _svg_rich_inner(content, size) if rich else _esc(content)
    w_attr = f' font-weight="{weight}"' if weight != "normal" else ""
    return (
        f'  <text x="{x:g}" y="{y:g}" font-family="{family}" font-size="{size:g}"'
        f'{w_attr} fill="{fill}" text-anchor="{anchor}">{body}</text>'
    )


def _svg_card_header(
    x: float,
    y: float,
    w: float,
    badge_text: str,
    title_text: str,
    *,
    badge_fill: str,
    title_fill: str = TEXT_DARK,
    badge_w: float = 68.0,
    rich_title: bool = False,
) -> list[str]:
    lines = [
        _svg_rect(x + 12, y + 10, badge_w, 20, fill=badge_fill, rx=5),
        _svg_text(
            x + 12 + badge_w / 2.0,
            y + 24,
            badge_text,
            size=9.5,
            fill="#FFFFFF",
            weight="bold",
            anchor="middle",
        ),
        _svg_text(
            x + 20 + badge_w,
            y + 24.5,
            title_text,
            size=11.6,
            fill=title_fill,
            weight="bold",
            anchor="start",
            rich=rich_title,
        ),
        f'  <line x1="{x + 12:g}" y1="{y + 37:g}" x2="{x + w - 12:g}" y2="{y + 37:g}"'
        f' stroke="#E2E8F0" stroke-width="1"/>',
    ]
    return lines


def render_background_summary_svg(out_path: Path) -> None:
    """Emit pure, GitHub-CSP-safe standalone XML SVG for the 4-stage Background Summary & Online-LSE merge."""
    parts: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 700" width="1280" height="700" role="img" aria-labelledby="bg-sum-title bg-sum-desc">',
        "  <title id=\"bg-sum-title\">Adaptive Background Summary &amp; Zero-Double-Counting Online-LSE Merge</title>",
        "  <desc id=\"bg-sum-desc\">Four-stage schematic of 64-token value-salience compression, parameter-free dyadic 2^m pyramid pooling, disjoint unselected remainder n_rem log-mass bias, and pre-gate Online-LSE partition fusion with runtime MUSE_SPARSE_BACKGROUND_SUMMARY=1|0 switch across the 13 Global NoPE layers of Muse-Glimmer-1.5-30B.</desc>",
        "  <defs>",
    ]

    markers = [
        ("arr-blue", "#2563EB"),
        ("arr-violet", "#7C3AED"),
        ("arr-emerald", "#059669"),
        ("arr-teal", "#0D9488"),
        ("arr-amber", "#D97706"),
        ("arr-slate", "#475569"),
    ]
    for mid, mcol in markers:
        parts.extend(
            [
                f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
                f'      <path d="M 0.5 1.2 L 9.2 5 L 0.5 8.8 z" fill="{mcol}"/>',
                "    </marker>",
            ]
        )
    parts.append("  </defs>")

    # Explicit opaque canvas background + subtle frame for identical GitHub Light & Dark rendering:
    parts.append(_svg_rect(0, 0, 1280, 700, fill="#FFFFFF", rx=10))
    parts.append(_svg_rect(1, 1, 1278, 698, fill="none", stroke="#CBD5E1", sw=1.4, rx=9.5))

    # Top Title & Subtitle Banner
    parts.append(
        _svg_text(
            640,
            34,
            "Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge (13 Global NoPE Layers)",
            size=17.5,
            fill="#0F172A",
            weight="bold",
            anchor="middle",
        )
    )
    parts.append(
        _svg_text(
            640,
            56,
            "100% Frozen 30.5B Backbone  •  Uncompressed BF16 Main KV + 72 B/vec 4-Bit Cache  •  Identical 68.38 MiB FP8 Weights (MUSE_SPARSE_BACKGROUND_SUMMARY=1|0)",
            size=10.8,
            fill="#475569",
            anchor="middle",
        )
    )
    parts.append('  <line x1="20" y1="70" x2="1260" y2="70" stroke="#E2E8F0" stroke-width="1.2"/>')

    # ==========================================================================
    # STAGE 1 CARD (Top-Left: x=20..412, y=82..364, w=392, h=282)
    # ==========================================================================
    s1x, s1y, s1w, s1h = 20, 82, 392, 282
    parts.append(_svg_rect(s1x, s1y, s1w, s1h, fill="#F8FAFC", stroke="#93C5FD", sw=1.6, rx=10))
    parts.extend(
        _svg_card_header(
            s1x,
            s1y,
            s1w,
            "STAGE 1",
            "64-Token Value-Salience Pooling",
            badge_fill="#2563EB",
            title_fill="#1E3A8A",
        )
    )

    # 4 x (P=16) physical KV pages diagram
    p_w, p_gap = 84.0, 7.3
    p_x0 = s1x + 17.0
    p_y0 = s1y + 46.0
    for idx in range(4):
        px = p_x0 + idx * (p_w + p_gap)
        lbl = f"Page 4n+{idx}" if idx > 0 else "Page 4n"
        parts.append(_svg_rect(px, p_y0, p_w, 26, fill="#EFF6FF", stroke="#3B82F6", sw=1.15, rx=5))
        parts.append(
            _svg_text(
                px + p_w / 2.0,
                p_y0 + 16.5,
                f"{lbl} (16t)",
                size=8.35,
                fill="#1E3A8A",
                weight="bold",
                anchor="middle",
            )
        )

    # Converging collector bar -> Salience & Slot Residual pills
    bar_y = p_y0 + 33.0
    c_p0 = p_x0 + p_w / 2.0
    c_p1 = p_x0 + (p_w + p_gap) + p_w / 2.0
    c_p2 = p_x0 + 2 * (p_w + p_gap) + p_w / 2.0
    c_p3 = p_x0 + 3 * (p_w + p_gap) + p_w / 2.0
    parts.append(
        f'  <path d="M {c_p0:g} {p_y0 + 26:g} L {c_p0:g} {bar_y:g} L {c_p3:g} {bar_y:g} L {c_p3:g} {p_y0 + 26:g}"'
        ' fill="none" stroke="#64748B" stroke-width="1.2"/>'
    )
    parts.append(
        f'  <line x1="{c_p1:g}" y1="{p_y0 + 26:g}" x2="{c_p1:g}" y2="{bar_y:g}" stroke="#64748B" stroke-width="1.2"/>'
    )
    parts.append(
        f'  <line x1="{c_p2:g}" y1="{p_y0 + 26:g}" x2="{c_p2:g}" y2="{bar_y:g}" stroke="#64748B" stroke-width="1.2"/>'
    )
    parts.append(
        f'  <line x1="{s1x + 104:g}" y1="{bar_y:g}" x2="{s1x + 104:g}" y2="{bar_y + 11:g}" stroke="#2563EB" stroke-width="1.3" marker-end="url(#arr-blue)"/>'
    )
    parts.append(
        f'  <line x1="{s1x + 288:g}" y1="{bar_y:g}" x2="{s1x + 288:g}" y2="{bar_y + 11:g}" stroke="#2563EB" stroke-width="1.3" marker-end="url(#arr-blue)"/>'
    )

    op_y = bar_y + 13.0
    parts.append(_svg_rect(s1x + 16, op_y, 176, 24, fill="#DBEAFE", stroke="#2563EB", sw=1.1, rx=5))
    parts.append(
        _svg_text(
            s1x + 104,
            op_y + 15.5,
            "Value Salience  π_{n,i}",
            size=9.4,
            fill="#1E3A8A",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )
    parts.append(_svg_rect(s1x + 200, op_y, 176, 24, fill="#EDE9FE", stroke="#7C3AED", sw=1.1, rx=5))
    parts.append(
        _svg_text(
            s1x + 288,
            op_y + 15.5,
            "Slot MLP  φ_{K/V}(x + E_{intra})",
            size=9.2,
            fill="#4C1D95",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )

    # Equations box inside Stage 1
    f1_y = op_y + 32.0
    parts.append(_svg_rect(s1x + 14, f1_y, s1w - 28, 108, fill="#FFFFFF", stroke="#CBD5E1", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            s1x + 24,
            f1_y + 21,
            "π_{n,i} = softmax_{i}( ⟨w_{dma}, V_{n,i}⟩ )    (masked −∞ for i ≥ c_{n})",
            size=9.8,
            fill="#0F172A",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s1x + 24,
            f1_y + 44,
            "φ_{K/V}(z) = W_{2} · SiLU(W_{1} z),    E_{intra} ∈ ℝ^{2 × 64 × 128}",
            size=9.7,
            fill="#334155",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s1x + 24,
            f1_y + 68,
            "K̄_{n}^{(0)} = Σ_{i=0}^{63} π_{n,i} · [ K̃_{n,i} + φ_{K}(K̃_{n,i} + E_{intra,K,i}) ]",
            size=9.8,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s1x + 24,
            f1_y + 92,
            "V̄_{n}^{(0)} = Σ_{i=0}^{63} π_{n,i} · [ V_{n,i} + φ_{V}(V_{n,i} + E_{intra,V,i}) ]",
            size=9.8,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s1x + s1w / 2.0,
            s1y + s1h - 11,
            "64 tok = 4 × (P=16) pages • valid count c_{n} ∈ [1, 64] • 72 B/vec 4-bit cache",
            size=8.95,
            fill="#475569",
            anchor="middle",
            rich=True,
        )
    )

    # ==========================================================================
    # STAGE 2 CARD (Top-Center: x=442..834, y=82..364, w=392, h=282)
    # ==========================================================================
    s2x, s2y, s2w, s2h = 442, 82, 392, 282
    parts.append(_svg_rect(s2x, s2y, s2w, s2h, fill="#F8FAFC", stroke="#C4B5FD", sw=1.6, rx=10))
    parts.extend(
        _svg_card_header(
            s2x,
            s2y,
            s2w,
            "STAGE 2",
            "Parameter-Free Dyadic 2^{m} Pyramid",
            badge_fill="#7C3AED",
            title_fill="#4C1D95",
            rich_title=True,
        )
    )

    # Adaptive slot cap C_max(B_eff) 4-pill strip
    caps = [
        ("B_{eff} ≤ 1k", "C_{max} ≤ 64"),
        ("B_{eff} = 2k", "C_{max} ≤ 128"),
        ("B_{eff} = 4k", "C_{max} ≤ 512"),
        ("B_{eff} ≥ 8k", "C_{max} ≤ 1,024"),
    ]
    cw, cgap = 84.5, 8.0
    cx0, cy0 = s2x + 15.0, s2y + 45.0
    for idx, (top_t, bot_t) in enumerate(caps):
        cx = cx0 + idx * (cw + cgap)
        is_def = idx == 2
        parts.append(
            _svg_rect(
                cx,
                cy0,
                cw,
                36,
                fill="#EDE9FE" if is_def else "#FFFFFF",
                stroke="#7C3AED" if is_def else "#CBD5E1",
                sw=1.4 if is_def else 1.0,
                rx=5,
            )
        )
        parts.append(
            _svg_text(
                cx + cw / 2.0,
                cy0 + 14,
                top_t,
                size=8.8,
                fill="#4C1D95" if is_def else "#475569",
                weight="bold",
                anchor="middle",
                rich=True,
            )
        )
        parts.append(
            _svg_text(
                cx + cw / 2.0,
                cy0 + 28.5,
                bot_t,
                size=9.1,
                fill="#1E1B4B" if is_def else "#0F172A",
                weight="bold",
                anchor="middle",
                rich=True,
            )
        )

    # Dyadic 2^m pooling visual tree
    ty0 = cy0 + 45.0
    u_labels = [
        "(K̄^{(0)}, c_{b·2m})",
        "(K̄^{(0)}, c_{b·2m+1})",
        "• • •",
        "(K̄^{(0)}, c_{(b+1)2m−1})",
    ]
    uw = [96.0, 102.0, 34.0, 114.0]
    ugap = 5.3
    ux_cur = s2x + 15.0
    u_centers: list[float] = []
    for lbl, w_box in zip(u_labels, uw):
        u_centers.append(ux_cur + w_box / 2.0)
        if lbl == "• • •":
            parts.append(
                _svg_text(ux_cur + w_box / 2.0, ty0 + 15, lbl, size=10.0, fill="#64748B", weight="bold", anchor="middle")
            )
        else:
            parts.append(_svg_rect(ux_cur, ty0, w_box, 22, fill="#EFF6FF", stroke="#60A5FA", sw=1.0, rx=4))
            parts.append(
                _svg_text(
                    ux_cur + w_box / 2.0,
                    ty0 + 15,
                    lbl,
                    size=8.4,
                    fill="#1E3A8A",
                    weight="bold",
                    anchor="middle",
                    rich=True,
                )
            )
        ux_cur += w_box + ugap

    sb_y = ty0 + 34.0
    for idx in (0, 1, 3):
        parts.append(
            f'  <line x1="{u_centers[idx]:g}" y1="{ty0 + 22:g}" x2="{s2x + s2w / 2.0:g}" y2="{sb_y:g}"'
            ' stroke="#7C3AED" stroke-width="1.15"/>'
        )
    parts.append(_svg_rect(s2x + 42, sb_y, s2w - 84, 23, fill="#F5F3FF", stroke="#7C3AED", sw=1.35, rx=5))
    parts.append(
        _svg_text(
            s2x + s2w / 2.0,
            sb_y + 15.5,
            "Dyadic Super-Block b   (span B_{bg} = 64 · 2^{m} tok)",
            size=9.5,
            fill="#4C1D95",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )

    # Equations box inside Stage 2
    f2_y = sb_y + 30.0
    parts.append(_svg_rect(s2x + 14, f2_y, s2w - 28, 78, fill="#FFFFFF", stroke="#CBD5E1", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            s2x + 24,
            f2_y + 21,
            "m = max(0, ⌈log_{2}( N / (64 · C_{eff}) )⌉),    N_{bg} = ⌈N / B_{bg}⌉ ≤ C_{eff}",
            size=9.6,
            fill="#0F172A",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s2x + 24,
            f2_y + 44,
            "K̄_{b}^{(m)} = [ Σ_{u ∈ G(b)} c_{u} K̄_{u}^{(0)} ] / max(1, Σ_{u ∈ G(b)} c_{u})",
            size=9.6,
            fill="#4C1D95",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s2x + 24,
            f2_y + 66,
            "V̄_{b}^{(m)} = [ Σ_{u ∈ G(b)} c_{u} V̄_{u}^{(0)} ] / max(1, Σ_{u ∈ G(b)} c_{u})",
            size=9.6,
            fill="#4C1D95",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s2x + s2w / 2.0,
            s2y + s2h - 11,
            "0 extra parameters • Bounds summary slots @ 128k–256k+ (never starves P=16)",
            size=8.9,
            fill="#475569",
            anchor="middle",
        )
    )

    # ==========================================================================
    # STAGE 3 CARD (Top-Right: x=864..1260, y=82..364, w=396, h=282)
    # ==========================================================================
    s3x, s3y, s3w, s3h = 864, 82, 396, 282
    parts.append(_svg_rect(s3x, s3y, s3w, s3h, fill="#F8FAFC", stroke="#A78BFA", sw=1.6, rx=10))
    parts.extend(
        _svg_card_header(
            s3x,
            s3y,
            s3w,
            "STAGE 3",
            "Disjoint n_{rem} & +ln(n_{rem}) Mass Bias",
            badge_fill="#6D28D9",
            title_fill="#4C1D95",
            rich_title=True,
        )
    )

    # Visual block diagram of P=16 pages inside dyadic block b
    parts.append(
        _svg_text(
            s3x + 16,
            s3y + 54,
            "Completed-Past Block b  ((b+1)·B_{bg} ≤ t_{start}, 8 × P=16 pages):",
            size=9.05,
            fill="#334155",
            weight="bold",
            rich=True,
        )
    )
    sel_set = {0, 3, 5}
    cell_w, cell_gap = 41.5, 4.5
    cell_x0, cell_y0 = s3x + 16.0, s3y + 62.0
    for pidx in range(8):
        cx = cell_x0 + pidx * (cell_w + cell_gap)
        is_sel = pidx in sel_set
        parts.append(
            _svg_rect(
                cx,
                cell_y0,
                cell_w,
                34,
                fill="#DCFCE7" if is_sel else "#EDE9FE",
                stroke="#059669" if is_sel else "#7C3AED",
                sw=1.35,
                rx=4.5,
            )
        )
        parts.append(
            _svg_text(
                cx + cell_w / 2.0,
                cell_y0 + 13,
                f"p{pidx}",
                size=8.6,
                fill="#065F46" if is_sel else "#4C1D95",
                weight="bold",
                anchor="middle",
            )
        )
        parts.append(
            _svg_text(
                cx + cell_w / 2.0,
                cell_y0 + 27.5,
                "∈ S_{t}" if is_sel else "+16t",
                size=8.4,
                fill="#059669" if is_sel else "#6D28D9",
                weight="bold",
                anchor="middle",
                rich=is_sel,
            )
        )

    # Legend pills right under the 8 page cells
    leg_y = cell_y0 + 41.0
    parts.append(_svg_rect(s3x + 16, leg_y, 176, 20, fill="#ECFDF5", stroke="#10B981", sw=1.0, rx=4))
    parts.append(
        _svg_text(
            s3x + 104,
            leg_y + 13.5,
            "Selected S_{t} → Exact KV (0)",
            size=8.55,
            fill="#065F46",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )
    parts.append(_svg_rect(s3x + 198, leg_y, 182, 20, fill="#F5F3FF", stroke="#8B5CF6", sw=1.0, rx=4))
    parts.append(
        _svg_text(
            s3x + 289,
            leg_y + 13.5,
            "Unselected ¬S_{t} → n_{rem} = 80t",
            size=8.55,
            fill="#4C1D95",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )

    # Equations box inside Stage 3
    f3_y = leg_y + 27.0
    parts.append(_svg_rect(s3x + 14, f3_y, s3w - 28, 108, fill="#FFFFFF", stroke="#CBD5E1", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            s3x + 23,
            f3_y + 20,
            "n_{rem,t,b} = I[(b+1)B_{bg} ≤ t_{start}] · Σ_{p ∈ b \\ S(t)} valid_tok(p)",
            size=9.35,
            fill="#0F172A",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s3x + 23,
            f3_y + 43,
            "• n_{rem,t,b} = 0  ⇒  s_{t,h,b}^{bg} = −∞   (Zero Double-Counting)",
            size=9.35,
            fill="#B91C1C",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s3x + 23,
            f3_y + 66,
            "• n_{rem,t,b} > 0  ⇒  s_{t,h,b}^{bg} = α_{h} ⟨q̃_{t,h}, K̄_{b}^{(m)}⟩ / √d + ln(n_{rem,t,b})",
            size=9.2,
            fill="#4C1D95",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s3x + 23,
            f3_y + 90,
            "L_{bg} = ln Σ_{b} exp(s_{t,h,b}^{bg}),   u_{bg} = Σ_{b} softmax_{b}(s^{bg}) · V̄_{b}^{(m)}",
            size=9.25,
            fill="#1E293B",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s3x + s3w / 2.0,
            s3y + s3h - 11,
            "Strict causal guard (b+1)B_{bg} ≤ t_{start} prevents any future-token leakage",
            size=8.9,
            fill="#475569",
            anchor="middle",
            rich=True,
        )
    )

    # ==========================================================================
    # BOTTOM-LEFT CARD: EXACT P=16 SELECTED KV BRANCH (x=20..400, y=400..682)
    # ==========================================================================
    bx1, by1, bw1, bh1 = 20, 400, 380, 282
    parts.append(_svg_rect(bx1, by1, bw1, bh1, fill="#F8FAFC", stroke="#6EE7B7", sw=1.6, rx=10))
    parts.extend(
        _svg_card_header(
            bx1,
            by1,
            bw1,
            "EXACT KV",
            "Selected P=16 BF16 Branch (S_{t})",
            badge_fill="#059669",
            title_fill="#065F46",
            badge_w=74.0,
            rich_title=True,
        )
    )

    parts.append(_svg_rect(bx1 + 14, by1 + 46, bw1 - 28, 84, fill="#ECFDF5", stroke="#34D399", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 64,
            "Decoupled Pure-NoPE 4×4 → P=16 Page Indexer",
            size=10.0,
            fill="#065F46",
            weight="bold",
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 83,
            "• Exact token q_{t} + causal Q_TILE=16 tile-max (0 RoPE)",
            size=9.3,
            fill="#1E293B",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 101,
            "• 4-Bit Index Cache: 72 B/vec (58.5 MiB @ 128k)",
            size=9.3,
            fill="#1E293B",
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 119,
            "• S_{t} = Anchors (Sink 64 + Tail 448/192) ∪ Top-K Pages",
            size=9.3,
            fill="#065F46",
            weight="bold",
            rich=True,
        )
    )

    parts.append(_svg_rect(bx1 + 14, by1 + 138, bw1 - 28, 114, fill="#FFFFFF", stroke="#CBD5E1", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 158,
            "Exact Uncompressed BF16 Main KV Attention (32Q : 2KV)",
            size=9.8,
            fill="#0F172A",
            weight="bold",
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 181,
            "L_{slc} = ln Σ_{j ∈ T(S(t))} exp( ⟨q̃_{t,h}, k̃_{j}⟩ / √d )",
            size=9.65,
            fill="#065F46",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 204,
            "u_{slc} = Σ_{j ∈ T(S(t))} softmax_{j}( ⟨q̃_{t,h}, k̃_{j}⟩ / √d ) · v_{j}",
            size=9.65,
            fill="#065F46",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 230,
            "Active Budget Law:   B_{anc} + B_{slc,dyn} + N_{bg} ≤ B_{eff}",
            size=9.5,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            bx1 + 24,
            by1 + 246,
            "(Dense passthrough with zero drift whenever N ≤ B_{eff})",
            size=8.75,
            fill="#475569",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            bx1 + bw1 / 2.0,
            by1 + bh1 - 11,
            "Fused Triton P=16 Flash-Prefill & Split-K FULL-CUDAGraph Decode",
            size=8.85,
            fill="#475569",
            anchor="middle",
        )
    )

    # ==========================================================================
    # STAGE 4 CARD (Bottom-Center: x=430..950, y=400..682, w=520, h=282)
    # ==========================================================================
    s4x, s4y, s4w, s4h = 430, 400, 520, 282
    parts.append(_svg_rect(s4x, s4y, s4w, s4h, fill="#F8FAFC", stroke="#60A5FA", sw=1.7, rx=10))
    parts.extend(
        _svg_card_header(
            s4x,
            s4y,
            s4w,
            "STAGE 4",
            "Calibrated Pre-Gate Online-LSE Partition Merge",
            badge_fill="#1D4ED8",
            title_fill="#1E3A8A",
        )
    )

    # 4a & 4b side-by-side calibration boxes
    c4_y = s4y + 46.0
    parts.append(_svg_rect(s4x + 14, c4_y, 238, 66, fill="#FFFFFF", stroke="#93C5FD", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            s4x + 24,
            c4_y + 18,
            "1. Horizon-Remainder Scale γ_{rem}",
            size=9.6,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(s4x + 24, c4_y + 38, "N_{rem,t} = Σ_{b} n_{rem,t,b}", size=9.5, fill="#0F172A", rich=True)
    )
    parts.append(
        _svg_text(
            s4x + 24,
            c4_y + 56,
            "γ_{rem} = min(1, B_{slc} / max(1, N_{rem,t}))",
            size=9.4,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )

    parts.append(_svg_rect(s4x + 266, c4_y, 240, 66, fill="#FFFFFF", stroke="#93C5FD", sw=1.15, rx=7))
    parts.append(
        _svg_text(
            s4x + 276,
            c4_y + 18,
            "2. Query-Gate Calibration ψ_{t,h}",
            size=9.6,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s4x + 276,
            c4_y + 38,
            "g_{t} = σ(gate_proj(h_{t})) ∈ (0, 1)^{32×128}",
            size=9.3,
            fill="#0F172A",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s4x + 276,
            c4_y + 56,
            "ψ_{t,h} = δ_{h} + ⟨w_{ψ,h}, [q̃_{t,h} ; g_{t,h}]⟩",
            size=9.45,
            fill="#1E3A8A",
            weight="bold",
            rich=True,
        )
    )

    # 4c Online-LSE Mixing Weight box (y = 522..580, center = 551)
    m4_y = s4y + 122.0
    parts.append(_svg_rect(s4x + 14, m4_y, s4w - 28, 58, fill="#EFF6FF", stroke="#2563EB", sw=1.5, rx=7))
    parts.append(
        _svg_text(
            s4x + 24,
            m4_y + 19,
            "3. Disjoint Two-Partition Online-LSE Mixing Weight (FP32):",
            size=9.7,
            fill="#1E3A8A",
            weight="bold",
        )
    )
    parts.append(
        _svg_text(
            s4x + 24,
            m4_y + 43,
            "λ_{bg} = σ( L_{bg} + ln(γ_{rem}) + ψ_{t,h} − L_{slc} )    [ 0 if N_{rem,t} = 0 or BG = 0 ]",
            size=10.2,
            fill="#0F172A",
            weight="bold",
            rich=True,
        )
    )

    # 4d Pre-Gate Convex Combination box (y = 590..660, center = 625)
    u4_y = s4y + 190.0
    parts.append(_svg_rect(s4x + 14, u4_y, s4w - 28, 68, fill="#ECFDF5", stroke="#059669", sw=1.5, rx=7))
    parts.append(
        _svg_text(
            s4x + 24,
            u4_y + 19,
            "4. Pre-Gate Convex Combination (Strictly BEFORE frozen gate_proj & o_proj):",
            size=9.7,
            fill="#065F46",
            weight="bold",
        )
    )
    parts.append(
        _svg_text(
            s4x + 24,
            u4_y + 42,
            "u_{fused} = (1 − λ_{bg}) · u_{slc} + λ_{bg} · u_{bg}",
            size=11.4,
            fill="#065F46",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s4x + 24,
            u4_y + 60,
            "Exact partition identity at α_{h}=1, γ_{rem}=1, ψ_{t,h}=0 :   1 − λ_{bg} = exp(L_{slc}) / (exp(L_{slc}) + exp(L_{bg}))",
            size=9.0,
            fill="#334155",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            s4x + s4w / 2.0,
            s4y + s4h - 9,
            "Merges exact & summary denominators in O(1) register space without re-scanning KV tokens",
            size=8.85,
            fill="#475569",
            anchor="middle",
        )
    )

    # ==========================================================================
    # RIGHT COLUMN (x=980..1260, y=400..682): ON/OFF SWITCH + FROZEN GATE/O_PROJ
    # ==========================================================================
    rx, ry, rw = 980, 400, 280
    # Top Switch Card (y=400..572, h=172)
    parts.append(_svg_rect(rx, ry, rw, 172, fill="#F8FAFC", stroke="#F59E0B", sw=1.6, rx=10))
    parts.append(_svg_rect(rx + 12, ry + 10, rw - 24, 22, fill="#FEF3C7", stroke="#F59E0B", sw=1.0, rx=5))
    parts.append(
        _svg_text(
            rx + rw / 2.0,
            ry + 25,
            "MUSE_SPARSE_BACKGROUND_SUMMARY",
            size=9.4,
            fill="#92400E",
            weight="bold",
            anchor="middle",
            family=SVG_FONT_MONO,
        )
    )

    # ON pill
    parts.append(_svg_rect(rx + 12, ry + 40, rw - 24, 58, fill="#F5F3FF", stroke="#7C3AED", sw=1.3, rx=6))
    parts.append(
        _svg_text(
            rx + 22,
            ry + 57,
            "= 1  (ON, Default):  λ_{bg} ∈ (0, 1)",
            size=9.6,
            fill="#4C1D95",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            rx + 22,
            ry + 74,
            "• Dyadic 64·2^{m} tail summaries active",
            size=8.9,
            fill="#1E293B",
            rich=True,
        )
    )
    parts.append(
        _svg_text(rx + 22, ry + 90, "• Cuts 32k diffuse KL (−3.1% / −8.7% @ 1k)", size=8.9, fill="#4C1D95", weight="bold")
    )

    # OFF pill (center y = 535, aligns cleanly with Stage 4 box 3 y=522..580!)
    parts.append(_svg_rect(rx + 12, ry + 106, rw - 24, 56, fill="#F0FDFA", stroke="#0D9488", sw=1.3, rx=6))
    parts.append(
        _svg_text(
            rx + 22,
            ry + 123,
            "= 0  (OFF):  λ_{bg} = 0,  N_{bg} = 0",
            size=9.6,
            fill="#115E59",
            weight="bold",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            rx + 22,
            ry + 140,
            "• 100% B_{eff} → exact P=16 KV pages",
            size=8.9,
            fill="#1E293B",
            rich=True,
        )
    )
    parts.append(
        _svg_text(rx + 22, ry + 155, "• 2.20× 256k TTFT & +11.1% Decode TPS", size=8.9, fill="#0F766E", weight="bold")
    )

    # Bottom Frozen Gate & o_proj Card (y=584..682, h=98)
    gy, gh = 584, 98
    parts.append(_svg_rect(rx, gy, rw, gh, fill="#ECFDF5", stroke="#059669", sw=1.6, rx=10))
    parts.append(
        _svg_text(
            rx + rw / 2.0,
            gy + 22,
            "Frozen Base Gate & Output Proj",
            size=10.8,
            fill="#065F46",
            weight="bold",
            anchor="middle",
        )
    )
    parts.append(_svg_rect(rx + 12, gy + 31, rw - 24, 32, fill="#FFFFFF", stroke="#34D399", sw=1.15, rx=6))
    parts.append(
        _svg_text(
            rx + rw / 2.0,
            gy + 51.5,
            "y_{t} = o_proj( σ(gate_proj(h_{t})) ⊙ u_{fused} )",
            size=9.85,
            fill="#0F172A",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )
    parts.append(
        _svg_text(
            rx + rw / 2.0,
            gy + 82,
            "100% Frozen 30.5B Base  •  0 Retraining",
            size=8.95,
            fill="#065F46",
            weight="bold",
            anchor="middle",
        )
    )

    # ==========================================================================
    # CONNECTING VECTOR ARROWS (Zero Crossings, Wide Open Channels)
    # ==========================================================================
    # 1. Stage 1 -> Stage 2
    parts.append(
        '  <line x1="412" y1="223" x2="440" y2="223" stroke="#2563EB" stroke-width="2.1" marker-end="url(#arr-blue)"/>'
    )
    # 2. Stage 2 -> Stage 3
    parts.append(
        '  <line x1="834" y1="223" x2="862" y2="223" stroke="#7C3AED" stroke-width="2.1" marker-end="url(#arr-violet)"/>'
    )
    # 3. Exact KV Branch (Unselected Mask ¬S_t) -> Stage 3 via open corridor y=382
    parts.append(
        '  <path d="M 332 400 L 332 382 L 888 382 L 888 366" fill="none" stroke="#0D9488" stroke-width="1.75"'
        ' stroke-dasharray="5,3.5" marker-end="url(#arr-teal)"/>'
    )
    parts.append(_svg_rect(432, 371, 358, 22, fill="#F0FDFA", stroke="#5EEAD4", sw=1.0, rx=5))
    parts.append(
        _svg_text(
            611,
            385.5,
            "Complement Mask ¬S_{t}  (Selected S_{t} Excluded from n_{rem})",
            size=8.9,
            fill="#0F766E",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )

    # 4. Stage 3 (u_bg, L_bg) -> Stage 4 straight vertical drop at x=920
    parts.append(
        '  <line x1="920" y1="364" x2="920" y2="398" stroke="#7C3AED" stroke-width="2.2" marker-end="url(#arr-violet)"/>'
    )
    parts.append(_svg_rect(932, 371, 94, 22, fill="#F5F3FF", stroke="#C4B5FD", sw=1.0, rx=5))
    parts.append(
        _svg_text(
            979,
            385.5,
            "(u_{bg}, L_{bg})",
            size=9.2,
            fill="#4C1D95",
            weight="bold",
            anchor="middle",
            rich=True,
        )
    )

    # 5. Exact KV Branch (u_slc, L_slc) -> Stage 4
    parts.append(
        '  <line x1="400" y1="551" x2="428" y2="551" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-emerald)"/>'
    )

    # 6. ON/OFF Switch -> Stage 4 Mixing Weight box
    parts.append(
        '  <line x1="980" y1="548" x2="952" y2="548" stroke="#D97706" stroke-width="1.9" stroke-dasharray="4,3" marker-end="url(#arr-amber)"/>'
    )

    # 7. Stage 4 u_fused -> Frozen Base Gate & o_proj
    parts.append(
        '  <line x1="950" y1="628" x2="978" y2="628" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-emerald)"/>'
    )

    parts.append("</svg>")
    svg_xml = "\n".join(parts) + "\n"

    # Structural XML validation before writing:
    root = ET.fromstring(svg_xml)
    if not root.tag.endswith("svg"):
        raise ValueError(f"Expected root <svg> tag, got {root.tag!r}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_xml, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render NoPE-Indexer Architecture, Quantized Hero, E2E Speed/Breakdown, & Background Summary SVG."
    )
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--e2e-json", type=Path, default=DEFAULT_E2E_JSON)
    parser.add_argument("--hero-png", type=Path, default=DEFAULT_HERO_PNG)
    parser.add_argument("--e2e-png", type=Path, default=DEFAULT_E2E_PNG)
    parser.add_argument("--e2e-linear-x-png", type=Path, default=DEFAULT_E2E_LINEAR_X_PNG)
    parser.add_argument("--arch-png", type=Path, default=DEFAULT_ARCH_PNG)
    parser.add_argument("--bg-summary-svg", type=Path, default=DEFAULT_BG_SUMMARY_SVG)
    parser.add_argument(
        "--only-bg-summary-svg",
        action="store_true",
        help="Render only assets/nope_indexer_background_summary.svg without touching existing PNGs.",
    )
    args = parser.parse_args(argv)

    render_background_summary_svg(args.bg_summary_svg)
    print(f"Rendered: {args.bg_summary_svg}")
    if args.only_bg_summary_svg:
        return 0

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    e2e_metrics = json.loads(args.e2e_json.read_text(encoding="utf-8"))
    render_architecture_diagram(args.arch_png)
    render_quantized_hero_chart(metrics, e2e_metrics, args.hero_png)
    render_e2e_speed_and_breakdown_chart(e2e_metrics, args.e2e_png)
    render_e2e_speed_linear_x_comparison_chart(e2e_metrics, args.e2e_linear_x_png)
    print(f"Rendered: {args.arch_png}")
    print(f"Rendered: {args.hero_png}")
    print(f"Rendered: {args.e2e_png}")
    print(f"Rendered: {args.e2e_linear_x_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
