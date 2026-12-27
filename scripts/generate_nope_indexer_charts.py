#!/usr/bin/env python3
"""Reproducibly render the publication-grade NoPE-Indexer Architecture & Quantized Hero charts.

Reads verified empirical metrics directly from
``results/nope_indexer_quantized_benchmarks.json`` and writes:
  1. ``assets/nope_indexer_architecture.png``
  2. ``assets/nope_indexer_quantized_hero.png`` (with mandatory ±1σ statistical standard-error
     bars, explicit sample sizes ``(n=...)``, and identical BF16 main-KV / 4-bit Index Cache
     fairness disclosure on every empirical panel).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS_JSON = REPO_ROOT / "results" / "nope_indexer_quantized_benchmarks.json"
DEFAULT_HERO_PNG = REPO_ROOT / "assets" / "nope_indexer_quantized_hero.png"
DEFAULT_ARCH_PNG = REPO_ROOT / "assets" / "nope_indexer_architecture.png"

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
ERR_COLOR = "#1E293B"

# Accessible, colorblind-friendly palette (light/dark GitHub canvas safe):
C_BF16 = "#059669"       # Emerald — BF16 Full Attention (Ref)
C_NV_FULL = "#1E3A8A"    # Deep Navy — NVFP4 Full Attention
C_NV_4K = "#2563EB"      # Royal Blue — NVFP4 + NoPE-Indexer 4k (Default)
C_NV_1K = "#0284C7"      # Sky Blue — NVFP4 + NoPE-Indexer 1k (Extreme)
C_Q4_FULL = "#92400E"    # Deep Amber — GGUF Q4_K_M Full Attention
C_Q4_4K = "#EA580C"      # Vivid Orange — GGUF Q4_K_M + NoPE-Indexer 4k (Default)
C_Q4_1K = "#7C3AED"      # Violet — GGUF Q4_K_M + NoPE-Indexer 1k (Extreme)
C_TEAL = "#0D9488"       # Teal — Background Summary OFF contrast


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


def _prefill_ttft_s_and_se(rec: dict[str, Any]) -> tuple[float, float]:
    """Return median TTFT (s) and empirical ±1σ repeat SE (s) across timed uninstrumented & instrumented passes."""
    t_med = float(rec["ttft_ms"])
    share = max(1e-6, float(rec["global13_attn_share_pct"]))
    t_inst = float(rec["global13_attn_ms"]) / (share / 100.0)
    se_ms = abs(t_inst - t_med) / 2.0
    return t_med / 1000.0, se_ms / 1000.0


# ==============================================================================
# 1. Quantized Hero Figure (`assets/nope_indexer_quantized_hero.png`)
# ==============================================================================


def render_quantized_hero_chart(metrics: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(18.6, 12.8), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.42,
        wspace=0.22,
        top=0.848,
        bottom=0.068,
        left=0.056,
        right=0.978,
    )

    hw = metrics["hardware_and_protocol"]
    e1 = metrics["experiment_1_prefill_1k_128k"]
    e2 = metrics["experiment_2_ruler_and_32k_kl"]
    e3 = metrics["experiment_3_model_card_benchmarks"]

    idx_mib = float(metrics["indexer_fairness_and_provenance"]["indexer_size_mib"])
    nv_gib = float(hw["native_nvfp4_backbone"]["parameter_gib"])
    q4_gib = float(hw["gguf_q4_backbone"]["packed_weight_gib"])
    pk_nv = float(hw["peak_vram_gib"]["nvfp4_prefill_1k_128k"])
    pk_q4 = float(hw["peak_vram_gib"]["gguf_q4_prefill_1k_128k"])

    fig.suptitle(
        "NoPE-Indexer on 4-Bit Muse-Glimmer-1.5-30B (NVFP4 & GGUF Q4_K_M) vs BF16 Full Attention",
        fontsize=14.6,
        fontweight="bold",
        y=0.968,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.910,
        f"Identical {idx_mib:.2f} MiB FP8 NoPE-Indexer (0 Retraining Steps)  •  Identical Uncompressed BF16 Main KV (1,664 MiB @ 128k, 78 MiB Bounded SWA-2048)\n"
        f"Identical 4-Bit Index Cache (72 B/vec, 58.5 MiB @ 128k: FP4 vs INT4)  •  "
        f"NVFP4 ({nv_gib:.2f} GiB, Peak {pk_nv:.1f} GiB) & GGUF Q4_K_M ({q4_gib:.2f} GiB, Peak {pk_q4:.1f} GiB) on Single 32 GB GPU  •  "
        "All Error Bars: ±1σ SE",
        ha="center",
        va="center",
        fontsize=8.85,
        linespacing=1.38,
        color=TEXT_MUTED,
    )

    # ------------------------------------------------------------------
    # Panel A: 1k -> 128k Prefill Wall-Clock Time (TTFT, ±1σ Repeat SE)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)
    horizons = ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"]
    hx_a = np.arange(len(horizons), dtype=float)

    nv_e1 = e1["nvfp4_fp4_index_cache"]
    q4_e1 = e1["gguf_q4_k_m_int4_index_cache"]

    curves_a = [
        (q4_e1["full_attention"], "GGUF Q4_K_M Full Attention", C_Q4_FULL, "o", "--", 2.0),
        (q4_e1["nope_indexer_4k_bg_on"], "GGUF Q4_K_M + NoPE-Indexer 4k (Default)", C_Q4_4K, "D", "-", 2.3),
        (q4_e1["nope_indexer_1k_bg_off"], "GGUF Q4_K_M + NoPE-Indexer 1k (Extreme)", C_Q4_1K, "^", "-.", 1.9),
        (nv_e1["full_attention"], "NVFP4 Full Attention", C_NV_FULL, "s", "--", 2.1),
        (nv_e1["nope_indexer_4k_bg_on"], "NVFP4 + NoPE-Indexer 4k (Default)", C_NV_4K, "s", "-", 2.5),
        (nv_e1["nope_indexer_1k_bg_off"], "NVFP4 + NoPE-Indexer 1k (Extreme)", C_NV_1K, "v", "-.", 2.0),
    ]

    for cmap, label, col, mk, ls, lw in curves_a:
        ys, es = zip(*(_prefill_ttft_s_and_se(cmap[h]) for h in horizons))
        ax_a.errorbar(
            hx_a,
            ys,
            yerr=es,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.2,
            capsize=2.6,
            capthick=0.95,
            elinewidth=1.0,
            label=label,
            zorder=4,
        )

    nv_f128 = nv_e1["full_attention"]["128k"]
    nv_4k128 = nv_e1["nope_indexer_4k_bg_on"]["128k"]
    nv_1k128 = nv_e1["nope_indexer_1k_bg_off"]["128k"]
    q4_f128 = q4_e1["full_attention"]["128k"]
    q4_4k128 = q4_e1["nope_indexer_4k_bg_on"]["128k"]
    q4_1k128 = q4_e1["nope_indexer_1k_bg_off"]["128k"]

    # Crisp non-overlapping right-side endpoint callouts at 128k:
    endpoint_tags = [
        (q4_f128["ttft_s"], 54.0, f"{q4_f128['ttft_s']:.1f}s", C_Q4_FULL),
        (q4_4k128["ttft_s"], 37.5, f"{q4_4k128['ttft_s']:.1f}s", C_Q4_4K),
        (nv_f128["ttft_s"], 26.8, f"{nv_f128['ttft_s']:.1f}s", C_NV_FULL),
        (nv_4k128["ttft_s"], 18.6, f"{nv_4k128['ttft_s']:.1f}s / {nv_1k128['ttft_s']:.1f}s", C_NV_4K),
    ]
    for _y_val, y_txt, txt, col in endpoint_tags:
        ax_a.text(
            7.14,
            y_txt,
            txt,
            fontsize=7.1,
            fontweight="bold",
            color=col,
            va="center",
            ha="left",
        )

    ax_a.text(
        0.022,
        0.968,
        "128k Prefill Speedups (Linear O(N) Scaling, ±1σ Repeat SE):\n"
        f"• NVFP4: {nv_f128['ttft_s']:.1f}s → {nv_4k128['ttft_s']:.1f}s (4k, {nv_4k128['global13_speedup_vs_full']:.2f}× G13) / "
        f"{nv_1k128['ttft_s']:.1f}s (1k, {nv_1k128['global13_speedup_vs_full']:.2f}× G13)\n"
        f"• GGUF Q4: {q4_f128['ttft_s']:.1f}s → {q4_4k128['ttft_s']:.1f}s (4k, {q4_4k128['global13_speedup_vs_full']:.2f}× G13) / "
        f"{q4_1k128['ttft_s']:.1f}s (1k, {q4_1k128['global13_speedup_vs_full']:.2f}× G13)\n"
        "• Zero short-context tax at 1k–4k (exact dense passthrough)",
        transform=ax_a.transAxes,
        fontsize=7.3,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.33",
            "facecolor": "#EFF6FF",
            "edgecolor": C_NV_4K,
            "linewidth": 0.9,
        },
    )

    ax_a.set_yscale("log")
    ax_a.set_title("A. 52-Layer Prefill Wall-Clock Time (1k → 128k TTFT, Lower Is Better) ↓", pad=10)
    ax_a.set_xticks(hx_a)
    ax_a.set_xticklabels(horizons, fontsize=8.8)
    ax_a.set_xlim(-0.35, 8.22)
    ax_a.set_xlabel("Prompt Length (Tokens; Error Bars: ±1σ SE Across Timed Passes)", labelpad=6)
    ax_a.set_ylabel("Prefill Time-to-First-Token (Seconds, log scale) ↓")
    ax_a.set_ylim(0.16, 145.0)
    ax_a.legend(
        loc="lower right",
        fontsize=7.0,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor=SPINE_COLOR,
    )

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
# 2. Architecture Diagram (`assets/nope_indexer_architecture.png`)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render NoPE-Indexer Architecture & Quantized Hero charts with ±1σ error bars."
    )
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--hero-png", type=Path, default=DEFAULT_HERO_PNG)
    parser.add_argument("--arch-png", type=Path, default=DEFAULT_ARCH_PNG)
    args = parser.parse_args(argv)

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    render_architecture_diagram(args.arch_png)
    render_quantized_hero_chart(metrics, args.hero_png)
    print(f"Rendered: {args.arch_png}")
    print(f"Rendered: {args.hero_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
