#!/usr/bin/env python3
"""Reproducibly render the 4-panel Phase-3 Zero-Shot Cross-Quantization Transfer chart.

Reads verified empirical metrics directly from
``results/phase3_nvfp4_and_q4_transfer_benchmarks.json`` and writes
``assets/phase3_nvfp4_and_q4_transfer.png`` (GitHub Light/Dark compatible,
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
    REPO_ROOT / "results" / "phase3_nvfp4_and_q4_transfer_benchmarks.json"
)
DEFAULT_OUTPUT_PNG = (
    REPO_ROOT / "assets" / "phase3_nvfp4_and_q4_transfer.png"
)

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

C_BF16 = "#059669"       # Emerald — BF16 + Phase-3 Reference
C_NV_FULL = "#1E3A8A"    # Deep Navy — Native NVFP4 Full
C_NV_ON = "#2563EB"      # Royal Blue — Native NVFP4 + Phase-3 cmp=ON (NVFP4 sum)
C_NV_OFF = "#0284C7"     # Sky Blue — Native NVFP4 + Phase-3 cmp=OFF (NVFP4 sum)
C_Q4_FULL = "#92400E"    # Deep Amber — GGUF Q4 Full
C_Q4_OFF = "#EA580C"     # Vivid Orange — GGUF Q4 + Phase-3 cmp=OFF (Q4_0 sum, pure GGUF)
C_Q4_ON = "#7C3AED"      # Violet — GGUF Q4 + Phase-3 cmp=ON (Q4_0 sum)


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
            "font.size": 9.5,
            "axes.titlesize": 11.0,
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


def render_transfer_chart(metrics: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(17.0, 11.6), dpi=220)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.40,
        wspace=0.22,
        top=0.862,
        bottom=0.072,
        left=0.06,
        right=0.975,
    )

    hw = metrics["hardware_and_protocol"]
    exp_a = metrics["experiment_a_heldout_32k_kl"]
    exp_b = metrics["experiment_b_multi_horizon_ruler"]

    nv_mem = hw["native_nvfp4_backbone"].get("parameter_gib", 14.59)
    q4_mem = hw["gguf_q4_backbone"].get("packed_weight_gib", 15.65)
    pk_nv = hw["peak_vram_gib"].get("nvfp4_16k_128k_ruler", 0.0)
    pk_q4 = hw["peak_vram_gib"].get("gguf_q4_16k_128k_ruler", 0.0)
    swa_mib = max(
        float(hw["max_swa_kv_mib_observed"].get("nvfp4_ruler", 77.9)),
        float(hw["max_swa_kv_mib_observed"].get("gguf_q4_ruler", 77.9)),
    )

    fig.suptitle(
        "Phase-3 Pure-NoPE 4×4→P=16 Indexer: Zero-Shot Transfer to Native NVFP4 & GGUF Q4 Backbones",
        fontsize=14.0,
        fontweight="bold",
        y=0.966,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.916,
        "Identical 68.38 MiB FP8-Packed Indexer Loaded on Both Backbones (0 Retraining Steps, Identical Unpacked FP32 Compute)\n"
        f"Official Meta NVFP4 ({nv_mem:.2f} GiB) & Our llama.cpp-Spec Q4_K_M from Meta BF16 ({q4_mem:.2f} GiB)  •  "
        f"72 B/vec NVFP4 & Q4_0 Summaries  •  RTX 5090 Peak <= {max(pk_nv, pk_q4):.2f} GiB (SWA <= {swa_mib:.1f} MiB)",
        ha="center",
        va="center",
        fontsize=9.1,
        linespacing=1.35,
        color=TEXT_MUTED,
    )

    kl_budgets = ["16384", "8192", "4096", "2048", "1024"]
    kx = np.arange(len(kl_budgets), dtype=float)
    kl_labels = ["16k\n(2×)", "8k\n(4×)", "4k\n(8×)", "2k\n(16×)", "1k\n(32×)"]

    intra = exp_a["intra_backbone_sparse_kl"]
    cross = exp_a["end_to_end_cross_precision_kl_vs_bf16"]
    floor = exp_a["dense_quantization_floor_vs_bf16"]
    bf16_kl = exp_a["bf16_reference_kl"]

    # ------------------------------------------------------------------
    # Panel A: Held-Out 32k Intra-Backbone Sparse Routing KL (Zero-Shot!)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)

    series_a = [
        (bf16_kl["phase3_fp8pack_cmp_on_nvfp4"], "BF16 + Phase-3 (Bundled FP8 + NVFP4 sum, Ref)", C_BF16, "o", 2.6, "-"),
        (intra["nvfp4_phase3_cmp_on_nvfp4"], "NVFP4 + Phase-3 cmp=ON (NVFP4 sum, Intra-KL)", C_NV_ON, "s", 2.4, "-"),
        (intra["nvfp4_phase3_cmp_off_nvfp4"], "NVFP4 + Phase-3 cmp=OFF (NVFP4 sum, Intra-KL)", C_NV_OFF, "^", 2.0, "--"),
        (intra["gguf_q4_phase3_cmp_off_q4summary"], "GGUF Q4 + Phase-3 cmp=OFF (Q4_0 sum, Pure GGUF)", C_Q4_OFF, "D", 2.4, "-"),
        (intra["gguf_q4_phase3_cmp_on_q4summary"], "GGUF Q4 + Phase-3 cmp=ON (Q4_0 sum, Intra-KL)", C_Q4_ON, "P", 2.0, "-."),
    ]
    all_a_vals: list[float] = []
    for dmap, label, col, mk, lw, ls in series_a:
        vals = [float(dmap[b]["mean_softcapped_full_kl"]) for b in kl_budgets]
        all_a_vals.extend(vals)
        ax_a.plot(
            kx,
            vals,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.6,
            label=label,
            zorder=4,
        )

    bf_16k = float(bf16_kl["phase3_fp8pack_cmp_on_nvfp4"]["16384"]["mean_softcapped_full_kl"])
    nv_16k = float(intra["nvfp4_phase3_cmp_on_nvfp4"]["16384"]["mean_softcapped_full_kl"])
    q4_16k = float(intra["gguf_q4_phase3_cmp_off_q4summary"]["16384"]["mean_softcapped_full_kl"])
    bf_8k = float(bf16_kl["phase3_fp8pack_cmp_on_nvfp4"]["8192"]["mean_softcapped_full_kl"])
    nv_8k = float(intra["nvfp4_phase3_cmp_on_nvfp4"]["8192"]["mean_softcapped_full_kl"])
    q4_8k = float(intra["gguf_q4_phase3_cmp_on_q4summary"]["8192"]["mean_softcapped_full_kl"])

    ax_a.text(
        0.025,
        0.96,
        "Zero-Shot Intra-Backbone Routing KL:\n"
        f"• @ 16k: BF16 {bf_16k:.4f} | Q4 {q4_16k:.4f} | NVFP4 {nv_16k:.4f}\n"
        f"• @ 8k:  BF16 {bf_8k:.4f} | Q4 {q4_8k:.4f} | NVFP4 {nv_8k:.4f}\n"
        "• W4A16 Q4 hugs BF16 (2.0×–5.2× below W4A4 NVFP4)",
        transform=ax_a.transAxes,
        fontsize=7.5,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#EFF6FF",
            "edgecolor": C_NV_ON,
            "linewidth": 0.9,
        },
    )

    ax_a.set_yscale("log")
    ax_a.set_title("A. Held-Out 32k Intra-Backbone Sparse KL (Lower Is Better) ↓", pad=10)
    ax_a.set_xticks(kx)
    ax_a.set_xticklabels(kl_labels, fontsize=8.8)
    ax_a.set_xlabel("Active Global Token Budget on Strictly Held-Out 32k Sequences (n=8, 4 Families)", labelpad=6)
    ax_a.set_ylabel("KL(Backbone_Full || Backbone_Sparse) [log] ↓")
    ymin_a = max(0.0008, min(all_a_vals) * 0.55)
    ymax_a = max(all_a_vals) * 3.8
    ax_a.set_ylim(ymin_a, ymax_a)
    ax_a.legend(
        loc="lower right",
        fontsize=7.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel B: End-to-End Cross-Precision KL vs BF16_Full (Floor vs Sparse)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)

    nv_floor = float(floor["nvfp4_full_attention"]["mean_softcapped_full_kl"])
    q4_floor = float(floor["gguf_q4_full_attention"]["mean_softcapped_full_kl"])
    nv_top1 = float(floor["nvfp4_full_attention"]["mean_top1_agreement_pct"])
    q4_top1 = float(floor["gguf_q4_full_attention"]["mean_top1_agreement_pct"])

    ax_b.axhline(
        nv_floor,
        color=C_NV_FULL,
        linestyle="--",
        linewidth=1.8,
        label=f"Dense Floor: NVFP4_Full vs BF16 ({nv_floor:.4f}, Top-1 {nv_top1:.1f}%)",
        zorder=2,
    )
    ax_b.axhline(
        q4_floor,
        color=C_Q4_FULL,
        linestyle=":",
        linewidth=2.0,
        label=f"Dense Floor: GGUF Q4_Full vs BF16 ({q4_floor:.4f}, Top-1 {q4_top1:.1f}%)",
        zorder=2,
    )

    series_b = [
        (bf16_kl["phase3_fp8pack_cmp_on_nvfp4"], "BF16 + Phase-3 (End-to-End vs BF16_Full)", C_BF16, "o", 2.3, "-"),
        (cross["nvfp4_phase3_cmp_on_nvfp4"], "NVFP4 + Phase-3 cmp=ON (vs BF16_Full)", C_NV_ON, "s", 2.4, "-"),
        (cross["nvfp4_phase3_cmp_off_nvfp4"], "NVFP4 + Phase-3 cmp=OFF (vs BF16_Full)", C_NV_OFF, "^", 1.9, "--"),
        (cross["gguf_q4_phase3_cmp_off_q4summary"], "GGUF Q4 + Phase-3 cmp=OFF (vs BF16_Full)", C_Q4_OFF, "D", 2.4, "-"),
        (cross["gguf_q4_phase3_cmp_on_q4summary"], "GGUF Q4 + Phase-3 cmp=ON (vs BF16_Full)", C_Q4_ON, "P", 1.9, "-."),
    ]
    all_b_vals = [nv_floor, q4_floor]
    for dmap, label, col, mk, lw, ls in series_b:
        vals = [float(dmap[b]["mean_softcapped_full_kl"]) for b in kl_budgets]
        all_b_vals.extend(vals)
        ax_b.plot(
            kx,
            vals,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.4,
            label=label,
            zorder=4,
        )

    nv_e2e_8k = float(cross["nvfp4_phase3_cmp_on_nvfp4"]["8192"]["mean_softcapped_full_kl"])
    q4_e2e_8k = float(cross["gguf_q4_phase3_cmp_off_q4summary"]["8192"]["mean_softcapped_full_kl"])
    ax_b.text(
        0.025,
        0.96,
        "Quantization Floor vs Sparse Routing Tax (@ 8k):\n"
        f"• NVFP4: Floor {nv_floor:.4f} → E2E {nv_e2e_8k:.4f} (Δ +{nv_e2e_8k - nv_floor:.4f})\n"
        f"• GGUF Q4: Floor {q4_floor:.4f} → E2E {q4_e2e_8k:.4f} (Δ +{q4_e2e_8k - q4_floor:.4f})\n"
        "• GGUF Q4 @ 1k (0.1019) beats Dense NVFP4 (0.1725)!",
        transform=ax_b.transAxes,
        fontsize=7.4,
        ha="left",
        va="top",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#FFF7ED",
            "edgecolor": C_Q4_OFF,
            "linewidth": 0.9,
        },
    )

    ax_b.set_yscale("log")
    ax_b.set_title("B. End-to-End KL vs BF16_Full: Quant Floor vs Sparse Tax ↓", pad=10)
    ax_b.set_xticks(kx)
    ax_b.set_xticklabels(kl_labels, fontsize=8.8)
    ax_b.set_xlabel("Active Global Token Budget on Held-Out 32k Sequences (n=8)", labelpad=6)
    ax_b.set_ylabel("KL(BF16_Full || Model) [log] ↓")
    ax_b.set_ylim(max(0.001, min(all_b_vals) * 0.55), max(all_b_vals) * 4.5)
    ax_b.legend(
        loc="lower right",
        fontsize=6.9,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel C: Multi-Horizon 16k -> 128k RULER at Aggressive B=2,048 (64x @ 128k)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    _style_ax(ax_c)
    horizons = ["16k", "32k", "64k", "128k"]
    hx = np.arange(len(horizons), dtype=float)
    r_vars = exp_b["variants"]
    r_bf16 = exp_b["bf16_reference_variants"]

    bar_defs_c = [
        (r_bf16["phase3_cmp_on_nvfp4"], "2048", "BF16 + Phase-3 (NVFP4 sum, Ref)", C_BF16),
        (r_vars["nvfp4_full_attention"], "full", "Native NVFP4 Full (Dense Ref)", C_NV_FULL),
        (r_vars["nvfp4_phase3_cmp_on_nvfp4"], "2048", "NVFP4 + Phase-3 cmp=ON @ 2k", C_NV_ON),
        (r_vars["nvfp4_phase3_cmp_off_nvfp4"], "2048", "NVFP4 + Phase-3 cmp=OFF @ 2k", C_NV_OFF),
        (r_vars["gguf_q4_full_attention"], "full", "GGUF Q4 Full (Dense Ref)", C_Q4_FULL),
        (r_vars["gguf_q4_phase3_cmp_off_q4summary"], "2048", "GGUF Q4 + Phase-3 cmp=OFF @ 2k", C_Q4_OFF),
        (r_vars["gguf_q4_phase3_cmp_on_q4summary"], "2048", "GGUF Q4 + Phase-3 cmp=ON @ 2k", C_Q4_ON),
    ]
    bw_c = 0.118
    offs_c = (np.arange(len(bar_defs_c)) - (len(bar_defs_c) - 1) / 2.0) * bw_c

    for (vmap, bkey, label, col), off in zip(bar_defs_c, offs_c):
        vals = [float(vmap[h][bkey]["overall_pct"]) for h in horizons]
        bars = ax_c.bar(
            hx + off,
            vals,
            width=bw_c * 0.88,
            color=col,
            alpha=0.92,
            label=label,
            zorder=3,
        )
        for rect, v in zip(bars, vals):
            ax_c.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.0,
                f"{v:.0f}",
                fontsize=6.4,
                fontweight="bold",
                color=col,
                ha="center",
                va="bottom",
                rotation=90,
            )

    ax_c.set_title("C. Multi-Horizon RULER (16k → 128k) at B = 2,048 vs Dense Backbones ↑", pad=10)
    ax_c.set_xticks(hx)
    ax_c.set_xticklabels(["16k\n(8×)", "32k\n(16×)", "64k\n(32×)", "128k\n(64×)"], fontsize=8.8)
    ax_c.set_xlabel("Context Horizon (Compression Ratio at B = 2,048; 13 Subtasks Each)", labelpad=6)
    ax_c.set_ylabel("RULER Overall Accuracy (%) ↑")
    ax_c.set_ylim(0.0, 118.0)
    ax_c.legend(
        loc="lower left",
        ncol=2,
        fontsize=6.7,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.95,
        edgecolor=SPINE_COLOR,
    )

    # ------------------------------------------------------------------
    # Panel D: 4-Horizon Mean RULER Across Budgets (1k / 2k / 8k / Full)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    _style_ax(ax_d)
    avg_q = exp_b["four_horizon_averages_pct"]
    avg_bf = exp_b["bf16_reference_four_horizon_averages_pct"]

    x_b = np.arange(4, dtype=float)
    x_labels = ["B = 1,024\n(128× @ 128k)", "B = 2,048\n(64× @ 128k)", "B = 8,192\n(16× @ 128k)", "Full Attn\n(1× Dense)"]

    def _avg_curve(vdict: dict[str, float], full_val: float) -> list[float]:
        return [
            float(vdict["1024"]),
            float(vdict["2048"]),
            float(vdict["8192"]),
            float(full_val),
        ]

    curves_d = [
        (
            _avg_curve(avg_bf["phase3_cmp_on_nvfp4"], avg_bf["full_attention"]["full"]),
            "BF16 + Phase-3 (NVFP4 sum, Ref)",
            C_BF16,
            "o",
            2.6,
            "-",
        ),
        (
            _avg_curve(avg_q["nvfp4_phase3_cmp_on_nvfp4"], avg_q["nvfp4_full_attention"]["full"]),
            "Native NVFP4 + Phase-3 cmp=ON (NVFP4 sum)",
            C_NV_ON,
            "s",
            2.5,
            "-",
        ),
        (
            _avg_curve(avg_q["nvfp4_phase3_cmp_off_nvfp4"], avg_q["nvfp4_full_attention"]["full"]),
            "Native NVFP4 + Phase-3 cmp=OFF (NVFP4 sum)",
            C_NV_OFF,
            "^",
            2.0,
            "--",
        ),
        (
            _avg_curve(avg_q["gguf_q4_phase3_cmp_off_q4summary"], avg_q["gguf_q4_full_attention"]["full"]),
            "GGUF Q4 + Phase-3 cmp=OFF (Q4_0 sum, Pure GGUF)",
            C_Q4_OFF,
            "D",
            2.5,
            "-",
        ),
        (
            _avg_curve(avg_q["gguf_q4_phase3_cmp_on_q4summary"], avg_q["gguf_q4_full_attention"]["full"]),
            "GGUF Q4 + Phase-3 cmp=ON (Q4_0 sum)",
            C_Q4_ON,
            "P",
            2.0,
            "-.",
        ),
    ]
    all_d_vals: list[float] = []
    for vals, label, col, mk, lw, ls in curves_d:
        all_d_vals.extend(vals)
        ax_d.plot(
            x_b,
            vals,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=6.2,
            label=label,
            zorder=4,
        )

    # Clean non-overlapping end/anchor callout box with 128k & 4-len exact scores:
    nv_on_128 = float(r_vars["nvfp4_phase3_cmp_on_nvfp4"]["128k"]["2048"]["overall_pct"])
    nv_off_128 = float(r_vars["nvfp4_phase3_cmp_off_nvfp4"]["128k"]["2048"]["overall_pct"])
    nv_f_128 = float(r_vars["nvfp4_full_attention"]["128k"]["full"]["overall_pct"])
    q4_off_128 = float(r_vars["gguf_q4_phase3_cmp_off_q4summary"]["128k"]["2048"]["overall_pct"])
    q4_on_128 = float(r_vars["gguf_q4_phase3_cmp_on_q4summary"]["128k"]["2048"]["overall_pct"])
    q4_f_128 = float(r_vars["gguf_q4_full_attention"]["128k"]["full"]["overall_pct"])

    ax_d.text(
        0.025,
        0.40,
        "128k RULER Snapshot (@ B=2,048 vs Full):\n"
        f"• NVFP4: {nv_on_128:.1f}% ON / {nv_off_128:.1f}% OFF (Full {nv_f_128:.1f}%)\n"
        f"• GGUF Q4: {q4_off_128:.1f}% OFF / {q4_on_128:.1f}% ON (Full {q4_f_128:.1f}%)\n"
        f"4-Horizon Mean @ B=8,192:\n"
        f"• NVFP4 {avg_q['nvfp4_phase3_cmp_on_nvfp4']['8192']:.1f}% | GGUF Q4 {avg_q['gguf_q4_phase3_cmp_off_q4summary']['8192']:.1f}%",
        transform=ax_d.transAxes,
        fontsize=7.3,
        ha="left",
        va="center",
        color=TEXT_DARK,
        bbox={
            "boxstyle": "round,pad=0.33",
            "facecolor": "#F0FDF4",
            "edgecolor": C_BF16,
            "linewidth": 0.9,
        },
    )

    ax_d.set_title("D. 4-Horizon (16k–128k) Mean RULER Budget Elasticity ↑", pad=10)
    ax_d.set_xticks(x_b)
    ax_d.set_xticklabels(x_labels, fontsize=8.6)
    ax_d.set_xlabel("Active Global Token Budget (13-Subtask Mean Across 16k / 32k / 64k / 128k)", labelpad=6)
    ax_d.set_ylabel("4-Horizon Mean RULER Accuracy (%) ↑")
    ymin_d = max(0.0, min(all_d_vals) - 18.0) if min(all_d_vals) > 50.0 else 0.0
    ax_d.set_ylim(ymin_d, 105.0)
    ax_d.set_xlim(-0.25, 3.25)
    ax_d.legend(
        loc="lower right",
        fontsize=7.1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=SPINE_COLOR,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Render Phase-3 Zero-Shot Cross-Quantization Transfer 4-panel chart."
    )
    ap.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    ap.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    args = ap.parse_args()
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    render_transfer_chart(metrics, args.output_png)
    print(f"[plot_phase3_nvfp4_and_q4_transfer] Rendered {args.output_png}")


if __name__ == "__main__":
    main()
