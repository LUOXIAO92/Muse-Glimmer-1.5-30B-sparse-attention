#!/usr/bin/env python3
"""Generate publication-grade 4-panel Phase-2 controlled A/B LoRA ablation figure.

Reads verified empirical metrics directly from
``results/phase2_bf16_joint_lora_hnsar_metrics.json`` and renders
``assets/phase2_ab_lora_ablation.png`` with an opaque light canvas compatible
with GitHub Light & Dark themes.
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
DEFAULT_METRICS_JSON = REPO_ROOT / "results" / "phase2_bf16_joint_lora_hnsar_metrics.json"
DEFAULT_OUTPUT_PNG = REPO_ROOT / "assets" / "phase2_ab_lora_ablation.png"

FIG_BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
SPINE_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

C_DENSE = "#059669"      # Emerald (Dense BF16 Teacher)
C_PHASE1 = "#64748B"     # Slate (Frozen Base + H-NSAR Baseline)
C_QK_ONLY = "#0D9488"    # Teal (Variant B: QK-Only LoRA + H-NSAR)
C_QKVO = "#1D4ED8"       # Royal Blue (Variant A: QKV/O LoRA + H-NSAR)
C_ACCENT = "#7C3AED"     # Violet callout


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
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)


def render_ab_chart(metrics: dict[str, Any], out_path: Path) -> None:
    _configure_rc()
    fig = plt.figure(figsize=(16.0, 10.6), dpi=200)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.22, top=0.87, bottom=0.07, left=0.06, right=0.96)

    fig.suptitle(
        "Phase-2 BF16 Global-NoPE LoRA + H-NSAR Controlled A/B Ablation: QKV/O vs. QK-Only",
        fontsize=15.5,
        fontweight="bold",
        y=0.965,
        color=TEXT_DARK,
    )
    fig.text(
        0.5,
        0.922,
        "Identical 32-Trajectory Native BF16 Self-Replay Corpus (650,960 tok; 16k & 32k)  •  Same Seed (202625) & 48×2 Multi-Budget Schedule  •  13 Global NoPE Layers Only (39 SWA Frozen)",
        ha="center",
        va="center",
        fontsize=10.2,
        color=TEXT_MUTED,
    )

    ab = metrics["ab_eval_bf16_head_to_head"]
    kl = ab["kl_by_variant_and_bucket"]
    needles = ab["heldout_needle_retrieval"]

    # ------------------------------------------------------------------
    # Panel A: Held-Out 32k Live Greedy Needle Retrieval (@ 8,192 budget)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a)
    cats = ["Overall\n(12 cases)", "Numeric KV\n(4 cases)", "UUID Haystack\n(4 cases)", "UUID in Prose\n(4 cases)"]
    x = np.arange(len(cats))
    w = 0.19

    def _needle_vals(entry: dict[str, Any]) -> list[float]:
        bk = entry["by_kind_pct"]
        return [
            float(entry["acc_pct"]),
            float(bk["num_kv_haystack"]),
            float(bk["uuid_haystack"]),
            float(bk["uuid_in_prose"]),
        ]

    v_dense = _needle_vals(needles["dense_teacher"])
    v_p1 = _needle_vals(needles["phase1_hnsar_only_b8192"])
    v_qk = _needle_vals(needles["variant_qk_only_b8192"])
    v_qkvo = _needle_vals(needles["variant_qkvo_b8192"])

    series_a = [
        ("Dense BF16 Teacher (Full 32k)", v_dense, C_DENSE, -1.5 * w),
        ("Baseline H-NSAR Only (@ 8,192)", v_p1, C_PHASE1, -0.5 * w),
        ("QK-Only LoRA + H-NSAR (3.67M)", v_qk, C_QK_ONLY, 0.5 * w),
        ("QKV/O LoRA + H-NSAR (7.35M)", v_qkvo, C_QKVO, 1.5 * w),
    ]
    for label, vals, color, offset in series_a:
        bars = ax_a.bar(x + offset, vals, width=w * 0.90, label=label, color=color, edgecolor="white", linewidth=0.6)
        for b, val in zip(bars, vals):
            lbl_txt = f"{val:.0f}%" if abs(val - round(val)) < 0.05 else f"{val:.1f}%"
            ax_a.text(
                b.get_x() + b.get_width() / 2.0,
                val + 1.8,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.9 if val >= 99.5 else 7.4,
                fontweight="bold" if color in (C_QKVO, C_QK_ONLY) else "normal",
                color=TEXT_DARK,
            )

    ax_a.set_title("A. Held-Out 32k Live Greedy Needle Retrieval (@ 8,192 Budget, ↑)", pad=10, loc="left")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=9.2)
    ax_a.set_ylabel("Exact Needle Match Accuracy (%)")
    ax_a.set_ylim(0, 134)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.legend(loc="upper center", fontsize=7.9, frameon=True, facecolor="white", edgecolor=SPINE_COLOR, ncol=2)
    ax_a.annotate(
        "UUID-in-Prose: 0% → 50% (QK) → 75% (QKV/O)\nQKV/O matches Dense 10/12 (83.3%, +25 pp)",
        xy=(3 + 1.5 * w, 82.0),
        xytext=(2.32, 97.0),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_QKVO,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor=C_QKVO, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=C_QKVO, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    # ------------------------------------------------------------------
    # Panel B: 32k Context Softcapped Full-KL Across Budgets (↓)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    _style_ax(ax_b)
    budgets = ["16384", "8192", "4096"]
    b_labels = ["16,384 Budget\n(2× Compression)", "8,192 Budget\n(4× Compression)", "4,096 Budget\n(8× Compression)"]
    xb = np.arange(len(budgets))
    wb = 0.24

    p1_32 = [kl["phase1_hnsar_only"]["32k"][b]["mean_softcapped_full_kl"] for b in budgets]
    qk_32 = [kl["variant_qk_only"]["32k"][b]["mean_softcapped_full_kl"] for b in budgets]
    qkvo_32 = [kl["variant_qkvo"]["32k"][b]["mean_softcapped_full_kl"] for b in budgets]

    b1 = ax_b.bar(xb - wb, p1_32, width=wb * 0.92, label="Baseline H-NSAR Only", color=C_PHASE1, edgecolor="white")
    b2 = ax_b.bar(xb, qk_32, width=wb * 0.92, label="QK-Only LoRA + H-NSAR (v/o frozen)", color=C_QK_ONLY, edgecolor="white")
    b3 = ax_b.bar(xb + wb, qkvo_32, width=wb * 0.92, label="QKV/O LoRA + H-NSAR", color=C_QKVO, edgecolor="white")

    for bars, color in ((b1, C_PHASE1), (b2, C_QK_ONLY), (b3, C_QKVO)):
        for bar in bars:
            val = bar.get_height()
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.0005,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold" if color != C_PHASE1 else "normal",
                color=TEXT_DARK,
            )

    ax_b.annotate(
        "-54.1% KL\n(QK-Only best)",
        xy=(0, qk_32[0] + 0.0022),
        xytext=(0.55, 0.0225),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_QK_ONLY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=C_QK_ONLY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_QK_ONLY, lw=1.0, connectionstyle="arc3,rad=0.12"),
    )
    ax_b.annotate(
        "-16.5% KL\n(QKV/O best @ 8×)",
        xy=(2 + wb, qkvo_32[2] + 0.0022),
        xytext=(1.75, 0.0310),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_QKVO,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=C_QKVO, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_QKVO, lw=1.0),
    )

    ax_b.set_title("B. 32k Context Overall Softcapped Full-KL Divergence (↓)", pad=10, loc="left")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_labels, fontsize=9.2)
    ax_b.set_ylabel("Mean Softcapped Full-KL vs. Dense Teacher ↓")
    ax_b.set_ylim(0, 0.037)
    ax_b.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor=SPINE_COLOR)

    # ------------------------------------------------------------------
    # Panel C: 32k @ 16,384 Per-Family KL (Retrieval vs. Reasoning Drift)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    _style_ax(ax_c)
    fams = [
        ("uuid_multikey_retrieval", "UUID Multi-Key\nRetrieval"),
        ("multihop_variable_chain", "Multi-Hop\nVariable Chain"),
        ("long_cot_math_code_reasoning", "Long-CoT\nMath / Code"),
        ("diffuse_long_doc_aggregation", "Diffuse Long-Doc\nAggregation"),
    ]
    xc = np.arange(len(fams))
    wc = 0.24

    f_p1 = [kl["phase1_hnsar_only"]["32k"]["16384"]["by_family_kl"][k] for k, _ in fams]
    f_qk = [kl["variant_qk_only"]["32k"]["16384"]["by_family_kl"][k] for k, _ in fams]
    f_qkvo = [kl["variant_qkvo"]["32k"]["16384"]["by_family_kl"][k] for k, _ in fams]

    c1 = ax_c.bar(xc - wc, f_p1, width=wc * 0.92, label="Baseline H-NSAR Only", color=C_PHASE1, edgecolor="white")
    c2 = ax_c.bar(xc, f_qk, width=wc * 0.92, label="QK-Only LoRA + H-NSAR", color=C_QK_ONLY, edgecolor="white")
    c3 = ax_c.bar(xc + wc, f_qkvo, width=wc * 0.92, label="QKV/O LoRA + H-NSAR", color=C_QKVO, edgecolor="white")

    for bars in (c1, c2, c3):
        for bar in bars:
            val = bar.get_height()
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.0008,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=TEXT_DARK,
            )

    ax_c.annotate(
        "-91.7% UUID KL\n(0.0484 → 0.0040)",
        xy=(0, f_qk[0] + 0.003),
        xytext=(0.75, 0.0435),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_QK_ONLY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=C_QK_ONLY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_QK_ONLY, lw=1.0),
    )
    ax_c.annotate(
        "Freezing v_proj/o_proj holds\nReasoning/Diffuse drift to +2.0%\n(vs. +38.6% for QKV/O)",
        xy=(3, f_qk[3] + 0.003),
        xytext=(2.35, 0.039),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_QK_ONLY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor=C_QK_ONLY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_QK_ONLY, lw=1.0),
    )

    ax_c.set_title("C. 32k @ 16,384 Per-Family KL: Retrieval Gains vs. Reasoning Preservation (↓)", pad=10, loc="left")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in fams], fontsize=9.0)
    ax_c.set_ylabel("Family Mean Softcapped Full-KL ↓")
    ax_c.set_ylim(0, 0.056)
    ax_c.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=SPINE_COLOR)

    # ------------------------------------------------------------------
    # Panel D: Same-Seed 48-Step Convergence (Key Concentration + Total Loss)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    _style_ax(ax_d)

    h_qkvo = metrics["variants"]["variant_qkvo"]["training_summary"]["history"]
    h_qk = metrics["variants"]["variant_qk_only"]["training_summary"]["history"]
    steps = np.array([int(r["step"]) + 1 for r in h_qkvo], dtype=float)

    def _ema(arr: list[float], alpha: float = 0.22) -> np.ndarray:
        out = np.empty(len(arr), dtype=float)
        cur = float(arr[0])
        for i, v in enumerate(arr):
            cur = alpha * float(v) + (1.0 - alpha) * cur
            out[i] = cur
        return out

    tot_qkvo = [float(r["total_loss"]) for r in h_qkvo]
    tot_qk = [float(r["total_loss"]) for r in h_qk]
    conc_qkvo = [float(r["key_conc_loss"]) for r in h_qkvo]
    conc_qk = [float(r["key_conc_loss"]) for r in h_qk]

    l1, = ax_d.plot(steps, _ema(tot_qkvo), color=C_QKVO, lw=2.3, label="QKV/O Total Joint Loss (EMA)")
    l2, = ax_d.plot(steps, _ema(tot_qk), color=C_QK_ONLY, lw=2.3, label="QK-Only Total Joint Loss (EMA)")
    ax_d.scatter(steps, tot_qkvo, color=C_QKVO, alpha=0.18, s=14, linewidths=0)
    ax_d.scatter(steps, tot_qk, color=C_QK_ONLY, alpha=0.18, s=14, linewidths=0)
    ax_d.set_xlabel("Optimizer Step (Identical Micro-Batches & Seed 202625, 2× Grad Accum)")
    ax_d.set_ylabel("Total Joint Loss (KL + Layer Out + Router + Conc) ↓", color=TEXT_DARK)
    ax_d.set_ylim(0.38, 1.05)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color(SPINE_COLOR)
    ax_d2.grid(False)
    l3, = ax_d2.plot(steps, _ema(conc_qkvo), color=C_QKVO, lw=1.7, ls="--", alpha=0.85, label="QKV/O Key-Conc Loss (right)")
    l4, = ax_d2.plot(steps, _ema(conc_qk), color=C_QK_ONLY, lw=1.7, ls="--", alpha=0.85, label="QK-Only Key-Conc Loss (right)")
    ax_d2.set_ylabel("Non-Anchor Key-Concentration Loss (B=64 + P=16) ↓", color=TEXT_MUTED)
    ax_d2.set_ylim(2.15, 3.85)

    ax_d.set_title("D. Same-Seed 48-Step Training Dynamics (QKV/O vs. QK-Only)", pad=10, loc="left")
    ax_d.legend(
        handles=[l1, l2, l3, l4],
        loc="upper right",
        fontsize=7.9,
        frameon=True,
        facecolor="white",
        edgecolor=SPINE_COLOR,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=FIG_BG)
    plt.close(fig)
    print(f"Saved chart -> {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Phase-2 controlled A/B LoRA ablation chart.")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PNG)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    render_ab_chart(metrics, args.output)


if __name__ == "__main__":
    main()
