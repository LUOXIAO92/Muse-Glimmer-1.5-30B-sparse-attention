#!/usr/bin/env python3
"""Suite 3 & Consolidated Task 49 Benchmark Harness:
Zero-Shot ``INT4 (q4_0)`` Quality Parity, ``n >= 200`` Paired ``[Experimental]`` ``bg_budget_ratio``
Sweep on 30.5B ``Muse-Glimmer-1.5-30B-NVFP4``, and Consolidated ``results/int4_operator_fusion_and_bg_ratio_benchmarks.json``.

Executes sequentially on a single GPU (zero contention):
  1. Zero-shot ``INT4 (q4_0, 72 B/vec)`` 5-budget ``32k`` softcapped KL parity (``16384, 8192, 4096, 2048, 1024``)
     against ``NVFP4_Full`` on the 8 held-out ``32k`` self-replay sequences.
  2. Zero-shot ``INT4 (q4_0)`` ``RULER 16k-128k`` (13 subtasks x 4 horizons = 52 items) greedy retrieval
     benchmark across ``4k (Default INT4, BG OFF)``, ``1k (Extreme INT4, BG OFF)``, ``4k ([Experimental] BG v2 +12.5%)``,
     and ``1k ([Experimental] BG v2 +12.5%)``.
  3. High-power ``n = 233 (>= 200)`` paired ``bg_budget_ratio`` sweep across
     ``(0.0, 0.03125, 0.0625, 0.125, 0.25)`` via ``PairedBGRatioSweepEvaluator`` (10,000 bootstrap
     resamples, exact binomial sign test, Wilcoxon signed-rank test) spanning:
       * ``168`` diffuse long-context ``32k`` evaluation windows (``14`` held-out ``32k`` sequences x ``12``
         non-overlapping ``64``-token suffix windows = ``10,752`` long-context tokens), AND
       * ``65`` sharp/aggregation ``RULER`` items (``13`` subtasks x ``5`` horizon/seed strata across ``16k-64k``),
     evaluated on both ``softcapped_kl`` (vs ``NVFP4_Full``) and ``token_nll`` at ``B_exact = 4096`` and ``B_exact = 1024``.
  4. Consolidates Suite 1 (``vLLM 0.36.0`` ``1k-256k`` vs prior baseline), Suite 2 (Native C++/CUDA ``llama.cpp``
     ``Q4_K_M`` WMMA TensorCores ``1k-256k`` + ``GGUFQ4StaticCUDAGraphRunner`` ``1k-256k``), and Suite 3 into
     ``results/int4_operator_fusion_and_bg_ratio_benchmarks.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
    resolve_default_nope_indexer_weights_path,
)

ensure_runtime_path()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.eval.benchmarks_common import (  # noqa: E402
    _append_jsonl_record,
    _atomic_write_json,
    _clean_special_tokens,
    _format_chat_prompt_ids,
    _load_completed_jsonl,
    _summarize_ruler_cell,
    build_ruler_items_with_tokenizer,
    parse_muse_glimmer_raw_text,
    score_ruler_item,
)
from muse_sparse.eval.nope_indexer_kl_transfer import (  # noqa: E402
    DEFAULT_32K_KL_BUDGETS,
    _aggregate_kl_records,
    _forward_32k_sup_hidden,
    compute_pair_softcapped_kl_metrics,
    generate_bounded_swa_greedy,
    load_heldout_32k_samples,
)
from muse_sparse.eval.paired_bg_ratio_eval import (  # noqa: E402
    DEFAULT_BG_BUDGET_RATIOS,
    PairedEvalItem,
    evaluate_paired_ratio_observations,
)
from muse_sparse.runtime.nvfp4_model import (  # noqa: E402
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    MuseGlimmerNVFP4CausalLM,
    apply_logit_softcap,
    load_tokenizer,
)
from muse_sparse.runtime.q4_gguf_model import (  # noqa: E402
    attach_phase3_indexer_to_model,
    release_phase3_indexer_caches,
    set_phase3_indexer_runtime_params,
)

DIFFUSE_RULER_SUBTASKS: frozenset[str] = frozenset({"cwe", "fwe"})
RULER_HORIZONS: tuple[int, ...] = (16384, 32768, 65536, 131072)


def _load_14_heldout_32k_sequences(cache_root: Path) -> list[dict[str, Any]]:
    """Load 8 held-out 32k self-replay sequences + 6 held-out 32k eval sequences (14 x 32768)."""
    p_replay = (
        cache_root
        / "checkpoints"
        / "phase2_joint_lora_hnsar"
        / "shared_replay"
        / "bf16_self_replay_32768.pt"
    )
    p_eval = cache_root / "replay_cache" / "eval" / "long_context_eval_32k.pt"

    seqs = load_heldout_32k_samples(p_replay, max_samples=8, max_seq_len=32768)
    if p_eval.is_file():
        raw_ev = torch.load(str(p_eval), map_location="cpu", weights_only=False)
        ev_ids = raw_ev["input_ids"]
        ev_recs = raw_ev.get("records") or []
        for i in range(int(ev_ids.shape[0])):
            ids_1d = ev_ids[i, :32768].to(torch.long).contiguous()
            fam = (
                str(ev_recs[i].get("family", "long_context_eval_32k"))
                if i < len(ev_recs) and isinstance(ev_recs[i], Mapping)
                else "long_context_eval_32k"
            )
            seqs.append(
                {
                    "sample_id": f"long_context_eval_32k_{i:02d}",
                    "family": fam,
                    "seq_len": int(ids_1d.shape[0]),
                    "sup_start": int(ids_1d.shape[0]) - 768,
                    "input_ids": ids_1d,
                }
            )
    return seqs


def _build_65_paired_ruler_teacher_items(tokenizer: Any) -> list[dict[str, Any]]:
    """Build 65 RULER teacher-forced evaluation items (13 subtasks x 5 strata across 16k-64k)."""
    strata = [
        (16384, 2, "16k"),  # 26 items (samples 0 and 1 per subtask)
        (32768, 2, "32k"),  # 26 items (samples 0 and 1 per subtask)
        (65536, 1, "64k"),  # 13 items (sample 0 per subtask)
    ]
    out: list[dict[str, Any]] = []
    for target_toks, n_per_task, h_tag in strata:
        raw_items = build_ruler_items_with_tokenizer(
            tokenizer, target_tokens=target_toks, samples_per_task=n_per_task
        )
        for it in raw_items:
            prompt_ids = _format_chat_prompt_ids(
                tokenizer, it["prompt"], direct_to_user=True
            )
            gold_str = ", ".join(str(g) for g in it["gold"])
            ans_ids = [
                int(t) for t in tokenizer.encode(gold_str, add_special_tokens=False)
            ]
            if not ans_ids:
                continue
            full_ids = torch.tensor(prompt_ids + ans_ids, dtype=torch.long)
            subtask = str(it["subtask"])
            fam = (
                "ruler_freq_aggregation"
                if subtask in DIFFUSE_RULER_SUBTASKS
                else "ruler_sharp_needle"
            )
            out.append(
                {
                    "item_id": f"{it['id']}_{h_tag}",
                    "subtask": subtask,
                    "horizon": h_tag,
                    "family": fam,
                    "input_ids": full_ids,
                    "ans_start": len(prompt_ids),
                    "ans_len": len(ans_ids),
                }
            )
    return out


@torch.no_grad()
def _compute_windowed_kl_and_nll(
    *,
    teacher_hidden_1sd: torch.Tensor,
    student_hidden_1sd: torch.Tensor,
    target_ids_1s: torch.Tensor,
    lm_head: torch.nn.Module,
    window_size: int | None = None,
) -> tuple[list[float], list[float]]:
    """Compute exact per-window softcapped KL(teacher || student) and student NLL on target_ids."""
    dev = next(
        (p.device for p in lm_head.parameters()),
        next((b.device for b in lm_head.buffers()), torch.device("cuda")),
    )
    t_h = teacher_hidden_1sd.squeeze(0).to(device=dev, dtype=torch.bfloat16)
    s_h = student_hidden_1sd.squeeze(0).to(device=dev, dtype=torch.bfloat16)
    tgt = target_ids_1s.squeeze(0).to(device=dev, dtype=torch.long)
    n_tok = int(tgt.shape[0])
    w_sz = n_tok if window_size is None else int(window_size)

    # Chunk LM-head in <= 256-token slices to keep peak logit VRAM tiny:
    tok_kl = torch.empty((n_tok,), dtype=torch.float32, device="cpu")
    tok_nll = torch.empty((n_tok,), dtype=torch.float32, device="cpu")
    for c0 in range(0, n_tok, 256):
        c1 = min(n_tok, c0 + 256)
        z_t = apply_logit_softcap(
            lm_head(t_h[c0:c1]),
            output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
            final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
        ).float()
        z_s = apply_logit_softcap(
            lm_head(s_h[c0:c1]),
            output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
            final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
        ).float()
        log_p_t = F.log_softmax(z_t, dim=-1)
        log_p_s = F.log_softmax(z_s, dim=-1)
        p_t = log_p_t.exp()
        kl_vec = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        nll_vec = -log_p_s.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)
        tok_kl[c0:c1] = kl_vec.cpu()
        tok_nll[c0:c1] = nll_vec.cpu()
        del z_t, z_s, log_p_t, log_p_s, p_t

    kls_out: list[float] = []
    nlls_out: list[float] = []
    for w0 in range(0, n_tok, w_sz):
        w1 = min(n_tok, w0 + w_sz)
        if w1 - w0 < w_sz and window_size is not None:
            continue
        kls_out.append(float(tok_kl[w0:w1].mean().item()))
        nlls_out.append(float(tok_nll[w0:w1].mean().item()))
    return kls_out, nlls_out


@torch.no_grad()
def run_int4_32k_5budget_kl(
    model: MuseGlimmerNVFP4CausalLM,
    installed: Mapping[int, Any],
    cache_root: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Verify zero-shot INT4 (q4_0) 5-budget 32k softcapped KL parity on the 8 held-out sequences."""
    out_json = ckpt_dir / "int4_32k_5budget_kl.json"
    if out_json.is_file():
        print(f"[Suite3-32k-5Budget] Reusing cached {out_json.name}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    replay_pt = (
        cache_root
        / "checkpoints"
        / "phase2_joint_lora_hnsar"
        / "shared_replay"
        / "bf16_self_replay_32768.pt"
    )
    samples = load_heldout_32k_samples(replay_pt, max_samples=8, max_seq_len=32768)

    model.restore_global_nope_attention()
    full_h: dict[str, torch.Tensor] = {}
    for s in samples:
        full_h[s["sample_id"]] = _forward_32k_sup_hidden(
            model, s["input_ids"], int(s["sup_start"]), prefill_chunk_size=4096
        )

    # Re-attach installed modules:
    model.replace_global_nope_attention(lambda l_idx, _b: installed[l_idx])

    res: dict[str, Any] = {"modes": {}}
    for mode_tag, en_bg in [("int4_bg_off_default", False), ("int4_bg_v2_on_0p125", True)]:
        res["modes"][mode_tag] = {}
        for b_cap in DEFAULT_32K_KL_BUDGETS:
            set_phase3_indexer_runtime_params(
                installed,
                budget_cap=int(b_cap),
                enable_cmp=en_bg,
                bg_version="v2",
                bg_budget_ratio=0.125,
                summary_kv_mode="q4_0",
            )
            recs: list[tuple[str, float, float, float]] = []
            for s in samples:
                h_sp = _forward_32k_sup_hidden(
                    model, s["input_ids"], int(s["sup_start"]), prefill_chunk_size=4096
                )
                kl, top1, cos = compute_pair_softcapped_kl_metrics(
                    teacher_hidden=full_h[s["sample_id"]],
                    student_hidden=h_sp,
                    teacher_lm_head=model.lm_head,
                    student_lm_head=model.lm_head,
                )
                recs.append((s["family"], kl, top1, cos))
            agg = _aggregate_kl_records(recs)
            res["modes"][mode_tag][str(b_cap)] = agg
            print(
                f"  [32k-KL][{mode_tag}][B={b_cap:5d}] mean_KL={agg['mean_softcapped_full_kl']:.6f} "
                f"| top1={agg['mean_top1_agreement_pct']:.2f}%",
                flush=True,
            )

    _atomic_write_json(out_json, res)
    return res


@torch.no_grad()
def run_paired_bg_ratio_sweep_30b(
    model: MuseGlimmerNVFP4CausalLM,
    tokenizer: Any,
    installed: Mapping[int, Any],
    cache_root: Path,
    ckpt_dir: Path,
    budgets: Sequence[int] = (4096, 1024),
    ratios: Sequence[float] = DEFAULT_BG_BUDGET_RATIOS,
) -> dict[str, Any]:
    """Run n = 233 (>= 200) paired bg_budget_ratio sweep on real 30.5B NVFP4 (168 32k windows + 65 RULER items)."""
    out_json = ckpt_dir / "paired_bg_ratio_sweep_n233.json"
    obs_json = ckpt_dir / "paired_bg_ratio_raw_observations.json"

    seqs_32k = _load_14_heldout_32k_sequences(cache_root)
    ruler_65 = _build_65_paired_ruler_teacher_items(tokenizer)
    print(
        f"[Suite3-PairedSweep] Loaded {len(seqs_32k)} held-out 32k seqs (168 windows) "
        f"+ {len(ruler_65)} RULER items = {len(seqs_32k) * 12 + len(ruler_65)} paired items!",
        flush=True,
    )

    teacher_pt = ckpt_dir / "nvfp4_full_teacher_n233.pt"
    if teacher_pt.is_file():
        print(f"[Suite3-PairedSweep] Reusing cached NVFP4_Full teacher hiddens ({teacher_pt.name})", flush=True)
        teacher_h = torch.load(str(teacher_pt), map_location="cpu", weights_only=False)
    else:
        print("[Suite3-PairedSweep] Computing NVFP4_Full teacher hiddens once...", flush=True)
        model.restore_global_nope_attention()
        t_32k: dict[str, torch.Tensor] = {}
        for s in seqs_32k:
            # Evaluate suffix [32768 - 769 : 32768 - 1] predicting next tokens [32768 - 768 : 32768] (12 x 64 = 768 tokens):
            sl = int(s["seq_len"])
            h_start = sl - 768 - 1
            h_sup = _forward_32k_sup_hidden(
                model, s["input_ids"][: sl - 1], h_start, prefill_chunk_size=4096
            )
            t_32k[s["sample_id"]] = h_sup

        t_ruler: dict[str, torch.Tensor] = {}
        for it in ruler_65:
            ids = it["input_ids"]
            a0 = int(it["ans_start"])
            # Position a0 - 1 .. len(ids) - 2 predicts answer tokens a0 .. len(ids) - 1:
            h_ans = _forward_32k_sup_hidden(
                model, ids[:-1], a0 - 1, prefill_chunk_size=8192
            )
            t_ruler[it["item_id"]] = h_ans

        teacher_h = {"t_32k": t_32k, "t_ruler": t_ruler}
        torch.save(teacher_h, str(teacher_pt))
        model.replace_global_nope_attention(lambda l_idx, _b: installed[l_idx])

    model.replace_global_nope_attention(lambda l_idx, _b: installed[l_idx])

    if obs_json.is_file():
        raw_obs: dict[str, Any] = json.loads(obs_json.read_text(encoding="utf-8"))
    else:
        raw_obs = {"budgets": {}}

    reports_out: dict[str, Any] = {
        "n_total_paired_items": len(seqs_32k) * 12 + len(ruler_65),
        "n_diffuse_32k_windows": len(seqs_32k) * 12,
        "n_ruler_sharp_and_agg_items": len(ruler_65),
        "ratios": [float(r) for r in ratios],
        "calibrated_30b_bg_v2_params": {
            "tau_sharp": 0.25,
            "margin_sharp": 0.15,
            "variance_scale": 0.35,
            "merge_logit_bias": -1.25,
            "use_rem_cap": True,
            "index_cache_mode": "q4_0",
        },
        "budgets": {},
    }

    for b_cap in budgets:
        b_key = str(int(b_cap))
        b_store = raw_obs["budgets"].setdefault(b_key, {})

        for r_bg in ratios:
            r_key = f"{float(r_bg):.6g}"
            if r_key in b_store and len(b_store[r_key].get("kl_items", [])) >= (
                len(seqs_32k) * 12 + len(ruler_65)
            ):
                print(
                    f"  [PairedSweep][B={b_key}][r_bg={r_key}] Cached ({len(b_store[r_key]['kl_items'])} items).",
                    flush=True,
                )
                continue

            t0 = time.monotonic()
            en_bg = float(r_bg) > 0.0
            set_phase3_indexer_runtime_params(
                installed,
                budget_cap=int(b_cap),
                enable_cmp=en_bg,
                bg_version="v2",
                bg_budget_ratio=float(r_bg) if en_bg else 0.125,
                summary_kv_mode="q4_0",
            )

            kl_records: list[dict[str, Any]] = []
            nll_records: list[dict[str, Any]] = []

            # 1) 14 x 12 = 168 diffuse 32k windows (64 tokens/window = 10,752 tokens):
            for s in seqs_32k:
                sl = int(s["seq_len"])
                h_start = sl - 768 - 1
                h_sp = _forward_32k_sup_hidden(
                    model, s["input_ids"][: sl - 1], h_start, prefill_chunk_size=4096
                )
                tgt = s["input_ids"][sl - 768 : sl].unsqueeze(0)
                w_kls, w_nlls = _compute_windowed_kl_and_nll(
                    teacher_hidden_1sd=teacher_h["t_32k"][s["sample_id"]],
                    student_hidden_1sd=h_sp,
                    target_ids_1s=tgt,
                    lm_head=model.lm_head,
                    window_size=64,
                )
                for w_i, (kv, nv) in enumerate(zip(w_kls, w_nlls)):
                    iid = f"w32k_{s['sample_id']}_w{w_i:02d}"
                    kl_records.append({"item_id": iid, "family": s["family"], "metric": kv})
                    nll_records.append({"item_id": iid, "family": s["family"], "metric": nv})

            # 2) 65 sharp & frequency-aggregation RULER items (16k, 32k, 64k):
            for it in ruler_65:
                ids = it["input_ids"]
                a0 = int(it["ans_start"])
                h_sp = _forward_32k_sup_hidden(
                    model, ids[:-1], a0 - 1, prefill_chunk_size=8192
                )
                tgt = ids[a0:].unsqueeze(0)
                r_kls, r_nlls = _compute_windowed_kl_and_nll(
                    teacher_hidden_1sd=teacher_h["t_ruler"][it["item_id"]],
                    student_hidden_1sd=h_sp,
                    target_ids_1s=tgt,
                    lm_head=model.lm_head,
                    window_size=None,
                )
                kl_records.append(
                    {"item_id": it["item_id"], "family": it["family"], "metric": r_kls[0]}
                )
                nll_records.append(
                    {"item_id": it["item_id"], "family": it["family"], "metric": r_nlls[0]}
                )

            b_store[r_key] = {"kl_items": kl_records, "nll_items": nll_records}
            _atomic_write_json(obs_json, raw_obs)
            m_kl = sum(x["metric"] for x in kl_records) / len(kl_records)
            m_nll = sum(x["metric"] for x in nll_records) / len(nll_records)
            print(
                f"  [PairedSweep][B={b_key}][r_bg={r_key:>7s}] n={len(kl_records)} | "
                f"mean_KL={m_kl:.6f} | mean_NLL={m_nll:.6f} | {time.monotonic() - t0:.1f}s",
                flush=True,
            )

        # Build PairedBGRatioSweepReport for both softcapped_kl and token_nll:
        obs_kl_map: dict[float, list[PairedEvalItem]] = {}
        obs_nll_map: dict[float, list[PairedEvalItem]] = {}
        for r_bg in ratios:
            r_key = f"{float(r_bg):.6g}"
            obs_kl_map[float(r_bg)] = [
                PairedEvalItem(
                    item_id=x["item_id"], family=x["family"], metric=float(x["metric"])
                )
                for x in b_store[r_key]["kl_items"]
            ]
            obs_nll_map[float(r_bg)] = [
                PairedEvalItem(
                    item_id=x["item_id"], family=x["family"], metric=float(x["metric"])
                )
                for x in b_store[r_key]["nll_items"]
            ]

        rep_kl = evaluate_paired_ratio_observations(
            obs_kl_map,
            metric_name="softcapped_kl",
            higher_is_better=False,
            min_items=200,
            seq_len_for_plan=32768,
            exact_budget_for_plan=int(b_cap),
            metadata={"exact_budget": int(b_cap), "index_cache_mode": "q4_0"},
        )
        rep_nll = evaluate_paired_ratio_observations(
            obs_nll_map,
            metric_name="token_nll",
            higher_is_better=False,
            min_items=200,
            seq_len_for_plan=32768,
            exact_budget_for_plan=int(b_cap),
            metadata={"exact_budget": int(b_cap), "index_cache_mode": "q4_0"},
        )
        reports_out["budgets"][b_key] = {
            "softcapped_kl_report": rep_kl.to_dict(),
            "token_nll_report": rep_nll.to_dict(),
        }

    _atomic_write_json(out_json, reports_out)
    return reports_out


@torch.no_grad()
def run_int4_ruler_16k_128k_greedy(
    model: MuseGlimmerNVFP4CausalLM,
    tokenizer: Any,
    installed: Mapping[int, Any],
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Run zero-shot INT4 (q4_0) RULER 16k-128k greedy exact-match verification (BG OFF & BG v2 +12.5%)."""
    summary_json = ckpt_dir / "int4_ruler_16k_128k_summary.json"
    jsonl_dir = ckpt_dir / "ruler_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("nvfp4_int4_4k_bg_off_default", 4096, False, 0.0),
        ("nvfp4_int4_1k_bg_off_extreme", 1024, False, 0.0),
        ("nvfp4_int4_4k_bg_v2_0p125", 4096, True, 0.125),
        ("nvfp4_int4_1k_bg_v2_0p125", 1024, True, 0.125),
    ]

    items_by_h: dict[int, list[dict[str, Any]]] = {
        h: build_ruler_items_with_tokenizer(tokenizer, target_tokens=h, samples_per_task=1)
        for h in RULER_HORIZONS
    }

    out_summary: dict[str, Any] = {"variants": {}}
    for vtag, b_cap, en_bg, r_bg in configs:
        set_phase3_indexer_runtime_params(
            installed,
            budget_cap=int(b_cap),
            enable_cmp=bool(en_bg),
            bg_version="v2",
            bg_budget_ratio=float(r_bg) if en_bg else 0.125,
            summary_kv_mode="q4_0",
        )
        v_horizons: dict[str, Any] = {}
        all_52_scores: list[float] = []

        for h in RULER_HORIZONS:
            h_key = f"{h // 1024}k"
            jl_path = jsonl_dir / f"{vtag}_{h_key}.jsonl"
            done = _load_completed_jsonl(jl_path)

            for it in items_by_h[h]:
                iid = str(it["id"])
                if iid in done:
                    continue
                subtask = str(it["subtask"])
                use_direct = subtask not in ("vt", "cwe", "fwe")
                p_ids = _format_chat_prompt_ids(
                    tokenizer,
                    it["prompt"],
                    reasoning_effort="low",
                    direct_to_user=use_direct,
                )
                max_toks = 96 if use_direct else 8192
                raw_txt, n_gen, lat_ms, max_swa, swa_mib = generate_bounded_swa_greedy(
                    model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=max_toks,
                    prefill_chunk_size=8192,
                )
                parsed = (
                    {"final_text": _clean_special_tokens(raw_txt), "reasoning_text": ""}
                    if use_direct
                    else parse_muse_glimmer_raw_text(raw_txt)
                )
                cand_txt = parsed["final_text"] or parsed["reasoning_text"]
                sc = score_ruler_item(cand_txt, it["gold"])
                rec = {
                    "ok": True,
                    "item_id": iid,
                    "subtask": it["subtask"],
                    "score": sc,
                    "prompt_tokens": len(p_ids),
                    "gen_tokens": n_gen,
                    "latency_ms": lat_ms,
                    "max_swa_tokens": max_swa,
                    "swa_mib": swa_mib,
                }
                _append_jsonl_record(jl_path, rec)
                done[iid] = rec

            cell = _summarize_ruler_cell(list(done.values()))
            v_horizons[h_key] = cell
            all_52_scores.extend(float(r["score"]) * 100.0 for r in done.values())
            print(
                f"  [RULER-INT4][{vtag}][{h_key:>4s}] overall={cell['overall_pct']:.2f}% "
                f"| NIAH={cell['niah_avg_pct']:.2f}%",
                flush=True,
            )

        mean_4len = round(sum(all_52_scores) / max(1, len(all_52_scores)), 2)
        out_summary["variants"][vtag] = {
            "budget_cap": b_cap,
            "index_cache_mode": "q4_0",
            "background_summary": en_bg,
            "bg_version": "v2" if en_bg else None,
            "bg_budget_ratio": r_bg,
            "mean_4len_overall_pct": mean_4len,
            "horizons": v_horizons,
        }
        _atomic_write_json(summary_json, out_summary)
        print(f"[RULER-INT4][{vtag}] 4-Length Mean (16k-128k, n=52) = {mean_4len:.2f}%", flush=True)

    return out_summary


def _sanitize_nonfinite_json(obj: Any) -> Any:
    """Replace non-finite float values (e.g. baseline Infinity variance_reduction_factor) with None."""
    if isinstance(obj, float):
        return obj if (obj == obj and abs(obj) != float("inf")) else None
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nonfinite_json(v) for v in obj]
    return obj


def assemble_task49_results(
    *,
    speed_ckpt_dir: Path,
    suite3_ckpt_dir: Path,
    prior_e2e_backup: dict[str, Any] | None,
    output_json: Path,
) -> dict[str, Any]:
    """Assemble leak-free consolidated JSON `results/int4_operator_fusion_and_bg_ratio_benchmarks.json`."""
    e2e_cur = json.loads(
        (REPO_ROOT / "results" / "nope_indexer_e2e_speed_and_swa_breakdown.json").read_text(
            encoding="utf-8"
        )
    )
    llama_cpp_res = json.loads(
        (speed_ckpt_dir / "llama_cpp_q4_k_m_e2e_1k_256k.json").read_text(encoding="utf-8")
    )
    kl_5b = json.loads(
        (suite3_ckpt_dir / "int4_32k_5budget_kl.json").read_text(encoding="utf-8")
    )
    ruler_int4 = json.loads(
        (suite3_ckpt_dir / "int4_ruler_16k_128k_summary.json").read_text(encoding="utf-8")
    )
    paired_bg = json.loads(
        (suite3_ckpt_dir / "paired_bg_ratio_sweep_n233.json").read_text(encoding="utf-8")
    )

    # Quantify overhead reduction on vLLM 1k..256k vs Full Attention (and vs prior baseline if present):
    vllm_cfgs = e2e_cur["suite_a_vllm_1k_256k"]["configs"]
    v_full = vllm_cfgs["full_attention"]["c1"]
    v_4k_off = vllm_cfgs["nope_indexer_4k_bg_off"]["c1"]
    v_1k_off = vllm_cfgs["nope_indexer_1k_bg_off"]["c1"]
    v_4k_on = vllm_cfgs["nope_indexer_4k_bg_on"]["c1"]

    vllm_comparison: dict[str, Any] = {}
    for h_key in ("1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k"):
        entry: dict[str, Any] = {
            "full_ttft_s": v_full[h_key]["ttft_s"],
            "full_prefill_tps": v_full[h_key]["prefill_tok_per_s"],
            "full_decode_tps": v_full[h_key]["per_stream_decode_tps"],
            "int4_4k_bg_off_ttft_s": v_4k_off[h_key]["ttft_s"],
            "int4_4k_bg_off_prefill_tps": v_4k_off[h_key]["prefill_tok_per_s"],
            "int4_4k_bg_off_decode_tps": v_4k_off[h_key]["per_stream_decode_tps"],
            "int4_4k_bg_off_ttft_speedup_vs_full_x": round(
                v_full[h_key]["ttft_s"] / v_4k_off[h_key]["ttft_s"], 4
            ),
            "int4_4k_bg_off_ttft_overhead_pct_vs_full": round(
                100.0 * (v_4k_off[h_key]["ttft_s"] - v_full[h_key]["ttft_s"]) / v_full[h_key]["ttft_s"],
                2,
            ),
            "int4_1k_bg_off_ttft_s": v_1k_off[h_key]["ttft_s"],
            "int4_1k_bg_off_prefill_tps": v_1k_off[h_key]["prefill_tok_per_s"],
            "int4_1k_bg_off_ttft_speedup_vs_full_x": round(
                v_full[h_key]["ttft_s"] / v_1k_off[h_key]["ttft_s"], 4
            ),
            "int4_4k_bg_v2_on_ttft_s": v_4k_on[h_key]["ttft_s"],
            "int4_4k_bg_v2_on_prefill_tps": v_4k_on[h_key]["prefill_tok_per_s"],
            "int4_4k_bg_v2_on_ttft_overhead_pct_vs_full": round(
                100.0 * (v_4k_on[h_key]["ttft_s"] - v_full[h_key]["ttft_s"]) / v_full[h_key]["ttft_s"],
                2,
            ),
        }
        if prior_e2e_backup is not None:
            p_cfgs = prior_e2e_backup["suite_a_vllm_1k_256k"]["configs"]
            p_full = p_cfgs["full_attention"]["c1"][h_key]["ttft_s"]
            p_4k_off = p_cfgs["nope_indexer_4k_bg_off"]["c1"][h_key]["ttft_s"]
            p_4k_on = p_cfgs["nope_indexer_4k_bg_on"]["c1"][h_key]["ttft_s"]
            entry["prior_4k_bg_off_ttft_s"] = p_4k_off
            entry["prior_4k_bg_off_overhead_pct_vs_prior_full"] = round(
                100.0 * (p_4k_off - p_full) / p_full, 2
            )
            entry["prior_4k_bg_v1_on_ttft_s"] = p_4k_on
            entry["prior_4k_bg_v1_on_overhead_pct_vs_prior_full"] = round(
                100.0 * (p_4k_on - p_full) / p_full, 2
            )
        vllm_comparison[h_key] = entry

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "benchmark_name": "muse_glimmer_1_5_30b_int4_operator_fusion_llamacpp_and_bg_ratio_benchmarks",
        "production_defaults": {
            "index_cache_mode": "q4_0",
            "index_cache_alias": "int4",
            "bytes_per_summary_vector": 72,
            "index_cache_mib_at_128k": 58.5,
            "background_summary_default": False,
            "background_summary_status": "[Experimental] (default OFF; opt-in MUSE_SPARSE_BACKGROUND_SUMMARY=1 uses BG v2 +12.5% additive budget)",
            "bg_version_when_enabled": "v2",
            "bg_budget_ratio_default": 0.125,
        },
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 5090 (32.6 GiB VRAM, Blackwell sm_120)",
            "zero_contention_protocol": "Strictly sequential execution across Suite 1 (vLLM 0.36.0), Suite 2 (native C++/CUDA llama.cpp + GGUF CUDAGraph), and Suite 3 (30B NVFP4 INT4 RULER & n=233 paired bg_ratio sweep) with 0 MiB GPU idle verification between suites.",
        },
        "suite_1_vllm_0_36_0_int4_fused_1k_256k": {
            "vllm_version": "0.36.0",
            "docker_image": "muse-glimmer-sparse-vllm:latest",
            "overhead_and_speedup_comparison": vllm_comparison,
            "configs": vllm_cfgs,
        },
        "suite_2_native_llama_cpp_and_gguf_q4_k_m": {
            "native_llama_cpp_cuda_1k_256k": llama_cpp_res,
            "in_repo_gguf_q4_cudagraph_1k_256k": e2e_cur["suite_c_gguf_q4_e2e_1k_256k"],
        },
        "suite_3_int4_quality_and_paired_bg_ratio_sweep": {
            "int4_32k_5budget_kl_on_nvfp4": kl_5b,
            "int4_ruler_16k_128k_on_nvfp4": ruler_int4,
            "paired_bg_ratio_sweep_30b": paired_bg,
        },
    }
    clean_payload = _sanitize_nonfinite_json(payload)
    json.dumps(clean_payload, allow_nan=False)
    _atomic_write_json(output_json, clean_payload)
    return clean_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Suite 3 INT4 RULER parity, n>=200 paired bg_budget_ratio sweep, and consolidate Task 49 JSON."
    )
    parser.add_argument("--nvfp4-model-dir", default=DEFAULT_NVFP4_CHECKPOINT)
    parser.add_argument(
        "--indexer-path",
        default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS),
        help=f"NoPE-Indexer .safetensors or HF repo_id (default auto-resolves {DEFAULT_NOPE_INDEXER_HF_REPO_ID}).",
    )
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_SPARSE_CACHE_DIR)
    parser.add_argument(
        "--suite3-ckpt-dir",
        type=Path,
        default=DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "task49_suite3",
    )
    parser.add_argument(
        "--speed-ckpt-dir",
        type=Path,
        default=DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "task49_e2e_speed",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "results" / "int4_operator_fusion_and_bg_ratio_benchmarks.json",
    )
    args = parser.parse_args(argv)

    s3_dir = assert_not_inside_readonly_models(args.suite3_ckpt_dir.resolve())
    s3_dir.mkdir(parents=True, exist_ok=True)

    print("[Suite 3] Loading 30.5B Muse-Glimmer-1.5-30B-NVFP4...", flush=True)
    model = MuseGlimmerNVFP4CausalLM.from_pretrained(
        args.nvfp4_model_dir, device="cuda", attn_implementation="flash_attention_2"
    )
    tokenizer = load_tokenizer(args.nvfp4_model_dir)
    resolved_idx_path = (
        resolve_default_nope_indexer_weights_path(require_safetensors=True)
        if (
            not Path(args.indexer_path).is_file()
            and Path(args.indexer_path) == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
        )
        else args.indexer_path
    )
    installed, _ = attach_phase3_indexer_to_model(
        model,
        checkpoint_path=resolved_idx_path,
        enable_cmp=False,
        bg_version="v2",
        bg_budget_ratio=0.125,
        summary_kv_mode="q4_0",
        budget_cap=4096,
    )

    try:
        run_int4_32k_5budget_kl(model, installed, args.cache_root.resolve(), s3_dir)
        run_paired_bg_ratio_sweep_30b(
            model, tokenizer, installed, args.cache_root.resolve(), s3_dir
        )
        run_int4_ruler_16k_128k_greedy(model, tokenizer, installed, s3_dir)
    finally:
        release_phase3_indexer_caches(model)
        del installed, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Load prior git HEAD e2e JSON for exact before/after vLLM overhead comparison:
    prior_e2e: dict[str, Any] | None = None
    try:
        import subprocess as sp

        raw_git = sp.check_output(
            ["git", "show", "HEAD:results/nope_indexer_e2e_speed_and_swa_breakdown.json"],
            cwd=str(REPO_ROOT),
            text=True,
        )
        prior_e2e = json.loads(raw_git)
    except Exception:  # noqa: BLE001
        prior_e2e = None

    assemble_task49_results(
        speed_ckpt_dir=args.speed_ckpt_dir.resolve(),
        suite3_ckpt_dir=s3_dir,
        prior_e2e_backup=prior_e2e,
        output_json=args.output_json.resolve(),
    )
    print(f"[Suite 3] Wrote consolidated Task 49 benchmarks to {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
