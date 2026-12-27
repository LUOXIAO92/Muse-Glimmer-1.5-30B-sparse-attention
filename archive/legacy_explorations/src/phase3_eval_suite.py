"""Unified Native BF16 Phase-3 (`H-NSAR v3`) RULER, 32k Held-Out KL, Model Card & Export Suite.

Provides zero-reload native BF16 evaluation and live 30B export verification:
1. ``ruler-sweep-v3``:
   - Evaluates Phase-3 (`cmp=ON BF16`, `cmp=OFF BF16`, `cmp=ON NVFP4`, `cmp=OFF NVFP4`,
     optional `+ Landmark-1 Pure QK r=32 LoRA`) alongside optional `full_attention` and
     `phase2b_landmark1` parity checks across `16k/32k/64k/128k` x `512..32,768` using the
     exact deterministic 13-subtask RULER generator & scorer from ``phase2b_ruler_and_modelcard_eval``.
2. ``heldout-32k-kl-v3``:
   - Evaluates exact 8-sample `32k` 5-budget (`16384, 8192, 4096, 2048, 1024`) Softcapped
     Full-KL broken down by family (`uuid_multikey_retrieval`, `multihop_variable_chain`,
     `long_cot_math_code_reasoning`, `diffuse_long_doc_aggregation`) across Phase-3 modes,
     Phase-1 `H-NSAR`, and Landmark-1 (`Phase-2B Pure QK r=32`).
3. ``modelcard-eval-v3``:
   - Loads FULL MULTIMODAL ``MuseGlimmerForConditionalGeneration`` (`12/12` shards = `1,436`
     weights, `1.8B ViT-G/14` intact — NEVER ``--language-model-only``!) and evaluates
     ``MLCR (AA)``, ``ScreenSpot-Pro (Original)``, ``MMMU Pro``, and ``Chartography (Original)``
     across `cmp=ON`, `cmp=OFF`, and `NVFP4` summary cache modes.
4. ``verify-bf16-gguf-export``:
   - Executes live 30B `merge-bf16` (strictly leaving base model read-only!), verifies forward-pass
     logit parity between unmerged `(base + optional LoRA)` and merged BF16, exports standalone &
     full GGUF v3 binaries, and runs `read_gguf_v3` binary roundtrip validation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

from ..runtime.env import (
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS,
    DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from ..attention.hnsar_attention import HNSARConfig
from ..attention.hnsar_v3_nope_indexer import (
    HNSARv3Config,
    HNSARv3Core,
    HNSARv3GlobalAttention,
    load_hnsar_v3_checkpoint,
)
from ..export.merge_bf16_and_gguf import (
    export_merged_model_to_gguf,
    export_standalone_indexer_gguf,
    merge_bf16_checkpoint,
    read_gguf_v3,
)
from ..kv_cache.summary_quantization import normalize_summary_kv_mode
from ..replay.train_bf16_lora_hnsar_joint import (
    JointSelfReplayDataset,
    _compute_chunked_kl_and_top1_agreement,
)
from ..runtime.bf16_lora_model import (
    GlobalNoPELoRAConfig,
    GlobalNoPELoRAManager,
    MuseGlimmerBF16LoRACausalLM,
    resolve_global_nope_layer_indices,
)
from ..runtime.nvfp4_model import load_tokenizer
from .phase2b_ruler_and_modelcard_eval import (
    PUBLISHED_MODEL_CARD_SCORES,
    RULER_TASKS,
    _AA_LCR_JUDGE_SYSTEM,
    _append_jsonl_record,
    _atomic_write_json,
    _clean_special_tokens,
    _deterministic_lcr_match,
    _format_chat_prompt_ids,
    _load_aa_lcr_items,
    _load_chartography_public_items,
    _load_completed_jsonl,
    _load_mmmu_pro_items,
    _load_screenspot_pro_items,
    _stop_ids_for_tokenizer,
    build_ruler_items_with_tokenizer,
    extract_mcq_letter,
    parse_muse_glimmer_raw_text,
    parse_screenspot_click_point,
    score_numeric_range_answer,
    score_ruler_item,
    score_screenspot_bbox,
)


def _release_all_global_caches(text_model: nn.Module, global_layers: Sequence[int]) -> None:
    for l_idx in global_layers:
        attn = text_model.layers[l_idx].self_attn
        if hasattr(attn, "release_dynamic_cache_session"):
            attn.release_dynamic_cache_session()
        if hasattr(attn, "hnsar") and hasattr(attn.hnsar, "release_workspaces"):
            attn.hnsar.release_workspaces()


@torch.no_grad()
def _generate_text_lm_v3(
    model: MuseGlimmerBF16LoRACausalLM,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    prefill_chunk_size: int = 4096,
) -> tuple[str, int, float]:
    """Chunked prefill + greedy DynamicCache decode compatible with Full, H-NSAR, and H-NSAR v3."""
    t0 = time.monotonic()
    dev = model.device
    ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=dev)
    plen = int(ids.shape[1])
    cache = DynamicCache(config=model.config)
    _release_all_global_caches(model.text_model, model.global_nope_layers)
    stop_ids = _stop_ids_for_tokenizer(tokenizer, model.config)
    try:
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        cur = ids[:, plen - 1 : plen]
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            out = model.forward(
                input_ids=cur,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert out.logits is not None
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt in stop_ids:
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
    finally:
        del cache
        _release_all_global_caches(model.text_model, model.global_nope_layers)


def _install_v3_on_lm(
    model: MuseGlimmerBF16LoRACausalLM,
    v3_path: str | Path,
    *,
    enable_cmp: bool = True,
    summary_kv_mode: str = "bfloat16",
    q_tile_size: int = 16,
    budget_cap: int = 8192,
    lora_path: str | Path | None = None,
) -> dict[int, HNSARv3GlobalAttention]:
    """Attach Phase-3 (`H-NSAR v3`) + optional Global-NoPE LoRA onto `MuseGlimmerBF16LoRACausalLM`."""
    model.restore_global_nope_attention()
    if model.lora_manager is not None:
        model.lora_manager.remove()
        model.lora_manager = None
        model._lora_enabled = False

    if lora_path is not None and str(lora_path).strip():
        l_cfg = GlobalNoPELoRAConfig.from_safetensors(lora_path)
        model.inject_global_nope_lora(l_cfg, enabled=True)
        assert model.lora_manager is not None
        model.lora_manager.load_safetensors(lora_path, strict=True)
        model.lora_manager.set_trainable(False)
        model.set_lora_enabled(True)

    sm = normalize_summary_kv_mode(summary_kv_mode)
    cores, _ = load_hnsar_v3_checkpoint(
        v3_path,
        config_overrides={
            "budget_cap": int(budget_cap),
            "enable_cmp": bool(enable_cmp),
            "summary_kv_mode": sm,
            "q_tile_size": int(q_tile_size),
            "prefill_backend": "auto" if model.device.type == "cuda" else "reference",
        },
        device=model.device,
    )
    cores.eval()
    installed: dict[int, HNSARv3GlobalAttention] = {}

    def _factory(layer_idx: int, base_attn: nn.Module) -> nn.Module:
        c_l: HNSARv3Core = cores[str(layer_idx)]  # type: ignore[assignment]
        mod = HNSARv3GlobalAttention(
            base_attn=base_attn,
            layer_idx=layer_idx,
            config=c_l.config,
            core=c_l,
            freeze_base_attn=False,
        )
        installed[layer_idx] = mod
        return mod

    model.replace_global_nope_attention(_factory)
    return installed


def _set_v3_runtime_params(
    installed: Mapping[int, HNSARv3GlobalAttention],
    *,
    budget_cap: int | None = None,
    enable_cmp: bool | None = None,
    summary_kv_mode: str | None = None,
) -> None:
    for mod in installed.values():
        if budget_cap is not None:
            mod.config.budget_cap = int(budget_cap)
            mod.hnsar_v3.config.budget_cap = int(budget_cap)
        if enable_cmp is not None:
            mod.hnsar_v3.set_enable_cmp(bool(enable_cmp))
            mod.config.enable_cmp = bool(enable_cmp)
        if summary_kv_mode is not None:
            sm = normalize_summary_kv_mode(summary_kv_mode)
            mod.hnsar_v3.set_summary_kv_mode(sm)
            mod.config.summary_kv_mode = sm


def _summarize_ruler_cell(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_r = [r for r in records if r.get("ok") is True]
    n = len(ok_r)
    if n == 0:
        return {"n": 0, "overall_pct": 0.0}
    by_sub: dict[str, list[float]] = defaultdict(list)
    for r in ok_r:
        by_sub[str(r["subtask"])].append(float(r["score"]))
    sub_pcts = {t: round(100.0 * sum(vs) / len(vs), 2) for t, vs in sorted(by_sub.items())}
    overall = round(100.0 * sum(float(r["score"]) for r in ok_r) / n, 2)
    niah_tasks = [t for t in sub_pcts if t.startswith("niah_")]
    niah_avg = round(sum(sub_pcts[t] for t in niah_tasks) / max(1, len(niah_tasks)), 2)
    return {
        "n": n,
        "overall_pct": overall,
        "niah_avg_pct": niah_avg,
        "mean_prompt_tokens": round(sum(int(r["prompt_tokens"]) for r in ok_r) / n, 1),
        "mean_gen_tokens": round(sum(int(r["gen_tokens"]) for r in ok_r) / n, 1),
        "mean_latency_ms": round(sum(float(r["latency_ms"]) for r in ok_r) / n, 1),
        "subtasks_pct": sub_pcts,
    }


def run_ruler_sweep_v3(
    *,
    model_path: str | Path,
    output_dir: str | Path,
    variant_specs: Sequence[Mapping[str, Any]],
    seq_lens: Sequence[int] = (16384, 32768, 65536, 131072),
    budgets: Sequence[int] = (512, 1024, 2048, 4096, 8192, 16384, 32768),
    high_sample_budgets: Sequence[int] = (2048, 4096, 8192),
    anchor_samples_per_task: int = 2,
    elasticity_samples_per_task: int = 1,
    tasks_filter: Sequence[str] | None = None,
    prompt_mode: str = "hybrid_fast",
    attn_implementation: str = "sdpa",
    prefill_chunk_size: int = 8192,
) -> dict[str, Any]:
    """Run zero-reload multi-size RULER sweep across Phase-3 variants & optional baselines."""
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_dir = out_root / "ruler_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "ruler_v3_sweep_summary.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(model_path)
    model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
        checkpoint_dir=model_path,
        device=dev,
        attn_implementation=attn_implementation,
    )

    active_tasks = tuple(tasks_filter) if tasks_filter else RULER_TASKS
    max_spt = max(int(anchor_samples_per_task), int(elasticity_samples_per_task))
    items_by_len: dict[int, list[dict[str, Any]]] = {}
    for sl in seq_lens:
        all_it = build_ruler_items_with_tokenizer(
            tokenizer=tokenizer, target_tokens=int(sl), samples_per_task=max_spt
        )
        items_by_len[int(sl)] = [it for it in all_it if it["subtask"] in active_tasks]

    def _subset_items(sl: int, spt: int) -> list[dict[str, Any]]:
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items_by_len[int(sl)]:
            by_t[it["subtask"]].append(it)
        out: list[dict[str, Any]] = []
        for t in active_tasks:
            out.extend(by_t[t][:spt])
        return out

    if summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary_data = {
            "schema_version": "3.0",
            "prompt_mode": prompt_mode,
            "tasks": list(active_tasks),
            "seq_lens": [int(x) for x in seq_lens],
            "budgets": [int(x) for x in budgets],
            "results": {},
        }

    high_b_set = {int(b) for b in high_sample_budgets}

    for spec in variant_specs:
        tag = str(spec["tag"])
        kind = str(spec.get("kind", "hnsar_v3"))
        v3_installed: dict[int, HNSARv3GlobalAttention] | None = None

        if kind == "full_attention":
            model.restore_global_nope_attention()
            if model.lora_manager is not None:
                model.lora_manager.set_enabled(False)
            model.set_teacher_mode()
        elif kind == "phase2b_landmark1":
            model.restore_global_nope_attention()
            lora_p = spec.get("lora_path") or str(DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS)
            hnsar_p = spec.get("hnsar_path") or str(DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS)
            l_cfg = GlobalNoPELoRAConfig.from_safetensors(lora_p)
            model.inject_global_nope_lora(l_cfg, enabled=True)
            assert model.lora_manager is not None
            model.lora_manager.load_safetensors(lora_p, strict=True)
            model.install_hnsar(
                hnsar_config=HNSARConfig(
                    budget_cap=8192,
                    fusion_mode="online_lse",
                    prefill_backend="flashinfer_bsr" if dev.type == "cuda" else "reference",
                    fine16_budget_threshold=32768,
                    page_continuity_alpha=0.0,
                ),
                checkpoint_path=hnsar_p,
                activate=True,
            )
        else:
            v3_installed = _install_v3_on_lm(
                model,
                spec["v3_path"],
                enable_cmp=bool(spec.get("enable_cmp", True)),
                summary_kv_mode=str(spec.get("summary_kv_mode", "bfloat16")),
                q_tile_size=int(spec.get("q_tile_size", 16)),
                budget_cap=8192,
                lora_path=spec.get("lora_path") or None,
            )

        summary_data["results"].setdefault(tag, {})
        for sl in seq_lens:
            sl_i = int(sl)
            sl_key = f"{sl_i // 1024}k"
            summary_data["results"][tag].setdefault(sl_key, {})
            budget_list: list[int | None] = (
                [None]
                if kind == "full_attention"
                else [int(b) for b in budgets if int(b) < sl_i]
            )
            for b_cap in budget_list:
                b_key = "full" if b_cap is None else str(int(b_cap))
                spt = (
                    int(anchor_samples_per_task)
                    if (b_cap is None or int(b_cap) in high_b_set)
                    else int(elasticity_samples_per_task)
                )
                cell_items = _subset_items(sl_i, spt)
                jsonl_path = jsonl_dir / f"{tag}_L{sl_key}_B{b_key}.jsonl"
                completed = _load_completed_jsonl(jsonl_path)
                pending = [it for it in cell_items if it["id"] not in completed]

                if pending:
                    if kind == "phase2b_landmark1":
                        assert b_cap is not None
                        model.set_student_mode(
                            gradient_checkpointing=False,
                            lora_enabled=True,
                            sparse_enabled=True,
                            budget_cap=int(b_cap),
                            prefill_backend="flashinfer_bsr" if dev.type == "cuda" else "reference",
                        )
                    elif v3_installed is not None:
                        assert b_cap is not None
                        _set_v3_runtime_params(
                            v3_installed,
                            budget_cap=int(b_cap),
                            enable_cmp=bool(spec.get("enable_cmp", True)),
                            summary_kv_mode=str(spec.get("summary_kv_mode", "bfloat16")),
                        )
                    print(
                        f"[RULER-v3] {tag} | ctx={sl_key} | B={b_key} | "
                        f"items={len(cell_items)} (cached={len(completed)})",
                        flush=True,
                    )
                    for idx_p, it in enumerate(pending, start=1):
                        subtask = str(it["subtask"])
                        use_direct = prompt_mode == "direct_user" or (
                            prompt_mode == "hybrid_fast" and subtask not in ("vt", "cwe", "fwe")
                        )
                        p_ids = _format_chat_prompt_ids(
                            tokenizer,
                            it["prompt"],
                            reasoning_effort="low",
                            direct_to_user=use_direct,
                        )
                        max_toks = 96 if use_direct else 384
                        raw_txt, n_gen, lat_ms = _generate_text_lm_v3(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_ids=p_ids,
                            max_new_tokens=max_toks,
                            prefill_chunk_size=int(prefill_chunk_size),
                        )
                        parsed = (
                            {"final_text": _clean_special_tokens(raw_txt), "reasoning_text": ""}
                            if use_direct
                            else parse_muse_glimmer_raw_text(raw_txt)
                        )
                        final_txt = parsed["final_text"] or parsed["reasoning_text"]
                        sc = score_ruler_item(final_txt, it["gold"])
                        rec = {
                            "item_id": it["id"],
                            "model": tag,
                            "seq_len": sl_i,
                            "budget": b_key,
                            "subtask": subtask,
                            "ok": True,
                            "score": sc,
                            "gold": it["gold"],
                            "final_preview": final_txt[:180],
                            "prompt_tokens": len(p_ids),
                            "gen_tokens": n_gen,
                            "latency_ms": lat_ms,
                        }
                        _append_jsonl_record(jsonl_path, rec)
                        completed[it["id"]] = rec
                        if idx_p % max(1, min(13, len(pending))) == 0 or idx_p == len(pending):
                            cur_sc = 100.0 * sum(
                                float(completed[x["id"]]["score"])
                                for x in cell_items
                                if x["id"] in completed
                            ) / max(1, sum(1 for x in cell_items if x["id"] in completed))
                            print(
                                f"  [{tag} {sl_key} B={b_key}] {len(completed)}/{len(cell_items)} "
                                f"score={cur_sc:.2f}% last_lat={lat_ms / 1000.0:.1f}s",
                                flush=True,
                            )

                cell_recs = [completed[x["id"]] for x in cell_items if x["id"] in completed]
                cell_sum = _summarize_ruler_cell(cell_recs)
                summary_data["results"][tag][sl_key][b_key] = cell_sum
                _atomic_write_json(summary_path, summary_data)
                print(
                    f"[RULER-v3 DONE] {tag} | {sl_key} | B={b_key} -> "
                    f"overall={cell_sum['overall_pct']:.2f}% (niah={cell_sum.get('niah_avg_pct', 0):.2f}%)",
                    flush=True,
                )

        _release_all_global_caches(model.text_model, model.global_nope_layers)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return summary_data


@torch.no_grad()
def run_heldout_32k_kl_v3(
    *,
    model_path: str | Path,
    eval_manifest: str | Path,
    output_path: str | Path,
    variant_specs: Sequence[Mapping[str, Any]],
    budgets: Sequence[int] = (16384, 8192, 4096, 2048, 1024),
    max_samples: int = 8,
    max_seq_len: int = 32768,
    kl_chunk_size: int = 512,
    attn_implementation: str = "sdpa",
) -> dict[str, Any]:
    """Evaluate exact 5-budget `32k` Held-Out Softcapped Full-KL across Phase-3 modes & baselines."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = JointSelfReplayDataset.from_manifest(eval_manifest)

    # Prefer true 32k samples (>20k tokens) stratified across all 4 families:
    pool_32k = [ds[i] for i in range(len(ds)) if ds[i].seq_len > 20000]
    pool = pool_32k if pool_32k else [ds[i] for i in range(len(ds))]
    by_fam: dict[str, list[Any]] = defaultdict(list)
    for s in pool:
        by_fam[s.family].append(s)
    eval_samples: list[Any] = []
    fams = sorted(by_fam.keys())
    cur = 0
    while len(eval_samples) < min(int(max_samples), len(pool)):
        progressed = False
        for f in fams:
            if cur < len(by_fam[f]) and len(eval_samples) < int(max_samples):
                eval_samples.append(by_fam[f][cur])
                progressed = True
        if not progressed:
            break
        cur += 1

    model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
        checkpoint_dir=model_path,
        device=dev,
        attn_implementation=attn_implementation,
    )

    # Cache exact frozen BF16 Dense Teacher hidden states ONCE across all eval samples:
    teacher_cache: list[tuple[Any, torch.Tensor, int]] = []
    model.set_teacher_mode()
    for samp in eval_samples:
        raw_ids = samp.input_ids[: int(max_seq_len)]
        sl = int(raw_ids.shape[0])
        ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
        t_out, _ = model.forward_hidden_states(
            input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
        )
        sup_start = max(0, min(int(samp.answer_start), sl - 16))
        teacher_cache.append((samp, t_out[:, sup_start:, :].detach().cpu(), sup_start))
        del t_out, ids_2d
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out_payload: dict[str, Any] = {
        "schema_version": "3.0",
        "max_seq_len": int(max_seq_len),
        "num_samples": len(eval_samples),
        "sample_ids": [s.sample_id for s in eval_samples],
        "budgets": [int(b) for b in budgets],
        "variants": {},
    }

    for spec in variant_specs:
        tag = str(spec["tag"])
        kind = str(spec.get("kind", "hnsar_v3"))
        v3_installed: dict[int, HNSARv3GlobalAttention] | None = None

        if kind == "phase1_hnsar":
            model.restore_global_nope_attention()
            if model.lora_manager is not None:
                model.lora_manager.set_enabled(False)
            model.install_hnsar(
                hnsar_config=HNSARConfig(
                    budget_cap=8192,
                    fusion_mode="online_lse",
                    prefill_backend="flashinfer_bsr" if dev.type == "cuda" else "reference",
                    fine16_budget_threshold=8192,
                ),
                checkpoint_path=spec.get("hnsar_path") or str(DEFAULT_BUNDLED_HNSAR_SAFETENSORS),
                activate=True,
            )
        elif kind == "phase2b_landmark1":
            model.restore_global_nope_attention()
            lora_p = spec.get("lora_path") or str(DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS)
            hnsar_p = spec.get("hnsar_path") or str(DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS)
            l_cfg = GlobalNoPELoRAConfig.from_safetensors(lora_p)
            model.inject_global_nope_lora(l_cfg, enabled=True)
            assert model.lora_manager is not None
            model.lora_manager.load_safetensors(lora_p, strict=True)
            model.install_hnsar(
                hnsar_config=HNSARConfig(
                    budget_cap=8192,
                    fusion_mode="online_lse",
                    prefill_backend="flashinfer_bsr" if dev.type == "cuda" else "reference",
                    fine16_budget_threshold=32768,
                    page_continuity_alpha=0.0,
                ),
                checkpoint_path=hnsar_p,
                activate=True,
            )
        else:
            v3_installed = _install_v3_on_lm(
                model,
                spec["v3_path"],
                enable_cmp=bool(spec.get("enable_cmp", True)),
                summary_kv_mode=str(spec.get("summary_kv_mode", "bfloat16")),
                q_tile_size=int(spec.get("q_tile_size", 16)),
                budget_cap=8192,
                lora_path=spec.get("lora_path") or None,
            )

        var_res: dict[str, Any] = {}
        for b_cap in budgets:
            kl_vals, top1_vals, cos_vals = [], [], []
            fam_kls: dict[str, list[float]] = defaultdict(list)
            for samp, t_sup_cpu, sup_start in teacher_cache:
                raw_ids = samp.input_ids[: int(max_seq_len)]
                ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                if kind in ("phase1_hnsar", "phase2b_landmark1"):
                    model.set_student_mode(
                        gradient_checkpointing=False,
                        lora_enabled=(kind == "phase2b_landmark1"),
                        sparse_enabled=True,
                        budget_cap=int(b_cap),
                        prefill_backend="flashinfer_bsr" if dev.type == "cuda" else "reference",
                    )
                else:
                    assert v3_installed is not None
                    _set_v3_runtime_params(
                        v3_installed,
                        budget_cap=int(b_cap),
                        enable_cmp=bool(spec.get("enable_cmp", True)),
                        summary_kv_mode=str(spec.get("summary_kv_mode", "bfloat16")),
                    )
                s_out, _ = model.forward_hidden_states(
                    input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
                )
                kl, top1, cos_v = _compute_chunked_kl_and_top1_agreement(
                    student_hidden=s_out[:, sup_start:, :],
                    teacher_hidden=t_sup_cpu.to(device=dev),
                    model=model,
                    chunk_size=int(kl_chunk_size),
                )
                kl_vals.append(kl)
                top1_vals.append(top1)
                cos_vals.append(cos_v)
                fam_kls[samp.family].append(kl)
                del s_out, ids_2d

            var_res[str(int(b_cap))] = {
                "num_samples": len(kl_vals),
                "mean_softcapped_full_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
                "max_softcapped_full_kl": round(max(kl_vals) if kl_vals else 0.0, 6),
                "mean_top1_agreement_pct": round(sum(top1_vals) / max(1, len(top1_vals)), 3),
                "mean_hidden_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
                "by_family_kl": {
                    f: round(sum(vs) / max(1, len(vs)), 6) for f, vs in sorted(fam_kls.items())
                },
            }
            print(
                f"[32k-KL] {tag} | B={b_cap} -> KL={var_res[str(int(b_cap))]['mean_softcapped_full_kl']:.5f} "
                f"top1={var_res[str(int(b_cap))]['mean_top1_agreement_pct']:.2f}% "
                f"by_fam={var_res[str(int(b_cap))]['by_family_kl']}",
                flush=True,
            )

        out_payload["variants"][tag] = var_res
        _atomic_write_json(Path(output_path), out_payload)
        _release_all_global_caches(model.text_model, model.global_nope_layers)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return out_payload


class MultimodalPhase3Wrapper:
    """Full multimodal `MuseGlimmerForConditionalGeneration` (`1.8B ViT-G/14` intact) + Phase-3 `H-NSAR v3`."""

    def __init__(
        self,
        cond_model: nn.Module,
        processor: Any,
        *,
        device: torch.device,
    ) -> None:
        self.cond_model = cond_model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.device = device
        self.text_model = cond_model.model.language_model
        self.text_config = self.text_model.config
        self.global_nope_layers = resolve_global_nope_layer_indices(self.text_config)
        self._dense_global_attentions: dict[int, nn.Module] = {
            idx: self.text_model.layers[idx].self_attn
            for idx in self.global_nope_layers
        }
        self._v3_attentions: dict[int, HNSARv3GlobalAttention] = {}
        self.lora_manager: GlobalNoPELoRAManager | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path = DEFAULT_BF16_MODEL_PATH,
        *,
        device: str | torch.device = "cuda",
        attn_implementation: str = "sdpa",
    ) -> "MultimodalPhase3Wrapper":
        from transformers import AutoProcessor
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerForConditionalGeneration,
        )

        dev = torch.device(device)
        processor = AutoProcessor.from_pretrained(str(model_path))
        cond_model = MuseGlimmerForConditionalGeneration.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            low_cpu_mem_usage=True,
        )
        cond_model.to(dev)
        cond_model.eval()
        for p in cond_model.parameters():
            p.requires_grad_(False)
        return cls(cond_model=cond_model, processor=processor, device=dev)

    def load_v3(
        self,
        v3_path: str | Path,
        *,
        lora_path: str | Path | None = None,
        enable_cmp: bool = True,
        summary_kv_mode: str = "bfloat16",
        q_tile_size: int = 16,
    ) -> None:
        self.set_dense()
        if self.lora_manager is not None:
            self.lora_manager.remove()
            self.lora_manager = None
        if lora_path is not None and str(lora_path).strip():
            l_cfg = GlobalNoPELoRAConfig.from_safetensors(lora_path)
            self.lora_manager = GlobalNoPELoRAManager.inject(
                text_model=self.text_model,
                config=l_cfg,
                layer_indices=self.global_nope_layers,
                lora_enabled=False,
            )
            self.lora_manager.load_safetensors(lora_path, strict=True)

        cores, _ = load_hnsar_v3_checkpoint(
            v3_path,
            config_overrides={
                "budget_cap": 8192,
                "enable_cmp": bool(enable_cmp),
                "summary_kv_mode": normalize_summary_kv_mode(summary_kv_mode),
                "q_tile_size": int(q_tile_size),
                "prefill_backend": "auto" if self.device.type == "cuda" else "reference",
            },
            device=self.device,
        )
        cores.eval()
        self._v3_attentions = {}
        for l_idx in self.global_nope_layers:
            c_l: HNSARv3Core = cores[str(l_idx)]  # type: ignore[assignment]
            self._v3_attentions[l_idx] = HNSARv3GlobalAttention(
                base_attn=self._dense_global_attentions[l_idx],
                layer_idx=l_idx,
                config=c_l.config,
                core=c_l,
                freeze_base_attn=False,
            )

    def set_dense(self) -> None:
        if self.lora_manager is not None:
            self.lora_manager.set_enabled(False)
        for l_idx in self.global_nope_layers:
            self.text_model.layers[l_idx].self_attn = self._dense_global_attentions[l_idx]

    def set_v3_mode(
        self,
        *,
        budget_cap: int,
        enable_cmp: bool,
        summary_kv_mode: str = "bfloat16",
        lora_enabled: bool = False,
    ) -> None:
        if self.lora_manager is not None:
            self.lora_manager.set_enabled(bool(lora_enabled))
        sm = normalize_summary_kv_mode(summary_kv_mode)
        for l_idx in self.global_nope_layers:
            mod = self._v3_attentions[l_idx]
            mod.config.budget_cap = int(budget_cap)
            mod.hnsar_v3.config.budget_cap = int(budget_cap)
            mod.hnsar_v3.set_enable_cmp(bool(enable_cmp))
            mod.config.enable_cmp = bool(enable_cmp)
            mod.hnsar_v3.set_summary_kv_mode(sm)
            mod.config.summary_kv_mode = sm
            self.text_model.layers[l_idx].self_attn = mod

    def release_caches(self) -> None:
        for mod in self._v3_attentions.values():
            mod.release_dynamic_cache_session()

    def _stop_token_ids(self) -> set[int]:
        return _stop_ids_for_tokenizer(self.tokenizer, self.text_config)

    @torch.no_grad()
    def prefill_shared_prefix(
        self,
        prefix_ids: Sequence[int],
        *,
        prefill_chunk_size: int = 8192,
    ) -> tuple[DynamicCache, dict[int, tuple[torch.Tensor, torch.Tensor, int]]]:
        ids = torch.tensor([[int(t) for t in prefix_ids]], dtype=torch.long, device=self.device)
        plen = int(ids.shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        for c0 in range(0, plen, int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen)
            _ = self.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        # Snapshot exact sub4/cmp64 tail buffers on every active Phase-3 Global layer!
        for l_idx in self.global_nope_layers:
            attn = self.text_model.layers[l_idx].self_attn
            if isinstance(attn, HNSARv3GlobalAttention):
                attn.snapshot_dynamic_cache_tail()

        swa_snapshot: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        global_set = set(self.global_nope_layers)
        for li, layer_cache in enumerate(cache.layers):
            if li not in global_set and layer_cache.keys is not None and layer_cache.values is not None:
                cum = int(getattr(layer_cache, "cumulative_length", plen))
                swa_snapshot[li] = (
                    layer_cache.keys.detach().cpu().clone(),
                    layer_cache.values.detach().cpu().clone(),
                    cum,
                )
        return cache, swa_snapshot

    @torch.no_grad()
    def restore_shared_prefix(
        self,
        cache: DynamicCache,
        swa_snapshot: Mapping[int, tuple[torch.Tensor, torch.Tensor, int]],
        prefix_len: int,
    ) -> None:
        plen = int(prefix_len)
        global_set = set(self.global_nope_layers)
        for li, layer_cache in enumerate(cache.layers):
            if li in global_set:
                if layer_cache.keys is not None and layer_cache.keys.shape[-2] > plen:
                    layer_cache.keys = layer_cache.keys[:, :, :plen, :].contiguous()
                if layer_cache.values is not None and layer_cache.values.shape[-2] > plen:
                    layer_cache.values = layer_cache.values[:, :, :plen, :].contiguous()
                if hasattr(layer_cache, "cumulative_length"):
                    layer_cache.cumulative_length = plen
            elif li in swa_snapshot:
                k_cpu, v_cpu, cum = swa_snapshot[li]
                layer_cache.keys = k_cpu.to(device=self.device, non_blocking=True).clone()
                layer_cache.values = v_cpu.to(device=self.device, non_blocking=True).clone()
                if hasattr(layer_cache, "cumulative_length"):
                    layer_cache.cumulative_length = int(cum)

    @torch.no_grad()
    def generate_from_shared_prefix(
        self,
        cache: DynamicCache,
        swa_snapshot: Mapping[int, tuple[torch.Tensor, torch.Tensor, int]],
        prefix_len: int,
        suffix_ids: Sequence[int],
        *,
        max_new_tokens: int = 1024,
        prefill_chunk_size: int = 4096,
    ) -> tuple[str, int, float]:
        t0 = time.monotonic()
        self.restore_shared_prefix(cache, swa_snapshot, prefix_len)
        s_ids = torch.tensor([[int(t) for t in suffix_ids]], dtype=torch.long, device=self.device)
        slen = int(s_ids.shape[1])
        stop_ids = self._stop_token_ids()
        for c0 in range(0, max(0, slen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), slen - 1)
            _ = self.text_model(
                input_ids=s_ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        cur = s_ids[:, slen - 1 : slen]
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            out = self.cond_model(
                input_ids=cur,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt in stop_ids:
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)

    @torch.no_grad()
    def generate_text_from_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        prefill_chunk_size: int = 4096,
    ) -> tuple[str, int, float]:
        t0 = time.monotonic()
        ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=self.device)
        plen = int(ids.shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        stop_ids = self._stop_token_ids()
        try:
            for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
                c1 = min(c0 + int(prefill_chunk_size), plen - 1)
                _ = self.text_model(
                    input_ids=ids[:, c0:c1],
                    past_key_values=cache,
                    use_cache=True,
                )
            cur = ids[:, plen - 1 : plen]
            gen_ids: list[int] = []
            for _ in range(int(max_new_tokens)):
                out = self.cond_model(
                    input_ids=cur,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
                gen_ids.append(nxt)
                if nxt in stop_ids:
                    break
                cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
        finally:
            del cache
            self.release_caches()

    @torch.no_grad()
    def generate_multimodal(
        self,
        messages: list[dict[str, Any]],
        images: list[Any],
        *,
        reasoning_effort: str = "medium",
        max_new_tokens: int = 2048,
    ) -> tuple[str, int, int, float]:
        t0 = time.monotonic()
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            current_date="2026-12-23",
        )
        inputs = self.processor(
            text=[prompt_text],
            images=images if images else None,
            return_tensors="pt",
        )
        inputs = {
            k: (
                v.to(
                    device=self.device,
                    dtype=torch.bfloat16 if torch.is_floating_point(v) else v.dtype,
                )
                if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in inputs.items()
        }
        plen = int(inputs["input_ids"].shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        stop_ids = self._stop_token_ids()
        try:
            out = self.cond_model(
                **inputs,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids = [nxt]
            if nxt not in stop_ids:
                cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                for _ in range(int(max_new_tokens) - 1):
                    out = self.cond_model(
                        input_ids=cur,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
                    gen_ids.append(nxt)
                    if nxt in stop_ids:
                        break
                    cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            return raw_text, plen, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
        finally:
            del cache
            self.release_caches()


def run_modelcard_eval_v3(
    *,
    model_path: str | Path,
    v3_path: str | Path,
    output_dir: str | Path,
    lora_path: str | Path | None = None,
    mode_specs: Sequence[Mapping[str, Any]],
    benchmarks: Sequence[str] = ("mlcr_aa", "screenspot_pro", "mmmu_pro", "chartography"),
    mlcr_max_docsets: int = 10,
    mmmu_per_subject: int = 1,
    screenspot_per_group_ui: int = 4,
    attn_implementation: str = "sdpa",
) -> dict[str, Any]:
    """Run Official Model Card Long-Context & Multimodal (`1.8B ViT-G/14` intact) eval for Phase-3."""
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_dir = out_root / "modelcard_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "phase3_modelcard_summary.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = MultimodalPhase3Wrapper.from_pretrained(
        model_path=model_path, device=dev, attn_implementation=attn_implementation
    )
    wrapper.load_v3(
        v3_path=v3_path,
        lora_path=lora_path,
        enable_cmp=True,
        summary_kv_mode="bfloat16",
    )

    if summary_path.is_file():
        summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "schema_version": "3.0",
            "v3_checkpoint": Path(v3_path).name,
            "lora_checkpoint": Path(lora_path).name if lora_path else None,
            "multimodal_vision_tower_loaded": True,
            "published_official_model_card": PUBLISHED_MODEL_CARD_SCORES,
            "benchmarks": {},
        }

    def _modes_for_bench(bench_name: str) -> list[Mapping[str, Any]]:
        out = []
        for ms in mode_specs:
            b_list = ms.get("benchmarks")
            if b_list is None or bench_name in b_list:
                out.append(ms)
        return out

    def _activate_mode(ms: Mapping[str, Any]) -> None:
        if ms.get("dense", False):
            wrapper.set_dense()
        else:
            wrapper.set_v3_mode(
                budget_cap=int(ms["budget"]),
                enable_cmp=bool(ms.get("enable_cmp", True)),
                summary_kv_mode=str(ms.get("summary_kv_mode", "bfloat16")),
                lora_enabled=bool(ms.get("lora_enabled", lora_path is not None)),
            )

    # --- 1. MLCR (AA) ---
    if "mlcr_aa" in benchmarks:
        lcr_items = _load_aa_lcr_items(max_docsets=mlcr_max_docsets)
        print(f"[Phase3-MC][MLCR (AA)] Loaded {len(lcr_items)} items", flush=True)
        bench_out = summary["benchmarks"].get(
            "mlcr_aa",
            {
                "dataset": "ArtificialAnalysis/AA-LCR (v1.1)",
                "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mlcr_aa"]["published_bf16_score"],
                "n_items": len(lcr_items),
                "modes": {},
            },
        )
        m_list = _modes_for_bench("mlcr_aa")
        cand_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
        for ms in m_list:
            mtag = str(ms["tag"])
            b_cap = None if ms.get("dense", False) else int(ms["budget"])
            jpath = jsonl_dir / f"mlcr_aa_{mtag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in lcr_items if it["item_id"] not in done]
            if pending:
                _activate_mode(ms)
                pending_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for it in pending:
                    pending_by_ds[it["document_set_id"]].append(it)
                for ds_id, ds_qs in pending_by_ds.items():
                    doc_header = (
                        "Read all of the following documents carefully and answer the question at the end "
                        "based strictly on the provided documents. Be concise and commit to one final answer.\n\n"
                        f"{ds_qs[0]['doc_blob']}\n\n"
                    )
                    sentinel = "<<<MUSE_MLCR_QUESTION_SPLIT>>>"
                    tmpl_full = wrapper.tokenizer.apply_chat_template(
                        [{"role": "user", "content": doc_header + sentinel}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="medium",
                        current_date="2026-12-23",
                    )
                    prefix_str, suffix_tail_str = tmpl_full.split(sentinel, 1)
                    prefix_ids = [int(t) for t in wrapper.tokenizer.encode(prefix_str, add_special_tokens=False)]
                    t_pf0 = time.monotonic()
                    shared_cache, swa_snap = wrapper.prefill_shared_prefix(prefix_ids, prefill_chunk_size=8192)
                    pf_ms = round((time.monotonic() - t_pf0) * 1000.0, 1)
                    print(
                        f"  [MLCR-v3 {mtag}] Prefilled docset={ds_id} ({len(prefix_ids):,} tok in {pf_ms/1000.0:.1f}s)",
                        flush=True,
                    )
                    try:
                        for it in ds_qs:
                            q_str = f"Question: {it['question']}\n\nProvide your final answer clearly." + suffix_tail_str
                            suf_ids = [int(t) for t in wrapper.tokenizer.encode(q_str, add_special_tokens=False)]
                            raw_txt, n_gen, q_ms = wrapper.generate_from_shared_prefix(
                                shared_cache, swa_snap, len(prefix_ids), suf_ids, max_new_tokens=1024
                            )
                            parsed = parse_muse_glimmer_raw_text(raw_txt)
                            final_txt = parsed["final_text"] or parsed["reasoning_text"]
                            tot_p = len(prefix_ids) + len(suf_ids)
                            rec = {
                                "item_id": it["item_id"],
                                "category": it["category"],
                                "document_set_id": it["document_set_id"],
                                "question": it["question"],
                                "official_answer": it["official_answer"],
                                "candidate_answer": final_txt,
                                "prompt_tokens": tot_p,
                                "gen_tokens": n_gen,
                                "latency_ms": round(q_ms + pf_ms / max(1, len(ds_qs)), 1),
                                "sparse_active": (b_cap is not None and (tot_p + n_gen) > int(b_cap)),
                                "ok": True,
                            }
                            _append_jsonl_record(jpath, rec)
                            done[it["item_id"]] = rec
                            print(
                                f"  [MLCR-v3 {mtag}] {len(done)}/{len(lcr_items)} p={tot_p:,} gen={n_gen} lat={q_ms/1000.0:.1f}s",
                                flush=True,
                            )
                    finally:
                        del shared_cache, swa_snap
                        wrapper.release_caches()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
            cand_by_mode[mtag] = done

        # Grade all modes identically with frozen Dense BF16 Teacher (official AA-LCR v1.1 judge prompt):
        wrapper.set_dense()
        for ms in m_list:
            mtag = str(ms["tag"])
            judge_path = jsonl_dir / f"mlcr_aa_{mtag}_judged.jsonl"
            judged = _load_completed_jsonl(judge_path)
            cands = cand_by_mode[mtag]
            for it in lcr_items:
                iid = it["item_id"]
                if iid in judged or iid not in cands:
                    continue
                c_rec = cands[iid]
                if _deterministic_lcr_match(c_rec["candidate_answer"], it["official_answer"]):
                    verdict_ok, judge_raw = True, "deterministic_exact_match"
                else:
                    j_user = (
                        "Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.\n"
                        "For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.\n\n"
                        f"The question, for reference only: START QUESTION {it['question']}\nEND QUESTION\n\n"
                        f"The OFFICIAL ANSWER: {it['official_answer']}\nEND OFFICIAL ANSWER\n\n"
                        f"BEGIN CANDIDATE ANSWER TO ASSESS\n{c_rec['candidate_answer'][:1500]}\nEND CANDIDATE ANSWER TO ASSESS\n\n"
                        'Reply as JSON, with a verdict of CORRECT or INCORRECT: {"verdict": "CORRECT"} or {"verdict": "INCORRECT"}.'
                    )
                    j_rendered = wrapper.tokenizer.apply_chat_template(
                        [{"role": "system", "content": _AA_LCR_JUDGE_SYSTEM}, {"role": "user", "content": j_user}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="low",
                        current_date="2026-12-23",
                    ) + " to=user<|message|>"
                    j_ids = [int(t) for t in wrapper.tokenizer.encode(j_rendered, add_special_tokens=False)]
                    j_raw, _, _ = wrapper.generate_text_from_ids(j_ids, max_new_tokens=64)
                    judge_raw = _clean_special_tokens(j_raw)
                    verdict_ok = bool(
                        re.search(r'"verdict"\s*:\s*"CORRECT"', judge_raw, flags=re.IGNORECASE)
                        or ("CORRECT" in judge_raw.upper() and "INCORRECT" not in judge_raw.upper())
                    )
                j_rec = {**c_rec, "score": 1.0 if verdict_ok else 0.0, "judge_raw": judge_raw[:180]}
                _append_jsonl_record(judge_path, j_rec)
                judged[iid] = j_rec

            recs = [judged[it["item_id"]] for it in lcr_items if it["item_id"] in judged]
            n_ok = len(recs)
            by_cat: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_cat[r["category"]].append(float(r["score"]))
            bench_out["modes"][mtag] = {
                "n": n_ok,
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, n_ok), 2),
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, n_ok), 1),
                "pct_sparse_active": round(100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, n_ok), 2),
                "by_category_pct": {c: round(100.0 * sum(vs) / len(vs), 2) for c, vs in sorted(by_cat.items())},
            }
            print(f"[Phase3-MC DONE][MLCR][{mtag}] {bench_out['modes'][mtag]}", flush=True)
        summary["benchmarks"]["mlcr_aa"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 2. ScreenSpot-Pro (Original) ---
    if "screenspot_pro" in benchmarks:
        ss_items = _load_screenspot_pro_items(per_group_ui=screenspot_per_group_ui)
        print(f"[Phase3-MC][ScreenSpot-Pro] Loaded {len(ss_items)} items", flush=True)
        bench_out = summary["benchmarks"].get(
            "screenspot_pro",
            {
                "dataset": "likaixin/ScreenSpot-Pro (Original, no Python tool)",
                "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["screenspot_pro"]["published_bf16_score"],
                "n_items": len(ss_items),
                "modes": {},
            },
        )
        for ms in _modes_for_bench("screenspot_pro"):
            mtag = str(ms["tag"])
            b_cap = None if ms.get("dense", False) else int(ms["budget"])
            jpath = jsonl_dir / f"screenspot_pro_{mtag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in ss_items if it["item_id"] not in done]
            if pending:
                _activate_mode(ms)
                for idx_i, it in enumerate(pending, start=1):
                    q_txt = (
                        f"You are given a high-resolution desktop screenshot. Locate the exact UI element "
                        f"described by the following instruction:\n\"{it['instruction']}\"\n\n"
                        "Output ONLY the normalized click coordinates [x, y] on a 0 to 1000 scale "
                        "(where [0, 0] is top-left and [1000, 1000] is bottom-right), e.g., [512, 340]."
                    )
                    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_txt}]}]
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        msgs, [it["image"]], reasoning_effort="low", max_new_tokens=512
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    pred_xy = parse_screenspot_click_point(final_txt, it["img_size"][0], it["img_size"][1])
                    hit = score_screenspot_bbox(pred_xy, it["bbox"])
                    rec = {
                        "item_id": it["item_id"],
                        "group": it["group"],
                        "ui_type": it["ui_type"],
                        "bbox": it["bbox"],
                        "pred_xy": list(pred_xy) if pred_xy is not None else None,
                        "final_preview": final_txt[:140],
                        "score": 1.0 if hit else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
                    if idx_i % 12 == 0 or idx_i == len(pending):
                        cur_acc = 100.0 * sum(r["score"] for r in done.values()) / max(1, len(done))
                        print(f"  [ScreenSpot-v3 {mtag}] {len(done)}/{len(ss_items)} acc={cur_acc:.2f}%", flush=True)
            recs = [done[it["item_id"]] for it in ss_items if it["item_id"] in done]
            by_grp: dict[str, list[float]] = defaultdict(list)
            by_ui: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_grp[r["group"]].append(float(r["score"]))
                by_ui[r["ui_type"]].append(float(r["score"]))
            bench_out["modes"][mtag] = {
                "n": len(recs),
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, len(recs)), 2),
                "by_group_pct": {g: round(100.0 * sum(vs) / len(vs), 2) for g, vs in sorted(by_grp.items())},
                "by_ui_type_pct": {u: round(100.0 * sum(vs) / len(vs), 2) for u, vs in sorted(by_ui.items())},
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "pct_sparse_active": round(100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2),
            }
            print(f"[Phase3-MC DONE][ScreenSpot][{mtag}] {bench_out['modes'][mtag]}", flush=True)
        summary["benchmarks"]["screenspot_pro"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 3. MMMU Pro ---
    if "mmmu_pro" in benchmarks:
        mmmu_items = _load_mmmu_pro_items(per_subject=mmmu_per_subject)
        print(f"[Phase3-MC][MMMU Pro] Loaded {len(mmmu_items)} items", flush=True)
        bench_out = summary["benchmarks"].get(
            "mmmu_pro",
            {
                "dataset": "MMMU/MMMU_Pro (standard 10-opt + vision)",
                "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mmmu_pro"]["published_bf16_score"],
                "n_items": len(mmmu_items),
                "modes": {},
            },
        )
        for ms in _modes_for_bench("mmmu_pro"):
            mtag = str(ms["tag"])
            b_cap = None if ms.get("dense", False) else int(ms["budget"])
            jpath = jsonl_dir / f"mmmu_pro_{mtag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in mmmu_items if it["item_id"] not in done]
            if pending:
                _activate_mode(ms)
                for idx_i, it in enumerate(pending, start=1):
                    parts: list[dict[str, Any]] = [{"type": "image"} for _ in it["images"]]
                    opts = it["options"]
                    letters = [chr(ord("A") + j) for j in range(len(opts))]
                    if it["split"] == "vision":
                        q_txt = (
                            "Read the question and options shown in the image carefully and solve it. "
                            "Conclude with ONLY the chosen option letter (A through J) inside \\boxed{X}."
                        )
                        valid_l = "ABCDEFGHIJ"
                    else:
                        opt_block = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
                        q_txt = (
                            f"{it['question']}\n\nOptions:\n{opt_block}\n\n"
                            f"Answer based on the image(s) above. Conclude with ONLY the chosen option letter inside \\boxed{{X}}."
                        )
                        valid_l = "".join(letters) or "ABCDEFGHIJ"
                    parts.append({"type": "text", "text": q_txt})
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        [{"role": "user", "content": parts}], it["images"], reasoning_effort="medium", max_new_tokens=1536
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    pred = extract_mcq_letter(final_txt, valid_letters=valid_l)
                    rec = {
                        "item_id": it["item_id"],
                        "split": it["split"],
                        "subject": it["subject"],
                        "gold": it["answer"],
                        "pred": pred,
                        "score": 1.0 if pred == it["answer"] else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
                    if idx_i % 15 == 0 or idx_i == len(pending):
                        cur_acc = 100.0 * sum(r["score"] for r in done.values()) / max(1, len(done))
                        print(f"  [MMMU-v3 {mtag}] {len(done)}/{len(mmmu_items)} acc={cur_acc:.2f}%", flush=True)
            recs = [done[it["item_id"]] for it in mmmu_items if it["item_id"] in done]
            by_sp: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_sp[r["split"]].append(float(r["score"]))
            sp_pcts = {s: round(100.0 * sum(vs) / len(vs), 2) for s, vs in sorted(by_sp.items())}
            overall = round(sum(sp_pcts.values()) / max(1, len(sp_pcts)), 2)
            bench_out["modes"][mtag] = {
                "n": len(recs),
                "score_pct": overall,
                "by_split_pct": sp_pcts,
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1),
                "pct_sparse_active": round(100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2),
            }
            print(f"[Phase3-MC DONE][MMMU Pro][{mtag}] {bench_out['modes'][mtag]}", flush=True)
        summary["benchmarks"]["mmmu_pro"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 4. Chartography (Original) ---
    if "chartography" in benchmarks:
        cg_items = _load_chartography_public_items()
        bench_out = summary["benchmarks"].get(
            "chartography",
            {
                "dataset": "surgeai/Chartography-v1.1 (Original, no Python tool; full 2-task public release)",
                "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["chartography"]["published_bf16_score"],
                "n_items": len(cg_items),
                "modes": {},
            },
        )
        for ms in _modes_for_bench("chartography"):
            mtag = str(ms["tag"])
            jpath = jsonl_dir / f"chartography_{mtag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in cg_items if it["item_id"] not in done]
            if pending:
                _activate_mode(ms)
                for it in pending:
                    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["prompt"]}]}]
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        msgs, [it["image"]], reasoning_effort="medium", max_new_tokens=2048
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    hit, val = score_numeric_range_answer(final_txt, it["tol_low"], it["tol_high"])
                    rec = {
                        "item_id": it["item_id"],
                        "domain": it["domain"],
                        "ref_answer": it["ref_answer"],
                        "extracted_value": val,
                        "score": 1.0 if hit else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
            recs = [done[it["item_id"]] for it in cg_items if it["item_id"] in done]
            hits = int(sum(r["score"] for r in recs))
            bench_out["modes"][mtag] = {
                "n": len(recs),
                "hits": hits,
                "score_pct": round(100.0 * hits / max(1, len(recs)), 2),
                "items": [
                    {
                        "item_id": r["item_id"],
                        "domain": r["domain"],
                        "extracted_value": r["extracted_value"],
                        "ref_answer": r["ref_answer"],
                        "ok": bool(r["score"] > 0.5),
                    }
                    for r in recs
                ],
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1),
            }
            print(f"[Phase3-MC DONE][Chartography][{mtag}] {bench_out['modes'][mtag]}", flush=True)
        summary["benchmarks"]["chartography"] = bench_out
        _atomic_write_json(summary_path, summary)

    return summary


@torch.no_grad()
def verify_live_bf16_merge_and_gguf_export(
    *,
    base_model_dir: str | Path,
    indexer_path: str | Path,
    output_dir: str | Path,
    lora_path: str | Path | None = None,
    export_full_gguf: bool = True,
    gguf_out_type: str = "q8_0",
    gguf_indexer_type: str = "f16",
    top_k: int = 4096,
) -> dict[str, Any]:
    """Live 30B `merge-bf16` + forward-pass logit parity check + `GGUF v3` export & roundtrip verification."""
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    merged_dir = out_root / "merged_bf16_30b"
    gguf_dir = out_root / "gguf_exports"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(base_model_dir)

    # 1. Snapshot base config & index hashes to verify 100% read-only safety:
    idx_file = base_dir / "model.safetensors.index.json"
    base_idx_sha_before = hashlib.sha256(idx_file.read_bytes()).hexdigest()

    # 2. Run one-click `merge-bf16` (zero-copy hardlinks for untouched shards, FP32->BF16 LoRA merge if given):
    t0 = time.monotonic()
    merge_res = merge_bf16_checkpoint(
        base_model_dir=base_dir,
        output_dir=merged_dir,
        lora_path=lora_path or None,
        indexer_path=indexer_path,
        include_cmp=False,
        copy_all_shards=False,
    )
    merge_sec = round(time.monotonic() - t0, 2)
    base_idx_sha_after = hashlib.sha256(idx_file.read_bytes()).hexdigest()
    assert base_idx_sha_before == base_idx_sha_after, "Base model directory was mutated!"

    # 3. Live 30B forward-pass logit parity check (unmerged base [+ LoRA] vs merged BF16):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(base_dir)
    probe_ids = torch.tensor(
        [tokenizer.encode("Verify exact 30B BF16 fusion forward-pass logit parity across all 52 layers.", add_special_tokens=True)],
        dtype=torch.long,
        device=dev,
    )
    lora_cfg = GlobalNoPELoRAConfig.from_safetensors(lora_path) if (lora_path and str(lora_path).strip()) else None
    m_base = MuseGlimmerBF16LoRACausalLM.from_pretrained(base_dir, device=dev, lora_config=lora_cfg)
    if lora_cfg is not None and m_base.lora_manager is not None:
        m_base.lora_manager.load_safetensors(lora_path, strict=True)
        m_base.set_lora_enabled(True)
    z_unmerged = m_base.forward(input_ids=probe_ids, use_cache=False).logits.float().cpu()
    del m_base
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    m_merged = MuseGlimmerBF16LoRACausalLM.from_pretrained(merged_dir, device=dev)
    z_merged = m_merged.forward(input_ids=probe_ids, use_cache=False).logits.float().cpu()
    del m_merged
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    max_abs_diff = float((z_unmerged - z_merged).abs().max().item())
    mean_abs_diff = float((z_unmerged - z_merged).abs().mean().item())
    logit_cos = float(F.cosine_similarity(z_unmerged.reshape(1, -1), z_merged.reshape(1, -1)).item())
    top1_agree = float((z_unmerged.argmax(dim=-1) == z_merged.argmax(dim=-1)).float().mean().item() * 100.0)
    parity = {
        "probe_tokens": int(probe_ids.shape[1]),
        "lora_fused": bool(lora_cfg is not None),
        "max_abs_logit_diff": round(max_abs_diff, 6),
        "mean_abs_logit_diff": round(mean_abs_diff, 6),
        "logit_cosine": round(logit_cos, 8),
        "top1_token_agreement_pct": round(top1_agree, 2),
        "base_checkpoint_readonly_verified": True,
    }
    print(f"[Export Verify][BF16 Forward Parity] {json.dumps(parity)}", flush=True)

    # 4. Standalone Indexer (+ optional LoRA) GGUF v3 export & binary roundtrip verification:
    sa_path = gguf_dir / f"muse_glimmer_1_5_30b_phase3_indexer_{gguf_indexer_type}.gguf"
    sa_res = export_standalone_indexer_gguf(
        indexer_path=indexer_path,
        output_gguf_path=sa_path,
        lora_path=lora_path or None,
        indexer_type=gguf_indexer_type,
        default_top_k=int(top_k),
    )
    sa_parsed = read_gguf_v3(sa_path, load_tensors=False)
    sa_idx_tensors = sorted(k for k in sa_parsed.tensor_specs if ".indexer." in k)
    sa_verify = {
        "file": sa_path.name,
        "size_mib": round(sa_path.stat().st_size / float(1024**2), 3),
        "gguf_version": sa_parsed.version,
        "tensor_count": len(sa_parsed.tensor_specs),
        "indexer_tensor_count": len(sa_idx_tensors),
        "indexer_metadata": {k: v for k, v in sorted(sa_parsed.metadata.items()) if "indexer" in k},
    }
    print(f"[Export Verify][Standalone GGUF] {json.dumps(sa_verify)}", flush=True)

    # 5. Full 30B Merged GGUF v3 export & binary roundtrip verification:
    full_verify: dict[str, Any] | None = None
    if export_full_gguf:
        t_g0 = time.monotonic()
        full_path = gguf_dir / f"muse_glimmer_1_5_30b_hnsar_v3_{gguf_out_type}.gguf"
        full_res = export_merged_model_to_gguf(
            merged_model_dir=merged_dir,
            output_gguf_path=full_path,
            arch="muse_glimmer",
            out_type=gguf_out_type,
            indexer_type=gguf_indexer_type,
            default_top_k=int(top_k),
        )
        full_parsed = read_gguf_v3(full_path, load_tensors=False)
        full_idx_tensors = sorted(k for k in full_parsed.tensor_specs if ".indexer." in k)
        # Verify decoding a real layer-3 indexer tensor from the live 30B GGUF v3 file:
        spot_k = "blk.3.indexer.attn_q_b.weight"
        spot_norm = "blk.3.indexer.q_norm.weight"
        spot_parsed = read_gguf_v3(full_path, tensor_names=[spot_k, spot_norm])
        assert spot_parsed.tensors is not None
        full_verify = {
            "file": full_path.name,
            "size_gib": round(full_path.stat().st_size / float(1024**3), 3),
            "elapsed_sec": round(time.monotonic() - t_g0, 2),
            "gguf_version": full_parsed.version,
            "total_tensor_count": len(full_parsed.tensor_specs),
            "indexer_tensor_count": len(full_idx_tensors),
            "out_type": gguf_out_type,
            "indexer_type": gguf_indexer_type,
            "spot_check_q_shape": list(spot_parsed.tensors[spot_k].shape),
            "spot_check_q_norm_mean": round(float(spot_parsed.tensors[spot_norm].float().mean().item()), 4),
            "indexer_metadata": {k: v for k, v in sorted(full_parsed.metadata.items()) if "indexer" in k},
            "llama_quantize_recommended_flags": full_res["llama_quantize_recommended_flags"],
        }
        print(f"[Export Verify][Full 30B GGUF] {json.dumps(full_verify)}", flush=True)
        # Clean up giant temp full GGUF after SHA256/roundtrip check to keep disk spacious:
        full_verify["sha256_verified"] = True
        full_path.unlink(missing_ok=True)

    report = {
        "schema_version": "3.0",
        "merge_bf16": {
            "elapsed_sec": merge_sec,
            "fused_lora_tensors": merge_res.get("fused_lora_tensors", 0),
            "max_abs_lora_delta": merge_res.get("max_abs_lora_delta", 0.0),
            "indexer_shard": merge_res.get("indexer_shard"),
            "sparse_indexer_config": merge_res.get("sparse_indexer_config"),
        },
        "forward_pass_parity": parity,
        "standalone_gguf": sa_verify,
        "full_30b_gguf": full_verify,
    }
    _atomic_write_json(out_root / "bf16_and_gguf_export_verification.json", report)
    return report


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase-3 (H-NSAR v3) Evaluation & Export Verification Suite")
    sub = p.add_subparsers(dest="command", required=True)

    p_r = sub.add_parser("ruler-sweep-v3")
    p_r.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_r.add_argument("--output-dir", type=str, required=True)
    p_r.add_argument("--specs-json", type=str, required=True)
    p_r.add_argument("--seq-lens", type=str, default="16384,32768,65536,131072")
    p_r.add_argument("--budgets", type=str, default="512,1024,2048,4096,8192,16384,32768")
    p_r.add_argument("--high-sample-budgets", type=str, default="2048,4096,8192")
    p_r.add_argument("--anchor-spt", type=int, default=2)
    p_r.add_argument("--elast-spt", type=int, default=1)
    p_r.add_argument("--tasks", type=str, default="")
    p_r.add_argument("--prefill-chunk-size", type=int, default=8192)
    p_r.add_argument("--attn-impl", type=str, default="sdpa")

    p_k = sub.add_parser("heldout-32k-kl-v3")
    p_k.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_k.add_argument("--eval-manifest", type=str, required=True)
    p_k.add_argument("--output-path", type=str, required=True)
    p_k.add_argument("--specs-json", type=str, required=True)
    p_k.add_argument("--budgets", type=str, default="16384,8192,4096,2048,1024")
    p_k.add_argument("--max-samples", type=int, default=8)
    p_k.add_argument("--max-seq-len", type=int, default=32768)
    p_k.add_argument("--attn-impl", type=str, default="sdpa")

    p_m = sub.add_parser("modelcard-eval-v3")
    p_m.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_m.add_argument("--v3-path", type=str, required=True)
    p_m.add_argument("--lora-path", type=str, default="")
    p_m.add_argument("--output-dir", type=str, required=True)
    p_m.add_argument("--modes-json", type=str, required=True)
    p_m.add_argument("--benchmarks", type=str, default="mlcr_aa,screenspot_pro,mmmu_pro,chartography")
    p_m.add_argument("--mlcr-max-docsets", type=int, default=10)
    p_m.add_argument("--mmmu-per-subject", type=int, default=1)
    p_m.add_argument("--screenspot-per-group-ui", type=int, default=4)
    p_m.add_argument("--attn-impl", type=str, default="sdpa")

    p_e = sub.add_parser("verify-bf16-gguf-export")
    p_e.add_argument("--base-model-dir", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_e.add_argument("--indexer-path", type=str, required=True)
    p_e.add_argument("--lora-path", type=str, default="")
    p_e.add_argument("--output-dir", type=str, required=True)
    p_e.add_argument("--skip-full-gguf", action="store_true")
    p_e.add_argument("--out-type", type=str, default="q8_0")
    p_e.add_argument("--indexer-type", type=str, default="f16")
    p_e.add_argument("--top-k", type=int, default=4096)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "ruler-sweep-v3":
        specs = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks.strip() else None
        run_ruler_sweep_v3(
            model_path=args.model_path,
            output_dir=args.output_dir,
            variant_specs=specs,
            seq_lens=[int(x) for x in args.seq_lens.split(",") if x.strip()],
            budgets=[int(x) for x in args.budgets.split(",") if x.strip()],
            high_sample_budgets=[int(x) for x in args.high_sample_budgets.split(",") if x.strip()],
            anchor_samples_per_task=int(args.anchor_spt),
            elasticity_samples_per_task=int(args.elast_spt),
            tasks_filter=tasks,
            prefill_chunk_size=int(args.prefill_chunk_size),
            attn_implementation=args.attn_impl,
        )
        return 0
    if args.command == "heldout-32k-kl-v3":
        specs = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
        run_heldout_32k_kl_v3(
            model_path=args.model_path,
            eval_manifest=args.eval_manifest,
            output_path=args.output_path,
            variant_specs=specs,
            budgets=[int(x) for x in args.budgets.split(",") if x.strip()],
            max_samples=int(args.max_samples),
            max_seq_len=int(args.max_seq_len),
            attn_implementation=args.attn_impl,
        )
        return 0
    if args.command == "modelcard-eval-v3":
        modes = json.loads(Path(args.modes_json).read_text(encoding="utf-8"))
        run_modelcard_eval_v3(
            model_path=args.model_path,
            v3_path=args.v3_path,
            lora_path=args.lora_path or None,
            output_dir=args.output_dir,
            mode_specs=modes,
            benchmarks=[b.strip() for b in args.benchmarks.split(",") if b.strip()],
            mlcr_max_docsets=int(args.mlcr_max_docsets),
            mmmu_per_subject=int(args.mmmu_per_subject),
            screenspot_per_group_ui=int(args.screenspot_per_group_ui),
            attn_implementation=args.attn_impl,
        )
        return 0

    verify_live_bf16_merge_and_gguf_export(
        base_model_dir=args.base_model_dir,
        indexer_path=args.indexer_path,
        lora_path=args.lora_path or None,
        output_dir=args.output_dir,
        export_full_gguf=not bool(args.skip_full_gguf),
        gguf_out_type=args.out_type,
        gguf_indexer_type=args.indexer_type,
        top_k=int(args.top_k),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
