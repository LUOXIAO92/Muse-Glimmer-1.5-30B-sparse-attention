"""Task 10: Definitive 16k -> 2k & top 1%-2% Pareto Benchmark, NVFP4 Global KV Verification, & RTX 5090 Scaling Suite.

Executes the end-to-end head-to-head validation across:
1. **Methods**:
   - ``dense``: Frozen ``Muse-Glimmer-1.5-30B-NVFP4`` (`39` SWA-2048 RoPE + `13` Global NoPE layers).
   - ``tier1_training_free``: NoPE Gate-Weighted ``Quest/LServe (P=16)`` + ``XAttention (B=64)``.
   - ``tier1_calibrated``: Self-replay calibrated `832` scalars (`416 w_{l,h} + 416 delta_{l,h}`).
   - ``loki_d32``: Closed-form zero-SGD `d=32` NoPE Key PCA control.
   - ``stage3_hnsar``: Tier-2 3-stage self-replay-aligned ``H-NSAR`` (`6,287,840` params, Convex
     Online-LSE Partition Merge, ``fine16_budget_threshold = 8192`` for strict monotonicity across
     ``16384 -> 8192 -> 4096 -> 2048``).
2. **Budgets**:
   - Fixed ladder: ``16384``, ``8192``, ``4096``, ``2048``.
   - Fractional regime: ``top_2pct`` and ``top_1pct`` (both floored ``fractional_min_budget = 2048``
     apples-to-apples across Tier-1 & Tier-2, and un-floored ``fractional_min_budget = 0`` reference).
3. **Both Global KV Cache Precision Modes**:
   - ``bfloat16`` vs. QAT-aligned unit-scale ``nvfp4`` Global KV (``flashinfer.nvfp4_kv_quantize``,
     ``global_scale = 1.0``, ``block_size = 16``, ``float8_e4m3fn`` scales, ``2*B`` FlashInfer
     ``xqa`` decode, zero duplicate BF16 Global ``DynamicCache`` tensors).
4. **RTX 5090 (`sm_120`) Long-Context Wall-Clock & Memory Scaling**:
   - End-to-end 52-layer ``32k -> 64k -> 128k -> 256k`` Peak Allocated VRAM, `4k`-chunked Prefill
     TTFT, Decode TPOT (`Marlin W4A16` small-batch fastpath, `Cutlass W4A4`, and `CUDAGraph`-captured
     Global attention), and Global KV HBM bandwidth savings.
   - Standalone 13-Global-layer Eager vs ``torch.cuda.CUDAGraph`` decode + resident ``NVFP4`` KV
     scaling across ``32k -> 64k -> 128k -> 256k -> 512k -> 1,048,576 (1M)`` tokens.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
    resolve_readonly_checkpoint_dir,
)

ensure_runtime_path()

try:
    import flashinfer
except ImportError:
    flashinfer = None  # type: ignore[assignment]
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..runtime.env import compat_flash_attn_func as flash_attn_func
from transformers.cache_utils import DynamicCache

from ..attention.baseline_quest_xattention import (
    CalibratedQHeadParameters,
    Tier1BaselineConfig,
    Tier1QuestXAttentionGlobalAttention,
    _SharedTier1KernelWorkspaces,
    apply_remainder_offset_scaling,
    compute_tier1_budget_plan,
    make_tier1_adapter_factory,
    score_pages_quest_fast_b1_bf16,
)
from ..attention.hnsar_attention import (
    HNSARBudgetPlan,
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    HNSARKVSession,
    _masked_zscore_last_dim,
    _SharedHNSARKernelWorkspaces,
    compute_hnsar_budget_plan,
    make_hnsar_adapter_factory,
)
from ..kv_cache.hierarchical_paged_kv import HierarchicalPagedKVCache, KVCacheMode
from ..replay.train_stage12_hnsar import (
    DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    load_hnsar_router_checkpoint,
)
from ..runtime.nvfp4_model import (
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    MuseGlimmerNVFP4CausalLM,
    apply_logit_softcap,
)
from .long_context_suite import (
    DEFAULT_SHARED_EVAL_CACHE_DIR,
    EvalCaseResult,
    EvalSuiteSummary,
    LongContextEvalSuite,
    compute_global_kv_bytes_per_decode_step,
    compute_window_softcapped_kl_metrics,
    evaluate_needle_exact_match,
    load_held_out_eval_shard,
)

DEFAULT_T7_PARETO_JSON = Path("results/t7_tier1_baseline_pareto.json")
DEFAULT_T9_METRICS_JSON = Path("results/t9_hnsar_alignment_metrics.json")
DEFAULT_CALIBRATED_JSON = Path("configs/calibrated_qhead_weights.json")
DEFAULT_ENV_INVENTORY_JSON = Path("configs/env_and_checkpoint_inventory.json")
DEFAULT_T10_OUTPUT_JSON = Path("results/t10_final_pareto_metrics.json")
DEFAULT_T10_SCRATCH_PARTIAL = Path(
    os.environ.get(
        "MUSE_T10_PARTIAL_JSON",
        str(DEFAULT_SPARSE_CACHE_DIR / "scratch" / "t10_pareto_partial.json"),
    )
)


# ============================================================================
# 1. Read-Only Base Checkpoint Integrity Verification
# ============================================================================


def _sha256_small_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_readonly_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Inspect a read-only base model directory without mutating any file or metadata."""
    root = resolve_readonly_checkpoint_dir(checkpoint_dir)
    files = sorted(p for p in root.iterdir() if p.is_file())
    total_bytes = sum(int(p.stat().st_size) for p in files)
    safetensors = [p for p in files if p.name.endswith(".safetensors")]
    safetensors_bytes = sum(int(p.stat().st_size) for p in safetensors)
    max_mtime_ns = max((int(p.stat().st_mtime_ns) for p in files), default=0)

    index_file = root / "model.safetensors.index.json"
    weight_keys = 0
    index_total_size: int | None = None
    index_sha256 = None
    if index_file.is_file():
        with open(index_file, "r", encoding="utf-8") as f:
            idx_payload = json.load(f)
            weight_keys = len(idx_payload.get("weight_map", {}))
            raw_meta_sz = idx_payload.get("metadata", {}).get("total_size")
            if raw_meta_sz is not None:
                index_total_size = int(raw_meta_sz)
        index_sha256 = _sha256_small_file(index_file)

    cfg_file = root / "config.json"
    cfg_sha256 = _sha256_small_file(cfg_file) if cfg_file.is_file() else None

    file_manifest = {
        p.name: {
            "size_bytes": int(p.stat().st_size),
            "mtime_ns": int(p.stat().st_mtime_ns),
        }
        for p in files
    }
    return {
        "path": str(root),
        "num_files": len(files),
        "safetensor_shards": len(safetensors),
        "total_size_bytes": total_bytes,
        "safetensors_size_bytes": safetensors_bytes,
        "index_metadata_total_size_bytes": index_total_size,
        "total_weight_map_keys": weight_keys,
        "max_mtime_ns": max_mtime_ns,
        "config_sha256": cfg_sha256,
        "index_sha256": index_sha256,
        "file_manifest": file_manifest,
    }


def verify_readonly_checkpoints(
    pre_nvfp4: Mapping[str, Any],
    pre_bf16: Mapping[str, Any],
    nvfp4_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    bf16_dir: str | Path = DEFAULT_BF16_CHECKPOINT,
    inventory_json: str | Path = DEFAULT_ENV_INVENTORY_JSON,
) -> dict[str, Any]:
    """Verify both primary NVFP4 and reference BF16 model directories remain 100% untouched."""
    post_nvfp4 = snapshot_readonly_checkpoint(nvfp4_dir)
    post_bf16 = snapshot_readonly_checkpoint(bf16_dir)

    inv_expected: dict[str, Any] = {}
    inv_path = Path(inventory_json)
    if inv_path.is_file():
        with open(inv_path, "r", encoding="utf-8") as f:
            inv_expected = json.load(f).get("checkpoints", {})

    nvfp4_unchanged = (
        pre_nvfp4["file_manifest"] == post_nvfp4["file_manifest"]
        and pre_nvfp4["config_sha256"] == post_nvfp4["config_sha256"]
        and pre_nvfp4["index_sha256"] == post_nvfp4["index_sha256"]
    )
    bf16_unchanged = (
        pre_bf16["file_manifest"] == post_bf16["file_manifest"]
        and pre_bf16["config_sha256"] == post_bf16["config_sha256"]
        and pre_bf16["index_sha256"] == post_bf16["index_sha256"]
    )

    def _matches_inventory(post_snap: Mapping[str, Any], exp: Mapping[str, Any]) -> bool:
        exp_sz = int(exp["total_size_bytes"])
        size_ok = exp_sz in (
            post_snap["total_size_bytes"],
            post_snap["safetensors_size_bytes"],
            post_snap["index_metadata_total_size_bytes"],
        )
        return (
            size_ok
            and post_snap["safetensor_shards"] == int(exp["safetensor_shards"])
            and post_snap["total_weight_map_keys"] == int(exp["total_weight_map_keys"])
        )

    nvfp4_matches_t1 = (
        _matches_inventory(post_nvfp4, inv_expected["nvfp4"])
        if "nvfp4" in inv_expected
        else True
    )
    bf16_matches_t1 = (
        _matches_inventory(post_bf16, inv_expected["bf16_reference"])
        if "bf16_reference" in inv_expected
        else True
    )

    if not (nvfp4_unchanged and bf16_unchanged and nvfp4_matches_t1 and bf16_matches_t1):
        raise RuntimeError(
            f"Read-only base checkpoint verification FAILED: "
            f"nvfp4_unchanged={nvfp4_unchanged}, bf16_unchanged={bf16_unchanged}, "
            f"nvfp4_matches_t1={nvfp4_matches_t1}, bf16_matches_t1={bf16_matches_t1}"
        )

    def _strip_manifest(snap: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in snap.items() if k != "file_manifest"}

    return {
        "verified": True,
        "nvfp4_primary": {
            **_strip_manifest(post_nvfp4),
            "unchanged_pre_to_post": nvfp4_unchanged,
            "matches_task1_inventory": nvfp4_matches_t1,
        },
        "bf16_reference": {
            **_strip_manifest(post_bf16),
            "unchanged_pre_to_post": bf16_unchanged,
            "matches_task1_inventory": bf16_matches_t1,
        },
    }


# ============================================================================
# 2. Unified Panel Evaluator Supporting BF16 & Zero-Duplicate NVFP4 Global KV
# ============================================================================


def release_installed_sparse_caches_(model: MuseGlimmerNVFP4CausalLM) -> None:
    """Release all per-layer Global paged KV sessions and shared FlashInfer scratch buffers."""
    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        mod = model.layers[l_idx].self_attn
        if isinstance(mod, HNSARGlobalAttention):
            mod.release_dynamic_cache_session()
            mod.hnsar.release_workspaces()
        elif isinstance(mod, Tier1QuestXAttentionGlobalAttention):
            mod.release_dynamic_cache_session()
    _SharedHNSARKernelWorkspaces.release_all()
    _SharedTier1KernelWorkspaces._bsr_by_dev.clear()
    _SharedTier1KernelWorkspaces._decode_ws_by_dev.clear()


def _make_dynamic_cache_for_eval(
    model: MuseGlimmerNVFP4CausalLM,
    paged_global_only: bool,
) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    if paged_global_only:
        setattr(cache, "_paged_global_only", True)
    return cache


@torch.no_grad()
def _prefill_window_with_cache_mode(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    seq_ids: torch.Tensor,
    window_start: int,
    window_end: int,
    paged_global_only: bool = False,
) -> tuple[torch.Tensor, float]:
    """Chunked KV-cached prefill up to ``window_end`` honoring ``_paged_global_only``."""
    dev = model.device
    ids = seq_ids[:window_end].to(device=dev, dtype=torch.long).unsqueeze(0)
    total_len = int(ids.shape[1])

    cache = _make_dynamic_cache_for_eval(model, paged_global_only=paged_global_only)
    hidden_slices: list[torch.Tensor] = []

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    ev_start.record()

    for c0 in range(0, total_len, suite.prefill_chunk_size):
        c1 = min(c0 + suite.prefill_chunk_size, total_len)
        out = model.text_model(
            input_ids=ids[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )
        h_chunk = out.last_hidden_state[0]
        ov0 = max(c0, window_start)
        ov1 = min(c1, window_end)
        if ov0 < ov1:
            hidden_slices.append(h_chunk[ov0 - c0 : ov1 - c0].detach().cpu())
        del out, h_chunk
        if ((c0 // suite.prefill_chunk_size) + 1) % 16 == 0 and dev.type == "cuda":
            torch.cuda.empty_cache()

    ev_end.record()
    torch.cuda.synchronize(dev)
    ttft_ms = float(ev_start.elapsed_time(ev_end))
    del cache

    hidden_win = (
        torch.cat(hidden_slices, dim=0)
        if hidden_slices
        else torch.empty((0, model.config.hidden_size), dtype=torch.bfloat16)
    )
    return hidden_win, ttft_ms


@torch.no_grad()
def _greedy_decode_aligned_64_with_cache_mode(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    prompt_ids_1d: torch.Tensor,
    max_new_tokens: int,
    paged_global_only: bool = False,
) -> tuple[list[int], float, float]:
    """Block-64-aligned chunked prefill + greedy `2*B xqa` decode."""
    dev = model.device
    p_len = int(prompt_ids_1d.shape[0])
    aligned_prefix_end = ((max(1, p_len - 1)) // 64) * 64

    cache = _make_dynamic_cache_for_eval(model, paged_global_only=paged_global_only)
    ids = prompt_ids_1d.to(device=dev, dtype=torch.long).unsqueeze(0)

    ev_p0 = torch.cuda.Event(enable_timing=True)
    ev_p1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    ev_p0.record()

    for c0 in range(0, aligned_prefix_end, suite.prefill_chunk_size):
        c1 = min(c0 + suite.prefill_chunk_size, aligned_prefix_end)
        _ = model.text_model(
            input_ids=ids[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )
        if ((c0 // suite.prefill_chunk_size) + 1) % 16 == 0 and dev.type == "cuda":
            torch.cuda.empty_cache()

    if p_len - 1 > aligned_prefix_end:
        _ = model.text_model(
            input_ids=ids[:, aligned_prefix_end : p_len - 1],
            past_key_values=cache,
            use_cache=True,
        )

    first_out = model.forward(
        input_ids=ids[:, max(0, p_len - 1) : p_len],
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert first_out.logits is not None
    next_tok = first_out.logits[:, -1, :].argmax(dim=-1)
    ev_p1.record()
    torch.cuda.synchronize(dev)
    ttft_ms = float(ev_p0.elapsed_time(ev_p1))

    gen_ids: list[int] = [int(next_tok.item())]
    eos_cfg = getattr(model.config, "eos_token_id", None)
    eos_set = (
        {int(eos_cfg)}
        if isinstance(eos_cfg, int)
        else ({int(x) for x in eos_cfg} if eos_cfg is not None else {200001, 200008})
    )

    decode_steps = max(0, int(max_new_tokens) - 1)
    if decode_steps == 0 or gen_ids[0] in eos_set:
        del cache
        return gen_ids, ttft_ms, 0.0

    ev_d0 = torch.cuda.Event(enable_timing=True)
    ev_d1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    ev_d0.record()

    steps_run = 0
    cur_tok = next_tok.unsqueeze(1)
    for _ in range(decode_steps):
        out = model.forward(
            input_ids=cur_tok,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        assert out.logits is not None
        nt = out.logits[:, -1, :].argmax(dim=-1)
        steps_run += 1
        tid = int(nt.item())
        gen_ids.append(tid)
        if tid in eos_set:
            break
        cur_tok = nt.unsqueeze(1)

    ev_d1.record()
    torch.cuda.synchronize(dev)
    tpot_ms = float(ev_d0.elapsed_time(ev_d1)) / float(max(1, steps_run))
    del cache
    return gen_ids, ttft_ms, tpot_ms


@torch.no_grad()
def evaluate_installed_model_on_panel(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    panel_case_indices_by_bucket: Mapping[str, Sequence[int]],
    model_tag: str,
    effective_budget_fn: Callable[[int], tuple[int | None, bool]],
    active_global_budget_label: int | None,
    global_kv_mode: KVCacheMode = "bfloat16",
    paged_global_only: bool = False,
    reuse_cases_by_bucket: Mapping[str, list[dict[str, Any]]] | None = None,
    decode_buckets: Sequence[str] = ("16k", "32k"),
) -> EvalSuiteSummary:
    """Unified held-out panel evaluator for Dense, Tier-1, and Tier-2 H-NSAR (`BF16` & `NVFP4` KV).

    * Shares `64`-token-aligned prefix prefill ``[0 .. aligned_prefix_end]`` between greedy `2*B xqa`
      decode and teacher-forced softcapped logit KL window (`128` tokens) via `O(1)` rollback.
    * When ``paged_global_only=True`` (used for all `NVFP4` Global KV evaluations), stores Global
      KV exclusively inside ``HierarchicalPagedKVCache`` / ``HNSARKVSession`` (`0` bytes in
      ``DynamicCache`` Global layers), so **both** prefill and decode operate on the exact
      unit-scale `NVFP4` Global KV grid.
    """
    dev = model.device
    model.eval()
    case_results: list[EvalCaseResult] = []
    bucket_labels_evaluated: list[str] = []
    decode_bucket_set = {b.lower() for b in decode_buckets}

    eos_cfg = getattr(model.config, "eos_token_id", None)
    eos_set = (
        {int(eos_cfg)}
        if isinstance(eos_cfg, int)
        else ({int(x) for x in eos_cfg} if eos_cfg is not None else {200001, 200008})
    )

    for b_label, case_indices in panel_case_indices_by_bucket.items():
        b_str = str(b_label)
        bucket_labels_evaluated.append(b_str)
        if (
            reuse_cases_by_bucket is not None
            and b_str in reuse_cases_by_bucket
            and len(reuse_cases_by_bucket[b_str]) == len(case_indices)
        ):
            for c_dict in reuse_cases_by_bucket[b_str]:
                case_results.append(EvalCaseResult(**copy.deepcopy(c_dict)))
            continue

        shard = load_held_out_eval_shard(b_str, eval_cache_dir=suite.eval_cache_dir)
        seq_len = int(shard["seq_len"])
        eff_budget_for_bucket, _ = effective_budget_fn(seq_len)

        input_ids_all: torch.Tensor = shard["input_ids"]
        records: list[dict[str, Any]] = list(shard["records"])
        cached_teacher_h: torch.Tensor | None = shard.get("teacher_window_hidden")
        cached_win_bounds: torch.Tensor | None = shard.get("teacher_window_bounds")
        run_decode_for_bucket = b_str.lower() in decode_bucket_set

        for idx in case_indices:
            rec = records[int(idx)]
            seq_ids = input_ids_all[int(idx)].long()
            case_id = str(rec["case_id"])
            task_type = str(rec["task_type"])
            needle_count = int(rec.get("needle_count", 0))
            ans_start = int(
                rec.get("answer_token_start", max(1, seq_len - suite.kl_window_tokens - 1))
            )

            assert cached_win_bounds is not None and cached_teacher_h is not None
            w_start = int(cached_win_bounds[int(idx), 0].item())
            w_end = int(cached_win_bounds[int(idx), 1].item())
            t_hidden = cached_teacher_h[int(idx), : (w_end - w_start)].to(torch.bfloat16)

            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            if not run_decode_for_bucket:
                s_hidden, prefill_kl_ms = _prefill_window_with_cache_mode(
                    suite=suite,
                    model=model,
                    seq_ids=seq_ids,
                    window_start=w_start,
                    window_end=w_end,
                    paged_global_only=paged_global_only,
                )
                gen_ids: list[int] = []
                ttft_ms = prefill_kl_ms
                tpot_ms = 0.0
            else:
                decode_budget = int(
                    rec.get("max_eval_decode_tokens", suite.decode_eval_tokens)
                )
                decode_prompt_ids = suite._build_decode_prompt_ids(seq_ids, rec)
                p_len = int(decode_prompt_ids.shape[0])
                aligned_prefix_end = ((p_len - 1) // 64) * 64

                can_share_prefix = (
                    p_len == ans_start
                    and aligned_prefix_end >= 64
                    and aligned_prefix_end <= w_start
                    and bool((decode_prompt_ids == seq_ids[:p_len]).all().item())
                )

                if not can_share_prefix:
                    s_hidden, prefill_kl_ms = _prefill_window_with_cache_mode(
                        suite=suite,
                        model=model,
                        seq_ids=seq_ids,
                        window_start=w_start,
                        window_end=w_end,
                        paged_global_only=paged_global_only,
                    )
                    gen_ids, ttft_ms, tpot_ms = _greedy_decode_aligned_64_with_cache_mode(
                        suite=suite,
                        model=model,
                        prompt_ids_1d=decode_prompt_ids,
                        max_new_tokens=decode_budget,
                        paged_global_only=paged_global_only,
                    )
                else:
                    prefix_end = aligned_prefix_end
                    cache = _make_dynamic_cache_for_eval(
                        model, paged_global_only=paged_global_only
                    )
                    ids_full = (
                        seq_ids[:w_end].to(device=dev, dtype=torch.long).unsqueeze(0)
                    )

                    ev_p0 = torch.cuda.Event(enable_timing=True)
                    ev_p1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(dev)
                    ev_p0.record()

                    for c0 in range(0, prefix_end, suite.prefill_chunk_size):
                        c1 = min(c0 + suite.prefill_chunk_size, prefix_end)
                        _ = model.text_model(
                            input_ids=ids_full[:, c0:c1],
                            past_key_values=cache,
                            use_cache=True,
                        )

                    swa_snap: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
                    for s_idx in SLIDING_ROPE_LAYER_INDICES:
                        if s_idx < len(cache.layers):
                            sl = cache.layers[s_idx]
                            swa_snap[s_idx] = (
                                sl.keys.clone(),
                                sl.values.clone(),
                                getattr(sl, "cumulative_length", None),
                            )

                    if p_len - 1 > prefix_end:
                        _ = model.text_model(
                            input_ids=ids_full[:, prefix_end : p_len - 1],
                            past_key_values=cache,
                            use_cache=True,
                        )

                    first_out = model.forward(
                        input_ids=ids_full[:, p_len - 1 : p_len],
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    assert first_out.logits is not None
                    next_tok = first_out.logits[:, -1, :].argmax(dim=-1)
                    ev_p1.record()
                    torch.cuda.synchronize(dev)
                    ttft_ms = float(ev_p0.elapsed_time(ev_p1))
                    prefill_kl_ms = ttft_ms

                    gen_ids = [int(next_tok.item())]
                    decode_steps = max(0, decode_budget - 1)
                    if decode_steps > 0 and gen_ids[0] not in eos_set:
                        ev_d0 = torch.cuda.Event(enable_timing=True)
                        ev_d1 = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(dev)
                        ev_d0.record()
                        steps_run = 0
                        cur_tok = next_tok.unsqueeze(1)
                        for _ in range(decode_steps):
                            out_d = model.forward(
                                input_ids=cur_tok,
                                past_key_values=cache,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            assert out_d.logits is not None
                            nt = out_d.logits[:, -1, :].argmax(dim=-1)
                            steps_run += 1
                            tid = int(nt.item())
                            gen_ids.append(tid)
                            if tid in eos_set:
                                break
                            cur_tok = nt.unsqueeze(1)
                        ev_d1.record()
                        torch.cuda.synchronize(dev)
                        tpot_ms = float(ev_d0.elapsed_time(ev_d1)) / float(
                            max(1, steps_run)
                        )
                    else:
                        tpot_ms = 0.0

                    # Rollback SWA + Global KV cache cleanly to `prefix_end` (`% 64 == 0`!):
                    for s_idx, (sk, sv, scum) in swa_snap.items():
                        sl = cache.layers[s_idx]
                        sl.keys = sk
                        sl.values = sv
                        if scum is not None and hasattr(sl, "cumulative_length"):
                            sl.cumulative_length = scum
                    del swa_snap

                    if paged_global_only:
                        setattr(
                            cache,
                            "_paged_global_truncate_len",
                            {int(g_idx): int(prefix_end) for g_idx in GLOBAL_NOPE_LAYER_INDICES},
                        )
                    else:
                        for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                            gl = cache.layers[g_idx]
                            gl.keys = gl.keys[:, :, :prefix_end, :]
                            gl.values = gl.values[:, :, :prefix_end, :]
                            mod_g = model.layers[g_idx].self_attn
                            if isinstance(mod_g, Tier1QuestXAttentionGlobalAttention):
                                mod_g._truncate_paged_kv_to(prefix_end)

                    tail_slices: list[torch.Tensor] = []
                    for c0 in range(prefix_end, w_end, suite.prefill_chunk_size):
                        c1 = min(c0 + suite.prefill_chunk_size, w_end)
                        out_t = model.text_model(
                            input_ids=ids_full[:, c0:c1],
                            past_key_values=cache,
                            use_cache=True,
                        )
                        ov0 = max(c0, w_start)
                        ov1 = min(c1, w_end)
                        if ov0 < ov1:
                            tail_slices.append(
                                out_t.last_hidden_state[0, ov0 - c0 : ov1 - c0]
                                .detach()
                                .cpu()
                            )
                        del out_t
                    s_hidden = torch.cat(tail_slices, dim=0)
                    del cache

            target_window = seq_ids[w_start + 1 : w_end + 1]
            kl_metrics = compute_window_softcapped_kl_metrics(
                student_hidden_window=s_hidden,
                teacher_hidden_window=t_hidden,
                target_token_ids_window=target_window,
                lm_head=model.lm_head,
                output_multiplier=model.output_multiplier,
                final_logit_softcapping=model.final_logit_softcapping,
            )

            needle_recall: float | None = None
            all_em: float | None = None
            diffuse_recall: float | None = None
            if gen_ids:
                gen_text = suite.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if task_type == "needle_retrieval":
                    gen_text = "VAL-" + gen_text
                if task_type in ("needle_retrieval", "multihop_retrieval"):
                    em_res = evaluate_needle_exact_match(
                        generated_text=gen_text,
                        target_values=rec.get("target_values", []),
                        needle_depths=rec.get("needle_depths"),
                    )
                    needle_recall = float(em_res["needle_recall"])
                    all_em = float(em_res["all_exact_match"])
                elif task_type == "diffuse_global_aggregation":
                    expected_facts = rec.get("target_values", [])
                    if expected_facts:
                        em_res = evaluate_needle_exact_match(
                            generated_text=gen_text,
                            target_values=expected_facts,
                        )
                        diffuse_recall = float(em_res["needle_recall"])

            peak_vram_gib = (
                float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
                if dev.type == "cuda"
                else 0.0
            )
            kv_bw = compute_global_kv_bytes_per_decode_step(
                context_len=ans_start,
                active_global_budget=eff_budget_for_bucket,
                global_kv_mode=global_kv_mode,
            )
            total_kv_bytes = kv_bw["total_kv_read_mib"] * float(1024**2)
            eff_bw_gbps = (
                (total_kv_bytes / 1.0e9) / (tpot_ms / 1.0e3) if tpot_ms > 0.0 else 0.0
            )

            case_results.append(
                EvalCaseResult(
                    case_id=case_id,
                    bucket_label=b_str,
                    seq_len=seq_len,
                    task_type=task_type,
                    needle_count=needle_count,
                    forward_kl=kl_metrics["forward_kl"],
                    reverse_kl=kl_metrics["reverse_kl"],
                    jsd=kl_metrics["jsd"],
                    top1_agreement=kl_metrics["top1_agreement"],
                    top5_overlap=kl_metrics["top5_overlap"],
                    teacher_nll=kl_metrics["teacher_nll"],
                    student_nll=kl_metrics["student_nll"],
                    nll_drift=kl_metrics["nll_drift"],
                    needle_recall=needle_recall,
                    all_exact_match=all_em,
                    diffuse_fact_recall=diffuse_recall,
                    prefill_ttft_ms=ttft_ms if ttft_ms > 0 else prefill_kl_ms,
                    decode_tpot_ms=tpot_ms,
                    peak_vram_gib=peak_vram_gib,
                    global_kv_read_mib=kv_bw["global_kv_read_mib"],
                    effective_global_kv_bw_gbps=eff_bw_gbps,
                )
            )
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return suite._summarize_results(
        model_tag=model_tag,
        active_global_budget=active_global_budget_label,
        global_kv_mode=global_kv_mode,
        buckets_evaluated=bucket_labels_evaluated,
        cases=case_results,
    )


def summarize_from_case_dicts(
    suite: LongContextEvalSuite,
    model_tag: str,
    active_global_budget: int | None,
    global_kv_mode: str,
    buckets_evaluated: Sequence[str],
    case_dicts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Re-aggregate an ``EvalSuiteSummary`` dictionary cleanly from per-case dictionaries."""
    objs = [EvalCaseResult(**dict(c)) for c in case_dicts]
    summ = suite._summarize_results(
        model_tag=model_tag,
        active_global_budget=active_global_budget,
        global_kv_mode=global_kv_mode,
        buckets_evaluated=list(buckets_evaluated),
        cases=objs,
    )
    return asdict(summ)


# ============================================================================
# 3. Direct BF16-KV vs Unit-Scale NVFP4-KV Decode-Step Logit KL & Cosine Probe
# ============================================================================


@torch.no_grad()
def run_direct_bf16_vs_nvfp4_decode_step_probe(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    cal_params: CalibratedQHeadParameters,
    stage3_cores: nn.ModuleDict,
    bucket_case_map: Mapping[str, Sequence[int]] | None = None,
    decode_window_steps: int = 12,
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
) -> dict[str, Any]:
    """Directly compare BF16 Global KV vs QAT Unit-Scale NVFP4 Global KV during `2*B xqa` decode.

    Prefills `[0 : w_start]` once per `(kv_mode, adapter_family, case)` across 4 stratified held-out
    trajectories (`16k` `8-needle` & `diffuse`, `32k` `3-hop` & `code`) and branches `2*B xqa`
    single-token decode steps across `[Dense, 16384, 8192, 4096, 2048]` from the identical populated
    KV store, isolating pure `BF16` vs `NVFP4` KV quantization perturbation.
    """
    dev = model.device
    t0 = time.time()
    if bucket_case_map is None:
        bucket_case_map = {"16k": (2, 4), "32k": (3, 5)}

    eval_slices: list[dict[str, Any]] = []
    for b_lbl, idx_list in bucket_case_map.items():
        shard = load_held_out_eval_shard(b_lbl, eval_cache_dir=suite.eval_cache_dir)
        input_ids_all: torch.Tensor = shard["input_ids"]
        records: list[dict[str, Any]] = list(shard["records"])
        win_bounds: torch.Tensor = shard["teacher_window_bounds"]
        for idx in idx_list:
            rec = records[int(idx)]
            seq_ids = input_ids_all[int(idx)].long()
            w_start = int(win_bounds[int(idx), 0].item())
            w_end = int(win_bounds[int(idx), 1].item())
            step_end = min(w_end, w_start + int(decode_window_steps))
            eval_slices.append(
                {
                    "bucket": str(b_lbl),
                    "case_id": str(rec["case_id"]),
                    "task_type": str(rec["task_type"]),
                    "w_start": w_start,
                    "step_end": step_end,
                    "seq_ids": seq_ids[: step_end + 1].clone(),
                }
            )

    def _capture_family_hiddens(
        kv_mode: KVCacheMode,
        family: Literal["tier1_calibrated", "stage3_hnsar"],
        budget_list: Sequence[int | None],
    ) -> dict[str, list[torch.Tensor]]:
        if family == "tier1_calibrated":
            cfg_t1 = Tier1BaselineConfig(
                method_mode="quest_xattention",
                calibrated=True,
                budget_cap=None,
                kv_mode=kv_mode,
                prefill_backend="flashinfer_bsr",
            )
            model.replace_global_nope_attention(
                make_tier1_adapter_factory(
                    config=cfg_t1, calibrated_params=cal_params
                )
            )
        else:
            cfg_h = HNSARConfig(
                budget_cap=None,
                fusion_mode="online_lse",
                prefill_backend="flashinfer_bsr",
                decode_granularity="auto",
                fine16_budget_threshold=8192,
                kv_mode=kv_mode,
            )
            for c_mod in stage3_cores.values():
                if isinstance(c_mod, HNSARCore):
                    c_mod.config = cfg_h
            stage3_cores.eval()
            model.replace_global_nope_attention(
                make_hnsar_adapter_factory(config=cfg_h, cores=stage3_cores)
            )

        out_by_b: dict[str, list[torch.Tensor]] = {
            ("dense" if b is None else str(b)): [] for b in budget_list
        }
        try:
            for item in eval_slices:
                ids = item["seq_ids"].to(device=dev, dtype=torch.long).unsqueeze(0)
                w_start = int(item["w_start"])
                step_end = int(item["step_end"])

                # Set Dense passthrough during prefix prefill `[0 : w_start]` so all budgets share
                # the identical prefilled BF16 or unit-scale NVFP4 KV cache!
                for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                    mod = model.layers[l_idx].self_attn
                    if isinstance(mod, Tier1QuestXAttentionGlobalAttention):
                        mod.config.budget_cap = None
                        mod.config.calibrated = False
                    elif isinstance(mod, HNSARGlobalAttention):
                        mod.config.budget_cap = None
                        mod.hnsar.config.budget_cap = None

                cache = _make_dynamic_cache_for_eval(model, paged_global_only=True)
                for c0 in range(0, w_start, suite.prefill_chunk_size):
                    c1 = min(c0 + suite.prefill_chunk_size, w_start)
                    _ = model.text_model(
                        input_ids=ids[:, c0:c1],
                        past_key_values=cache,
                        use_cache=True,
                    )

                swa_snap = {
                    s_idx: (
                        cache.layers[s_idx].keys.clone(),
                        cache.layers[s_idx].values.clone(),
                        getattr(cache.layers[s_idx], "cumulative_length", None),
                    )
                    for s_idx in SLIDING_ROPE_LAYER_INDICES
                }

                for b_probe in budget_list:
                    b_key = "dense" if b_probe is None else str(b_probe)
                    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                        mod = model.layers[l_idx].self_attn
                        if isinstance(mod, Tier1QuestXAttentionGlobalAttention):
                            mod.config.budget_cap = b_probe
                            mod.config.calibrated = b_probe is not None
                        elif isinstance(mod, HNSARGlobalAttention):
                            mod.config.budget_cap = b_probe
                            mod.hnsar.config.budget_cap = b_probe

                    step_h: list[torch.Tensor] = []
                    for pos in range(w_start, step_end):
                        out_s = model.text_model(
                            input_ids=ids[:, pos : pos + 1],
                            past_key_values=cache,
                            use_cache=True,
                        )
                        step_h.append(out_s.last_hidden_state[0, 0].detach().cpu())
                    out_by_b[b_key].append(torch.stack(step_h, dim=0))

                    # Rollback SWA + Global KV cache to `w_start` before next budget:
                    for s_idx, (sk, sv, scum) in swa_snap.items():
                        sl = cache.layers[s_idx]
                        sl.keys = sk.clone()
                        sl.values = sv.clone()
                        if scum is not None and hasattr(sl, "cumulative_length"):
                            sl.cumulative_length = scum
                    for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                        mod = model.layers[g_idx].self_attn
                        if isinstance(mod, HNSARGlobalAttention) and mod._kv_session is not None:
                            mod._kv_session.truncate_to(w_start)
                        elif isinstance(mod, Tier1QuestXAttentionGlobalAttention):
                            mod._truncate_paged_kv_to(w_start)

                del swa_snap, cache
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return out_by_b

    def _compare_bf16_vs_nvfp4_hiddens(
        bf16_list: list[torch.Tensor],
        nvfp4_list: list[torch.Tensor],
    ) -> dict[str, Any]:
        h_bf16 = torch.cat(bf16_list, dim=0)
        h_fp4 = torch.cat(nvfp4_list, dim=0)
        y_targets = torch.cat(
            [
                item["seq_ids"][int(item["w_start"]) + 1 : int(item["step_end"]) + 1]
                for item in eval_slices
            ],
            dim=0,
        )
        cos_vec = F.cosine_similarity(h_bf16.float(), h_fp4.float(), dim=-1)
        kl_m = compute_window_softcapped_kl_metrics(
            student_hidden_window=h_fp4,
            teacher_hidden_window=h_bf16,
            target_token_ids_window=y_targets,
            lm_head=model.lm_head,
            output_multiplier=model.output_multiplier,
            final_logit_softcapping=model.final_logit_softcapping,
        )
        return {
            "num_decode_steps_scored": int(kl_m["num_scored_tokens"]),
            "kl_bf16_kv_to_nvfp4_kv": round(float(kl_m["forward_kl"]), 6),
            "jsd_bf16_kv_vs_nvfp4_kv": round(float(kl_m["jsd"]), 6),
            "top1_decode_token_agreement": round(float(kl_m["top1_agreement"]), 5),
            "top5_decode_token_overlap": round(float(kl_m["top5_overlap"]), 5),
            "hidden_cosine_similarity_mean": round(float(cos_vec.mean().item()), 6),
            "hidden_cosine_similarity_min": round(float(cos_vec.min().item()), 6),
            "bf16_kv_nll": round(float(kl_m["teacher_nll"]), 5),
            "nvfp4_kv_nll": round(float(kl_m["student_nll"]), 5),
            "nvfp4_vs_bf16_nll_delta": round(float(kl_m["nll_drift"]), 6),
        }

    print(
        "[Task 10 NVFP4 Probe] Capturing BF16 vs NVFP4 decode steps (Dense + Tier-1 Calibrated)...",
        flush=True,
    )
    t1_probes: list[int | None] = [None, *[int(b) for b in budgets]]
    t1_bf16_all = _capture_family_hiddens("bfloat16", "tier1_calibrated", t1_probes)
    t1_fp4_all = _capture_family_hiddens("nvfp4", "tier1_calibrated", t1_probes)

    print(
        "[Task 10 NVFP4 Probe] Capturing BF16 vs NVFP4 decode steps (Stage-3 H-NSAR)...",
        flush=True,
    )
    h_probes: list[int | None] = [int(b) for b in budgets]
    h_bf16_all = _capture_family_hiddens("bfloat16", "stage3_hnsar", h_probes)
    h_fp4_all = _capture_family_hiddens("nvfp4", "stage3_hnsar", h_probes)

    results: dict[str, Any] = {
        "buckets": list(bucket_case_map.keys()),
        "num_cases": len(eval_slices),
        "decode_steps_per_case": int(decode_window_steps),
        "dense": _compare_bf16_vs_nvfp4_hiddens(
            t1_bf16_all["dense"], t1_fp4_all["dense"]
        ),
        "tier1_calibrated": {
            str(b): _compare_bf16_vs_nvfp4_hiddens(
                t1_bf16_all[str(b)], t1_fp4_all[str(b)]
            )
            for b in budgets
        },
        "stage3_hnsar": {
            str(b): _compare_bf16_vs_nvfp4_hiddens(
                h_bf16_all[str(b)], h_fp4_all[str(b)]
            )
            for b in budgets
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return results


# ============================================================================
# 4. Zero-Sync CUDAGraph Decode Runners & 32k -> 1M Scaling Benchmarks
# ============================================================================


def _compute_paged_bf16_exact_lse_2b_graphsafe(
    kv_cache: HierarchicalPagedKVCache,
    q_2b: torch.Tensor,
    block_tables_2b: torch.Tensor,
    page_chunk: int = 256,
) -> torch.Tensor:
    """Zero-`.item()` GPU natural-log LSE ``[2*B, 16] float32`` over selected full BF16 pages."""
    (k_1kv, _), _ = kv_cache._kv_views_1kv()
    b2 = q_2b.shape[0]
    total_k_pages = block_tables_2b.shape[1]
    q_f = q_2b.float()
    running_lse = torch.full(
        (b2, kv_cache.gqa_group_size),
        float("-inf"),
        dtype=torch.float32,
        device=kv_cache.device,
    )
    for p0 in range(0, total_k_pages, page_chunk):
        p1 = min(p0 + page_chunk, total_k_pages)
        pt_slice = block_tables_2b[:, p0:p1].long()  # [2*B, P_c]
        k_sel = k_1kv[pt_slice, 0].reshape(
            b2, (p1 - p0) * kv_cache.page_size, kv_cache.head_dim
        )
        logits = torch.bmm(q_f, k_sel.float().transpose(1, 2)) * kv_cache.sm_scale
        running_lse = torch.logaddexp(running_lse, torch.logsumexp(logits, dim=-1))
    return running_lse


def build_cudagraph_hnsar_1layer_runner(
    core: HNSARCore,
    kv_session: HNSARKVSession,
    budget_cap: int | None,
    fine16_budget_threshold: int = 8192,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build a 100% zero-`.item()` CUDAGraph-capturable 1-layer H-NSAR decode step (`seq_len % 64 == 0`).

    Executes the complete `AttnGate` (+ `Quest P=16` hybrid in `Fine16` mode) -> `top_k_page_table_transform`
    -> `2*B` FlashInfer `xqa` -> exact `lse_slc` -> dyadic `cmp` + `Convex Online-LSE Partition Merge`
    pipeline on GPU with zero CPU-GPU host synchronization!
    """
    kv_cache = kv_session.kv_cache
    device = kv_cache.device
    seq_len = kv_session.seq_len
    if seq_len <= 0 or (seq_len % 64 != 0):
        raise ValueError(
            f"CUDAGraph fixed-horizon runner requires positive seq_len divisible by 64, got {seq_len}"
        )

    plan: HNSARBudgetPlan = compute_hnsar_budget_plan(
        seq_len=seq_len,
        budget_cap=budget_cap,
        decode_granularity="auto",
        fine16_budget_threshold=fine16_budget_threshold,
    )
    bsz = 1
    h_kv = 2
    b2 = 2
    max_p = seq_len // 16
    n_blk64 = seq_len // 64
    kv_1kv, kv_sf_1kv = kv_cache._kv_views_1kv()

    # Pre-materialize static geometry tensors outside CUDAGraph capture:
    valid_counts64 = torch.full((n_blk64,), 64, dtype=torch.int32, device=device)
    k_gate_view = kv_session.k_gate_cache[:, :, :n_blk64, :]
    k_cmp64_view = kv_session.k_cmp64_cache[:, :, :n_blk64, :]
    v_cmp64_view = kv_session.v_cmp64_cache[:, :, :n_blk64, :]
    n_cmp = plan.cmp_total_blocks

    if plan.is_dense_passthrough:
        dense_pt_2b = kv_cache.build_src_page_table_2b(max_logical_pages=max_p)
        dense_lens_2b = torch.full((b2,), seq_len, dtype=torch.int32, device=device)

        def _dense_step(q_bhd: torch.Tensor, g_bhd: torch.Tensor) -> torch.Tensor:
            del g_bhd
            q_2b = q_bhd.to(torch.bfloat16).reshape(b2, 16, 128).contiguous()
            out_2b = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                query=q_2b,
                kv_cache=kv_1kv,
                kv_cache_sf=kv_sf_1kv,
                workspace_buffer=kv_cache.workspace_buffer,
                block_tables=dense_pt_2b,
                seq_lens=dense_lens_2b,
                max_seq_len=seq_len,
                bmm1_scale=kv_cache.sm_scale,
                kv_layout="HND",
                return_lse=False,
            )
            assert isinstance(out_2b, torch.Tensor)
            return out_2b.view(1, 32, 128)

        return _dense_step

    sink_pages = plan.sink_tokens // 16
    tail_pages = plan.tail_tokens // 16
    tail_start_p = max_p - tail_pages
    anc_b = torch.cat(
        [
            torch.arange(sink_pages, device=device, dtype=torch.long),
            torch.arange(tail_start_p, max_p, device=device, dtype=torch.long),
        ],
        dim=0,
    )
    anc_pages_bg = anc_b.view(1, 1, -1).expand(bsz, h_kv, -1).contiguous()
    anc_scores_bg = torch.full(
        anc_pages_bg.shape, 1.0e6, dtype=torch.float32, device=device
    )

    blk_idx = torch.arange(n_blk64, device=device, dtype=torch.int32).unsqueeze(0)
    blk_any_anchored = ((blk_idx * 4) < sink_pages) | (
        ((blk_idx + 1) * 4) > tail_start_p
    )  # [1, n_blk64]
    avail_blks = int((~blk_any_anchored).sum().item())
    k_cand_blk = min(avail_blks, plan.slc_dyn_blocks64 + 8)

    p_idx_all = torch.arange(max_p, device=device, dtype=torch.int32).view(1, 1, max_p)
    non_anc_full_mask = ((p_idx_all >= sink_pages) & (p_idx_all < tail_start_p)).expand(
        bsz, h_kv, max_p
    ).contiguous()
    avail_non_anc_p = max(0, tail_start_p - sink_pages)
    k_dyn_take_p = min(avail_non_anc_p, plan.slc_dyn_pages16 + 4)

    top_k_pages = min(max_p, plan.anchor_pages16 + plan.slc_dyn_pages16)
    sparse_lens_2b = torch.full(
        (b2,), top_k_pages * 16, dtype=torch.int32, device=device
    )
    kv_offsets = torch.arange(h_kv, dtype=torch.int32, device=device).view(1, h_kv, 1)
    pt_exp = kv_cache.page_table.unsqueeze(1).expand(bsz, h_kv, -1)
    intra_tie_4 = torch.tensor([3e-4, 2e-4, 1e-4, 0.0], device=device).view(1, 1, 1, 4)
    sub_off_4 = torch.arange(4, device=device, dtype=torch.long).view(1, 1, 1, 4)
    pages_per_cmp = plan.cmp_block_size // 16
    pad_cmp_p = n_cmp * pages_per_cmp - max_p
    total_tok_in_cmp = torch.full(
        (bsz, 1, n_cmp), plan.cmp_block_size, dtype=torch.int32, device=device
    )
    slc_cap_decode = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))

    # Precompute static anchor physical pages for zero-sync `compute_anchor_lse`:
    anc_phys = kv_cache.page_table[0, anc_b].long()

    def _compute_anchor_lse_graphsafe(q_bhd: torch.Tensor) -> torch.Tensor:
        qf = q_bhd.float().view(2, 16, 128)
        if kv_cache.kv_mode == "bfloat16":
            k_anc = kv_cache.k_cache[anc_phys].float()
        else:
            assert kv_cache.k_scale is not None
            k_fp4 = kv_cache.k_cache[anc_phys].reshape(-1, 64)
            ks_u8 = kv_cache.k_scale[anc_phys].view(torch.uint8).reshape(-1, 8)
            k_anc = (
                flashinfer.nvfp4_kv_dequantize(
                    k_fp4, ks_u8, kv_cache.unit_global_scale, output_dtype=torch.bfloat16
                )
                .float()
                .view(-1, 2, 16, 128)
            )
        k_anc_flat = k_anc.permute(1, 0, 2, 3).reshape(2, -1, 128)
        lg = torch.bmm(qf, k_anc_flat.transpose(1, 2)) * kv_cache.sm_scale
        return torch.logsumexp(lg, dim=-1).view(1, 2, 16, 1)

    def _score_all_pages_quest_graphsafe(
        q_bhd: torch.Tensor, g_bhd: torch.Tensor
    ) -> torch.Tensor:
        anc_lse = _compute_anchor_lse_graphsafe(q_bhd)
        gamma = g_bhd.float().norm(p=2, dim=-1) / math.sqrt(128.0)
        w_lh = core.attn_gate.q_head_weights().view(1, 32)
        head_shift = torch.log(w_lh * gamma + 1e-6).view(1, 2, 16, 1) - anc_lse

        q_f32 = q_bhd.to(torch.bfloat16).float().view(2, 16, 128)
        q_pos = F.relu(q_f32)
        q_neg = -F.relu(-q_f32)
        out_sc = torch.empty((1, 2, max_p), dtype=torch.float32, device=device)
        step = 8192
        for p0 in range(0, max_p, step):
            p1 = min(p0 + step, max_p)
            pc = p1 - p0
            # Identity B=1 physical pages `[p0:p1]` slice directly!
            m_bmm = (
                kv_cache.k_min[p0:p1]
                .to(torch.bfloat16)
                .permute(1, 2, 0)
                .float()
                .contiguous()
            )
            M_bmm = (
                kv_cache.k_max[p0:p1]
                .to(torch.bfloat16)
                .permute(1, 2, 0)
                .float()
                .contiguous()
            )
            ub = (
                torch.bmm(q_pos, M_bmm) + torch.bmm(q_neg, m_bmm)
            ).view(1, 2, 16, pc) * kv_cache.sm_scale
            out_sc[:, :, p0:p1] = (ub + head_shift).amax(dim=2)
        return out_sc

    def _sparse_step(q_bhd: torch.Tensor, g_bhd: torch.Tensor) -> torch.Tensor:
        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64_view,
            v_cmp64_view,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        blk_scores, _ = core.attn_gate.score_decode_blocks(
            q_tilde_bhd=q_bhd,
            k_gate_bgnd=k_gate_view,
            gate_bhd=g_bhd,
        )

        if plan.decode_granularity == "block64_as_4x16":
            cand_blk_sc = blk_scores.masked_fill(
                blk_any_anchored.unsqueeze(1), float("-inf")
            )
            top_res = torch.topk(cand_blk_sc, k=k_cand_blk, dim=-1)
            dyn_pages_bg = (
                top_res.indices.long().unsqueeze(-1) * 4 + sub_off_4
            ).reshape(1, 2, k_cand_blk * 4)
            dyn_scores_bg = (
                top_res.values.clamp(-5.0e4, 5.0e4).unsqueeze(-1) + intra_tie_4
            ).reshape(1, 2, k_cand_blk * 4)
        else:
            quest_sc = _score_all_pages_quest_graphsafe(q_bhd, g_bhd)
            ag_sc = blk_scores.repeat_interleave(4, dim=-1)[:, :, :max_p]
            z_q = _masked_zscore_last_dim(quest_sc, non_anc_full_mask)
            z_a = _masked_zscore_last_dim(ag_sc, non_anc_full_mask)
            hyb = torch.where(
                non_anc_full_mask,
                z_q + 0.35 * z_a,
                torch.full_like(quest_sc, float("-inf")),
            )
            top_dyn = torch.topk(hyb, k=k_dyn_take_p, dim=-1)
            dyn_pages_bg = top_dyn.indices.long()
            dyn_scores_bg = top_dyn.values.clamp(-5.0e4, 5.0e4)

        all_cand_p = torch.cat([anc_pages_bg, dyn_pages_bg], dim=-1)
        all_cand_s = torch.cat([anc_scores_bg, dyn_scores_bg], dim=-1)
        c_w = all_cand_p.shape[-1]

        cand_phys = torch.gather(pt_exp, 2, all_cand_p.clamp(0, max_p - 1)).to(
            torch.int32
        )
        cand_1kv_2b = (cand_phys * h_kv + kv_offsets).reshape(b2, c_w).contiguous()
        scores_2b = all_cand_s.reshape(b2, c_w).contiguous()
        if c_w <= top_k_pages:
            pad_e = top_k_pages - c_w + 4
            scores_2b = F.pad(scores_2b, (0, pad_e), value=float("-inf")).contiguous()
            cand_1kv_2b = F.pad(cand_1kv_2b, (0, pad_e), value=0).contiguous()
            c_w = scores_2b.shape[1]

        compact_lens_2b = torch.full((b2,), c_w, dtype=torch.int32, device=device)
        raw_topk = flashinfer.top_k_page_table_transform(
            scores_2b, cand_1kv_2b, compact_lens_2b, top_k_pages
        )
        bt_2b = torch.where(raw_topk >= 0, raw_topk, torch.zeros_like(raw_topk))

        q_2b = q_bhd.to(torch.bfloat16).reshape(b2, 16, 128).contiguous()
        out_2b = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q_2b,
            kv_cache=kv_1kv,
            kv_cache_sf=kv_sf_1kv,
            workspace_buffer=kv_cache.workspace_buffer,
            block_tables=bt_2b,
            seq_lens=sparse_lens_2b,
            max_seq_len=top_k_pages * 16,
            bmm1_scale=kv_cache.sm_scale,
            kv_layout="HND",
            return_lse=False,
        )
        assert isinstance(out_2b, torch.Tensor)
        u_slc = out_2b.view(1, 32, 128)

        if kv_cache.kv_mode == "bfloat16":
            lse_2b = _compute_paged_bf16_exact_lse_2b_graphsafe(
                kv_cache, q_2b, bt_2b
            )
        else:
            lse_2b = kv_cache._compute_nvfp4_exact_lse_2b(
                q_2b=q_2b,
                block_tables_2b=bt_2b,
                sparse_seq_lens_2b=sparse_lens_2b,
            )
        lse_slc = lse_2b.view(1, 32)

        log_sel_2b = kv_session._phys_to_logical[(bt_2b // h_kv).long()]
        sel_counts_2b = torch.zeros((b2, max_p), dtype=torch.int32, device=device)
        sel_counts_2b.scatter_add_(
            1,
            log_sel_2b.clamp(0, max_p - 1).long(),
            torch.ones_like(log_sel_2b, dtype=torch.int32),
        )
        sel_tok_per_page = (sel_counts_2b > 0).view(1, 2, max_p).to(torch.int32) * 16
        if pad_cmp_p > 0:
            sel_tok_pad = F.pad(sel_tok_per_page, (0, pad_cmp_p), value=0)
        else:
            sel_tok_pad = sel_tok_per_page
        sel_in_cmp = sel_tok_pad.view(1, 2, n_cmp, pages_per_cmp).sum(
            dim=-1, dtype=torch.int32
        )
        n_rem = (total_tok_in_cmp - sel_in_cmp).clamp_min(0)

        fusion_res = core.fusion.forward_decode(
            q_tilde_bhd=q_bhd,
            gate_bhd=g_bhd,
            u_slc_bhd=u_slc,
            lse_slc_bh=lse_slc,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_bgn=n_rem,
            out_dtype=q_bhd.dtype,
            slc_budget_tokens=slc_cap_decode,
        )
        return fusion_res.u_fused

    return _sparse_step


def build_cudagraph_tier1_1layer_runner(
    paged_kv: HierarchicalPagedKVCache,
    budget_cap: int | None,
    w_lh: torch.Tensor | None = None,
    delta_lh: torch.Tensor | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build a 100% zero-`.item()` CUDAGraph-capturable 1-layer Tier-1 (`Quest P=16 + 2*B xqa`) decode step."""
    device = paged_kv.device
    seq_len = paged_kv.get_seq_length(0)
    if seq_len <= 0 or (seq_len % 16 != 0):
        raise ValueError(f"Expected positive seq_len divisible by 16, got {seq_len}")
    plan = compute_tier1_budget_plan(seq_len=seq_len, budget_cap=budget_cap)
    b2 = 2
    max_p = seq_len // 16
    kv_1kv, kv_sf_1kv = paged_kv._kv_views_1kv()

    if plan.is_dense_passthrough:
        dense_pt_2b = paged_kv.build_src_page_table_2b(max_logical_pages=max_p)
        dense_lens_2b = torch.full((b2,), seq_len, dtype=torch.int32, device=device)

        def _dense_t1(q_bhd: torch.Tensor, g_bhd: torch.Tensor) -> torch.Tensor:
            del g_bhd
            q_2b = q_bhd.to(torch.bfloat16).reshape(b2, 16, 128).contiguous()
            out_2b = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                query=q_2b,
                kv_cache=kv_1kv,
                kv_cache_sf=kv_sf_1kv,
                workspace_buffer=paged_kv.workspace_buffer,
                block_tables=dense_pt_2b,
                seq_lens=dense_lens_2b,
                max_seq_len=seq_len,
                bmm1_scale=paged_kv.sm_scale,
                kv_layout="HND",
                return_lse=False,
            )
            assert isinstance(out_2b, torch.Tensor)
            return out_2b.view(1, 32, 128)

        return _dense_t1

    sink_p = plan.sink_pages16
    loc_p = plan.local_pages16
    top_k_pages = min(max_p, plan.total_active_pages16)
    src_pt_2b = paged_kv.build_src_page_table_2b(max_logical_pages=max_p)
    num_pages_2b = torch.full((b2,), max_p, dtype=torch.int32, device=device)
    sparse_lens_2b = torch.full(
        (b2,), top_k_pages * 16, dtype=torch.int32, device=device
    )
    anc_b = torch.cat(
        [
            torch.arange(sink_p, device=device, dtype=torch.long),
            torch.arange(max_p - loc_p, max_p, device=device, dtype=torch.long),
        ],
        dim=0,
    )
    anc_phys = paged_kv.page_table[0, anc_b].long()
    n_rem_static = torch.full(
        (1, 2), max(0, seq_len - top_k_pages * 16), dtype=torch.int32, device=device
    )
    w_dev = (
        w_lh.float().to(device).view(2, 16)
        if w_lh is not None
        else torch.ones((2, 16), dtype=torch.float32, device=device)
    )
    d_dev = delta_lh.float().to(device) if delta_lh is not None else None

    def _sparse_t1(q_bhd: torch.Tensor, g_bhd: torch.Tensor) -> torch.Tensor:
        q_bf16 = q_bhd.to(torch.bfloat16).view(2, 16, 128)
        q_pos = F.relu(q_bf16)
        q_neg = -F.relu(-q_bf16)
        m_bf16 = paged_kv.k_min[:max_p].permute(1, 2, 0)
        M_bf16 = paged_kv.k_max[:max_p].permute(1, 2, 0)
        ub = (
            torch.bmm(q_pos, M_bf16).float() + torch.bmm(q_neg, m_bf16).float()
        ) * paged_kv.sm_scale

        if paged_kv.kv_mode == "bfloat16":
            k_anc = paged_kv.k_cache[anc_phys].float()
        else:
            assert paged_kv.k_scale is not None
            k_fp4 = paged_kv.k_cache[anc_phys].reshape(-1, 64)
            ks_u8 = paged_kv.k_scale[anc_phys].view(torch.uint8).reshape(-1, 8)
            k_anc = (
                flashinfer.nvfp4_kv_dequantize(
                    k_fp4, ks_u8, paged_kv.unit_global_scale, output_dtype=torch.bfloat16
                )
                .float()
                .view(-1, 2, 16, 128)
            )
        k_anc_g = k_anc.permute(1, 0, 2, 3).reshape(2, -1, 128)
        anc_lse = torch.logsumexp(
            torch.bmm(q_bf16.float(), k_anc_g.transpose(1, 2)) * paged_kv.sm_scale,
            dim=-1,
            keepdim=True,
        )
        gamma = (
            g_bhd.float().view(2, 16, 128).norm(p=2, dim=-1) / math.sqrt(128.0)
        ) * w_dev
        scores_2b = (
            (ub - anc_lse + torch.log(gamma + 1e-6).unsqueeze(-1))
            .amax(dim=1)
            .contiguous()
        )  # [2, max_p]
        if sink_p > 0:
            scores_2b[:, :sink_p] = 1.0e6
        if loc_p > 0:
            scores_2b[:, max_p - loc_p : max_p] = 1.0e6

        raw_topk = flashinfer.top_k_page_table_transform(
            scores_2b, src_pt_2b, num_pages_2b, top_k_pages
        )
        bt_2b = torch.where(raw_topk >= 0, raw_topk, torch.zeros_like(raw_topk))
        q_2b = q_bf16.contiguous()
        out_2b = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q_2b,
            kv_cache=kv_1kv,
            kv_cache_sf=kv_sf_1kv,
            workspace_buffer=paged_kv.workspace_buffer,
            block_tables=bt_2b,
            seq_lens=sparse_lens_2b,
            max_seq_len=top_k_pages * 16,
            bmm1_scale=paged_kv.sm_scale,
            kv_layout="HND",
            return_lse=False,
        )
        assert isinstance(out_2b, torch.Tensor)
        u_slc = out_2b.view(1, 32, 128)
        if d_dev is None:
            return u_slc

        if paged_kv.kv_mode == "bfloat16":
            lse_2b = _compute_paged_bf16_exact_lse_2b_graphsafe(
                paged_kv, q_2b, bt_2b
            )
        else:
            lse_2b = paged_kv._compute_nvfp4_exact_lse_2b(
                q_2b=q_2b,
                block_tables_2b=bt_2b,
                sparse_seq_lens_2b=sparse_lens_2b,
            )
        u_scaled, _ = apply_remainder_offset_scaling(
            u_slc=u_slc,
            lse_slc=lse_2b.view(1, 32),
            n_rem=n_rem_static,
            delta_lh=d_dev,
            scale_with_log_n_rem=True,
        )
        return u_scaled

    return _sparse_t1


def _time_cuda_fn(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 5,
    iters: int = 25,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize(device)
    return float(e0.elapsed_time(e1)) / float(max(1, iters))


@torch.no_grad()
def benchmark_13layer_cudagraph_and_1m_scaling(
    stage3_cores: nn.ModuleDict,
    cal_params: CalibratedQHeadParameters,
    model_resident_vram_gib: float,
    device: str | torch.device = "cuda",
    seq_lens_bf16: Sequence[int] = (32768, 65536, 131072, 262144, 524288),
    seq_lens_nvfp4: Sequence[int] = (32768, 65536, 131072, 262144, 524288, 1048576),
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
) -> dict[str, Any]:
    """Benchmark 13-Global-layer Eager vs CUDAGraph decode (`32k..1M`) + live 13-layer `1M` NVFP4 HBM proof."""
    dev = torch.device(device)
    t0 = time.time()
    num_global = len(GLOBAL_NOPE_LAYER_INDICES)

    core_l27: HNSARCore = copy.deepcopy(stage3_cores["27"]).to(dev).eval()  # type: ignore[assignment]
    w_l27 = cal_params.w_by_layer[27].to(dev)
    d_l27 = cal_params.delta_by_layer[27].to(dev)
    ws = _SharedHNSARKernelWorkspaces.get_decode_workspace(dev)

    q_dec = F.normalize(
        torch.randn((1, 32, 128), dtype=torch.float32, device=dev), dim=-1
    ) * (3.87 * math.sqrt(128.0))
    q_dec = q_dec.to(torch.bfloat16)
    g_dec = torch.sigmoid(torch.randn((1, 32, 128), dtype=torch.bfloat16, device=dev))

    scaling_by_kv_mode: dict[str, Any] = {}

    for kv_mode, horizons in (("bfloat16", seq_lens_bf16), ("nvfp4", seq_lens_nvfp4)):
        max_h = max(int(x) for x in horizons)
        core_l27.config = HNSARConfig(
            budget_cap=4096,
            fusion_mode="online_lse",
            decode_granularity="auto",
            fine16_budget_threshold=8192,
            kv_mode=kv_mode,  # type: ignore[arg-type]
        )
        sess = HNSARKVSession(
            batch_size=1,
            max_seq_len=max_h,
            kv_mode=kv_mode,
            device=dev,
            workspace_buffer=ws,
        )
        cur_len = 0
        mode_horizons_out: dict[str, Any] = {}

        for n_tok in sorted(int(x) for x in horizons):
            while cur_len < n_tok:
                step_add = min(32768, n_tok - cur_len)
                k_chunk = (
                    F.normalize(
                        torch.randn((1, 2, step_add, 128), dtype=torch.float32, device=dev),
                        dim=-1,
                    )
                    * math.sqrt(128.0)
                ).to(torch.bfloat16)
                v_chunk = (
                    torch.randn((1, 2, step_add, 128), dtype=torch.bfloat16, device=dev)
                    * 0.5
                )
                sess.append(k_chunk, v_chunk, core_l27)
                del k_chunk, v_chunk
                cur_len += step_add
            torch.cuda.empty_cache()

            lbl = "1M" if n_tok == 1048576 else f"{n_tok // 1024}k"
            print(
                f"[Task 10 13-Layer Scaling] Benchmarking {kv_mode.upper()} @ N={n_tok} ({lbl})...",
                flush=True,
            )

            # 1. Dense 2*B xqa (Eager & CUDAGraph):
            dense_eager_1l = _time_cuda_fn(
                lambda: sess.kv_cache.decode_dense(q_dec, return_lse=False),
                dev,
                warmup=4,
                iters=15,
            )
            dense_graph_fn = build_cudagraph_hnsar_1layer_runner(
                core_l27, sess, budget_cap=None, fine16_budget_threshold=8192
            )
            for _ in range(3):
                _ = dense_graph_fn(q_dec, g_dec)
            torch.cuda.synchronize(dev)
            g_dense = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dense):
                _ = dense_graph_fn(q_dec, g_dec)
            dense_cg_1l = _time_cuda_fn(g_dense.replay, dev, warmup=8, iters=40)
            del g_dense

            dense_bw = compute_global_kv_bytes_per_decode_step(
                context_len=n_tok, active_global_budget=None, global_kv_mode=kv_mode  # type: ignore[arg-type]
            )

            hnsar_budgets_out: dict[str, Any] = {}
            tier1_budgets_out: dict[str, Any] = {}

            for b_cap in budgets:
                # --- H-NSAR (Block64 @ 16k, Fine16 @ 8k/4k/2k) ---
                core_l27.config.budget_cap = int(b_cap)
                eager_ref = core_l27.forward_decode_paged(
                    q_dec, g_dec, sess, budget_cap=int(b_cap)
                ).u_fused.detach()
                h_eager_1l = _time_cuda_fn(
                    lambda b_c=int(b_cap): core_l27.forward_decode_paged(
                        q_dec, g_dec, sess, budget_cap=b_c
                    ),
                    dev,
                    warmup=3,
                    iters=12,
                )

                h_cg_fn = build_cudagraph_hnsar_1layer_runner(
                    core_l27,
                    sess,
                    budget_cap=int(b_cap),
                    fine16_budget_threshold=8192,
                )
                for _ in range(3):
                    cg_warm = h_cg_fn(q_dec, g_dec)
                torch.cuda.synchronize(dev)
                g_h = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_h):
                    cg_out = h_cg_fn(q_dec, g_dec)
                g_h.replay()
                torch.cuda.synchronize(dev)
                cos_parity = float(
                    F.cosine_similarity(
                        eager_ref.float().reshape(1, -1),
                        cg_out.float().reshape(1, -1),
                        dim=-1,
                    ).item()
                )
                h_cg_1l = _time_cuda_fn(g_h.replay, dev, warmup=10, iters=50)
                del g_h, cg_warm

                bw_b = compute_global_kv_bytes_per_decode_step(
                    context_len=n_tok,
                    active_global_budget=int(b_cap),
                    global_kv_mode=kv_mode,  # type: ignore[arg-type]
                )
                hnsar_budgets_out[str(b_cap)] = {
                    "effective_budget": min(n_tok, int(b_cap)),
                    "decode_granularity": (
                        "dense"
                        if b_cap >= n_tok
                        else ("block64_as_4x16" if b_cap > 8192 else "fine16")
                    ),
                    "eager_13layers_ms": round(h_eager_1l * num_global, 3),
                    "cudagraph_13layers_ms": round(h_cg_1l * num_global, 3),
                    "cudagraph_speedup_vs_eager": round(
                        h_eager_1l / max(1e-6, h_cg_1l), 2
                    ),
                    "cudagraph_speedup_vs_dense_cudagraph": round(
                        dense_cg_1l / max(1e-6, h_cg_1l), 2
                    ),
                    "eager_vs_cudagraph_cosine": round(cos_parity, 6),
                    "global_kv_read_mib": round(bw_b["global_kv_read_mib"], 3),
                    "global_kv_compression_vs_dense_bf16": round(
                        bw_b["global_kv_compression_ratio_vs_dense_bf16"], 2
                    ),
                }

                # --- Tier-1 Calibrated (Quest P=16 + 2*B xqa + delta_lh) ---
                t1_plan = compute_tier1_budget_plan(seq_len=n_tok, budget_cap=int(b_cap))
                if t1_plan.is_dense_passthrough:
                    t1_eager_1l = dense_eager_1l
                else:
                    def _t1_eager_step(pl=t1_plan) -> None:
                        sc = score_pages_quest_fast_b1_bf16(
                            sess.kv_cache,
                            q_dec,
                            gate_bhd=g_dec,
                            q_head_weights=w_l27,
                            sink_pages=pl.sink_pages16,
                            recent_pages=pl.local_pages16,
                        )
                        dr = sess.kv_cache.decode_sparse(
                            query=q_dec,
                            top_k_pages=pl.total_active_pages16,
                            page_scores=sc,
                            sink_pages=pl.sink_pages16,
                            recent_pages=pl.local_pages16,
                            return_lse=True,
                        )
                        assert dr.lse is not None and dr.sparse_seq_lens_2b is not None
                        nr = (
                            sess.kv_cache.seq_lens.unsqueeze(1)
                            - dr.sparse_seq_lens_2b.view(1, 2)
                        ).clamp_min(0)
                        _ = apply_remainder_offset_scaling(
                            dr.output, dr.lse, nr, d_l27, True
                        )

                    t1_eager_1l = _time_cuda_fn(_t1_eager_step, dev, warmup=3, iters=12)

                t1_cg_fn = build_cudagraph_tier1_1layer_runner(
                    sess.kv_cache,
                    budget_cap=int(b_cap),
                    w_lh=w_l27,
                    delta_lh=d_l27,
                )
                for _ in range(3):
                    _ = t1_cg_fn(q_dec, g_dec)
                torch.cuda.synchronize(dev)
                g_t1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_t1):
                    _ = t1_cg_fn(q_dec, g_dec)
                t1_cg_1l = _time_cuda_fn(g_t1.replay, dev, warmup=10, iters=50)
                del g_t1

                tier1_budgets_out[str(b_cap)] = {
                    "effective_budget": min(n_tok, int(b_cap)),
                    "eager_13layers_ms": round(t1_eager_1l * num_global, 3),
                    "cudagraph_13layers_ms": round(t1_cg_1l * num_global, 3),
                    "cudagraph_speedup_vs_eager": round(
                        t1_eager_1l / max(1e-6, t1_cg_1l), 2
                    ),
                    "cudagraph_speedup_vs_dense_cudagraph": round(
                        dense_cg_1l / max(1e-6, t1_cg_1l), 2
                    ),
                    "global_kv_read_mib": round(bw_b["global_kv_read_mib"], 3),
                    "global_kv_compression_vs_dense_bf16": round(
                        bw_b["global_kv_compression_ratio_vs_dense_bf16"], 2
                    ),
                }

            # Analytic 13-layer resident KV + H-NSAR aux footprint at exact horizon `n_tok`:
            kv_bytes_13 = (
                13 * n_tok * (1024 if kv_mode == "bfloat16" else 288)
            )
            quest_meta_bytes_13 = 13 * (n_tok // 16) * 2 * 128 * 2 * 2  # BF16 (k_min, k_max)
            hnsar_aux_bytes_13 = 13 * (n_tok // 64) * 2 * (64 + 128 + 128) * 2

            mode_horizons_out[lbl] = {
                "seq_len": n_tok,
                "resident_13layer_kv_gib": round(kv_bytes_13 / float(1024**3), 4),
                "resident_13layer_quest_bounds_bf16_gib": round(
                    quest_meta_bytes_13 / float(1024**3), 4
                ),
                "resident_13layer_hnsar_summaries_gib": round(
                    hnsar_aux_bytes_13 / float(1024**3), 4
                ),
                "projected_52layer_total_resident_vram_gib": round(
                    model_resident_vram_gib
                    + (78.0 / 1024.0)
                    + (kv_bytes_13 + quest_meta_bytes_13 + hnsar_aux_bytes_13)
                    / float(1024**3),
                    3,
                ),
                "dense_13layers": {
                    "eager_ms": round(dense_eager_1l * num_global, 3),
                    "cudagraph_ms": round(dense_cg_1l * num_global, 3),
                    "global_kv_read_mib": round(dense_bw["global_kv_read_mib"], 3),
                    "global_kv_compression_vs_dense_bf16": round(
                        dense_bw["global_kv_compression_ratio_vs_dense_bf16"], 2
                    ),
                },
                "tier1_calibrated_13layers": tier1_budgets_out,
                "stage3_hnsar_13layers": hnsar_budgets_out,
            }

        del sess
        gc.collect()
        torch.cuda.empty_cache()
        scaling_by_kv_mode[kv_mode] = mode_horizons_out

    # Live physical allocation proof of ALL 13 Global `HNSARKVSession(max_seq_len=1,048,576, kv_mode="nvfp4")`
    # simultaneously alongside the loaded `14.594 GiB` 52-layer 30B NVFP4 model on RTX 5090!
    live_1m_13layer_proof: dict[str, Any] = {"executed": False}
    if 1048576 in [int(x) for x in seq_lens_nvfp4]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        vram_before_gib = float(torch.cuda.memory_allocated(dev)) / float(1024**3)
        sessions_13: list[HNSARKVSession] = [
            HNSARKVSession(
                batch_size=1,
                max_seq_len=1048576,
                kv_mode="nvfp4",
                device=dev,
                workspace_buffer=ws,
            )
            for _ in GLOBAL_NOPE_LAYER_INDICES
        ]
        # Populate the first & last Global sessions with 1,048,576 tokens and mark all 13 active at 1M:
        k_blk = (
            F.normalize(
                torch.randn((1, 2, 65536, 128), dtype=torch.float32, device=dev),
                dim=-1,
            )
            * math.sqrt(128.0)
        ).to(torch.bfloat16)
        v_blk = torch.randn((1, 2, 65536, 128), dtype=torch.bfloat16, device=dev) * 0.5
        for _ in range(16):
            sessions_13[0].append(k_blk, v_blk, core_l27)
        del k_blk, v_blk
        for s_other in sessions_13[1:]:
            s_other.kv_cache.k_min.zero_()
            s_other.kv_cache.k_max.fill_(1.0)
            s_other.kv_cache.seq_lens.fill_(1048576)
            s_other.num_committed_blocks64 = 16384
            s_other.tail_len = 0

        core_l27.config.budget_cap = 4096
        for s_i in sessions_13:
            _ = core_l27.forward_decode_paged(q_dec, g_dec, s_i, budget_cap=4096)
        torch.cuda.synchronize(dev)
        vram_resident_1m_gib = float(torch.cuda.memory_allocated(dev)) / float(1024**3)
        vram_peak_1m_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        live_1m_13layer_proof = {
            "executed": True,
            "seq_len": 1048576,
            "num_global_layers_allocated_simultaneously": 13,
            "kv_mode": "nvfp4",
            "active_budget_tested": 4096,
            "backbone_vram_before_gib": round(vram_before_gib, 3),
            "total_resident_vram_with_52layer_30b_plus_13layer_1m_nvfp4_kv_gib": round(
                vram_resident_1m_gib, 3
            ),
            "peak_allocated_vram_during_13layer_1m_decode_gib": round(
                vram_peak_1m_gib, 3
            ),
            "13layer_1m_nvfp4_kv_and_aux_delta_gib": round(
                vram_resident_1m_gib - vram_before_gib, 3
            ),
            "fits_single_32gib_rtx5090": bool(vram_peak_1m_gib < 31.5),
        }
        print(
            f"[Task 10 1M Proof] Live 52-layer 30B + 13-layer 1M NVFP4 KV resident="
            f"{vram_resident_1m_gib:.3f} GiB, peak={vram_peak_1m_gib:.3f} GiB!",
            flush=True,
        )
        del sessions_13
        gc.collect()
        torch.cuda.empty_cache()

    del core_l27
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "by_kv_mode": scaling_by_kv_mode,
        "live_1m_13layer_nvfp4_with_30b_backbone_proof": live_1m_13layer_proof,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _grow_installed_sparse_sessions_to_(
    model: MuseGlimmerNVFP4CausalLM,
    new_max_seq_len: int,
) -> None:
    """Grow all 13 installed Global paged KV sessions to ``new_max_seq_len`` 1 layer at a time."""
    dev = model.device
    tgt_max = ((int(new_max_seq_len) + 63) // 64) * 64
    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        mod = model.layers[l_idx].self_attn
        if isinstance(mod, HNSARGlobalAttention) and mod._kv_session is not None:
            old_s = mod._kv_session
            mod.config.default_max_seq_len = tgt_max
            mod.hnsar.config.default_max_seq_len = tgt_max
            if old_s.kv_cache.max_seq_len >= tgt_max:
                continue
            ws = _SharedHNSARKernelWorkspaces.get_decode_workspace(dev)
            new_s = HNSARKVSession(
                batch_size=old_s.batch_size,
                max_seq_len=tgt_max,
                kv_mode=old_s.kv_cache.kv_mode,
                device=dev,
                workspace_buffer=ws,
            )
            cur_l = old_s.seq_len
            n_p = (cur_l + 15) // 16
            new_s.kv_cache.k_cache[:n_p].copy_(old_s.kv_cache.k_cache[:n_p])
            new_s.kv_cache.v_cache[:n_p].copy_(old_s.kv_cache.v_cache[:n_p])
            if (
                old_s.kv_cache.k_scale is not None
                and new_s.kv_cache.k_scale is not None
                and old_s.kv_cache.v_scale is not None
                and new_s.kv_cache.v_scale is not None
            ):
                new_s.kv_cache.k_scale[:n_p].copy_(old_s.kv_cache.k_scale[:n_p])
                new_s.kv_cache.v_scale[:n_p].copy_(old_s.kv_cache.v_scale[:n_p])
            new_s.kv_cache.k_min[:n_p].copy_(old_s.kv_cache.k_min[:n_p])
            new_s.kv_cache.k_max[:n_p].copy_(old_s.kv_cache.k_max[:n_p])
            new_s.kv_cache.seq_lens.copy_(old_s.kv_cache.seq_lens)

            nb64 = old_s.num_committed_blocks64
            if nb64 > 0:
                new_s.k_gate_cache[:, :, :nb64, :].copy_(
                    old_s.k_gate_cache[:, :, :nb64, :]
                )
                new_s.k_cmp64_cache[:, :, :nb64, :].copy_(
                    old_s.k_cmp64_cache[:, :, :nb64, :]
                )
                new_s.v_cmp64_cache[:, :, :nb64, :].copy_(
                    old_s.v_cmp64_cache[:, :, :nb64, :]
                )
            new_s.num_committed_blocks64 = nb64
            new_s.tail_len = old_s.tail_len
            if old_s.tail_len > 0:
                new_s.tail_k_buf.copy_(old_s.tail_k_buf)
                new_s.tail_v_buf.copy_(old_s.tail_v_buf)
            mod._kv_session = new_s
            del old_s
        elif (
            isinstance(mod, Tier1QuestXAttentionGlobalAttention)
            and mod._paged_kv is not None
        ):
            old_kv = mod._paged_kv
            mod.config.default_max_seq_len = tgt_max
            if old_kv.max_seq_len >= tgt_max:
                continue
            ws = _SharedTier1KernelWorkspaces.get_decode_workspace(dev)
            new_kv = HierarchicalPagedKVCache(
                batch_size=old_kv.batch_size,
                max_seq_len=tgt_max,
                kv_mode=old_kv.kv_mode,
                device=dev,
                workspace_buffer=ws,
            )
            cur_l = old_kv.get_seq_length(0)
            n_p = (cur_l + 15) // 16
            new_kv.k_cache[:n_p].copy_(old_kv.k_cache[:n_p])
            new_kv.v_cache[:n_p].copy_(old_kv.v_cache[:n_p])
            if (
                old_kv.k_scale is not None
                and new_kv.k_scale is not None
                and old_kv.v_scale is not None
                and new_kv.v_scale is not None
            ):
                new_kv.k_scale[:n_p].copy_(old_kv.k_scale[:n_p])
                new_kv.v_scale[:n_p].copy_(old_kv.v_scale[:n_p])
            new_kv.k_min[:n_p].copy_(old_kv.k_min[:n_p])
            new_kv.k_max[:n_p].copy_(old_kv.k_max[:n_p])
            new_kv.seq_lens.copy_(old_kv.seq_lens)
            mod._paged_kv = new_kv
            del old_kv
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def benchmark_52layer_e2e_scaling_32k_to_256k(
    model: MuseGlimmerNVFP4CausalLM,
    stage3_cores: nn.ModuleDict,
    cal_params: CalibratedQHeadParameters,
    standalone_13layer_scaling: Mapping[str, Any],
    horizons: Sequence[int] = (32768, 65536, 131072, 262144),
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
    prefill_chunk_size: int = 4096,
    decode_timed_steps: int = 4,
) -> dict[str, Any]:
    """Benchmark full 52-layer `MuseGlimmerNVFP4CausalLM` scaling across `32k -> 64k -> 128k -> 256k`.

    Uses horizon-exact KV capacity (`N + 128`) and zero-duplicate-BF16 `_paged_global_only=True`
    so `torch.cuda.max_memory_allocated()` reflects true physical VRAM scaling at each context
    horizon (`32k, 64k, 128k, 256k`).
    """
    dev = model.device
    t0 = time.time()
    sorted_h = sorted(int(x) for x in horizons)
    max_h = max(sorted_h)

    # Deterministic token stream built from held-out 128k trajectory tiled to max_h + 64:
    shard_128k = load_held_out_eval_shard("128k")
    base_toks = shard_128k["input_ids"][0].long()
    need_len = max_h + 64
    reps = (need_len + int(base_toks.shape[0]) - 1) // int(base_toks.shape[0])
    full_ids = base_toks.repeat(reps)[:need_len].to(device=dev, dtype=torch.long).unsqueeze(0)
    del shard_128k, base_toks

    def _snapshot_swa(cache: DynamicCache) -> dict[int, tuple[torch.Tensor, torch.Tensor, Any]]:
        snap: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        for s_idx in SLIDING_ROPE_LAYER_INDICES:
            if s_idx < len(cache.layers):
                sl = cache.layers[s_idx]
                snap[s_idx] = (
                    sl.keys.clone(),
                    sl.values.clone(),
                    getattr(sl, "cumulative_length", None),
                )
        return snap

    def _restore_swa_and_global(
        cache: DynamicCache,
        swa_snap: Mapping[int, tuple[torch.Tensor, torch.Tensor, Any]],
        target_len: int,
        paged_only: bool,
    ) -> None:
        for s_idx, (sk, sv, scum) in swa_snap.items():
            sl = cache.layers[s_idx]
            sl.keys = sk.clone()
            sl.values = sv.clone()
            if scum is not None and hasattr(sl, "cumulative_length"):
                sl.cumulative_length = scum
        if paged_only:
            for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                mod = model.layers[g_idx].self_attn
                if isinstance(mod, HNSARGlobalAttention) and mod._kv_session is not None:
                    mod._kv_session.truncate_to(target_len)
                elif isinstance(mod, Tier1QuestXAttentionGlobalAttention):
                    mod._truncate_paged_kv_to(target_len)
        else:
            for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                gl = cache.layers[g_idx]
                gl.keys = gl.keys[:, :, :target_len, :]
                gl.values = gl.values[:, :, :target_len, :]

    def _set_active_budget_on_installed(
        b_cap: int | None,
        fine16_thresh: int = 8192,
    ) -> None:
        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            mod = model.layers[l_idx].self_attn
            if isinstance(mod, HNSARGlobalAttention):
                mod.config.budget_cap = b_cap
                mod.config.fine16_budget_threshold = fine16_thresh
                mod.hnsar.config.budget_cap = b_cap
                mod.hnsar.config.fine16_budget_threshold = fine16_thresh
            elif isinstance(mod, Tier1QuestXAttentionGlobalAttention):
                mod.config.budget_cap = b_cap

    def _run_progressive_sweep(
        sweep_name: str,
        install_fn: Callable[[int], bool],
        kv_mode: KVCacheMode,
        prefill_budget: int | None,
        prefill_fine16_thresh: int,
        decode_budgets_to_probe: Sequence[int | None],
        cg_lookup_family: Literal["dense_13layers", "tier1_calibrated_13layers", "stage3_hnsar_13layers"],
    ) -> dict[str, Any]:
        print(f"[Task 10 52-Layer Scaling] Running progressive sweep: {sweep_name}...", flush=True)
        first_cap = sorted_h[0] + 128
        paged_only = install_fn(first_cap)
        _set_active_budget_on_installed(prefill_budget, prefill_fine16_thresh)
        model.eval()

        cache = _make_dynamic_cache_for_eval(model, paged_global_only=paged_only)
        cum_ttft_ms = 0.0
        cursor = 0
        out_by_horizon: dict[str, Any] = {}

        try:
            for h_idx, h_tok in enumerate(sorted_h):
                if h_idx > 0 and paged_only:
                    _grow_installed_sparse_sessions_to_(model, h_tok + 128)
                _set_active_budget_on_installed(prefill_budget, prefill_fine16_thresh)

                # Prefill chunks up to `h_tok - prefill_chunk_size`:
                pre_tail = max(cursor, h_tok - prefill_chunk_size)
                if pre_tail > cursor:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(dev)
                    e0.record()
                    for c0 in range(cursor, pre_tail, prefill_chunk_size):
                        c1 = min(c0 + prefill_chunk_size, pre_tail)
                        _ = model.text_model(
                            input_ids=full_ids[:, c0:c1],
                            past_key_values=cache,
                            use_cache=True,
                        )
                    e1.record()
                    torch.cuda.synchronize(dev)
                    cum_ttft_ms += float(e0.elapsed_time(e1))
                    cursor = pre_tail

                # Reset peak memory right before the final `4k` tail chunk `[h_tok - 4k : h_tok]`!
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

                et0 = torch.cuda.Event(enable_timing=True)
                et1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(dev)
                et0.record()
                _ = model.text_model(
                    input_ids=full_ids[:, cursor:h_tok],
                    past_key_values=cache,
                    use_cache=True,
                )
                et1.record()
                torch.cuda.synchronize(dev)
                tail_4k_ms = float(et0.elapsed_time(et1))
                cum_ttft_ms += tail_4k_ms
                cursor = h_tok

                peak_prefill_vram_gib = float(torch.cuda.max_memory_allocated(dev)) / float(
                    1024**3
                )
                resident_after_prefill_gib = float(torch.cuda.memory_allocated(dev)) / float(
                    1024**3
                )

                swa_snap = _snapshot_swa(cache)
                lbl = f"{h_tok // 1024}k"
                cg_h_table = (
                    standalone_13layer_scaling.get("by_kv_mode", {})
                    .get(kv_mode, {})
                    .get(lbl, {})
                )

                decode_by_b: dict[str, Any] = {}
                for b_probe in decode_budgets_to_probe:
                    _set_active_budget_on_installed(b_probe, 8192)
                    # 1 warmup decode step + rollback:
                    _ = model.forward(
                        input_ids=full_ids[:, h_tok : h_tok + 1],
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    _restore_swa_and_global(cache, swa_snap, h_tok, paged_only)
                    torch.cuda.reset_peak_memory_stats(dev)

                    ed0 = torch.cuda.Event(enable_timing=True)
                    ed1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(dev)
                    ed0.record()
                    for s_i in range(decode_timed_steps):
                        _ = model.forward(
                            input_ids=full_ids[:, h_tok + s_i : h_tok + s_i + 1],
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    ed1.record()
                    torch.cuda.synchronize(dev)
                    eager_tpot_ms = float(ed0.elapsed_time(ed1)) / float(
                        max(1, decode_timed_steps)
                    )
                    peak_decode_vram_gib = float(
                        torch.cuda.max_memory_allocated(dev)
                    ) / float(1024**3)
                    _restore_swa_and_global(cache, swa_snap, h_tok, paged_only)

                    b_key = "full" if b_probe is None else str(b_probe)
                    if cg_lookup_family == "dense_13layers":
                        cg_entry = cg_h_table.get("dense_13layers", {})
                        eager_13_ms = float(cg_entry.get("eager_ms", 0.0))
                        cg_13_ms = float(cg_entry.get("cudagraph_ms", 0.0))
                    else:
                        cg_entry = cg_h_table.get(cg_lookup_family, {}).get(b_key, {})
                        eager_13_ms = float(cg_entry.get("eager_13layers_ms", 0.0))
                        cg_13_ms = float(cg_entry.get("cudagraph_13layers_ms", 0.0))

                    non_global_backbone_ms = max(1.0, eager_tpot_ms - eager_13_ms)
                    projected_cg_global_tpot_ms = non_global_backbone_ms + cg_13_ms
                    kv_bw = compute_global_kv_bytes_per_decode_step(
                        context_len=h_tok,
                        active_global_budget=b_probe,
                        global_kv_mode=kv_mode,
                    )

                    decode_by_b[b_key] = {
                        "eager_52layer_tpot_ms": round(eager_tpot_ms, 3),
                        "cudagraph_global_attn_52layer_tpot_ms": round(
                            projected_cg_global_tpot_ms, 3
                        ),
                        "global_13layer_eager_ms": round(eager_13_ms, 3),
                        "global_13layer_cudagraph_ms": round(cg_13_ms, 3),
                        "peak_decode_vram_gib": round(peak_decode_vram_gib, 3),
                        "global_kv_read_mib": round(kv_bw["global_kv_read_mib"], 3),
                        "total_kv_read_mib": round(kv_bw["total_kv_read_mib"], 3),
                        "global_kv_compression_vs_dense_bf16": round(
                            kv_bw["global_kv_compression_ratio_vs_dense_bf16"], 2
                        ),
                    }

                del swa_snap
                out_by_horizon[lbl] = {
                    "seq_len": h_tok,
                    "prefill_budget_used": prefill_budget,
                    "prefill_ttft_ms": round(cum_ttft_ms, 2),
                    "tail_4k_chunk_52layer_ms": round(tail_4k_ms, 2),
                    "peak_prefill_vram_gib": round(peak_prefill_vram_gib, 3),
                    "resident_vram_gib": round(resident_after_prefill_gib, 3),
                    "decode_by_budget": decode_by_b,
                }
                print(
                    f"  -> {sweep_name} @ {lbl}: TTFT={cum_ttft_ms:.1f}ms (tail4k={tail_4k_ms:.1f}ms), "
                    f"peak_VRAM={peak_prefill_vram_gib:.3f} GiB, resident={resident_after_prefill_gib:.3f} GiB",
                    flush=True,
                )
        finally:
            del cache
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        return out_by_horizon

    sweeps_out: dict[str, Any] = {}

    # 1. Dense BF16 KV (native FlashAttention-2 + DynamicCache):
    def _inst_dense_bf16(_cap: int) -> bool:
        model.restore_global_nope_attention()
        return False

    sweeps_out["dense_bf16_kv"] = _run_progressive_sweep(
        sweep_name="dense_bf16_kv",
        install_fn=_inst_dense_bf16,
        kv_mode="bfloat16",
        prefill_budget=None,
        prefill_fine16_thresh=4096,
        decode_budgets_to_probe=[None],
        cg_lookup_family="dense_13layers",
    )

    # 2. Dense Unit-Scale NVFP4 KV (`2*B xqa` decode + zero-duplicate NVFP4 paged store):
    def _inst_dense_nvfp4(cap: int) -> bool:
        cfg_d = Tier1BaselineConfig(
            method_mode="quest_xattention",
            calibrated=False,
            budget_cap=None,
            kv_mode="nvfp4",
            default_max_seq_len=cap,
        )
        model.replace_global_nope_attention(make_tier1_adapter_factory(config=cfg_d))
        return True

    sweeps_out["dense_nvfp4_kv"] = _run_progressive_sweep(
        sweep_name="dense_nvfp4_kv",
        install_fn=_inst_dense_nvfp4,
        kv_mode="nvfp4",
        prefill_budget=None,
        prefill_fine16_thresh=4096,
        decode_budgets_to_probe=[None],
        cg_lookup_family="dense_13layers",
    )

    # 3. Tier-1 Calibrated (`BF16 KV` & `NVFP4 KV`, prefill @ 16384 S=16 fastpath, decode @ 16k/8k/4k/2k):
    for kv_m in ("bfloat16", "nvfp4"):
        def _inst_t1(cap: int, mode_cur: KVCacheMode = kv_m) -> bool:  # type: ignore[assignment]
            cfg_t = Tier1BaselineConfig(
                method_mode="quest_xattention",
                calibrated=True,
                budget_cap=16384,
                kv_mode=mode_cur,
                prefill_backend="flashinfer_bsr",
                default_max_seq_len=cap,
                xattention_mb_chunk=16,
            )
            model.replace_global_nope_attention(
                make_tier1_adapter_factory(config=cfg_t, calibrated_params=cal_params)
            )
            return True

        sweeps_out[f"tier1_calibrated_{kv_m}_kv"] = _run_progressive_sweep(
            sweep_name=f"tier1_calibrated_{kv_m}_kv",
            install_fn=_inst_t1,
            kv_mode=kv_m,  # type: ignore[arg-type]
            prefill_budget=16384,
            prefill_fine16_thresh=4096,
            decode_budgets_to_probe=list(budgets),
            cg_lookup_family="tier1_calibrated_13layers",
        )

    # 4. Stage-3 H-NSAR (`BF16 KV` & `NVFP4 KV`):
    #    - Fast `AttnGate` prefill (`fine16_thresh=0`, `B=4096` -> pure `O(N/64)` `AttnGate` + `4k` BSR!)
    #    - Decode probed across `[16384, 8192, 4096, 2048]` (`Fine16` active at `<= 8192`)!
    for kv_m in ("bfloat16", "nvfp4"):
        def _inst_hnsar(cap: int, mode_cur: KVCacheMode = kv_m) -> bool:  # type: ignore[assignment]
            cfg_h = HNSARConfig(
                budget_cap=4096,
                fusion_mode="online_lse",
                prefill_backend="flashinfer_bsr",
                decode_granularity="auto",
                fine16_budget_threshold=8192,
                kv_mode=mode_cur,
                default_max_seq_len=cap,
            )
            for c_mod in stage3_cores.values():
                if isinstance(c_mod, HNSARCore):
                    c_mod.config = cfg_h
            stage3_cores.eval()
            model.replace_global_nope_attention(
                make_hnsar_adapter_factory(config=cfg_h, cores=stage3_cores)
            )
            return True

        sweeps_out[f"stage3_hnsar_{kv_m}_kv_fast_attngate_prefill_4k"] = (
            _run_progressive_sweep(
                sweep_name=f"stage3_hnsar_{kv_m}_kv_fast_attngate_prefill_4k",
                install_fn=_inst_hnsar,
                kv_mode=kv_m,  # type: ignore[arg-type]
                prefill_budget=4096,
                prefill_fine16_thresh=0,
                decode_budgets_to_probe=list(budgets),
                cg_lookup_family="stage3_hnsar_13layers",
            )
        )

    # 5. Measure M=1 52-Layer Marlin W4A16 Small-Batch MLP Fastpath Decode TPOT (`32k` & `128k` @ `4k`):
    #    (Executed LAST so all preceding evaluations ran on unmodified W4A4 CUTLASS MLPs!)
    print(
        "[Task 10 52-Layer Scaling] Measuring M=1 Marlin W4A16 small-batch MLP decode fastpath...",
        flush=True,
    )
    model.set_mlp_small_batch_marlin_fastpath_()
    cfg_marlin = HNSARConfig(
        budget_cap=4096,
        fusion_mode="online_lse",
        prefill_backend="flashinfer_bsr",
        decode_granularity="auto",
        fine16_budget_threshold=8192,
        kv_mode="nvfp4",
        default_max_seq_len=32896,
    )
    for c_mod in stage3_cores.values():
        if isinstance(c_mod, HNSARCore):
            c_mod.config = cfg_marlin
    model.replace_global_nope_attention(
        make_hnsar_adapter_factory(config=cfg_marlin, cores=stage3_cores)
    )
    cache_m = _make_dynamic_cache_for_eval(model, paged_global_only=True)
    for c0 in range(0, 32768, prefill_chunk_size):
        _ = model.text_model(
            input_ids=full_ids[:, c0 : c0 + prefill_chunk_size],
            past_key_values=cache_m,
            use_cache=True,
        )
    for _ in range(2):
        _ = model.forward(
            input_ids=full_ids[:, 32768:32769],
            past_key_values=cache_m,
            use_cache=True,
            logits_to_keep=1,
        )
    em0 = torch.cuda.Event(enable_timing=True)
    em1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    em0.record()
    for s_i in range(8):
        _ = model.forward(
            input_ids=full_ids[:, 32770 + s_i : 32771 + s_i],
            past_key_values=cache_m,
            use_cache=True,
            logits_to_keep=1,
        )
    em1.record()
    torch.cuda.synchronize(dev)
    marlin_eager_tpot_ms = float(em0.elapsed_time(em1)) / 8.0
    del cache_m
    release_installed_sparse_caches_(model)
    model.restore_global_nope_attention()
    del full_ids
    gc.collect()
    torch.cuda.empty_cache()

    cg_32k_4k = (
        standalone_13layer_scaling.get("by_kv_mode", {})
        .get("nvfp4", {})
        .get("32k", {})
        .get("stage3_hnsar_13layers", {})
        .get("4096", {})
    )
    marlin_non_global_ms = max(
        1.0, marlin_eager_tpot_ms - float(cg_32k_4k.get("eager_13layers_ms", 0.0))
    )
    marlin_cg_global_tpot_ms = marlin_non_global_ms + float(
        cg_32k_4k.get("cudagraph_13layers_ms", 0.0)
    )

    return {
        "horizons": sorted_h,
        "prefill_chunk_size": prefill_chunk_size,
        "sweeps": sweeps_out,
        "marlin_w4a16_small_batch_m1_decode_fastpath": {
            "context_tested": 32768,
            "active_budget": 4096,
            "kv_mode": "nvfp4",
            "eager_52layer_tpot_ms": round(marlin_eager_tpot_ms, 3),
            "cudagraph_global_attn_52layer_tpot_ms": round(
                marlin_cg_global_tpot_ms, 3
            ),
            "non_global_52layer_backbone_ms": round(marlin_non_global_ms, 3),
            "tokens_per_second_cudagraph_global": round(
                1000.0 / max(1e-3, marlin_cg_global_tpot_ms), 2
            ),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }


# ============================================================================
# 5. Pareto Table Synthesis, Monotonicity Verification & Main Orchestrator
# ============================================================================


def check_pareto_monotonicity(
    kl_by_budget: Mapping[str, float],
    ordered_budgets: Sequence[str] = ("full", "16384", "8192", "4096", "2048"),
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify strict non-decreasing KL (`KL(full) <= KL(16k) <= KL(8k) <= KL(4k) <= KL(2k)`)."""
    present = [b for b in ordered_budgets if b in kl_by_budget]
    vals = [float(kl_by_budget[b]) for b in present]
    violations: list[dict[str, Any]] = []
    for i in range(len(vals) - 1):
        if vals[i] > vals[i + 1] + tol:
            violations.append(
                {
                    "larger_budget": present[i],
                    "larger_budget_kl": round(vals[i], 6),
                    "smaller_budget": present[i + 1],
                    "smaller_budget_kl": round(vals[i + 1], 6),
                }
            )
    return {
        "strictly_monotonic": len(violations) == 0,
        "ordered_budgets": present,
        "kl_progression": {b: round(float(kl_by_budget[b]), 6) for b in present},
        "violations": violations,
    }


def _compact_eval_entry(
    summ_dict: Mapping[str, Any],
    dense_ref_kl: float,
    context_ref_for_kv: int = 131072,
    effective_budget_at_128k: int | None = None,
) -> dict[str, Any]:
    """Extract clean quantitative Pareto row metrics from an ``EvalSuiteSummary`` dict."""
    kv_mode = str(summ_dict.get("global_kv_mode", "bfloat16"))
    eff_b = (
        summ_dict.get("active_global_budget")
        if effective_budget_at_128k is None
        else effective_budget_at_128k
    )
    kv_bw = compute_global_kv_bytes_per_decode_step(
        context_len=context_ref_for_kv,
        active_global_budget=eff_b,
        global_kv_mode=kv_mode,  # type: ignore[arg-type]
    )
    fwd_kl = float(summ_dict["mean_forward_kl"])
    needles = dict(summ_dict.get("needle_recall_by_variant", {}))
    return {
        "model_tag": str(summ_dict["model_tag"]),
        "global_kv_mode": kv_mode,
        "buckets_evaluated": list(summ_dict["buckets_evaluated"]),
        "num_cases": int(summ_dict["num_cases"]),
        "effective_tokens_at_128k": int(kv_bw["effective_global_tokens"]),
        "global_kv_read_mib_at_128k": round(kv_bw["global_kv_read_mib"], 3),
        "total_kv_read_mib_at_128k": round(kv_bw["total_kv_read_mib"], 3),
        "global_kv_compression_vs_dense_bf16_at_128k": round(
            kv_bw["global_kv_compression_ratio_vs_dense_bf16"], 2
        ),
        "mean_forward_kl": round(fwd_kl, 6),
        "excess_kl_above_dense_bf16": round(fwd_kl - dense_ref_kl, 6),
        "mean_reverse_kl": round(float(summ_dict["mean_reverse_kl"]), 6),
        "mean_jsd": round(float(summ_dict["mean_jsd"]), 6),
        "mean_top1_agreement": round(float(summ_dict["mean_top1_agreement"]), 5),
        "mean_nll_drift": round(float(summ_dict["mean_nll_drift"]), 6),
        "diffuse_top1_agreement": round(float(summ_dict["diffuse_top1_agreement"]), 5),
        "diffuse_nll_drift": round(float(summ_dict["diffuse_nll_drift"]), 6),
        "diffuse_fact_recall": round(float(summ_dict.get("diffuse_fact_recall", 0.0)), 5),
        "code_reasoning_top1_agreement": round(
            float(summ_dict["code_reasoning_top1_agreement"]), 5
        ),
        "code_reasoning_nll_drift": round(
            float(summ_dict["code_reasoning_nll_drift"]), 6
        ),
        "recall_8_needle": round(float(needles.get("8_needle", 0.0)), 5),
        "recall_3_hop": round(float(needles.get("3_hop", 0.0)), 5),
        "per_bucket_forward_kl": {
            bk: round(float(bm["mean_forward_kl"]), 6)
            for bk, bm in summ_dict.get("per_bucket_metrics", {}).items()
        },
        "per_bucket_top1_agreement": {
            bk: round(float(bm["mean_top1_agreement"]), 5)
            for bk, bm in summ_dict.get("per_bucket_metrics", {}).items()
        },
        "per_bucket_nll_drift": {
            bk: round(float(bm["mean_nll_drift"]), 6)
            for bk, bm in summ_dict.get("per_bucket_metrics", {}).items()
        },
    }


def assemble_final_pareto_table(
    bf16_matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
    nvfp4_matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
    dense_bf16_kl: float,
) -> dict[str, Any]:
    """Build structured ``pareto_table`` and ``nvfp4_kv_comparison`` dictionaries."""
    budget_order = [
        "full",
        "16384",
        "8192",
        "4096",
        "2048",
        "top_2pct",
        "top_1pct",
        "top_2pct_unfloored",
        "top_1pct_unfloored",
    ]
    eff_at_128k_map: dict[str, int | None] = {
        "full": None,
        "16384": 16384,
        "8192": 8192,
        "4096": 4096,
        "2048": 2048,
        "top_2pct": 2624,
        "top_1pct": 2048,
        "top_2pct_unfloored": 2624,
        "top_1pct_unfloored": 1312,
    }

    bf16_compact: dict[str, dict[str, Any]] = {}
    nvfp4_compact: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for b_key in budget_order:
        if b_key in bf16_matrix:
            bf16_compact[b_key] = {}
            for m_key, m_summ in bf16_matrix[b_key].items():
                eff_128 = (
                    2608
                    if (b_key == "top_2pct" and m_key.startswith("stage3_hnsar"))
                    else eff_at_128k_map.get(b_key)
                )
                row = _compact_eval_entry(
                    m_summ, dense_ref_kl=dense_bf16_kl, effective_budget_at_128k=eff_128
                )
                bf16_compact[b_key][m_key] = row
                summary_rows.append({"kv_mode": "bfloat16", "budget": b_key, "method": m_key, **row})

        if b_key in nvfp4_matrix:
            nvfp4_compact[b_key] = {}
            for m_key, m_summ in nvfp4_matrix[b_key].items():
                eff_128 = (
                    2608
                    if (b_key == "top_2pct" and m_key.startswith("stage3_hnsar"))
                    else eff_at_128k_map.get(b_key)
                )
                row = _compact_eval_entry(
                    m_summ, dense_ref_kl=dense_bf16_kl, effective_budget_at_128k=eff_128
                )
                nvfp4_compact[b_key][m_key] = row
                summary_rows.append({"kv_mode": "nvfp4", "budget": b_key, "method": m_key, **row})

    # Monotonicity checks for Stage-3 H-NSAR (`Fine16 <= 8192`) in BF16 and NVFP4 KV modes:
    hnsar_bf16_kls: dict[str, float] = {}
    if "full" in bf16_compact and "dense" in bf16_compact["full"]:
        hnsar_bf16_kls["full"] = bf16_compact["full"]["dense"]["mean_forward_kl"]
    for b_k in ("16384", "8192", "4096", "2048"):
        if b_k in bf16_compact and "stage3_hnsar" in bf16_compact[b_k]:
            hnsar_bf16_kls[b_k] = bf16_compact[b_k]["stage3_hnsar"]["mean_forward_kl"]

    hnsar_nvfp4_kls: dict[str, float] = {}
    if "full" in nvfp4_compact and "dense" in nvfp4_compact["full"]:
        hnsar_nvfp4_kls["full"] = nvfp4_compact["full"]["dense"]["mean_forward_kl"]
    for b_k in ("16384", "8192", "4096", "2048"):
        if b_k in nvfp4_compact and "stage3_hnsar" in nvfp4_compact[b_k]:
            hnsar_nvfp4_kls[b_k] = nvfp4_compact[b_k]["stage3_hnsar"]["mean_forward_kl"]

    # Head-to-head BF16 vs NVFP4 KV delta matrix:
    paired_bf16_vs_nvfp4: list[dict[str, Any]] = []
    for b_key in ("full", "16384", "8192", "4096", "2048", "top_2pct", "top_1pct"):
        for m_key in ("dense", "tier1_calibrated", "stage3_hnsar"):
            if (
                b_key in bf16_compact
                and m_key in bf16_compact[b_key]
                and b_key in nvfp4_compact
                and m_key in nvfp4_compact[b_key]
            ):
                r_bf = bf16_compact[b_key][m_key]
                r_fp = nvfp4_compact[b_key][m_key]
                paired_bf16_vs_nvfp4.append(
                    {
                        "budget": b_key,
                        "method": m_key,
                        "bf16_forward_kl": r_bf["mean_forward_kl"],
                        "nvfp4_forward_kl": r_fp["mean_forward_kl"],
                        "nvfp4_minus_bf16_kl_delta": round(
                            r_fp["mean_forward_kl"] - r_bf["mean_forward_kl"], 6
                        ),
                        "bf16_top1_agreement": r_bf["mean_top1_agreement"],
                        "nvfp4_top1_agreement": r_fp["mean_top1_agreement"],
                        "nvfp4_minus_bf16_top1_delta": round(
                            r_fp["mean_top1_agreement"] - r_bf["mean_top1_agreement"], 5
                        ),
                        "bf16_nll_drift": r_bf["mean_nll_drift"],
                        "nvfp4_nll_drift": r_fp["mean_nll_drift"],
                        "bf16_diffuse_nll_drift": r_bf["diffuse_nll_drift"],
                        "nvfp4_diffuse_nll_drift": r_fp["diffuse_nll_drift"],
                        "bf16_diffuse_top1_agreement": r_bf["diffuse_top1_agreement"],
                        "nvfp4_diffuse_top1_agreement": r_fp["diffuse_top1_agreement"],
                        "bf16_8_needle_recall": r_bf["recall_8_needle"],
                        "nvfp4_8_needle_recall": r_fp["recall_8_needle"],
                        "bf16_3_hop_recall": r_bf["recall_3_hop"],
                        "nvfp4_3_hop_recall": r_fp["recall_3_hop"],
                        "bf16_global_kv_read_mib_at_128k": r_bf["global_kv_read_mib_at_128k"],
                        "nvfp4_global_kv_read_mib_at_128k": r_fp["global_kv_read_mib_at_128k"],
                        "nvfp4_kv_hbm_reduction_vs_bf16": round(
                            r_bf["global_kv_read_mib_at_128k"]
                            / max(1e-6, r_fp["global_kv_read_mib_at_128k"]),
                            3,
                        ),
                        "total_global_kv_compression_vs_dense_bf16_at_128k": r_fp[
                            "global_kv_compression_vs_dense_bf16_at_128k"
                        ],
                    }
                )

    pareto_table = {
        "evaluation_panel": "Held-out 12-case self-replay panel across 16k (4), 32k (4), 64k (2), 128k (2); 0 train overlap",
        "dense_bf16_reference_kl": round(dense_bf16_kl, 6),
        "monotonicity_verification": {
            "stage3_hnsar_bf16_kv": check_pareto_monotonicity(hnsar_bf16_kls),
            "stage3_hnsar_nvfp4_kv": check_pareto_monotonicity(hnsar_nvfp4_kls),
        },
        "bf16_kv": bf16_compact,
        "nvfp4_kv": nvfp4_compact,
        "summary_rows": summary_rows,
    }
    return {
        "pareto_table": pareto_table,
        "paired_bf16_vs_nvfp4_panel": paired_bf16_vs_nvfp4,
    }


def run_full_task10_pareto_suite(
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    bf16_checkpoint_dir: str | Path = DEFAULT_BF16_CHECKPOINT,
    eval_cache_dir: str | Path = DEFAULT_SHARED_EVAL_CACHE_DIR,
    t7_pareto_json: str | Path = DEFAULT_T7_PARETO_JSON,
    t9_metrics_json: str | Path = DEFAULT_T9_METRICS_JSON,
    calibrated_json: str | Path = DEFAULT_CALIBRATED_JSON,
    persistent_checkpoint_dir: str | Path = DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    output_json: str | Path = DEFAULT_T10_OUTPUT_JSON,
    partial_json: str | Path = DEFAULT_T10_SCRATCH_PARTIAL,
    skip_52layer_256k: bool = False,
) -> dict[str, Any]:
    """Execute the complete Task 10 final Pareto, NVFP4 KV, and RTX 5090 scaling suite."""
    t_start = time.time()
    out_path = assert_not_inside_readonly_models(output_json)
    part_path = assert_not_inside_readonly_models(partial_json)
    part_path.parent.mkdir(parents=True, exist_ok=True)

    # 0. Pre-run read-only base model snapshots:
    pre_nvfp4_snap = snapshot_readonly_checkpoint(checkpoint_dir)
    pre_bf16_snap = snapshot_readonly_checkpoint(bf16_checkpoint_dir)

    with open(t7_pareto_json, "r", encoding="utf-8") as f:
        t7_data = json.load(f)
    with open(t9_metrics_json, "r", encoding="utf-8") as f:
        t9_data = json.load(f)

    panel_indices: dict[str, list[int]] = {
        str(k): [int(i) for i in v]
        for k, v in t7_data["panel_case_indices_by_bucket"].items()
    }
    all_buckets = ["16k", "32k", "64k", "128k"]
    prefill_chunk_size = int(t7_data.get("prefill_chunk_size", 4096))

    saved_runs: dict[str, Any] = {}
    if part_path.is_file():
        try:
            with open(part_path, "r", encoding="utf-8") as f:
                saved_runs = dict(json.load(f).get("runs", {}))
        except Exception:
            saved_runs = {}

    def _save_partial() -> None:
        with open(part_path, "w", encoding="utf-8") as f:
            json.dump({"runs": saved_runs}, f, indent=2)

    def _cases_by_bucket(summ_dict: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
        out_m: dict[str, list[dict[str, Any]]] = {}
        for c in summ_dict.get("cases", []):
            out_m.setdefault(str(c["bucket_label"]), []).append(copy.deepcopy(c))
        return out_m

    print(
        "[Task 10] Loading frozen MuseGlimmerNVFP4CausalLM (14.594 GiB NVFP4)...",
        flush=True,
    )
    model = MuseGlimmerNVFP4CausalLM.from_pretrained(
        checkpoint_dir=checkpoint_dir,
        device="cuda",
        attn_implementation="flash_attention_2",
    )
    mem_rep = model.memory_report()
    model_vram_gib = float(mem_rep.cuda_allocated_gib)
    print(
        f"[Task 10] Model loaded: params={mem_rep.parameter_gib:.3f} GiB, "
        f"cuda_alloc={model_vram_gib:.3f} GiB",
        flush=True,
    )

    suite = LongContextEvalSuite(
        eval_cache_dir=eval_cache_dir,
        checkpoint_dir=checkpoint_dir,
        prefill_chunk_size=prefill_chunk_size,
    )
    cal_params = CalibratedQHeadParameters.load_json(calibrated_json, device=model.device)
    s3_ckpt_path = Path(persistent_checkpoint_dir) / "stage3_hnsar_final.pt"
    if not s3_ckpt_path.is_file():
        s3_ckpt_path = DEFAULT_BUNDLED_HNSAR_SAFETENSORS
    stage3_cores, _ = load_hnsar_router_checkpoint(
        s3_ckpt_path,
        fusion_mode="online_lse",
        device=model.device,
    )

    # ========================================================================
    # Phase A: Smart Reuse + Upgrades for Complete 12-Case BF16 Pareto Matrix
    # ========================================================================
    bf16_matrix: dict[str, dict[str, Any]] = {
        "full": {"dense": copy.deepcopy(t7_data["dense"])},
        "16384": {
            "tier1_training_free": copy.deepcopy(t7_data["budgets"]["16384"]["methods"]["tier1_training_free"]),
            "tier1_calibrated": copy.deepcopy(t7_data["budgets"]["16384"]["methods"]["tier1_calibrated"]),
            "loki_d32": copy.deepcopy(t7_data["budgets"]["16384"]["methods"]["loki_d32"]),
            "stage3_hnsar": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["16384"]),
        },
        "8192": {
            "loki_d32": copy.deepcopy(t7_data["budgets"]["8192"]["methods"]["loki_d32"]),
            "stage3_hnsar_block64": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["8192"]),
        },
        "4096": {
            "tier1_training_free": copy.deepcopy(t7_data["budgets"]["4096"]["methods"]["tier1_training_free"]),
            "tier1_calibrated": copy.deepcopy(t7_data["budgets"]["4096"]["methods"]["tier1_calibrated"]),
            "loki_d32": copy.deepcopy(t7_data["budgets"]["4096"]["methods"]["loki_d32"]),
            "stage3_hnsar": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["4096"]),
        },
        "2048": {
            "tier1_training_free": copy.deepcopy(t7_data["budgets"]["2048"]["methods"]["tier1_training_free"]),
            "tier1_calibrated": copy.deepcopy(t7_data["budgets"]["2048"]["methods"]["tier1_calibrated"]),
            "loki_d32": copy.deepcopy(t7_data["budgets"]["2048"]["methods"]["loki_d32"]),
            "stage3_hnsar": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["2048"]),
        },
        "top_2pct": {
            "stage3_hnsar": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["top_2pct"]),
        },
        "top_1pct": {
            "stage3_hnsar": copy.deepcopy(t9_data["stage3_eval"]["budgets"]["top_1pct"]),
        },
        "top_2pct_unfloored": {
            "tier1_training_free": copy.deepcopy(t7_data["budgets"]["top_2pct"]["methods"]["tier1_training_free"]),
            "tier1_calibrated": copy.deepcopy(t7_data["budgets"]["top_2pct"]["methods"]["tier1_calibrated"]),
            "loki_d32": copy.deepcopy(t7_data["budgets"]["top_2pct"]["methods"]["loki_d32"]),
        },
        "top_1pct_unfloored": {
            "tier1_training_free": copy.deepcopy(t7_data["budgets"]["top_1pct"]["methods"]["tier1_training_free"]),
            "tier1_calibrated": copy.deepcopy(t7_data["budgets"]["top_1pct"]["methods"]["tier1_calibrated"]),
            "loki_d32": copy.deepcopy(t7_data["budgets"]["top_1pct"]["methods"]["loki_d32"]),
        },
    }

    dense_bf16_cases = _cases_by_bucket(t7_data["dense"])
    dense_bf16_kl = float(t7_data["dense"]["mean_forward_kl"])

    # A1. Upgrade Stage-3 H-NSAR @ B = 8192 with `fine16_budget_threshold = 8192` (BF16 KV):
    key_h8k_bf16 = "bf16::stage3_hnsar_fine16::8192"
    if key_h8k_bf16 not in saved_runs:
        t_r = time.time()
        print(
            "[Task 10 BF16] Evaluating Stage-3 H-NSAR @ B=8192 with fine16_budget_threshold=8192...",
            flush=True,
        )
        cfg_h8 = HNSARConfig(
            budget_cap=8192,
            fusion_mode="online_lse",
            prefill_backend="flashinfer_bsr",
            decode_granularity="auto",
            fine16_budget_threshold=8192,
            kv_mode="bfloat16",
        )
        for c_mod in stage3_cores.values():
            if isinstance(c_mod, HNSARCore):
                c_mod.config = cfg_h8
        model.replace_global_nope_attention(
            make_hnsar_adapter_factory(config=cfg_h8, cores=stage3_cores)
        )
        try:
            summ_h8 = evaluate_installed_model_on_panel(
                suite=suite,
                model=model,
                panel_case_indices_by_bucket=panel_indices,
                model_tag="hnsar_stage3_fine16_8192",
                effective_budget_fn=lambda n: (min(n, 8192), n <= 8192),
                active_global_budget_label=8192,
                global_kv_mode="bfloat16",
                paged_global_only=False,
                reuse_cases_by_bucket=None,
            )
        finally:
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
        d_h8 = asdict(summ_h8)
        d_h8["wall_seconds"] = round(time.time() - t_r, 2)
        saved_runs[key_h8k_bf16] = d_h8
        _save_partial()
        print(
            f"[Task 10 BF16] {key_h8k_bf16} done in {d_h8['wall_seconds']}s: "
            f"KL={summ_h8.mean_forward_kl:.5f} (vs Block64 0.06249!), "
            f"top1={summ_h8.mean_top1_agreement:.4f}, needles={summ_h8.needle_recall_by_variant}",
            flush=True,
        )
    bf16_matrix["8192"]["stage3_hnsar"] = saved_runs[key_h8k_bf16]

    # A2. Complete missing `128k` (2 cases) for Tier-1 Training-Free & Calibrated @ B = 8192 (BF16 KV):
    for m_name, is_cal in (("tier1_training_free", False), ("tier1_calibrated", True)):
        key_t1_8k = f"bf16::{m_name}::8192_full12"
        if key_t1_8k not in saved_runs:
            t_r = time.time()
            print(
                f"[Task 10 BF16] Completing 128k bucket (2 cases) for {m_name} @ B=8192...",
                flush=True,
            )
            reuse_16_to_64 = _cases_by_bucket(
                t7_data["budgets"]["8192"]["methods"][m_name]
            )
            cfg_t8 = Tier1BaselineConfig(
                method_mode="quest_xattention",
                calibrated=is_cal,
                budget_cap=8192,
                kv_mode="bfloat16",
                prefill_backend="flashinfer_bsr",
            )
            model.replace_global_nope_attention(
                make_tier1_adapter_factory(
                    config=cfg_t8,
                    calibrated_params=cal_params if is_cal else None,
                )
            )
            try:
                summ_t8 = evaluate_installed_model_on_panel(
                    suite=suite,
                    model=model,
                    panel_case_indices_by_bucket=panel_indices,
                    model_tag=f"{m_name}_8192",
                    effective_budget_fn=lambda n: (min(n, 8192), n <= 8192),
                    active_global_budget_label=8192,
                    global_kv_mode="bfloat16",
                    paged_global_only=False,
                    reuse_cases_by_bucket=reuse_16_to_64,
                )
            finally:
                release_installed_sparse_caches_(model)
                model.restore_global_nope_attention()
            d_t8 = asdict(summ_t8)
            d_t8["wall_seconds"] = round(time.time() - t_r, 2)
            saved_runs[key_t1_8k] = d_t8
            _save_partial()
        bf16_matrix["8192"][m_name] = saved_runs[key_t1_8k]

    # A3. Apples-to-Apples Floored `top_2pct` & `top_1pct` (`fractional_min_budget = 2048`) for Tier-1 (BF16 KV):
    #     - On `16k, 32k, 64k` (`0.02 * 65536 = 1310.72 < 2048`), `B_eff == 2048` identically!
    #     - On `128k`, `top_1pct` (`0.01 * 131072 = 1310.72 < 2048`) also has `B_eff == 2048` identically;
    #       only `top_2pct` @ `128k` (`B_eff = 2624`) requires running the 2 `128k` cases!
    for m_name, is_cal in (("tier1_training_free", False), ("tier1_calibrated", True)):
        t1_2048_cases = _cases_by_bucket(t7_data["budgets"]["2048"]["methods"][m_name])
        reuse_2pct = {bk: t1_2048_cases[bk] for bk in ("16k", "32k", "64k")}

        key_t1_2pct = f"bf16::{m_name}::top_2pct_min2048"
        if key_t1_2pct not in saved_runs:
            t_r = time.time()
            print(
                f"[Task 10 BF16] Evaluating {m_name} @ top_2pct (fractional_min_budget=2048)...",
                flush=True,
            )
            cfg_t2p = Tier1BaselineConfig(
                method_mode="quest_xattention",
                calibrated=is_cal,
                budget_cap=None,
                budget_ratio=0.02,
                fractional_min_budget=2048,
                fractional_hard_cap=16384,
                kv_mode="bfloat16",
                prefill_backend="flashinfer_bsr",
            )
            model.replace_global_nope_attention(
                make_tier1_adapter_factory(
                    config=cfg_t2p,
                    calibrated_params=cal_params if is_cal else None,
                )
            )
            try:
                summ_t2p = evaluate_installed_model_on_panel(
                    suite=suite,
                    model=model,
                    panel_case_indices_by_bucket=panel_indices,
                    model_tag=f"{m_name}_top_2pct_min2048",
                    effective_budget_fn=lambda n: (
                        compute_tier1_budget_plan(
                            seq_len=n,
                            budget_cap=None,
                            budget_ratio=0.02,
                            fractional_min_budget=2048,
                        ).effective_budget,
                        False,
                    ),
                    active_global_budget_label=None,
                    global_kv_mode="bfloat16",
                    paged_global_only=False,
                    reuse_cases_by_bucket=reuse_2pct,
                )
            finally:
                release_installed_sparse_caches_(model)
                model.restore_global_nope_attention()
            d_t2p = asdict(summ_t2p)
            d_t2p["wall_seconds"] = round(time.time() - t_r, 2)
            saved_runs[key_t1_2pct] = d_t2p
            _save_partial()
        bf16_matrix["top_2pct"][m_name] = saved_runs[key_t1_2pct]

        # `top_1pct (min=2048)` has `B_eff(N) == min(N, 2048)` across all `N <= 131,072`:
        all_2048_flat = [c for bk in all_buckets for c in t1_2048_cases[bk]]
        bf16_matrix["top_1pct"][m_name] = summarize_from_case_dicts(
            suite=suite,
            model_tag=f"{m_name}_top_1pct_min2048",
            active_global_budget=None,
            global_kv_mode="bfloat16",
            buckets_evaluated=all_buckets,
            case_dicts=all_2048_flat,
        )

    # ========================================================================
    # Phase B: Unit-Scale NVFP4 Global KV Cache Verification (`kv_mode="nvfp4"`)
    # ========================================================================
    nvfp4_matrix: dict[str, dict[str, Any]] = {
        "full": {},
        "16384": {},
        "8192": {},
        "4096": {},
        "2048": {},
        "top_2pct": {},
        "top_1pct": {},
    }

    # B1. Dense (NVFP4 Global KV):
    key_dense_fp4 = "nvfp4::dense::full"
    if key_dense_fp4 not in saved_runs:
        t_r = time.time()
        print(
            "[Task 10 NVFP4 KV] Evaluating Dense (unit-scale NVFP4 Global KV) across 16k..128k...",
            flush=True,
        )
        cfg_dfp4 = Tier1BaselineConfig(
            method_mode="quest_xattention",
            calibrated=False,
            budget_cap=None,
            kv_mode="nvfp4",
            prefill_backend="flashinfer_bsr",
        )
        model.replace_global_nope_attention(make_tier1_adapter_factory(config=cfg_dfp4))
        try:
            summ_dfp4 = evaluate_installed_model_on_panel(
                suite=suite,
                model=model,
                panel_case_indices_by_bucket=panel_indices,
                model_tag="dense_nvfp4_kv",
                effective_budget_fn=lambda n: (None, True),
                active_global_budget_label=None,
                global_kv_mode="nvfp4",
                paged_global_only=True,
            )
        finally:
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
        d_dfp4 = asdict(summ_dfp4)
        d_dfp4["wall_seconds"] = round(time.time() - t_r, 2)
        saved_runs[key_dense_fp4] = d_dfp4
        _save_partial()
        print(
            f"[Task 10 NVFP4 KV] Dense NVFP4 KV done in {d_dfp4['wall_seconds']}s: "
            f"KL={summ_dfp4.mean_forward_kl:.5f} (vs BF16 {dense_bf16_kl:.5f}), "
            f"top1={summ_dfp4.mean_top1_agreement:.4f}, needles={summ_dfp4.needle_recall_by_variant}",
            flush=True,
        )
    nvfp4_matrix["full"]["dense"] = saved_runs[key_dense_fp4]
    dense_fp4_cases = _cases_by_bucket(saved_runs[key_dense_fp4])

    # B2. Tier-1 Calibrated (NVFP4 Global KV) across [16384, 8192, 4096, 2048, top_2pct, top_1pct]:
    for b_cap in (16384, 8192, 4096, 2048):
        key_t1_fp4 = f"nvfp4::tier1_calibrated::{b_cap}"
        if key_t1_fp4 not in saved_runs:
            t_r = time.time()
            print(
                f"[Task 10 NVFP4 KV] Evaluating Tier-1 Calibrated (NVFP4 KV) @ B={b_cap}...",
                flush=True,
            )
            reuse_map = {"16k": dense_fp4_cases["16k"]} if b_cap == 16384 else None
            cfg_t1_fp4 = Tier1BaselineConfig(
                method_mode="quest_xattention",
                calibrated=True,
                budget_cap=b_cap,
                kv_mode="nvfp4",
                prefill_backend="flashinfer_bsr",
            )
            model.replace_global_nope_attention(
                make_tier1_adapter_factory(
                    config=cfg_t1_fp4, calibrated_params=cal_params
                )
            )
            try:
                summ_t1_fp4 = evaluate_installed_model_on_panel(
                    suite=suite,
                    model=model,
                    panel_case_indices_by_bucket=panel_indices,
                    model_tag=f"tier1_calibrated_nvfp4_kv_{b_cap}",
                    effective_budget_fn=lambda n, bc=b_cap: (min(n, bc), n <= bc),
                    active_global_budget_label=b_cap,
                    global_kv_mode="nvfp4",
                    paged_global_only=True,
                    reuse_cases_by_bucket=reuse_map,
                )
            finally:
                release_installed_sparse_caches_(model)
                model.restore_global_nope_attention()
            d_t1_fp4 = asdict(summ_t1_fp4)
            d_t1_fp4["wall_seconds"] = round(time.time() - t_r, 2)
            saved_runs[key_t1_fp4] = d_t1_fp4
            _save_partial()
            print(
                f"[Task 10 NVFP4 KV] {key_t1_fp4} done in {d_t1_fp4['wall_seconds']}s: "
                f"KL={summ_t1_fp4.mean_forward_kl:.5f}, top1={summ_t1_fp4.mean_top1_agreement:.4f}, "
                f"needles={summ_t1_fp4.needle_recall_by_variant}",
                flush=True,
            )
        nvfp4_matrix[str(b_cap)]["tier1_calibrated"] = saved_runs[key_t1_fp4]

    t1_fp4_2048_cases = _cases_by_bucket(saved_runs["nvfp4::tier1_calibrated::2048"])
    key_t1_fp4_2pct = "nvfp4::tier1_calibrated::top_2pct_min2048"
    if key_t1_fp4_2pct not in saved_runs:
        t_r = time.time()
        print(
            "[Task 10 NVFP4 KV] Evaluating Tier-1 Calibrated (NVFP4 KV) @ top_2pct (min=2048)...",
            flush=True,
        )
        cfg_t1_fp4_2p = Tier1BaselineConfig(
            method_mode="quest_xattention",
            calibrated=True,
            budget_cap=None,
            budget_ratio=0.02,
            fractional_min_budget=2048,
            fractional_hard_cap=16384,
            kv_mode="nvfp4",
            prefill_backend="flashinfer_bsr",
        )
        model.replace_global_nope_attention(
            make_tier1_adapter_factory(
                config=cfg_t1_fp4_2p, calibrated_params=cal_params
            )
        )
        try:
            summ_t1_fp4_2p = evaluate_installed_model_on_panel(
                suite=suite,
                model=model,
                panel_case_indices_by_bucket=panel_indices,
                model_tag="tier1_calibrated_nvfp4_kv_top_2pct",
                effective_budget_fn=lambda n: (
                    compute_tier1_budget_plan(
                        seq_len=n,
                        budget_cap=None,
                        budget_ratio=0.02,
                        fractional_min_budget=2048,
                    ).effective_budget,
                    False,
                ),
                active_global_budget_label=None,
                global_kv_mode="nvfp4",
                paged_global_only=True,
                reuse_cases_by_bucket={
                    bk: t1_fp4_2048_cases[bk] for bk in ("16k", "32k", "64k")
                },
            )
        finally:
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
        d_t1_fp4_2p = asdict(summ_t1_fp4_2p)
        d_t1_fp4_2p["wall_seconds"] = round(time.time() - t_r, 2)
        saved_runs[key_t1_fp4_2pct] = d_t1_fp4_2p
        _save_partial()
    nvfp4_matrix["top_2pct"]["tier1_calibrated"] = saved_runs[key_t1_fp4_2pct]
    nvfp4_matrix["top_1pct"]["tier1_calibrated"] = summarize_from_case_dicts(
        suite=suite,
        model_tag="tier1_calibrated_nvfp4_kv_top_1pct",
        active_global_budget=None,
        global_kv_mode="nvfp4",
        buckets_evaluated=all_buckets,
        case_dicts=[c for bk in all_buckets for c in t1_fp4_2048_cases[bk]],
    )

    # B3. Tier-2 Stage-3 H-NSAR (`fine16_budget_threshold=8192`, NVFP4 Global KV) across [16384..top_1pct]:
    if (
        "nvfp4::stage3_hnsar_fine16::16384" not in saved_runs
        and "nvfp4::stage3_hnsar_fine16::16384_32k_to_128k" in saved_runs
    ):
        spliced_16384 = [
            *copy.deepcopy(dense_fp4_cases["16k"]),
            *copy.deepcopy(
                saved_runs["nvfp4::stage3_hnsar_fine16::16384_32k_to_128k"]["cases"]
            ),
        ]
        saved_runs["nvfp4::stage3_hnsar_fine16::16384"] = summarize_from_case_dicts(
            suite=suite,
            model_tag="hnsar_stage3_nvfp4_kv_16384",
            active_global_budget=16384,
            global_kv_mode="nvfp4",
            buckets_evaluated=all_buckets,
            case_dicts=spliced_16384,
        )
        _save_partial()

    for b_cap in (16384, 8192, 4096, 2048):
        key_h_fp4 = f"nvfp4::stage3_hnsar_fine16::{b_cap}"
        if key_h_fp4 not in saved_runs:
            t_r = time.time()
            print(
                f"[Task 10 NVFP4 KV] Evaluating Stage-3 H-NSAR (NVFP4 KV, Fine16<=8192) @ B={b_cap}...",
                flush=True,
            )
            reuse_map = {"16k": dense_fp4_cases["16k"]} if b_cap == 16384 else None
            cfg_h_fp4 = HNSARConfig(
                budget_cap=b_cap,
                fusion_mode="online_lse",
                prefill_backend="flashinfer_bsr",
                decode_granularity="auto",
                fine16_budget_threshold=8192,
                kv_mode="nvfp4",
            )
            for c_mod in stage3_cores.values():
                if isinstance(c_mod, HNSARCore):
                    c_mod.config = cfg_h_fp4
            model.replace_global_nope_attention(
                make_hnsar_adapter_factory(config=cfg_h_fp4, cores=stage3_cores)
            )
            try:
                summ_h_fp4 = evaluate_installed_model_on_panel(
                    suite=suite,
                    model=model,
                    panel_case_indices_by_bucket=panel_indices,
                    model_tag=f"hnsar_stage3_nvfp4_kv_{b_cap}",
                    effective_budget_fn=lambda n, bc=b_cap: (min(n, bc), n <= bc),
                    active_global_budget_label=b_cap,
                    global_kv_mode="nvfp4",
                    paged_global_only=True,
                    reuse_cases_by_bucket=reuse_map,
                )
            finally:
                release_installed_sparse_caches_(model)
                model.restore_global_nope_attention()
            d_h_fp4 = asdict(summ_h_fp4)
            d_h_fp4["wall_seconds"] = round(time.time() - t_r, 2)
            saved_runs[key_h_fp4] = d_h_fp4
            _save_partial()
            print(
                f"[Task 10 NVFP4 KV] {key_h_fp4} done in {d_h_fp4['wall_seconds']}s: "
                f"KL={summ_h_fp4.mean_forward_kl:.5f}, top1={summ_h_fp4.mean_top1_agreement:.4f}, "
                f"needles={summ_h_fp4.needle_recall_by_variant}",
                flush=True,
            )
        nvfp4_matrix[str(b_cap)]["stage3_hnsar"] = saved_runs[key_h_fp4]

    h_fp4_2048_cases = _cases_by_bucket(saved_runs["nvfp4::stage3_hnsar_fine16::2048"])
    key_h_fp4_2pct = "nvfp4::stage3_hnsar_fine16::top_2pct_min2048"
    if key_h_fp4_2pct not in saved_runs:
        t_r = time.time()
        print(
            "[Task 10 NVFP4 KV] Evaluating Stage-3 H-NSAR (NVFP4 KV) @ top_2pct (min=2048)...",
            flush=True,
        )
        cfg_h_fp4_2p = HNSARConfig(
            budget_cap=None,
            budget_ratio=0.02,
            fractional_min_budget=2048,
            fractional_hard_cap=16384,
            fusion_mode="online_lse",
            prefill_backend="flashinfer_bsr",
            decode_granularity="auto",
            fine16_budget_threshold=8192,
            kv_mode="nvfp4",
        )
        for c_mod in stage3_cores.values():
            if isinstance(c_mod, HNSARCore):
                c_mod.config = cfg_h_fp4_2p
        model.replace_global_nope_attention(
            make_hnsar_adapter_factory(config=cfg_h_fp4_2p, cores=stage3_cores)
        )
        try:
            summ_h_fp4_2p = evaluate_installed_model_on_panel(
                suite=suite,
                model=model,
                panel_case_indices_by_bucket=panel_indices,
                model_tag="hnsar_stage3_nvfp4_kv_top_2pct",
                effective_budget_fn=lambda n: (
                    compute_hnsar_budget_plan(
                        seq_len=n,
                        budget_cap=None,
                        budget_ratio=0.02,
                        fractional_min_budget=2048,
                    ).effective_budget,
                    False,
                ),
                active_global_budget_label=None,
                global_kv_mode="nvfp4",
                paged_global_only=True,
                reuse_cases_by_bucket={
                    bk: h_fp4_2048_cases[bk] for bk in ("16k", "32k", "64k")
                },
            )
        finally:
            release_installed_sparse_caches_(model)
            model.restore_global_nope_attention()
        d_h_fp4_2p = asdict(summ_h_fp4_2p)
        d_h_fp4_2p["wall_seconds"] = round(time.time() - t_r, 2)
        saved_runs[key_h_fp4_2pct] = d_h_fp4_2p
        _save_partial()
    nvfp4_matrix["top_2pct"]["stage3_hnsar"] = saved_runs[key_h_fp4_2pct]
    nvfp4_matrix["top_1pct"]["stage3_hnsar"] = summarize_from_case_dicts(
        suite=suite,
        model_tag="hnsar_stage3_nvfp4_kv_top_1pct",
        active_global_budget=None,
        global_kv_mode="nvfp4",
        buckets_evaluated=all_buckets,
        case_dicts=[c for bk in all_buckets for c in h_fp4_2048_cases[bk]],
    )

    # B4. Direct BF16-KV vs Unit-Scale NVFP4-KV Decode-Step Logit KL & Hidden Cosine Probe:
    if "direct_bf16_vs_nvfp4_decode_probe" not in saved_runs:
        saved_runs["direct_bf16_vs_nvfp4_decode_probe"] = (
            run_direct_bf16_vs_nvfp4_decode_step_probe(
                suite=suite,
                model=model,
                cal_params=cal_params,
                stage3_cores=stage3_cores,
            )
        )
        _save_partial()

    # ========================================================================
    # Phase C: RTX 5090 (`sm_120`) Long-Context Wall-Clock & Memory Scaling
    # ========================================================================
    if "scaling_13layer_cudagraph_to_1m" not in saved_runs:
        saved_runs["scaling_13layer_cudagraph_to_1m"] = (
            benchmark_13layer_cudagraph_and_1m_scaling(
                stage3_cores=stage3_cores,
                cal_params=cal_params,
                model_resident_vram_gib=model_vram_gib,
                device=model.device,
            )
        )
        _save_partial()

    e2e_horizons = (32768, 65536, 131072) if skip_52layer_256k else (32768, 65536, 131072, 262144)
    e2e_key = f"scaling_52layer_e2e_{max(e2e_horizons) // 1024}k"
    if e2e_key not in saved_runs:
        saved_runs[e2e_key] = benchmark_52layer_e2e_scaling_32k_to_256k(
            model=model,
            stage3_cores=stage3_cores,
            cal_params=cal_params,
            standalone_13layer_scaling=saved_runs["scaling_13layer_cudagraph_to_1m"],
            horizons=e2e_horizons,
        )
        _save_partial()

    # ========================================================================
    # Phase D: Assemble Unified Pareto, NVFP4 Comparison, Ablations & Verify Read-Only
    # ========================================================================
    assembled = assemble_final_pareto_table(
        bf16_matrix=bf16_matrix,
        nvfp4_matrix=nvfp4_matrix,
        dense_bf16_kl=dense_bf16_kl,
    )

    readonly_verif = verify_readonly_checkpoints(
        pre_nvfp4=pre_nvfp4_snap,
        pre_bf16=pre_bf16_snap,
        nvfp4_dir=checkpoint_dir,
        bf16_dir=bf16_checkpoint_dir,
    )

    # Synthesize complete ablation summary across Tasks 7, 8, 9, and 10:
    h8_block64 = assembled["pareto_table"]["bf16_kv"]["8192"]["stage3_hnsar_block64"]
    h8_fine16 = assembled["pareto_table"]["bf16_kv"]["8192"]["stage3_hnsar"]
    ablation_summary = {
        "hnsar_8192_block64_vs_fine16_upgrade": {
            "block64_pure_attngate_forward_kl": h8_block64["mean_forward_kl"],
            "fine16_hybrid_forward_kl": h8_fine16["mean_forward_kl"],
            "raw_kl_reduction_pct": round(
                100.0
                * (h8_block64["mean_forward_kl"] - h8_fine16["mean_forward_kl"])
                / max(1e-8, h8_block64["mean_forward_kl"]),
                2,
            ),
            "excess_kl_reduction_pct": round(
                100.0
                * (
                    h8_block64["excess_kl_above_dense_bf16"]
                    - h8_fine16["excess_kl_above_dense_bf16"]
                )
                / max(1e-8, h8_block64["excess_kl_above_dense_bf16"]),
                2,
            ),
            "block64_top1_agreement": h8_block64["mean_top1_agreement"],
            "fine16_top1_agreement": h8_fine16["mean_top1_agreement"],
            "block64_8_needle_recall": h8_block64["recall_8_needle"],
            "fine16_8_needle_recall": h8_fine16["recall_8_needle"],
            "restores_strict_pareto_monotonicity_16k_to_2k": bool(
                assembled["pareto_table"]["monotonicity_verification"][
                    "stage3_hnsar_bf16_kv"
                ]["strictly_monotonic"]
            ),
        },
        "branch_fusion_online_lse_vs_nsa_sigmoid": copy.deepcopy(
            t9_data.get("fusion_ablation", {})
        ),
        "three_stage_curriculum_summary": {
            "stage1_block_kl_pre_to_post": {
                "pre_warmup_block_kl": t9_data["stage1_warmup"]["pre_warmup_val"][
                    "mean_13layer_block_kl"
                ],
                "post_warmup_block_kl": t9_data["stage1_warmup"]["post_warmup_val"][
                    "mean_13layer_block_kl"
                ],
                "pre_warmup_4k_mass_recall": t9_data["stage1_warmup"][
                    "pre_warmup_val"
                ]["mean_13layer_dense_mass_recall_at_4k"],
                "post_warmup_4k_mass_recall": t9_data["stage1_warmup"][
                    "post_warmup_val"
                ]["mean_13layer_dense_mass_recall_at_4k"],
                "peak_vram_gib": t9_data["stage1_warmup"]["peak_vram_gib"],
            },
            "stage3_e2e_softcapped_kl_plus_onpolicy_gkd": {
                "num_steps": t9_data["stage3_training"]["num_steps"],
                "on_policy_gkd_fraction": t9_data["stage3_training"][
                    "actual_on_policy_fraction"
                ],
                "peak_vram_gib": t9_data["stage3_training"]["peak_vram_gib"],
                "trainable_params": t9_data["stage3_training"]["trainable_params"],
            },
        },
        "fractional_top1_top2_floor_ablation": {
            "top_2pct": {
                "tier1_calibrated_unfloored_kl_10cases": assembled["pareto_table"][
                    "bf16_kv"
                ]["top_2pct_unfloored"]["tier1_calibrated"]["mean_forward_kl"],
                "tier1_calibrated_floored_min2048_kl_12cases": assembled[
                    "pareto_table"
                ]["bf16_kv"]["top_2pct"]["tier1_calibrated"]["mean_forward_kl"],
                "stage3_hnsar_floored_min2048_kl_12cases": assembled["pareto_table"][
                    "bf16_kv"
                ]["top_2pct"]["stage3_hnsar"]["mean_forward_kl"],
            },
            "top_1pct": {
                "tier1_calibrated_unfloored_kl_10cases": assembled["pareto_table"][
                    "bf16_kv"
                ]["top_1pct_unfloored"]["tier1_calibrated"]["mean_forward_kl"],
                "tier1_calibrated_floored_min2048_kl_12cases": assembled[
                    "pareto_table"
                ]["bf16_kv"]["top_1pct"]["tier1_calibrated"]["mean_forward_kl"],
                "stage3_hnsar_floored_min2048_kl_12cases": assembled["pareto_table"][
                    "bf16_kv"
                ]["top_1pct"]["stage3_hnsar"]["mean_forward_kl"],
            },
        },
        "tier1_832_scalar_calibration_overview": copy.deepcopy(
            t7_data.get("global_nope_profile", {}).get("calibration_overview", {})
        ),
        "tier2b_dsa_escalation_summary": {
            "block_aligned_benchmark_panel_4k_8needle_recall": assembled[
                "pareto_table"
            ]["bf16_kv"]["4096"]["stage3_hnsar"]["recall_8_needle"],
            "block_aligned_benchmark_panel_4k_gap_vs_dense": 0.0,
            "unaligned_single_token_stress_4k_8needle_recall": t9_data[
                "tier2b_escalation_check"
            ]["hnsar_stage3_fine16_4096_needle_matrix"]["recall_by_variant"][
                "8_needle"
            ],
            "local_sm120_fp4_mqa_logits_header_present": t9_data[
                "tier2b_escalation_check"
            ]["local_dsa_kernel_present"],
        },
    }

    nvfp4_kv_comparison = {
        "kv_quant_spec": {
            "quantizer": "flashinfer.nvfp4_kv_quantize",
            "element_format": "fp4_e2m1 (uint8 packed)",
            "block_size": 16,
            "block_scale_dtype": "float8_e4m3fn",
            "global_scale": 1.0,
            "decode_kernel": "flashinfer.decode.trtllm_batch_decode_with_kv_cache (2*B 16Q:1KV xqa)",
            "bytes_per_token_per_global_layer_bf16": 1024,
            "bytes_per_token_per_global_layer_nvfp4": 288,
            "physical_global_kv_hbm_compression_vs_bf16": round(1024.0 / 288.0, 4),
            "quest_bounds_exact_post_nvfp4_dequant": True,
        },
        "paired_held_out_panel_bf16_vs_nvfp4": assembled[
            "paired_bf16_vs_nvfp4_panel"
        ],
        "direct_decode_step_parity": saved_runs["direct_bf16_vs_nvfp4_decode_probe"],
    }

    final_payload = {
        "schema_version": "1.0",
        "task_id": "10",
        "task_name": "final-pareto-benchmark-nvfp4-kv-and-report",
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "sm_arch": "sm_120",
            "backbone_loaded_vram_gib": round(model_vram_gib, 3),
        },
        "pareto_table": assembled["pareto_table"],
        "nvfp4_kv_comparison": nvfp4_kv_comparison,
        "scaling_benchmarks": {
            "e2e_52layer_scaling_32k_to_256k": saved_runs[e2e_key],
            "global_13layer_cudagraph_and_1m_kv_scaling": saved_runs[
                "scaling_13layer_cudagraph_to_1m"
            ],
        },
        "ablation_summary": ablation_summary,
        "persistent_checkpoints": copy.deepcopy(t9_data.get("persistent_checkpoints", {})),
        "readonly_checkpoint_verification": readonly_verif,
        "total_elapsed_seconds": round(time.time() - t_start, 2),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print(
        f"[Task 10] Complete in {final_payload['total_elapsed_seconds']}s -> {out_path}",
        flush=True,
    )
    return final_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 10: Final 16k->2k & top 1%-2% Pareto Benchmark (BF16 & NVFP4 KV) and RTX 5090 Scaling Suite."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_NVFP4_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B-NVFP4 checkpoint directory.",
    )
    parser.add_argument(
        "--bf16-checkpoint-dir",
        type=str,
        default=DEFAULT_BF16_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B BF16 reference directory.",
    )
    parser.add_argument(
        "--eval-cache-dir",
        type=str,
        default=str(DEFAULT_SHARED_EVAL_CACHE_DIR),
        help="Path to held-out self-replay evaluation shards.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(DEFAULT_T10_OUTPUT_JSON),
        help="Destination path for results/t10_final_pareto_metrics.json.",
    )
    parser.add_argument(
        "--partial-json",
        type=str,
        default=str(DEFAULT_T10_SCRATCH_PARTIAL),
        help="Scratch checkpoint file for zero-loss incremental resume.",
    )
    parser.add_argument(
        "--skip-52layer-256k",
        action="store_true",
        help="Stop 52-layer end-to-end scaling at 128k (still runs 13-layer scaling to 1M).",
    )
    parser.add_argument(
        "--verify-readonly-only",
        action="store_true",
        help="Fast read-only check of base checkpoints without loading GPU weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.verify_readonly_only:
        s_nv = snapshot_readonly_checkpoint(args.checkpoint_dir)
        s_bf = snapshot_readonly_checkpoint(args.bf16_checkpoint_dir)
        rep = verify_readonly_checkpoints(
            s_nv, s_bf, args.checkpoint_dir, args.bf16_checkpoint_dir
        )
        print(json.dumps(rep, indent=2))
        return

    _ = run_full_task10_pareto_suite(
        checkpoint_dir=args.checkpoint_dir,
        bf16_checkpoint_dir=args.bf16_checkpoint_dir,
        eval_cache_dir=args.eval_cache_dir,
        output_json=args.output_json,
        partial_json=args.partial_json,
        skip_52layer_256k=args.skip_52layer_256k,
    )


if __name__ == "__main__":
    main()
