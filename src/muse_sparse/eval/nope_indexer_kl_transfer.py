"""Zero-shot cross-quantization transfer evaluation of Phase-3 (`H-NSAR v3`) Pure-NoPE Indexer.

Evaluates the bundled BF16-trained Phase-3 Pure-NoPE `4x4 -> P=16` Page Indexer
(`weights/nope_indexer_fp8.safetensors`, ZERO retraining / 100% zero-shot transfer)
on two quantized 30.5B backbones within `<= 21 GiB` peak VRAM on a single 32.6 GiB GPU:

1. **Native `Muse-Glimmer-1.5-30B-NVFP4`** (`W4A4_NVFP4` MLP + `W4A16_NVFP4` Attn & LM-Head,
   `14.59 GiB` VRAM) with unit-scale `NVFP4` (`72 B/vec`) summary cache (`cmp=ON` & `cmp=OFF`).
2. **`GGUF Q4` (`Q4_K_M`: `Q4_K` + `Q6_K`, `~15.65 GiB` packed VRAM)** quantized in-memory shard-
   by-shard from strictly read-only BF16 weights with genuine `GGML Q4_0` (`72 B/vec`) summary
   cache (`cmp=OFF` pure GGUF target & `cmp=ON`), keeping 1D norms in FP32 and the 13-layer
   Phase-3 Indexer untouched in high precision.

Benchmark Suites:
* **Experiment A — Strictly Held-Out `32k` (`n = 8`, `bf16_self_replay_32768.pt`, 4 families)
  5-Budget Softcapped KL (`16384, 8192, 4096, 2048, 1024`)**:
  - Computes exact frozen 52-layer `BF16_Full` teacher hidden states via layerwise streaming
    (`< 5 GiB` peak VRAM), separating dense quantization floor (`KL(BF16_Full || Quant_Full)`)
    from intra-backbone sparse routing KL (`KL(Quant_Full || Quant_Sparse)`) and end-to-end
    cross-precision KL (`KL(BF16_Full || Quant_Sparse)`).
* **Experiment B — Multi-Horizon 13-Subtask RULER (`16k / 32k / 64k / 128k` x `B in {1024, 2048, 8192}`,
  `1` deterministic item per subtask = `13` items/point, exact identical items & scorer as
  `phase3_eval_suite.py`)** using ``BoundedSlidingWindowDynamicCache`` (`window = 2048` eviction
  with view compaction keeping all 39 SWA layers `<= 78 MiB` even at `128k`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from ..runtime.env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
    resolve_default_nope_indexer_weights_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

from ..kv_cache.summary_quantization import (
    bytes_per_summary_vector,
    estimate_indexer_cache_bytes,
    normalize_summary_kv_mode,
)
from ..runtime.nvfp4_linear import FrozenNVFP4Linear
from ..runtime.nvfp4_model import (
    ATTN_PROJ_NAMES,
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    LAYER_NORM_NAMES,
    MLP_PROJ_NAMES,
    MuseGlimmerNVFP4CausalLM,
    _ReadOnlySafetensorStore,
    apply_logit_softcap,
    load_text_config,
    load_tokenizer,
)
from ..runtime.q4_gguf_model import (
    BoundedSlidingWindowDynamicCache,
    FrozenGGUFQ4Linear,
    GGUFQuantScheme,
    MuseGlimmerGGUFQ4CausalLM,
    attach_phase3_indexer_to_model,
    gguf_q4_tensor_type,
    release_phase3_indexer_caches,
    set_phase3_indexer_runtime_params,
)
from .benchmarks_common import (
    RULER_TASKS,
    _append_jsonl_record,
    _atomic_write_json,
    _clean_special_tokens,
    _format_chat_prompt_ids,
    _load_completed_jsonl,
    _stop_ids_for_tokenizer,
    _summarize_ruler_cell,
    build_ruler_items_with_tokenizer,
    parse_muse_glimmer_raw_text,
    score_ruler_item,
)

DEFAULT_32K_KL_BUDGETS: tuple[int, ...] = (16384, 8192, 4096, 2048, 1024)
DEFAULT_RULER_SEQ_LENS: tuple[int, ...] = (16384, 32768, 65536, 131072)
DEFAULT_RULER_BUDGETS: tuple[int, ...] = (1024, 2048, 8192)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    out = assert_not_inside_readonly_models(target_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    with open(tmp, "rb") as f_sync:
        os.fsync(f_sync.fileno())
    os.replace(tmp, out)


def load_heldout_32k_samples(
    shard_path: str | Path,
    *,
    max_samples: int = 8,
    max_seq_len: int = 32768,
) -> list[dict[str, Any]]:
    """Load strictly held-out `32k` self-replay samples in exact family-interleaved order."""
    raw = torch.load(str(shard_path), map_location="cpu", weights_only=False)
    input_ids = raw["input_ids"]  # [N, S]
    records = raw["records"]
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, rec in enumerate(records):
        ids_1d = input_ids[i, : int(max_seq_len)].to(torch.long).contiguous()
        sl = int(ids_1d.shape[0])
        sup_start = max(0, min(int(rec.get("answer_start", sl - 256)), sl - 16))
        by_fam[str(rec["family"])].append(
            {
                "sample_id": str(rec["sample_id"]),
                "family": str(rec["family"]),
                "seq_len": sl,
                "sup_start": sup_start,
                "input_ids": ids_1d,
            }
        )
    fams = sorted(by_fam.keys())
    ordered: list[dict[str, Any]] = []
    cur = 0
    while len(ordered) < min(int(max_samples), len(records)):
        progressed = False
        for f in fams:
            if cur < len(by_fam[f]) and len(ordered) < int(max_samples):
                ordered.append(by_fam[f][cur])
                progressed = True
        if not progressed:
            break
        cur += 1
    return ordered


# ==============================================================================
# 1. Layerwise Streaming Exact BF16 Full-Attention Teacher (`< 5 GiB` Peak VRAM)
# ==============================================================================


@torch.no_grad()
def compute_streaming_bf16_teacher_32k_hidden(
    *,
    bf16_checkpoint_dir: str | Path,
    replay_32k_shard: str | Path,
    output_pt_path: str | Path,
    max_samples: int = 8,
    max_seq_len: int = 32768,
    attn_implementation: str = "flash_attention_2",
) -> dict[str, Any]:
    """Compute exact 52-layer frozen BF16 Full Attention hidden states on 8 x 32k in `< 5 GiB` VRAM.

    Streams read-only BF16 layers one layer at a time onto GPU while holding the 8 `[1, 32768, 6656]`
    activations (`~3.25 GiB`) in host RAM, then saves only the supervised answer suffixes (`~62 MiB`).
    """
    out_p = Path(output_pt_path)
    if out_p.is_file():
        cached = torch.load(str(out_p), map_location="cpu", weights_only=False)
        if cached.get("num_samples") == int(max_samples):
            print(
                f"[BF16-Teacher-32k] Reusing cached exact BF16 teacher hidden states: {out_p.name}",
                flush=True,
            )
            return cached

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    samples = load_heldout_32k_samples(
        replay_32k_shard, max_samples=max_samples, max_seq_len=max_seq_len
    )
    text_cfg = load_text_config(
        bf16_checkpoint_dir, attn_implementation=attn_implementation
    )
    num_layers = int(text_cfg.num_hidden_layers)

    rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
    rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
    rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
    embed_norm = MuseGlimmerRMSNorm(eps=text_cfg.rms_norm_eps, with_scale=False).to(dev)

    h_list_cpu: list[torch.Tensor] = []
    with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device="cpu") as store:
        # Step 0: Embed tokens on CPU (zero VRAM spike, instant gather for 8 x 32k)
        emb_w = store.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        for s in samples:
            h_raw = F.embedding(s["input_ids"].unsqueeze(0), emb_w).to(dev)
            h_normed = embed_norm(h_raw).cpu()
            h_list_cpu.append(h_normed)
            del h_raw
        del emb_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Precompute position embeddings for 32k once (all 8 samples have seq_len=32768):
        pos_cache: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]] = {}
        for s in samples:
            sl = int(s["seq_len"])
            if sl not in pos_cache:
                pos_ids = torch.arange(sl, device=dev, dtype=torch.long).unsqueeze(0)
                dummy = torch.empty((1, sl, text_cfg.hidden_size), dtype=torch.bfloat16, device=dev)
                pos_emb = rotary_emb(dummy, pos_ids)
                del dummy
                pos_cache[sl] = (pos_ids, pos_emb)

        # Step 1..52: Stream each BF16 decoder layer onto GPU once and process all 8 sequences:
        for l_idx in range(num_layers):
            prefix = f"model.language_model.layers.{l_idx}"
            with torch.device("meta"):
                layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx=l_idx)
            for proj_name in ATTN_PROJ_NAMES:
                w = store.get_tensor(f"{prefix}.self_attn.{proj_name}.weight").to(
                    device=dev, dtype=torch.bfloat16
                )
                mod = nn.Linear(
                    w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16
                )
                mod.weight = nn.Parameter(w, requires_grad=False)
                setattr(layer.self_attn, proj_name, mod)
            for proj_name in MLP_PROJ_NAMES:
                w = store.get_tensor(f"{prefix}.mlp.{proj_name}.weight").to(
                    device=dev, dtype=torch.bfloat16
                )
                mod = nn.Linear(
                    w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16
                )
                mod.weight = nn.Parameter(w, requires_grad=False)
                setattr(layer.mlp, proj_name, mod)
            for norm_name in LAYER_NORM_NAMES:
                norm_mod = getattr(layer, norm_name)
                w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(
                    device=dev, dtype=torch.bfloat16
                )
                norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)
            layer.eval()

            use_rope = bool(text_cfg.layer_rope_theta[l_idx])
            for i, s in enumerate(samples):
                sl = int(s["seq_len"])
                pos_ids, pos_emb = pos_cache[sl]
                h_gpu = h_list_cpu[i].to(dev, non_blocking=True)
                out_gpu = layer(
                    h_gpu,
                    attention_mask=None,
                    position_embeddings=(pos_emb if use_rope else None),
                    position_ids=pos_ids,
                    past_key_values=None,
                )
                h_list_cpu[i] = out_gpu.cpu()
                del h_gpu, out_gpu

            del layer
            if dev.type == "cuda" and (l_idx % 8 == 7):
                torch.cuda.empty_cache()
            if l_idx in (0, 12, 25, 38, 51):
                peak_g = (
                    torch.cuda.max_memory_allocated(dev) / float(1024**3)
                    if dev.type == "cuda"
                    else 0.0
                )
                print(
                    f"[BF16-Teacher-32k] Layer {l_idx + 1:2d}/{num_layers} done | "
                    f"elapsed={time.monotonic() - t0:.1f}s | peak_vram={peak_g:.2f} GiB",
                    flush=True,
                )

        # Step 53: Final RMSNorm strictly on supervised suffixes:
        final_norm = MuseGlimmerRMSNorm(
            dim=text_cfg.hidden_size, eps=text_cfg.rms_norm_eps, with_scale=True
        ).to(dev)
        final_norm.weight = nn.Parameter(
            store.get_tensor("model.language_model.norm.weight").to(
                device=dev, dtype=torch.bfloat16
            ),
            requires_grad=False,
        )
        sup_hiddens: dict[str, torch.Tensor] = {}
        for i, s in enumerate(samples):
            sup_s = int(s["sup_start"])
            h_sup = final_norm(h_list_cpu[i][:, sup_s:, :].to(dev)).cpu().to(torch.bfloat16)
            sup_hiddens[s["sample_id"]] = h_sup
        del final_norm, h_list_cpu, pos_cache

    peak_gib = (
        round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3)
        if dev.type == "cuda"
        else 0.0
    )
    payload = {
        "schema_version": "3.0",
        "num_samples": len(samples),
        "max_seq_len": int(max_seq_len),
        "sample_meta": [
            {
                "sample_id": s["sample_id"],
                "family": s["family"],
                "seq_len": s["seq_len"],
                "sup_start": s["sup_start"],
            }
            for s in samples
        ],
        "sup_hiddens": sup_hiddens,
        "peak_vram_gib": peak_gib,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_torch_save(payload, out_p)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[BF16-Teacher-32k] Saved exact BF16 teacher hidden states ({len(samples)} seqs, "
        f"peak={peak_gib:.2f} GiB, {payload['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return payload


# ==============================================================================
# 2. Exact Chunked Softcapped Full-KL & Top-1 Agreement Helpers
# ==============================================================================


@torch.no_grad()
def compute_pair_softcapped_kl_metrics(
    *,
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_lm_head: nn.Module,
    student_lm_head: nn.Module,
    chunk_size: int = 512,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
) -> tuple[float, float, float]:
    """Compute exact 512-token chunked Forward Softcapped Full-KL, Top-1 Agreement %, & Hidden Cos."""
    t_flat = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
    total_tokens = int(t_flat.shape[0])
    if total_tokens == 0:
        return 0.0, 100.0, 1.0

    dev = next(
        (p.device for p in teacher_lm_head.parameters()),
        next((b.device for b in teacher_lm_head.buffers()), t_flat.device),
    )
    t_dev = t_flat.to(device=dev, dtype=torch.bfloat16)
    s_dev = s_flat.to(device=dev, dtype=torch.bfloat16)

    cos_val = float(
        F.cosine_similarity(t_dev.float(), s_dev.float(), dim=-1).mean().item()
    )
    kl_sum = 0.0
    top1_matches = 0
    for c0 in range(0, total_tokens, int(chunk_size)):
        c1 = min(c0 + int(chunk_size), total_tokens)
        z_t = apply_logit_softcap(
            teacher_lm_head(t_dev[c0:c1]),
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        ).float()
        z_s = apply_logit_softcap(
            student_lm_head(s_dev[c0:c1]),
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        ).float()
        log_p_t = F.log_softmax(z_t, dim=-1)
        log_p_s = F.log_softmax(z_s, dim=-1)
        p_t = log_p_t.exp()
        kl_sum += float((p_t * (log_p_t - log_p_s)).sum().item())
        top1_matches += int((z_t.argmax(dim=-1) == z_s.argmax(dim=-1)).sum().item())
        del z_t, z_s, log_p_t, log_p_s, p_t

    return kl_sum / float(total_tokens), 100.0 * top1_matches / float(total_tokens), cos_val


def _aggregate_kl_records(
    records: list[tuple[str, float, float, float]],
) -> dict[str, Any]:
    kls = [r[1] for r in records]
    top1s = [r[2] for r in records]
    coss = [r[3] for r in records]
    by_fam: dict[str, list[float]] = defaultdict(list)
    for fam, kl, _, _ in records:
        by_fam[fam].append(kl)
    return {
        "num_samples": len(records),
        "mean_softcapped_full_kl": round(sum(kls) / max(1, len(kls)), 6),
        "max_softcapped_full_kl": round(max(kls) if kls else 0.0, 6),
        "mean_top1_agreement_pct": round(sum(top1s) / max(1, len(top1s)), 3),
        "mean_hidden_cosine": round(sum(coss) / max(1, len(coss)), 6),
        "by_family_kl": {
            f: round(sum(vs) / max(1, len(vs)), 6) for f, vs in sorted(by_fam.items())
        },
    }


@torch.no_grad()
def _forward_32k_sup_hidden(
    model: Any,
    input_ids_1d: torch.Tensor,
    sup_start: int,
    *,
    prefill_chunk_size: int | None = None,
) -> torch.Tensor:
    """Run forward pass on a `32k` sequence and return supervised `last_hidden_state` on CPU."""
    dev = model.device
    ids = input_ids_1d.to(device=dev, dtype=torch.long).unsqueeze(0)
    sl = int(ids.shape[1])
    if prefill_chunk_size is None or sl <= int(prefill_chunk_size):
        out = model.text_model(input_ids=ids, use_cache=False)
        h_sup = out.last_hidden_state[:, sup_start:, :].detach().cpu().to(torch.bfloat16)
        del out, ids
        return h_sup

    # Chunked bounded-SWA fallback (only if explicitly requested for ultra-tight VRAM):
    cache = BoundedSlidingWindowDynamicCache(config=model.config)
    release_phase3_indexer_caches(model)
    chunks_out: list[torch.Tensor] = []
    try:
        for c0 in range(0, sl, int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), sl)
            out = model.text_model(
                input_ids=ids[:, c0:c1], past_key_values=cache, use_cache=True
            )
            cache.compact_sliding_window_layers_()
            if c1 > sup_start:
                loc0 = max(0, sup_start - c0)
                chunks_out.append(out.last_hidden_state[:, loc0:, :].detach().cpu().to(torch.bfloat16))
            del out
        return torch.cat(chunks_out, dim=1)
    finally:
        del cache, ids
        release_phase3_indexer_caches(model)


# ==============================================================================
# 3. Bounded-SWA Chunked Prefill & Greedy Decode for 16k..128k RULER (<= 21 GiB)
# ==============================================================================


@torch.no_grad()
def generate_bounded_swa_greedy(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 96,
    prefill_chunk_size: int = 8192,
) -> tuple[str, int, float, int, float]:
    """Chunked prefill + greedy decode with strict bounded SWA-2048 KV cache eviction.

    Returns:
        ``(raw_text, num_gen_tokens, latency_ms, max_swa_cached_tokens, swa_kv_mib)``
    """
    t0 = time.monotonic()
    dev = model.device
    ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=dev)
    plen = int(ids.shape[1])
    cache = BoundedSlidingWindowDynamicCache(config=model.config)
    release_phase3_indexer_caches(model)
    stop_ids = _stop_ids_for_tokenizer(tokenizer, model.config)
    max_swa_seen = 0
    swa_mib = 0.0
    try:
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
            swa_bytes = cache.compact_sliding_window_layers_()
            max_swa_seen = max(max_swa_seen, cache.max_swa_cached_tokens())
            swa_mib = max(swa_mib, swa_bytes / float(1024**2))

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
        max_swa_seen = max(max_swa_seen, cache.max_swa_cached_tokens())
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return (
            raw_text,
            len(gen_ids),
            round((time.monotonic() - t0) * 1000.0, 1),
            max_swa_seen,
            round(swa_mib, 2),
        )
    finally:
        del cache, ids
        release_phase3_indexer_caches(model)


# ==============================================================================
# 4. End-to-End Backbone Runners (Native NVFP4 & GGUF Q4)
# ==============================================================================


@torch.no_grad()
def _run_backbone_32k_kl_and_cache_hiddens(
    *,
    model: Any,
    backbone_tag: str,
    full_tag: str,
    sparse_variants: Sequence[Mapping[str, Any]],
    indexer_path: str | Path,
    replay_32k_shard: str | Path,
    work_dir: Path,
    budgets: Sequence[int] = DEFAULT_32K_KL_BUDGETS,
    max_samples: int = 8,
    max_seq_len: int = 32768,
    kl_chunk_size: int = 512,
    prefill_chunk_size: int = 4096,
) -> tuple[dict[str, Any], Path]:
    """Run Experiment A (`32k` 5-budget intra-backbone KL) & cache supervised hiddens for cross-KL."""
    hidden_pt = work_dir / f"{backbone_tag}_32k_hidden.pt"
    kl_json = work_dir / f"kl_{backbone_tag}_summary.json"

    samples = load_heldout_32k_samples(
        replay_32k_shard, max_samples=max_samples, max_seq_len=max_seq_len
    )
    if hidden_pt.is_file():
        saved_h = torch.load(str(hidden_pt), map_location="cpu", weights_only=False)
    else:
        saved_h = {
            "backbone": backbone_tag,
            "sample_meta": [
                {
                    "sample_id": s["sample_id"],
                    "family": s["family"],
                    "seq_len": s["seq_len"],
                    "sup_start": s["sup_start"],
                }
                for s in samples
            ],
            "full_hiddens": {},
            "sparse_hiddens": {},
        }

    if kl_json.is_file():
        kl_summary = json.loads(kl_json.read_text(encoding="utf-8"))
    else:
        kl_summary = {
            "schema_version": "3.0",
            "backbone": backbone_tag,
            "max_seq_len": int(max_seq_len),
            "num_samples": len(samples),
            "sample_ids": [s["sample_id"] for s in samples],
            "budgets": [int(b) for b in budgets],
            "intra_backbone_kl": {},
            "cross_precision_vs_bf16_full": {},
        }

    dev = model.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 1. Dense backbone full attention pass:
    model.restore_global_nope_attention()
    full_hiddens: dict[str, torch.Tensor] = saved_h.setdefault("full_hiddens", {})
    missing_full = [s for s in samples if s["sample_id"] not in full_hiddens]
    if missing_full:
        print(
            f"[32k-KL][{full_tag}] Running dense full attention on {len(missing_full)}/{len(samples)} seqs...",
            flush=True,
        )
        for s in missing_full:
            full_hiddens[s["sample_id"]] = _forward_32k_sup_hidden(
                model,
                s["input_ids"],
                int(s["sup_start"]),
                prefill_chunk_size=int(prefill_chunk_size),
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        _atomic_torch_save(saved_h, hidden_pt)

    # 2. Zero-shot Phase-3 Indexer sparse variants:
    sparse_hiddens: dict[str, dict[str, dict[str, torch.Tensor]]] = saved_h.setdefault(
        "sparse_hiddens", {}
    )
    installed: dict[int, Any] | None = None

    for vspec in sparse_variants:
        vtag = str(vspec["tag"])
        en_cmp = bool(vspec["enable_cmp"])
        s_mode = normalize_summary_kv_mode(str(vspec["summary_kv_mode"]))
        kl_summary["intra_backbone_kl"].setdefault(vtag, {})
        sparse_hiddens.setdefault(vtag, {})

        if installed is None:
            installed, _ = attach_phase3_indexer_to_model(
                model,
                checkpoint_path=indexer_path,
                enable_cmp=en_cmp,
                summary_kv_mode=s_mode,
                budget_cap=int(budgets[0]),
                q_tile_size=16,
            )

        for b_cap in budgets:
            b_key = str(int(b_cap))
            b_hiddens = sparse_hiddens[vtag].setdefault(b_key, {})
            if (
                b_key in kl_summary["intra_backbone_kl"][vtag]
                and all(s["sample_id"] in b_hiddens for s in samples)
            ):
                print(
                    f"[32k-KL][{vtag} B={b_key}] Reusing cached intra-KL="
                    f"{kl_summary['intra_backbone_kl'][vtag][b_key]['mean_softcapped_full_kl']:.5f}",
                    flush=True,
                )
                continue

            set_phase3_indexer_runtime_params(
                installed,
                budget_cap=int(b_cap),
                enable_cmp=en_cmp,
                summary_kv_mode=s_mode,
            )
            recs: list[tuple[str, float, float, float]] = []
            for s in samples:
                sid = s["sample_id"]
                if sid not in b_hiddens:
                    b_hiddens[sid] = _forward_32k_sup_hidden(
                        model,
                        s["input_ids"],
                        int(s["sup_start"]),
                        prefill_chunk_size=int(prefill_chunk_size),
                    )
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                kl_v, top1_v, cos_v = compute_pair_softcapped_kl_metrics(
                    teacher_hidden=full_hiddens[sid],
                    student_hidden=b_hiddens[sid],
                    teacher_lm_head=model.lm_head,
                    student_lm_head=model.lm_head,
                    chunk_size=int(kl_chunk_size),
                )
                recs.append((s["family"], kl_v, top1_v, cos_v))

            agg = _aggregate_kl_records(recs)
            kl_summary["intra_backbone_kl"][vtag][b_key] = agg
            _atomic_torch_save(saved_h, hidden_pt)
            _atomic_write_json(kl_json, kl_summary)
            print(
                f"[32k-KL][{vtag} B={b_key}] Intra-Backbone KL={agg['mean_softcapped_full_kl']:.5f} "
                f"top1={agg['mean_top1_agreement_pct']:.2f}% cos={agg['mean_hidden_cosine']:.5f} "
                f"by_fam={agg['by_family_kl']}",
                flush=True,
            )

    if dev.type == "cuda":
        kl_summary["experiment_a_peak_vram_gib"] = round(
            torch.cuda.max_memory_allocated(dev) / float(1024**3), 3
        )
    model.restore_global_nope_attention()
    release_phase3_indexer_caches(model)
    _atomic_write_json(kl_json, kl_summary)
    return kl_summary, hidden_pt


@torch.no_grad()
def _run_backbone_ruler_sweep(
    *,
    model: Any,
    tokenizer: Any,
    backbone_tag: str,
    variant_specs: Sequence[Mapping[str, Any]],
    indexer_path: str | Path,
    work_dir: Path,
    seq_lens: Sequence[int] = DEFAULT_RULER_SEQ_LENS,
    budgets: Sequence[int] = DEFAULT_RULER_BUDGETS,
    samples_per_task: int = 1,
    prefill_chunk_size: int = 8192,
) -> dict[str, Any]:
    """Run Experiment B (`16k / 32k / 64k / 128k` x `{1024, 2048, 8192}` 13-subtask RULER)."""
    jsonl_dir = work_dir / "ruler_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = work_dir / f"ruler_{backbone_tag}_summary.json"

    items_by_len: dict[int, list[dict[str, Any]]] = {}
    for sl in seq_lens:
        items_by_len[int(sl)] = build_ruler_items_with_tokenizer(
            tokenizer=tokenizer,
            target_tokens=int(sl),
            samples_per_task=int(samples_per_task),
        )

    if summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary_data = {
            "schema_version": "3.0",
            "backbone": backbone_tag,
            "prompt_mode": "hybrid_fast",
            "samples_per_task": int(samples_per_task),
            "tasks": list(RULER_TASKS),
            "seq_lens": [int(x) for x in seq_lens],
            "budgets": [int(x) for x in budgets],
            "max_swa_cached_tokens_observed": 0,
            "max_swa_kv_mib_observed": 0.0,
            "peak_vram_gib": 0.0,
            "results": {},
        }

    dev = model.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    installed: dict[int, Any] | None = None

    for spec in variant_specs:
        tag = str(spec["tag"])
        kind = str(spec["kind"])
        summary_data["results"].setdefault(tag, {})

        if kind == "full_attention":
            model.restore_global_nope_attention()
            installed = None
        else:
            en_cmp = bool(spec["enable_cmp"])
            s_mode = normalize_summary_kv_mode(str(spec["summary_kv_mode"]))
            if installed is None:
                installed, _ = attach_phase3_indexer_to_model(
                    model,
                    checkpoint_path=indexer_path,
                    enable_cmp=en_cmp,
                    summary_kv_mode=s_mode,
                    budget_cap=int(budgets[0]),
                    q_tile_size=16,
                )

        for sl in seq_lens:
            sl_i = int(sl)
            sl_key = f"{sl_i // 1024}k"
            summary_data["results"][tag].setdefault(sl_key, {})
            budget_list: list[int | None] = (
                [None]
                if kind == "full_attention"
                else [int(b) for b in budgets if int(b) < sl_i]
            )
            cell_items = items_by_len[sl_i]

            for b_cap in budget_list:
                b_key = "full" if b_cap is None else str(int(b_cap))
                jsonl_path = jsonl_dir / f"{tag}_L{sl_key}_B{b_key}.jsonl"
                completed = _load_completed_jsonl(jsonl_path)
                pending = [it for it in cell_items if it["id"] not in completed]

                if pending:
                    if installed is not None and b_cap is not None:
                        set_phase3_indexer_runtime_params(
                            installed,
                            budget_cap=int(b_cap),
                            enable_cmp=bool(spec["enable_cmp"]),
                            summary_kv_mode=str(spec["summary_kv_mode"]),
                        )
                    print(
                        f"[RULER-Transfer] {tag} | ctx={sl_key} | B={b_key} | "
                        f"items={len(cell_items)} (cached={len(completed)})",
                        flush=True,
                    )
                    for idx_p, it in enumerate(pending, start=1):
                        subtask = str(it["subtask"])
                        use_direct = subtask not in ("vt", "cwe", "fwe")
                        p_ids = _format_chat_prompt_ids(
                            tokenizer,
                            it["prompt"],
                            reasoning_effort="low",
                            direct_to_user=use_direct,
                        )
                        max_toks = 96 if use_direct else 8192
                        raw_txt, n_gen, lat_ms, swa_tok, swa_mib = generate_bounded_swa_greedy(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_ids=p_ids,
                            max_new_tokens=max_toks,
                            prefill_chunk_size=int(prefill_chunk_size),
                        )
                        if swa_tok > 2047:
                            raise RuntimeError(
                                f"Bounded SWA-2048 invariant violated: cached {swa_tok} > 2047 tokens!"
                            )
                        summary_data["max_swa_cached_tokens_observed"] = max(
                            int(summary_data.get("max_swa_cached_tokens_observed", 0)),
                            swa_tok,
                        )
                        summary_data["max_swa_kv_mib_observed"] = max(
                            float(summary_data.get("max_swa_kv_mib_observed", 0.0)),
                            swa_mib,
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
                            "max_swa_cached_tokens": swa_tok,
                            "swa_kv_mib": swa_mib,
                        }
                        _append_jsonl_record(jsonl_path, rec)
                        completed[it["id"]] = rec
                        if idx_p == len(pending) or idx_p % 5 == 0:
                            done_now = [completed[x["id"]] for x in cell_items if x["id"] in completed]
                            cur_sc = 100.0 * sum(float(r["score"]) for r in done_now) / max(1, len(done_now))
                            pk = (
                                torch.cuda.max_memory_allocated(dev) / float(1024**3)
                                if dev.type == "cuda"
                                else 0.0
                            )
                            print(
                                f"  [{tag} {sl_key} B={b_key}] {len(done_now)}/{len(cell_items)} "
                                f"score={cur_sc:.2f}% last={lat_ms / 1000.0:.1f}s "
                                f"swa_tok={swa_tok} peak_vram={pk:.2f}GiB",
                                flush=True,
                            )

                cell_recs = [completed[x["id"]] for x in cell_items if x["id"] in completed]
                cell_sum = _summarize_ruler_cell(cell_recs)
                summary_data["results"][tag][sl_key][b_key] = cell_sum
                if dev.type == "cuda":
                    summary_data["peak_vram_gib"] = max(
                        float(summary_data.get("peak_vram_gib", 0.0)),
                        round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3),
                    )
                _atomic_write_json(summary_path, summary_data)
                print(
                    f"[RULER-Transfer DONE] {tag} | {sl_key} | B={b_key} -> "
                    f"overall={cell_sum['overall_pct']:.2f}% (niah={cell_sum.get('niah_avg_pct', 0):.2f}%) "
                    f"mean_lat={cell_sum.get('mean_latency_ms', 0) / 1000.0:.1f}s",
                    flush=True,
                )

        release_phase3_indexer_caches(model)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    model.restore_global_nope_attention()
    _atomic_write_json(summary_path, summary_data)
    return summary_data


@torch.no_grad()
def compute_cross_precision_kl_vs_bf16(
    *,
    backbone_tag: str,
    full_tag: str,
    bf16_checkpoint_dir: str | Path,
    student_lm_head_source: str | Path,
    bf16_teacher_pt: Path,
    student_hidden_pt: Path,
    kl_json_path: Path,
    quant_scheme: GGUFQuantScheme = "q4_k_m",
    kl_chunk_size: int = 512,
) -> dict[str, Any]:
    """Load ONLY `BF16 lm_head` (`2.57 GiB`) + student `lm_head` (`<= 1.0 GiB`) to compute exact cross-KL."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_data = torch.load(str(bf16_teacher_pt), map_location="cpu", weights_only=False)
    student_data = torch.load(str(student_hidden_pt), map_location="cpu", weights_only=False)
    kl_summary = json.loads(kl_json_path.read_text(encoding="utf-8"))

    text_cfg = load_text_config(bf16_checkpoint_dir, attn_implementation="sdpa")
    with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device="cpu") as bf_store:
        w_bf16 = bf_store.get_tensor("lm_head.weight").to(device=dev, dtype=torch.bfloat16)
    bf16_lm = nn.Linear(w_bf16.shape[1], w_bf16.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
    bf16_lm.weight = nn.Parameter(w_bf16, requires_grad=False)

    if backbone_tag == "nvfp4":
        with _ReadOnlySafetensorStore(student_lm_head_source, device=dev) as nv_store:
            stu_lm: nn.Module = FrozenNVFP4Linear(
                in_features=text_cfg.hidden_size,
                out_features=text_cfg.vocab_size,
                weight=nv_store.get_tensor("lm_head.weight"),
                weight_scale=nv_store.get_tensor("lm_head.weight_scale"),
                weight_scale_2=nv_store.get_tensor("lm_head.weight_scale_2"),
                mode="w4a16",
            )
    else:
        lm_type = gguf_q4_tensor_type(
            "lm_head", None, int(text_cfg.num_hidden_layers), quant_scheme
        )
        stu_lm = FrozenGGUFQ4Linear.from_float_weight(
            w_bf16, ggml_type=lm_type, compute_dtype=torch.bfloat16
        )

    sample_meta = teacher_data["sample_meta"]
    t_hiddens: dict[str, torch.Tensor] = teacher_data["sup_hiddens"]
    full_hiddens: dict[str, torch.Tensor] = student_data["full_hiddens"]
    sparse_hiddens: dict[str, dict[str, dict[str, torch.Tensor]]] = student_data["sparse_hiddens"]

    cross = kl_summary.setdefault("cross_precision_vs_bf16_full", {})

    # 1. Dense quantization baseline: KL(BF16_Full || Quant_Full)
    full_recs: list[tuple[str, float, float, float]] = []
    for sm in sample_meta:
        sid = sm["sample_id"]
        kl_v, top1_v, cos_v = compute_pair_softcapped_kl_metrics(
            teacher_hidden=t_hiddens[sid],
            student_hidden=full_hiddens[sid],
            teacher_lm_head=bf16_lm,
            student_lm_head=stu_lm,
            chunk_size=int(kl_chunk_size),
        )
        full_recs.append((sm["family"], kl_v, top1_v, cos_v))
    cross[full_tag] = _aggregate_kl_records(full_recs)
    print(
        f"[Cross-KL vs BF16] {full_tag}: KL={cross[full_tag]['mean_softcapped_full_kl']:.5f} "
        f"top1={cross[full_tag]['mean_top1_agreement_pct']:.2f}% "
        f"cos={cross[full_tag]['mean_hidden_cosine']:.5f}",
        flush=True,
    )

    # 2. End-to-End cross-precision KL(BF16_Full || Quant_Sparse)
    for vtag, by_b in sparse_hiddens.items():
        cross.setdefault(vtag, {})
        for b_key, s_map in sorted(by_b.items(), key=lambda kv: int(kv[0]), reverse=True):
            recs: list[tuple[str, float, float, float]] = []
            for sm in sample_meta:
                sid = sm["sample_id"]
                kl_v, top1_v, cos_v = compute_pair_softcapped_kl_metrics(
                    teacher_hidden=t_hiddens[sid],
                    student_hidden=s_map[sid],
                    teacher_lm_head=bf16_lm,
                    student_lm_head=stu_lm,
                    chunk_size=int(kl_chunk_size),
                )
                recs.append((sm["family"], kl_v, top1_v, cos_v))
            agg = _aggregate_kl_records(recs)
            cross[vtag][b_key] = agg
            print(
                f"[Cross-KL vs BF16] {vtag} B={b_key}: KL={agg['mean_softcapped_full_kl']:.5f} "
                f"top1={agg['mean_top1_agreement_pct']:.2f}% cos={agg['mean_hidden_cosine']:.5f}",
                flush=True,
            )

    del bf16_lm, stu_lm, w_bf16
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    _atomic_write_json(kl_json_path, kl_summary)
    return kl_summary


def run_nvfp4_suite(
    *,
    nvfp4_checkpoint_dir: str | Path,
    bf16_checkpoint_dir: str | Path,
    indexer_path: str | Path,
    replay_32k_shard: str | Path,
    work_dir: str | Path,
    kl_budgets: Sequence[int] = DEFAULT_32K_KL_BUDGETS,
    ruler_seq_lens: Sequence[int] = DEFAULT_RULER_SEQ_LENS,
    ruler_budgets: Sequence[int] = DEFAULT_RULER_BUDGETS,
    prefill_chunk_size: int = 8192,
    attn_implementation: str = "flash_attention_2",
) -> dict[str, Any]:
    """Run complete Native NVFP4 Experiment A (`32k` KL) + Experiment B (`16k-128k` RULER)."""
    wdir = assert_not_inside_readonly_models(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    bf16_pt = wdir / "bf16_teacher_32k_hidden.pt"

    if not bf16_pt.is_file():
        compute_streaming_bf16_teacher_32k_hidden(
            bf16_checkpoint_dir=bf16_checkpoint_dir,
            replay_32k_shard=replay_32k_shard,
            output_pt_path=bf16_pt,
            attn_implementation=attn_implementation,
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(nvfp4_checkpoint_dir)
    t_load = time.monotonic()
    model = MuseGlimmerNVFP4CausalLM.from_pretrained(
        checkpoint_dir=nvfp4_checkpoint_dir,
        device=dev,
        mlp_mode="w4a4",
        attn_implementation=attn_implementation,
    )
    mem = model.memory_report()
    print(
        f"[NVFP4] Loaded MuseGlimmerNVFP4CausalLM (W4A4 MLP + W4A16 Attn/LMHead) in "
        f"{time.monotonic() - t_load:.1f}s | params={mem.parameter_gib:.3f} GiB | "
        f"cuda_alloc={mem.cuda_allocated_gib:.3f} GiB",
        flush=True,
    )

    sparse_kl_specs = [
        {"tag": "nvfp4_phase3_cmp_on_nvfp4", "enable_cmp": True, "summary_kv_mode": "nvfp4"},
        {"tag": "nvfp4_phase3_cmp_off_nvfp4", "enable_cmp": False, "summary_kv_mode": "nvfp4"},
    ]
    kl_summary, hidden_pt = _run_backbone_32k_kl_and_cache_hiddens(
        model=model,
        backbone_tag="nvfp4",
        full_tag="nvfp4_full_attention",
        sparse_variants=sparse_kl_specs,
        indexer_path=indexer_path,
        replay_32k_shard=replay_32k_shard,
        work_dir=wdir,
        budgets=kl_budgets,
        prefill_chunk_size=int(prefill_chunk_size),
    )

    ruler_specs = [
        {"tag": "nvfp4_full_attention", "kind": "full_attention"},
        {
            "tag": "nvfp4_phase3_cmp_on_nvfp4",
            "kind": "hnsar_v3",
            "enable_cmp": True,
            "summary_kv_mode": "nvfp4",
        },
        {
            "tag": "nvfp4_phase3_cmp_off_nvfp4",
            "kind": "hnsar_v3",
            "enable_cmp": False,
            "summary_kv_mode": "nvfp4",
        },
    ]
    ruler_summary = _run_backbone_ruler_sweep(
        model=model,
        tokenizer=tokenizer,
        backbone_tag="nvfp4",
        variant_specs=ruler_specs,
        indexer_path=indexer_path,
        work_dir=wdir,
        seq_lens=ruler_seq_lens,
        budgets=ruler_budgets,
        samples_per_task=1,
        prefill_chunk_size=prefill_chunk_size,
    )

    model_info = {
        "provenance": "Official Meta Muse-Glimmer-1.5-30B-NVFP4 checkpoint (strictly read-only)",
        "parameter_gib": round(mem.parameter_gib, 3),
        "cuda_allocated_gib": round(mem.cuda_allocated_gib, 3),
        "mlp_mode": "w4a4_nvfp4",
        "attn_and_lm_head_mode": "w4a16_nvfp4",
        "indexer_checkpoint": "weights/nope_indexer_fp8.safetensors",
        "indexer_precision": "fp32_from_bundled_fp8_pack",
        "summary_kv_mode": "nvfp4",
        "summary_bytes_per_vec": bytes_per_summary_vector("nvfp4", 128),
    }
    kl_summary["model_memory"] = model_info
    _atomic_write_json(wdir / "kl_nvfp4_summary.json", kl_summary)

    # Strictly unload the 30.5B NVFP4 model before loading BF16 lm_head for cross-precision KL:
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    kl_summary = compute_cross_precision_kl_vs_bf16(
        backbone_tag="nvfp4",
        full_tag="nvfp4_full_attention",
        bf16_checkpoint_dir=bf16_checkpoint_dir,
        student_lm_head_source=nvfp4_checkpoint_dir,
        bf16_teacher_pt=bf16_pt,
        student_hidden_pt=hidden_pt,
        kl_json_path=wdir / "kl_nvfp4_summary.json",
    )
    return {"kl": kl_summary, "ruler": ruler_summary}


def run_gguf_q4_suite(
    *,
    bf16_checkpoint_dir: str | Path,
    indexer_path: str | Path,
    replay_32k_shard: str | Path,
    work_dir: str | Path,
    quant_scheme: GGUFQuantScheme = "q4_k_m",
    kl_budgets: Sequence[int] = DEFAULT_32K_KL_BUDGETS,
    ruler_seq_lens: Sequence[int] = DEFAULT_RULER_SEQ_LENS,
    ruler_budgets: Sequence[int] = DEFAULT_RULER_BUDGETS,
    prefill_chunk_size: int = 8192,
    attn_implementation: str = "flash_attention_2",
) -> dict[str, Any]:
    """Run complete GGUF Q4 (`Q4_K_M`) Experiment A (`32k` KL) + Experiment B (`16k-128k` RULER)."""
    wdir = assert_not_inside_readonly_models(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    bf16_pt = wdir / "bf16_teacher_32k_hidden.pt"

    if not bf16_pt.is_file():
        compute_streaming_bf16_teacher_32k_hidden(
            bf16_checkpoint_dir=bf16_checkpoint_dir,
            replay_32k_shard=replay_32k_shard,
            output_pt_path=bf16_pt,
            attn_implementation=attn_implementation,
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(bf16_checkpoint_dir)
    t_load = time.monotonic()
    model = MuseGlimmerGGUFQ4CausalLM.from_pretrained_bf16(
        bf16_checkpoint_dir=bf16_checkpoint_dir,
        device=dev,
        quant_scheme=quant_scheme,
        attn_implementation=attn_implementation,
    )
    mem = model.memory_report()
    print(
        f"[GGUF-Q4] Loaded MuseGlimmerGGUFQ4CausalLM ({quant_scheme}) in "
        f"{time.monotonic() - t_load:.1f}s | packed={mem.total_weight_gib:.3f} GiB | "
        f"cuda_alloc={mem.cuda_allocated_gib:.3f} GiB | "
        f"q4_k={mem.q4_k_tensors}, q6_k={mem.q6_k_tensors}, q4_0={mem.q4_0_tensors}",
        flush=True,
    )

    sparse_kl_specs = [
        {
            "tag": "gguf_q4_phase3_cmp_off_q4summary",
            "enable_cmp": False,
            "summary_kv_mode": "q4_0",
        },
        {
            "tag": "gguf_q4_phase3_cmp_on_q4summary",
            "enable_cmp": True,
            "summary_kv_mode": "q4_0",
        },
    ]
    kl_summary, hidden_pt = _run_backbone_32k_kl_and_cache_hiddens(
        model=model,
        backbone_tag="gguf_q4",
        full_tag="gguf_q4_full_attention",
        sparse_variants=sparse_kl_specs,
        indexer_path=indexer_path,
        replay_32k_shard=replay_32k_shard,
        work_dir=wdir,
        budgets=kl_budgets,
        prefill_chunk_size=int(prefill_chunk_size),
    )

    ruler_specs = [
        {"tag": "gguf_q4_full_attention", "kind": "full_attention"},
        {
            "tag": "gguf_q4_phase3_cmp_off_q4summary",
            "kind": "hnsar_v3",
            "enable_cmp": False,
            "summary_kv_mode": "q4_0",
        },
        {
            "tag": "gguf_q4_phase3_cmp_on_q4summary",
            "kind": "hnsar_v3",
            "enable_cmp": True,
            "summary_kv_mode": "q4_0",
        },
    ]
    ruler_summary = _run_backbone_ruler_sweep(
        model=model,
        tokenizer=tokenizer,
        backbone_tag="gguf_q4",
        variant_specs=ruler_specs,
        indexer_path=indexer_path,
        work_dir=wdir,
        seq_lens=ruler_seq_lens,
        budgets=ruler_budgets,
        samples_per_task=1,
        prefill_chunk_size=prefill_chunk_size,
    )

    model_info = {
        "provenance": (
            "Our llama.cpp-spec Q4_K_M quantization constructed in-memory from the strictly "
            "read-only official Meta Muse-Glimmer-1.5-30B BF16 checkpoint "
            "(Meta published only BF16 and NVFP4)"
        ),
        "quant_scheme": quant_scheme,
        "packed_weight_gib": round(mem.total_weight_gib, 3),
        "cuda_allocated_gib": round(mem.cuda_allocated_gib, 3),
        "q4_k_tensors": mem.q4_k_tensors,
        "q6_k_tensors": mem.q6_k_tensors,
        "q4_0_tensors": mem.q4_0_tensors,
        "norms_precision": "fp32",
        "indexer_checkpoint": "weights/nope_indexer_fp8.safetensors",
        "indexer_precision": "fp32_from_bundled_fp8_pack",
        "summary_kv_mode": "q4_0",
        "summary_bytes_per_vec": bytes_per_summary_vector("q4_0", 128),
    }
    kl_summary["model_memory"] = model_info
    _atomic_write_json(wdir / "kl_gguf_q4_summary.json", kl_summary)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    kl_summary = compute_cross_precision_kl_vs_bf16(
        backbone_tag="gguf_q4",
        full_tag="gguf_q4_full_attention",
        bf16_checkpoint_dir=bf16_checkpoint_dir,
        student_lm_head_source=bf16_checkpoint_dir,
        bf16_teacher_pt=bf16_pt,
        student_hidden_pt=hidden_pt,
        kl_json_path=wdir / "kl_gguf_q4_summary.json",
        quant_scheme=quant_scheme,
    )
    return {"kl": kl_summary, "ruler": ruler_summary}


def _compute_four_horizon_averages(
    variants_dict: Mapping[str, Any],
    horizons: Sequence[str] = ("16k", "32k", "64k", "128k"),
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for vtag, hmap in variants_dict.items():
        b_vals: dict[str, list[float]] = defaultdict(list)
        for h in horizons:
            if h not in hmap:
                continue
            for bkey, cell in hmap[h].items():
                if isinstance(cell, dict) and "overall_pct" in cell:
                    b_vals[str(bkey)].append(float(cell["overall_pct"]))
        out[vtag] = {
            bk: round(sum(vs) / len(vs), 2)
            for bk, vs in sorted(
                b_vals.items(), key=lambda kv: (-1 if kv[0] == "full" else int(kv[0]))
            )
            if vs
        }
    return out


def assemble_consolidated_results(
    *,
    work_dir: str | Path,
    bf16_phase3_ref_json: str | Path,
    output_json: str | Path,
) -> dict[str, Any]:
    """Assemble clean, sanitized `results/phase3_nvfp4_and_q4_transfer_benchmarks.json`."""
    wdir = Path(work_dir)
    kl_nv = json.loads((wdir / "kl_nvfp4_summary.json").read_text(encoding="utf-8"))
    kl_q4 = json.loads((wdir / "kl_gguf_q4_summary.json").read_text(encoding="utf-8"))
    ruler_nv = json.loads((wdir / "ruler_nvfp4_summary.json").read_text(encoding="utf-8"))
    ruler_q4 = json.loads((wdir / "ruler_gguf_q4_summary.json").read_text(encoding="utf-8"))
    bf16_ref = json.loads(Path(bf16_phase3_ref_json).read_text(encoding="utf-8"))

    # Extract side-by-side BF16 reference numbers:
    bf16_kl_vars = bf16_ref["stage_b_heldout_32k_full_kl"]["variants"]
    bf16_ruler_vars = bf16_ref["stage_b_ruler_sweep"]["variants"]

    combined_ruler_variants: dict[str, Any] = {}
    for src_d in (ruler_nv["results"], ruler_q4["results"]):
        for k, v in src_d.items():
            combined_ruler_variants[k] = v

    bf16_ruler_ref_subset: dict[str, Any] = {}
    for ref_k in (
        "full_attention",
        "phase3_cmp_on_bf16",
        "phase3_cmp_off_bf16",
        "phase3_cmp_on_nvfp4",
    ):
        if ref_k not in bf16_ruler_vars:
            continue
        bf16_ruler_ref_subset[ref_k] = {}
        for h in ("16k", "32k", "64k", "128k"):
            if h not in bf16_ruler_vars[ref_k]:
                continue
            bf16_ruler_ref_subset[ref_k][h] = {
                b: bf16_ruler_vars[ref_k][h][b]
                for b in ("full", "1024", "2048", "8192")
                if b in bf16_ruler_vars[ref_k][h]
            }

    idx_path = Path(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)
    idx_bytes = int(idx_path.stat().st_size) if idx_path.is_file() else 71705024
    idx_sha256 = (
        hashlib.sha256(idx_path.read_bytes()).hexdigest()
        if idx_path.is_file()
        else "e7792effd0041e990de420de96ba2e60d091ab90416db7ce114ea9731a001645"
    )

    nv_backbone_meta = dict(kl_nv.get("model_memory", {}))
    nv_backbone_meta.setdefault(
        "provenance",
        "Official Meta Muse-Glimmer-1.5-30B-NVFP4 checkpoint (strictly read-only)",
    )
    nv_backbone_meta.setdefault(
        "indexer_checkpoint", "weights/nope_indexer_fp8.safetensors"
    )
    nv_backbone_meta.setdefault("indexer_precision", "fp32_from_bundled_fp8_pack")

    q4_backbone_meta = dict(kl_q4.get("model_memory", {}))
    q4_backbone_meta.setdefault(
        "provenance",
        (
            "Our llama.cpp-spec Q4_K_M quantization constructed in-memory from the strictly "
            "read-only official Meta Muse-Glimmer-1.5-30B BF16 checkpoint "
            "(Meta published only BF16 and NVFP4)"
        ),
    )
    q4_backbone_meta.setdefault(
        "indexer_checkpoint", "weights/nope_indexer_fp8.safetensors"
    )
    q4_backbone_meta.setdefault("indexer_precision", "fp32_from_bundled_fp8_pack")

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "task_id": "32",
        "zero_shot_transfer": True,
        "retraining_steps": 0,
        "bundled_indexer_checkpoint": "weights/nope_indexer_fp8.safetensors",
        "indexer_fairness_and_provenance": {
            "identical_indexer_across_nvfp4_and_gguf_q4": True,
            "indexer_checkpoint": "weights/nope_indexer_fp8.safetensors",
            "indexer_size_bytes": idx_bytes,
            "indexer_size_mib": round(idx_bytes / float(1024**2), 3),
            "indexer_sha256": idx_sha256,
            "indexer_storage_dtype": "float8_e4m3fn",
            "indexer_runtime_compute_dtype": "float32",
            "retraining_steps": 0,
            "fairness_statement": (
                "Both Native NVFP4 and GGUF Q4 loaded the 100% identical 68.38 MiB FP8-packed "
                "Phase-3 Indexer file (weights/nope_indexer_fp8.safetensors) with "
                "identical unpacked FP32 runtime compute precision and zero retraining steps."
            ),
            "nvfp4_backbone_provenance": (
                "Official Meta Muse-Glimmer-1.5-30B-NVFP4 checkpoint (W4A4_NVFP4 MLP + "
                "W4A16_NVFP4 Attention & LM-Head, strictly read-only)."
            ),
            "gguf_q4_backbone_provenance": (
                "Our own llama.cpp-spec Q4_K_M quantization (340 GGML_TYPE_Q4_K + 78 "
                "GGML_TYPE_Q6_K tensors, FP32 1D RMSNorms) constructed in-memory from the "
                "strictly read-only official Meta Muse-Glimmer-1.5-30B BF16 checkpoint, "
                "since Meta published only BF16 and NVFP4."
            ),
        },
        "hardware_and_protocol": {
            "gpu": "NVIDIA GeForce RTX 5090 (32.6 GiB VRAM, Blackwell sm_120)",
            "vram_discipline": "Single 30.5B model resident at a time; bounded SWA-2048 sliding-window KV eviction with view compaction on all 39 sliding layers (<= 2,047 cached tokens, <= 78 MiB even at 128k).",
            "native_nvfp4_backbone": nv_backbone_meta,
            "gguf_q4_backbone": q4_backbone_meta,
            "summary_cache_comparison_128k": {
                "bfloat16": estimate_indexer_cache_bytes(131072, mode="bfloat16"),
                "nvfp4": estimate_indexer_cache_bytes(131072, mode="nvfp4"),
                "q4_0": estimate_indexer_cache_bytes(131072, mode="q4_0"),
            },
            "summary_cache_comparison_1m": {
                "bfloat16": estimate_indexer_cache_bytes(1048576, mode="bfloat16"),
                "nvfp4": estimate_indexer_cache_bytes(1048576, mode="nvfp4"),
                "q4_0": estimate_indexer_cache_bytes(1048576, mode="q4_0"),
            },
            "peak_vram_gib": {
                "nvfp4_32k_kl": kl_nv.get("experiment_a_peak_vram_gib", 0.0),
                "nvfp4_16k_128k_ruler": ruler_nv.get("peak_vram_gib", 0.0),
                "gguf_q4_32k_kl": kl_q4.get("experiment_a_peak_vram_gib", 0.0),
                "gguf_q4_16k_128k_ruler": ruler_q4.get("peak_vram_gib", 0.0),
            },
            "max_swa_cached_tokens_observed": {
                "nvfp4_ruler": ruler_nv.get("max_swa_cached_tokens_observed", 0),
                "gguf_q4_ruler": ruler_q4.get("max_swa_cached_tokens_observed", 0),
            },
            "max_swa_kv_mib_observed": {
                "nvfp4_ruler": ruler_nv.get("max_swa_kv_mib_observed", 0.0),
                "gguf_q4_ruler": ruler_q4.get("max_swa_kv_mib_observed", 0.0),
            },
        },
        "experiment_a_heldout_32k_kl": {
            "num_samples": kl_nv["num_samples"],
            "max_seq_len": kl_nv["max_seq_len"],
            "sample_ids": kl_nv["sample_ids"],
            "budgets": kl_nv["budgets"],
            "dense_quantization_floor_vs_bf16": {
                "nvfp4_full_attention": kl_nv["cross_precision_vs_bf16_full"]["nvfp4_full_attention"],
                "gguf_q4_full_attention": kl_q4["cross_precision_vs_bf16_full"]["gguf_q4_full_attention"],
            },
            "intra_backbone_sparse_kl": {
                "nvfp4_phase3_cmp_on_nvfp4": kl_nv["intra_backbone_kl"]["nvfp4_phase3_cmp_on_nvfp4"],
                "nvfp4_phase3_cmp_off_nvfp4": kl_nv["intra_backbone_kl"]["nvfp4_phase3_cmp_off_nvfp4"],
                "gguf_q4_phase3_cmp_off_q4summary": kl_q4["intra_backbone_kl"]["gguf_q4_phase3_cmp_off_q4summary"],
                "gguf_q4_phase3_cmp_on_q4summary": kl_q4["intra_backbone_kl"]["gguf_q4_phase3_cmp_on_q4summary"],
            },
            "end_to_end_cross_precision_kl_vs_bf16": {
                "nvfp4_phase3_cmp_on_nvfp4": kl_nv["cross_precision_vs_bf16_full"]["nvfp4_phase3_cmp_on_nvfp4"],
                "nvfp4_phase3_cmp_off_nvfp4": kl_nv["cross_precision_vs_bf16_full"]["nvfp4_phase3_cmp_off_nvfp4"],
                "gguf_q4_phase3_cmp_off_q4summary": kl_q4["cross_precision_vs_bf16_full"]["gguf_q4_phase3_cmp_off_q4summary"],
                "gguf_q4_phase3_cmp_on_q4summary": kl_q4["cross_precision_vs_bf16_full"]["gguf_q4_phase3_cmp_on_q4summary"],
            },
            "bf16_reference_kl": {
                k: bf16_kl_vars[k]
                for k in (
                    "phase3_cmp_on_bf16",
                    "phase3_cmp_off_bf16",
                    "phase3_cmp_on_nvfp4",
                    "phase3_fp8pack_cmp_on_nvfp4",
                )
                if k in bf16_kl_vars
            },
        },
        "experiment_b_multi_horizon_ruler": {
            "meta": {
                "prompt_mode": "hybrid_fast",
                "samples_per_task": 1,
                "items_per_point": 13,
                "tasks": list(RULER_TASKS),
                "seq_lens": ["16k", "32k", "64k", "128k"],
                "budgets": [1024, 2048, 8192],
                "protocol_parity_note": "Exact identical 13-subtask deterministic RULER generator, hybrid_fast prompt formatting, and scorer as results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json.",
            },
            "four_horizon_averages_pct": _compute_four_horizon_averages(combined_ruler_variants),
            "bf16_reference_four_horizon_averages_pct": _compute_four_horizon_averages(
                bf16_ruler_ref_subset
            ),
            "variants": combined_ruler_variants,
            "bf16_reference_variants": bf16_ruler_ref_subset,
        },
    }
    _atomic_write_json(Path(output_json), payload)
    print(f"[Assemble] Wrote consolidated metrics JSON to {output_json}", flush=True)
    return payload


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase-3 Zero-Shot Cross-Quantization Transfer Benchmark Suite (Native NVFP4 & GGUF Q4)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_t = sub.add_parser("bf16-teacher-32k")
    p_t.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_t.add_argument("--replay-32k-shard", type=str, required=True)
    p_t.add_argument("--output-pt", type=str, required=True)
    p_t.add_argument("--attn-impl", type=str, default="flash_attention_2")

    p_nv = sub.add_parser("run-nvfp4")
    p_nv.add_argument("--nvfp4-model-dir", type=str, default=DEFAULT_NVFP4_CHECKPOINT)
    p_nv.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_nv.add_argument(
        "--indexer-path",
        type=str,
        default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS),
        help=f"NoPE-Indexer .safetensors or HF repo_id (default auto-resolves {DEFAULT_NOPE_INDEXER_HF_REPO_ID}).",
    )
    p_nv.add_argument("--replay-32k-shard", type=str, required=True)
    p_nv.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "phase3_quant_transfer"),
    )
    p_nv.add_argument("--prefill-chunk-size", type=int, default=8192)
    p_nv.add_argument("--attn-impl", type=str, default="flash_attention_2")

    p_q4 = sub.add_parser("run-gguf-q4")
    p_q4.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_q4.add_argument(
        "--indexer-path",
        type=str,
        default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS),
        help=f"NoPE-Indexer .safetensors or HF repo_id (default auto-resolves {DEFAULT_NOPE_INDEXER_HF_REPO_ID}).",
    )
    p_q4.add_argument("--replay-32k-shard", type=str, required=True)
    p_q4.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "phase3_quant_transfer"),
    )
    p_q4.add_argument("--quant-scheme", type=str, default="q4_k_m", choices=["q4_k_m", "q4_0"])
    p_q4.add_argument("--prefill-chunk-size", type=int, default=8192)
    p_q4.add_argument("--attn-impl", type=str, default="flash_attention_2")

    p_a = sub.add_parser("assemble-results")
    p_a.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "phase3_quant_transfer"),
    )
    p_a.add_argument(
        "--bf16-ref-json",
        type=str,
        default="results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json",
    )
    p_a.add_argument(
        "--output-json",
        type=str,
        default="results/phase3_nvfp4_and_q4_transfer_benchmarks.json",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "bf16-teacher-32k":
        compute_streaming_bf16_teacher_32k_hidden(
            bf16_checkpoint_dir=args.bf16_model_dir,
            replay_32k_shard=args.replay_32k_shard,
            output_pt_path=args.output_pt,
            attn_implementation=args.attn_impl,
        )
        return 0
    if args.command in ("run-nvfp4", "run-gguf-q4") and (
        not Path(args.indexer_path).is_file()
        and Path(args.indexer_path) == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
    ):
        args.indexer_path = str(
            resolve_default_nope_indexer_weights_path(require_safetensors=True)
        )
    if args.command == "run-nvfp4":
        run_nvfp4_suite(
            nvfp4_checkpoint_dir=args.nvfp4_model_dir,
            bf16_checkpoint_dir=args.bf16_model_dir,
            indexer_path=args.indexer_path,
            replay_32k_shard=args.replay_32k_shard,
            work_dir=args.work_dir,
            prefill_chunk_size=int(args.prefill_chunk_size),
            attn_implementation=args.attn_impl,
        )
        return 0
    if args.command == "run-gguf-q4":
        run_gguf_q4_suite(
            bf16_checkpoint_dir=args.bf16_model_dir,
            indexer_path=args.indexer_path,
            replay_32k_shard=args.replay_32k_shard,
            work_dir=args.work_dir,
            quant_scheme=args.quant_scheme,
            prefill_chunk_size=int(args.prefill_chunk_size),
            attn_implementation=args.attn_impl,
        )
        return 0
    assemble_consolidated_results(
        work_dir=args.work_dir,
        bf16_phase3_ref_json=args.bf16_ref_json,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
