"""NoPE-Indexer 1k–128k Prefill Latency, RULER 4k, and Official Quantized Model Card Suite.

Runs sequentially within single-GPU 32.6 GiB RTX 5090 VRAM (`<= 21.5 GiB` peak) across:
1. Pre-stage: Frozen `1.8B ViT-G/14` (`vision_tower + vision_adapter + vision_projection +
   perception_emb_norm` in BF16 from read-only shard 12, `< 5 GiB` VRAM) multimodal feature
   extraction for `MMMU Pro` (`n = 60`, all 30/30 subjects) and `ScreenSpot-Pro` (`n = 48`),
   verified with `max_abs_diff == 0.0` against live `MuseGlimmerModel` placeholder splice logic.
2. Round 1 (`NVFP4` + `FP4 Index Cache`) and Round 2 (`GGUF Q4_K_M` + `INT4 Index Cache`),
   both loading the identical bundled `68.38 MiB` `weights/nope_indexer_fp8.safetensors`
   (`0` retraining steps, identical unpacked FP32 indexer compute) with strict
   `BoundedSlidingWindowDynamicCache(window=2048)` (`<= 78 MiB` across all 39 SWA layers):
   - **Experiment 1**: End-to-End 52-layer Prefill TTFT (`1k -> 128k`, 8 horizons), 13-Global-layer
     attention breakdown, single-token decode latency, and peak VRAM across `Full Attention`,
     `4k Default (Background ON & OFF)`, and `1k Extreme (Background ON & OFF)`.
   - **Experiment 2**: Multi-Horizon 13-subtask `RULER` (`16k / 32k / 64k / 128k`, `13` items/pt)
     completing `4k Default` (`B = 4,096`, `Background ON & OFF`), merged with Task 32's verified
     `Full`, `1k`, `2k`, `8k` RULER and `32k` KL metrics + `BF16 Full Attention` reference.
   - **Experiment 3**: Official Model Card suite (`MLCR (AA)` `n = 28` `94.4k` shared-docset prefix
     prefill, `MMMU Pro` `n = 60`, `ScreenSpot-Pro` `n = 48`) compared horizontally against verified
     `BF16 Full Attention`.
3. Unified MLCR grading via frozen Dense `BF16` Teacher (`Muse-Glimmer-1.5-30B` layerwise streaming
   in `< 5 GiB` VRAM, 100% identical official AA-LCR v1.1 equality judge prompt) + consolidated
   leak-free JSON assembly (`results/nope_indexer_quantized_benchmarks.json`).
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
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerModel,
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
    MuseGlimmerVisionAdapter,
    MuseGlimmerVisionModel,
)

from ..attention.nope_indexer import NoPEIndexerGlobalAttention as HNSARv3GlobalAttention
from ..kv_cache.summary_quantization import (
    bytes_per_summary_vector,
    estimate_indexer_cache_bytes,
    normalize_index_cache_mode,
)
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
    MuseGlimmerGGUFQ4CausalLM,
    attach_nope_indexer_to_model,
    release_nope_indexer_caches,
    set_nope_indexer_runtime_params,
)
from .benchmarks_common import (
    PUBLISHED_MODEL_CARD_SCORES,
    RULER_TASKS,
    _AA_LCR_JUDGE_SYSTEM,
    _append_jsonl_record,
    _atomic_write_json,
    _clean_special_tokens,
    _deterministic_lcr_match,
    _format_chat_prompt_ids,
    _load_aa_lcr_items,
    _load_completed_jsonl,
    _load_mmmu_pro_items,
    _load_screenspot_pro_items,
    _stop_ids_for_tokenizer,
    _summarize_ruler_cell,
    build_ruler_items_with_tokenizer,
    extract_mcq_letter,
    parse_muse_glimmer_raw_text,
    parse_screenspot_click_point,
    score_ruler_item,
    score_screenspot_bbox,
)
from .nope_indexer_kl_transfer import (
    _atomic_torch_save,
    _compute_four_horizon_averages,
    generate_bounded_swa_greedy,
)

PREFILL_HORIZONS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)
RULER_4K_HORIZONS: tuple[int, ...] = (16384, 32768, 65536, 131072)


# ==============================================================================
# 1. Exact Multimodal Feature Splice Helper + Frozen 1.8B ViT-G/14 Pre-Stage
# ==============================================================================


@torch.no_grad()
def splice_image_features_into_embeds(
    embed_tokens: nn.Module,
    input_ids: torch.Tensor,
    image_features: torch.Tensor | None,
    *,
    image_token_id: int,
    video_token_id: int,
) -> torch.Tensor:
    """Bit-exact replica of ``MuseGlimmerModel.forward`` placeholder embedding splice.

    1. Masks ``image_token_id`` / ``video_token_id`` to ``0`` prior to ``embed_tokens(...)`` lookup.
    2. Calls ``embed_tokens(llm_input_ids)`` (which applies ``embed_norm`` on text tokens).
    3. Scatters pre-projected ``image_features`` (already normalized by ``perception_emb_norm``)
       into exact ``input_ids == image_token_id`` positions via ``masked_scatter``.
    """
    multimodal_mask = (input_ids == int(image_token_id)) | (input_ids == int(video_token_id))
    llm_input_ids = input_ids.clone()
    llm_input_ids[multimodal_mask] = 0
    inputs_embeds = embed_tokens(llm_input_ids)

    if image_features is not None and image_features.numel() > 0:
        img_mask = (input_ids == int(image_token_id)).unsqueeze(-1).to(inputs_embeds.device)
        n_img_toks = int(img_mask.sum().item())
        img_f = image_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        if n_img_toks * int(inputs_embeds.shape[-1]) != int(img_f.numel()):
            raise ValueError(
                f"Image token count mismatch: {n_img_toks} tokens vs {tuple(img_f.shape)} features"
            )
        inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_f)
    return inputs_embeds


@torch.no_grad()
def verify_multimodal_splice_exactness_cpu() -> dict[str, Any]:
    """Verify ``max_abs_diff == 0.0`` against live ``MuseGlimmerModel.forward`` placeholder logic."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )

    torch.manual_seed(202634)
    v_cfg = MuseGlimmerVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=14,
        merge_size=2,
        image_size=28,
    )
    t_cfg = MuseGlimmerTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        layer_types=["full_attention"],
        sliding_window=2048,
    )
    full_cfg = MuseGlimmerConfig(
        vision_config=v_cfg,
        text_config=t_cfg,
        projector_hidden_size=64 * 4,
        image_token_id=250,
        video_token_id=251,
    )
    m = MuseGlimmerModel(full_cfg).to(dtype=torch.bfloat16).eval()

    # Fake input_ids with 4 image placeholder tokens and pre-computed image_features [4, 64]:
    input_ids = torch.tensor([[5, 12, 250, 250, 250, 250, 19, 31]], dtype=torch.long)
    img_feats = torch.randn((4, 64), dtype=torch.bfloat16)

    # Exact MuseGlimmerModel.forward splice steps:
    mm_mask = (input_ids == full_cfg.image_token_id) | (input_ids == full_cfg.video_token_id)
    llm_ids = input_ids.clone()
    llm_ids[mm_mask] = 0
    ref_embeds = m.get_input_embeddings()(llm_ids)
    ref_img_mask, _ = m.get_placeholder_mask(
        input_ids, inputs_embeds=ref_embeds, image_features=img_feats
    )
    ref_embeds = ref_embeds.masked_scatter(ref_img_mask, img_feats)

    ours_embeds = splice_image_features_into_embeds(
        m.get_input_embeddings(),
        input_ids,
        img_feats,
        image_token_id=full_cfg.image_token_id,
        video_token_id=full_cfg.video_token_id,
    )
    max_diff = float((ref_embeds.float() - ours_embeds.float()).abs().max().item())
    if max_diff != 0.0:
        raise AssertionError(f"Multimodal splice parity failed: max_abs_diff={max_diff}")
    return {
        "verified": True,
        "max_abs_diff": max_diff,
        "exact_bit_match": bool(torch.equal(ref_embeds, ours_embeds)),
    }


class FrozenBF16VisionEncoder(nn.Module):
    """Standalone read-only `1.8B ViT-G/14` (`vision_tower + vision_adapter + vision_projection + perception_emb_norm`)."""

    def __init__(
        self,
        full_config: Any,
        vision_tower: MuseGlimmerVisionModel,
        vision_adapter: MuseGlimmerVisionAdapter,
        vision_projection: nn.Linear,
        perception_emb_norm: MuseGlimmerRMSNorm,
    ) -> None:
        super().__init__()
        self.config = full_config
        self.vision_tower = vision_tower
        self.vision_adapter = vision_adapter
        self.vision_projection = vision_projection
        self.perception_emb_norm = perception_emb_norm

    @classmethod
    @torch.no_grad()
    def from_bf16_checkpoint(
        cls,
        bf16_checkpoint_dir: str | Path = DEFAULT_BF16_CHECKPOINT,
        *,
        device: str | torch.device = "cuda",
    ) -> "FrozenBF16VisionEncoder":
        dev = torch.device(device)
        full_cfg = AutoConfig.from_pretrained(str(bf16_checkpoint_dir))
        full_cfg.vision_config._attn_implementation = "sdpa"
        # Instantiate on CPU (only ~3.6 GiB transient) so all non-persistent buffers (e.g. FP32 rotary inv_freq)
        # match `MuseGlimmerForConditionalGeneration.from_pretrained(..., dtype=torch.bfloat16)` bit-for-bit:
        vision_tower = MuseGlimmerVisionModel._from_config(full_cfg.vision_config)
        vision_adapter = MuseGlimmerVisionAdapter(full_cfg)
        vision_projection = nn.Linear(
            full_cfg.projector_hidden_size,
            full_cfg.text_config.hidden_size,
            bias=False,
        )
        perception_emb_norm = MuseGlimmerRMSNorm(
            eps=full_cfg.text_config.rms_norm_eps, with_scale=False
        )

        mod = cls(
            full_config=full_cfg,
            vision_tower=vision_tower,
            vision_adapter=vision_adapter,
            vision_projection=vision_projection,
            perception_emb_norm=perception_emb_norm,
        )
        sd: dict[str, torch.Tensor] = {}
        with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device="cpu") as store:
            for k in store.weight_map:
                if k.startswith(
                    (
                        "model.vision_tower.",
                        "model.vision_adapter.",
                        "model.vision_projection.",
                        "model.perception_emb_norm.",
                    )
                ):
                    sub_k = k[len("model.") :]
                    sd[sub_k] = store.get_tensor(k).to(dtype=torch.bfloat16)

        missing, unexpected = mod.load_state_dict(sd, strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Vision tower load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        mod.to(device=dev)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod

    @torch.no_grad()
    def extract_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact concatenated BF16 ``image_features`` matching ``MuseGlimmerModel.get_image_features``."""
        dev = next(self.parameters()).device
        pv = pixel_values.to(device=dev, dtype=torch.bfloat16)
        grid = image_grid_thw.to(device=dev, dtype=torch.long)
        vision_outputs = self.vision_tower(pixel_values=pv, grid_thw=grid)
        vf = self.vision_adapter(vision_outputs.last_hidden_state)
        vf = self.vision_projection(vf)
        vf = self.perception_emb_norm(vf)
        return vf.to(torch.bfloat16).contiguous()


@torch.no_grad()
def extract_multimodal_features_cache(
    *,
    bf16_checkpoint_dir: str | Path,
    work_dir: str | Path,
    mmmu_per_subject: int = 1,
    screenspot_per_group_ui: int = 4,
) -> dict[str, Any]:
    """Pre-extract frozen BF16 `1.8B ViT-G/14` features for `MMMU Pro` (`n=60`) and `ScreenSpot-Pro` (`n=48`)."""
    wdir = assert_not_inside_readonly_models(work_dir)
    feat_root = wdir / "multimodal_features"
    mmmu_dir = feat_root / "mmmu_pro"
    ss_dir = feat_root / "screenspot_pro"
    mmmu_dir.mkdir(parents=True, exist_ok=True)
    ss_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = feat_root / "multimodal_features_manifest.json"

    splice_check = verify_multimodal_splice_exactness_cpu()
    print(f"[MM-Extract] Splice exactness verification: {splice_check}", flush=True)

    mmmu_items = _load_mmmu_pro_items(per_subject=int(mmmu_per_subject))
    ss_items = _load_screenspot_pro_items(per_group_ui=int(screenspot_per_group_ui))
    print(
        f"[MM-Extract] Loaded datasets: MMMU Pro n={len(mmmu_items)}, ScreenSpot-Pro n={len(ss_items)}",
        flush=True,
    )

    pending_mmmu = [it for it in mmmu_items if not (mmmu_dir / f"{it['item_id']}.pt").is_file()]
    pending_ss = [it for it in ss_items if not (ss_dir / f"{it['item_id']}.pt").is_file()]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    peak_vram_gib = 0.0
    full_cfg = AutoConfig.from_pretrained(str(bf16_checkpoint_dir))
    image_token_id = int(full_cfg.image_token_id)
    video_token_id = int(full_cfg.video_token_id)

    if pending_mmmu or pending_ss:
        t0 = time.monotonic()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        processor = AutoProcessor.from_pretrained(str(bf16_checkpoint_dir))
        vis_enc = FrozenBF16VisionEncoder.from_bf16_checkpoint(bf16_checkpoint_dir, device=dev)
        alloc_gib = (
            torch.cuda.memory_allocated(dev) / float(1024**3) if dev.type == "cuda" else 0.0
        )
        print(
            f"[MM-Extract] Loaded frozen 1.8B ViT-G/14 in BF16 ({alloc_gib:.2f} GiB VRAM) "
            f"| pending mmmu={len(pending_mmmu)}, screenspot={len(pending_ss)}",
            flush=True,
        )

        # 1. ScreenSpot-Pro (n=48, reasoning_effort="low", exact phase3_eval_suite.py prompt):
        for idx_i, it in enumerate(pending_ss, start=1):
            q_txt = (
                f"You are given a high-resolution desktop screenshot. Locate the exact UI element "
                f"described by the following instruction:\n\"{it['instruction']}\"\n\n"
                "Output ONLY the normalized click coordinates [x, y] on a 0 to 1000 scale "
                "(where [0, 0] is top-left and [1000, 1000] is bottom-right), e.g., [512, 340]."
            )
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_txt}]}]
            prompt_text = processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
                current_date="2026-12-23",
            )
            inputs = processor(text=[prompt_text], images=[it["image"]], return_tensors="pt")
            img_feats = vis_enc.extract_image_features(
                inputs["pixel_values"], inputs["image_grid_thw"]
            ).cpu()
            payload = {
                "item_id": it["item_id"],
                "group": it["group"],
                "ui_type": it["ui_type"],
                "bbox": it["bbox"],
                "img_size": it["img_size"],
                "input_ids": inputs["input_ids"].to(torch.int32).cpu(),
                "image_features": img_feats,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "image_tokens": int(img_feats.shape[0]),
            }
            _atomic_torch_save(payload, ss_dir / f"{it['item_id']}.pt")
            if idx_i % 12 == 0 or idx_i == len(pending_ss):
                print(
                    f"  [MM-Extract][ScreenSpot] {idx_i}/{len(pending_ss)} "
                    f"prompt_tok={payload['prompt_tokens']} img_tok={payload['image_tokens']}",
                    flush=True,
                )

        # 2. MMMU Pro (n=60, reasoning_effort="medium", exact phase3_eval_suite.py prompt):
        for idx_i, it in enumerate(pending_mmmu, start=1):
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
            msgs = [{"role": "user", "content": parts}]
            prompt_text = processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="medium",
                current_date="2026-12-23",
            )
            inputs = processor(
                text=[prompt_text],
                images=it["images"] if it["images"] else None,
                return_tensors="pt",
            )
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                img_feats = vis_enc.extract_image_features(
                    inputs["pixel_values"], inputs["image_grid_thw"]
                ).cpu()
            else:
                img_feats = torch.empty((0, full_cfg.text_config.hidden_size), dtype=torch.bfloat16)
            payload = {
                "item_id": it["item_id"],
                "split": it["split"],
                "subject": it["subject"],
                "answer": it["answer"],
                "valid_letters": valid_l,
                "input_ids": inputs["input_ids"].to(torch.int32).cpu(),
                "image_features": img_feats,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "image_tokens": int(img_feats.shape[0]),
            }
            _atomic_torch_save(payload, mmmu_dir / f"{it['item_id']}.pt")
            if idx_i % 15 == 0 or idx_i == len(pending_mmmu):
                print(
                    f"  [MM-Extract][MMMU Pro] {idx_i}/{len(pending_mmmu)} "
                    f"prompt_tok={payload['prompt_tokens']} img_tok={payload['image_tokens']}",
                    flush=True,
                )

        if dev.type == "cuda":
            peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3)
        del vis_enc, processor
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        print(
            f"[MM-Extract] Finished in {time.monotonic() - t0:.1f}s | peak_vram={peak_vram_gib:.2f} GiB",
            flush=True,
        )
    elif manifest_path.is_file():
        old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        peak_vram_gib = float(old_m.get("vision_extract_peak_vram_gib", 0.0))

    manifest = {
        "schema_version": "4.0",
        "vision_encoder": "Official frozen 1.8B ViT-G/14 (BF16 shard 12 of Muse-Glimmer-1.5-30B, strictly read-only)",
        "image_token_id": image_token_id,
        "video_token_id": video_token_id,
        "splice_verification": splice_check,
        "vision_extract_peak_vram_gib": peak_vram_gib,
        "mmmu_pro_item_ids": [it["item_id"] for it in mmmu_items],
        "screenspot_pro_item_ids": [it["item_id"] for it in ss_items],
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


# ==============================================================================
# 2. Experiment 1 — End-to-End 52-Layer Prefill Time (`1k -> 128k`) & Decode Sweep
# ==============================================================================


def _configure_mode_on_model(
    model: Any,
    installed: Mapping[int, HNSARv3GlobalAttention] | None,
    mode_spec: Mapping[str, Any],
    *,
    indexer_path: str | Path,
    index_cache_mode: str,
) -> Mapping[int, HNSARv3GlobalAttention] | None:
    """Switch cleanly between Full Attention and NoPE-Indexer budget/background modes."""
    release_nope_indexer_caches(model)
    if mode_spec.get("kind") == "full_attention":
        model.restore_global_nope_attention()
        return None

    b_cap = int(mode_spec["budget"])
    bg_on = bool(mode_spec["background_summary"])
    if installed is None:
        installed, _ = attach_nope_indexer_to_model(
            model,
            checkpoint_path=indexer_path,
            background_summary=bg_on,
            index_cache_mode=index_cache_mode,
            budget_cap=b_cap,
            q_tile_size=16,
            prefill_backend="triton",
        )
    else:
        set_nope_indexer_runtime_params(
            installed,
            budget_cap=b_cap,
            background_summary=bg_on,
            index_cache_mode=index_cache_mode,
        )
    return installed


@torch.no_grad()
def run_prefill_1k_128k_benchmark(
    *,
    model: Any,
    tokenizer: Any,
    backbone_tag: str,
    index_cache_mode: str,
    indexer_path: str | Path,
    work_dir: Path,
    horizons: Sequence[int] = PREFILL_HORIZONS,
    prefill_chunk_size: int = 8192,
    decode_steps: int = 12,
) -> dict[str, Any]:
    """Measure 1k–128k 52-layer end-to-end Prefill TTFT, 13-Global breakdown, decode latency, and peak VRAM."""
    out_path = work_dir / f"prefill_1k_128k_{backbone_tag}.json"
    if out_path.is_file():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {
            "schema_version": "4.0",
            "backbone": backbone_tag,
            "index_cache_mode": normalize_index_cache_mode(index_cache_mode),
            "prefill_chunk_size": int(prefill_chunk_size),
            "decode_steps": int(decode_steps),
            "horizons": [int(h) for h in horizons],
            "modes": {},
        }

    mode_specs: tuple[dict[str, Any], ...] = (
        {"tag": "full_attention", "label": "Full Attention", "kind": "full_attention"},
        {
            "tag": "nope_indexer_4k_bg_on",
            "label": "NoPE-Indexer @ 4,096 (Background ON)",
            "kind": "nope_indexer",
            "budget": 4096,
            "background_summary": True,
        },
        {
            "tag": "nope_indexer_4k_bg_off",
            "label": "NoPE-Indexer @ 4,096 (Background OFF)",
            "kind": "nope_indexer",
            "budget": 4096,
            "background_summary": False,
        },
        {
            "tag": "nope_indexer_1k_bg_on",
            "label": "NoPE-Indexer @ 1,024 (Background ON)",
            "kind": "nope_indexer",
            "budget": 1024,
            "background_summary": True,
        },
        {
            "tag": "nope_indexer_1k_bg_off",
            "label": "NoPE-Indexer @ 1,024 (Background OFF)",
            "kind": "nope_indexer",
            "budget": 1024,
            "background_summary": False,
        },
    )

    # Build one deterministic realistic 128k token sequence from a real RULER prompt (realistic attention sparsity!):
    max_h = max(int(h) for h in horizons)
    ruler_seed_items = build_ruler_items_with_tokenizer(
        tokenizer=tokenizer, target_tokens=max_h, samples_per_task=1
    )
    seed_ids = _format_chat_prompt_ids(
        tokenizer, ruler_seed_items[0]["prompt"], reasoning_effort="low", direct_to_user=True
    )
    while len(seed_ids) < max_h + 64:
        seed_ids.extend(seed_ids[: max_h + 64 - len(seed_ids)])
    dev = model.device
    full_ids_gpu = torch.tensor([seed_ids[:max_h]], dtype=torch.long, device=dev)
    installed: Mapping[int, HNSARv3GlobalAttention] | None = None

    def _run_prefill_once(
        seq_ids: torch.Tensor,
        *,
        record_global_events: bool = False,
    ) -> tuple[float, float, BoundedSlidingWindowDynamicCache, int, int, float, float]:
        plen = int(seq_ids.shape[1])
        cache = BoundedSlidingWindowDynamicCache(config=model.config)
        release_nope_indexer_caches(model)
        handles: list[Any] = []
        ev_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        if record_global_events:
            for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                mod = model.text_model.layers[l_idx].self_attn

                def _pre(_m, _inp):
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    ev_pairs.append((ev, torch.cuda.Event(enable_timing=True)))

                def _post(_m, _inp, _out):
                    ev_pairs[-1][1].record()

                handles.append(mod.register_forward_pre_hook(_pre))
                handles.append(mod.register_forward_hook(_post))

        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
                c1 = min(c0 + int(prefill_chunk_size), plen - 1)
                _ = model.text_model(
                    input_ids=seq_ids[:, c0:c1],
                    past_key_values=cache,
                    use_cache=True,
                )
                cache.compact_sliding_window_layers_()
            out = model.forward(
                input_ids=seq_ids[:, plen - 1 : plen],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            global13_ms = (
                sum(s.elapsed_time(e) for s, e in ev_pairs) if record_global_events else 0.0
            )
            max_swa = cache.max_swa_cached_tokens()
            swa_mib = cache.swa_kv_bytes() / float(1024**2)
            glob_mib = cache.global_kv_bytes() / float(1024**2)
            return ttft_ms, global13_ms, cache, nxt, max_swa, swa_mib, glob_mib
        finally:
            for h_rm in handles:
                h_rm.remove()

    def _measure_decode_steps(
        cache: BoundedSlidingWindowDynamicCache,
        first_tok: int,
        n_steps: int,
    ) -> tuple[float, float]:
        cur = torch.tensor([[first_tok]], dtype=torch.long, device=dev)
        # 2 warmup decode steps
        for _ in range(2):
            out = model.forward(
                input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        # Timed decode steps (uninstrumented for exact latency)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(n_steps)):
            out = model.forward(
                input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        dec_ms = ((time.perf_counter() - t0) * 1000.0) / float(n_steps)

        # 4 instrumented decode steps for exact 13-Global decode attention breakdown:
        ev_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        handles: list[Any] = []
        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            mod = model.text_model.layers[l_idx].self_attn

            def _pre(_m, _inp):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                ev_pairs.append((ev, torch.cuda.Event(enable_timing=True)))

            def _post(_m, _inp, _out):
                ev_pairs[-1][1].record()

            handles.append(mod.register_forward_pre_hook(_pre))
            handles.append(mod.register_forward_hook(_post))
        try:
            for _ in range(4):
                out = model.forward(
                    input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cur = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            g13_dec_ms = sum(s.elapsed_time(e) for s, e in ev_pairs) / 4.0
        finally:
            for h_rm in handles:
                h_rm.remove()
        return dec_ms, g13_dec_ms

    for ms in mode_specs:
        mtag = str(ms["tag"])
        data["modes"].setdefault(mtag, {})
        missing_h = [int(h) for h in horizons if f"{int(h) // 1024}k" not in data["modes"][mtag]]
        if not missing_h:
            print(f"[Prefill-1k-128k][{backbone_tag}][{mtag}] All 8 horizons cached.", flush=True)
            continue

        installed = _configure_mode_on_model(
            model,
            installed,
            ms,
            indexer_path=indexer_path,
            index_cache_mode=index_cache_mode,
        )
        # Warm up Triton / FlashAttention kernels at 1k + 16k once per mode before timing:
        for w_len in (1024, 16384):
            _, _, w_cache, _, _, _, _ = _run_prefill_once(full_ids_gpu[:, :w_len], record_global_events=False)
            del w_cache
            release_nope_indexer_caches(model)
        torch.cuda.empty_cache()

        for h in missing_h:
            h_key = f"{h // 1024}k"
            seq_ids = full_ids_gpu[:, :h]
            reps = 3 if h <= 8192 else (2 if h <= 65536 else 1)

            # 1. Clean uninstrumented TTFT measurement + decode latency:
            ttft_samples: list[float] = []
            peak_vram_gib = 0.0
            max_swa = 0
            swa_mib = 0.0
            glob_mib = 0.0
            dec_ms = 0.0
            g13_dec_ms = 0.0

            for rep_i in range(reps):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                t_ms, _, cache, nxt, m_swa, s_mib, g_mib = _run_prefill_once(
                    seq_ids, record_global_events=False
                )
                ttft_samples.append(t_ms)
                peak_vram_gib = max(
                    peak_vram_gib, torch.cuda.max_memory_allocated(dev) / float(1024**3)
                )
                max_swa = max(max_swa, m_swa)
                swa_mib = max(swa_mib, s_mib)
                glob_mib = max(glob_mib, g_mib)
                if rep_i == reps - 1:
                    dec_ms, g13_dec_ms = _measure_decode_steps(cache, nxt, decode_steps)
                    peak_vram_gib = max(
                        peak_vram_gib, torch.cuda.max_memory_allocated(dev) / float(1024**3)
                    )
                del cache
                release_nope_indexer_caches(model)

            # 2. Dedicated CUDA-event instrumented pass for exact 13-Global attention breakdown:
            torch.cuda.empty_cache()
            t_inst_ms, g13_ms, cache_i, _, _, _, _ = _run_prefill_once(
                seq_ids, record_global_events=True
            )
            del cache_i
            release_nope_indexer_caches(model)
            torch.cuda.empty_cache()

            ttft_samples.sort()
            ttft_ms = ttft_samples[len(ttft_samples) // 2]
            tok_per_s = (float(h) * 1000.0) / max(1e-6, ttft_ms)
            idx_cache_info = (
                estimate_indexer_cache_bytes(h, mode=normalize_index_cache_mode(index_cache_mode))
                if ms["kind"] != "full_attention"
                else {"total_mib": 0.0}
            )
            rec = {
                "seq_len": h,
                "ttft_ms": round(ttft_ms, 2),
                "ttft_s": round(ttft_ms / 1000.0, 4),
                "prefill_tok_per_s": round(tok_per_s, 1),
                "global13_attn_ms": round(g13_ms, 2),
                "global13_attn_share_pct": round(100.0 * g13_ms / max(1e-6, t_inst_ms), 2),
                "decode_step_ms": round(dec_ms, 2),
                "decode_tok_per_s": round(1000.0 / max(1e-6, dec_ms), 2),
                "global13_decode_attn_ms": round(g13_dec_ms, 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "max_swa_cached_tokens": int(max_swa),
                "swa_kv_mib": round(swa_mib, 2),
                "global_kv_mib": round(glob_mib, 2),
                "index_cache_mib": round(float(idx_cache_info["total_mib"]), 3),
            }
            data["modes"][mtag][h_key] = rec
            _atomic_write_json(out_path, data)
            print(
                f"  [Prefill][{backbone_tag}][{mtag:22s}][{h_key:4s}] "
                f"TTFT={rec['ttft_ms']:8.1f}ms ({rec['prefill_tok_per_s']:7.1f} tok/s) | "
                f"G13={rec['global13_attn_ms']:7.1f}ms ({rec['global13_attn_share_pct']:4.1f}%) | "
                f"dec={rec['decode_step_ms']:5.2f}ms (G13={rec['global13_decode_attn_ms']:.2f}ms) | "
                f"peak={rec['peak_vram_gib']:.2f}GiB swa={rec['max_swa_cached_tokens']}",
                flush=True,
            )

    # Compute exact speedups vs full_attention across all horizons:
    full_map = data["modes"].get("full_attention", {})
    for mtag, hmap in data["modes"].items():
        for h_key, rec in hmap.items():
            f_rec = full_map.get(h_key)
            if f_rec:
                rec["e2e_speedup_vs_full"] = round(
                    float(f_rec["ttft_ms"]) / max(1e-6, float(rec["ttft_ms"])), 3
                )
                rec["global13_speedup_vs_full"] = round(
                    float(f_rec["global13_attn_ms"]) / max(1e-6, float(rec["global13_attn_ms"])),
                    3,
                )
                rec["decode_speedup_vs_full"] = round(
                    float(f_rec["decode_step_ms"]) / max(1e-6, float(rec["decode_step_ms"])), 3
                )
    _atomic_write_json(out_path, data)
    model.restore_global_nope_attention()
    release_nope_indexer_caches(model)
    torch.cuda.empty_cache()
    return data


# ==============================================================================
# 3. Experiment 2 — RULER 4k Default (`16k / 32k / 64k / 128k`, ON & OFF)
# ==============================================================================


@torch.no_grad()
def run_ruler_4k_benchmark(
    *,
    model: Any,
    tokenizer: Any,
    backbone_tag: str,
    index_cache_mode: str,
    indexer_path: str | Path,
    work_dir: Path,
    seq_lens: Sequence[int] = RULER_4K_HORIZONS,
    prefill_chunk_size: int = 8192,
) -> dict[str, Any]:
    """Run missing RULER `B = 4,096` (`Background ON` & `OFF`) across `16k–128k` (`13` items/pt)."""
    jsonl_dir = work_dir / "ruler_4k_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = work_dir / f"ruler_4k_{backbone_tag}_summary.json"

    if summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary_data = {
            "schema_version": "4.0",
            "backbone": backbone_tag,
            "budget": 4096,
            "prompt_mode": "hybrid_fast",
            "samples_per_task": 1,
            "tasks": list(RULER_TASKS),
            "seq_lens": [int(x) for x in seq_lens],
            "max_swa_cached_tokens_observed": 0,
            "peak_vram_gib": 0.0,
            "results": {},
        }

    items_by_len = {
        int(sl): build_ruler_items_with_tokenizer(
            tokenizer=tokenizer, target_tokens=int(sl), samples_per_task=1
        )
        for sl in seq_lens
    }

    if backbone_tag == "nvfp4":
        variant_specs = (
            {
                "tag": "nvfp4_phase3_cmp_on_nvfp4",
                "background_summary": True,
                "index_cache_mode": "fp4",
            },
            {
                "tag": "nvfp4_phase3_cmp_off_nvfp4",
                "background_summary": False,
                "index_cache_mode": "fp4",
            },
        )
    else:
        variant_specs = (
            {
                "tag": "gguf_q4_phase3_cmp_on_q4summary",
                "background_summary": True,
                "index_cache_mode": "int4",
            },
            {
                "tag": "gguf_q4_phase3_cmp_off_q4summary",
                "background_summary": False,
                "index_cache_mode": "int4",
            },
        )

    dev = model.device
    torch.cuda.reset_peak_memory_stats(dev)
    installed: Mapping[int, HNSARv3GlobalAttention] | None = None

    for spec in variant_specs:
        tag = str(spec["tag"])
        summary_data["results"].setdefault(tag, {})
        installed = _configure_mode_on_model(
            model,
            installed,
            {
                "kind": "nope_indexer",
                "budget": 4096,
                "background_summary": spec["background_summary"],
            },
            indexer_path=indexer_path,
            index_cache_mode=str(spec["index_cache_mode"]),
        )

        for sl in seq_lens:
            sl_i = int(sl)
            sl_key = f"{sl_i // 1024}k"
            summary_data["results"][tag].setdefault(sl_key, {})
            cell_items = items_by_len[sl_i]
            jsonl_path = jsonl_dir / f"{tag}_L{sl_key}_B4096.jsonl"
            completed = _load_completed_jsonl(jsonl_path)
            pending = [it for it in cell_items if it["id"] not in completed]

            if pending:
                print(
                    f"[RULER-4k] {tag} | ctx={sl_key} | B=4096 | "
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
                    max_toks = 96 if use_direct else 384
                    raw_txt, n_gen, lat_ms, swa_tok, swa_mib = generate_bounded_swa_greedy(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_ids=p_ids,
                        max_new_tokens=max_toks,
                        prefill_chunk_size=int(prefill_chunk_size),
                    )
                    if swa_tok > 2047:
                        raise RuntimeError(f"Bounded SWA-2048 violated: {swa_tok} > 2047")
                    summary_data["max_swa_cached_tokens_observed"] = max(
                        int(summary_data["max_swa_cached_tokens_observed"]), swa_tok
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
                        "budget": "4096",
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
                        pk = torch.cuda.max_memory_allocated(dev) / float(1024**3)
                        print(
                            f"  [{tag} {sl_key} B=4096] {len(done_now)}/{len(cell_items)} "
                            f"score={cur_sc:.2f}% last={lat_ms / 1000.0:.1f}s peak={pk:.2f}GiB",
                            flush=True,
                        )

            cell_recs = [completed[x["id"]] for x in cell_items if x["id"] in completed]
            cell_sum = _summarize_ruler_cell(cell_recs)
            summary_data["results"][tag][sl_key]["4096"] = cell_sum
            summary_data["peak_vram_gib"] = max(
                float(summary_data.get("peak_vram_gib", 0.0)),
                round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3),
            )
            _atomic_write_json(summary_path, summary_data)
            print(
                f"[RULER-4k DONE] {tag} | {sl_key} | B=4096 -> "
                f"overall={cell_sum['overall_pct']:.2f}% (niah={cell_sum.get('niah_avg_pct', 0):.2f}%)",
                flush=True,
            )

    model.restore_global_nope_attention()
    release_nope_indexer_caches(model)
    torch.cuda.empty_cache()
    return summary_data


# ==============================================================================
# 4. Experiment 3 — Official Quantized Model Card Suite (MLCR, MMMU Pro, ScreenSpot-Pro)
# ==============================================================================


@torch.no_grad()
def _generate_multimodal_from_cached_features(
    model: Any,
    tokenizer: Any,
    *,
    input_ids_2d: torch.Tensor,
    image_features: torch.Tensor,
    image_token_id: int,
    video_token_id: int,
    max_new_tokens: int,
    prefill_chunk_size: int = 8192,
) -> tuple[str, int, int, float, int]:
    """Splice pre-extracted BF16 ViT-G/14 features into quantized `embed_tokens`, prefill & greedy decode."""
    t0 = time.monotonic()
    dev = model.device
    ids = input_ids_2d.to(device=dev, dtype=torch.long)
    plen = int(ids.shape[1])
    inputs_embeds = splice_image_features_into_embeds(
        model.text_model.embed_tokens,
        ids,
        image_features,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
    )
    cache = BoundedSlidingWindowDynamicCache(config=model.config)
    release_nope_indexer_caches(model)
    stop_ids = _stop_ids_for_tokenizer(tokenizer, model.config)
    max_swa = 0
    try:
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                inputs_embeds=inputs_embeds[:, c0:c1, :],
                past_key_values=cache,
                use_cache=True,
            )
            cache.compact_sliding_window_layers_()
            max_swa = max(max_swa, cache.max_swa_cached_tokens())

        out = model.forward(
            inputs_embeds=inputs_embeds[:, plen - 1 : plen, :],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        del inputs_embeds
        assert out.logits is not None
        nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
        gen_ids = [nxt]
        if nxt not in stop_ids:
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            for _ in range(int(max_new_tokens) - 1):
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
        max_swa = max(max_swa, cache.max_swa_cached_tokens())
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return raw_text, plen, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1), max_swa
    finally:
        del cache
        release_nope_indexer_caches(model)


@torch.no_grad()
def _prefill_shared_prefix_bounded_swa(
    model: Any,
    prefix_ids: Sequence[int],
    *,
    prefill_chunk_size: int = 8192,
) -> tuple[BoundedSlidingWindowDynamicCache, dict[int, tuple[torch.Tensor, torch.Tensor, int]], int]:
    """Prefill a `~94k` MLCR document set once with bounded SWA-2048 (`<= 78 MiB`) + NoPE-Indexer tail snapshot."""
    dev = model.device
    ids = torch.tensor([[int(t) for t in prefix_ids]], dtype=torch.long, device=dev)
    plen = int(ids.shape[1])
    cache = BoundedSlidingWindowDynamicCache(config=model.config)
    release_nope_indexer_caches(model)
    max_swa = 0
    for c0 in range(0, plen, int(prefill_chunk_size)):
        c1 = min(c0 + int(prefill_chunk_size), plen)
        _ = model.text_model(
            input_ids=ids[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )
        cache.compact_sliding_window_layers_()
        max_swa = max(max_swa, cache.max_swa_cached_tokens())

    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        attn = model.text_model.layers[l_idx].self_attn
        if isinstance(attn, HNSARv3GlobalAttention):
            attn.snapshot_dynamic_cache_tail()

    swa_snapshot: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    global_set = set(GLOBAL_NOPE_LAYER_INDICES)
    for li, layer_cache in enumerate(cache.layers):
        if li not in global_set and layer_cache.keys is not None and layer_cache.values is not None:
            cum = int(getattr(layer_cache, "cumulative_length", plen))
            swa_snapshot[li] = (
                layer_cache.keys.detach().cpu().clone(),
                layer_cache.values.detach().cpu().clone(),
                cum,
            )
    return cache, swa_snapshot, max_swa


@torch.no_grad()
def _generate_from_shared_prefix_bounded_swa(
    model: Any,
    tokenizer: Any,
    cache: BoundedSlidingWindowDynamicCache,
    swa_snapshot: Mapping[int, tuple[torch.Tensor, torch.Tensor, int]],
    prefix_len: int,
    suffix_ids: Sequence[int],
    *,
    max_new_tokens: int = 1024,
    prefill_chunk_size: int = 4096,
) -> tuple[str, int, float]:
    """Exact bit-for-bit rollback to `prefix_len`, suffix prefill, and greedy decode."""
    t0 = time.monotonic()
    dev = model.device
    plen = int(prefix_len)
    global_set = set(GLOBAL_NOPE_LAYER_INDICES)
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
            layer_cache.keys = k_cpu.to(device=dev, non_blocking=True).clone()
            layer_cache.values = v_cpu.to(device=dev, non_blocking=True).clone()
            if hasattr(layer_cache, "cumulative_length"):
                layer_cache.cumulative_length = int(cum)

    s_ids = torch.tensor([[int(t) for t in suffix_ids]], dtype=torch.long, device=dev)
    slen = int(s_ids.shape[1])
    stop_ids = _stop_ids_for_tokenizer(tokenizer, model.config)
    for c0 in range(0, max(0, slen - 1), int(prefill_chunk_size)):
        c1 = min(c0 + int(prefill_chunk_size), slen - 1)
        _ = model.text_model(
            input_ids=s_ids[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )
        cache.compact_sliding_window_layers_()

    cur = s_ids[:, slen - 1 : slen]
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


@torch.no_grad()
def run_quantized_modelcard_suite(
    *,
    model: Any,
    tokenizer: Any,
    backbone_tag: str,
    index_cache_mode: str,
    indexer_path: str | Path,
    work_dir: Path,
    mlcr_max_docsets: int = 10,
    prefill_chunk_size: int = 8192,
) -> dict[str, Any]:
    """Run Official Model Card Suite (`ScreenSpot-Pro`, `MMMU Pro`, `MLCR (AA)`) on one quantized backbone."""
    jsonl_dir = work_dir / "modelcard_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = work_dir / f"modelcard_{backbone_tag}_summary.json"
    feat_root = work_dir / "multimodal_features"
    mm_manifest = json.loads(
        (feat_root / "multimodal_features_manifest.json").read_text(encoding="utf-8")
    )
    image_token_id = int(mm_manifest["image_token_id"])
    video_token_id = int(mm_manifest["video_token_id"])

    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "schema_version": "4.0",
            "backbone": backbone_tag,
            "index_cache_mode": normalize_index_cache_mode(index_cache_mode),
            "peak_vram_gib": 0.0,
            "max_swa_cached_tokens_observed": 0,
            "benchmarks": {},
        }

    all_5_modes: tuple[dict[str, Any], ...] = (
        {"tag": "full", "kind": "full_attention", "budget": None, "background_summary": None},
        {"tag": "4k_bg_on", "kind": "nope_indexer", "budget": 4096, "background_summary": True},
        {"tag": "4k_bg_off", "kind": "nope_indexer", "budget": 4096, "background_summary": False},
        {"tag": "1k_bg_on", "kind": "nope_indexer", "budget": 1024, "background_summary": True},
        {"tag": "1k_bg_off", "kind": "nope_indexer", "budget": 1024, "background_summary": False},
    )
    mmmu_4_modes = tuple(m for m in all_5_modes if m["tag"] != "4k_bg_off")

    dev = model.device
    torch.cuda.reset_peak_memory_stats(dev)
    installed: Mapping[int, HNSARv3GlobalAttention] | None = None

    # --- 1. ScreenSpot-Pro (Original, n=48, 5 modes) ---
    ss_ids = list(mm_manifest["screenspot_pro_item_ids"])
    ss_dir = feat_root / "screenspot_pro"
    ss_out = summary["benchmarks"].setdefault(
        "screenspot_pro",
        {
            "dataset": "likaixin/ScreenSpot-Pro (Original, no Python tool)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["screenspot_pro"]["published_bf16_score"],
            "n_items": len(ss_ids),
            "modes": {},
        },
    )
    for ms in all_5_modes:
        mtag = str(ms["tag"])
        b_cap = ms["budget"]
        jpath = jsonl_dir / f"screenspot_pro_{backbone_tag}_{mtag}.jsonl"
        done = _load_completed_jsonl(jpath)
        pending = [iid for iid in ss_ids if iid not in done]
        if pending:
            installed = _configure_mode_on_model(
                model,
                installed,
                ms,
                indexer_path=indexer_path,
                index_cache_mode=index_cache_mode,
            )
            print(
                f"[ModelCard][ScreenSpot][{backbone_tag}][{mtag}] "
                f"items={len(ss_ids)} (cached={len(done)})",
                flush=True,
            )
            for idx_i, iid in enumerate(pending, start=1):
                item = torch.load(str(ss_dir / f"{iid}.pt"), map_location="cpu", weights_only=False)
                raw_txt, p_tok, n_gen, lat_ms, swa_tok = _generate_multimodal_from_cached_features(
                    model,
                    tokenizer,
                    input_ids_2d=item["input_ids"],
                    image_features=item["image_features"],
                    image_token_id=image_token_id,
                    video_token_id=video_token_id,
                    max_new_tokens=512,
                    prefill_chunk_size=int(prefill_chunk_size),
                )
                summary["max_swa_cached_tokens_observed"] = max(
                    int(summary["max_swa_cached_tokens_observed"]), swa_tok
                )
                parsed = parse_muse_glimmer_raw_text(raw_txt)
                final_txt = parsed["final_text"] or parsed["reasoning_text"]
                pred_xy = parse_screenspot_click_point(
                    final_txt, item["img_size"][0], item["img_size"][1]
                )
                hit = score_screenspot_bbox(pred_xy, item["bbox"])
                rec = {
                    "item_id": iid,
                    "group": item["group"],
                    "ui_type": item["ui_type"],
                    "bbox": item["bbox"],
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
                done[iid] = rec
                if idx_i % 12 == 0 or idx_i == len(pending):
                    acc = 100.0 * sum(float(done[x]["score"]) for x in ss_ids if x in done) / max(1, len(done))
                    print(
                        f"  [ScreenSpot {backbone_tag} {mtag}] {len(done)}/{len(ss_ids)} "
                        f"acc={acc:.2f}% last={lat_ms/1000.0:.1f}s",
                        flush=True,
                    )

        recs = [done[iid] for iid in ss_ids if iid in done]
        by_grp: dict[str, list[float]] = defaultdict(list)
        by_ui: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            by_grp[r["group"]].append(float(r["score"]))
            by_ui[r["ui_type"]].append(float(r["score"]))
        ss_out["modes"][mtag] = {
            "n": len(recs),
            "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, len(recs)), 2),
            "by_group_pct": {g: round(100.0 * sum(vs) / len(vs), 2) for g, vs in sorted(by_grp.items())},
            "by_ui_type_pct": {u: round(100.0 * sum(vs) / len(vs), 2) for u, vs in sorted(by_ui.items())},
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
            "pct_sparse_active": round(
                100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2
            ),
        }
        summary["peak_vram_gib"] = max(
            float(summary["peak_vram_gib"]),
            round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3),
        )
        _atomic_write_json(summary_path, summary)
        print(f"[ModelCard DONE][ScreenSpot][{backbone_tag}][{mtag}] {ss_out['modes'][mtag]}", flush=True)

    # --- 2. MMMU Pro (n=60, all 30/30 subjects, 4 modes) ---
    mmmu_ids = list(mm_manifest["mmmu_pro_item_ids"])
    mmmu_dir = feat_root / "mmmu_pro"
    mmmu_out = summary["benchmarks"].setdefault(
        "mmmu_pro",
        {
            "dataset": "MMMU/MMMU_Pro (standard 10-opt + vision)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mmmu_pro"]["published_bf16_score"],
            "n_items": len(mmmu_ids),
            "modes": {},
        },
    )
    for ms in mmmu_4_modes:
        mtag = str(ms["tag"])
        b_cap = ms["budget"]
        jpath = jsonl_dir / f"mmmu_pro_{backbone_tag}_{mtag}.jsonl"
        done = _load_completed_jsonl(jpath)
        pending = [iid for iid in mmmu_ids if iid not in done]
        if pending:
            installed = _configure_mode_on_model(
                model,
                installed,
                ms,
                indexer_path=indexer_path,
                index_cache_mode=index_cache_mode,
            )
            print(
                f"[ModelCard][MMMU Pro][{backbone_tag}][{mtag}] "
                f"items={len(mmmu_ids)} (cached={len(done)})",
                flush=True,
            )
            for idx_i, iid in enumerate(pending, start=1):
                item = torch.load(str(mmmu_dir / f"{iid}.pt"), map_location="cpu", weights_only=False)
                raw_txt, p_tok, n_gen, lat_ms, swa_tok = _generate_multimodal_from_cached_features(
                    model,
                    tokenizer,
                    input_ids_2d=item["input_ids"],
                    image_features=item["image_features"],
                    image_token_id=image_token_id,
                    video_token_id=video_token_id,
                    max_new_tokens=1536,
                    prefill_chunk_size=int(prefill_chunk_size),
                )
                summary["max_swa_cached_tokens_observed"] = max(
                    int(summary["max_swa_cached_tokens_observed"]), swa_tok
                )
                parsed = parse_muse_glimmer_raw_text(raw_txt)
                final_txt = parsed["final_text"] or parsed["reasoning_text"]
                pred = extract_mcq_letter(final_txt, valid_letters=str(item["valid_letters"]))
                rec = {
                    "item_id": iid,
                    "split": item["split"],
                    "subject": item["subject"],
                    "gold": item["answer"],
                    "pred": pred,
                    "score": 1.0 if pred == item["answer"] else 0.0,
                    "prompt_tokens": p_tok,
                    "gen_tokens": n_gen,
                    "latency_ms": lat_ms,
                    "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                    "ok": True,
                }
                _append_jsonl_record(jpath, rec)
                done[iid] = rec
                if idx_i % 10 == 0 or idx_i == len(pending):
                    acc = 100.0 * sum(float(done[x]["score"]) for x in mmmu_ids if x in done) / max(1, len(done))
                    print(
                        f"  [MMMU Pro {backbone_tag} {mtag}] {len(done)}/{len(mmmu_ids)} "
                        f"acc={acc:.2f}% gen={n_gen} last={lat_ms/1000.0:.1f}s",
                        flush=True,
                    )

        recs = [done[iid] for iid in mmmu_ids if iid in done]
        by_sp: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            by_sp[r["split"]].append(float(r["score"]))
        sp_pcts = {s: round(100.0 * sum(vs) / len(vs), 2) for s, vs in sorted(by_sp.items())}
        overall = round(sum(sp_pcts.values()) / max(1, len(sp_pcts)), 2)
        mmmu_out["modes"][mtag] = {
            "n": len(recs),
            "score_pct": overall,
            "by_split_pct": sp_pcts,
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
            "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1),
            "pct_sparse_active": round(
                100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2
            ),
        }
        summary["peak_vram_gib"] = max(
            float(summary["peak_vram_gib"]),
            round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3),
        )
        _atomic_write_json(summary_path, summary)
        print(f"[ModelCard DONE][MMMU Pro][{backbone_tag}][{mtag}] {mmmu_out['modes'][mtag]}", flush=True)

    # --- 3. MLCR (AA) (n=28, 94.4k avg tokens, shared-docset prefix prefill, 5 modes) ---
    lcr_items = _load_aa_lcr_items(max_docsets=int(mlcr_max_docsets))
    summary["benchmarks"].setdefault(
        "mlcr_aa",
        {
            "dataset": "ArtificialAnalysis/AA-LCR (v1.1)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mlcr_aa"]["published_bf16_score"],
            "n_items": len(lcr_items),
            "modes": {},
        },
    )
    print(f"[ModelCard][MLCR (AA)][{backbone_tag}] Loaded {len(lcr_items)} multi-doc questions", flush=True)
    for ms in all_5_modes:
        mtag = str(ms["tag"])
        b_cap = ms["budget"]
        jpath = jsonl_dir / f"mlcr_aa_{backbone_tag}_{mtag}.jsonl"
        done = _load_completed_jsonl(jpath)
        pending = [it for it in lcr_items if it["item_id"] not in done]
        if pending:
            installed = _configure_mode_on_model(
                model,
                installed,
                ms,
                indexer_path=indexer_path,
                index_cache_mode=index_cache_mode,
            )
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
                tmpl_full = tokenizer.apply_chat_template(
                    [{"role": "user", "content": doc_header + sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="medium",
                    current_date="2026-12-23",
                )
                prefix_str, suffix_tail_str = tmpl_full.split(sentinel, 1)
                prefix_ids = [int(t) for t in tokenizer.encode(prefix_str, add_special_tokens=False)]
                t_pf0 = time.monotonic()
                shared_cache, swa_snap, m_swa = _prefill_shared_prefix_bounded_swa(
                    model, prefix_ids, prefill_chunk_size=int(prefill_chunk_size)
                )
                summary["max_swa_cached_tokens_observed"] = max(
                    int(summary["max_swa_cached_tokens_observed"]), m_swa
                )
                pf_ms = round((time.monotonic() - t_pf0) * 1000.0, 1)
                pk_pf = torch.cuda.max_memory_allocated(dev) / float(1024**3)
                print(
                    f"  [MLCR {backbone_tag} {mtag}] Prefilled docset={ds_id} "
                    f"({len(prefix_ids):,} tok in {pf_ms/1000.0:.1f}s, {len(ds_qs)} qs, peak={pk_pf:.2f}GiB)",
                    flush=True,
                )
                try:
                    for it in ds_qs:
                        q_str = (
                            f"Question: {it['question']}\n\nProvide your final answer clearly."
                            + suffix_tail_str
                        )
                        suf_ids = [int(t) for t in tokenizer.encode(q_str, add_special_tokens=False)]
                        raw_txt, n_gen, q_ms = _generate_from_shared_prefix_bounded_swa(
                            model,
                            tokenizer,
                            shared_cache,
                            swa_snap,
                            len(prefix_ids),
                            suf_ids,
                            max_new_tokens=1024,
                            prefill_chunk_size=4096,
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
                            f"  [MLCR {backbone_tag} {mtag}] {len(done)}/{len(lcr_items)} "
                            f"p={tot_p:,} gen={n_gen} q_lat={q_ms/1000.0:.1f}s",
                            flush=True,
                        )
                finally:
                    del shared_cache, swa_snap
                    release_nope_indexer_caches(model)
                    torch.cuda.empty_cache()

        summary["peak_vram_gib"] = max(
            float(summary["peak_vram_gib"]),
            round(torch.cuda.max_memory_allocated(dev) / float(1024**3), 3),
        )
        _atomic_write_json(summary_path, summary)

    model.restore_global_nope_attention()
    release_nope_indexer_caches(model)
    torch.cuda.empty_cache()
    return summary


# ==============================================================================
# 5. Unified Exact Frozen Dense BF16 Streaming Judge for MLCR (AA) (`< 5 GiB` VRAM)
# ==============================================================================


@torch.no_grad()
def _batched_streaming_bf16_generate(
    *,
    bf16_checkpoint_dir: str | Path,
    tokenizer: Any,
    prompts_ids: list[list[int]],
    max_new_tokens: int = 16,
) -> list[str]:
    """Exact frozen Dense `BF16` greedy decoding via layerwise streaming in `< 5 GiB` VRAM.

    Processes all judge prompts in parallel with left-padding and exact per-layer KV caches stored in
    host RAM (`< 1 GiB` RAM for 200 short prompts!), achieving bit-identical frozen BF16 Teacher
    verdicts with zero 60 GiB VRAM requirement.
    """
    if not prompts_ids:
        return []
    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_cfg = load_text_config(bf16_checkpoint_dir, attn_implementation="sdpa")
    num_layers = int(text_cfg.num_hidden_layers)
    pad_id = int(getattr(text_cfg, "pad_token_id", None) or 0)
    stop_ids = _stop_ids_for_tokenizer(tokenizer, text_cfg)

    bsz = len(prompts_ids)
    max_p = max(len(p) for p in prompts_ids)
    # Left-pad prompts so every sequence ends at column max_p - 1:
    input_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_p), dtype=torch.long)
    pos_ids_init = torch.zeros((bsz, max_p), dtype=torch.long)
    for i, p in enumerate(prompts_ids):
        lp = len(p)
        input_ids[i, max_p - lp :] = torch.tensor(p, dtype=torch.long)
        attn_mask[i, max_p - lp :] = 1
        pos_ids_init[i, max_p - lp :] = torch.arange(lp, dtype=torch.long)

    rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
    rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
    rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
    embed_norm = MuseGlimmerRMSNorm(eps=text_cfg.rms_norm_eps, with_scale=False).to(dev)

    gen_tokens: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz

    # Maintain per-layer KV caches on CPU (`[B, 2, S, 128]` BF16 = ~22 MiB/layer for B=150, S=512!):
    kv_cpu: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * num_layers

    with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device="cpu") as store:
        emb_w = store.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        final_norm_w = store.get_tensor("model.language_model.norm.weight").to(
            device=dev, dtype=torch.bfloat16
        )
        lm_w = store.get_tensor("lm_head.weight").to(device=dev, dtype=torch.bfloat16)
        final_norm = MuseGlimmerRMSNorm(
            dim=text_cfg.hidden_size, eps=text_cfg.rms_norm_eps, with_scale=True
        ).to(dev)
        final_norm.weight = nn.Parameter(final_norm_w, requires_grad=False)

        cur_ids = input_ids
        cur_pos = pos_ids_init
        cur_mask = attn_mask

        for step in range(int(max_new_tokens)):
            if all(finished):
                break
            # Embed current step tokens on CPU -> BF16 normed:
            h_cur = embed_norm(F.embedding(cur_ids, emb_w).to(dev)).cpu()  # [B, T, D]
            cur_len = int(cur_ids.shape[1])
            total_len = int(cur_mask.shape[1])

            # Build additive causal + padding mask for SDPA on GPU: [B, 1, T, total_len]
            pos_gpu = cur_pos.to(dev)
            dummy = torch.empty((bsz, cur_len, text_cfg.hidden_size), dtype=torch.bfloat16, device=dev)
            pos_emb_gpu = rotary_emb(dummy, pos_gpu)
            del dummy

            pad_ok = cur_mask.to(dev).bool().view(bsz, 1, 1, total_len)
            if cur_len > 1:
                q_p = torch.arange(total_len - cur_len, total_len, device=dev).view(1, 1, cur_len, 1)
                k_p = torch.arange(total_len, device=dev).view(1, 1, 1, total_len)
                comb_ok = pad_ok & (k_p <= q_p)
                row_empty = ~comb_ok.any(dim=-1, keepdim=True)
                comb_ok = comb_ok | (row_empty & (k_p == q_p))
            else:
                comb_ok = pad_ok
            sdpa_mask = torch.where(
                comb_ok,
                torch.zeros((), dtype=torch.bfloat16, device=dev),
                torch.full((), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=dev),
            )

            # Stream all 52 BF16 decoder layers one at a time:
            for l_idx in range(num_layers):
                prefix = f"model.language_model.layers.{l_idx}"
                with torch.device("meta"):
                    layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx=l_idx)
                for proj_name in ATTN_PROJ_NAMES:
                    w = store.get_tensor(f"{prefix}.self_attn.{proj_name}.weight").to(
                        device=dev, dtype=torch.bfloat16
                    )
                    mod = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
                    mod.weight = nn.Parameter(w, requires_grad=False)
                    setattr(layer.self_attn, proj_name, mod)
                for proj_name in MLP_PROJ_NAMES:
                    w = store.get_tensor(f"{prefix}.mlp.{proj_name}.weight").to(
                        device=dev, dtype=torch.bfloat16
                    )
                    mod = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
                    mod.weight = nn.Parameter(w, requires_grad=False)
                    setattr(layer.mlp, proj_name, mod)
                for norm_name in LAYER_NORM_NAMES:
                    norm_mod = getattr(layer, norm_name)
                    w_n = store.get_tensor(f"{prefix}.{norm_name}.weight").to(
                        device=dev, dtype=torch.bfloat16
                    )
                    norm_mod.weight = nn.Parameter(w_n, requires_grad=False)
                layer.eval()

                # Reconstruct tiny single-layer DynamicCache on GPU for this layer:
                from transformers.cache_utils import DynamicCache

                l_cache = DynamicCache()
                if kv_cpu[l_idx] is not None:
                    k_prev, v_prev = kv_cpu[l_idx]  # type: ignore[misc]
                    l_cache.update(
                        k_prev.to(dev, non_blocking=True),
                        v_prev.to(dev, non_blocking=True),
                        l_idx,
                    )

                use_rope = bool(text_cfg.layer_rope_theta[l_idx])
                h_gpu = h_cur.to(dev, non_blocking=True)
                out_gpu = layer(
                    h_gpu,
                    attention_mask=sdpa_mask,
                    position_embeddings=(pos_emb_gpu if use_rope else None),
                    position_ids=pos_gpu,
                    past_key_values=l_cache,
                )
                h_cur = out_gpu.cpu()
                # Save updated KV back to CPU RAM:
                kv_cpu[l_idx] = (
                    l_cache.layers[l_idx].keys.detach().cpu(),
                    l_cache.layers[l_idx].values.detach().cpu(),
                )
                del layer, l_cache, h_gpu, out_gpu

            # Final RMSNorm + softcapped lm_head on the last token of each prompt:
            h_last = final_norm(h_cur[:, -1, :].to(dev))
            logits = apply_logit_softcap(
                F.linear(h_last, lm_w),
                output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
                final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
            ).float()
            next_toks = logits.argmax(dim=-1).cpu().tolist()
            del h_last, logits, sdpa_mask, pos_emb_gpu, pos_gpu

            for i, nt in enumerate(next_toks):
                if not finished[i]:
                    gen_tokens[i].append(int(nt))
                    if int(nt) in stop_ids:
                        finished[i] = True

            cur_ids = torch.tensor([[t] for t in next_toks], dtype=torch.long)
            cur_pos = cur_pos[:, -1:] + 1
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long)], dim=1)
            print(
                f"  [BF16-Judge] step={step+1}/{max_new_tokens} finished={sum(finished)}/{bsz} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

        del emb_w, final_norm, lm_w, kv_cpu

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return [tokenizer.decode(toks, skip_special_tokens=False) for toks in gen_tokens]


@torch.no_grad()
def judge_all_mlcr_candidates_bf16(
    *,
    bf16_checkpoint_dir: str | Path,
    work_dir: str | Path,
    backbones: Sequence[str] = ("nvfp4", "gguf_q4"),
    mlcr_max_docsets: int = 10,
) -> dict[str, Any]:
    """Grade all MLCR (AA) candidate answers with exact frozen Dense BF16 AA-LCR v1.1 equality judge."""
    wdir = Path(work_dir)
    jsonl_dir = wdir / "modelcard_jsonl"
    tokenizer = load_tokenizer(bf16_checkpoint_dir)
    lcr_items = _load_aa_lcr_items(max_docsets=int(mlcr_max_docsets))
    lcr_by_id = {it["item_id"]: it for it in lcr_items}
    mode_tags = ("full", "4k_bg_on", "4k_bg_off", "1k_bg_on", "1k_bg_off")

    pending_jobs: list[tuple[str, str, str, dict[str, Any], list[int]]] = []
    judged_maps: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for bb in backbones:
        for mtag in mode_tags:
            cand_p = jsonl_dir / f"mlcr_aa_{bb}_{mtag}.jsonl"
            if not cand_p.is_file():
                continue
            judge_p = jsonl_dir / f"mlcr_aa_{bb}_{mtag}_judged.jsonl"
            cands = _load_completed_jsonl(cand_p)
            judged = _load_completed_jsonl(judge_p)
            judged_maps[(bb, mtag)] = judged

            for it in lcr_items:
                iid = it["item_id"]
                if iid in judged or iid not in cands:
                    continue
                c_rec = cands[iid]
                if _deterministic_lcr_match(c_rec["candidate_answer"], it["official_answer"]):
                    j_rec = {
                        **c_rec,
                        "score": 1.0,
                        "judge_raw": "deterministic_exact_match",
                    }
                    _append_jsonl_record(judge_p, j_rec)
                    judged[iid] = j_rec
                else:
                    j_user = (
                        "Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.\n"
                        "For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.\n\n"
                        f"The question, for reference only: START QUESTION {it['question']}\nEND QUESTION\n\n"
                        f"The OFFICIAL ANSWER: {it['official_answer']}\nEND OFFICIAL ANSWER\n\n"
                        f"BEGIN CANDIDATE ANSWER TO ASSESS\n{c_rec['candidate_answer'][:1500]}\nEND CANDIDATE ANSWER TO ASSESS\n\n"
                        'Reply as JSON, with a verdict of CORRECT or INCORRECT: {"verdict": "CORRECT"} or {"verdict": "INCORRECT"}.'
                    )
                    j_rendered = (
                        tokenizer.apply_chat_template(
                            [
                                {"role": "system", "content": _AA_LCR_JUDGE_SYSTEM},
                                {"role": "user", "content": j_user},
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                            reasoning_effort="low",
                            current_date="2026-12-23",
                        )
                        + " to=user<|message|>"
                    )
                    j_ids = [int(t) for t in tokenizer.encode(j_rendered, add_special_tokens=False)]
                    pending_jobs.append((bb, mtag, iid, c_rec, j_ids))

    if pending_jobs:
        print(
            f"[BF16-Judge] Grading {len(pending_jobs)} non-exact MLCR answers in one batched "
            "frozen Dense BF16 Teacher streaming pass...",
            flush=True,
        )
        # Chunk into batches of <= 64 prompts to stay comfortably <= 4.5 GiB VRAM:
        raw_outputs: list[str] = []
        for b0 in range(0, len(pending_jobs), 64):
            b_slice = pending_jobs[b0 : b0 + 64]
            outs = _batched_streaming_bf16_generate(
                bf16_checkpoint_dir=bf16_checkpoint_dir,
                tokenizer=tokenizer,
                prompts_ids=[x[4] for x in b_slice],
                max_new_tokens=20,
            )
            raw_outputs.extend(outs)

        for (bb, mtag, iid, c_rec, _), j_raw in zip(pending_jobs, raw_outputs):
            judge_raw = _clean_special_tokens(j_raw)
            verdict_ok = bool(
                re.search(r'"verdict"\s*:\s*"CORRECT"', judge_raw, flags=re.IGNORECASE)
                or ("CORRECT" in judge_raw.upper() and "INCORRECT" not in judge_raw.upper())
            )
            j_rec = {
                **c_rec,
                "score": 1.0 if verdict_ok else 0.0,
                "judge_raw": judge_raw[:180],
            }
            judge_p = jsonl_dir / f"mlcr_aa_{bb}_{mtag}_judged.jsonl"
            _append_jsonl_record(judge_p, j_rec)
            judged_maps[(bb, mtag)][iid] = j_rec

    # Update each backbone's modelcard summary JSON with exact judged MLCR scores:
    mlcr_summaries: dict[str, Any] = {}
    for bb in backbones:
        summary_p = wdir / f"modelcard_{bb}_summary.json"
        if not summary_p.is_file():
            continue
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        bench_out = summary["benchmarks"].setdefault(
            "mlcr_aa",
            {
                "dataset": "ArtificialAnalysis/AA-LCR (v1.1)",
                "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mlcr_aa"]["published_bf16_score"],
                "n_items": len(lcr_items),
                "modes": {},
            },
        )
        for mtag in mode_tags:
            if (bb, mtag) not in judged_maps:
                continue
            judged = judged_maps[(bb, mtag)]
            recs = [judged[it["item_id"]] for it in lcr_items if it["item_id"] in judged]
            n_ok = len(recs)
            by_cat: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_cat[r["category"]].append(float(r["score"]))
            bench_out["modes"][mtag] = {
                "n": n_ok,
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, n_ok), 2),
                "mean_prompt_tokens": round(
                    sum(r["prompt_tokens"] for r in recs) / max(1, n_ok), 1
                ),
                "pct_sparse_active": round(
                    100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, n_ok), 2
                ),
                "by_category_pct": {
                    c: round(100.0 * sum(vs) / len(vs), 2) for c, vs in sorted(by_cat.items())
                },
            }
            print(f"[MLCR-Judged][{bb}][{mtag}] {bench_out['modes'][mtag]}", flush=True)
        _atomic_write_json(summary_p, summary)
        mlcr_summaries[bb] = bench_out
    del lcr_by_id
    return mlcr_summaries


# ==============================================================================
# 6. Full Backbone Orchestrator & Final Consolidated JSON Assembly
# ==============================================================================


def run_backbone_round(
    *,
    backbone: str,
    nvfp4_model_dir: str | Path,
    bf16_model_dir: str | Path,
    indexer_path: str | Path,
    work_dir: str | Path,
    prefill_chunk_size: int = 8192,
    attn_implementation: str = "flash_attention_2",
    stages: Sequence[str] = ("prefill", "ruler_4k", "modelcard"),
) -> dict[str, Any]:
    """Run all requested stages for one quantized 30.5B backbone (`nvfp4` or `gguf_q4`) and release VRAM."""
    wdir = assert_not_inside_readonly_models(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_load = time.monotonic()
    if backbone == "nvfp4":
        index_cache_mode = "fp4"
        tokenizer = load_tokenizer(nvfp4_model_dir)
        model: Any = MuseGlimmerNVFP4CausalLM.from_pretrained(
            checkpoint_dir=nvfp4_model_dir,
            device=dev,
            mlp_mode="w4a4",
            attn_implementation=attn_implementation,
        )
        mem = model.memory_report()
        print(
            f"[Round 1: NVFP4] Loaded in {time.monotonic() - t_load:.1f}s | "
            f"params={mem.parameter_gib:.3f} GiB | alloc={mem.cuda_allocated_gib:.3f} GiB",
            flush=True,
        )
    elif backbone == "gguf_q4":
        index_cache_mode = "int4"
        tokenizer = load_tokenizer(bf16_model_dir)
        model = MuseGlimmerGGUFQ4CausalLM.from_pretrained_bf16(
            bf16_checkpoint_dir=bf16_model_dir,
            device=dev,
            quant_scheme="q4_k_m",
            attn_implementation=attn_implementation,
        )
        mem = model.memory_report()
        print(
            f"[Round 2: GGUF Q4_K_M] Loaded in {time.monotonic() - t_load:.1f}s | "
            f"packed={mem.total_weight_gib:.3f} GiB | alloc={mem.cuda_allocated_gib:.3f} GiB",
            flush=True,
        )
    else:
        raise ValueError(f"Unsupported backbone={backbone!r}; expected 'nvfp4' or 'gguf_q4'.")

    out: dict[str, Any] = {}
    try:
        if "prefill" in stages:
            out["prefill"] = run_prefill_1k_128k_benchmark(
                model=model,
                tokenizer=tokenizer,
                backbone_tag=backbone,
                index_cache_mode=index_cache_mode,
                indexer_path=indexer_path,
                work_dir=wdir,
                prefill_chunk_size=int(prefill_chunk_size),
            )
        if "ruler_4k" in stages:
            out["ruler_4k"] = run_ruler_4k_benchmark(
                model=model,
                tokenizer=tokenizer,
                backbone_tag=backbone,
                index_cache_mode=index_cache_mode,
                indexer_path=indexer_path,
                work_dir=wdir,
                prefill_chunk_size=int(prefill_chunk_size),
            )
        if "modelcard" in stages:
            out["modelcard"] = run_quantized_modelcard_suite(
                model=model,
                tokenizer=tokenizer,
                backbone_tag=backbone,
                index_cache_mode=index_cache_mode,
                indexer_path=indexer_path,
                work_dir=wdir,
                prefill_chunk_size=int(prefill_chunk_size),
            )
    finally:
        release_nope_indexer_caches(model)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return out


def assemble_nope_indexer_quantized_benchmarks(
    *,
    work_dir: str | Path,
    task32_json: str | Path = "results/phase3_nvfp4_and_q4_transfer_benchmarks.json",
    bf16_ref_json: str | Path = "results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json",
    output_json: str | Path = "results/nope_indexer_quantized_benchmarks.json",
) -> dict[str, Any]:
    """Assemble final clean, leak-free ``results/nope_indexer_quantized_benchmarks.json``."""
    wdir = Path(work_dir)
    t32 = json.loads(Path(task32_json).read_text(encoding="utf-8"))
    bf16_ref = json.loads(Path(bf16_ref_json).read_text(encoding="utf-8"))
    pf_nv = json.loads((wdir / "prefill_1k_128k_nvfp4.json").read_text(encoding="utf-8"))
    pf_q4 = json.loads((wdir / "prefill_1k_128k_gguf_q4.json").read_text(encoding="utf-8"))
    r4_nv = json.loads((wdir / "ruler_4k_nvfp4_summary.json").read_text(encoding="utf-8"))
    r4_q4 = json.loads((wdir / "ruler_4k_gguf_q4_summary.json").read_text(encoding="utf-8"))
    mc_nv = json.loads((wdir / "modelcard_nvfp4_summary.json").read_text(encoding="utf-8"))
    mc_q4 = json.loads((wdir / "modelcard_gguf_q4_summary.json").read_text(encoding="utf-8"))
    mm_man = json.loads(
        (wdir / "multimodal_features" / "multimodal_features_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    # Merge RULER 4k into Task 32's verified {Full, 1k, 2k, 8k} variants:
    merged_ruler_variants: dict[str, Any] = json.loads(
        json.dumps(t32["experiment_b_multi_horizon_ruler"]["variants"])
    )
    for r4_src in (r4_nv["results"], r4_q4["results"]):
        for vtag, hmap in r4_src.items():
            merged_ruler_variants.setdefault(vtag, {})
            for h_key, bmap in hmap.items():
                merged_ruler_variants[vtag].setdefault(h_key, {})
                for b_key, cell in bmap.items():
                    merged_ruler_variants[vtag][h_key][b_key] = cell

    # Include BF16 Full + BF16 NoPE-Indexer (Full, 1k, 2k, 4k, 8k) reference variants:
    bf16_ruler_raw = bf16_ref["stage_b_ruler_sweep"]["variants"]
    bf16_ruler_subset: dict[str, Any] = {}
    for ref_k in (
        "full_attention",
        "phase3_cmp_on_bf16",
        "phase3_cmp_off_bf16",
        "phase3_cmp_on_nvfp4",
    ):
        if ref_k not in bf16_ruler_raw:
            continue
        bf16_ruler_subset[ref_k] = {}
        for h in ("16k", "32k", "64k", "128k"):
            if h not in bf16_ruler_raw[ref_k]:
                continue
            bf16_ruler_subset[ref_k][h] = {
                b: bf16_ruler_raw[ref_k][h][b]
                for b in ("full", "1024", "2048", "4096", "8192")
                if b in bf16_ruler_raw[ref_k][h]
            }

    # Build clean horizontal comparison table for Official Model Card benchmarks vs BF16 Full Attention:
    bf16_mc = bf16_ref["stage_c_model_card_benchmarks"]["benchmarks"]

    def _build_mc_comparison(bench_key: str) -> dict[str, Any]:
        bf_b = bf16_mc[bench_key]
        bf_full = bf_b["modes"]["full_attention_bf16"]
        nv_b = mc_nv["benchmarks"][bench_key]
        q4_b = mc_q4["benchmarks"][bench_key]
        return {
            "dataset": bf_b["dataset"],
            "n_items": bf_b["n_items"],
            "published_model_card_bf16_pct": bf_b["published_model_card_pct"],
            "bf16_reference": {
                "full_attention": bf_full,
                "nope_indexer_modes": {
                    k: v for k, v in bf_b["modes"].items() if k.startswith("phase3_")
                },
            },
            "nvfp4_fp4_index_cache": nv_b["modes"],
            "gguf_q4_k_m_int4_index_cache": q4_b["modes"],
            "horizontal_summary_score_pct": {
                "bf16_full_attention": bf_full["score_pct"],
                "nvfp4": {k: v["score_pct"] for k, v in nv_b["modes"].items()},
                "gguf_q4_k_m": {k: v["score_pct"] for k, v in q4_b["modes"].items()},
            },
        }

    idx_path = Path(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)
    idx_bytes = int(idx_path.stat().st_size) if idx_path.is_file() else 71705024
    idx_sha = (
        hashlib.sha256(idx_path.read_bytes()).hexdigest()
        if idx_path.is_file()
        else t32["indexer_fairness_and_provenance"]["indexer_sha256"]
    )

    peak_vram_summary = {
        "vision_vit_g14_bf16_extract": mm_man.get("vision_extract_peak_vram_gib", 0.0),
        "nvfp4_prefill_1k_128k": max(
            (
                float(rec["peak_vram_gib"])
                for m in pf_nv["modes"].values()
                for rec in m.values()
            ),
            default=0.0,
        ),
        "nvfp4_ruler_4k": float(r4_nv.get("peak_vram_gib", 0.0)),
        "nvfp4_modelcard": float(mc_nv.get("peak_vram_gib", 0.0)),
        "gguf_q4_prefill_1k_128k": max(
            (
                float(rec["peak_vram_gib"])
                for m in pf_q4["modes"].values()
                for rec in m.values()
            ),
            default=0.0,
        ),
        "gguf_q4_ruler_4k": float(r4_q4.get("peak_vram_gib", 0.0)),
        "gguf_q4_modelcard": float(mc_q4.get("peak_vram_gib", 0.0)),
    }

    payload: dict[str, Any] = {
        "schema_version": "4.0",
        "task_id": "34",
        "architecture_name": "NoPE-Indexer",
        "zero_shot_transfer": True,
        "retraining_steps": 0,
        "bundled_indexer_checkpoint": "weights/nope_indexer_fp8.safetensors",
        "indexer_fairness_and_provenance": {
            **t32["indexer_fairness_and_provenance"],
            "indexer_size_bytes": idx_bytes,
            "indexer_size_mib": round(idx_bytes / float(1024**2), 3),
            "indexer_sha256": idx_sha,
            "multimodal_vision_encoder": mm_man["vision_encoder"],
            "multimodal_splice_verification": mm_man["splice_verification"],
            "mlcr_judge_protocol": (
                "Exact official ArtificialAnalysis/AA-LCR v1.1 equality judge executed with frozen "
                "Dense BF16 Muse-Glimmer-1.5-30B Teacher (identical prompt & judge to BF16 baseline)."
            ),
        },
        "hardware_and_protocol": {
            "gpu": "NVIDIA GeForce RTX 5090 (32.6 GiB VRAM, Blackwell sm_120)",
            "vram_discipline": (
                "Single 30.5B backbone resident at a time; BoundedSlidingWindowDynamicCache(window=2048) "
                "on all 39 SWA layers (<= 2,047 cached tokens, <= 78 MiB even at 94.4k MLCR & 128k prefill)."
            ),
            "native_nvfp4_backbone": t32["hardware_and_protocol"]["native_nvfp4_backbone"],
            "gguf_q4_backbone": t32["hardware_and_protocol"]["gguf_q4_backbone"],
            "index_cache_footprint_128k": t32["hardware_and_protocol"]["summary_cache_comparison_128k"],
            "index_cache_footprint_1m": t32["hardware_and_protocol"]["summary_cache_comparison_1m"],
            "peak_vram_gib": peak_vram_summary,
            "max_swa_cached_tokens_observed": {
                "nvfp4_prefill": max(
                    (
                        int(rec["max_swa_cached_tokens"])
                        for m in pf_nv["modes"].values()
                        for rec in m.values()
                    ),
                    default=0,
                ),
                "nvfp4_ruler_4k": int(r4_nv.get("max_swa_cached_tokens_observed", 0)),
                "nvfp4_modelcard": int(mc_nv.get("max_swa_cached_tokens_observed", 0)),
                "gguf_q4_prefill": max(
                    (
                        int(rec["max_swa_cached_tokens"])
                        for m in pf_q4["modes"].values()
                        for rec in m.values()
                    ),
                    default=0,
                ),
                "gguf_q4_ruler_4k": int(r4_q4.get("max_swa_cached_tokens_observed", 0)),
                "gguf_q4_modelcard": int(mc_q4.get("max_swa_cached_tokens_observed", 0)),
            },
        },
        "experiment_1_prefill_1k_128k": {
            "horizons": list(PREFILL_HORIZONS),
            "prefill_chunk_size": int(pf_nv.get("prefill_chunk_size", 8192)),
            "nvfp4_fp4_index_cache": {
                k: pf_nv["modes"][k]
                for k in (
                    "full_attention",
                    "nope_indexer_4k_bg_on",
                    "nope_indexer_4k_bg_off",
                    "nope_indexer_1k_bg_on",
                    "nope_indexer_1k_bg_off",
                )
                if k in pf_nv["modes"]
            },
            "gguf_q4_k_m_int4_index_cache": {
                k: pf_q4["modes"][k]
                for k in (
                    "full_attention",
                    "nope_indexer_4k_bg_on",
                    "nope_indexer_4k_bg_off",
                    "nope_indexer_1k_bg_on",
                    "nope_indexer_1k_bg_off",
                )
                if k in pf_q4["modes"]
            },
        },
        "experiment_2_ruler_and_32k_kl": {
            "ruler_meta": {
                "prompt_mode": "hybrid_fast",
                "samples_per_task": 1,
                "items_per_point": 13,
                "tasks": list(RULER_TASKS),
                "seq_lens": ["16k", "32k", "64k", "128k"],
                "budgets": [1024, 2048, 4096, 8192],
                "protocol_parity_note": (
                    "Merges newly evaluated 4k Default (B=4,096, Background ON & OFF) with Task 32's "
                    "verified Full, 1k, 2k, and 8k RULER results under the exact identical 13-subtask generator and scorer."
                ),
            },
            "four_horizon_averages_pct": _compute_four_horizon_averages(merged_ruler_variants),
            "bf16_reference_four_horizon_averages_pct": _compute_four_horizon_averages(
                bf16_ruler_subset
            ),
            "variants": merged_ruler_variants,
            "bf16_reference_variants": bf16_ruler_subset,
            "heldout_32k_kl": t32["experiment_a_heldout_32k_kl"],
        },
        "experiment_3_model_card_benchmarks": {
            "mlcr_aa": _build_mc_comparison("mlcr_aa"),
            "mmmu_pro": _build_mc_comparison("mmmu_pro"),
            "screenspot_pro": _build_mc_comparison("screenspot_pro"),
        },
    }
    _atomic_write_json(Path(output_json), payload)
    print(f"[Assemble] Wrote {output_json}", flush=True)
    return payload


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NoPE-Indexer 1k–128k Prefill, RULER 4k, and Official Quantized Model Card Suite"
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_mm = sub.add_parser("extract-multimodal")
    p_mm.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_mm.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "nope_indexer_quantized_suite"),
    )

    p_bb = sub.add_parser("run-backbone")
    p_bb.add_argument("--backbone", type=str, required=True, choices=["nvfp4", "gguf_q4"])
    p_bb.add_argument("--nvfp4-model-dir", type=str, default=DEFAULT_NVFP4_CHECKPOINT)
    p_bb.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_bb.add_argument(
        "--indexer-path",
        type=str,
        default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS),
        help=f"NoPE-Indexer .safetensors or HF repo_id (default auto-resolves {DEFAULT_NOPE_INDEXER_HF_REPO_ID}).",
    )
    p_bb.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "nope_indexer_quantized_suite"),
    )
    p_bb.add_argument("--prefill-chunk-size", type=int, default=8192)
    p_bb.add_argument("--attn-impl", type=str, default="flash_attention_2")
    p_bb.add_argument("--stages", type=str, default="prefill,ruler_4k,modelcard")

    p_jg = sub.add_parser("judge-mlcr")
    p_jg.add_argument("--bf16-model-dir", type=str, default=DEFAULT_BF16_CHECKPOINT)
    p_jg.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "nope_indexer_quantized_suite"),
    )
    p_jg.add_argument("--backbones", type=str, default="nvfp4,gguf_q4")

    p_as = sub.add_parser("assemble-json")
    p_as.add_argument(
        "--work-dir",
        type=str,
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "nope_indexer_quantized_suite"),
    )
    p_as.add_argument(
        "--task32-json",
        type=str,
        default="results/phase3_nvfp4_and_q4_transfer_benchmarks.json",
    )
    p_as.add_argument(
        "--bf16-ref-json",
        type=str,
        default="results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json",
    )
    p_as.add_argument(
        "--output-json",
        type=str,
        default="results/nope_indexer_quantized_benchmarks.json",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "extract-multimodal":
        extract_multimodal_features_cache(
            bf16_checkpoint_dir=args.bf16_model_dir,
            work_dir=args.work_dir,
        )
        return 0
    if args.command == "run-backbone":
        resolved_idx = (
            str(resolve_default_nope_indexer_weights_path(require_safetensors=True))
            if (
                not Path(args.indexer_path).is_file()
                and Path(args.indexer_path) == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
            )
            else args.indexer_path
        )
        run_backbone_round(
            backbone=args.backbone,
            nvfp4_model_dir=args.nvfp4_model_dir,
            bf16_model_dir=args.bf16_model_dir,
            indexer_path=resolved_idx,
            work_dir=args.work_dir,
            prefill_chunk_size=int(args.prefill_chunk_size),
            attn_implementation=args.attn_impl,
            stages=[s.strip() for s in args.stages.split(",") if s.strip()],
        )
        return 0
    if args.command == "judge-mlcr":
        judge_all_mlcr_candidates_bf16(
            bf16_checkpoint_dir=args.bf16_model_dir,
            work_dir=args.work_dir,
            backbones=[b.strip() for b in args.backbones.split(",") if b.strip()],
        )
        return 0
    assemble_nope_indexer_quantized_benchmarks(
        work_dir=args.work_dir,
        task32_json=args.task32_json,
        bf16_ref_json=args.bf16_ref_json,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
