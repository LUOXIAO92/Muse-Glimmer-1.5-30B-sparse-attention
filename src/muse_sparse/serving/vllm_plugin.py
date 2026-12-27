"""Native vLLM V1 sparse-attention general plugin for Muse-Glimmer-1.5-30B-NVFP4.

Entry point registered in ``pyproject.toml``::

    [project.entry-points."vllm.general_plugins"]
    muse_sparse = "muse_sparse.serving.vllm_plugin:register_vllm_sparse_plugin"

Architecture & vLLM V1 Integration Invariants:
1. Hooks **only** the 13 Global NoPE (`32Q:2KV`, `head_dim=128`, `qk_norm=3.87`, `output_gate_proj`)
   layers ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`` when ``MUSE_SPARSE_ENABLE=1``,
   leaving all 39 ``sliding_attention`` (`window = 2048`, RoPE) layers untouched on ``vLLM``'s
   native FlashAttention / FlashInfer sliding-window path.
2. Compatible with ``vLLM V1`` ``torch.compile`` + ``FULL_AND_PIECEWISE`` CUDAGraphs by registering
   custom op ``vllm::muse_global_sparse_attn_with_output`` in ``CompilationConfig._attention_ops``
   with ``@eager_break_during_capture``:
   - Pure decode batches (`max_query_len == 1`) execute a 100% host-sync-free static-shape Triton
     pipeline captured directly inside a single **FULL** CUDAGraph across all 52 layers (with
     zero-branch dense-vs-sparse unification when ``seq_lens[b] <= effective_budget``);
   - Prefill and mixed batches (`max_query_len > 1`) execute via ``PIECEWISE`` CUDAGraphs +
     ``FlashInfer BlockSparseAttentionWrapper``.
3. Maintains lightweight per-physical-block (`block_size = 16`) router & coarse-compression
   summaries indexed directly by ``vLLM`` physical block IDs via ``slot_mapping``, enabling:
   - Zero-overhead native ``self.attn`` passthrough during dummy profiling (`attn_metadata is None`)
     and whenever ``max_seq_len <= effective_budget``;
   - Exact ``O(N / 16)`` paged sparse decode & block-gathered BF16 TensorCore sparse prefill
     whenever ``seq_len > effective_budget`` across ``H-NSAR`` (`hnsar`),
     ``Quest-Calibrated`` (`quest_calibrated`), and ``Quest-Free`` (`quest_free`).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    DEFAULT_BUNDLED_CALIBRATED_QHEAD_JSON,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS,
    DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS,
    DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention.baseline_quest_xattention import (
    CalibratedQHeadParameters,
    Tier1BaselineConfig,
    apply_remainder_offset_scaling,
    build_tier1_prefill_block_mask,
    compute_tier1_budget_plan,
    score_xattention_blocks,
)
from ..attention.hnsar_attention import (
    HNSARConfig,
    HNSARCore,
    _masked_zscore_last_dim,
    apply_page_continuity_propagation,
    compute_hnsar_budget_plan,
)
from ..attention.hnsar_v3_nope_indexer import (
    HNSARv3Config,
    HNSARv3Core,
    _run_triton_p16_block_sparse_prefill,
    build_prefill_tile_page16_mask,
    compute_hnsar_v3_budget_plan,
    load_hnsar_v3_checkpoint,
)
from ..kv_cache.summary_quantization import (
    QuantizedSummaryTensor,
    SummaryKVMode,
    normalize_summary_kv_mode,
    quantize_dequantize_summary,
)
from ..replay.train_stage12_hnsar import load_hnsar_router_checkpoint
from ..runtime.nvfp4_linear import dequantize_nvfp4_weight
from .triton_sparse_decode import (
    StaticSparseDecodeScratch,
    run_triton_cudagraph_sparse_decode,
)
from .triton_sparse_decode_v3 import (
    run_triton_cudagraph_sparse_decode_v3,
    update_v3_subblock4_cache_static_decode,
)
from .triton_sparse_prefill import (
    run_triton_hnsar_prefill_cmp_fuse,
    run_triton_paged_block_sparse_prefill,
    run_triton_xattention_paged_scores,
    triton_update_prefill_req_summaries,
)

logger = logging.getLogger("vllm.muse_sparse")

SparseServingMode = Literal["hnsar", "hnsar_v3", "quest_calibrated", "quest_free"]
SUPPORTED_SPARSE_MODES: tuple[SparseServingMode, ...] = (
    "hnsar",
    "hnsar_v3",
    "quest_calibrated",
    "quest_free",
)
GLOBAL_NOPE_LAYER_SET: frozenset[int] = frozenset(GLOBAL_NOPE_LAYER_INDICES)

_PHASE2B_LORA_MODE_ALIASES: frozenset[str] = frozenset(
    {
        "hnsar_lora",
        "hnsar_qk_lora",
        "joint_lora_hnsar",
        "phase2b",
        "phase2b_pure_qk",
    }
)

_MODE_ALIASES: dict[str, SparseServingMode] = {
    "hnsar": "hnsar",
    "hnsar_lora": "hnsar",
    "hnsar_qk_lora": "hnsar",
    "joint_lora_hnsar": "hnsar",
    "phase2b": "hnsar",
    "phase2b_pure_qk": "hnsar",
    "stage3_hnsar": "hnsar",
    "tier2_hnsar": "hnsar",
    "hnsar_v3": "hnsar_v3",
    "nope_indexer": "hnsar_v3",
    "nope-indexer": "hnsar_v3",
    "nope_page_indexer": "hnsar_v3",
    "nope": "hnsar_v3",
    "phase3": "hnsar_v3",
    "phase3_nope": "hnsar_v3",
    "hnsar_v3_lora": "hnsar_v3",
    "quest_calibrated": "quest_calibrated",
    "quest_calib": "quest_calibrated",
    "calibrated": "quest_calibrated",
    "tier1_calibrated": "quest_calibrated",
    "tier1_calib": "quest_calibrated",
    "quest_free": "quest_free",
    "quest_training_free": "quest_free",
    "training_free": "quest_free",
    "free": "quest_free",
    "tier1_free": "quest_free",
    "tier1_training_free": "quest_free",
}

_VISION_SKIP_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "vision_adapter.",
    "vision_projection.",
    "perception_emb_norm.",
)

_RAW_VISION_TOWER_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "vision_tower.",
    "vision_encoder.",
    "model.vision_encoder.",
)

_RAW_ALL_VISION_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "vision_tower.",
    "vision_encoder.",
    "model.vision_encoder.",
    "model.vision_adapter.",
    "vision_adapter.",
    "model.vision_projection.",
    "vision_projection.",
    "model.perception_emb_norm.",
    "perception_emb_norm.",
)

_CUSTOM_OP_NAME: str = "muse_global_sparse_attn_with_output"
_CUSTOM_OP_QUALNAME: str = f"vllm::{_CUSTOM_OP_NAME}"
_CUSTOM_OP_V3_NAME: str = "muse_global_sparse_v3_attn_with_output"
_CUSTOM_OP_V3_QUALNAME: str = f"vllm::{_CUSTOM_OP_V3_NAME}"


def dequantize_mxfp8_weight(
    weight_fp8: torch.Tensor,
    weight_scale_inv_u8: torch.Tensor,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 (E4M3FN weights + E8M0 uint8 block scales per 32 weights) to ``out_dtype``."""
    rows, cols = weight_fp8.shape
    if cols % group_size != 0:
        raise ValueError(
            f"MXFP8 inner dimension {cols} must be divisible by group_size={group_size}."
        )
    exp = weight_scale_inv_u8.to(torch.int32) - 127
    ones = torch.ones_like(weight_scale_inv_u8, dtype=torch.float32)
    scale = torch.where(
        weight_scale_inv_u8 == 255,
        torch.zeros_like(ones),
        torch.ldexp(ones, exp),
    )
    deq = (
        weight_fp8.float().view(rows, cols // group_size, group_size)
        * scale.unsqueeze(-1)
    ).reshape(rows, cols)
    return deq.to(out_dtype)


def dequantize_quantized_vision_weights_stream(
    weights: Any,
    *,
    skip_vision: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Any:
    """Stream-dequantize MXFP8 and W4A16_NVFP4 vision-tower weights to ``BF16`` on load.

    * Language-model weights and already-BF16 vision weights pass through with zero buffering.
    * Quantized ``Muse-Glimmer-1.5-30B-NVFP4`` perception encoder projections (``MXFP8``
      ``attn.{q,k,v,proj}`` & ``mlp.fc2`` with ``weight_scale_inv``; ``W4A16_NVFP4`` ``mlp.fc1``
      with ``weight_scale`` + ``weight_scale_2``) are dequantized layer-by-layer into ``out_dtype``
      and immediately freed so ``MuseGlimmerVisionEncoder`` runs seamlessly in full multimodal mode.
    """
    pending_mxfp8: dict[str, dict[str, torch.Tensor]] = {}
    pending_nvfp4: dict[str, dict[str, torch.Tensor]] = {}

    for name, tensor in weights:
        if skip_vision and name.startswith(_RAW_ALL_VISION_PREFIXES):
            continue

        if not name.startswith(_RAW_VISION_TOWER_PREFIXES):
            yield name, tensor
            continue

        if name.endswith(".weight_scale_inv"):
            stem = name[: -len(".weight_scale_inv")]
            entry = pending_mxfp8.setdefault(stem, {})
            entry["weight_scale_inv"] = tensor
            if "weight" in entry:
                w_fp8 = entry["weight"]
                s_inv = entry["weight_scale_inv"]
                del pending_mxfp8[stem]
                yield (
                    f"{stem}.weight",
                    dequantize_mxfp8_weight(w_fp8, s_inv, out_dtype=out_dtype),
                )
            continue

        if name.endswith(".weight_scale"):
            stem = name[: -len(".weight_scale")]
            entry = pending_nvfp4.setdefault(stem, {})
            entry["weight_scale"] = tensor
            if "weight" in entry and "weight_scale_2" in entry:
                w_u8 = entry["weight"]
                s1 = entry["weight_scale"]
                s2 = entry["weight_scale_2"]
                del pending_nvfp4[stem]
                yield (
                    f"{stem}.weight",
                    dequantize_nvfp4_weight(w_u8, s1, s2, out_dtype=out_dtype),
                )
            continue

        if name.endswith(".weight_scale_2"):
            stem = name[: -len(".weight_scale_2")]
            entry = pending_nvfp4.setdefault(stem, {})
            entry["weight_scale_2"] = tensor
            if "weight" in entry and "weight_scale" in entry:
                w_u8 = entry["weight"]
                s1 = entry["weight_scale"]
                s2 = entry["weight_scale_2"]
                del pending_nvfp4[stem]
                yield (
                    f"{stem}.weight",
                    dequantize_nvfp4_weight(w_u8, s1, s2, out_dtype=out_dtype),
                )
            continue

        if name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn:
            stem = name[: -len(".weight")]
            entry = pending_mxfp8.setdefault(stem, {})
            entry["weight"] = tensor
            if "weight_scale_inv" in entry:
                w_fp8 = entry["weight"]
                s_inv = entry["weight_scale_inv"]
                del pending_mxfp8[stem]
                yield (
                    f"{stem}.weight",
                    dequantize_mxfp8_weight(w_fp8, s_inv, out_dtype=out_dtype),
                )
            continue

        if name.endswith(".weight") and tensor.dtype == torch.uint8:
            stem = name[: -len(".weight")]
            entry = pending_nvfp4.setdefault(stem, {})
            entry["weight"] = tensor
            if "weight_scale" in entry and "weight_scale_2" in entry:
                w_u8 = entry["weight"]
                s1 = entry["weight_scale"]
                s2 = entry["weight_scale_2"]
                del pending_nvfp4[stem]
                yield (
                    f"{stem}.weight",
                    dequantize_nvfp4_weight(w_u8, s1, s2, out_dtype=out_dtype),
                )
            continue

        yield name, tensor

    if pending_mxfp8 or pending_nvfp4:
        leftover = sorted(list(pending_mxfp8.keys()) + list(pending_nvfp4.keys()))
        raise RuntimeError(
            f"Incomplete quantized vision weights encountered during load: {leftover[:8]}"
        )


def is_sparse_plugin_enabled(env: dict[str, str] | None = None) -> bool:
    """Return ``True`` when ``MUSE_SPARSE_ENABLE`` is unset or truthy (`1`/`true`/`yes`/`on`)."""
    src = os.environ if env is None else env
    raw = src.get("MUSE_SPARSE_ENABLE", "1").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid MUSE_SPARSE_ENABLE={raw!r}; expected '1' or '0'."
    )


def parse_sparse_budget_spec(
    raw_budget: str | int,
    default_min_budget: int = 2048,
    default_hard_cap: int = 16384,
) -> tuple[int | None, float | None, int, int, str]:
    """Parse ``MUSE_SPARSE_BUDGET`` into ``(budget_cap, budget_ratio, min_budget, hard_cap, label)``.

    Supported specs:
    * Integer token caps: ``"16384"``, ``"8192"``, ``"4096"``, ``"2048"``, ``"1024"``, etc. (`>= 16`).
    * Fractional presets: ``"top_2pct"`` (`ratio = 0.02`) and ``"top_1pct"`` (`ratio = 0.01`).
    * ``"full"`` / ``"dense"`` (`budget_cap = None, budget_ratio = None`).
    """
    spec = str(raw_budget).strip().lower()
    if spec in ("full", "dense", "none"):
        return None, None, int(default_min_budget), int(default_hard_cap), "full"
    if spec in ("top_2pct", "top2pct", "2pct", "2%", "0.02"):
        return (
            None,
            0.02,
            int(default_min_budget),
            int(default_hard_cap),
            "top_2pct",
        )
    if spec in ("top_1pct", "top1pct", "1pct", "1%", "0.01"):
        return (
            None,
            0.01,
            int(default_min_budget),
            int(default_hard_cap),
            "top_1pct",
        )
    try:
        cap = int(spec.replace("_", ""))
    except ValueError as exc:
        raise ValueError(
            f"Unsupported MUSE_SPARSE_BUDGET={raw_budget!r}; expected positive integer "
            "('16384', '8192', '4096', '2048') or 'top_2pct' / 'top_1pct'."
        ) from exc
    if cap < 16:
        raise ValueError(f"MUSE_SPARSE_BUDGET integer cap must be >= 16, got {cap}.")
    return cap, None, int(default_min_budget), int(default_hard_cap), str(cap)


def _parse_bool_flag(raw: str, env_name: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid {env_name}={raw!r}; expected '1' or '0'.")


def _v3_checkpoint_has_cmp(path: Path) -> bool:
    from safetensors import safe_open as _st_open

    with _st_open(str(path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        if "has_cmp_weights" in meta:
            return meta["has_cmp_weights"] == "1"
        return any(".cmp_branch." in k for k in sf.keys())


@dataclass(frozen=True)
class SparseServingConfig:
    """Immutable runtime configuration for ``muse_sparse`` vLLM serving."""

    enabled: bool = True
    mode: SparseServingMode = "hnsar"
    budget_label: str = "8192"
    budget_cap: int | None = 8192
    budget_ratio: float | None = None
    fractional_min_budget: int = 2048
    fractional_hard_cap: int = 16384
    fine16_budget_threshold: int = 8192
    page_continuity_alpha: float = 0.0
    enable_cmp: bool = True
    summary_kv_mode: SummaryKVMode = "bfloat16"
    q_tile_size: int = 16
    weights_path: Path = DEFAULT_BUNDLED_HNSAR_SAFETENSORS
    calibrated_json_path: Path = DEFAULT_BUNDLED_CALIBRATED_QHEAD_JSON
    lora_path: Path | None = None
    log_every: int = 64

    def __post_init__(self) -> None:
        raw_mode = str(self.mode).strip().lower()
        if raw_mode not in _MODE_ALIASES:
            raise ValueError(
                f"Unsupported MUSE_SPARSE_MODE={self.mode!r}; expected one of "
                f"{SUPPORTED_SPARSE_MODES}."
            )
        object.__setattr__(self, "mode", _MODE_ALIASES[raw_mode])
        object.__setattr__(
            self, "summary_kv_mode", normalize_summary_kv_mode(self.summary_kv_mode)
        )
        if int(self.q_tile_size) <= 0:
            raise ValueError(f"q_tile_size must be positive, got {self.q_tile_size}")
        object.__setattr__(self, "q_tile_size", int(self.q_tile_size))

    @property
    def background_summary(self) -> bool:
        """Public alias for ``enable_cmp`` (Background Summary ON/OFF)."""
        return self.enable_cmp

    @property
    def index_cache_mode(self) -> SummaryKVMode:
        """Public alias for ``summary_kv_mode`` (4-Bit Index Cache precision)."""
        return self.summary_kv_mode

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "SparseServingConfig":
        src = os.environ if env is None else env
        enabled = is_sparse_plugin_enabled(src)

        raw_mode = src.get("MUSE_SPARSE_MODE", "hnsar").strip().lower()
        if raw_mode not in _MODE_ALIASES:
            raise ValueError(
                f"Unsupported MUSE_SPARSE_MODE={raw_mode!r}; expected one of "
                f"{SUPPORTED_SPARSE_MODES} or 'nope_indexer'."
            )
        mode: SparseServingMode = _MODE_ALIASES[raw_mode]
        use_bundled_phase2b = raw_mode in _PHASE2B_LORA_MODE_ALIASES

        min_b = int(src.get("MUSE_SPARSE_MIN_BUDGET", "2048").strip())
        hard_c = int(src.get("MUSE_SPARSE_HARD_CAP", "16384").strip())
        b_cap, b_rat, frac_min, frac_cap, b_label = parse_sparse_budget_spec(
            src.get("MUSE_SPARSE_BUDGET", "8192"),
            default_min_budget=min_b,
            default_hard_cap=hard_c,
        )
        fine16_thresh = int(
            src.get("MUSE_SPARSE_FINE16_THRESHOLD", "8192").strip()
        )
        pca_raw = src.get("MUSE_SPARSE_PAGE_CONTINUITY_ALPHA", "").strip()
        page_cont_alpha = float(pca_raw) if pca_raw else 0.0

        bg_summary_raw = src.get("MUSE_SPARSE_BACKGROUND_SUMMARY", "").strip()
        enable_cmp_raw = src.get("MUSE_SPARSE_ENABLE_CMP", "").strip()
        if bg_summary_raw:
            enable_cmp = _parse_bool_flag(
                bg_summary_raw, "MUSE_SPARSE_BACKGROUND_SUMMARY"
            )
            has_cmp_env = True
        elif enable_cmp_raw:
            enable_cmp = _parse_bool_flag(enable_cmp_raw, "MUSE_SPARSE_ENABLE_CMP")
            has_cmp_env = True
        else:
            enable_cmp = True
            has_cmp_env = False

        index_cache_raw = src.get("MUSE_SPARSE_INDEX_CACHE", "").strip()
        summary_kv_raw = src.get("MUSE_SPARSE_SUMMARY_KV_MODE", "").strip()
        effective_cache_raw = index_cache_raw or summary_kv_raw
        summary_kv_mode = normalize_summary_kv_mode(
            effective_cache_raw if effective_cache_raw else "bfloat16"
        )
        q_tile_raw = src.get("MUSE_SPARSE_Q_TILE_SIZE", "").strip()
        q_tile_size = int(q_tile_raw) if q_tile_raw else 16

        if mode == "hnsar_v3":
            w_override = (
                src.get("MUSE_SPARSE_INDEXER_WEIGHTS_PATH", "").strip()
                or src.get("MUSE_SPARSE_V3_WEIGHTS_PATH", "").strip()
                or src.get("MUSE_SPARSE_WEIGHTS_PATH", "").strip()
            )
        else:
            w_override = src.get("MUSE_SPARSE_WEIGHTS_PATH", "").strip()
        weights_path = (
            Path(w_override)
            if w_override
            else (
                DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS
                if mode == "hnsar_v3"
                else (
                    DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS
                    if use_bundled_phase2b
                    else DEFAULT_BUNDLED_HNSAR_SAFETENSORS
                )
            )
        )
        if weights_path.is_file() and weights_path.suffix.lower() == ".safetensors":
            try:
                from safetensors import safe_open as _st_open

                with _st_open(str(weights_path), framework="pt", device="cpu") as _sf:
                    _st_meta = _sf.metadata() or {}
                if not pca_raw and "page_continuity_alpha" in _st_meta:
                    page_cont_alpha = float(_st_meta["page_continuity_alpha"])
                if (
                    "MUSE_SPARSE_FINE16_THRESHOLD" not in src
                    and "fine16_budget_threshold" in _st_meta
                ):
                    fine16_thresh = int(_st_meta["fine16_budget_threshold"])
                if mode == "hnsar_v3":
                    if not has_cmp_env and "enable_cmp" in _st_meta:
                        enable_cmp = _st_meta["enable_cmp"] == "1"
                    if not effective_cache_raw and "summary_kv_mode" in _st_meta:
                        summary_kv_mode = normalize_summary_kv_mode(_st_meta["summary_kv_mode"])
                    if not q_tile_raw and "q_tile_size" in _st_meta:
                        q_tile_size = int(_st_meta["q_tile_size"])
            except Exception:  # noqa: BLE001
                pass
        c_override = src.get("MUSE_SPARSE_CALIBRATED_PATH", "").strip()
        calib_path = (
            Path(c_override)
            if c_override
            else DEFAULT_BUNDLED_CALIBRATED_QHEAD_JSON
        )
        l_override = (
            src.get("MUSE_SPARSE_LORA_PATH", "").strip()
            or src.get("MUSE_GLOBAL_NOPE_LORA_PATH", "").strip()
        )
        if l_override.lower() in ("none", "off", "false", "0"):
            lora_path = None
        elif l_override:
            lora_path = Path(l_override)
        elif use_bundled_phase2b:
            lora_path = DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS
        else:
            lora_path = None
        log_every = max(1, int(src.get("MUSE_SPARSE_LOG_EVERY", "64").strip()))

        return cls(
            enabled=enabled,
            mode=mode,
            budget_label=b_label,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=frac_min,
            fractional_hard_cap=frac_cap,
            fine16_budget_threshold=fine16_thresh,
            page_continuity_alpha=page_cont_alpha,
            enable_cmp=enable_cmp,
            summary_kv_mode=summary_kv_mode,
            q_tile_size=q_tile_size,
            weights_path=weights_path,
            calibrated_json_path=calib_path,
            lora_path=lora_path,
            log_every=log_every,
        )

    def effective_budget_for_len(self, seq_len: int) -> int:
        if seq_len <= 0:
            return 0
        if self.mode == "hnsar_v3":
            return compute_hnsar_v3_budget_plan(
                seq_len=seq_len,
                budget_cap=self.budget_cap,
                budget_ratio=self.budget_ratio,
                enable_cmp=self.enable_cmp,
                fractional_min_budget=self.fractional_min_budget,
                fractional_hard_cap=self.fractional_hard_cap,
            ).effective_budget
        if self.mode == "hnsar":
            return compute_hnsar_budget_plan(
                seq_len=seq_len,
                budget_cap=self.budget_cap,
                budget_ratio=self.budget_ratio,
                fractional_min_budget=self.fractional_min_budget,
                fractional_hard_cap=self.fractional_hard_cap,
                fine16_budget_threshold=self.fine16_budget_threshold,
            ).effective_budget
        return compute_tier1_budget_plan(
            seq_len=seq_len,
            budget_cap=self.budget_cap,
            budget_ratio=self.budget_ratio,
            fractional_min_budget=self.fractional_min_budget,
            fractional_hard_cap=self.fractional_hard_cap,
        ).effective_budget

    def is_dense_passthrough_for_len(self, seq_len: int) -> bool:
        if seq_len <= 0:
            return True
        return self.effective_budget_for_len(seq_len) >= seq_len


@dataclass
class GlobalSparseTelemetry:
    """Per-process sparse Global NoPE execution counters for verification & observability."""

    sparse_forward_calls: int = 0
    sparse_prefill_calls: int = 0
    sparse_decode_calls: int = 0
    dense_passthrough_calls: int = 0
    profiling_dummy_calls: int = 0
    sparse_query_tokens_processed: int = 0
    total_active_kv_tokens: int = 0
    total_candidate_kv_tokens: int = 0
    layer51_sparse_steps: int = 0

    @property
    def avg_active_kv_ratio(self) -> float:
        if self.total_candidate_kv_tokens <= 0:
            return 1.0
        return float(self.total_active_kv_tokens) / float(
            self.total_candidate_kv_tokens
        )

    def to_dict(self) -> dict[str, int | float]:
        return {
            "sparse_forward_calls": self.sparse_forward_calls,
            "sparse_prefill_calls": self.sparse_prefill_calls,
            "sparse_decode_calls": self.sparse_decode_calls,
            "dense_passthrough_calls": self.dense_passthrough_calls,
            "profiling_dummy_calls": self.profiling_dummy_calls,
            "sparse_query_tokens_processed": self.sparse_query_tokens_processed,
            "total_active_kv_tokens": self.total_active_kv_tokens,
            "total_candidate_kv_tokens": self.total_candidate_kv_tokens,
            "layer51_sparse_steps": self.layer51_sparse_steps,
            "avg_active_kv_ratio": round(self.avg_active_kv_ratio, 6),
        }

    def reset(self) -> None:
        self.sparse_forward_calls = 0
        self.sparse_prefill_calls = 0
        self.sparse_decode_calls = 0
        self.dense_passthrough_calls = 0
        self.profiling_dummy_calls = 0
        self.sparse_query_tokens_processed = 0
        self.total_active_kv_tokens = 0
        self.total_candidate_kv_tokens = 0
        self.layer51_sparse_steps = 0


class PagedGlobalBlockSummaryCache:
    """Lightweight per-physical-block (`block_size=16`) router & `cmp` summary cache for one Global layer.

    Indexed directly by ``vLLM`` physical block IDs (`0 .. num_blocks - 1`), so Automatic Prefix
    Caching (APC), chunked prefill, parallel sampling (`n > 1`), and block eviction/reuse work
    with zero per-request memory leaks and ``O(1)`` decode updates (`<= ~16 MiB/layer` at `131k` tokens).
    """

    def __init__(
        self,
        num_blocks: int,
        num_kv_heads: int = 2,
        page_size: int = 16,
        head_dim: int = 128,
        need_hnsar_cmp: bool = True,
        need_hnsar_v3: bool = False,
        summary_kv_mode: SummaryKVMode = "bfloat16",
        indexer_head_dim: int = 128,
        device: torch.device | str = "cuda",
    ) -> None:
        if page_size != 16:
            raise ValueError(
                f"Muse-Glimmer sparse paged plugin requires block_size=16, got {page_size}."
            )
        self.num_blocks = int(num_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.page_size = int(page_size)
        self.head_dim = int(head_dim)
        self.need_hnsar_cmp = bool(need_hnsar_cmp)
        self.need_hnsar_v3 = bool(need_hnsar_v3)
        self.summary_kv_mode: SummaryKVMode = normalize_summary_kv_mode(summary_kv_mode)
        self.indexer_head_dim = int(indexer_head_dim)
        self.device = torch.device(device)

        shape_pg = (self.num_blocks, self.num_kv_heads, self.head_dim)
        self.page_k_min = torch.zeros(shape_pg, dtype=torch.bfloat16, device=self.device)
        self.page_k_max = torch.zeros(shape_pg, dtype=torch.bfloat16, device=self.device)
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._dummy_i8 = torch.zeros((1,), dtype=torch.int8, device=self.device)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)

        if self.need_hnsar_cmp:
            self.page_k_avg: torch.Tensor | None = torch.zeros(
                shape_pg, dtype=torch.bfloat16, device=self.device
            )
            self.page_k_cmp16 = torch.zeros(
                shape_pg, dtype=torch.bfloat16, device=self.device
            )
            self.page_v_cmp16 = torch.zeros(
                shape_pg, dtype=torch.bfloat16, device=self.device
            )
            self.page_dma_lse16 = torch.zeros(
                (self.num_blocks, self.num_kv_heads),
                dtype=torch.float32,
                device=self.device,
            )
            # Tracks per-(phys, kv_head) intra-64 quadrant r in {0,1,2,3} (-1 = dirty).
            self.page_cmp_quadrant = torch.full(
                (self.num_blocks, self.num_kv_heads),
                -1,
                dtype=torch.int8,
                device=self.device,
            )
            # Block64-level BF16 summaries keyed on phys3 = block_table[b, b64 * 4 + 3]
            # with per-KV-head (phys0, phys1, phys2) validity tags (100% conflict-free on APC trees!).
            self.blk64_k_gate: torch.Tensor | None = torch.zeros(
                (self.num_blocks, self.num_kv_heads, 64),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.blk64_k_cmp: torch.Tensor | None = torch.zeros(
                shape_pg, dtype=torch.bfloat16, device=self.device
            )
            self.blk64_v_cmp: torch.Tensor | None = torch.zeros(
                shape_pg, dtype=torch.bfloat16, device=self.device
            )
            self.blk64_tag: torch.Tensor | None = torch.full(
                (self.num_blocks, self.num_kv_heads, 3),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self._quad_mod4 = (
                torch.arange(self.num_blocks, device=self.device, dtype=torch.int8) & 3
            )
        else:
            self.page_k_avg = None
            self.page_k_cmp16 = None
            self.page_v_cmp16 = None
            self.page_dma_lse16 = None
            self.page_cmp_quadrant = None
            self.blk64_k_gate = None
            self.blk64_k_cmp = None
            self.blk64_v_cmp = None
            self.blk64_tag = None
            self._quad_mod4 = None

        if self.need_hnsar_v3:
            # Block-local 4x4-token -> P=16 quantized sub-block indexer key cache (`576 B/block` in NVFP4!):
            self.idx_k_sub4: QuantizedSummaryTensor | None = QuantizedSummaryTensor(
                (self.num_blocks, self.num_kv_heads, 4, self.indexer_head_dim),
                mode=self.summary_kv_mode,
                device=self.device,
            )
            # Rolling partial sum for the currently filling <4-token sub-block on each physical block:
            self.idx_partial_sum: torch.Tensor | None = torch.zeros(
                (self.num_blocks, self.num_kv_heads, self.indexer_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.idx_k_sub4 = None
            self.idx_partial_sum = None

    @torch.no_grad()
    def update_v3_subblock4_from_slot_mapping(
        self,
        k_idx_raw: torch.Tensor,
        slot_mapping: torch.Tensor | None,
        k_norm_weight: torch.Tensor,
        num_actual_tokens: int | None = None,
        norm_eps: float = 1e-5,
    ) -> None:
        """Update physical-block-indexed ``4-token`` sub-block indexer keys (``BF16 | FP8_E4M3 | NVFP4``)."""
        if (
            not self.need_hnsar_v3
            or self.idx_k_sub4 is None
            or self.idx_partial_sum is None
            or slot_mapping is None
            or slot_mapping.numel() == 0
        ):
            return
        slots = slot_mapping.reshape(-1)
        n_tok = int(slots.numel())
        if num_actual_tokens is not None and num_actual_tokens < n_tok:
            n_tok = int(num_actual_tokens)
            slots = slots[:n_tok]
        if n_tok <= 0:
            return
        k_in = k_idx_raw[:n_tok]

        # Decode fastpath (<= 64 tokens, distinct blocks): static zero-host-sync update!
        if n_tok <= 64 and int(torch.unique(slots.clamp_min(0) // 16).numel()) == n_tok:
            update_v3_subblock4_cache_static_decode(
                k_idx_raw=k_in,
                slot_mapping=slots,
                k_norm_weight=k_norm_weight,
                idx_partial_sum=self.idx_partial_sum,
                idx_k_sub4=self.idx_k_sub4,
                norm_eps=norm_eps,
            )
            return

        # General prefill / chunked-prefill vectorized path (handles arbitrary scrambled slots & partial sub-blocks!):
        valid_mask = slots >= 0
        if not bool(valid_mask.any().item()):
            return
        v_slots = slots[valid_mask].long()
        v_k = k_in[valid_mask].float()
        phys_all = torch.div(v_slots, 16, rounding_mode="floor")
        tok_off_all = v_slots % 16
        sub_all = torch.div(tok_off_all, 4, rounding_mode="floor")
        intra_all = tok_off_all % 4

        flat_key = phys_all * 4 + sub_all
        uniq_keys, inv_idx = torch.unique(flat_key, return_inverse=True)
        n_uniq = int(uniq_keys.numel())
        sum_k = torch.zeros(
            (n_uniq, self.num_kv_heads, self.indexer_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        sum_k.index_add_(0, inv_idx, v_k)
        cnt_k = torch.zeros((n_uniq,), dtype=torch.int32, device=self.device)
        cnt_k.index_add_(
            0, inv_idx, torch.ones((v_slots.numel(),), dtype=torch.int32, device=self.device)
        )

        u_phys = torch.div(uniq_keys, 4, rounding_mode="floor")
        u_sub = uniq_keys % 4

        min_intra = torch.full((n_uniq,), 4, dtype=torch.long, device=self.device)
        min_intra.scatter_reduce_(0, inv_idx, intra_all, reduce="amin", include_self=True)
        max_intra = torch.full((n_uniq,), -1, dtype=torch.long, device=self.device)
        max_intra.scatter_reduce_(0, inv_idx, intra_all, reduce="amax", include_self=True)

        continued = min_intra > 0
        if bool(continued.any().item()):
            c_idx = torch.nonzero(continued, as_tuple=True)[0]
            sum_k[c_idx] = sum_k[c_idx] + self.idx_partial_sum.index_select(0, u_phys[c_idx]).float()
            cnt_k[c_idx] = cnt_k[c_idx] + min_intra[c_idx].to(torch.int32)

        incomplete = max_intra < 3
        if bool(incomplete.any().item()):
            inc_idx = torch.nonzero(incomplete, as_tuple=True)[0]
            self.idx_partial_sum.index_copy_(
                0, u_phys[inc_idx], sum_k[inc_idx].to(self.idx_partial_sum.dtype)
            )

        k_mean = sum_k / cnt_k.clamp_min(1).float().view(n_uniq, 1, 1)
        rms_inv = torch.rsqrt(k_mean.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
        k_bar = k_mean * rms_inv * (1.0 + k_norm_weight.float().view(1, 1, -1))
        self.idx_k_sub4.write_index((u_phys, slice(None), u_sub), k_bar)

    @staticmethod
    def split_vllm_kv_cache(
        kv_cache: torch.Tensor,
        head_dim: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(k_pages, v_pages)`` views of shape ``[num_blocks, 2, 16, 128]``.

        Supports both ``vLLM V1`` ``[num_blocks, 2, 16, 256]`` layout (`FlashAttentionBackend` /
        `FlashInferBackend`) and ``vLLM 0.28`` ``[2, num_blocks, 16, 2, 128]`` layout.
        """
        if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * head_dim:
            return kv_cache[..., :head_dim], kv_cache[..., head_dim:]
        if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
            # [2, num_blocks, block_size, num_kv_heads, head_dim] -> [num_blocks, num_kv_heads, block_size, head_dim]
            return kv_cache[0].transpose(1, 2), kv_cache[1].transpose(1, 2)
        raise ValueError(
            f"Unrecognized vLLM Global NoPE kv_cache shape: {tuple(kv_cache.shape)}"
        )

    @torch.no_grad()
    def update_from_slot_mapping(
        self,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor | None,
        num_actual_tokens: int | None = None,
    ) -> None:
        """Vectorized ``O(|touched_blocks|)`` Quest/AttnGate page summary update after KV scatter."""
        if slot_mapping is None or slot_mapping.numel() == 0:
            return
        slots = slot_mapping.reshape(-1)
        if num_actual_tokens is not None and num_actual_tokens < slots.numel():
            slots = slots[:num_actual_tokens]
        n_slots = int(slots.numel())
        if n_slots == 0:
            return

        k_pages, _ = self.split_vllm_kv_cache(kv_cache, head_dim=self.head_dim)

        # Decode fastpath (<= 64 active tokens): completely zero CPU-GPU sync (no nonzero/unique!).
        if n_slots <= 64:
            valid_1d = slots >= 0
            blocks = torch.div(
                slots.clamp_min(0), self.page_size, rounding_mode="floor"
            ).long()
            k_sub = k_pages.index_select(0, blocks)  # [T, 2, 16, 128]
            if k_sub.dtype != torch.bfloat16:
                k_sub = k_sub.to(torch.bfloat16)
            fin_sub = torch.isfinite(k_sub)
            has_fin = fin_sub.any(dim=2)
            k_min_raw = torch.where(
                has_fin,
                torch.where(
                    fin_sub,
                    k_sub.float(),
                    torch.full_like(k_sub, float("inf"), dtype=torch.float32),
                ).amin(dim=2),
                torch.zeros_like(k_sub[:, :, 0, :], dtype=torch.float32),
            ).to(torch.bfloat16)
            k_max_raw = torch.where(
                has_fin,
                torch.where(
                    fin_sub,
                    k_sub.float(),
                    torch.full_like(k_sub, float("-inf"), dtype=torch.float32),
                ).amax(dim=2),
                torch.zeros_like(k_sub[:, :, 0, :], dtype=torch.float32),
            ).to(torch.bfloat16)
            valid_3d = valid_1d.view(n_slots, 1, 1)
            k_min = torch.where(
                valid_3d, k_min_raw, self.page_k_min.index_select(0, blocks)
            )
            k_max = torch.where(
                valid_3d, k_max_raw, self.page_k_max.index_select(0, blocks)
            )
            self.page_k_min.index_copy_(0, blocks, k_min)
            self.page_k_max.index_copy_(0, blocks, k_max)
            if self.page_k_avg is not None:
                k_avg_raw = (
                    torch.where(
                        fin_sub,
                        k_sub.float(),
                        torch.zeros_like(k_sub, dtype=torch.float32),
                    ).sum(dim=2)
                    / fin_sub.sum(dim=2).clamp_min(1).float()
                ).to(torch.bfloat16)
                k_avg = torch.where(
                    valid_3d,
                    k_avg_raw,
                    self.page_k_avg.index_select(0, blocks),
                )
                self.page_k_avg.index_copy_(0, blocks, k_avg)
            if self.page_cmp_quadrant is not None:
                dirty_q = torch.where(
                    valid_1d.unsqueeze(-1),
                    torch.full(
                        (n_slots, self.num_kv_heads),
                        -1,
                        dtype=torch.int8,
                        device=self.device,
                    ),
                    self.page_cmp_quadrant.index_select(0, blocks),
                )
                self.page_cmp_quadrant.index_copy_(0, blocks, dirty_q)
            if self.blk64_tag is not None:
                cur_t0 = self.blk64_tag.index_select(0, blocks)[:, :, 0]
                inv_t0 = torch.where(
                    valid_1d.unsqueeze(-1),
                    torch.full_like(cur_t0, -1),
                    cur_t0,
                )
                self.blk64_tag[blocks, :, 0] = inv_t0
            return

        valid_slots = slots[slots >= 0]
        if valid_slots.numel() == 0:
            return

        touched_blocks = torch.unique(
            torch.div(valid_slots, self.page_size, rounding_mode="floor")
        ).long()
        k_sub = k_pages.index_select(0, touched_blocks)  # [T, 2, 16, 128]
        if k_sub.dtype != torch.bfloat16:
            k_sub = k_sub.to(torch.bfloat16)

        fin_sub = torch.isfinite(k_sub)
        has_fin = fin_sub.any(dim=2)
        k_min_t = torch.where(
            has_fin,
            torch.where(
                fin_sub,
                k_sub.float(),
                torch.full_like(k_sub, float("inf"), dtype=torch.float32),
            ).amin(dim=2),
            torch.zeros_like(k_sub[:, :, 0, :], dtype=torch.float32),
        ).to(torch.bfloat16)
        k_max_t = torch.where(
            has_fin,
            torch.where(
                fin_sub,
                k_sub.float(),
                torch.full_like(k_sub, float("-inf"), dtype=torch.float32),
            ).amax(dim=2),
            torch.zeros_like(k_sub[:, :, 0, :], dtype=torch.float32),
        ).to(torch.bfloat16)
        self.page_k_min.index_copy_(0, touched_blocks, k_min_t)
        self.page_k_max.index_copy_(0, touched_blocks, k_max_t)
        if self.page_k_avg is not None:
            k_avg_t = (
                torch.where(
                    fin_sub,
                    k_sub.float(),
                    torch.zeros_like(k_sub, dtype=torch.float32),
                ).sum(dim=2)
                / fin_sub.sum(dim=2).clamp_min(1).float()
            ).to(torch.bfloat16)
            self.page_k_avg.index_copy_(0, touched_blocks, k_avg_t)
        if self.page_cmp_quadrant is not None:
            self.page_cmp_quadrant.index_fill_(0, touched_blocks, -1)
        if self.blk64_tag is not None:
            self.blk64_tag[touched_blocks, :, 0] = -1

    @torch.no_grad()
    def ensure_hnsar_cmp16_from_block_table(
        self,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        core: HNSARCore,
        hnsar_pack: dict[str, Any] | None = None,
    ) -> None:
        """Populate exact quadrant-aware ``cmp16`` & ``blk64`` summaries for all completed pages.

        Uses fast Triton kernels on CUDA (`only_if_dirty=True`) and falls back to PyTorch on CPU.
        """
        if not self.need_hnsar_cmp or block_table.numel() == 0 or seq_lens.numel() == 0:
            return
        s_lens_cpu = seq_lens.detach().cpu().tolist()
        max_bt_cols = int(block_table.shape[1])

        if self.device.type == "cuda":
            k_pages, v_pages = self.split_vllm_kv_cache(kv_cache, head_dim=self.head_dim)
            if hnsar_pack is None:
                hnsar_pack = {
                    "e_intra_k": core.cmp_branch.e_intra_k.detach().float().contiguous(),
                    "e_intra_v": core.cmp_branch.e_intra_v.detach().float().contiguous(),
                    "w_dma": core.cmp_branch.w_dma.detach().float().contiguous(),
                    "wk1_t": core.cmp_branch.w_cmp_k1.detach().float().transpose(1, 2).contiguous(),
                    "wk2_t": core.cmp_branch.w_cmp_k2.detach().float().transpose(1, 2).contiguous(),
                    "wv1_t": core.cmp_branch.w_cmp_v1.detach().float().transpose(1, 2).contiguous(),
                    "wv2_t": core.cmp_branch.w_cmp_v2.detach().float().transpose(1, 2).contiguous(),
                    "w_k_f": core.attn_gate.w_k.detach().float().contiguous(),
                }
            for req_i, s_len in enumerate(s_lens_cpu):
                s_cap = min(int(s_len), max_bt_cols * 16)
                if s_cap >= 16:
                    triton_update_prefill_req_summaries(
                        k_pages=k_pages,
                        v_pages=v_pages,
                        req_blocks=block_table[req_i],
                        p_start=0,
                        seq_len=s_cap,
                        summary_cache=self,
                        hnsar_pack=hnsar_pack,
                        only_if_dirty=True,
                    )
            return

        for req_i, s_len in enumerate(s_lens_cpu):
            n_full_pages = min(int(s_len) // 16, max_bt_cols)
            if n_full_pages > 0:
                self._ensure_full_page_cmp16(
                    kv_cache, block_table[req_i, :n_full_pages].long(), core
                )

    @torch.no_grad()
    def _ensure_full_page_cmp16(
        self,
        kv_cache: torch.Tensor,
        full_phys_blocks: torch.Tensor,
        core: HNSARCore,
    ) -> None:
        """Lazily populate 16-token DMA-weighted ``cmp`` partial summaries for full pages (`O(dirty)`)."""
        assert (
            self.page_cmp_quadrant is not None
            and self.page_k_cmp16 is not None
            and self.page_v_cmp16 is not None
            and self.page_dma_lse16 is not None
        )
        n_full = int(full_phys_blocks.numel())
        if n_full == 0:
            return

        if self._quad_mod4 is not None and n_full <= self._quad_mod4.numel():
            quadrants = self._quad_mod4[:n_full]
        else:
            quadrants = (
                torch.arange(n_full, device=self.device, dtype=torch.int8) & 3
            )  # r = L % 4 in {0,1,2,3}
        cached_q = self.page_cmp_quadrant.index_select(0, full_phys_blocks)  # [n_full, 2]
        dirty_mask = (cached_q != quadrants.unsqueeze(-1)).any(dim=-1)
        if not bool(dirty_mask.any().item()):
            return

        k_pages, v_pages = self.split_vllm_kv_cache(kv_cache, head_dim=self.head_dim)
        cmp_b = core.cmp_branch
        w_dma_f = cmp_b.w_dma.float()  # [2, 128]
        wk1_f = cmp_b.w_cmp_k1.float()  # [2, 128, 128]
        wk2_f = cmp_b.w_cmp_k2.float()
        wv1_f = cmp_b.w_cmp_v1.float()
        wv2_f = cmp_b.w_cmp_v2.float()

        dirty_pos = torch.nonzero(dirty_mask, as_tuple=True)[0]
        dirty_phys = full_phys_blocks.index_select(0, dirty_pos)
        dirty_quads = quadrants.index_select(0, dirty_pos)

        for r in range(4):
            r_sel = dirty_quads == r
            if not bool(r_sel.any().item()):
                continue
            r_phys = dirty_phys[r_sel]  # [M_r]
            kf = k_pages.index_select(0, r_phys).float()  # [M_r, 2, 16, 128]
            vf = v_pages.index_select(0, r_phys).float()

            ek_r = cmp_b.e_intra_k.float()[:, r * 16 : (r + 1) * 16, :].unsqueeze(0)
            ev_r = cmp_b.e_intra_v.float()[:, r * 16 : (r + 1) * 16, :].unsqueeze(0)

            dma_logits = torch.einsum("gd,mgid->mgi", w_dma_f, vf)  # [M_r, 2, 16]
            lse_16 = torch.logsumexp(dma_logits, dim=-1)  # [M_r, 2]
            pi_16 = torch.softmax(dma_logits, dim=-1).unsqueeze(-1)  # [M_r, 2, 16, 1]

            # Process in bounded 512-page chunks (~16 MiB scratch) for long initial prefills:
            step = 512
            m_tot = r_phys.shape[0]
            k_out = torch.empty(
                (m_tot, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            v_out = torch.empty(
                (m_tot, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for c0 in range(0, m_tot, step):
                c1 = min(c0 + step, m_tot)
                kc = kf[c0:c1]
                vc = vf[c0:c1]
                pic = pi_16[c0:c1]
                kh = F.silu(torch.einsum("god,mgid->mgio", wk1_f, kc + ek_r))
                kr = torch.einsum("god,mgid->mgio", wk2_f, kh)
                vh = F.silu(torch.einsum("god,mgid->mgio", wv1_f, vc + ev_r))
                vr = torch.einsum("god,mgid->mgio", wv2_f, vh)
                k_out[c0:c1] = (pic * (kc + kr)).sum(dim=2).to(torch.bfloat16)
                v_out[c0:c1] = (pic * (vc + vr)).sum(dim=2).to(torch.bfloat16)

            self.page_k_cmp16.index_copy_(0, r_phys, k_out)
            self.page_v_cmp16.index_copy_(0, r_phys, v_out)
            self.page_dma_lse16.index_copy_(0, r_phys, lse_16)
            self.page_cmp_quadrant.index_fill_(0, r_phys, r)

    @torch.no_grad()
    def _ensure_full_page_cmp16_batch(
        self,
        kv_cache: torch.Tensor,
        bt_pad: torch.Tensor,
        n_full_blk64_list: list[int],
        core: HNSARCore,
    ) -> None:
        """Single-sync batched `cmp16` refresh across all `B` concurrent decode requests."""
        assert (
            self.page_cmp_quadrant is not None
            and self.page_k_cmp16 is not None
            and self.page_v_cmp16 is not None
            and self.page_dma_lse16 is not None
        )
        phys_parts: list[torch.Tensor] = []
        quad_parts: list[torch.Tensor] = []
        for b_i, nb64 in enumerate(n_full_blk64_list):
            nf = nb64 * 4
            if nf <= 0:
                continue
            phys_parts.append(bt_pad[b_i, :nf])
            if self._quad_mod4 is not None and nf <= self._quad_mod4.numel():
                quad_parts.append(self._quad_mod4[:nf])
            else:
                quad_parts.append(
                    torch.arange(nf, device=self.device, dtype=torch.int8) & 3
                )
        if not phys_parts:
            return
        all_phys = torch.cat(phys_parts, dim=0)
        all_quads = torch.cat(quad_parts, dim=0)
        cached_q = self.page_cmp_quadrant.index_select(0, all_phys)
        dirty_mask = (cached_q != all_quads.unsqueeze(-1)).any(dim=-1)
        if not bool(dirty_mask.any().item()):
            return
        # Delegate only the rare dirty subset per request so quadrant updates remain exact:
        for b_i, nb64 in enumerate(n_full_blk64_list):
            if nb64 > 0:
                self._ensure_full_page_cmp16(kv_cache, bt_pad[b_i, : nb64 * 4], core)

    @torch.no_grad()
    def build_sequence_hnsar_block64_summaries(
        self,
        kv_cache: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
        core: HNSARCore,
        w_k_f: torch.Tensor | None = None,
        skip_partial_tail_block: bool = False,
        use_cached_blk64: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct exact ``(k_gate [1,2,NB,64], k_cmp64 [1,2,NB,128], v_cmp64 [1,2,NB,128], valid_counts64 [NB])``.

        * When ``use_cached_blk64=True`` (after `O(chunk)` Triton summary update), gathers completed
          64-token summaries directly from ``blk64_k_gate / blk64_k_cmp / blk64_v_cmp`` keyed on
          ``phys3 = req_blocks[3 : n_full_blk64 * 4 : 4]`` (`O(N/64)` `index_select`, `~20 us` at 256k!).
        * Only the single trailing partial 64-token block (`seq_len % 64` tokens, `< 64` tokens!)
          is read directly from its `<= 4` physical blocks in ``kv_cache``.
        """
        n_full_blk64 = seq_len // 64
        rem64 = 0 if (skip_partial_tail_block and n_full_blk64 > 0) else (seq_len % 64)
        k_pages, v_pages = self.split_vllm_kv_cache(kv_cache, head_dim=self.head_dim)

        parts_kg: list[torch.Tensor] = []
        parts_kc: list[torch.Tensor] = []
        parts_vc: list[torch.Tensor] = []
        counts_list: list[torch.Tensor] = []

        if n_full_blk64 > 0:
            if (
                use_cached_blk64
                and self.blk64_k_gate is not None
                and self.blk64_k_cmp is not None
                and self.blk64_v_cmp is not None
            ):
                phys3 = req_blocks[3 : n_full_blk64 * 4 : 4].long()
                parts_kg.append(
                    self.blk64_k_gate.index_select(0, phys3).transpose(0, 1).unsqueeze(0)
                )
                parts_kc.append(
                    self.blk64_k_cmp.index_select(0, phys3).transpose(0, 1).unsqueeze(0)
                )
                parts_vc.append(
                    self.blk64_v_cmp.index_select(0, phys3).transpose(0, 1).unsqueeze(0)
                )
                counts_list.append(
                    torch.full(
                        (n_full_blk64,), 64, dtype=torch.int32, device=self.device
                    )
                )
            else:
                n_full_pages = n_full_blk64 * 4
                full_phys = req_blocks[:n_full_pages].long()
                self._ensure_full_page_cmp16(kv_cache, full_phys, core)

                # 1. Exact Block-64 [Max64, Min64, Avg64] -> AttnGate.w_k via fused bmm:
                p_max = (
                    self.page_k_max.index_select(0, full_phys)
                    .view(n_full_blk64, 4, self.num_kv_heads, self.head_dim)
                    .amax(dim=1)
                    .permute(1, 0, 2)
                    .float()
                )  # [2, NB_full, 128]
                p_min = (
                    self.page_k_min.index_select(0, full_phys)
                    .view(n_full_blk64, 4, self.num_kv_heads, self.head_dim)
                    .amin(dim=1)
                    .permute(1, 0, 2)
                    .float()
                )
                p_avg = (
                    self.page_k_avg.index_select(0, full_phys)
                    .float()
                    .view(n_full_blk64, 4, self.num_kv_heads, self.head_dim)
                    .mean(dim=1)
                    .permute(1, 0, 2)
                )
                phi_full = torch.cat([p_max, p_min, p_avg], dim=-1)  # [2, NB_full, 384]
                wk_mat = w_k_f if w_k_f is not None else core.attn_gate.w_k.float()
                kg_full = torch.bmm(phi_full, wk_mat).unsqueeze(0).to(torch.bfloat16)
                parts_kg.append(kg_full)

                # 2. Exact 4-page log-partition softmax merge -> k_cmp64, v_cmp64:
                assert (
                    self.page_k_cmp16 is not None
                    and self.page_v_cmp16 is not None
                    and self.page_dma_lse16 is not None
                )
                lse4 = (
                    self.page_dma_lse16.index_select(0, full_phys)
                    .view(n_full_blk64, 4, self.num_kv_heads)
                    .permute(2, 0, 1)
                )  # [2, NB_full, 4]
                w4 = torch.softmax(lse4, dim=-1).unsqueeze(-1)  # [2, NB_full, 4, 1]
                kc4 = (
                    self.page_k_cmp16.index_select(0, full_phys)
                    .float()
                    .view(n_full_blk64, 4, self.num_kv_heads, self.head_dim)
                    .permute(2, 0, 1, 3)
                )
                vc4 = (
                    self.page_v_cmp16.index_select(0, full_phys)
                    .float()
                    .view(n_full_blk64, 4, self.num_kv_heads, self.head_dim)
                    .permute(2, 0, 1, 3)
                )
                kc_bf = (w4 * kc4).sum(dim=2).unsqueeze(0).to(torch.bfloat16)
                vc_bf = (w4 * vc4).sum(dim=2).unsqueeze(0).to(torch.bfloat16)
                parts_kc.append(kc_bf)
                parts_vc.append(vc_bf)
                counts_list.append(
                    torch.full(
                        (n_full_blk64,), 64, dtype=torch.int32, device=self.device
                    )
                )
                # Populate phys3-keyed block64 cache so subsequent Triton decode always hits!
                if (
                    self.blk64_k_gate is not None
                    and self.blk64_k_cmp is not None
                    and self.blk64_v_cmp is not None
                    and self.blk64_tag is not None
                ):
                    phys_g = full_phys.view(n_full_blk64, 4)
                    p3 = phys_g[:, 3]
                    self.blk64_k_gate.index_copy_(0, p3, kg_full[0].transpose(0, 1))
                    self.blk64_k_cmp.index_copy_(0, p3, kc_bf[0].transpose(0, 1))
                    self.blk64_v_cmp.index_copy_(0, p3, vc_bf[0].transpose(0, 1))
                    tags_3 = (
                        phys_g[:, :3]
                        .to(torch.int32)
                        .unsqueeze(1)
                        .expand(n_full_blk64, self.num_kv_heads, 3)
                        .contiguous()
                    )
                    self.blk64_tag.index_copy_(0, p3, tags_3)

        if rem64 > 0:
            tail_page_start = n_full_blk64 * 4
            tail_num_pages = (rem64 + 15) // 16
            tail_phys = req_blocks[
                tail_page_start : tail_page_start + tail_num_pages
            ].long()
            # Gather <= 4 physical pages -> [1, 2, rem64, 128]:
            k_tail = (
                k_pages.index_select(0, tail_phys)
                .permute(1, 0, 2, 3)
                .reshape(1, self.num_kv_heads, tail_num_pages * 16, self.head_dim)[
                    :, :, :rem64, :
                ]
                .to(torch.bfloat16)
            )
            v_tail = (
                v_pages.index_select(0, tail_phys)
                .permute(1, 0, 2, 3)
                .reshape(1, self.num_kv_heads, tail_num_pages * 16, self.head_dim)[
                    :, :, :rem64, :
                ]
                .to(torch.bfloat16)
            )
            kg_tail = core.attn_gate.compute_block64_key_gate(k_tail).to(
                torch.bfloat16
            )
            kc_tail, vc_tail, _ = core.cmp_branch.compress_base_blocks64(
                k_tail, v_tail
            )
            parts_kg.append(kg_tail)
            parts_kc.append(kc_tail.to(torch.bfloat16))
            parts_vc.append(vc_tail.to(torch.bfloat16))
            counts_list.append(
                torch.tensor([rem64], dtype=torch.int32, device=self.device)
            )

        k_gate = torch.cat(parts_kg, dim=2) if len(parts_kg) > 1 else parts_kg[0]
        k_cmp64 = torch.cat(parts_kc, dim=2) if len(parts_kc) > 1 else parts_kc[0]
        v_cmp64 = torch.cat(parts_vc, dim=2) if len(parts_vc) > 1 else parts_vc[0]
        valid_counts = (
            torch.cat(counts_list, dim=0)
            if len(counts_list) > 1
            else counts_list[0]
        )
        return k_gate, k_cmp64, v_cmp64, valid_counts


class VLLMPagedGlobalSparseRunner:
    """Process-local 13-layer Global NoPE sparse runner operating over ``vLLM``'s paged KV cache."""

    def __init__(
        self,
        config: SparseServingConfig,
        device: torch.device | str = "cuda",
        *,
        hnsar_v3_cores: nn.ModuleDict | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.telemetry = GlobalSparseTelemetry()
        self.num_qo_heads = 32
        self.num_kv_heads = 2
        self.gqa_group_size = 16
        self.head_dim = 128
        self.sm_scale: float = self.head_dim**-0.5

        self.hnsar_cores: nn.ModuleDict | None = None
        self.hnsar_v3_cores: nn.ModuleDict | None = None
        self.tier1_cfg: Tier1BaselineConfig | None = None
        self.calib_params: CalibratedQHeadParameters | None = None
        self._ones_w32 = torch.ones(
            (self.num_qo_heads,), dtype=torch.float32, device=self.device
        )
        self._zeros_d32 = torch.zeros(
            (self.num_qo_heads,), dtype=torch.float32, device=self.device
        )
        self._g_idx_2 = torch.arange(
            self.num_kv_heads, device=self.device, dtype=torch.long
        ).unsqueeze(1)
        self._intra16 = torch.arange(
            16, device=self.device, dtype=torch.long
        ).view(1, 1, 16)
        self._sub4 = torch.arange(
            4, device=self.device, dtype=torch.long
        ).view(1, 1, 4)
        self._arange_long = torch.arange(8192, device=self.device, dtype=torch.long)
        self._arange_i32 = torch.arange(8192, device=self.device, dtype=torch.int32)
        self._hnsar_fast: dict[int, dict[str, Any]] = {}
        self._cached_meta_ref: Any = None
        self._cached_meta_lists: tuple[list[int], list[int]] | None = None
        self._decode_scratch: StaticSparseDecodeScratch | None = None

        if self.config.mode == "hnsar_v3":
            if hnsar_v3_cores is not None:
                v3_cores = hnsar_v3_cores.to(self.device)
                for core_m in v3_cores.values():
                    assert isinstance(core_m, HNSARv3Core)
                    core_m.config.budget_cap = self.config.budget_cap
                    core_m.config.budget_ratio = self.config.budget_ratio
                    core_m.config.fractional_min_budget = self.config.fractional_min_budget
                    core_m.config.fractional_hard_cap = self.config.fractional_hard_cap
                    core_m.config.q_tile_size = self.config.q_tile_size
                    core_m.set_summary_kv_mode(self.config.summary_kv_mode)
                    if core_m.cmp_branch is not None and core_m.fusion is not None:
                        core_m.set_enable_cmp(self.config.enable_cmp)
                    else:
                        core_m.config.enable_cmp = False
            else:
                if not self.config.weights_path.is_file():
                    raise FileNotFoundError(
                        f"H-NSAR v3 checkpoint not found at {self.config.weights_path}. "
                        "Set MUSE_SPARSE_V3_WEIGHTS_PATH or MUSE_SPARSE_WEIGHTS_PATH."
                    )
                has_cmp_ckpt = _v3_checkpoint_has_cmp(self.config.weights_path)
                v3_cores, _ = load_hnsar_v3_checkpoint(
                    self.config.weights_path,
                    config_overrides={
                        "budget_cap": self.config.budget_cap,
                        "budget_ratio": self.config.budget_ratio,
                        "fractional_min_budget": self.config.fractional_min_budget,
                        "fractional_hard_cap": self.config.fractional_hard_cap,
                        "q_tile_size": self.config.q_tile_size,
                        "enable_cmp": bool(self.config.enable_cmp and has_cmp_ckpt),
                        "summary_kv_mode": self.config.summary_kv_mode,
                    },
                    device=self.device,
                )
            v3_cores.eval()
            for p in v3_cores.parameters():
                p.requires_grad_(False)
            self.hnsar_v3_cores = v3_cores
        elif self.config.mode == "hnsar":
            if not self.config.weights_path.is_file():
                raise FileNotFoundError(
                    f"H-NSAR router safetensors not found at {self.config.weights_path}. "
                    "Set MUSE_SPARSE_WEIGHTS_PATH or ensure weights/hnsar_stage3_routers_bf16.safetensors is bundled."
                )
            cores, _ = load_hnsar_router_checkpoint(
                self.config.weights_path,
                config_overrides={
                    "budget_cap": self.config.budget_cap,
                    "budget_ratio": self.config.budget_ratio,
                    "fractional_min_budget": self.config.fractional_min_budget,
                    "fractional_hard_cap": self.config.fractional_hard_cap,
                    "fine16_budget_threshold": self.config.fine16_budget_threshold,
                    "page_continuity_alpha": self.config.page_continuity_alpha,
                },
                device=self.device,
            )
            cores.eval()
            for p in cores.parameters():
                p.requires_grad_(False)
            self.hnsar_cores = cores
            for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                c: HNSARCore = cores[str(l_idx)]  # type: ignore[assignment]
                w_head = c.attn_gate.q_head_weights().detach().float().contiguous()
                w_k_f = c.attn_gate.w_k.detach().float().contiguous()
                g_scale = float(c.attn_gate.gate_scale)
                w_q_f = c.attn_gate.w_q.detach().float().contiguous()
                fpack: dict[str, Any] = {
                    "w_q_32": w_q_f,
                    "w_q_scaled_bf16": (g_scale * w_q_f).to(torch.bfloat16).contiguous(),
                    "w_k_f": w_k_f,
                    "w_k_scaled_t": (g_scale * w_k_f).transpose(1, 2).contiguous(),
                    "w_q_head_32": w_head,
                    "w_q_head_grp": w_head.view(
                        self.num_kv_heads, self.gqa_group_size
                    ).contiguous(),
                    "gate_scale": g_scale,
                    "fusion_mode": c.fusion.fusion_mode,
                    "e_intra_k": c.cmp_branch.e_intra_k.detach().float().contiguous(),
                    "e_intra_v": c.cmp_branch.e_intra_v.detach().float().contiguous(),
                    "w_dma": c.cmp_branch.w_dma.detach().float().contiguous(),
                    "wk1_t": c.cmp_branch.w_cmp_k1.detach().float().transpose(1, 2).contiguous(),
                    "wk2_t": c.cmp_branch.w_cmp_k2.detach().float().transpose(1, 2).contiguous(),
                    "wv1_t": c.cmp_branch.w_cmp_v1.detach().float().transpose(1, 2).contiguous(),
                    "wv2_t": c.cmp_branch.w_cmp_v2.detach().float().transpose(1, 2).contiguous(),
                }
                if c.fusion.fusion_mode == "online_lse":
                    w_psi_f = c.fusion.w_psi.detach().float().contiguous()
                    alpha_32 = c.fusion.alpha_cmp.detach().float().contiguous()
                    fpack["alpha_cmp_32"] = alpha_32
                    fpack["alpha_cmp_grp"] = (
                        alpha_32.view(self.num_kv_heads, self.gqa_group_size, 1)
                        .contiguous()
                    )
                    fpack["delta_lh"] = c.fusion.delta_lh.detach().float().contiguous()
                    fpack["w_psi_q"] = w_psi_f[:, : self.head_dim].contiguous()
                    fpack["w_psi_g"] = w_psi_f[:, self.head_dim :].contiguous()
                else:
                    w_slc = c.fusion.nsa_w_slc.detach().float().contiguous()
                    w_cmp = c.fusion.nsa_w_cmp.detach().float().contiguous()
                    fpack["nsa_b_slc"] = c.fusion.nsa_b_slc.detach().float().contiguous()
                    fpack["nsa_w_slc_q"] = w_slc[:, : self.head_dim].contiguous()
                    fpack["nsa_w_slc_g"] = w_slc[:, self.head_dim :].contiguous()
                    fpack["nsa_b_cmp"] = c.fusion.nsa_b_cmp.detach().float().contiguous()
                    fpack["nsa_w_cmp_q"] = w_cmp[:, : self.head_dim].contiguous()
                    fpack["nsa_w_cmp_g"] = w_cmp[:, self.head_dim :].contiguous()
                self._hnsar_fast[l_idx] = fpack
        else:
            is_calib = self.config.mode == "quest_calibrated"
            if is_calib:
                if not self.config.calibrated_json_path.is_file():
                    raise FileNotFoundError(
                        f"Calibrated Q-head JSON not found at {self.config.calibrated_json_path}."
                    )
                self.calib_params = CalibratedQHeadParameters.load_json(
                    self.config.calibrated_json_path, device=self.device
                )
            self.tier1_cfg = Tier1BaselineConfig(
                calibrated=is_calib,
                remainder_scale_with_log_n_rem=(
                    self.calib_params.remainder_scale_with_log_n_rem
                    if self.calib_params is not None
                    else True
                ),
                budget_cap=self.config.budget_cap,
                budget_ratio=self.config.budget_ratio,
                fractional_min_budget=(
                    self.config.fractional_min_budget
                    if self.config.budget_ratio is not None
                    else 0
                ),
                fractional_hard_cap=self.config.fractional_hard_cap,
            )

        self._summary_caches: dict[int, PagedGlobalBlockSummaryCache] = {}

    def get_layer_summary_cache(
        self,
        layer_idx: int,
        kv_cache: torch.Tensor,
    ) -> PagedGlobalBlockSummaryCache:
        k_pages, _ = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        num_blocks = int(k_pages.shape[0])
        page_size = int(k_pages.shape[2])
        existing = self._summary_caches.get(layer_idx)
        # Never reallocate when kv_cache shrinks after vLLM ExtensibleKVCache.extend_kv_cache
        # commits fewer blocks than the initial virtual reservation; FULL CUDAGraphs captured
        # during warmup hold raw GPU pointers to `existing`'s buffers, so reallocating on shrink
        # would cause a CUDAGraph use-after-free!
        if (
            existing is None
            or existing.num_blocks < num_blocks
            or existing.device != kv_cache.device
        ):
            is_v3 = self.config.mode == "hnsar_v3"
            idx_dim = 128
            if is_v3 and self.hnsar_v3_cores is not None and str(layer_idx) in self.hnsar_v3_cores:
                idx_dim = int(self.hnsar_v3_cores[str(layer_idx)].indexer.head_dim)
            existing = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                num_kv_heads=self.num_kv_heads,
                page_size=page_size,
                head_dim=self.head_dim,
                need_hnsar_cmp=(
                    self.config.mode == "hnsar"
                    or (is_v3 and self.config.enable_cmp)
                ),
                need_hnsar_v3=is_v3,
                summary_kv_mode=self.config.summary_kv_mode,
                indexer_head_dim=idx_dim,
                device=kv_cache.device,
            )
            self._summary_caches[layer_idx] = existing
        return existing

    def get_decode_scratch(
        self,
        batch_size: int,
        max_blocks: int,
        device: torch.device,
    ) -> StaticSparseDecodeScratch:
        """Return pre-allocated static decode scratch buffers shared across all 13 Global layers."""
        req_b = max(32, int(batch_size))
        req_blk = max(1, int(max_blocks))
        existing = self._decode_scratch
        if (
            existing is not None
            and existing.device == device
            and existing.max_batch >= batch_size
            and existing.max_blocks >= max_blocks
        ):
            return existing
        if existing is not None:
            req_b = max(req_b, existing.max_batch)
            req_blk = max(req_blk, existing.max_blocks)
        if self.config.budget_ratio is not None:
            raw_cap = int(self.config.fractional_hard_cap)
            if self.config.budget_cap is not None:
                raw_cap = min(raw_cap, int(self.config.budget_cap))
        else:
            raw_cap = (
                int(self.config.budget_cap)
                if self.config.budget_cap is not None
                else req_blk * 16
            )
        max_k_topk = max(1, min((raw_cap + 15) // 16, req_blk))
        num_splits = 32 if raw_cap >= 4096 else 16
        existing = StaticSparseDecodeScratch(
            max_batch=req_b,
            max_blocks=req_blk,
            max_k_topk=max_k_topk,
            num_splits=num_splits,
            cmp_splits=32,
            need_hnsar=(self.config.mode == "hnsar"),
            device=device,
        )
        self._decode_scratch = existing
        return existing

    @torch.no_grad()
    def _compute_anchor_lse_from_paged_kv(
        self,
        q_bhd: torch.Tensor,
        k_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
        sink_pages: int,
        tail_pages: int,
    ) -> torch.Tensor:
        """Exact natural-log LSE over pinned sink + recent causal tail pages (`[2, 16, 1] float32`)."""
        num_pages = (seq_len + 15) // 16
        if sink_pages + tail_pages <= 0 or num_pages == 0:
            return torch.zeros(
                (self.num_kv_heads, self.gqa_group_size, 1),
                dtype=torch.float32,
                device=q_bhd.device,
            )

        s_end = min(sink_pages, num_pages)
        r_start = max(s_end, num_pages - tail_pages) if tail_pages > 0 else num_pages
        parts: list[torch.Tensor] = []
        if s_end > 0:
            parts.append(req_blocks[:s_end])
        if r_start < num_pages:
            parts.append(req_blocks[r_start:num_pages])
        if not parts:
            return torch.zeros(
                (self.num_kv_heads, self.gqa_group_size, 1),
                dtype=torch.float32,
                device=q_bhd.device,
            )
        anc_phys = (
            torch.cat(parts, dim=0).long() if len(parts) > 1 else parts[0].long()
        )
        has_tail = r_start < num_pages or s_end == num_pages

        # k_pages[anc_phys]: [P_anc, 2, 16, 128] -> [2, P_anc * 16, 128]
        k_anc = (
            k_pages.index_select(0, anc_phys)
            .to(torch.bfloat16)
            .permute(1, 0, 2, 3)
            .reshape(self.num_kv_heads, -1, self.head_dim)
        )
        rem = seq_len % 16
        if rem != 0 and has_tail:
            k_anc = k_anc.clone()
            k_anc[:, -(16 - rem) :, :] = 0.0
        q_bf16 = q_bhd.to(torch.bfloat16).view(
            self.num_kv_heads, self.gqa_group_size, self.head_dim
        )
        logits = (
            torch.bmm(q_bf16, k_anc.transpose(1, 2)).float() * self.sm_scale
        )  # [2, 16, P_anc * 16]
        if rem != 0 and has_tail:
            logits[:, :, -(16 - rem) :] = float("-inf")
        return torch.logsumexp(logits, dim=-1, keepdim=True)

    def _ensure_arange(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        if n > int(self._arange_long.numel()):
            new_n = max(n, int(self._arange_long.numel()) * 2)
            self._arange_long = torch.arange(
                new_n, device=self.device, dtype=torch.long
            )
            self._arange_i32 = torch.arange(
                new_n, device=self.device, dtype=torch.int32
            )
        return self._arange_long[:n], self._arange_i32[:n]

    @torch.no_grad()
    def _score_full_pages_quest(
        self,
        q_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        q_head_weights: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        k_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
        sink_pages: int,
        tail_pages: int,
        eps: float = 1e-6,
        gamma_grp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact NoPE Gate-Weighted Anchor-Normalized `Quest P=16` scores `[1, 2, num_full_pages]`."""
        num_full_pages = seq_len // 16
        if num_full_pages <= 0:
            return torch.empty(
                (1, self.num_kv_heads, 0), dtype=torch.float32, device=q_bhd.device
            )

        anc_lse = self._compute_anchor_lse_from_paged_kv(
            q_bhd=q_bhd,
            k_pages=k_pages,
            req_blocks=req_blocks,
            seq_len=seq_len,
            sink_pages=sink_pages,
            tail_pages=tail_pages,
        )  # [2, 16, 1]
        if gamma_grp is None:
            gamma_grp = (
                gate_bhd.float()
                .view(self.num_kv_heads, self.gqa_group_size, self.head_dim)
                .norm(p=2, dim=-1)
                * self.sm_scale
            )  # [2, 16]
        w_grp = q_head_weights.float().view(self.num_kv_heads, self.gqa_group_size)
        head_shift = torch.log(w_grp * gamma_grp + eps).unsqueeze(-1) - anc_lse  # [2, 16, 1]

        q_f32 = q_bhd.to(torch.bfloat16).float().view(
            self.num_kv_heads, self.gqa_group_size, self.head_dim
        )
        q_pos = F.relu(q_f32)
        q_neg = -F.relu(-q_f32)

        full_phys = req_blocks[:num_full_pages].long()
        if num_full_pages <= 8192:
            m_bmm = (
                summary_cache.page_k_min.index_select(0, full_phys)
                .permute(1, 2, 0)
                .float()
            )
            M_bmm = (
                summary_cache.page_k_max.index_select(0, full_phys)
                .permute(1, 2, 0)
                .float()
            )
            ub = (
                torch.bmm(q_pos, M_bmm) + torch.bmm(q_neg, m_bmm)
            ) * self.sm_scale
            return (ub + head_shift).amax(dim=1).unsqueeze(0)

        scores = torch.empty(
            (1, self.num_kv_heads, num_full_pages),
            dtype=torch.float32,
            device=q_bhd.device,
        )
        step = 8192
        for p0 in range(0, num_full_pages, step):
            p1 = min(p0 + step, num_full_pages)
            phys_c = full_phys[p0:p1]
            # [pc, 2, 128] -> [2, 128, pc]
            m_bmm = (
                summary_cache.page_k_min.index_select(0, phys_c)
                .permute(1, 2, 0)
                .float()
            )
            M_bmm = (
                summary_cache.page_k_max.index_select(0, phys_c)
                .permute(1, 2, 0)
                .float()
            )
            ub = (
                torch.bmm(q_pos, M_bmm) + torch.bmm(q_neg, m_bmm)
            ) * self.sm_scale
            scores[0, :, p0:p1] = (ub + head_shift).amax(dim=1)
        return scores

    @torch.no_grad()
    def _attend_selected_pages_decode_2kv(
        self,
        q_bhd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        sel_logical_2kv: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute exact BF16 TensorCore `16Q:1KV` (`2` independent KV page sets) decode attention.

        Args:
            q_bhd: ``[1, 32, 128]`` query tensor.
            k_pages, v_pages: ``[num_blocks, 2, 16, 128]`` vLLM paged KV views.
            req_blocks: ``[num_pages]`` sequence block table.
            sel_logical_2kv: ``[2, K_pages]`` unique logical page indices per KV head (`0 .. num_pages-1`).
            seq_len: Total cached sequence length (handles partial trailing page `seq_len % 16 != 0`).

        Returns:
            ``(u_slc [1, 32, 128], lse_slc [1, 32] float32 natural-log)``.
        """
        k_cnt = int(sel_logical_2kv.shape[1])
        sel_phys = req_blocks.long()[sel_logical_2kv.long()]  # [2, K_pages]
        # Advanced index [2, K_pages, 16, 128] -> [2, K_pages * 16, 128] bf16
        k_sel = (
            k_pages[sel_phys, self._g_idx_2]
            .to(torch.bfloat16)
            .reshape(self.num_kv_heads, k_cnt * 16, self.head_dim)
        )
        v_sel = (
            v_pages[sel_phys, self._g_idx_2]
            .to(torch.bfloat16)
            .reshape(self.num_kv_heads, k_cnt * 16, self.head_dim)
        )

        rem = seq_len % 16
        invalid_tok: torch.Tensor | None = None
        if rem != 0:
            last_log_page = seq_len // 16
            invalid_tok_2k = (
                (sel_logical_2kv == last_log_page).unsqueeze(-1)
                & (self._intra16 >= rem)
            ).reshape(self.num_kv_heads, k_cnt * 16)
            k_sel = k_sel.masked_fill(invalid_tok_2k.unsqueeze(-1), 0.0)
            v_sel = v_sel.masked_fill(invalid_tok_2k.unsqueeze(-1), 0.0)
            invalid_tok = invalid_tok_2k.unsqueeze(1)

        q_bf16 = q_bhd.to(torch.bfloat16).view(
            self.num_kv_heads, self.gqa_group_size, self.head_dim
        )
        logits = (
            torch.bmm(q_bf16, k_sel.transpose(1, 2)).float() * self.sm_scale
        )  # [2, 16, K_pages * 16]

        if invalid_tok is not None:
            logits.masked_fill_(invalid_tok, float("-inf"))

        lse_grp = torch.logsumexp(logits, dim=-1)  # [2, 16]
        probs = torch.exp(logits - lse_grp.unsqueeze(-1)).to(torch.bfloat16)
        u_grp = torch.bmm(probs, v_sel)  # [2, 16, 128]
        return (
            u_grp.reshape(1, self.num_qo_heads, self.head_dim).to(q_bhd.dtype),
            lse_grp.reshape(1, self.num_qo_heads),
        )

    @torch.no_grad()
    def _attend_block_sparse_prefill_from_paged_kv(
        self,
        q_thd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        blk_mask_2kv: torch.Tensor,
        seq_len: int,
        q_offset: int,
        qb_start: int,
        max_sel_kb: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy Triton paged block-sparse `64x64` causal prefill returning `(u_thd, lse_th)`.

        Handles ANY arbitrary `q_offset` (including APC `q_offset = 16`), ANY `q_len`, and ANY
        `seq_len` directly in-place over `vLLM`'s physical KV pages on CUDA with zero KV gather
        copy, zero FlashInfer BSR CPU plan(), and zero Python loop fallback.
        """
        if q_thd.is_cuda:
            return run_triton_paged_block_sparse_prefill(
                q_thd=q_thd,
                k_pages=k_pages,
                v_pages=v_pages,
                req_blocks=req_blocks,
                blk_mask_2kv=blk_mask_2kv,
                seq_len=seq_len,
                q_offset=q_offset,
                qb_start=qb_start,
                max_sel_kb=max_sel_kb,
            )

        # Pure CPU fallback (used only when unit tests run without CUDA):
        q_len, h_q, dim = q_thd.shape
        blk = 64
        mb = blk_mask_2kv.shape[2]
        device = q_thd.device
        num_pages = (seq_len + 15) // 16

        u_out = torch.empty((q_len, h_q, dim), dtype=q_thd.dtype, device=device)
        lse_out = torch.empty((q_len, h_q), dtype=torch.float32, device=device)

        q_bf16 = q_thd.to(torch.bfloat16).transpose(0, 1).reshape(
            self.num_kv_heads, self.gqa_group_size, q_len, dim
        )
        sub_p4 = torch.arange(4, device=device, dtype=torch.long).unsqueeze(0)
        intra16 = torch.arange(16, device=device, dtype=torch.long).unsqueeze(0)

        for r in range(mb):
            qb_g = qb_start + r
            t_glob0 = max(q_offset, qb_g * blk)
            t_glob1 = min(q_offset + q_len, (qb_g + 1) * blk)
            if t_glob0 >= t_glob1:
                continue
            loc0 = t_glob0 - q_offset
            loc1 = t_glob1 - q_offset
            tq = loc1 - loc0
            q_pos_r = torch.arange(
                t_glob0, t_glob1, device=device, dtype=torch.long
            ).view(1, tq, 1)

            for g in range(self.num_kv_heads):
                sel_kb = torch.nonzero(blk_mask_2kv[0, g, r], as_tuple=True)[0]
                sel_pages = (sel_kb.unsqueeze(1) * 4 + sub_p4).reshape(-1)
                sel_pages = sel_pages[sel_pages < num_pages]
                sel_phys = req_blocks.index_select(0, sel_pages).long()
                np_sel = int(sel_pages.numel())

                k_cat = (
                    k_pages.index_select(0, sel_phys)[:, g]
                    .to(torch.bfloat16)
                    .reshape(np_sel * 16, dim)
                )
                v_cat = (
                    v_pages.index_select(0, sel_phys)[:, g]
                    .to(torch.bfloat16)
                    .reshape(np_sel * 16, dim)
                )
                k_pos_r = (sel_pages.unsqueeze(1) * 16 + intra16).reshape(
                    1, 1, np_sel * 16
                )
                invalid_k_1d = k_pos_r.reshape(-1) >= seq_len
                if bool(invalid_k_1d.any().item()):
                    k_cat = k_cat.masked_fill(invalid_k_1d.unsqueeze(-1), 0.0)
                    v_cat = v_cat.masked_fill(invalid_k_1d.unsqueeze(-1), 0.0)

                q_sub = q_bf16[g, :, loc0:loc1, :].reshape(
                    self.gqa_group_size * tq, dim
                )
                logits = (
                    torch.matmul(q_sub, k_cat.T)
                    .float()
                    .view(self.gqa_group_size, tq, np_sel * 16)
                    * self.sm_scale
                )
                valid_kv = (k_pos_r <= q_pos_r) & (k_pos_r < seq_len)
                logits = logits.masked_fill(~valid_kv, float("-inf"))
                row_lse = torch.logsumexp(logits, dim=-1)  # [16, tq]
                probs = torch.exp(logits - row_lse.unsqueeze(-1)).to(torch.bfloat16)
                u_blk = torch.matmul(
                    probs.reshape(self.gqa_group_size * tq, np_sel * 16), v_cat
                ).view(self.gqa_group_size, tq, dim)

                h0 = g * self.gqa_group_size
                h1 = h0 + self.gqa_group_size
                u_out[loc0:loc1, h0:h1, :] = u_blk.transpose(0, 1).to(q_thd.dtype)
                lse_out[loc0:loc1, h0:h1] = row_lse.transpose(0, 1)

        return u_out, lse_out

    @torch.no_grad()
    def _score_hnsar_prefill_blocks_fast(
        self,
        q_thd: torch.Tensor,
        gate_thd: torch.Tensor,
        k_gate: torch.Tensor,
        fpack: dict[str, Any],
        q_offset: int,
    ) -> torch.Tensor:
        """Vectorized zero-loop AttnGate block-64 prefill scorer for arbitrary `q_offset` (`[1, 2, mb, nb]`)."""
        q_len = int(q_thd.shape[0])
        device = q_thd.device
        blk = 64
        qb_start = q_offset // blk
        qb_end = (q_offset + q_len + blk - 1) // blk
        mb = max(1, qb_end - qb_start)
        nb = int(k_gate.shape[2])

        pad_left = q_offset - qb_start * blk
        pad_right = qb_end * blk - (q_offset + q_len)

        qf = q_thd.float()  # [q_len, 32, 128]
        tok_gamma = gate_thd.float().norm(p=2, dim=-1) * self.sm_scale  # [q_len, 32]
        if pad_left > 0 or pad_right > 0:
            qf = F.pad(qf, (0, 0, 0, 0, pad_left, pad_right))
            tok_gamma = F.pad(tok_gamma, (0, 0, pad_left, pad_right))

        counts = torch.full((mb,), float(blk), dtype=torch.float32, device=device)
        if mb == 1:
            counts[0] = float(max(1, q_len))
        else:
            if pad_left > 0:
                counts[0] = float(max(1, blk - pad_left))
            if pad_right > 0:
                counts[-1] = float(max(1, blk - pad_right))

        inv_counts = 1.0 / counts
        q_blk = qf.view(mb, blk, self.num_qo_heads, self.head_dim).sum(
            dim=1
        ) * inv_counts.view(mb, 1, 1)  # [mb, 32, 128]
        blk_gamma = tok_gamma.view(mb, blk, self.num_qo_heads).sum(
            dim=1
        ) * inv_counts.view(mb, 1)  # [mb, 32]

        # [32, mb, 128] @ [32, 128, 64] -> [32, mb, 64] -> [2, 16 * mb, 64]
        q_proj = (
            torch.bmm(q_blk.transpose(0, 1), fpack["w_q_32"])
            .view(self.num_kv_heads, self.gqa_group_size * mb, -1)
        )
        k_gf = k_gate[0].float()  # [2, nb, 64]
        r_h = (
            torch.bmm(q_proj, k_gf.transpose(1, 2))
            .view(self.num_kv_heads, self.gqa_group_size, mb, nb)
            * fpack["gate_scale"]
        )
        head_bias = torch.log(
            fpack["w_q_head_grp"].unsqueeze(-1)
            * blk_gamma.transpose(0, 1).view(self.num_kv_heads, self.gqa_group_size, mb)
            + 1.0e-6
        ).unsqueeze(-1)  # [2, 16, mb, 1]
        return (r_h + head_bias).amax(dim=1).unsqueeze(0)  # [1, 2, mb, nb]

    @torch.no_grad()
    def _build_hnsar_prefill_mask_nosync(
        self,
        group_scores: torch.Tensor,
        seq_len: int,
        core: HNSARCore,
        qb_start: int,
    ) -> torch.Tensor:
        """Zero-CPU-sync H-NSAR block-64 causal prefill mask matching `SeerAttentionRAttnGate.build_prefill_block_mask`."""
        bsz, n_kv, mb, nb = group_scores.shape
        device = group_scores.device
        b_cap = self.config.budget_cap
        b_rat = self.config.budget_ratio

        seq_plan = compute_hnsar_budget_plan(
            seq_len=seq_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            decode_granularity="block64_as_4x16",
            fine16_candidate_multiplier=core.config.fine16_candidate_multiplier,
            fine16_budget_threshold=self.config.fine16_budget_threshold,
        )

        q_idx = torch.arange(qb_start, qb_start + mb, device=device).view(mb, 1)
        k_idx = torch.arange(nb, device=device).view(1, nb)
        causal_2d = k_idx <= q_idx

        if seq_plan.is_dense_passthrough:
            return causal_2d.view(1, 1, mb, nb).expand(bsz, n_kv, mb, nb).contiguous()

        sink_blks = (seq_plan.sink_tokens + 63) // 64
        tail_blks = max(1, (seq_plan.tail_tokens + 63) // 64)
        anchor_2d = causal_2d & (
            (k_idx < sink_blks) | (k_idx >= (q_idx - tail_blks + 1))
        )
        mask_out = anchor_2d.view(1, 1, mb, nb).expand(bsz, n_kv, mb, nb).clone()

        if seq_plan.slc_dyn_blocks64 <= 0:
            return mask_out

        cand_2d = causal_2d & (~anchor_2d)
        masked_scores = group_scores.masked_fill(
            ~cand_2d.view(1, 1, mb, nb), float("-inf")
        )

        dense_rows: list[int] = []
        take_all_cand_rows: list[int] = []
        rows_by_k: dict[int, list[int]] = {}

        for r in range(mb):
            qb_glob = qb_start + r
            prefix_len = min(seq_len, (qb_glob + 1) * 64)
            row_plan = compute_hnsar_budget_plan(
                seq_len=prefix_len,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                fractional_min_budget=self.config.fractional_min_budget,
                fractional_hard_cap=self.config.fractional_hard_cap,
                decode_granularity="block64_as_4x16",
                fine16_candidate_multiplier=core.config.fine16_candidate_multiplier,
                fine16_budget_threshold=self.config.fine16_budget_threshold,
            )
            if row_plan.is_dense_passthrough:
                dense_rows.append(r)
                continue
            # Pure Python candidate count (exact match to cand_2d[r].sum(), zero GPU sync!):
            k_upper = min(nb, qb_glob + 1)
            k_tail_start = qb_glob - tail_blks + 1
            avail_cand = max(0, min(k_upper, k_tail_start) - sink_blks)
            if avail_cand == 0:
                continue
            k_take = min(avail_cand, row_plan.slc_dyn_blocks64)
            if k_take <= 0:
                continue
            if k_take >= avail_cand:
                take_all_cand_rows.append(r)
            else:
                rows_by_k.setdefault(k_take, []).append(r)

        if dense_rows:
            d_t = torch.tensor(dense_rows, device=device, dtype=torch.long)
            mask_out[:, :, d_t, :] = causal_2d[d_t].view(1, 1, -1, nb)

        if take_all_cand_rows:
            ta_t = torch.tensor(take_all_cand_rows, device=device, dtype=torch.long)
            mask_out[:, :, ta_t, :] = mask_out[:, :, ta_t, :] | cand_2d[ta_t].view(
                1, 1, -1, nb
            )

        for k_take, r_list in rows_by_k.items():
            r_t = torch.tensor(r_list, device=device, dtype=torch.long)
            topk_idx = torch.topk(
                masked_scores[:, :, r_t, :], k=k_take, dim=-1
            ).indices
            sub = mask_out[:, :, r_t, :]
            sub.scatter_(-1, topk_idx, True)
            mask_out[:, :, r_t, :] = sub

        return mask_out

    @torch.no_grad()
    def _build_tier1_prefill_mask_nosync(
        self,
        group_scores: torch.Tensor,
        qb_start: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Zero-CPU-sync Quest-Calibrated / Quest-Free block-64 prefill mask."""
        assert self.tier1_cfg is not None
        if self.tier1_cfg.budget_ratio is not None:
            return build_tier1_prefill_block_mask(
                group_scores=group_scores,
                qb_start=qb_start,
                k_len=seq_len,
                config=self.tier1_cfg,
            )

        bsz, h_kv, mb, nb = group_scores.shape
        device = group_scores.device
        b_cap = self.tier1_cfg.budget_cap
        q_idx = torch.arange(qb_start, qb_start + mb, device=device).view(mb, 1)
        k_idx = torch.arange(nb, device=device).view(1, nb)
        causal_2d = k_idx <= q_idx

        if b_cap is None or int(b_cap) >= seq_len:
            return causal_2d.view(1, 1, mb, nb).expand(bsz, h_kv, mb, nb).contiguous()

        ref_plan = compute_tier1_budget_plan(
            seq_len=max(seq_len, int(b_cap) + 64),
            budget_cap=b_cap,
            budget_ratio=None,
            fractional_min_budget=self.tier1_cfg.fractional_min_budget,
            fractional_hard_cap=self.tier1_cfg.fractional_hard_cap,
            stride_16k=self.tier1_cfg.xattention_stride_16k,
            stride_sub16k=self.tier1_cfg.xattention_stride_sub16k,
        )
        max_kb_row = torch.clamp(q_idx + 1, max=nb)
        dense_rows_m = ((q_idx + 1) * 64 <= int(b_cap)) | (
            max_kb_row <= ref_plan.total_active_blocks64
        )
        sink_end = ref_plan.sink_blocks64
        loc_start_row = torch.clamp(max_kb_row - ref_plan.local_blocks64, min=sink_end)
        anchor_2d = causal_2d & (
            dense_rows_m | (k_idx < sink_end) | (k_idx >= loc_start_row)
        )
        mask_out = anchor_2d.view(1, 1, mb, nb).expand(bsz, h_kv, mb, nb).clone()

        k_dyn = ref_plan.dyn_blocks64
        if k_dyn <= 0:
            return mask_out

        cand_2d = causal_2d & (~anchor_2d)
        take_all_list: list[int] = []
        topk_list: list[int] = []
        for r in range(mb):
            qb_g = qb_start + r
            mk = min(nb, qb_g + 1)
            if ((qb_g + 1) * 64 <= int(b_cap)) or (mk <= ref_plan.total_active_blocks64):
                continue
            ls = max(sink_end, mk - ref_plan.local_blocks64)
            avail = max(0, ls - sink_end)
            if 0 < avail <= k_dyn:
                take_all_list.append(r)
            elif avail > k_dyn:
                topk_list.append(r)

        if take_all_list:
            ta_t = torch.tensor(take_all_list, device=device, dtype=torch.long)
            mask_out[:, :, ta_t, :] = mask_out[:, :, ta_t, :] | cand_2d[ta_t].view(
                1, 1, -1, nb
            )
        if topk_list:
            tk_t = torch.tensor(topk_list, device=device, dtype=torch.long)
            sub_scores = group_scores[:, :, tk_t, :].masked_fill(
                ~cand_2d[tk_t].view(1, 1, -1, nb), float("-inf")
            )
            top_idx = torch.topk(sub_scores, k=k_dyn, dim=-1).indices
            sub_mask = mask_out[:, :, tk_t, :]
            sub_mask.scatter_(-1, top_idx, True)
            mask_out[:, :, tk_t, :] = sub_mask
        return mask_out

    @torch.no_grad()
    def _forward_single_request_dense_from_paged_kv(
        self,
        q_thd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """Exact dense causal fallback for a short request inside a mixed short+long batch."""
        q_len = int(q_thd.shape[0])
        num_pages = (seq_len + 15) // 16
        if q_len == 1:
            all_pages = (
                torch.arange(num_pages, device=q_thd.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(self.num_kv_heads, -1)
            )
            u_slc, _ = self._attend_selected_pages_decode_2kv(
                q_bhd=q_thd,
                k_pages=k_pages,
                v_pages=v_pages,
                req_blocks=req_blocks,
                sel_logical_2kv=all_pages,
                seq_len=seq_len,
            )
            return u_slc

        from ..runtime.env import compat_flash_attn_func as flash_attn_func

        phys = req_blocks[:num_pages].long()
        # [num_pages, 2, 16, 128] -> [1, seq_len, 2, 128]
        k_bshd = (
            k_pages.index_select(0, phys)
            .transpose(1, 2)
            .reshape(1, num_pages * 16, self.num_kv_heads, self.head_dim)[
                :, :seq_len, :, :
            ]
            .to(torch.bfloat16)
        )
        v_bshd = (
            v_pages.index_select(0, phys)
            .transpose(1, 2)
            .reshape(1, num_pages * 16, self.num_kv_heads, self.head_dim)[
                :, :seq_len, :, :
            ]
            .to(torch.bfloat16)
        )
        u_bshd = flash_attn_func(
            q_thd.unsqueeze(0).to(torch.bfloat16),
            k_bshd,
            v_bshd,
            causal=True,
            softmax_scale=self.sm_scale,
        )
        return u_bshd.squeeze(0).to(q_thd.dtype)

    @torch.no_grad()
    def _fast_hnsar_fusion_decode(
        self,
        qf_32_128: torch.Tensor,
        gf_32_128: torch.Tensor,
        u_slc_bhd: torch.Tensor,
        lse_slc_bh: torch.Tensor,
        k_cmp_2nd: torch.Tensor,
        v_cmp_2nd: torch.Tensor,
        n_rem_2n: torch.Tensor,
        fpack: dict[str, Any],
        out_dtype: torch.dtype,
        slc_budget_tokens: float,
    ) -> torch.Tensor:
        """Vectorized zero-einsum `H-NSAR` decode branch fusion (`[2, 16, N_cmp]` fused `bmm`)."""
        q_grp = qf_32_128.view(self.num_kv_heads, self.gqa_group_size, self.head_dim)
        raw_dots = (
            torch.bmm(q_grp, k_cmp_2nd.float().transpose(1, 2)) * self.sm_scale
        )  # [2, 16, N_cmp]

        is_online_lse = fpack["fusion_mode"] == "online_lse"
        if is_online_lse:
            scaled_dots = fpack["alpha_cmp_grp"] * raw_dots
        else:
            scaled_dots = raw_dots

        valid_rem = n_rem_2n > 0  # [2, N_cmp]
        n_rem_f = n_rem_2n.float()
        log_n_rem = torch.where(
            valid_rem,
            torch.log(n_rem_f.clamp_min(1.0)),
            torch.zeros_like(n_rem_f),
        ).unsqueeze(1)  # [2, 1, N_cmp]

        row_has_rem_g = valid_rem.any(dim=-1)  # [2]
        row_has_rem_h = row_has_rem_g.repeat_interleave(self.gqa_group_size)  # [32]

        s_cmp = torch.where(
            valid_rem.unsqueeze(1),
            scaled_dots + log_n_rem,
            torch.full_like(scaled_dots, float("-inf")),
        )
        safe_s_cmp = torch.where(
            row_has_rem_g.view(self.num_kv_heads, 1, 1),
            s_cmp,
            torch.zeros_like(s_cmp),
        )
        lse_cmp_raw = torch.logsumexp(safe_s_cmp, dim=-1).reshape(self.num_qo_heads)
        probs_cmp = torch.softmax(safe_s_cmp, dim=-1)  # [2, 16, N_cmp]
        u_cmp_raw = torch.bmm(probs_cmp, v_cmp_2nd.float()).reshape(
            self.num_qo_heads, self.head_dim
        )
        u_cmp = torch.where(
            row_has_rem_h.unsqueeze(-1), u_cmp_raw, torch.zeros_like(u_cmp_raw)
        )

        if is_online_lse:
            n_rem_row_sum = n_rem_f.sum(dim=-1).repeat_interleave(self.gqa_group_size)
            scale_rem = torch.clamp(
                slc_budget_tokens / n_rem_row_sum.clamp_min(1.0),
                max=1.0,
            )
            log_scale_rem = torch.log(scale_rem.clamp_min(1.0e-12))
            psi = (
                fpack["delta_lh"]
                + (qf_32_128 * fpack["w_psi_q"]).sum(dim=-1)
                + (gf_32_128 * fpack["w_psi_g"]).sum(dim=-1)
            )
            merge_logit = lse_cmp_raw + log_scale_rem + psi - lse_slc_bh[0].float()
            lam_cmp = torch.where(
                row_has_rem_h,
                torch.sigmoid(merge_logit),
                torch.zeros_like(merge_logit),
            )
            lam_slc = 1.0 - lam_cmp
        else:
            lam_slc = torch.sigmoid(
                fpack["nsa_b_slc"]
                + (qf_32_128 * fpack["nsa_w_slc_q"]).sum(dim=-1)
                + (gf_32_128 * fpack["nsa_w_slc_g"]).sum(dim=-1)
            )
            g_cmp_raw = torch.sigmoid(
                fpack["nsa_b_cmp"]
                + (qf_32_128 * fpack["nsa_w_cmp_q"]).sum(dim=-1)
                + (gf_32_128 * fpack["nsa_w_cmp_g"]).sum(dim=-1)
            )
            lam_cmp = torch.where(row_has_rem_h, g_cmp_raw, torch.zeros_like(g_cmp_raw))

        u_fused = (
            lam_slc.unsqueeze(-1) * u_slc_bhd[0].float()
            + lam_cmp.unsqueeze(-1) * u_cmp
        )
        return u_fused.unsqueeze(0).to(out_dtype)

    @torch.no_grad()
    def _forward_hnsar_decode_request(
        self,
        layer_idx: int,
        q_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Execute vectorized `H-NSAR` (`P=16` sub-page / `B=64` block routing + `cmp` + Online-LSE merge) decode."""
        assert self.hnsar_cores is not None
        core: HNSARCore = self.hnsar_cores[str(layer_idx)]  # type: ignore[assignment]
        fpack = self._hnsar_fast[layer_idx]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_bhd.device

        plan = compute_hnsar_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            fine16_candidate_multiplier=core.config.fine16_candidate_multiplier,
            fine16_budget_threshold=self.config.fine16_budget_threshold,
        )

        num_pages = (seq_len + 15) // 16
        num_full_pages = seq_len // 16
        sink_pages = min(num_pages, plan.sink_tokens // 16)
        tail_pages = min(max(0, num_pages - sink_pages), plan.tail_tokens // 16)
        tail_start = num_pages - tail_pages

        # On 63/64 decode steps (seq_len % 64 != 0), the trailing partial 64-token block sits
        # completely inside the pinned recent tail anchor (`n_rem == 0`), so compressing it is a no-op.
        skip_partial_tail = (
            (seq_len % 64 != 0)
            and (seq_len >= 64)
            and (tail_pages * 16 >= plan.cmp_block_size + 64)
        )
        k_gate, k_cmp64, v_cmp64, valid_counts64 = (
            summary_cache.build_sequence_hnsar_block64_summaries(
                kv_cache=kv_cache,
                req_blocks=req_blocks,
                seq_len=seq_len,
                core=core,
                w_k_f=fpack["w_k_f"],
                skip_partial_tail_block=skip_partial_tail,
            )
        )
        n_blk64 = int(k_gate.shape[2])
        n_blk64_full_seq = (seq_len + 63) // 64
        arange_l, arange_i = self._ensure_arange(max(num_pages, n_blk64_full_seq * 4))

        # Vectorized zero-einsum AttnGate block scoring across both KV heads [2, 16, ...]:
        qf_32 = q_bhd[0].float()  # [32, 128]
        gf_32 = gate_bhd[0].float()  # [32, 128]
        gamma_grp = (
            gf_32.view(self.num_kv_heads, self.gqa_group_size, self.head_dim).norm(
                p=2, dim=-1
            )
            * self.sm_scale
        )  # [2, 16]
        q_proj = torch.bmm(qf_32.unsqueeze(1), fpack["w_q_32"]).view(
            self.num_kv_heads, self.gqa_group_size, -1
        )  # [2, 16, 64]
        r_h = (
            torch.bmm(q_proj, k_gate[0].float().transpose(1, 2))
            * fpack["gate_scale"]
        )  # [2, 16, n_blk64]
        head_bias = torch.log(fpack["w_q_head_grp"] * gamma_grp + 1e-6).unsqueeze(-1)
        blk_scores_2n = (r_h + head_bias).amax(dim=1)  # [2, n_blk64]

        # Build anchor logical pages [0..sink_pages) U [tail_start..num_pages) using cached arange:
        if sink_pages > 0 and tail_start < num_pages:
            anc_1d = torch.cat(
                [arange_l[:sink_pages], arange_l[tail_start:num_pages]], dim=0
            )
        elif sink_pages > 0:
            anc_1d = arange_l[:sink_pages]
        elif tail_start < num_pages:
            anc_1d = arange_l[tail_start:num_pages]
        else:
            anc_1d = arange_l[:0]
        anc_2kv = anc_1d.unsqueeze(0).expand(self.num_kv_heads, -1)

        if plan.decode_granularity == "block64_as_4x16":
            # Pure arithmetic non-anchor block bounds (zero CPU-GPU sync!):
            first_dyn_blk = (sink_pages + 3) // 4
            last_dyn_blk = min(n_blk64, tail_start // 4)
            avail_blks = max(0, last_dyn_blk - first_dyn_blk)
            k_take_blk = min(avail_blks, plan.slc_dyn_blocks64)
            if k_take_blk > 0:
                cand_blk_scores = blk_scores_2n[:, first_dyn_blk:last_dyn_blk]
                top_blks = (
                    torch.topk(cand_blk_scores, k=k_take_blk, dim=-1).indices
                    + first_dyn_blk
                )  # [2, k_take_blk]
                dyn_2kv = (top_blks.unsqueeze(-1) * 4 + self._sub4).reshape(
                    self.num_kv_heads, k_take_blk * 4
                )
                sel_logical_2kv = torch.cat([anc_2kv, dyn_2kv], dim=1)
            else:
                sel_logical_2kv = anc_2kv
        else:
            # H-NSAR-Fine16 hybrid (`z_quest + 0.35 * z_attngate` directly over contiguous mid slice):
            mid_end = min(tail_start, num_full_pages)
            avail_mid_pages = max(0, mid_end - sink_pages)
            k_take_p = min(avail_mid_pages, plan.slc_dyn_pages16)
            if k_take_p > 0 and num_full_pages > 0:
                quest_scores = self._score_full_pages_quest(
                    q_bhd=q_bhd,
                    gate_bhd=gate_bhd,
                    q_head_weights=fpack["w_q_head_32"],
                    summary_cache=summary_cache,
                    k_pages=k_pages,
                    req_blocks=req_blocks,
                    seq_len=seq_len,
                    sink_pages=sink_pages,
                    tail_pages=tail_pages,
                    gamma_grp=gamma_grp,
                )[0]  # [2, num_full_pages]
                q_mid = quest_scores[:, sink_pages:mid_end]
                a_mid = blk_scores_2n.repeat_interleave(4, dim=-1)[
                    :, sink_pages:mid_end
                ]
                z_q = (q_mid - q_mid.mean(dim=-1, keepdim=True)) * torch.rsqrt(
                    q_mid.var(dim=-1, correction=0, keepdim=True) + 1.0e-10
                )
                z_a = (a_mid - a_mid.mean(dim=-1, keepdim=True)) * torch.rsqrt(
                    a_mid.var(dim=-1, correction=0, keepdim=True) + 1.0e-10
                )
                hyb = z_q + 0.35 * z_a
                if float(self.config.page_continuity_alpha) > 0.0:
                    hyb = apply_page_continuity_propagation(
                        hyb,
                        torch.ones_like(hyb, dtype=torch.bool),
                        float(self.config.page_continuity_alpha),
                    )
                dyn_2kv = (
                    torch.topk(hyb, k=k_take_p, dim=-1).indices + sink_pages
                )  # [2, k_take_p]
                sel_logical_2kv = torch.cat([anc_2kv, dyn_2kv], dim=1)
            else:
                sel_logical_2kv = anc_2kv

        u_slc, lse_slc = self._attend_selected_pages_decode_2kv(
            q_bhd=q_bhd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            sel_logical_2kv=sel_logical_2kv,
            seq_len=seq_len,
        )

        # Exact per-block64 unselected token count n_rem -> dyadic pyramid -> Convex Online-LSE merge:
        page_sel_mask = torch.zeros(
            (self.num_kv_heads, n_blk64_full_seq * 4), dtype=torch.bool, device=device
        )
        page_sel_mask.scatter_(1, sel_logical_2kv, True)
        p_tok_counts = torch.clamp(
            seq_len - arange_i[: n_blk64 * 4] * 16, min=0, max=16
        )  # [n_blk64 * 4]
        sel_tok_per_blk64 = (
            (page_sel_mask[:, : n_blk64 * 4].to(torch.int32) * p_tok_counts.unsqueeze(0))
            .view(self.num_kv_heads, n_blk64, 4)
            .sum(dim=-1)
        )  # [2, n_blk64]
        rem_64 = torch.clamp(valid_counts64.unsqueeze(0) - sel_tok_per_blk64, min=0)  # [2, n_blk64]

        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        if plan.dyadic_level_m > 0:
            grp_m = 1 << int(plan.dyadic_level_m)
            n_sup = (n_blk64 + grp_m - 1) // grp_m
            pad_b = n_sup * grp_m - n_blk64
            if pad_b > 0:
                rem_64 = F.pad(rem_64, (0, pad_b), value=0)
            n_rem_2n = (
                rem_64.view(self.num_kv_heads, n_sup, grp_m)
                .sum(dim=-1)
                .to(torch.int32)
            )
        else:
            n_rem_2n = rem_64.to(torch.int32)
            n_sup = n_blk64

        slc_cap = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        u_fused = self._fast_hnsar_fusion_decode(
            qf_32_128=qf_32,
            gf_32_128=gf_32,
            u_slc_bhd=u_slc,
            lse_slc_bh=lse_slc,
            k_cmp_2nd=k_cmp[0],
            v_cmp_2nd=v_cmp[0],
            n_rem_2n=n_rem_2n,
            fpack=fpack,
            out_dtype=q_bhd.dtype,
            slc_budget_tokens=slc_cap,
        )

        # Pure Python active-KV accounting (zero CPU-GPU sync!):
        pad_tail = (16 - (seq_len % 16)) % 16 if tail_pages > 0 else 0
        slc_active = min(seq_len, int(sel_logical_2kv.shape[1]) * 16 - pad_tail)
        cmp_active = max(0, n_sup - (slc_active // plan.cmp_block_size))
        return u_fused, min(seq_len, slc_active + cmp_active)

    @torch.no_grad()
    def _forward_hnsar_decode_batch(
        self,
        layer_idx: int,
        q_batch: torch.Tensor,
        g_batch: torch.Tensor,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks_list: list[torch.Tensor],
        seq_lens_list: list[int],
        plan: Any,
    ) -> tuple[torch.Tensor, list[int]]:
        """True GPU-batched `H-NSAR` decode across `B >= 2` concurrent requests (`[B*2, 16, ...]`)."""
        assert self.hnsar_cores is not None
        core: HNSARCore = self.hnsar_cores[str(layer_idx)]  # type: ignore[assignment]
        fpack = self._hnsar_fast[layer_idx]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_batch.device
        bsz = len(seq_lens_list)
        b2 = bsz * self.num_kv_heads

        num_pages_list = [(s + 15) // 16 for s in seq_lens_list]
        num_full_pages_list = [s // 16 for s in seq_lens_list]
        n_full_blk64_list = [s // 64 for s in seq_lens_list]
        max_pages = max(num_pages_list)
        max_full_pages = max(num_full_pages_list)
        max_nb64 = max(n_full_blk64_list)
        max_nb64_full_seq = max((s + 63) // 64 for s in seq_lens_list)

        sink_p = plan.sink_tokens // 16
        tail_p = plan.tail_tokens // 16
        anc_p = sink_p + tail_p

        arange_l, arange_i = self._ensure_arange(max(max_pages, max_nb64_full_seq * 4))

        bt_pad = torch.zeros((bsz, max_pages), dtype=torch.long, device=device)
        for bi, (rb, np_i) in enumerate(zip(req_blocks_list, num_pages_list)):
            bt_pad[bi, :np_i] = rb[:np_i].long()

        # 1. Single-sync batched `cmp16` refresh + vectorized Block-64 summaries:
        summary_cache._ensure_full_page_cmp16_batch(
            kv_cache, bt_pad, n_full_blk64_list, core
        )
        full_phys_b = bt_pad[:, : max_nb64 * 4].reshape(-1)  # [B * max_nb64 * 4]
        p_max = (
            summary_cache.page_k_max.index_select(0, full_phys_b)
            .view(bsz, max_nb64, 4, self.num_kv_heads, self.head_dim)
            .amax(dim=2)
            .permute(0, 2, 1, 3)
            .float()
        )  # [B, 2, max_nb64, 128]
        p_min = (
            summary_cache.page_k_min.index_select(0, full_phys_b)
            .view(bsz, max_nb64, 4, self.num_kv_heads, self.head_dim)
            .amin(dim=2)
            .permute(0, 2, 1, 3)
            .float()
        )
        p_avg = (
            summary_cache.page_k_avg.index_select(0, full_phys_b)
            .float()
            .view(bsz, max_nb64, 4, self.num_kv_heads, self.head_dim)
            .mean(dim=2)
            .permute(0, 2, 1, 3)
        )
        phi_b2 = torch.cat([p_max, p_min, p_avg], dim=-1).reshape(
            b2, max_nb64, 3 * self.head_dim
        )  # [B*2, max_nb64, 384]
        wk_b2 = (
            fpack["w_k_f"]
            .unsqueeze(0)
            .expand(bsz, -1, -1, -1)
            .reshape(b2, 3 * self.head_dim, -1)
        )
        k_gate_b2 = torch.bmm(phi_b2, wk_b2).to(torch.bfloat16).float()  # [B*2, max_nb64, 64]

        assert (
            summary_cache.page_k_cmp16 is not None
            and summary_cache.page_v_cmp16 is not None
            and summary_cache.page_dma_lse16 is not None
        )
        lse4 = (
            summary_cache.page_dma_lse16.index_select(0, full_phys_b)
            .view(bsz, max_nb64, 4, self.num_kv_heads)
            .permute(0, 3, 1, 2)
        )  # [B, 2, max_nb64, 4]
        w4 = torch.softmax(lse4, dim=-1).unsqueeze(-1)
        kc4 = (
            summary_cache.page_k_cmp16.index_select(0, full_phys_b)
            .float()
            .view(bsz, max_nb64, 4, self.num_kv_heads, self.head_dim)
            .permute(0, 3, 1, 2, 4)
        )
        vc4 = (
            summary_cache.page_v_cmp16.index_select(0, full_phys_b)
            .float()
            .view(bsz, max_nb64, 4, self.num_kv_heads, self.head_dim)
            .permute(0, 3, 1, 2, 4)
        )
        k_cmp64_b = (w4 * kc4).sum(dim=3).to(torch.bfloat16)  # [B, 2, max_nb64, 128]
        v_cmp64_b = (w4 * vc4).sum(dim=3).to(torch.bfloat16)

        # 2. Vectorized AttnGate block scoring across all B requests:
        qf_b = q_batch.float()  # [B, 32, 128]
        gf_b = g_batch.float()  # [B, 32, 128]
        gamma_grp = (
            gf_b.view(bsz, self.num_kv_heads, self.gqa_group_size, self.head_dim).norm(
                p=2, dim=-1
            )
            * self.sm_scale
        )  # [B, 2, 16]
        # [32, B, 128] @ [32, 128, 64] -> [32, B, 64] -> [B*2, 16, 64]
        q_proj_b2 = (
            torch.bmm(qf_b.transpose(0, 1), fpack["w_q_32"])
            .transpose(0, 1)
            .reshape(b2, self.gqa_group_size, -1)
        )
        r_h = (
            torch.bmm(q_proj_b2, k_gate_b2.transpose(1, 2)) * fpack["gate_scale"]
        )  # [B*2, 16, max_nb64]
        head_bias = (
            torch.log(fpack["w_q_head_grp"].unsqueeze(0) * gamma_grp + 1e-6)
            .reshape(b2, self.gqa_group_size, 1)
        )
        blk_scores_b = (r_h + head_bias).amax(dim=1).view(bsz, self.num_kv_heads, max_nb64)

        # 3. Anchor logical indices [B, anc_p] + dynamic page selection:
        num_pages_t = torch.tensor(num_pages_list, dtype=torch.long, device=device)
        s_lens_t = torch.tensor(seq_lens_list, dtype=torch.long, device=device)
        anc_parts: list[torch.Tensor] = []
        if sink_p > 0:
            anc_parts.append(arange_l[:sink_p].unsqueeze(0).expand(bsz, -1))
        if tail_p > 0:
            tail_starts_t = (num_pages_t - tail_p).unsqueeze(1)  # [B, 1]
            anc_parts.append(tail_starts_t + arange_l[:tail_p].unsqueeze(0))
        anc_logical_b = (
            torch.cat(anc_parts, dim=1) if len(anc_parts) > 1 else anc_parts[0]
        )  # [B, anc_p]
        anc_2kv_b = anc_logical_b.unsqueeze(1).expand(bsz, self.num_kv_heads, anc_p)

        q_bf16_b2 = q_batch.to(torch.bfloat16).view(
            b2, self.gqa_group_size, self.head_dim
        )

        if plan.decode_granularity == "block64_as_4x16":
            first_dyn_blk = (sink_p + 3) // 4
            last_dyn_blk_t = torch.clamp((num_pages_t - tail_p) // 4, max=max_nb64)
            b_idx = arange_l[:max_nb64].unsqueeze(0)
            cand_blk_mask = (b_idx >= first_dyn_blk) & (b_idx < last_dyn_blk_t.unsqueeze(1))
            cand_scores = blk_scores_b.masked_fill(
                ~cand_blk_mask.unsqueeze(1), float("-inf")
            )
            k_take_blk = plan.slc_dyn_blocks64
            top_blks = torch.topk(cand_scores, k=k_take_blk, dim=-1).indices  # [B, 2, k_take_blk]
            dyn_2kv_b = (
                top_blks.unsqueeze(-1) * 4 + self._sub4.unsqueeze(0)
            ).reshape(bsz, self.num_kv_heads, k_take_blk * 4)
            sel_logical_b = torch.cat([anc_2kv_b, dyn_2kv_b], dim=2)
        else:
            # Batched Anchor LSE + Quest P=16 scoring across [B*2, 16, max_full_pages]:
            anc_phys_b = bt_pad.gather(1, anc_logical_b).reshape(-1)  # [B * anc_p]
            k_anc_b2 = (
                k_pages.index_select(0, anc_phys_b)
                .to(torch.bfloat16)
                .view(bsz, anc_p, self.num_kv_heads, 16, self.head_dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(b2, anc_p * 16, self.head_dim)
            )
            inv_tail_b2: torch.Tensor | None = None
            if tail_p > 0:
                rems_t = s_lens_t % 16  # [B]
                has_rem = rems_t != 0
                if bool(has_rem.any()):
                    intra_anc = arange_l[:16].unsqueeze(0)  # [1, 16]
                    inv_tail16 = (
                        has_rem.unsqueeze(1) & (intra_anc >= rems_t.unsqueeze(1))
                    )  # [B, 16]
                    inv_tail_2d = (
                        inv_tail16.unsqueeze(1)
                        .expand(bsz, self.num_kv_heads, 16)
                        .reshape(b2, 16)
                    )
                    k_anc_b2 = k_anc_b2.clone()
                    k_anc_b2[:, -16:, :].masked_fill_(inv_tail_2d.unsqueeze(-1), 0.0)
                    inv_tail_b2 = inv_tail_2d.unsqueeze(1)
            logits_anc = (
                torch.bmm(q_bf16_b2, k_anc_b2.transpose(1, 2)).float() * self.sm_scale
            )  # [B*2, 16, anc_p * 16]
            if inv_tail_b2 is not None:
                logits_anc[:, :, -16:].masked_fill_(inv_tail_b2, float("-inf"))
            anc_lse_b2 = torch.logsumexp(logits_anc, dim=-1, keepdim=True)  # [B*2, 16, 1]
            head_shift_b2 = head_bias - anc_lse_b2  # [B*2, 16, 1]

            q_f32_b2 = q_bf16_b2.float()
            q_pos_b2 = F.relu(q_f32_b2)
            q_neg_b2 = -F.relu(-q_f32_b2)
            quest_scores_b = torch.empty(
                (bsz, self.num_kv_heads, max_full_pages),
                dtype=torch.float32,
                device=device,
            )
            step_p = 4096
            for p0 in range(0, max_full_pages, step_p):
                p1 = min(p0 + step_p, max_full_pages)
                pc = p1 - p0
                phys_c = bt_pad[:, p0:p1].reshape(-1)
                m_bmm = (
                    summary_cache.page_k_min.index_select(0, phys_c)
                    .view(bsz, pc, self.num_kv_heads, self.head_dim)
                    .permute(0, 2, 3, 1)
                    .reshape(b2, self.head_dim, pc)
                    .float()
                )
                M_bmm = (
                    summary_cache.page_k_max.index_select(0, phys_c)
                    .view(bsz, pc, self.num_kv_heads, self.head_dim)
                    .permute(0, 2, 3, 1)
                    .reshape(b2, self.head_dim, pc)
                    .float()
                )
                ub = (
                    torch.bmm(q_pos_b2, M_bmm)
                    + torch.bmm(q_neg_b2, m_bmm)
                ) * self.sm_scale
                quest_scores_b[:, :, p0:p1] = (
                    (ub + head_shift_b2)
                    .amax(dim=1)
                    .view(bsz, self.num_kv_heads, pc)
                )

            ag_page_b = blk_scores_b.repeat_interleave(4, dim=-1)[:, :, :max_full_pages]
            if ag_page_b.shape[2] < max_full_pages:
                ag_page_b = F.pad(
                    ag_page_b, (0, max_full_pages - ag_page_b.shape[2]), value=0.0
                )
            num_full_pages_t = torch.tensor(
                num_full_pages_list, dtype=torch.long, device=device
            )
            mid_end_t = torch.minimum(num_pages_t - tail_p, num_full_pages_t)
            p_idx = arange_l[:max_full_pages].unsqueeze(0)
            cand_mask = (
                ((p_idx >= sink_p) & (p_idx < mid_end_t.unsqueeze(1)))
                .unsqueeze(1)
                .expand(bsz, self.num_kv_heads, max_full_pages)
            )
            z_q = _masked_zscore_last_dim(quest_scores_b, cand_mask)
            z_a = _masked_zscore_last_dim(ag_page_b, cand_mask)
            hyb = torch.where(
                cand_mask, z_q + 0.35 * z_a, torch.full_like(z_q, float("-inf"))
            )
            k_take_p = plan.slc_dyn_pages16
            dyn_2kv_b = torch.topk(hyb, k=k_take_p, dim=-1).indices  # [B, 2, k_take_p]
            sel_logical_b = torch.cat([anc_2kv_b, dyn_2kv_b], dim=2)

        # 4. Batched `slc` attention across [B*2, 16, K_pages * 16]:
        k_cnt = int(sel_logical_b.shape[2])
        sel_phys_b = (
            bt_pad.unsqueeze(1)
            .expand(bsz, self.num_kv_heads, max_pages)
            .gather(2, sel_logical_b)
        )  # [B, 2, k_cnt]
        g_idx_b = (
            torch.arange(self.num_kv_heads, device=device, dtype=torch.long)
            .view(1, self.num_kv_heads, 1)
            .expand(bsz, self.num_kv_heads, k_cnt)
        )
        k_sel_b2 = (
            k_pages[sel_phys_b, g_idx_b]
            .to(torch.bfloat16)
            .reshape(b2, k_cnt * 16, self.head_dim)
        )
        v_sel_b2 = (
            v_pages[sel_phys_b, g_idx_b]
            .to(torch.bfloat16)
            .reshape(b2, k_cnt * 16, self.head_dim)
        )
        rems_t = s_lens_t % 16
        inv_slc: torch.Tensor | None = None
        if bool((rems_t != 0).any()):
            last_log_p = (s_lens_t // 16).view(bsz, 1, 1, 1)
            inv_slc_2d = (
                (rems_t.view(bsz, 1, 1, 1) != 0)
                & (sel_logical_b.unsqueeze(-1) == last_log_p)
                & (self._intra16.unsqueeze(0) >= rems_t.view(bsz, 1, 1, 1))
            ).reshape(b2, k_cnt * 16)
            k_sel_b2 = k_sel_b2.masked_fill(inv_slc_2d.unsqueeze(-1), 0.0)
            v_sel_b2 = v_sel_b2.masked_fill(inv_slc_2d.unsqueeze(-1), 0.0)
            inv_slc = inv_slc_2d.unsqueeze(1)
        logits_slc = (
            torch.bmm(q_bf16_b2, k_sel_b2.transpose(1, 2)).float() * self.sm_scale
        )  # [B*2, 16, k_cnt * 16]

        if inv_slc is not None:
            logits_slc.masked_fill_(inv_slc, float("-inf"))

        lse_slc_b2 = torch.logsumexp(logits_slc, dim=-1)  # [B*2, 16]
        probs_slc = torch.exp(logits_slc - lse_slc_b2.unsqueeze(-1)).to(torch.bfloat16)
        u_slc_b = torch.bmm(probs_slc, v_sel_b2).reshape(
            bsz, self.num_qo_heads, self.head_dim
        )
        lse_slc_b = lse_slc_b2.reshape(bsz, self.num_qo_heads)

        # 5. Batched `cmp` remainder mask + dyadic pyramid + Online-LSE fusion:
        page_sel_mask = torch.zeros(
            (bsz, self.num_kv_heads, max_nb64_full_seq * 4),
            dtype=torch.bool,
            device=device,
        )
        page_sel_mask.scatter_(2, sel_logical_b, True)
        sel_tok_per_blk64 = (
            page_sel_mask[:, :, : max_nb64 * 4]
            .to(torch.int32)
            .view(bsz, self.num_kv_heads, max_nb64, 4)
            .sum(dim=-1)
            * 16
        )  # [B, 2, max_nb64]
        n_full_blk64_t = torch.tensor(n_full_blk64_list, dtype=torch.long, device=device)
        valid_counts64_b = torch.where(
            arange_l[:max_nb64].unsqueeze(0) < n_full_blk64_t.unsqueeze(1),
            torch.full((bsz, max_nb64), 64, dtype=torch.int32, device=device),
            torch.zeros((bsz, max_nb64), dtype=torch.int32, device=device),
        )  # [B, max_nb64]
        rem_64_b = torch.clamp(
            valid_counts64_b.unsqueeze(1) - sel_tok_per_blk64, min=0
        )  # [B, 2, max_nb64]

        m = int(plan.dyadic_level_m)
        if m > 0:
            grp_m = 1 << m
            n_sup = (max_nb64 + grp_m - 1) // grp_m
            pad_b = n_sup * grp_m - max_nb64
            kc_f = k_cmp64_b.float()
            vc_f = v_cmp64_b.float()
            vcnt_f = valid_counts64_b.float()
            if pad_b > 0:
                kc_f = F.pad(kc_f, (0, 0, 0, pad_b))
                vc_f = F.pad(vc_f, (0, 0, 0, pad_b))
                vcnt_f = F.pad(vcnt_f, (0, pad_b), value=0.0)
                rem_64_b = F.pad(rem_64_b, (0, pad_b), value=0)
            w_grp = vcnt_f.view(bsz, 1, n_sup, grp_m, 1)
            w_norm = w_grp / w_grp.sum(dim=3, keepdim=True).clamp_min(1.0)
            k_cmp_b2 = (
                (kc_f.view(bsz, self.num_kv_heads, n_sup, grp_m, self.head_dim) * w_norm)
                .sum(dim=3)
                .reshape(b2, n_sup, self.head_dim)
            )
            v_cmp_b2 = (
                (vc_f.view(bsz, self.num_kv_heads, n_sup, grp_m, self.head_dim) * w_norm)
                .sum(dim=3)
                .reshape(b2, n_sup, self.head_dim)
            )
            n_rem_b2 = (
                rem_64_b.view(bsz, self.num_kv_heads, n_sup, grp_m)
                .sum(dim=-1)
                .reshape(b2, n_sup)
                .to(torch.int32)
            )
        else:
            n_sup = max_nb64
            k_cmp_b2 = k_cmp64_b.float().reshape(b2, n_sup, self.head_dim)
            v_cmp_b2 = v_cmp64_b.float().reshape(b2, n_sup, self.head_dim)
            n_rem_b2 = rem_64_b.reshape(b2, n_sup).to(torch.int32)

        # Batched Online-LSE fusion across [B*2, 16, n_sup]:
        q_grp_b2 = qf_b.view(b2, self.gqa_group_size, self.head_dim)
        raw_dots = torch.bmm(q_grp_b2, k_cmp_b2.transpose(1, 2)) * self.sm_scale
        is_online_lse = fpack["fusion_mode"] == "online_lse"
        if is_online_lse:
            alpha_b2 = (
                fpack["alpha_cmp_grp"]
                .unsqueeze(0)
                .expand(bsz, -1, -1, -1)
                .reshape(b2, self.gqa_group_size, 1)
            )
            scaled_dots = alpha_b2 * raw_dots
        else:
            scaled_dots = raw_dots

        valid_rem = n_rem_b2 > 0  # [B*2, n_sup]
        n_rem_f = n_rem_b2.float()
        log_n_rem = torch.where(
            valid_rem, torch.log(n_rem_f.clamp_min(1.0)), torch.zeros_like(n_rem_f)
        ).unsqueeze(1)
        row_has_rem_g = valid_rem.any(dim=-1)  # [B*2]
        row_has_rem_h = (
            row_has_rem_g.view(bsz, self.num_kv_heads)
            .repeat_interleave(self.gqa_group_size, dim=1)
        )  # [B, 32]
        s_cmp = torch.where(
            valid_rem.unsqueeze(1),
            scaled_dots + log_n_rem,
            torch.full_like(scaled_dots, float("-inf")),
        )
        safe_s_cmp = torch.where(
            row_has_rem_g.view(b2, 1, 1), s_cmp, torch.zeros_like(s_cmp)
        )
        lse_cmp_raw = torch.logsumexp(safe_s_cmp, dim=-1).reshape(
            bsz, self.num_qo_heads
        )
        probs_cmp = torch.softmax(safe_s_cmp, dim=-1)
        u_cmp_raw = torch.bmm(probs_cmp, v_cmp_b2).reshape(
            bsz, self.num_qo_heads, self.head_dim
        )
        u_cmp = torch.where(
            row_has_rem_h.unsqueeze(-1), u_cmp_raw, torch.zeros_like(u_cmp_raw)
        )

        slc_cap = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        if is_online_lse:
            n_rem_row_sum = (
                n_rem_f.sum(dim=-1)
                .view(bsz, self.num_kv_heads)
                .repeat_interleave(self.gqa_group_size, dim=1)
            )
            scale_rem = torch.clamp(slc_cap / n_rem_row_sum.clamp_min(1.0), max=1.0)
            log_scale_rem = torch.log(scale_rem.clamp_min(1.0e-12))
            psi = (
                fpack["delta_lh"].unsqueeze(0)
                + (qf_b * fpack["w_psi_q"].unsqueeze(0)).sum(dim=-1)
                + (gf_b * fpack["w_psi_g"].unsqueeze(0)).sum(dim=-1)
            )
            merge_logit = lse_cmp_raw + log_scale_rem + psi - lse_slc_b.float()
            lam_cmp = torch.where(
                row_has_rem_h, torch.sigmoid(merge_logit), torch.zeros_like(merge_logit)
            )
            lam_slc = 1.0 - lam_cmp
        else:
            lam_slc = torch.sigmoid(
                fpack["nsa_b_slc"].unsqueeze(0)
                + (qf_b * fpack["nsa_w_slc_q"].unsqueeze(0)).sum(dim=-1)
                + (gf_b * fpack["nsa_w_slc_g"].unsqueeze(0)).sum(dim=-1)
            )
            g_cmp_raw = torch.sigmoid(
                fpack["nsa_b_cmp"].unsqueeze(0)
                + (qf_b * fpack["nsa_w_cmp_q"].unsqueeze(0)).sum(dim=-1)
                + (gf_b * fpack["nsa_w_cmp_g"].unsqueeze(0)).sum(dim=-1)
            )
            lam_cmp = torch.where(row_has_rem_h, g_cmp_raw, torch.zeros_like(g_cmp_raw))

        u_fused = (
            lam_slc.unsqueeze(-1) * u_slc_b.float() + lam_cmp.unsqueeze(-1) * u_cmp
        ).to(q_batch.dtype)

        act_list: list[int] = []
        for s_len in seq_lens_list:
            pad_tail = (16 - (s_len % 16)) % 16 if tail_p > 0 else 0
            slc_act = min(s_len, k_cnt * 16 - pad_tail)
            n_sup_i = (s_len + plan.cmp_block_size - 1) // plan.cmp_block_size
            cmp_act = max(0, n_sup_i - (slc_act // plan.cmp_block_size))
            act_list.append(min(s_len, slc_act + cmp_act))
        return u_fused, act_list

    @torch.no_grad()
    def _forward_hnsar_prefill_request(
        self,
        layer_idx: int,
        q_thd: torch.Tensor,
        gate_thd: torch.Tensor,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Execute zero-copy Triton `H-NSAR` chunked or full prefill directly over `vLLM` paged KV blocks."""
        assert self.hnsar_cores is not None
        core: HNSARCore = self.hnsar_cores[str(layer_idx)]  # type: ignore[assignment]
        fpack = self._hnsar_fast[layer_idx]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )

        q_len = int(q_thd.shape[0])
        q_offset = seq_len - q_len
        qb_start = q_offset // 64
        use_cuda = q_thd.is_cuda

        plan = compute_hnsar_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            decode_granularity="block64_as_4x16",
            fine16_candidate_multiplier=core.config.fine16_candidate_multiplier,
            fine16_budget_threshold=self.config.fine16_budget_threshold,
        )

        k_gate, k_cmp64, v_cmp64, valid_counts64 = (
            summary_cache.build_sequence_hnsar_block64_summaries(
                kv_cache=kv_cache,
                req_blocks=req_blocks,
                seq_len=seq_len,
                core=core,
                w_k_f=fpack["w_k_f"],
                use_cached_blk64=use_cuda,
            )
        )
        group_scores = self._score_hnsar_prefill_blocks_fast(
            q_thd=q_thd,
            gate_thd=gate_thd,
            k_gate=k_gate,
            fpack=fpack,
            q_offset=q_offset,
        )

        # Blend AttnGate + zero-copy paged stride-8 XAttention on <= 40k horizons (verbatim needles / RULER);
        # above 40k (64k..256k), use O(N/64) learned AttnGate prefill for sub-linear TTFT scaling.
        if (
            plan.effective_budget <= int(self.config.fine16_budget_threshold)
            and seq_len <= 40960
        ):
            if use_cuda:
                xattn_scores, _, _ = run_triton_xattention_paged_scores(
                    q_thd=q_thd,
                    gate_thd=gate_thd,
                    k_pages=k_pages,
                    req_blocks=req_blocks,
                    w_head_32=fpack["w_q_head_32"],
                    q_offset=q_offset,
                    seq_len=seq_len,
                    stride=8,
                )
            else:
                num_pages = (seq_len + 15) // 16
                k_seq = (
                    k_pages.index_select(0, req_blocks[:num_pages].long())
                    .permute(1, 0, 2, 3)
                    .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[
                        :, :, :seq_len, :
                    ]
                    .to(torch.bfloat16)
                )
                xattn_scores, _, _ = score_xattention_blocks(
                    q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                    k_tilde_bhsd=k_seq,
                    gate_bhsd=gate_thd.transpose(0, 1).unsqueeze(0),
                    q_head_weights=fpack["w_q_head_32"],
                    q_offset=q_offset,
                    block_size=64,
                    stride=8,
                )
            mb_s, nb_s = group_scores.shape[2], group_scores.shape[3]
            q_idx_s = torch.arange(
                qb_start, qb_start + mb_s, device=q_thd.device
            ).view(mb_s, 1)
            k_idx_s = torch.arange(nb_s, device=q_thd.device).view(1, nb_s)
            sink_b_s = (plan.sink_tokens + 63) // 64
            tail_b_s = max(1, (plan.tail_tokens + 63) // 64)
            cand_mask_s = (
                (k_idx_s <= q_idx_s)
                & (k_idx_s >= sink_b_s)
                & (k_idx_s < (q_idx_s - tail_b_s + 1))
            ).view(1, 1, mb_s, nb_s).expand_as(group_scores)
            z_ag = _masked_zscore_last_dim(group_scores, cand_mask_s)
            z_xa = _masked_zscore_last_dim(xattn_scores, cand_mask_s)
            group_scores = torch.where(
                cand_mask_s, 0.5 * z_ag + 0.5 * z_xa, group_scores
            )

        blk_mask_2kv = self._build_hnsar_prefill_mask_nosync(
            group_scores=group_scores,
            seq_len=seq_len,
            core=core,
            qb_start=qb_start,
        )

        nb = int(blk_mask_2kv.shape[3])
        max_sel_kb = min(nb, (plan.effective_budget + 63) // 64 + 4)
        u_slc_thd, lse_slc_th = self._attend_block_sparse_prefill_from_paged_kv(
            q_thd=q_thd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            blk_mask_2kv=blk_mask_2kv,
            seq_len=seq_len,
            q_offset=q_offset,
            qb_start=qb_start,
            max_sel_kb=max_sel_kb,
        )

        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        n_rem_qblk = core._compute_prefill_n_rem_per_qblk(
            blk_mask_2kv=blk_mask_2kv,
            valid_counts64=valid_counts64,
            dyadic_level_m=plan.dyadic_level_m,
            seq_len=seq_len,
            base_block_size=64,
            qb_start=qb_start,
        )
        slc_cap_prefill = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))

        if use_cuda:
            u_thd = run_triton_hnsar_prefill_cmp_fuse(
                q_thd=q_thd,
                gate_thd=gate_thd,
                u_slc_thd=u_slc_thd,
                lse_slc_th=lse_slc_th,
                k_cmp_2nd=k_cmp[0],
                v_cmp_2nd=v_cmp[0],
                n_rem_2mn=n_rem_qblk[0],
                hnsar_pack=fpack,
                q_offset=q_offset,
                qb_start=qb_start,
                dyadic_level_m=plan.dyadic_level_m,
                slc_budget_tokens=slc_cap_prefill,
            )
        else:
            fusion_res = core.fusion.forward_prefill(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                gate_bhsd=gate_thd.transpose(0, 1).unsqueeze(0),
                u_slc_bhsd=u_slc_thd.transpose(0, 1).unsqueeze(0),
                lse_slc_bhs=lse_slc_th.transpose(0, 1).unsqueeze(0),
                k_cmp_bgnd=k_cmp,
                v_cmp_bgnd=v_cmp,
                n_rem_per_qblk_bgmn=n_rem_qblk,
                base_block_size=64,
                q_token_chunk=core.config.cmp_q_token_chunk,
                out_dtype=q_thd.dtype,
                q_offset=q_offset,
                qb_start=qb_start,
                slc_budget_tokens=slc_cap_prefill,
            )
            u_thd = fusion_res.u_fused.squeeze(0).transpose(0, 1).contiguous()

        # Zero-sync analytical active-KV accounting:
        act_kv = min(seq_len, plan.max_total_active_tokens)
        return u_thd, act_kv

    @torch.no_grad()
    def _forward_tier1_decode_request(
        self,
        layer_idx: int,
        q_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Execute `Quest-Calibrated` / `Quest-Free` (`Quest P=16` + optional `832` static head weights) paged decode."""
        assert self.tier1_cfg is not None
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_bhd.device

        plan = compute_tier1_budget_plan(
            seq_len=seq_len,
            budget_cap=self.tier1_cfg.budget_cap,
            budget_ratio=self.tier1_cfg.budget_ratio,
            fractional_min_budget=self.tier1_cfg.fractional_min_budget,
            fractional_hard_cap=self.tier1_cfg.fractional_hard_cap,
        )

        w_lh = (
            self.calib_params.w_by_layer[layer_idx]
            if self.calib_params is not None
            else self._ones_w32
        )
        delta_lh = (
            self.calib_params.delta_by_layer[layer_idx]
            if self.calib_params is not None
            else self._zeros_d32
        )

        num_pages = (seq_len + 15) // 16
        num_full_pages = seq_len // 16
        sink_p = min(num_pages, plan.sink_pages16)
        loc_p = min(max(0, num_pages - sink_p), plan.local_pages16)
        tail_start = num_pages - loc_p

        anc_parts: list[torch.Tensor] = []
        if sink_p > 0:
            anc_parts.append(torch.arange(sink_p, device=device, dtype=torch.long))
        if tail_start < num_pages:
            anc_parts.append(
                torch.arange(tail_start, num_pages, device=device, dtype=torch.long)
            )
        anc_1d = (
            torch.cat(anc_parts, dim=0)
            if len(anc_parts) > 1
            else (
                anc_parts[0]
                if anc_parts
                else torch.empty((0,), dtype=torch.long, device=device)
            )
        )
        anc_2kv = anc_1d.unsqueeze(0).expand(self.num_kv_heads, -1)

        mid_end = min(tail_start, num_full_pages)
        avail_mid = max(0, mid_end - sink_p)
        k_dyn = min(avail_mid, plan.dyn_pages16)
        if k_dyn > 0 and num_full_pages > 0:
            q_scores = self._score_full_pages_quest(
                q_bhd=q_bhd,
                gate_bhd=gate_bhd,
                q_head_weights=w_lh,
                summary_cache=summary_cache,
                k_pages=k_pages,
                req_blocks=req_blocks,
                seq_len=seq_len,
                sink_pages=sink_p,
                tail_pages=loc_p,
            )[0]  # [2, num_full_pages]
            mid_scores = q_scores[:, sink_p:mid_end]
            dyn_2kv = torch.topk(mid_scores, k=k_dyn, dim=-1).indices + sink_p
            sel_logical_2kv = torch.cat([anc_2kv, dyn_2kv], dim=1)
        else:
            sel_logical_2kv = anc_2kv

        u_slc, lse_slc = self._attend_selected_pages_decode_2kv(
            q_bhd=q_bhd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            sel_logical_2kv=sel_logical_2kv,
            seq_len=seq_len,
        )

        # Count selected valid tokens & apply calibrated log-remainder offset scaling if enabled:
        rem = seq_len % 16
        if rem != 0:
            last_p = seq_len // 16
            tok_per_sel = torch.where(
                sel_logical_2kv == last_p,
                torch.full_like(sel_logical_2kv, rem),
                torch.full_like(sel_logical_2kv, 16),
            )
            act_per_kv = tok_per_sel.sum(dim=-1).to(torch.int32)  # [2]
        else:
            act_per_kv = torch.full(
                (self.num_kv_heads,),
                int(sel_logical_2kv.shape[1]) * 16,
                dtype=torch.int32,
                device=device,
            )

        if self.tier1_cfg.calibrated:
            n_rem = torch.clamp(seq_len - act_per_kv, min=0).unsqueeze(0)  # [1, 2]
            u_out, _ = apply_remainder_offset_scaling(
                u_slc=u_slc,
                lse_slc=lse_slc,
                n_rem=n_rem,
                delta_lh=delta_lh,
                scale_with_log_n_rem=self.tier1_cfg.remainder_scale_with_log_n_rem,
            )
        else:
            u_out = u_slc

        return u_out, int(act_per_kv.float().mean().item())

    @torch.no_grad()
    def _forward_tier1_decode_batch(
        self,
        layer_idx: int,
        q_batch: torch.Tensor,
        g_batch: torch.Tensor,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks_list: list[torch.Tensor],
        seq_lens_list: list[int],
        plan: Any,
    ) -> tuple[torch.Tensor, list[int]]:
        """True GPU-batched `Quest-Calibrated` / `Quest-Free` decode across `B >= 2` concurrent requests."""
        assert self.tier1_cfg is not None
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_batch.device
        bsz = len(seq_lens_list)
        b2 = bsz * self.num_kv_heads

        w_lh = (
            self.calib_params.w_by_layer[layer_idx]
            if self.calib_params is not None
            else self._ones_w32
        )
        delta_lh = (
            self.calib_params.delta_by_layer[layer_idx]
            if self.calib_params is not None
            else self._zeros_d32
        )

        num_pages_list = [(s + 15) // 16 for s in seq_lens_list]
        num_full_pages_list = [s // 16 for s in seq_lens_list]
        max_pages = max(num_pages_list)
        max_full_pages = max(num_full_pages_list)
        sink_p = plan.sink_pages16
        loc_p = plan.local_pages16
        anc_p = sink_p + loc_p
        k_dyn = plan.dyn_pages16

        arange_l, _ = self._ensure_arange(max_pages + 16)
        bt_pad = torch.zeros((bsz, max_pages), dtype=torch.long, device=device)
        for bi, (rb, np_i) in enumerate(zip(req_blocks_list, num_pages_list)):
            bt_pad[bi, :np_i] = rb[:np_i].long()

        num_pages_t = torch.tensor(num_pages_list, dtype=torch.long, device=device)
        s_lens_t = torch.tensor(seq_lens_list, dtype=torch.long, device=device)
        anc_parts: list[torch.Tensor] = []
        if sink_p > 0:
            anc_parts.append(arange_l[:sink_p].unsqueeze(0).expand(bsz, -1))
        if loc_p > 0:
            anc_parts.append((num_pages_t - loc_p).unsqueeze(1) + arange_l[:loc_p].unsqueeze(0))
        anc_logical_b = torch.cat(anc_parts, dim=1) if len(anc_parts) > 1 else anc_parts[0]
        anc_2kv_b = anc_logical_b.unsqueeze(1).expand(bsz, self.num_kv_heads, anc_p)

        q_bf16_b2 = q_batch.to(torch.bfloat16).view(b2, self.gqa_group_size, self.head_dim)
        anc_phys_b = bt_pad.gather(1, anc_logical_b).reshape(-1)
        k_anc_b2 = (
            k_pages.index_select(0, anc_phys_b)
            .to(torch.bfloat16)
            .view(bsz, anc_p, self.num_kv_heads, 16, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(b2, anc_p * 16, self.head_dim)
        )
        rems_t = s_lens_t % 16
        inv_tail_b2: torch.Tensor | None = None
        if loc_p > 0 and bool((rems_t != 0).any()):
            inv_tail16 = (rems_t != 0).unsqueeze(1) & (arange_l[:16].unsqueeze(0) >= rems_t.unsqueeze(1))
            inv_tail_2d = (
                inv_tail16.unsqueeze(1).expand(bsz, self.num_kv_heads, 16).reshape(b2, 16)
            )
            k_anc_b2 = k_anc_b2.clone()
            k_anc_b2[:, -16:, :].masked_fill_(inv_tail_2d.unsqueeze(-1), 0.0)
            inv_tail_b2 = inv_tail_2d.unsqueeze(1)
        logits_anc = torch.bmm(q_bf16_b2, k_anc_b2.transpose(1, 2)).float() * self.sm_scale
        if inv_tail_b2 is not None:
            logits_anc[:, :, -16:].masked_fill_(inv_tail_b2, float("-inf"))
        anc_lse_b2 = torch.logsumexp(logits_anc, dim=-1, keepdim=True)
        gamma_grp = (
            g_batch.float()
            .view(bsz, self.num_kv_heads, self.gqa_group_size, self.head_dim)
            .norm(p=2, dim=-1)
            * self.sm_scale
        )
        w_grp = w_lh.float().view(1, self.num_kv_heads, self.gqa_group_size)
        head_shift_b2 = (
            torch.log(w_grp * gamma_grp + 1e-6).reshape(b2, self.gqa_group_size, 1)
            - anc_lse_b2
        )

        q_f32_b2 = q_bf16_b2.float()
        q_pos_b2 = F.relu(q_f32_b2)
        q_neg_b2 = -F.relu(-q_f32_b2)
        quest_scores_b = torch.empty(
            (bsz, self.num_kv_heads, max_full_pages), dtype=torch.float32, device=device
        )
        step_p = 4096
        for p0 in range(0, max_full_pages, step_p):
            p1 = min(p0 + step_p, max_full_pages)
            pc = p1 - p0
            phys_c = bt_pad[:, p0:p1].reshape(-1)
            m_bmm = (
                summary_cache.page_k_min.index_select(0, phys_c)
                .view(bsz, pc, self.num_kv_heads, self.head_dim)
                .permute(0, 2, 3, 1)
                .reshape(b2, self.head_dim, pc)
                .float()
            )
            M_bmm = (
                summary_cache.page_k_max.index_select(0, phys_c)
                .view(bsz, pc, self.num_kv_heads, self.head_dim)
                .permute(0, 2, 3, 1)
                .reshape(b2, self.head_dim, pc)
                .float()
            )
            ub = (
                torch.bmm(q_pos_b2, M_bmm) + torch.bmm(q_neg_b2, m_bmm)
            ) * self.sm_scale
            quest_scores_b[:, :, p0:p1] = (
                (ub + head_shift_b2).amax(dim=1).view(bsz, self.num_kv_heads, pc)
            )

        num_full_pages_t = torch.tensor(num_full_pages_list, dtype=torch.long, device=device)
        mid_end_t = torch.minimum(num_pages_t - loc_p, num_full_pages_t)
        p_idx = arange_l[:max_full_pages].unsqueeze(0)
        cand_mask = (p_idx >= sink_p) & (p_idx < mid_end_t.unsqueeze(1))
        cand_scores = quest_scores_b.masked_fill(~cand_mask.unsqueeze(1), float("-inf"))
        dyn_2kv_b = torch.topk(cand_scores, k=k_dyn, dim=-1).indices
        sel_logical_b = torch.cat([anc_2kv_b, dyn_2kv_b], dim=2)

        k_cnt = int(sel_logical_b.shape[2])
        sel_phys_b = (
            bt_pad.unsqueeze(1).expand(bsz, self.num_kv_heads, max_pages).gather(2, sel_logical_b)
        )
        g_idx_b = (
            torch.arange(self.num_kv_heads, device=device, dtype=torch.long)
            .view(1, self.num_kv_heads, 1)
            .expand(bsz, self.num_kv_heads, k_cnt)
        )
        k_sel_b2 = k_pages[sel_phys_b, g_idx_b].to(torch.bfloat16).reshape(b2, k_cnt * 16, self.head_dim)
        v_sel_b2 = v_pages[sel_phys_b, g_idx_b].to(torch.bfloat16).reshape(b2, k_cnt * 16, self.head_dim)
        inv_slc: torch.Tensor | None = None
        if bool((rems_t != 0).any()):
            last_log_p = (s_lens_t // 16).view(bsz, 1, 1, 1)
            inv_slc_2d = (
                (rems_t.view(bsz, 1, 1, 1) != 0)
                & (sel_logical_b.unsqueeze(-1) == last_log_p)
                & (self._intra16.unsqueeze(0) >= rems_t.view(bsz, 1, 1, 1))
            ).reshape(b2, k_cnt * 16)
            k_sel_b2 = k_sel_b2.masked_fill(inv_slc_2d.unsqueeze(-1), 0.0)
            v_sel_b2 = v_sel_b2.masked_fill(inv_slc_2d.unsqueeze(-1), 0.0)
            inv_slc = inv_slc_2d.unsqueeze(1)
        logits_slc = torch.bmm(q_bf16_b2, k_sel_b2.transpose(1, 2)).float() * self.sm_scale
        if inv_slc is not None:
            logits_slc.masked_fill_(inv_slc, float("-inf"))
        lse_slc_b2 = torch.logsumexp(logits_slc, dim=-1)
        probs_slc = torch.exp(logits_slc - lse_slc_b2.unsqueeze(-1)).to(torch.bfloat16)
        u_slc_b = torch.bmm(probs_slc, v_sel_b2).reshape(bsz, self.num_qo_heads, self.head_dim).to(q_batch.dtype)
        lse_slc_b = lse_slc_b2.reshape(bsz, self.num_qo_heads)

        act_list = [
            min(s, k_cnt * 16 - ((16 - (s % 16)) % 16 if loc_p > 0 else 0))
            for s in seq_lens_list
        ]
        if self.tier1_cfg.calibrated:
            act_t = torch.tensor(act_list, dtype=torch.int32, device=device).unsqueeze(1).expand(bsz, self.num_kv_heads)
            n_rem_b = torch.clamp(s_lens_t.to(torch.int32).unsqueeze(1) - act_t, min=0)
            u_out_b, _ = apply_remainder_offset_scaling(
                u_slc=u_slc_b,
                lse_slc=lse_slc_b,
                n_rem=n_rem_b,
                delta_lh=delta_lh,
                scale_with_log_n_rem=self.tier1_cfg.remainder_scale_with_log_n_rem,
            )
        else:
            u_out_b = u_slc_b
        return u_out_b, act_list

    @torch.no_grad()
    def _forward_tier1_prefill_request(
        self,
        layer_idx: int,
        q_thd: torch.Tensor,
        gate_thd: torch.Tensor,
        kv_cache: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Execute `Quest-Calibrated` / `Quest-Free` (`XAttention B=64` + optional calibrated remainder offset) prefill."""
        assert self.tier1_cfg is not None
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        q_len = int(q_thd.shape[0])
        q_offset = seq_len - q_len

        plan = compute_tier1_budget_plan(
            seq_len=seq_len,
            budget_cap=self.tier1_cfg.budget_cap,
            budget_ratio=self.tier1_cfg.budget_ratio,
            fractional_min_budget=self.tier1_cfg.fractional_min_budget,
            fractional_hard_cap=self.tier1_cfg.fractional_hard_cap,
        )
        w_lh = (
            self.calib_params.w_by_layer[layer_idx]
            if self.calib_params is not None
            else self._ones_w32
        )
        delta_lh = (
            self.calib_params.delta_by_layer[layer_idx]
            if self.calib_params is not None
            else self._zeros_d32
        )

        xa_stride = (
            max(int(plan.xattention_stride), 16)
            if seq_len >= 65536
            else int(plan.xattention_stride)
        )
        if q_thd.is_cuda:
            group_scores, qb_start, _ = run_triton_xattention_paged_scores(
                q_thd=q_thd,
                gate_thd=gate_thd,
                k_pages=k_pages,
                req_blocks=req_blocks,
                w_head_32=w_lh,
                q_offset=q_offset,
                seq_len=seq_len,
                stride=xa_stride,
            )
        else:
            num_pages = (seq_len + 15) // 16
            k_seq = (
                k_pages.index_select(0, req_blocks[:num_pages].long())
                .permute(1, 0, 2, 3)
                .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[
                    :, :, :seq_len, :
                ]
                .to(torch.bfloat16)
            )
            group_scores, qb_start, _ = score_xattention_blocks(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                k_tilde_bhsd=k_seq,
                gate_bhsd=gate_thd.transpose(0, 1).unsqueeze(0),
                q_head_weights=w_lh,
                q_offset=q_offset,
                block_size=64,
                stride=xa_stride,
            )

        blk_mask_2kv = self._build_tier1_prefill_mask_nosync(
            group_scores=group_scores,
            qb_start=qb_start,
            seq_len=seq_len,
        )
        nb = int(blk_mask_2kv.shape[3])
        max_sel_kb = min(
            nb, max(plan.total_active_blocks64, (plan.effective_budget + 63) // 64) + 4
        )
        u_slc_thd, lse_slc_th = self._attend_block_sparse_prefill_from_paged_kv(
            q_thd=q_thd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            blk_mask_2kv=blk_mask_2kv,
            seq_len=seq_len,
            q_offset=q_offset,
            qb_start=qb_start,
            max_sel_kb=max_sel_kb,
        )

        if self.tier1_cfg.calibrated:
            b_idx = torch.arange(nb, device=q_thd.device, dtype=torch.int32)
            valid_c64 = torch.clamp(seq_len - b_idx * 64, min=0, max=64)
            mb = blk_mask_2kv.shape[2]
            q_pos = torch.arange(
                q_offset, q_offset + q_len, device=q_thd.device, dtype=torch.long
            )
            qb_rel = (q_pos // 64) - qb_start
            q_glob_vec = torch.arange(
                qb_start, qb_start + mb, device=q_thd.device
            ).view(1, mb, 1)
            k_glob_vec = torch.arange(nb, device=q_thd.device).view(1, 1, nb)
            unselected_past = (k_glob_vec < q_glob_vec) & (~blk_mask_2kv[0])
            rem_per_qblk = (
                unselected_past.to(torch.int32) * valid_c64.view(1, 1, nb)
            ).sum(dim=-1)  # [2, mb]
            n_rem_tok = rem_per_qblk.index_select(1, qb_rel)  # [2, q_len]
            n_rem_th = n_rem_tok.transpose(0, 1).repeat_interleave(
                self.gqa_group_size, dim=1
            ).float()  # [q_len, 32]
            has_rem = n_rem_th > 0.0
            if self.tier1_cfg.remainder_scale_with_log_n_rem:
                l_rem_hat = delta_lh.view(1, self.num_qo_heads) + torch.log(
                    n_rem_th.clamp_min(1.0)
                )
            else:
                l_rem_hat = delta_lh.view(1, self.num_qo_heads)
            keep_scale = torch.where(
                has_rem,
                torch.sigmoid(lse_slc_th - l_rem_hat),
                torch.ones_like(lse_slc_th),
            )
            u_out_thd = (u_slc_thd.float() * keep_scale.unsqueeze(-1)).to(q_thd.dtype)
        else:
            u_out_thd = u_slc_thd

        return u_out_thd, min(seq_len, plan.total_active_prefill_tokens)

    @torch.no_grad()
    def _gather_v3_sequence_sub4_keys(
        self,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """Dequantize ``[1, H_k, ceil(seq_len/4), d_idx]`` 4-token sub-block keys from physical blocks."""
        assert summary_cache.idx_k_sub4 is not None
        num_pages = (seq_len + 15) // 16
        num_sub4 = (seq_len + 3) // 4
        phys = req_blocks[:num_pages].long()
        k_p = summary_cache.idx_k_sub4.index_select(0, phys, out_dtype=torch.float32)
        return (
            k_p.permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_pages * 4, summary_cache.indexer_head_dim)[
                :, :, :num_sub4, :
            ]
            .contiguous()
        )

    @torch.no_grad()
    def _attend_p16_tile_sparse_prefill_from_paged_kv(
        self,
        q_thd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        tile_page_mask_2kv: torch.Tensor,
        *,
        seq_len: int,
        q_offset: int,
        q_tile_size: int,
        qt_start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal tile-coalesced ``P=16`` sparse prefill directly over scrambled vLLM paged KV."""
        q_len, h_q, dim = q_thd.shape
        device = q_thd.device
        if (
            device.type == "cuda"
            and dim == 128
            and self.gqa_group_size == 16
        ):
            u_bhsd, lse_bhs = _run_triton_p16_block_sparse_prefill(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                k_tilde_bhsd=k_pages,
                v_bhsd=v_pages,
                tile_page_mask_2kv=tile_page_mask_2kv,
                q_tile_size=int(q_tile_size),
                qt_start=int(qt_start),
                q_offset=int(q_offset),
                sm_scale=self.sm_scale,
                req_blocks=req_blocks,
                seq_len=int(seq_len),
            )
            return u_bhsd[0].transpose(0, 1).contiguous(), lse_bhs[0].transpose(0, 1).contiguous()

        num_tiles = int(tile_page_mask_2kv.shape[2])
        u_out = torch.empty((q_len, h_q, dim), dtype=q_thd.dtype, device=device)
        lse_out = torch.empty((q_len, h_q), dtype=torch.float32, device=device)

        q_f = q_thd.float().transpose(0, 1).reshape(
            self.num_kv_heads, self.gqa_group_size, q_len, dim
        )
        intra16 = torch.arange(16, device=device, dtype=torch.long).unsqueeze(0)

        for r in range(num_tiles):
            qt_g = qt_start + r
            t_glob0 = max(q_offset, qt_g * int(q_tile_size))
            t_glob1 = min(q_offset + q_len, (qt_g + 1) * int(q_tile_size))
            if t_glob0 >= t_glob1:
                continue
            loc0 = t_glob0 - q_offset
            loc1 = t_glob1 - q_offset
            tq = loc1 - loc0
            q_pos_r = torch.arange(t_glob0, t_glob1, device=device, dtype=torch.long).view(
                1, tq, 1
            )
            for g in range(self.num_kv_heads):
                sel_p = torch.nonzero(tile_page_mask_2kv[0, g, r], as_tuple=True)[0]
                sel_phys = req_blocks.index_select(0, sel_p).long()
                np_sel = int(sel_p.numel())
                k_cat = (
                    k_pages.index_select(0, sel_phys)[:, g]
                    .float()
                    .reshape(np_sel * 16, dim)
                )
                v_cat = (
                    v_pages.index_select(0, sel_phys)[:, g]
                    .float()
                    .reshape(np_sel * 16, dim)
                )
                k_pos_r = (sel_p.unsqueeze(1) * 16 + intra16).reshape(1, 1, np_sel * 16)
                inv_k = k_pos_r.reshape(-1) >= seq_len
                if bool(inv_k.any().item()):
                    k_cat = k_cat.masked_fill(inv_k.unsqueeze(-1), 0.0)
                    v_cat = v_cat.masked_fill(inv_k.unsqueeze(-1), 0.0)
                logits = (
                    torch.matmul(q_f[g, :, loc0:loc1, :].reshape(self.gqa_group_size * tq, dim), k_cat.T)
                    .view(self.gqa_group_size, tq, np_sel * 16)
                    * self.sm_scale
                )
                valid_kv = (k_pos_r <= q_pos_r) & (k_pos_r < seq_len)
                logits = logits.masked_fill(~valid_kv, float("-inf"))
                row_lse = torch.logsumexp(logits, dim=-1)
                probs = torch.exp(logits - row_lse.unsqueeze(-1))
                u_blk = torch.matmul(
                    probs.reshape(self.gqa_group_size * tq, np_sel * 16), v_cat
                ).view(self.gqa_group_size, tq, dim)
                h0 = g * self.gqa_group_size
                h1 = h0 + self.gqa_group_size
                u_out[loc0:loc1, h0:h1, :] = u_blk.transpose(0, 1).to(q_thd.dtype)
                lse_out[loc0:loc1, h0:h1] = row_lse.transpose(0, 1)

        return u_out, lse_out

    @torch.no_grad()
    def _forward_hnsar_v3_prefill_request(
        self,
        layer_idx: int,
        q_thd: torch.Tensor,
        gate_thd: torch.Tensor,
        q_idx_req: torch.Tensor,
        head_w_req: torch.Tensor | None,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Phase-3 exact single-token `q_t` + tile-max `P=16` prefill (+ optional adaptive `cmp`)."""
        assert self.hnsar_v3_cores is not None
        core: HNSARv3Core = self.hnsar_v3_cores[str(layer_idx)]  # type: ignore[assignment]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        q_len = int(q_thd.shape[0])
        q_offset = seq_len - q_len
        tile_sz = int(self.config.q_tile_size)
        cmp_on = bool(
            self.config.enable_cmp
            and core.cmp_branch is not None
            and core.fusion is not None
        )
        plan = compute_hnsar_v3_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            enable_cmp=cmp_on,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )

        k_sub4 = self._gather_v3_sequence_sub4_keys(summary_cache, req_blocks, seq_len)
        num_pages = (seq_len + 15) // 16
        qt_start = q_offset // tile_sz
        qt_end = (q_offset + q_len + tile_sz - 1) // tile_sz
        num_tiles = max(1, qt_end - qt_start)

        q_idx_5d = q_idx_req.permute(1, 2, 0, 3).unsqueeze(0)
        hw_4d = (
            head_w_req.permute(1, 2, 0).unsqueeze(0) if head_w_req is not None else None
        )
        s_sub4 = core.indexer.score_subblocks4(
            q_idx_5d, k_sub4, head_w_bgrt=hw_4d, q_token_chunk=core.config.indexer_q_token_chunk
        )
        s_page = core.indexer.aggregate_subblocks4_to_pages16(s_sub4, num_pages16=num_pages)

        t_glob = torch.arange(q_offset, q_offset + q_len, device=q_thd.device, dtype=torch.long).view(
            1, 1, q_len, 1
        )
        p_end = (torch.arange(1, num_pages + 1, device=q_thd.device, dtype=torch.long) * 16).view(
            1, 1, 1, num_pages
        )
        s_page = s_page.masked_fill(p_end > t_glob, float("-inf"))
        pad_l = q_offset - qt_start * tile_sz
        pad_r = qt_end * tile_sz - (q_offset + q_len)
        if pad_l > 0 or pad_r > 0:
            s_page = F.pad(s_page, (0, 0, pad_l, pad_r), value=float("-inf"))
        tile_page_scores = s_page.view(
            1, self.num_kv_heads, num_tiles, tile_sz, num_pages
        ).amax(dim=3)

        tile_page_mask = build_prefill_tile_page16_mask(
            tile_page_scores=tile_page_scores,
            seq_len=seq_len,
            q_offset=q_offset,
            q_len=q_len,
            q_tile_size=tile_sz,
            qt_start=qt_start,
            config=core.config,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            enable_cmp=cmp_on,
        )

        u_slc_thd, lse_slc_th = self._attend_p16_tile_sparse_prefill_from_paged_kv(
            q_thd=q_thd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            tile_page_mask_2kv=tile_page_mask,
            seq_len=seq_len,
            q_offset=q_offset,
            q_tile_size=tile_sz,
            qt_start=qt_start,
        )
        p_valid_tok = torch.clamp(
            seq_len - torch.arange(num_pages, device=q_thd.device, dtype=torch.int32) * 16,
            min=0,
            max=16,
        )
        slc_act = int(
            (tile_page_mask[0, :, -1, :].to(torch.int32) * p_valid_tok.unsqueeze(0))
            .sum(dim=-1)
            .float()
            .mean()
            .item()
        )

        if (not cmp_on) or plan.is_dense_passthrough or plan.cmp_total_blocks <= 0:
            return u_slc_thd, min(seq_len, slc_act)

        assert core.cmp_branch is not None and core.fusion is not None
        phys = req_blocks[:num_pages].long()
        k_seq = (
            k_pages.index_select(0, phys)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[:, :, :seq_len, :]
            .to(torch.bfloat16)
        )
        v_seq = (
            v_pages.index_select(0, phys)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[:, :, :seq_len, :]
            .to(torch.bfloat16)
        )
        k_cmp64, v_cmp64, valid_c64 = core.cmp_branch.compress_base_blocks64(k_seq, v_seq)
        if self.config.summary_kv_mode != "bfloat16":
            k_cmp64 = quantize_dequantize_summary(k_cmp64, mode=self.config.summary_kv_mode)
            v_cmp64 = quantize_dequantize_summary(v_cmp64, mode=self.config.summary_kv_mode)
        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64, v_cmp64, dyadic_level_m=plan.dyadic_level_m, valid_counts64=valid_c64
        )
        n_rem_tile = HNSARv3Core._compute_prefill_n_rem_from_tile_p16_mask(
            tile_page_mask_2kv=tile_page_mask,
            seq_len=seq_len,
            q_tile_size=tile_sz,
            qt_start=qt_start,
            q_offset=q_offset,
            q_len=q_len,
            dyadic_level_m=plan.dyadic_level_m,
            base_cmp_block_size=core.config.base_cmp_block_size,
        )
        fusion_res = core.fusion.forward_prefill(
            q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
            gate_bhsd=gate_thd.transpose(0, 1).unsqueeze(0),
            u_slc_bhsd=u_slc_thd.transpose(0, 1).unsqueeze(0),
            lse_slc_bhs=lse_slc_th.transpose(0, 1).unsqueeze(0),
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_per_qblk_bgmn=n_rem_tile,
            base_block_size=tile_sz,
            q_token_chunk=core.config.cmp_q_token_chunk,
            out_dtype=q_thd.dtype,
            q_offset=q_offset,
            qb_start=qt_start,
            slc_budget_tokens=float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens)),
        )
        cmp_act = int((n_rem_tile[0, :, -1, :] > 0).sum(dim=-1).float().mean().item())
        return fusion_res.u_fused[0].transpose(0, 1), min(seq_len, slc_act + cmp_act)

    @torch.no_grad()
    def _forward_hnsar_v3_decode_request(
        self,
        layer_idx: int,
        q_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        q_idx_tok: torch.Tensor,
        head_w_tok: torch.Tensor | None,
        kv_cache: torch.Tensor,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, int]:
        """Phase-3 exact single-token (`B_Q = 1`) paged decode over quantized 4-token sub-block cache."""
        assert self.hnsar_v3_cores is not None
        core: HNSARv3Core = self.hnsar_v3_cores[str(layer_idx)]  # type: ignore[assignment]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_bhd.device
        cmp_on = bool(
            self.config.enable_cmp
            and core.cmp_branch is not None
            and core.fusion is not None
        )
        plan = compute_hnsar_v3_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            enable_cmp=cmp_on,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )
        num_pages = (seq_len + 15) // 16
        num_full_pages = seq_len // 16
        sink_p = min(num_pages, plan.sink_pages16)
        tail_p = min(max(0, num_pages - sink_p), plan.tail_pages16)
        tail_start = num_pages - tail_p

        anc_parts: list[torch.Tensor] = []
        if sink_p > 0:
            anc_parts.append(torch.arange(sink_p, device=device, dtype=torch.long))
        if tail_start < num_pages:
            anc_parts.append(torch.arange(tail_start, num_pages, device=device, dtype=torch.long))
        anc_1d = torch.cat(anc_parts, dim=0) if len(anc_parts) > 1 else anc_parts[0]
        anc_2kv = anc_1d.unsqueeze(0).expand(self.num_kv_heads, -1)

        max_completed_p = (seq_len - 1) // 16
        mid_end = min(tail_start, num_full_pages, max_completed_p)
        avail_mid = max(0, mid_end - sink_p)
        k_dyn = min(avail_mid, plan.slc_dyn_pages16)

        if k_dyn > 0:
            k_sub4 = self._gather_v3_sequence_sub4_keys(summary_cache, req_blocks, seq_len)
            q_idx_5d = q_idx_tok.permute(1, 2, 0, 3).unsqueeze(0)
            hw_4d = (
                head_w_tok.permute(1, 2, 0).unsqueeze(0) if head_w_tok is not None else None
            )
            s_sub4 = core.indexer.score_subblocks4(q_idx_5d, k_sub4, head_w_bgrt=hw_4d, q_token_chunk=1)
            s_page = core.indexer.aggregate_subblocks4_to_pages16(s_sub4, num_pages16=num_pages)[
                0, :, 0, :
            ]
            dyn_2kv = torch.topk(s_page[:, sink_p:mid_end], k=k_dyn, dim=-1).indices + sink_p
            sel_logical_2kv = torch.cat([anc_2kv, dyn_2kv], dim=1)
        else:
            sel_logical_2kv = anc_2kv

        u_slc, lse_slc = self._attend_selected_pages_decode_2kv(
            q_bhd=q_bhd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            sel_logical_2kv=sel_logical_2kv,
            seq_len=seq_len,
        )
        pad_tail = (16 - (seq_len % 16)) % 16 if tail_p > 0 else 0
        slc_active = min(seq_len, int(sel_logical_2kv.shape[1]) * 16 - pad_tail)

        if (not cmp_on) or plan.is_dense_passthrough or plan.cmp_total_blocks <= 0:
            return u_slc, slc_active

        assert core.cmp_branch is not None and core.fusion is not None
        phys = req_blocks[:num_pages].long()
        k_seq = (
            k_pages.index_select(0, phys)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[:, :, :seq_len, :]
            .to(torch.bfloat16)
        )
        v_seq = (
            v_pages.index_select(0, phys)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_pages * 16, self.head_dim)[:, :, :seq_len, :]
            .to(torch.bfloat16)
        )
        k_cmp64, v_cmp64, valid_c64 = core.cmp_branch.compress_base_blocks64(k_seq, v_seq)
        if self.config.summary_kv_mode != "bfloat16":
            k_cmp64 = quantize_dequantize_summary(k_cmp64, mode=self.config.summary_kv_mode)
            v_cmp64 = quantize_dequantize_summary(v_cmp64, mode=self.config.summary_kv_mode)
        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64, v_cmp64, dyadic_level_m=plan.dyadic_level_m, valid_counts64=valid_c64
        )
        sel_mask = torch.zeros((self.num_kv_heads, num_pages), dtype=torch.bool, device=device)
        sel_mask.scatter_(1, sel_logical_2kv, True)
        p_valid_tok = torch.clamp(
            seq_len - torch.arange(num_pages, device=device, dtype=torch.int32) * 16,
            min=0,
            max=16,
        )
        unselected_tok = (~sel_mask).to(torch.int32) * p_valid_tok.unsqueeze(0)
        n_cmp = int(k_cmp.shape[2])
        pages_per_cmp = plan.cmp_block_size // 16
        pad_p = n_cmp * pages_per_cmp - num_pages
        if pad_p > 0:
            unselected_tok = F.pad(unselected_tok, (0, pad_p), value=0)
        n_rem = (
            unselected_tok.view(1, self.num_kv_heads, n_cmp, pages_per_cmp)
            .sum(dim=-1)
            .to(torch.int32)
        )
        fusion_res = core.fusion.forward_decode(
            q_tilde_bhd=q_bhd,
            gate_bhd=gate_bhd,
            u_slc_bhd=u_slc,
            lse_slc_bh=lse_slc,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_bgn=n_rem,
            out_dtype=q_bhd.dtype,
            slc_budget_tokens=float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens)),
        )
        cmp_active = int((n_rem[0] > 0).sum(dim=-1).float().mean().item())
        return fusion_res.u_fused, min(seq_len, slc_active + cmp_active)

    @torch.no_grad()
    def forward_global_layer_v3(
        self,
        layer_idx: int,
        attn_layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        q_idx: torch.Tensor,
        k_idx_raw: torch.Tensor,
        head_w: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        layer_slot_mapping: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        """Main Phase-3 (`hnsar_v3`) per-layer entry point (FULL CUDAGraph decode + tile-max prefill)."""
        if attn_metadata is None or kv_cache is None or kv_cache.numel() == 0:
            self.telemetry.profiling_dummy_calls += 1
            output.zero_()
            return

        assert self.hnsar_v3_cores is not None
        core: HNSARv3Core = self.hnsar_v3_cores[str(layer_idx)]  # type: ignore[assignment]
        summary_cache = self.get_layer_summary_cache(layer_idx, kv_cache)
        geom = self._extract_paged_batch_geometry(attn_metadata, layer_slot_mapping)
        if geom is None:
            summary_cache.update_v3_subblock4_from_slot_mapping(
                k_idx_raw, layer_slot_mapping, core.indexer.k_norm.weight
            )
            self.telemetry.dense_passthrough_calls += 1
            attn_layer.impl.forward(
                attn_layer, query, key, value, kv_cache, attn_metadata, output=output
            )
            return

        (
            num_actual_tokens,
            max_seq_len,
            query_start_loc,
            seq_lens,
            block_table,
            slot_mapping,
        ) = geom

        is_capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
        has_budget = (
            self.config.budget_cap is not None
            or self.config.budget_ratio is not None
        )
        is_pure_decode_cg = (
            query.is_cuda
            and has_budget
            and (not self.config.enable_cmp)
            and (
                is_capturing
                or (
                    int(getattr(attn_metadata, "max_query_len", 0)) == 1
                    and int(query.shape[0]) == int(seq_lens.shape[0])
                    and int(query.shape[0]) > 0
                )
            )
        )
        if is_pure_decode_cg:
            assert (
                summary_cache.idx_k_sub4 is not None
                and summary_cache.idx_partial_sum is not None
            )
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
                kv_cache, head_dim=self.head_dim
            )
            run_triton_cudagraph_sparse_decode_v3(
                query=query,
                gate_sig=gate_sig,
                q_idx=q_idx,
                k_idx_raw=k_idx_raw,
                head_w=head_w,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_lens=seq_lens,
                block_table=block_table,
                slot_mapping=slot_mapping,
                output=output,
                idx_partial_sum=summary_cache.idx_partial_sum,
                idx_k_sub4=summary_cache.idx_k_sub4,
                k_norm_weight=core.indexer.k_norm.weight,
                budget_cap=self.config.budget_cap,
                budget_ratio=self.config.budget_ratio,
                frac_min_budget=self.config.fractional_min_budget,
                frac_hard_cap=self.config.fractional_hard_cap,
                enable_cmp=False,
                norm_eps=core.indexer.k_norm.eps,
            )
            if not is_capturing:
                self.telemetry.sparse_forward_calls += 1
                self.telemetry.sparse_decode_calls += 1
            return

        summary_cache.update_v3_subblock4_from_slot_mapping(
            k_idx_raw,
            slot_mapping,
            core.indexer.k_norm.weight,
            num_actual_tokens=num_actual_tokens,
            norm_eps=core.indexer.k_norm.eps,
        )

        if num_actual_tokens <= 0 or self.config.is_dense_passthrough_for_len(max_seq_len):
            self.telemetry.dense_passthrough_calls += 1
            attn_layer.impl.forward(
                attn_layer, query, key, value, kv_cache, attn_metadata, output=output
            )
            return

        if output.shape[0] > num_actual_tokens:
            output[num_actual_tokens:].zero_()

        q_starts_cpu = query_start_loc.detach().cpu().tolist()
        s_lens_cpu = seq_lens.detach().cpu().tolist()
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )

        any_prefill = False
        any_decode = False
        sparse_q_toks = 0
        active_kv_sum = 0
        cand_kv_sum = 0

        for req_i, s_len_raw in enumerate(s_lens_cpu):
            q0 = int(q_starts_cpu[req_i])
            q1 = int(q_starts_cpu[req_i + 1])
            q_len = q1 - q0
            if q_len <= 0:
                continue
            s_len = int(s_len_raw)
            num_pages = (s_len + 15) // 16
            req_blocks = block_table[req_i, :num_pages]
            q_slice = query[q0:q1]
            g_slice = gate_sig[q0:q1]
            qi_slice = q_idx[q0:q1]
            hw_slice = head_w[q0:q1] if head_w is not None else None

            if self.config.is_dense_passthrough_for_len(s_len):
                output[q0:q1] = self._forward_single_request_dense_from_paged_kv(
                    q_thd=q_slice,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
                continue

            if q_len == 1:
                any_decode = True
                u_req, act_kv = self._forward_hnsar_v3_decode_request(
                    layer_idx=layer_idx,
                    q_bhd=q_slice,
                    gate_bhd=g_slice,
                    q_idx_tok=qi_slice,
                    head_w_tok=hw_slice,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
            else:
                any_prefill = True
                u_req, act_kv = self._forward_hnsar_v3_prefill_request(
                    layer_idx=layer_idx,
                    q_thd=q_slice,
                    gate_thd=g_slice,
                    q_idx_req=qi_slice,
                    head_w_req=hw_slice,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
            output[q0:q1] = u_req
            sparse_q_toks += q_len
            active_kv_sum += act_kv
            cand_kv_sum += s_len

        self.telemetry.sparse_forward_calls += 1
        if any_prefill:
            self.telemetry.sparse_prefill_calls += 1
        if any_decode:
            self.telemetry.sparse_decode_calls += 1
        self.telemetry.sparse_query_tokens_processed += sparse_q_toks
        self.telemetry.total_active_kv_tokens += active_kv_sum
        self.telemetry.total_candidate_kv_tokens += cand_kv_sum

    @staticmethod
    def _extract_paged_batch_geometry(
        attn_metadata: Any,
        layer_slot_mapping: torch.Tensor | None,
    ) -> tuple[
        int,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ] | None:
        """Extract ``(num_actual_tokens, max_seq_len, query_start_loc, seq_lens, block_table, slot_mapping)``."""
        slot_map = (
            layer_slot_mapping
            if layer_slot_mapping is not None
            else getattr(attn_metadata, "slot_mapping", None)
        )
        if all(
            hasattr(attn_metadata, attr)
            for attr in (
                "num_actual_tokens",
                "max_seq_len",
                "query_start_loc",
                "seq_lens",
                "block_table",
            )
        ):
            return (
                int(attn_metadata.num_actual_tokens),
                int(attn_metadata.max_seq_len),
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                attn_metadata.block_table,
                slot_map,
            )
        return None

    @torch.no_grad()
    def forward_global_layer(
        self,
        layer_idx: int,
        attn_layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        layer_slot_mapping: torch.Tensor | None,
        output: torch.Tensor,
        *,
        hidden_states: torch.Tensor | None = None,
    ) -> None:
        """Main per-layer entry point writing un-gated ``[num_padded_tokens, 32, 128]`` into ``output``."""
        if self.config.mode == "hnsar_v3":
            if attn_metadata is None or kv_cache is None or kv_cache.numel() == 0:
                self.telemetry.profiling_dummy_calls += 1
                output.zero_()
                return
            if hidden_states is None:
                raise ValueError(
                    "MUSE_SPARSE_MODE=hnsar_v3 requires post-input_layernorm hidden_states "
                    "(or invoke forward_global_layer_v3 with projected q_idx/k_idx_raw)."
                )
            assert self.hnsar_v3_cores is not None
            core: HNSARv3Core = self.hnsar_v3_cores[str(layer_idx)]  # type: ignore[assignment]
            q_idx_5d, hw_4d = core.indexer.project_queries(hidden_states)
            k_raw_4d = core.indexer.project_raw_keys(hidden_states)
            q_idx_tok = q_idx_5d[0].permute(2, 0, 1, 3).contiguous()
            k_idx_tok = k_raw_4d[0].permute(1, 0, 2).contiguous()
            hw_tok = (
                hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None
            )
            self.forward_global_layer_v3(
                layer_idx=layer_idx,
                attn_layer=attn_layer,
                query=query,
                key=key,
                value=value,
                gate_sig=gate_sig,
                q_idx=q_idx_tok,
                k_idx_raw=k_idx_tok,
                head_w=hw_tok,
                kv_cache=kv_cache,
                attn_metadata=attn_metadata,
                layer_slot_mapping=layer_slot_mapping,
                output=output,
            )
            return

        # 1. Memory profiling / dummy warmup (`attn_metadata is None` or unallocated KV pool):
        if attn_metadata is None or kv_cache is None or kv_cache.numel() == 0:
            self.telemetry.profiling_dummy_calls += 1
            output.zero_()
            return

        summary_cache = self.get_layer_summary_cache(layer_idx, kv_cache)
        geom = self._extract_paged_batch_geometry(attn_metadata, layer_slot_mapping)
        if geom is None:
            # Fallback for non-standard metadata backend: update slots & delegate to native impl.
            summary_cache.update_from_slot_mapping(kv_cache, layer_slot_mapping)
            self.telemetry.dense_passthrough_calls += 1
            attn_layer.impl.forward(
                attn_layer, query, key, value, kv_cache, attn_metadata, output=output
            )
            return

        (
            num_actual_tokens,
            max_seq_len,
            query_start_loc,
            seq_lens,
            block_table,
            slot_mapping,
        ) = geom

        # 2. Pure-decode FULL-CUDAGraph zero-host-sync Triton fastpath:
        #    NEVER inspects Python `max_seq_len` (frozen during CUDAGraph capture) and NEVER calls
        #    `.item()` / `.cpu()` / `.tolist()`. Unifies dense (`seq_lens[b] <= budget`) and sparse
        #    (`seq_lens[b] > budget`) execution inside the exact same captured static graph!
        is_capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
        has_budget = (
            self.config.budget_cap is not None
            or self.config.budget_ratio is not None
        )
        is_pure_decode = (
            query.is_cuda
            and has_budget
            and (
                is_capturing
                or (
                    int(getattr(attn_metadata, "max_query_len", 0)) == 1
                    and int(query.shape[0]) == int(seq_lens.shape[0])
                    and int(query.shape[0]) > 0
                )
            )
        )
        if is_pure_decode:
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
                kv_cache, head_dim=self.head_dim
            )
            scratch = self.get_decode_scratch(
                batch_size=int(query.shape[0]),
                max_blocks=int(block_table.shape[1]),
                device=query.device,
            )
            is_hnsar = self.config.mode == "hnsar"
            if is_hnsar:
                fpack = self._hnsar_fast[layer_idx]
                w_head_32 = fpack["w_q_head_32"]
                delta_lh_32 = self._zeros_d32
                is_calibrated = False
                scale_log_n_rem = True
            else:
                fpack = None
                w_head_32 = (
                    self.calib_params.w_by_layer[layer_idx]
                    if self.calib_params is not None
                    else self._ones_w32
                )
                delta_lh_32 = (
                    self.calib_params.delta_by_layer[layer_idx]
                    if self.calib_params is not None
                    else self._zeros_d32
                )
                assert self.tier1_cfg is not None
                is_calibrated = bool(self.tier1_cfg.calibrated)
                scale_log_n_rem = bool(self.tier1_cfg.remainder_scale_with_log_n_rem)

            run_triton_cudagraph_sparse_decode(
                query=query,
                gate_sig=gate_sig,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_lens=seq_lens,
                block_table=block_table,
                slot_mapping=slot_mapping,
                output=output,
                summary_cache=summary_cache,
                scratch=scratch,
                is_hnsar=is_hnsar,
                is_calibrated=is_calibrated,
                scale_log_n_rem=scale_log_n_rem,
                budget_cap=self.config.budget_cap,
                budget_ratio=self.config.budget_ratio,
                frac_min_budget=(
                    self.config.fractional_min_budget
                    if (is_hnsar or self.config.budget_ratio is not None)
                    else 0
                ),
                frac_hard_cap=self.config.fractional_hard_cap,
                fine16_thresh=self.config.fine16_budget_threshold,
                w_head_32=w_head_32,
                delta_lh_32=delta_lh_32,
                hnsar_pack=fpack,
                page_continuity_alpha=self.config.page_continuity_alpha,
            )
            if not is_capturing:
                self.telemetry.sparse_forward_calls += 1
                self.telemetry.sparse_decode_calls += 1
            return

        # Cache per-batch (query_start_loc, seq_lens) once across all 13 Global layers:
        if (
            layer_idx != GLOBAL_NOPE_LAYER_INDICES[0]
            and attn_metadata is self._cached_meta_ref
            and self._cached_meta_lists is not None
        ):
            q_starts_cpu, s_lens_cpu = self._cached_meta_lists
        else:
            q_starts_cpu = query_start_loc.detach().cpu().tolist()
            s_lens_cpu = seq_lens.detach().cpu().tolist()
            self._cached_meta_ref = attn_metadata
            self._cached_meta_lists = (q_starts_cpu, s_lens_cpu)
        num_reqs = len(s_lens_cpu)

        # Always keep physical-block + Block64 summaries fresh in O(chunk_tokens) via Triton on CUDA!
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        if query.is_cuda and num_actual_tokens > 0:
            fpack_pf = (
                self._hnsar_fast[layer_idx] if self.config.mode == "hnsar" else None
            )
            max_bt_cols = int(block_table.shape[1])
            for req_i in range(num_reqs):
                q_len_i = int(q_starts_cpu[req_i + 1]) - int(q_starts_cpu[req_i])
                s_len_i = int(s_lens_cpu[req_i])
                if q_len_i <= 0 or s_len_i <= 0:
                    continue
                s_cap_i = min(s_len_i, max_bt_cols * 16)
                q_off_i = max(0, s_cap_i - q_len_i)
                triton_update_prefill_req_summaries(
                    k_pages=k_pages,
                    v_pages=v_pages,
                    req_blocks=block_table[req_i],
                    p_start=q_off_i // 16,
                    seq_len=s_cap_i,
                    summary_cache=summary_cache,
                    hnsar_pack=fpack_pf,
                    only_if_dirty=False,
                )
        else:
            summary_cache.update_from_slot_mapping(
                kv_cache, slot_mapping, num_actual_tokens=num_actual_tokens
            )
            if self.config.mode == "hnsar" and num_actual_tokens > 0:
                assert self.hnsar_cores is not None
                core_pf: HNSARCore = self.hnsar_cores[str(layer_idx)]  # type: ignore[assignment]
                summary_cache.ensure_hnsar_cmp16_from_block_table(
                    kv_cache=kv_cache,
                    block_table=block_table,
                    seq_lens=seq_lens,
                    core=core_pf,
                )

        # 3. Fast zero-overhead native vLLM passthrough whenever all prefill sequences fit inside budget:
        if num_actual_tokens <= 0 or self.config.is_dense_passthrough_for_len(
            max_seq_len
        ):
            self.telemetry.dense_passthrough_calls += 1
            attn_layer.impl.forward(
                attn_layer, query, key, value, kv_cache, attn_metadata, output=output
            )
            return

        # 4. Genuine sparse execution over vLLM's paged KV cache (`seq_len > effective_budget`):

        if output.shape[0] > num_actual_tokens:
            output[num_actual_tokens:].zero_()

        any_prefill = False
        any_decode = False
        sparse_q_toks = 0
        active_kv_sum = 0
        cand_kv_sum = 0

        # Collect active sparse decode requests to dispatch GPU-batched (`[B*2, 16, ...]`) when B >= 2:
        decode_groups: dict[tuple[Any, ...], list[tuple[int, int, torch.Tensor, Any]]] = {}
        decode_singles: list[tuple[int, int, torch.Tensor]] = []

        for req_i in range(num_reqs):
            q0 = int(q_starts_cpu[req_i])
            q1 = int(q_starts_cpu[req_i + 1])
            q_len = q1 - q0
            if q_len <= 0:
                continue
            s_len = int(s_lens_cpu[req_i])
            num_pages = (s_len + 15) // 16
            req_blocks = block_table[req_i, :num_pages]
            q_slice = query[q0:q1]
            g_slice = gate_sig[q0:q1]

            if self.config.is_dense_passthrough_for_len(s_len):
                output[q0:q1] = self._forward_single_request_dense_from_paged_kv(
                    q_thd=q_slice,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
                continue

            if q_len == 1:
                any_decode = True
                if self.config.mode == "hnsar":
                    assert self.hnsar_cores is not None
                    core_c: HNSARCore = self.hnsar_cores[str(layer_idx)]  # type: ignore[assignment]
                    pl = compute_hnsar_budget_plan(
                        seq_len=s_len,
                        budget_cap=self.config.budget_cap,
                        budget_ratio=self.config.budget_ratio,
                        fractional_min_budget=self.config.fractional_min_budget,
                        fractional_hard_cap=self.config.fractional_hard_cap,
                        fine16_candidate_multiplier=core_c.config.fine16_candidate_multiplier,
                        fine16_budget_threshold=self.config.fine16_budget_threshold,
                    )
                    sink_p = pl.sink_tokens // 16
                    tail_p = pl.tail_tokens // 16
                    avail_mid_p = max(0, min(num_pages - tail_p, s_len // 16) - sink_p)
                    avail_mid_b = max(0, ((num_pages - tail_p) // 4) - ((sink_p + 3) // 4))
                    batch_ok = (
                        s_len >= 64
                        and (s_len % 64 == 0 or pl.tail_tokens >= pl.cmp_block_size + 64)
                        and (
                            (pl.decode_granularity == "fine16" and pl.slc_dyn_pages16 > 0 and avail_mid_p >= pl.slc_dyn_pages16)
                            or (pl.decode_granularity == "block64_as_4x16" and pl.slc_dyn_blocks64 > 0 and avail_mid_b >= pl.slc_dyn_blocks64)
                        )
                    )
                    if batch_ok:
                        gkey = (
                            pl.decode_granularity,
                            pl.dyadic_level_m,
                            pl.sink_tokens,
                            pl.tail_tokens,
                            pl.slc_dyn_pages16,
                            pl.slc_dyn_blocks64,
                            pl.effective_budget,
                        )
                        decode_groups.setdefault(gkey, []).append((q0, s_len, req_blocks, pl))
                    else:
                        decode_singles.append((q0, s_len, req_blocks))
                else:
                    assert self.tier1_cfg is not None
                    pl = compute_tier1_budget_plan(
                        seq_len=s_len,
                        budget_cap=self.tier1_cfg.budget_cap,
                        budget_ratio=self.tier1_cfg.budget_ratio,
                        fractional_min_budget=self.tier1_cfg.fractional_min_budget,
                        fractional_hard_cap=self.tier1_cfg.fractional_hard_cap,
                    )
                    avail_mid_p = max(0, min(num_pages - pl.local_pages16, s_len // 16) - pl.sink_pages16)
                    if pl.dyn_pages16 > 0 and avail_mid_p >= pl.dyn_pages16:
                        gkey = (pl.sink_pages16, pl.local_pages16, pl.dyn_pages16, pl.effective_budget)
                        decode_groups.setdefault(gkey, []).append((q0, s_len, req_blocks, pl))
                    else:
                        decode_singles.append((q0, s_len, req_blocks))
                continue

            any_prefill = True
            if self.config.mode == "hnsar":
                u_req, act_kv = self._forward_hnsar_prefill_request(
                    layer_idx=layer_idx,
                    q_thd=q_slice,
                    gate_thd=g_slice,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
            else:
                u_req, act_kv = self._forward_tier1_prefill_request(
                    layer_idx=layer_idx,
                    q_thd=q_slice,
                    gate_thd=g_slice,
                    kv_cache=kv_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )

            output[q0:q1] = u_req
            sparse_q_toks += q_len
            active_kv_sum += act_kv
            cand_kv_sum += s_len

        # Dispatch homogeneous decode groups (B >= 2) via vectorized GPU batching:
        for grp in decode_groups.values():
            if len(grp) == 1:
                q0, s_len, rb, _ = grp[0]
                decode_singles.append((q0, s_len, rb))
                continue
            q0_list = [x[0] for x in grp]
            s_list = [x[1] for x in grp]
            rb_list = [x[2] for x in grp]
            ref_plan = grp[0][3]
            q_idx_t = torch.tensor(q0_list, dtype=torch.long, device=query.device)
            q_b = query.index_select(0, q_idx_t)
            g_b = gate_sig.index_select(0, q_idx_t)
            if self.config.mode == "hnsar":
                u_b, act_list = self._forward_hnsar_decode_batch(
                    layer_idx=layer_idx,
                    q_batch=q_b,
                    g_batch=g_b,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks_list=rb_list,
                    seq_lens_list=s_list,
                    plan=ref_plan,
                )
            else:
                u_b, act_list = self._forward_tier1_decode_batch(
                    layer_idx=layer_idx,
                    q_batch=q_b,
                    g_batch=g_b,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks_list=rb_list,
                    seq_lens_list=s_list,
                    plan=ref_plan,
                )
            output.index_copy_(0, q_idx_t, u_b)
            sparse_q_toks += len(grp)
            active_kv_sum += sum(act_list)
            cand_kv_sum += sum(s_list)

        for q0, s_len, req_blocks in decode_singles:
            q_slice = query[q0 : q0 + 1]
            g_slice = gate_sig[q0 : q0 + 1]
            if self.config.mode == "hnsar":
                u_req, act_kv = self._forward_hnsar_decode_request(
                    layer_idx=layer_idx,
                    q_bhd=q_slice,
                    gate_bhd=g_slice,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
            else:
                u_req, act_kv = self._forward_tier1_decode_request(
                    layer_idx=layer_idx,
                    q_bhd=q_slice,
                    gate_bhd=g_slice,
                    kv_cache=kv_cache,
                    summary_cache=summary_cache,
                    req_blocks=req_blocks,
                    seq_len=s_len,
                )
            output[q0 : q0 + 1] = u_req
            sparse_q_toks += 1
            active_kv_sum += act_kv
            cand_kv_sum += s_len

        self.telemetry.sparse_forward_calls += 1
        if any_prefill:
            self.telemetry.sparse_prefill_calls += 1
        if any_decode:
            self.telemetry.sparse_decode_calls += 1
        self.telemetry.sparse_query_tokens_processed += sparse_q_toks
        self.telemetry.total_active_kv_tokens += active_kv_sum
        self.telemetry.total_candidate_kv_tokens += cand_kv_sum

        if layer_idx == 51:
            self.telemetry.layer51_sparse_steps += 1
            step_n = self.telemetry.layer51_sparse_steps
            if step_n == 1 or (step_n % self.config.log_every == 0):
                logger.warning(
                    "[muse_sparse] Active Global NoPE sparse step=%d mode=%s budget=%s "
                    "max_seq_len=%d active_kv_ratio=%.4f sparse_calls=%d",
                    step_n,
                    self.config.mode,
                    self.config.budget_label,
                    max_seq_len,
                    self.telemetry.avg_active_kv_ratio,
                    self.telemetry.sparse_forward_calls,
                )


class GlobalNoPELoRALayerTensors:
    """Pre-scaled BF16 CUDAGraph-safe LoRA matrices for one Global NoPE layer in ``vLLM``."""

    def __init__(
        self,
        layer_idx: int,
        *,
        q_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        k_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        v_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        o_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        tp_all_reduce_o: bool = False,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.q_a, self.q_b_scaled = q_pair if q_pair is not None else (None, None)
        self.k_a, self.k_b_scaled = k_pair if k_pair is not None else (None, None)
        self.v_a, self.v_b_scaled = v_pair if v_pair is not None else (None, None)
        self.o_a, self.o_b_scaled = o_pair if o_pair is not None else (None, None)
        self.tp_all_reduce_o = bool(tp_all_reduce_o)

    def apply_qkv(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply fast TensorCore low-rank residuals onto ``q, k, v`` strictly BEFORE ``qk_norm``."""
        if self.q_a is not None and self.q_b_scaled is not None:
            q = q + F.linear(F.linear(hidden_states, self.q_a), self.q_b_scaled)
        if self.k_a is not None and self.k_b_scaled is not None:
            k = k + F.linear(F.linear(hidden_states, self.k_a), self.k_b_scaled)
        if self.v_a is not None and self.v_b_scaled is not None:
            v = v + F.linear(F.linear(hidden_states, self.v_a), self.v_b_scaled)
        return q, k, v

    def apply_o(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Apply fast TensorCore low-rank residual onto ``o_proj`` output (TP-aware)."""
        if self.o_a is None or self.o_b_scaled is None:
            return output
        delta_o = F.linear(F.linear(attn_output, self.o_a), self.o_b_scaled)
        if self.tp_all_reduce_o:
            from vllm.distributed import tensor_model_parallel_all_reduce

            delta_o = tensor_model_parallel_all_reduce(delta_o)
        return output + delta_o


class GlobalNoPELoRAServingPack:
    """Process-local 13-layer Global-NoPE ``QKV(/O)`` LoRA serving pack for NVFP4 & BF16 ``vLLM``.

    Folds ``scaling = alpha / rank`` into ``lora_B`` once at load time and pre-slices tensors
    for any active Tensor Parallel rank so runtime execution uses pure static-shape cuBLAS
    GEMMs with zero dynamic allocations and 100% ``FULL CUDAGraph`` compatibility.
    """

    def __init__(
        self,
        lora_path: Path,
        layers: dict[int, GlobalNoPELoRALayerTensors],
        *,
        rank: int,
        alpha: float,
        scaling: float,
        target_projections: tuple[str, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.lora_path = lora_path
        self.layers = layers
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(scaling)
        self.target_projections = target_projections
        self.device = device
        self.dtype = dtype

    def get_layer(self, layer_idx: int) -> GlobalNoPELoRALayerTensors | None:
        return self.layers.get(int(layer_idx))

    @classmethod
    def from_safetensors(
        cls,
        lora_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        tp_size: int | None = None,
        tp_rank: int | None = None,
        total_num_kv_heads: int = 2,
    ) -> "GlobalNoPELoRAServingPack":
        from safetensors import safe_open
        import json as _json

        path = Path(lora_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"MUSE_SPARSE_LORA_PATH safetensors file not found: {path}"
            )
        dev = torch.device(device)

        if tp_size is None or tp_rank is None:
            resolved_tp_size = 1
            resolved_tp_rank = 0
            try:
                from vllm.distributed import (
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )

                resolved_tp_size = int(get_tensor_model_parallel_world_size())
                resolved_tp_rank = int(get_tensor_model_parallel_rank())
            except Exception:  # noqa: BLE001
                resolved_tp_size = 1
                resolved_tp_rank = 0
        else:
            resolved_tp_size = int(tp_size)
            resolved_tp_rank = int(tp_rank)

        raw_tensors: dict[str, torch.Tensor] = {}
        header_meta: dict[str, str] = {}
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            if sf.metadata() is not None:
                header_meta = dict(sf.metadata())
            for key in sf.keys():
                raw_tensors[key] = sf.get_tensor(key)

        rank = int(header_meta.get("rank", 16))
        alpha = float(header_meta.get("alpha", float(rank) * 2.0))
        scaling = float(header_meta.get("scaling", alpha / float(max(1, rank))))
        scaling_by_proj: dict[str, float] = {}
        if "scaling_by_projection" in header_meta:
            scaling_by_proj = {
                str(k): float(v)
                for k, v in _json.loads(header_meta["scaling_by_projection"]).items()
            }
        if "target_projections" in header_meta:
            target_projs = tuple(_json.loads(header_meta["target_projections"]))
        else:
            target_projs = ("q_proj", "k_proj", "v_proj", "o_proj")

        # Discover all layers present in checkpoint keys `layers.{idx}.self_attn.{proj}.lora_{A,B}`:
        by_layer_proj: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
        for key, tensor in raw_tensors.items():
            parts = key.split(".")
            if len(parts) == 5 and parts[0] == "layers" and parts[2] == "self_attn":
                l_idx = int(parts[1])
                proj_name = parts[3]
                ab_tag = parts[4]
                by_layer_proj.setdefault(l_idx, {}).setdefault(proj_name, {})[
                    ab_tag
                ] = tensor

        layer_packs: dict[int, GlobalNoPELoRALayerTensors] = {}
        for l_idx, proj_map in sorted(by_layer_proj.items()):
            pairs: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {}
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                entry = proj_map.get(proj_name)
                if entry is None or "lora_A" not in entry or "lora_B" not in entry:
                    pairs[proj_name] = None
                    continue
                a_t = entry["lora_A"].float()
                proj_scaling = float(scaling_by_proj.get(proj_name, scaling))
                b_scaled_t = entry["lora_B"].float() * proj_scaling

                if resolved_tp_size > 1:
                    if proj_name == "q_proj":
                        out_chunk = b_scaled_t.shape[0] // resolved_tp_size
                        b_scaled_t = b_scaled_t[
                            resolved_tp_rank * out_chunk : (resolved_tp_rank + 1) * out_chunk,
                            :,
                        ]
                    elif proj_name in ("k_proj", "v_proj"):
                        if total_num_kv_heads >= resolved_tp_size:
                            kv_chunk = b_scaled_t.shape[0] // resolved_tp_size
                            b_scaled_t = b_scaled_t[
                                resolved_tp_rank * kv_chunk : (resolved_tp_rank + 1) * kv_chunk,
                                :,
                            ]
                        else:
                            reps = resolved_tp_size // max(1, total_num_kv_heads)
                            kv_shard = resolved_tp_rank // max(1, reps)
                            kv_chunk = b_scaled_t.shape[0] // max(1, total_num_kv_heads)
                            b_scaled_t = b_scaled_t[
                                kv_shard * kv_chunk : (kv_shard + 1) * kv_chunk,
                                :,
                            ]
                    elif proj_name == "o_proj":
                        in_chunk = a_t.shape[1] // resolved_tp_size
                        a_t = a_t[
                            :,
                            resolved_tp_rank * in_chunk : (resolved_tp_rank + 1) * in_chunk,
                        ]

                pairs[proj_name] = (
                    a_t.to(device=dev, dtype=dtype).contiguous(),
                    b_scaled_t.to(device=dev, dtype=dtype).contiguous(),
                )

            layer_packs[l_idx] = GlobalNoPELoRALayerTensors(
                layer_idx=l_idx,
                q_pair=pairs["q_proj"],
                k_pair=pairs["k_proj"],
                v_pair=pairs["v_proj"],
                o_pair=pairs["o_proj"],
                tp_all_reduce_o=(resolved_tp_size > 1 and pairs["o_proj"] is not None),
            )

        return cls(
            lora_path=path,
            layers=layer_packs,
            rank=rank,
            alpha=alpha,
            scaling=scaling,
            target_projections=target_projs,
            device=dev,
            dtype=dtype,
        )


def load_global_nope_lora_serving_pack(
    lora_path: str | Path,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    tp_size: int | None = None,
    tp_rank: int | None = None,
) -> GlobalNoPELoRAServingPack:
    """Load a ``global_nope_lora_bf16.safetensors`` checkpoint for ``vLLM`` Global-NoPE serving."""
    return GlobalNoPELoRAServingPack.from_safetensors(
        lora_path=lora_path,
        device=device,
        dtype=dtype,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )


_PLUGIN_REGISTERED: bool = False
_CUSTOM_OP_REGISTERED: bool = False
_ACTIVE_CONFIG: SparseServingConfig | None = None
_ACTIVE_RUNNERS_BY_DEVICE: dict[torch.device, VLLMPagedGlobalSparseRunner] = {}
_ACTIVE_LORA_PACKS_BY_KEY: dict[tuple[str, torch.device, torch.dtype], GlobalNoPELoRAServingPack] = {}
_LAYER_NAME_TO_IDX: dict[str, int] = {}


def get_active_sparse_serving_config() -> SparseServingConfig:
    global _ACTIVE_CONFIG
    if _ACTIVE_CONFIG is None:
        _ACTIVE_CONFIG = SparseServingConfig.from_env()
    return _ACTIVE_CONFIG


def reset_vllm_lora_pack_cache() -> None:
    """Clear cached ``GlobalNoPELoRAServingPack`` GPU packs (useful for unit tests)."""
    _ACTIVE_LORA_PACKS_BY_KEY.clear()


def _get_or_create_lora_pack(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> GlobalNoPELoRAServingPack | None:
    cfg = get_active_sparse_serving_config()
    if cfg.lora_path is None:
        return None
    cache_key = (str(cfg.lora_path), device, dtype)
    pack = _ACTIVE_LORA_PACKS_BY_KEY.get(cache_key)
    if pack is None:
        pack = GlobalNoPELoRAServingPack.from_safetensors(
            lora_path=cfg.lora_path,
            device=device,
            dtype=dtype,
        )
        _ACTIVE_LORA_PACKS_BY_KEY[cache_key] = pack
    return pack


def _get_or_create_runner(device: torch.device) -> VLLMPagedGlobalSparseRunner:
    runner = _ACTIVE_RUNNERS_BY_DEVICE.get(device)
    if runner is None:
        runner = VLLMPagedGlobalSparseRunner(
            config=get_active_sparse_serving_config(),
            device=device,
        )
        _ACTIVE_RUNNERS_BY_DEVICE[device] = runner
    return runner


def get_sparse_plugin_telemetry() -> dict[str, int | float]:
    """Aggregate telemetry across active CUDA device runner(s) in this process."""
    agg = GlobalSparseTelemetry()
    for runner in _ACTIVE_RUNNERS_BY_DEVICE.values():
        t = runner.telemetry
        agg.sparse_forward_calls += t.sparse_forward_calls
        agg.sparse_prefill_calls += t.sparse_prefill_calls
        agg.sparse_decode_calls += t.sparse_decode_calls
        agg.dense_passthrough_calls += t.dense_passthrough_calls
        agg.profiling_dummy_calls += t.profiling_dummy_calls
        agg.sparse_query_tokens_processed += t.sparse_query_tokens_processed
        agg.total_active_kv_tokens += t.total_active_kv_tokens
        agg.total_candidate_kv_tokens += t.total_candidate_kv_tokens
        agg.layer51_sparse_steps += t.layer51_sparse_steps
    return agg.to_dict()


def reset_sparse_plugin_telemetry() -> None:
    for runner in _ACTIVE_RUNNERS_BY_DEVICE.values():
        runner.telemetry.reset()


def _extract_layer_idx_from_name(layer_name: str) -> int:
    cached = _LAYER_NAME_TO_IDX.get(layer_name)
    if cached is not None:
        return cached
    for part in layer_name.split("."):
        if part.isdigit():
            idx = int(part)
            _LAYER_NAME_TO_IDX[layer_name] = idx
            return idx
    raise ValueError(f"Could not extract Global NoPE layer index from {layer_name!r}")


def _install_legacy_vllm_nvfp4_compat(mg_mod: Any) -> None:
    """Ensure older vLLM (< 0.35) also supports W4A16_NVFP4 embeddings & hf_overrides has_vision=False."""
    import vllm.model_executor.layers.quantization.modelopt as mo_mod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from vllm.model_executor.parameter import (
        GroupQuantScaleParameter,
        ModelWeightParameter,
        PerTensorScaleParameter,
    )

    # 1. Respect hf_overrides={"has_vision": False} on both vLLM 0.28 and 0.35 without breaking
    #    vLLM 0.35's native `--language-model-only` (StageMissingLayer):
    if hasattr(mg_mod, "_muse_glimmer_has_vision") and not getattr(
        mg_mod, "_muse_sparse_vision_patched", False
    ):
        orig_has_vision = mg_mod._muse_glimmer_has_vision

        def _patched_has_vision(config: Any) -> bool:
            if getattr(config, "has_vision", True) is False:
                return False
            return bool(orig_has_vision(config))

        mg_mod._muse_glimmer_has_vision = _patched_has_vision
        orig_load_weights = mg_mod.MuseGlimmerForCausalLM.load_weights

        def _patched_load_weights(self: Any, weights: Any) -> set[str]:
            ve = getattr(self, "vision_encoder", None)
            skip_vision = (
                (not getattr(self, "has_vision", True))
                or (ve is None)
                or (not hasattr(ve, "transformer"))
            )
            if not getattr(self, "has_vision", True):
                loader = AutoWeightsLoader(
                    self, skip_prefixes=list(_VISION_SKIP_PREFIXES)
                )
                return loader.load_weights(
                    dequantize_quantized_vision_weights_stream(
                        weights, skip_vision=True
                    ),
                    mapper=self.hf_to_vllm_mapper,
                )
            return orig_load_weights(
                self,
                dequantize_quantized_vision_weights_stream(
                    weights, skip_vision=skip_vision
                ),
            )

        mg_mod.MuseGlimmerForCausalLM.load_weights = _patched_load_weights
        mg_mod._muse_sparse_vision_patched = True

    # 2. Inject quant_config + prefix="model.embed_tokens" into MuseGlimmerModel's
    #    VocabParallelEmbedding without touching @support_torch_compile on MuseGlimmerModel.__init__:
    if not getattr(mg_mod, "_muse_sparse_vpe_patched", False):
        orig_vpe = mg_mod.VocabParallelEmbedding

        def _quant_aware_vpe(
            num_embeddings: int, embedding_dim: int, **kwargs: Any
        ) -> Any:
            if kwargs.get("quant_config") is None:
                try:
                    from vllm.config import get_current_vllm_config_or_none

                    vcfg = get_current_vllm_config_or_none()
                except Exception:  # noqa: BLE001
                    vcfg = None
                if vcfg is not None and getattr(vcfg, "quant_config", None) is not None:
                    kwargs["quant_config"] = vcfg.quant_config
                    kwargs.setdefault("prefix", "model.embed_tokens")
            return orig_vpe(num_embeddings, embedding_dim, **kwargs)

        mg_mod.VocabParallelEmbedding = _quant_aware_vpe
        mg_mod._muse_sparse_vpe_patched = True

    # 3. vLLM >= 0.35 already ships ModelOptNvFp4EmbeddingMethod upstream; patch only older vLLM:
    if hasattr(mo_mod, "ModelOptNvFp4EmbeddingMethod"):
        return
    if getattr(mo_mod, "_muse_sparse_emb_patched", False):
        return

    class _CompatNvFp4EmbeddingMethod(QuantizeMethodBase):
        def __init__(self, quant_config: Any) -> None:
            self.quant_config = quant_config
            self.group_size = int(getattr(quant_config, "group_size", 16))

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size
            rows = sum(output_partition_sizes)
            w_loader = extra_weight_attrs.get("weight_loader")
            layer.params_dtype = params_dtype
            layer.register_parameter(
                "weight",
                ModelWeightParameter(
                    data=torch.empty(
                        rows, input_size_per_partition // 2, dtype=torch.uint8
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=w_loader,
                ),
            )
            layer.register_parameter(
                "weight_scale",
                GroupQuantScaleParameter(
                    data=torch.empty(
                        rows,
                        input_size_per_partition // self.group_size,
                        dtype=torch.float8_e4m3fn,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=w_loader,
                ),
            )
            layer.register_parameter(
                "weight_scale_2",
                PerTensorScaleParameter(
                    data=torch.empty(1, dtype=torch.float32),
                    weight_loader=w_loader,
                ),
            )

        def embedding(
            self, layer: torch.nn.Module, input_: torch.Tensor
        ) -> torch.Tensor:
            flat_ids = input_.reshape(-1).long()
            out_dtype = getattr(layer, "params_dtype", torch.bfloat16)
            deq = dequantize_nvfp4_weight(
                layer.weight.data.index_select(0, flat_ids),
                layer.weight_scale.data.index_select(0, flat_ids),
                layer.weight_scale_2.data,
                out_dtype=out_dtype,
            )
            return deq.view(*input_.shape, layer.embedding_dim)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del layer, x, bias
            raise RuntimeError("Embedding method supports embedding() only.")

    orig_get_qm = ModelOptMixedPrecisionConfig.get_quant_method

    def _patched_get_qm(
        self: ModelOptMixedPrecisionConfig, layer: torch.nn.Module, prefix: str
    ) -> Any:
        qm = orig_get_qm(self, layer, prefix)
        if (
            qm is None
            and isinstance(layer, VocabParallelEmbedding)
            and not isinstance(layer, ParallelLMHead)
            and not self.is_layer_excluded(prefix)
        ):
            if self._resolve_quant_algo(prefix) in ("W4A16_NVFP4", "NVFP4"):
                return _CompatNvFp4EmbeddingMethod(self.w4a16_nvfp4_config)
        return qm

    ModelOptMixedPrecisionConfig.get_quant_method = _patched_get_qm  # type: ignore[method-assign]
    mo_mod._muse_sparse_emb_patched = True


def _register_vllm_custom_op_and_compilation_hooks() -> None:
    """Register ``vllm::muse_global_sparse_attn_with_output`` for ``torch.compile`` & ``FULL_AND_PIECEWISE`` CUDAGraphs."""
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return

    from vllm.config.compilation import CompilationConfig
    import vllm.model_executor.layers.attention.attention as attn_mod
    from vllm.utils.torch_utils import direct_register_custom_op

    resolve_name_fn = getattr(attn_mod, "_resolve_layer_name", lambda x: x)
    layer_name_type = getattr(attn_mod, "LayerNameType", str)
    get_attn_ctx_fn = attn_mod.get_attention_context
    eager_break_dec = getattr(attn_mod, "eager_break_during_capture", None)
    maybe_transfer_dec = getattr(attn_mod, "maybe_transfer_kv_layer", None)

    op_annotations = {
        "query": torch.Tensor,
        "key": torch.Tensor,
        "value": torch.Tensor,
        "gate_sig": torch.Tensor,
        "output": torch.Tensor,
        "layer_name": layer_name_type,
        "kv_cache_dummy_dep": torch.Tensor | None,
        "return": None,
    }

    def _sparse_op_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        output: torch.Tensor,
        layer_name: Any,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> None:
        del kv_cache_dummy_dep
        resolved_name: str = resolve_name_fn(layer_name)
        ctx_tuple = get_attn_ctx_fn(resolved_name)
        if len(ctx_tuple) == 4:
            attn_metadata, attn_layer, kv_cache, layer_slot_mapping = ctx_tuple
        else:
            attn_metadata, attn_layer, kv_cache = ctx_tuple[:3]
            layer_slot_mapping = getattr(attn_metadata, "slot_mapping", None)

        layer_idx = _extract_layer_idx_from_name(resolved_name)
        runner = _get_or_create_runner(query.device)
        runner.forward_global_layer(
            layer_idx=layer_idx,
            attn_layer=attn_layer,
            query=query,
            key=key,
            value=value,
            gate_sig=gate_sig,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            layer_slot_mapping=layer_slot_mapping,
            output=output,
        )

    _sparse_op_impl.__annotations__ = dict(op_annotations)
    wrapped_op = _sparse_op_impl
    if maybe_transfer_dec is not None:
        wrapped_op = maybe_transfer_dec(wrapped_op)
        wrapped_op.__annotations__ = dict(op_annotations)
    if eager_break_dec is not None:
        wrapped_op = eager_break_dec(wrapped_op)
        wrapped_op.__annotations__ = dict(op_annotations)

    def _sparse_op_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        output: torch.Tensor,
        layer_name: Any,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> None:
        del query, key, value, gate_sig, output, layer_name, kv_cache_dummy_dep
        return None

    _sparse_op_fake.__annotations__ = dict(op_annotations)

    direct_register_custom_op(
        op_name=_CUSTOM_OP_NAME,
        op_func=wrapped_op,
        mutates_args=["output"],
        fake_impl=_sparse_op_fake,
    )

    v3_annotations = {
        "query": torch.Tensor,
        "key": torch.Tensor,
        "value": torch.Tensor,
        "gate_sig": torch.Tensor,
        "q_idx": torch.Tensor,
        "k_idx_raw": torch.Tensor,
        "head_w": torch.Tensor | None,
        "output": torch.Tensor,
        "layer_name": layer_name_type,
        "kv_cache_dummy_dep": torch.Tensor | None,
        "return": None,
    }

    def _sparse_v3_op_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        q_idx: torch.Tensor,
        k_idx_raw: torch.Tensor,
        head_w: torch.Tensor | None,
        output: torch.Tensor,
        layer_name: Any,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> None:
        del kv_cache_dummy_dep
        resolved_name: str = resolve_name_fn(layer_name)
        ctx_tuple = get_attn_ctx_fn(resolved_name)
        if len(ctx_tuple) == 4:
            attn_metadata, attn_layer, kv_cache, layer_slot_mapping = ctx_tuple
        else:
            attn_metadata, attn_layer, kv_cache = ctx_tuple[:3]
            layer_slot_mapping = getattr(attn_metadata, "slot_mapping", None)
        layer_idx = _extract_layer_idx_from_name(resolved_name)
        runner = _get_or_create_runner(query.device)
        runner.forward_global_layer_v3(
            layer_idx=layer_idx,
            attn_layer=attn_layer,
            query=query,
            key=key,
            value=value,
            gate_sig=gate_sig,
            q_idx=q_idx,
            k_idx_raw=k_idx_raw,
            head_w=head_w,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            layer_slot_mapping=layer_slot_mapping,
            output=output,
        )

    _sparse_v3_op_impl.__annotations__ = dict(v3_annotations)
    wrapped_v3_op = _sparse_v3_op_impl
    if maybe_transfer_dec is not None:
        wrapped_v3_op = maybe_transfer_dec(wrapped_v3_op)
        wrapped_v3_op.__annotations__ = dict(v3_annotations)
    if eager_break_dec is not None:
        wrapped_v3_op = eager_break_dec(wrapped_v3_op)
        wrapped_v3_op.__annotations__ = dict(v3_annotations)

    def _sparse_v3_op_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        q_idx: torch.Tensor,
        k_idx_raw: torch.Tensor,
        head_w: torch.Tensor | None,
        output: torch.Tensor,
        layer_name: Any,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> None:
        del query, key, value, gate_sig, q_idx, k_idx_raw, head_w, output, layer_name, kv_cache_dummy_dep
        return None

    _sparse_v3_op_fake.__annotations__ = dict(v3_annotations)
    direct_register_custom_op(
        op_name=_CUSTOM_OP_V3_NAME,
        op_func=wrapped_v3_op,
        mutates_args=["output"],
        fake_impl=_sparse_v3_op_fake,
    )

    # Ensure vLLM V1 Inductor piecewise splitter splits cleanly at our Global NoPE ops on prefill/mixed
    # batches while FULL CUDAGraphs capture all 52 layers (including all 13 Global NoPE sparse layers)
    # seamlessly via the zero-host-sync static-shape pure-decode pipelines!
    if hasattr(CompilationConfig, "_attention_ops"):
        for qname in (_CUSTOM_OP_QUALNAME, _CUSTOM_OP_V3_QUALNAME):
            if qname not in CompilationConfig._attention_ops:
                CompilationConfig._attention_ops = [
                    *CompilationConfig._attention_ops,
                    qname,
                ]

    _CUSTOM_OP_REGISTERED = True


def _patch_muse_glimmer_attention(mg_mod: Any) -> None:
    """Patch ``MuseGlimmerAttention.forward`` exclusively on the 13 Global NoPE layers (`3, 7, ..., 51`)."""
    attn_cls = mg_mod.MuseGlimmerAttention
    if getattr(attn_cls, "_muse_sparse_patched", False):
        return

    import vllm.model_executor.layers.attention.attention as attn_mod

    encode_name_fn = getattr(attn_mod, "_encode_layer_name", lambda x: x)
    unified_kv_update_direct = getattr(attn_mod, "unified_kv_cache_update", None)
    orig_forward = attn_cls.forward

    def _patched_muse_glimmer_attention_forward(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Leave all 39 sliding_attention (SWA-2048 RoPE) layers 100% on vLLM's native path!
        is_sliding = (
            getattr(self.attn, "per_layer_sliding_window", None) is not None
            or bool(getattr(self, "use_rope", False))
        )
        if (
            not is_sparse_plugin_enabled()
            or is_sliding
            or int(self.layer_idx) not in GLOBAL_NOPE_LAYER_SET
        ):
            return orig_forward(self, positions, hidden_states)

        # 2. Global NoPE layer (`layer_idx in {3, 7, ..., 51}`, `rotary_emb is None`):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Optional Phase-2 Global-NoPE QKV LoRA low-rank residual (applied BEFORE qk_norm;
        # static-shape BF16 cuBLAS ops -> 100% FULL CUDAGraph compatible on NVFP4 & BF16!):
        lora_pack = _get_or_create_lora_pack(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        lora_layer = (
            lora_pack.get_layer(int(self.layer_idx))
            if lora_pack is not None
            else None
        )
        if lora_layer is not None:
            q, k, v = lora_layer.apply_qkv(hidden_states, q, k, v)

        if getattr(self, "use_qk_norm", True):
            q = q.reshape(-1, self.head_dim)
            q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
            k = k.reshape(-1, self.head_dim)
            k = self.qk_norm(k).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        has_gate = getattr(self, "use_output_gate", True) and hasattr(
            self, "output_gate_proj"
        )
        if has_gate:
            gate_raw, _ = self.output_gate_proj(hidden_states)
            gate_sig = torch.sigmoid(gate_raw)
        else:
            gate_sig = torch.ones_like(q)

        num_tokens = q.shape[0]
        q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
        k_3d = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v_3d = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        gate_3d = gate_sig.view(num_tokens, self.num_heads, self.head_dim)
        out_3d = torch.empty_like(q_3d)

        attn_obj = self.attn
        need_kv_update = (
            not attn_obj.attn_backend.forward_includes_kv_cache_update
            and getattr(attn_obj, "kv_sharing_target_layer_name", None) is None
        )

        active_cfg = get_active_sparse_serving_config()
        if active_cfg.mode == "hnsar_v3":
            runner_v3 = _get_or_create_runner(hidden_states.device)
            assert runner_v3.hnsar_v3_cores is not None
            core_v3: HNSARv3Core = runner_v3.hnsar_v3_cores[str(int(self.layer_idx))]  # type: ignore[assignment]
            q_idx_5d, hw_4d = core_v3.indexer.project_queries(hidden_states)
            k_raw_4d = core_v3.indexer.project_raw_keys(hidden_states)
            q_idx_tok = q_idx_5d[0].permute(2, 0, 1, 3).contiguous()
            k_idx_tok = k_raw_4d[0].permute(1, 0, 2).contiguous()
            hw_tok = (
                hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None
            )
            encoded = encode_name_fn(attn_obj.layer_name)
            if getattr(attn_obj, "use_direct_call", False):
                kv_dep = (
                    unified_kv_update_direct(k_3d, v_3d, attn_obj.layer_name)
                    if (need_kv_update and unified_kv_update_direct is not None)
                    else None
                )
            else:
                kv_dep = (
                    torch.ops.vllm.unified_kv_cache_update(k_3d, v_3d, encoded)
                    if (need_kv_update and hasattr(torch.ops.vllm, "unified_kv_cache_update"))
                    else None
                )
            torch.ops.vllm.muse_global_sparse_v3_attn_with_output(
                q_3d,
                k_3d,
                v_3d,
                gate_3d,
                q_idx_tok,
                k_idx_tok,
                hw_tok,
                out_3d,
                encoded,
                kv_dep,
            )
        elif getattr(attn_obj, "use_direct_call", False):
            kv_dep = (
                unified_kv_update_direct(k_3d, v_3d, attn_obj.layer_name)
                if (need_kv_update and unified_kv_update_direct is not None)
                else None
            )
            torch.ops.vllm.muse_global_sparse_attn_with_output(
                q_3d,
                k_3d,
                v_3d,
                gate_3d,
                out_3d,
                encode_name_fn(attn_obj.layer_name),
                kv_dep,
            )
        else:
            encoded = encode_name_fn(attn_obj.layer_name)
            kv_dep = None
            if need_kv_update and hasattr(torch.ops.vllm, "unified_kv_cache_update"):
                kv_dep = torch.ops.vllm.unified_kv_cache_update(k_3d, v_3d, encoded)
            torch.ops.vllm.muse_global_sparse_attn_with_output(
                q_3d,
                k_3d,
                v_3d,
                gate_3d,
                out_3d,
                encoded,
                kv_dep,
            )

        attn_output = out_3d.view(num_tokens, self.q_size)
        if has_gate:
            attn_output = gate_sig * attn_output
        output, _ = self.o_proj(attn_output)
        if lora_layer is not None:
            output = lora_layer.apply_o(attn_output, output)
        return output

    attn_cls.forward = _patched_muse_glimmer_attention_forward
    attn_cls._muse_sparse_orig_forward = orig_forward
    attn_cls._muse_sparse_patched = True


def _install_kv_cache_zero_init_hook() -> None:
    """Zero freshly committed vLLM ``torch.empty`` KV cache buffers once at startup (defense-in-depth).

    * When ``extensible_kv_cache`` is inactive, zeros ``runner.kv_caches`` right after
      ``GPUModelRunner.initialize_kv_cache`` (when ``not is_profiling``).
    * When ``extensible_kv_cache`` is active (vLLM >= 0.35 virtual-memory reservation), skips
      uncommitted virtual pages during ``initialize_kv_cache`` and zeros the committed views right
      after ``Worker.extend_kv_cache`` maps physical GPU pages (before any live request runs).
    """
    def _zero_committed_kv_caches(runner: Any, stage: str) -> None:
        kv_caches = getattr(runner, "kv_caches", None) or ()
        zeroed = 0
        for cache in kv_caches:
            if isinstance(cache, torch.Tensor) and cache.numel() > 0:
                cache.zero_()
                zeroed += 1
        if zeroed > 0:
            logger.info(
                "[muse_sparse] Zero-initialized %d committed vLLM KV cache tensors (%s).",
                zeroed,
                stage,
            )

    try:
        import vllm.v1.worker.gpu.model_runner as gmr_mod
    except ImportError:
        gmr_mod = None

    if gmr_mod is not None:
        runner_cls = getattr(gmr_mod, "GPUModelRunner", None)
        if runner_cls is not None and not getattr(
            runner_cls, "_muse_sparse_kv_zero_patched", False
        ):
            orig_init_kv = runner_cls.initialize_kv_cache

            def _patched_initialize_kv_cache(
                self: Any, *args: Any, **kwargs: Any
            ) -> Any:
                res = orig_init_kv(self, *args, **kwargs)
                is_profiling = bool(
                    kwargs.get("is_profiling", args[1] if len(args) > 1 else False)
                )
                if (
                    not is_profiling
                    and getattr(self, "extensible_kv_cache", None) is None
                ):
                    _zero_committed_kv_caches(self, "initialize_kv_cache")
                return res

            runner_cls.initialize_kv_cache = _patched_initialize_kv_cache
            runner_cls._muse_sparse_kv_zero_patched = True

    try:
        import vllm.v1.worker.gpu_worker as gw_mod
    except ImportError:
        gw_mod = None

    if gw_mod is not None:
        worker_cls = getattr(gw_mod, "Worker", None)
        if (
            worker_cls is not None
            and hasattr(worker_cls, "extend_kv_cache")
            and not getattr(worker_cls, "_muse_sparse_kv_zero_patched", False)
        ):
            orig_extend_kv = worker_cls.extend_kv_cache

            def _patched_extend_kv_cache(
                self: Any, *args: Any, **kwargs: Any
            ) -> Any:
                res = orig_extend_kv(self, *args, **kwargs)
                _zero_committed_kv_caches(
                    getattr(self, "model_runner", None), "extend_kv_cache"
                )
                return res

            worker_cls.extend_kv_cache = _patched_extend_kv_cache
            worker_cls._muse_sparse_kv_zero_patched = True


def register_vllm_sparse_plugin() -> bool:
    """Idempotent ``vllm.general_plugins`` entry point invoked by API server & EngineCore workers."""
    global _PLUGIN_REGISTERED, _ACTIVE_CONFIG
    _ACTIVE_CONFIG = SparseServingConfig.from_env()
    _ACTIVE_LORA_PACKS_BY_KEY.clear()

    import vllm.model_executor.models.muse_glimmer as mg_mod

    # Always install the W4A16_NVFP4 embed_tokens compatibility shim so MUSE_SPARSE_ENABLE=0
    # (vanilla dense vLLM baseline) can also load Muse-Glimmer-1.5-30B-NVFP4 out-of-the-box!
    _install_legacy_vllm_nvfp4_compat(mg_mod)

    if not _ACTIVE_CONFIG.enabled:
        logger.info(
            "[muse_sparse] Sparse plugin disabled via MUSE_SPARSE_ENABLE=0 (vanilla dense vLLM path)."
        )
        return False

    if _PLUGIN_REGISTERED:
        return True

    _install_kv_cache_zero_init_hook()
    _register_vllm_custom_op_and_compilation_hooks()
    _patch_muse_glimmer_attention(mg_mod)

    _PLUGIN_REGISTERED = True
    logger.warning(
        "[muse_sparse] Registered Global NoPE sparse-attention plugin (13 layers=%s, "
        "mode=%s, budget=%s, enable_cmp=%s, summary_kv_mode=%s, weights=%s, lora=%s).",
        list(GLOBAL_NOPE_LAYER_INDICES),
        _ACTIVE_CONFIG.mode,
        _ACTIVE_CONFIG.budget_label,
        _ACTIVE_CONFIG.enable_cmp,
        _ACTIVE_CONFIG.summary_kv_mode,
        _ACTIVE_CONFIG.weights_path
        if _ACTIVE_CONFIG.mode in ("hnsar", "hnsar_v3")
        else _ACTIVE_CONFIG.calibrated_json_path,
        str(_ACTIVE_CONFIG.lora_path) if _ACTIVE_CONFIG.lora_path is not None else "none",
    )
    return True
