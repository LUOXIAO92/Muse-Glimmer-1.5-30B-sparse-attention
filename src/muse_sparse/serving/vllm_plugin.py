"""Native vLLM V1 ``NoPE-Indexer`` sparse-attention plugin for ``Muse-Glimmer-1.5-30B-NVFP4``.

Entry point registered in ``pyproject.toml``::

    [project.entry-points."vllm.general_plugins"]
    muse_sparse = "muse_sparse.serving.vllm_plugin:register_vllm_sparse_plugin"

Architecture & vLLM V1 Integration Invariants:
1. Hooks **only** the 13 Global NoPE (`32Q:2KV`, `head_dim=128`, `qk_norm=3.87`, `output_gate_proj`)
   layers ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`` when ``MUSE_SPARSE_ENABLE=1``,
   leaving all 39 ``sliding_attention`` (`window = 2048`, RoPE) layers untouched on ``vLLM``'s
   native FlashAttention / FlashInfer sliding-window path.
2. Keeps 100% of the 30.5B language backbone and 1.8B ViT-G/14 vision encoder strictly frozen
   (zero LoRA, zero short-context drift whenever ``seq_len <= effective_budget``).
3. Maintains a compact physical-block-indexed ``4-token`` sub-block ``NoPE-Indexer`` key cache
   (``fp4`` / ``int4`` `72 B/vec`, ``fp8`` `132 B/vec`, or ``bf16`` `256 B/vec`), pairing
   fused Triton ``Exact-Q 4x4 -> P=16`` block-sparse prefill with static-shape FULL-CUDAGraph
   sparse decode and optional ``MUSE_SPARSE_BACKGROUND_SUMMARY=1|0`` Online-LSE fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    GLOBAL_NOPE_LAYER_INDICES,
    ensure_runtime_path,
    resolve_default_nope_indexer_weights_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention.experimental_bg_summary_v2 import (
    DEFAULT_BG_BUDGET_RATIO,
    BlockSummaryV2Cache,
    build_block64_mean_and_energy,
    compute_decode_n_rem_from_selected_pages,
    pool_dyadic_pyramid_with_energy,
)
from ..attention.nope_indexer import (
    BGVersion,
    NoPEIndexerCore,
    _run_triton_p16_block_sparse_prefill,
    _run_triton_p16_block_sparse_prefill_from_sel_pages,
    _run_triton_v3_prefill_cmp_fuse,
    build_prefill_tile_page16_mask,
    compute_nope_indexer_budget_plan,
    load_nope_indexer_checkpoint,
    normalize_bg_version,
    run_triton_build_prefill_sorted_sel_pages,
)
from ..kv_cache.summary_quantization import (
    IndexCacheMode,
    QuantizedSummaryTensor,
    normalize_index_cache_mode,
    quantize_dequantize_summary,
)
from ..runtime.nvfp4_linear import dequantize_nvfp4_weight
from .triton_nope_decode import (
    StaticNoPEDecodeScratch,
    pack_cmp_fusion_weights,
    run_triton_cudagraph_sparse_decode_v3,
    run_triton_score_prefill_tiles_p16_quant,
    update_paged_bg_v2_blk64_triton,
    update_v3_subblock4_cache_from_slot_mapping,
    update_v3_subblock4_cache_static_decode,
)

logger = logging.getLogger("vllm.muse_sparse")

SparseServingMode = Literal["nope_indexer"]
SUPPORTED_SPARSE_MODES: tuple[SparseServingMode, ...] = ("nope_indexer",)
GLOBAL_NOPE_LAYER_SET: frozenset[int] = frozenset(GLOBAL_NOPE_LAYER_INDICES)

_MODE_ALIASES: dict[str, SparseServingMode] = {
    "nope_indexer": "nope_indexer",
    "nope-indexer": "nope_indexer",
    "nope_page_indexer": "nope_indexer",
    "nope": "nope_indexer",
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

_CUSTOM_OP_NAME: str = "muse_global_nope_indexer_attn_with_output"
_CUSTOM_OP_QUALNAME: str = f"vllm::{_CUSTOM_OP_NAME}"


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
    """Stream-dequantize MXFP8 and W4A16_NVFP4 vision-tower weights to ``BF16`` on load."""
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
    raise ValueError(f"Invalid MUSE_SPARSE_ENABLE={raw!r}; expected '1' or '0'.")


def parse_sparse_budget_spec(
    raw_budget: str | int,
    default_min_budget: int = 1024,
    default_hard_cap: int = 16384,
) -> tuple[int | None, float | None, int, int, str]:
    """Parse ``MUSE_SPARSE_BUDGET`` into ``(budget_cap, budget_ratio, min_budget, hard_cap, label)``."""
    spec = str(raw_budget).strip().lower()
    if spec in ("full", "dense", "none"):
        return None, None, int(default_min_budget), int(default_hard_cap), "full"
    if spec in ("top_2pct", "top2pct", "2pct", "2%", "0.02"):
        return None, 0.02, int(default_min_budget), int(default_hard_cap), "top_2pct"
    if spec in ("top_1pct", "top1pct", "1pct", "1%", "0.01"):
        return None, 0.01, int(default_min_budget), int(default_hard_cap), "top_1pct"
    try:
        cap = int(spec.replace("_", ""))
    except ValueError as exc:
        raise ValueError(
            f"Unsupported MUSE_SPARSE_BUDGET={raw_budget!r}; expected positive integer "
            "('16384', '8192', '4096', '2048', '1024') or 'top_2pct' / 'top_1pct' / 'full'."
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


def _checkpoint_has_background_summary(path: Path) -> bool:
    from safetensors import safe_open as _st_open

    with _st_open(str(path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        if "has_cmp_weights" in meta:
            return meta["has_cmp_weights"] == "1"
        return any(".cmp_branch." in k for k in sf.keys())


@dataclass(frozen=True)
class SparseServingConfig:
    """Immutable runtime configuration for ``muse_sparse`` ``NoPE-Indexer`` vLLM serving."""

    enabled: bool = True
    mode: SparseServingMode = "nope_indexer"
    budget_label: str = "4096"
    budget_cap: int | None = 4096
    budget_ratio: float | None = None
    fractional_min_budget: int = 1024
    fractional_hard_cap: int = 16384
    # [Experimental] Background Summary (default False = OFF; 100% budget to exact P=16 pages)
    background_summary: bool = False
    # [Experimental] Background Summary version ('v2' additive +r_bg entropy-gated default; 'v1' legacy)
    bg_version: BGVersion = "v2"
    # [Experimental] Additive background summary budget ratio (+12.5% extra slots when background_summary=True)
    bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO
    bg_tau_sharp: float = 0.25
    bg_margin_sharp: float = 0.15
    bg_variance_scale: float = 0.35
    bg_merge_logit_bias: float = -1.25
    # Default 4-bit INT4 (GGML_TYPE_Q4_0, 72 B/vec); also supports nvfp4 (fp4), fp8_e4m3 (fp8), bfloat16 (bf16)
    index_cache_mode: IndexCacheMode = "q4_0"
    q_tile_size: int = 16
    weights_path: Path = DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
    log_every: int = 64

    def __post_init__(self) -> None:
        raw_mode = str(self.mode).strip().lower()
        if raw_mode not in _MODE_ALIASES:
            raise ValueError(
                f"Unsupported MUSE_SPARSE_MODE={self.mode!r}; expected 'nope_indexer'."
            )
        object.__setattr__(self, "mode", _MODE_ALIASES[raw_mode])
        object.__setattr__(
            self, "index_cache_mode", normalize_index_cache_mode(self.index_cache_mode)
        )
        object.__setattr__(
            self, "bg_version", normalize_bg_version(self.bg_version, default="v2")
        )
        rat = float(self.bg_budget_ratio)
        if not math.isfinite(rat) or rat < 0.0:
            raise ValueError(
                f"MUSE_SPARSE_BG_BUDGET_RATIO must be finite and >= 0.0, got {self.bg_budget_ratio}"
            )
        object.__setattr__(self, "bg_budget_ratio", rat)
        if int(self.q_tile_size) <= 0:
            raise ValueError(f"q_tile_size must be positive, got {self.q_tile_size}")
        object.__setattr__(self, "q_tile_size", int(self.q_tile_size))

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "SparseServingConfig":
        src = os.environ if env is None else env
        enabled = is_sparse_plugin_enabled(src)

        raw_mode = src.get("MUSE_SPARSE_MODE", "nope_indexer").strip().lower()
        if raw_mode not in _MODE_ALIASES:
            raise ValueError(
                f"Unsupported MUSE_SPARSE_MODE={raw_mode!r}; expected 'nope_indexer'."
            )
        mode: SparseServingMode = _MODE_ALIASES[raw_mode]

        min_b = int(src.get("MUSE_SPARSE_MIN_BUDGET", "1024").strip())
        hard_c = int(src.get("MUSE_SPARSE_HARD_CAP", "16384").strip())
        b_cap, b_rat, frac_min, frac_cap, b_label = parse_sparse_budget_spec(
            src.get("MUSE_SPARSE_BUDGET", "4096"),
            default_min_budget=min_b,
            default_hard_cap=hard_c,
        )

        # [Experimental] Background Summary defaults to False (0) when env var is unset:
        bg_raw = (
            src.get("MUSE_SPARSE_BACKGROUND_SUMMARY", "").strip()
            or src.get("MUSE_SPARSE_ENABLE_CMP", "").strip()
        )
        has_bg_env = bool(bg_raw)
        bg_summary = (
            _parse_bool_flag(bg_raw, "MUSE_SPARSE_BACKGROUND_SUMMARY")
            if has_bg_env
            else False
        )

        bg_ver_raw = src.get("MUSE_SPARSE_BG_VERSION", "").strip()
        bg_version = normalize_bg_version(bg_ver_raw if bg_ver_raw else "v2", default="v2")

        bg_rat_raw = src.get("MUSE_SPARSE_BG_BUDGET_RATIO", "").strip()
        bg_budget_ratio = (
            float(bg_rat_raw) if bg_rat_raw else DEFAULT_BG_BUDGET_RATIO
        )
        if not math.isfinite(bg_budget_ratio) or bg_budget_ratio < 0.0:
            raise ValueError(
                f"Invalid MUSE_SPARSE_BG_BUDGET_RATIO={bg_rat_raw!r}; expected finite float >= 0.0."
            )
        bg_tau_sharp = float(src.get("MUSE_SPARSE_BG_TAU_SHARP", "").strip() or "0.25")
        bg_margin_sharp = float(src.get("MUSE_SPARSE_BG_MARGIN_SHARP", "").strip() or "0.15")
        bg_variance_scale = float(src.get("MUSE_SPARSE_BG_VARIANCE_SCALE", "").strip() or "0.35")
        bg_merge_logit_bias = float(src.get("MUSE_SPARSE_BG_MERGE_BIAS", "").strip() or "-1.25")

        # Index Cache defaults to INT4 (`q4_0`, 72 B/vec) when env var is unset:
        cache_raw = (
            src.get("MUSE_SPARSE_INDEX_CACHE", "").strip()
            or src.get("MUSE_SPARSE_SUMMARY_KV_MODE", "").strip()
        )
        index_cache_mode = normalize_index_cache_mode(cache_raw if cache_raw else "int4")

        q_tile_raw = src.get("MUSE_SPARSE_Q_TILE_SIZE", "").strip()
        q_tile_size = int(q_tile_raw) if q_tile_raw else 16

        w_override = (
            src.get("MUSE_SPARSE_INDEXER_WEIGHTS_PATH", "").strip()
            or src.get("MUSE_SPARSE_WEIGHTS_PATH", "").strip()
        )
        if w_override:
            from ..export.merge_bf16_and_gguf import (
                _parse_hf_hub_spec,
                resolve_indexer_source,
            )

            cand_w = Path(w_override).expanduser()
            if cand_w.is_dir() or (
                not cand_w.exists() and _parse_hf_hub_spec(w_override) is not None
            ):
                weights_path = resolve_indexer_source(
                    w_override, require_safetensors=True
                ).resolved_path
            else:
                weights_path = cand_w
        else:
            weights_path = DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
        if weights_path.is_file() and weights_path.suffix.lower() == ".safetensors":
            try:
                from safetensors import safe_open as _st_open

                with _st_open(str(weights_path), framework="pt", device="cpu") as _sf:
                    _meta = _sf.metadata() or {}
                # NOTE: Never let embedded checkpoint header metadata (`enable_cmp="1"`,
                # `summary_kv_mode="nvfp4"`) override runtime defaults (`background_summary=False`,
                # `index_cache_mode="q4_0"`) when env vars are unset!
                if not q_tile_raw and "q_tile_size" in _meta:
                    q_tile_size = int(_meta["q_tile_size"])
            except Exception:  # noqa: BLE001
                pass

        log_every = max(1, int(src.get("MUSE_SPARSE_LOG_EVERY", "64").strip()))
        return cls(
            enabled=enabled,
            mode=mode,
            budget_label=b_label,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=frac_min,
            fractional_hard_cap=frac_cap,
            background_summary=bg_summary,
            bg_version=bg_version,
            bg_budget_ratio=bg_budget_ratio,
            bg_tau_sharp=bg_tau_sharp,
            bg_margin_sharp=bg_margin_sharp,
            bg_variance_scale=bg_variance_scale,
            bg_merge_logit_bias=bg_merge_logit_bias,
            index_cache_mode=index_cache_mode,
            q_tile_size=q_tile_size,
            weights_path=weights_path,
            log_every=log_every,
        )

    def resolve_weights_path(self) -> Path:
        """Resolve active ``NoPE-Indexer`` `.safetensors` path lazily (local file or HF Hub auto-download)."""
        if self.weights_path.is_file():
            return self.weights_path
        if self.weights_path == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS:
            return resolve_default_nope_indexer_weights_path(require_safetensors=True)
        from ..export.merge_bf16_and_gguf import (
            _parse_hf_hub_spec,
            resolve_indexer_source,
        )

        raw = str(self.weights_path).strip()
        if self.weights_path.is_dir() or _parse_hf_hub_spec(raw) is not None:
            return resolve_indexer_source(
                raw, require_safetensors=True
            ).resolved_path
        raise FileNotFoundError(
            f"NoPE-Indexer checkpoint not found at {self.weights_path}. "
            f"Set MUSE_SPARSE_INDEXER_WEIGHTS_PATH or allow access to {DEFAULT_NOPE_INDEXER_HF_REPO_ID}."
        )

    def effective_budget_for_len(self, seq_len: int) -> int:
        if seq_len <= 0:
            return 0
        return compute_nope_indexer_budget_plan(
            seq_len=seq_len,
            budget_cap=self.budget_cap,
            budget_ratio=self.budget_ratio,
            enable_cmp=self.background_summary,
            bg_version=self.bg_version,
            bg_budget_ratio=self.bg_budget_ratio,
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


class PagedGlobalBlockSummaryCache:
    """Physical-block-indexed ``4-token`` sub-block ``NoPE-Indexer`` + ``64-token`` ``cmp`` cache (`block_size=16`)."""

    def __init__(
        self,
        num_blocks: int,
        num_kv_heads: int = 2,
        page_size: int = 16,
        head_dim: int = 128,
        index_cache_mode: IndexCacheMode = "q4_0",
        indexer_head_dim: int = 128,
        enable_cmp: bool = False,
        bg_version: BGVersion = "v1",
        device: torch.device | str = "cuda",
    ) -> None:
        if page_size != 16:
            raise ValueError(
                f"Muse-Glimmer NoPE-Indexer paged plugin requires block_size=16, got {page_size}."
            )
        self.num_blocks = int(num_blocks)
        self.num_kv_heads = int(num_kv_heads)
        self.page_size = int(page_size)
        self.head_dim = int(head_dim)
        self.index_cache_mode: IndexCacheMode = normalize_index_cache_mode(index_cache_mode)
        self.indexer_head_dim = int(indexer_head_dim)
        self.enable_cmp = bool(enable_cmp)
        self.bg_version: BGVersion = normalize_bg_version(bg_version)
        self.device = torch.device(device)

        self.idx_k_sub4 = QuantizedSummaryTensor(
            (self.num_blocks, self.num_kv_heads, 4, self.indexer_head_dim),
            mode=self.index_cache_mode,
            device=self.device,
        )
        # Compact FP16 partial sum on CUDA saves ~200 MiB across 13 layers at 30k blocks (FP32 on CPU):
        partial_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.idx_partial_sum = torch.zeros(
            (self.num_blocks, self.num_kv_heads, self.indexer_head_dim),
            dtype=partial_dtype,
            device=self.device,
        )
        if self.enable_cmp:
            self.blk64_k_cmp: QuantizedSummaryTensor | None = QuantizedSummaryTensor(
                (self.num_blocks, self.num_kv_heads, self.head_dim),
                mode=self.index_cache_mode,
                device=self.device,
            )
            self.blk64_v_cmp: QuantizedSummaryTensor | None = QuantizedSummaryTensor(
                (self.num_blocks, self.num_kv_heads, self.head_dim),
                mode=self.index_cache_mode,
                device=self.device,
            )
            self.blk64_ek: torch.Tensor | None = torch.zeros(
                (self.num_blocks, self.num_kv_heads),
                dtype=torch.float32,
                device=self.device,
            )
            self.blk64_tag: torch.Tensor | None = torch.full(
                (self.num_blocks, 3), -1, dtype=torch.int32, device=self.device
            )
        else:
            self.blk64_k_cmp = None
            self.blk64_v_cmp = None
            self.blk64_ek = None
            self.blk64_tag = None

    @staticmethod
    def split_vllm_kv_cache(
        kv_cache: torch.Tensor,
        head_dim: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(k_pages, v_pages)`` views of shape ``[num_blocks, 2, 16, 128]``."""
        if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * head_dim:
            return kv_cache[..., :head_dim], kv_cache[..., head_dim:]
        if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
            return kv_cache[0].transpose(1, 2), kv_cache[1].transpose(1, 2)
        raise ValueError(
            f"Unrecognized vLLM Global NoPE kv_cache shape: {tuple(kv_cache.shape)}"
        )

    @torch.no_grad()
    def update_subblock4_from_slot_mapping(
        self,
        k_idx_raw: torch.Tensor,
        slot_mapping: torch.Tensor | None,
        k_norm_weight: torch.Tensor,
        num_actual_tokens: int | None = None,
        norm_eps: float = 1e-5,
    ) -> None:
        """Update physical-block-indexed ``4-token`` sub-block indexer keys (`fp4 | int4 | fp8 | bf16`)."""
        if slot_mapping is None or slot_mapping.numel() == 0:
            return
        slots = slot_mapping.reshape(-1)
        n_tok = int(slots.numel())
        if num_actual_tokens is not None and num_actual_tokens < n_tok:
            n_tok = int(num_actual_tokens)
            slots = slots[:n_tok]
        if n_tok <= 0:
            return
        k_in = k_idx_raw[:n_tok]

        # Zero-host-sync fused Triton fastpath on CUDA (`0` `.item()`, `0` `torch.unique`):
        if (
            k_in.is_cuda
            and self.num_kv_heads == 2
            and self.indexer_head_dim == 128
        ):
            update_v3_subblock4_cache_from_slot_mapping(
                k_idx_raw=k_in,
                slot_mapping=slots,
                k_norm_weight=k_norm_weight,
                idx_partial_sum=self.idx_partial_sum,
                idx_k_sub4=self.idx_k_sub4,
                num_actual_tokens=n_tok,
                blk64_tag=self.blk64_tag,
                norm_eps=norm_eps,
            )
            return

        valid_mask = slots >= 0
        if not bool(valid_mask.any().item()):
            return
        v_slots = slots[valid_mask].long()
        v_k = k_in[valid_mask].float()
        phys_all = torch.div(v_slots, 16, rounding_mode="floor")
        tok_off_all = v_slots % 16
        sub_all = torch.div(tok_off_all, 4, rounding_mode="floor")
        intra_all = tok_off_all % 4

        if self.blk64_tag is not None:
            tok0 = tok_off_all == 0
            if bool(tok0.any().item()):
                self.blk64_tag[phys_all[tok0], 0] = -1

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

    @torch.no_grad()
    def update_cmp64_for_request(
        self,
        req_blocks: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        cmp_branch: Any,
        seq_len: int,
    ) -> None:
        """Incrementally compress only newly completed or uncached 64-token (`4`-page) blocks."""
        if (
            (not self.enable_cmp)
            or self.blk64_k_cmp is None
            or self.blk64_v_cmp is None
            or self.blk64_tag is None
            or cmp_branch is None
        ):
            return
        n_full_blk64 = int(seq_len) // 64
        if n_full_blk64 <= 0:
            return
        p4 = req_blocks[: n_full_blk64 * 4].to(torch.int32).view(n_full_blk64, 4)
        phys3 = p4[:, 3].long()
        tags = self.blk64_tag.index_select(0, phys3)
        miss_mask = (tags[:, 0] != p4[:, 0]) | (tags[:, 1] != p4[:, 1]) | (tags[:, 2] != p4[:, 2])
        if not bool(miss_mask.any().item()):
            return

        miss_p4 = p4[miss_mask]
        n_miss = int(miss_p4.shape[0])
        miss_flat = miss_p4.reshape(-1).long()
        k_miss = (
            k_pages.index_select(0, miss_flat)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, n_miss * 64, self.head_dim)
            .to(torch.bfloat16)
        )
        v_miss = (
            v_pages.index_select(0, miss_flat)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, n_miss * 64, self.head_dim)
            .to(torch.bfloat16)
        )
        kc64, vc64, _ = cmp_branch.compress_base_blocks64(k_miss, v_miss)
        miss_phys3 = miss_p4[:, 3].long()
        self.blk64_k_cmp.index_copy_(0, miss_phys3, kc64[0].transpose(0, 1))
        self.blk64_v_cmp.index_copy_(0, miss_phys3, vc64[0].transpose(0, 1))
        self.blk64_tag.index_copy_(0, miss_phys3, miss_p4[:, :3].contiguous())

    @torch.no_grad()
    def gather_cmp64_for_request(
        self,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather cached 64-token summaries ``(k_cmp64, v_cmp64, valid_counts64)`` in O(S/64)."""
        assert self.blk64_k_cmp is not None and self.blk64_v_cmp is not None
        n_blk64_total = (int(seq_len) + 63) // 64
        n_full_blk64 = int(seq_len) // 64
        if n_full_blk64 <= 0:
            z = torch.zeros(
                (1, self.num_kv_heads, n_blk64_total, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            vc = torch.zeros((n_blk64_total,), dtype=torch.int32, device=self.device)
            return z, z.clone(), vc

        phys3 = req_blocks[3 : n_full_blk64 * 4 : 4].long()
        kc = (
            self.blk64_k_cmp.index_select(0, phys3, out_dtype=torch.float32)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        vc_t = (
            self.blk64_v_cmp.index_select(0, phys3, out_dtype=torch.float32)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        counts = torch.full((n_full_blk64,), 64, dtype=torch.int32, device=self.device)
        if n_full_blk64 < n_blk64_total:
            z1 = torch.zeros((1, self.num_kv_heads, 1, self.head_dim), dtype=torch.float32, device=self.device)
            kc = torch.cat([kc, z1], dim=2)
            vc_t = torch.cat([vc_t, z1], dim=2)
            counts = torch.cat([counts, torch.zeros((1,), dtype=torch.int32, device=self.device)], dim=0)
        return kc, vc_t, counts

    @torch.no_grad()
    def update_bg_v2_blk64_for_batch(
        self,
        *,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int | None = None,
    ) -> None:
        """Zero-host-sync Triton batch update of `(blk64_k_cmp, blk64_v_cmp, blk64_ek, blk64_tag)`."""
        if (
            (not self.enable_cmp)
            or self.blk64_k_cmp is None
            or self.blk64_v_cmp is None
            or self.blk64_ek is None
            or self.blk64_tag is None
        ):
            return
        if k_pages.is_cuda and self.num_kv_heads == 2 and self.head_dim == 128:
            update_paged_bg_v2_blk64_triton(
                k_pages=k_pages,
                v_pages=v_pages,
                block_table=block_table,
                seq_lens=seq_lens,
                blk64_k_cmp=self.blk64_k_cmp,
                blk64_v_cmp=self.blk64_v_cmp,
                blk64_ek=self.blk64_ek,
                blk64_tag=self.blk64_tag,
                max_seq_len=max_seq_len,
            )
            return
        n_reqs = min(int(block_table.shape[0]), int(seq_lens.shape[0]))
        for r_i in range(n_reqs):
            s_i = int(seq_lens[r_i].item())
            if s_i >= 64:
                n_p = (s_i + 15) // 16
                self.update_bg_v2_blk64_for_request(
                    req_blocks=block_table[r_i, :n_p],
                    k_pages=k_pages,
                    v_pages=v_pages,
                    seq_len=s_i,
                )

    @torch.no_grad()
    def update_bg_v2_blk64_for_request(
        self,
        req_blocks: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        seq_len: int,
    ) -> None:
        """Incrementally compute parameter-free `(k_bar64, v_bar64, e_k64)` for uncached blocks."""
        if (
            (not self.enable_cmp)
            or self.blk64_k_cmp is None
            or self.blk64_v_cmp is None
            or self.blk64_ek is None
            or self.blk64_tag is None
        ):
            return
        n_full_blk64 = int(seq_len) // 64
        if n_full_blk64 <= 0:
            return
        if k_pages.is_cuda and self.num_kv_heads == 2 and self.head_dim == 128:
            bt_1 = req_blocks[: n_full_blk64 * 4].unsqueeze(0)
            s_1 = torch.tensor([int(seq_len)], dtype=torch.int32, device=self.device)
            update_paged_bg_v2_blk64_triton(
                k_pages=k_pages,
                v_pages=v_pages,
                block_table=bt_1,
                seq_lens=s_1,
                blk64_k_cmp=self.blk64_k_cmp,
                blk64_v_cmp=self.blk64_v_cmp,
                blk64_ek=self.blk64_ek,
                blk64_tag=self.blk64_tag,
                max_seq_len=int(seq_len),
            )
            return

        p4 = req_blocks[: n_full_blk64 * 4].to(torch.int32).view(n_full_blk64, 4)
        phys3 = p4[:, 3].long()
        tags = self.blk64_tag.index_select(0, phys3)
        miss_mask = (tags[:, 0] != p4[:, 0]) | (tags[:, 1] != p4[:, 1]) | (tags[:, 2] != p4[:, 2])
        if not bool(miss_mask.any().item()):
            return

        miss_p4 = p4[miss_mask]
        n_miss = int(miss_p4.shape[0])
        miss_flat = miss_p4.reshape(-1).long()
        k_miss = (
            k_pages.index_select(0, miss_flat)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, n_miss * 64, self.head_dim)
            .to(torch.bfloat16)
        )
        v_miss = (
            v_pages.index_select(0, miss_flat)
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, n_miss * 64, self.head_dim)
            .to(torch.bfloat16)
        )
        v2_c = build_block64_mean_and_energy(
            k_miss, v_miss, base_block_size=64, out_dtype=torch.float32, use_triton=False
        )
        miss_phys3 = miss_p4[:, 3].long()
        self.blk64_k_cmp.index_copy_(0, miss_phys3, v2_c.k_bar[0].transpose(0, 1))
        self.blk64_v_cmp.index_copy_(0, miss_phys3, v2_c.v_bar[0].transpose(0, 1))
        self.blk64_ek.index_copy_(0, miss_phys3, v2_c.e_k[0].transpose(0, 1).float())
        self.blk64_tag.index_copy_(0, miss_phys3, miss_p4[:, :3].contiguous())

    @torch.no_grad()
    def gather_bg_v2_blk64_for_request(
        self,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> BlockSummaryV2Cache:
        """Gather cached parameter-free `(k_bar64, v_bar64, e_k64, valid_counts64)` in `O(S/64)`."""
        assert (
            self.blk64_k_cmp is not None
            and self.blk64_v_cmp is not None
            and self.blk64_ek is not None
        )
        n_blk64_total = (int(seq_len) + 63) // 64
        n_full_blk64 = int(seq_len) // 64
        if n_full_blk64 <= 0:
            z = torch.zeros(
                (1, self.num_kv_heads, n_blk64_total, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            ze = torch.zeros(
                (1, self.num_kv_heads, n_blk64_total),
                dtype=torch.float32,
                device=self.device,
            )
            vc = torch.zeros((n_blk64_total,), dtype=torch.int32, device=self.device)
            return BlockSummaryV2Cache(
                k_bar=z, v_bar=z.clone(), e_k=ze, valid_counts=vc, block_size=64
            )

        phys3 = req_blocks[3 : n_full_blk64 * 4 : 4].long()
        kc = (
            self.blk64_k_cmp.index_select(0, phys3, out_dtype=torch.float32)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        vc_t = (
            self.blk64_v_cmp.index_select(0, phys3, out_dtype=torch.float32)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        ek_t = (
            self.blk64_ek.index_select(0, phys3)
            .float()
            .transpose(0, 1)
            .unsqueeze(0)
        )
        counts = torch.full((n_full_blk64,), 64, dtype=torch.int32, device=self.device)
        if n_full_blk64 < n_blk64_total:
            z1 = torch.zeros(
                (1, self.num_kv_heads, 1, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            ze1 = torch.zeros(
                (1, self.num_kv_heads, 1), dtype=torch.float32, device=self.device
            )
            kc = torch.cat([kc, z1], dim=2)
            vc_t = torch.cat([vc_t, z1], dim=2)
            ek_t = torch.cat([ek_t, ze1], dim=2)
            counts = torch.cat(
                [counts, torch.zeros((1,), dtype=torch.int32, device=self.device)], dim=0
            )
        return BlockSummaryV2Cache(
            k_bar=kc, v_bar=vc_t, e_k=ek_t, valid_counts=counts, block_size=64
        )


class VLLMPagedGlobalSparseRunner:
    """Process-local 13-layer Global NoPE ``NoPE-Indexer`` runner over ``vLLM``'s paged KV cache."""

    def __init__(
        self,
        config: SparseServingConfig,
        device: torch.device | str = "cuda",
        *,
        indexer_cores: nn.ModuleDict | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.telemetry = GlobalSparseTelemetry()
        self.num_qo_heads = 32
        self.num_kv_heads = 2
        self.gqa_group_size = 16
        self.head_dim = 128
        self.sm_scale: float = self.head_dim**-0.5

        self._g_idx_2 = torch.arange(
            self.num_kv_heads, device=self.device, dtype=torch.long
        ).unsqueeze(1)
        self._intra16 = torch.arange(
            16, device=self.device, dtype=torch.long
        ).view(1, 1, 16)

        if indexer_cores is not None:
            cores = indexer_cores.to(self.device)
            for core_m in cores.values():
                assert isinstance(core_m, NoPEIndexerCore)
                core_m.config.budget_cap = self.config.budget_cap
                core_m.config.budget_ratio = self.config.budget_ratio
                core_m.config.fractional_min_budget = self.config.fractional_min_budget
                core_m.config.fractional_hard_cap = self.config.fractional_hard_cap
                core_m.config.q_tile_size = self.config.q_tile_size
                core_m.config.bg_version = self.config.bg_version
                core_m.config.bg_budget_ratio = self.config.bg_budget_ratio
                core_m.config.bg_tau_sharp = self.config.bg_tau_sharp
                core_m.config.bg_margin_sharp = self.config.bg_margin_sharp
                core_m.config.bg_variance_scale = self.config.bg_variance_scale
                core_m.config.bg_merge_logit_bias = self.config.bg_merge_logit_bias
                core_m.sync_bg_v2_config()
                core_m.set_summary_kv_mode(self.config.index_cache_mode)
                if self.config.bg_version == "v2" or (
                    core_m.cmp_branch is not None and core_m.fusion is not None
                ):
                    core_m.set_enable_cmp(self.config.background_summary)
                else:
                    core_m.config.enable_cmp = False
        else:
            resolved_w_path = self.config.resolve_weights_path()
            has_bg = _checkpoint_has_background_summary(resolved_w_path)
            can_enable_bg = bool(
                self.config.background_summary
                and (self.config.bg_version == "v2" or has_bg)
            )
            cores, _ = load_nope_indexer_checkpoint(
                resolved_w_path,
                config_overrides={
                    "budget_cap": self.config.budget_cap,
                    "budget_ratio": self.config.budget_ratio,
                    "fractional_min_budget": self.config.fractional_min_budget,
                    "fractional_hard_cap": self.config.fractional_hard_cap,
                    "q_tile_size": self.config.q_tile_size,
                    "enable_cmp": can_enable_bg,
                    "bg_version": self.config.bg_version,
                    "bg_budget_ratio": self.config.bg_budget_ratio,
                    "bg_tau_sharp": self.config.bg_tau_sharp,
                    "bg_margin_sharp": self.config.bg_margin_sharp,
                    "bg_variance_scale": self.config.bg_variance_scale,
                    "bg_merge_logit_bias": self.config.bg_merge_logit_bias,
                    "summary_kv_mode": self.config.index_cache_mode,
                },
                device=self.device,
            )
        cores.eval()
        for p in cores.parameters():
            p.requires_grad_(False)
        # Cast heavy linear projections to BF16 on CUDA (bit-exact for FP8 checkpoints, 2x less VRAM & faster):
        if self.device.type == "cuda":
            for core_m in cores.values():
                assert isinstance(core_m, NoPEIndexerCore)
                core_m.indexer.attn_q_proj.to(dtype=torch.bfloat16)
                core_m.indexer.attn_k_proj.to(dtype=torch.bfloat16)
                if core_m.indexer.head_proj is not None:
                    core_m.indexer.head_proj.to(dtype=torch.bfloat16)
                core_m.indexer._get_fused_qhk_weight_bf16()
        self.indexer_cores = cores
        self._cmp_packs: dict[int, dict[str, Any] | None] = {
            int(k_str): pack_cmp_fusion_weights(core_m) for k_str, core_m in cores.items()
        }
        self._summary_caches: dict[int, PagedGlobalBlockSummaryCache] = {}
        self._decode_scratch: StaticNoPEDecodeScratch | None = None
        self._step_meta_sig: tuple[int, int, int, int, int, int, int] | None = None
        self._step_meta_last_layer: int = 10**9
        self._step_meta_lists: tuple[list[int], list[int]] | None = None

    def _read_step_batch_seq_metadata(
        self,
        layer_idx: int,
        attn_metadata: Any,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        num_actual_tokens: int,
        max_seq_len: int,
    ) -> tuple[list[int], list[int]]:
        """Read `(query_start_loc, seq_lens)` at most once per 52-layer step (0x if CPU mirror present)."""
        sig = (
            id(attn_metadata),
            int(query_start_loc.data_ptr()),
            int(query_start_loc.numel()),
            int(seq_lens.data_ptr()),
            int(seq_lens.numel()),
            int(num_actual_tokens),
            int(max_seq_len),
        )
        if (
            self._step_meta_lists is not None
            and self._step_meta_sig == sig
            and int(layer_idx) > self._step_meta_last_layer
        ):
            self._step_meta_last_layer = int(layer_idx)
            return self._step_meta_lists

        q_cpu_attr = getattr(attn_metadata, "query_start_loc_cpu", None)
        if isinstance(q_cpu_attr, torch.Tensor) and not q_cpu_attr.is_cuda and q_cpu_attr.numel() == query_start_loc.numel():
            q_list = [int(x) for x in q_cpu_attr.tolist()]
        else:
            q_list = [int(x) for x in query_start_loc.detach().cpu().tolist()]

        s_cpu_attr = getattr(attn_metadata, "seq_lens_cpu", None)
        if isinstance(s_cpu_attr, torch.Tensor) and not s_cpu_attr.is_cuda and s_cpu_attr.numel() == seq_lens.numel():
            s_list = [int(x) for x in s_cpu_attr.tolist()]
        else:
            s_list = [int(x) for x in seq_lens.detach().cpu().tolist()]

        self._step_meta_sig = sig
        self._step_meta_last_layer = int(layer_idx)
        self._step_meta_lists = (q_list, s_list)
        return q_list, s_list

    def _get_or_init_decode_scratch(
        self,
        bsz: int,
        max_blocks: int,
        k_topk_max: int,
        enable_cmp: bool,
        *,
        is_capturing: bool,
    ) -> StaticNoPEDecodeScratch:
        sc = self._decode_scratch
        if sc is not None and sc.fits(bsz, max_blocks, k_topk_max, enable_cmp):
            return sc
        new_b = max(int(bsz), 64, sc.max_batch if sc is not None else 64)
        new_p = max(int(max_blocks), sc.max_blocks if sc is not None else 1)
        new_k = max(int(k_topk_max), sc.max_k_topk if sc is not None else 1)
        new_cmp = bool(enable_cmp or (sc is not None and sc.enable_cmp))
        built = StaticNoPEDecodeScratch(
            max_batch=new_b,
            max_blocks=new_p,
            max_k_topk=min(new_k, new_p),
            num_splits=32,
            cmp_splits=16,
            enable_cmp=new_cmp,
            device=self.device,
        )
        # Never persist tensors allocated inside a CUDA Graph capture memory pool onto `self`!
        if not is_capturing:
            self._decode_scratch = built
        return built

    def _is_bg_active(self, core: NoPEIndexerCore) -> bool:
        if not self.config.background_summary:
            return False
        if self.config.bg_version == "v2":
            return bool(self.config.bg_budget_ratio > 0.0)
        return bool(core.cmp_branch is not None and core.fusion is not None)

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
        if existing is None or existing.num_blocks < num_blocks:
            core: NoPEIndexerCore = self.indexer_cores[str(layer_idx)]  # type: ignore[assignment]
            bg_on = self._is_bg_active(core)
            existing = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                num_kv_heads=self.num_kv_heads,
                page_size=page_size,
                head_dim=self.head_dim,
                index_cache_mode=self.config.index_cache_mode,
                indexer_head_dim=core.config.indexer_head_dim,
                enable_cmp=bg_on,
                bg_version=self.config.bg_version,
                device=kv_cache.device,
            )
            self._summary_caches[layer_idx] = existing
        return existing

    @torch.no_grad()
    def _gather_sequence_sub4_keys(
        self,
        summary_cache: PagedGlobalBlockSummaryCache,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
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
    def _attend_selected_pages_decode_2kv(
        self,
        q_bhd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        sel_logical_2kv: torch.Tensor,
        seq_len: int,
        max_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_cnt = int(sel_logical_2kv.shape[1])
        sel_phys = req_blocks.long()[sel_logical_2kv.long()]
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
        logits = torch.bmm(q_bf16, k_sel.transpose(1, 2)).float() * self.sm_scale
        if invalid_tok is not None:
            logits.masked_fill_(invalid_tok, float("-inf"))
        lse_grp = torch.logsumexp(logits, dim=-1)
        if max_out is not None:
            max_out.copy_(logits.amax(dim=-1).reshape(1, self.num_qo_heads))
        probs = torch.exp(logits - lse_grp.unsqueeze(-1)).to(torch.bfloat16)
        u_grp = torch.bmm(probs, v_sel)
        return (
            u_grp.reshape(1, self.num_qo_heads, self.head_dim).to(q_bhd.dtype),
            lse_grp.reshape(1, self.num_qo_heads),
        )

    @torch.no_grad()
    def _forward_single_request_dense_from_paged_kv(
        self,
        q_thd: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        req_blocks: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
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
        max_sel_pages: int | None = None,
        max_out_bhs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_len, h_q, dim = q_thd.shape
        device = q_thd.device
        if device.type == "cuda" and dim == 128 and self.gqa_group_size == 16:
            u_bhsd, lse_bhs = _run_triton_p16_block_sparse_prefill(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                k_tilde_bhsd=k_pages,
                v_bhsd=v_pages,
                tile_page_mask_2kv=tile_page_mask_2kv,
                q_tile_size=int(q_tile_size),
                qt_start=int(qt_start),
                q_offset=int(q_offset),
                sm_scale=self.sm_scale,
                max_sel_pages=max_sel_pages,
                req_blocks=req_blocks,
                seq_len=int(seq_len),
                max_out=max_out_bhs,
            )
            return u_bhsd[0].transpose(0, 1).contiguous(), lse_bhs[0].transpose(0, 1).contiguous()

        num_tiles = int(tile_page_mask_2kv.shape[2])
        u_out = torch.empty((q_len, h_q, dim), dtype=q_thd.dtype, device=device)
        lse_out = torch.empty((q_len, h_q), dtype=torch.float32, device=device)
        if max_out_bhs is not None:
            max_out_bhs.fill_(float("-inf"))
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
                    torch.matmul(
                        q_f[g, :, loc0:loc1, :].reshape(self.gqa_group_size * tq, dim),
                        k_cat.T,
                    ).view(self.gqa_group_size, tq, np_sel * 16)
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
                if max_out_bhs is not None:
                    max_out_bhs[0, h0:h1, loc0:loc1] = logits.amax(dim=-1)

        return u_out, lse_out

    @torch.no_grad()
    def _forward_prefill_request(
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
        core: NoPEIndexerCore = self.indexer_cores[str(layer_idx)]  # type: ignore[assignment]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        q_len = int(q_thd.shape[0])
        q_offset = seq_len - q_len
        tile_sz = int(self.config.q_tile_size)
        is_bg_v2 = self.config.bg_version == "v2"
        bg_on = self._is_bg_active(core)
        plan = compute_nope_indexer_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            enable_cmp=bg_on,
            bg_version=self.config.bg_version,
            bg_budget_ratio=self.config.bg_budget_ratio,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )

        num_pages = (seq_len + 15) // 16
        qt_start = q_offset // tile_sz
        qt_end = (q_offset + q_len + tile_sz - 1) // tile_sz
        num_tiles = max(1, qt_end - qt_start)

        q_idx_5d = q_idx_req.permute(1, 2, 0, 3).unsqueeze(0)
        hw_4d = head_w_req.permute(1, 2, 0).unsqueeze(0) if head_w_req is not None else None

        if (
            q_thd.is_cuda
            and core.config.indexer_head_dim == 128
            and (tile_sz % 16 == 0)
            and core.config.num_indexer_q_heads_per_kv in (2, 4)
        ):
            tile_page_scores, qt_start = run_triton_score_prefill_tiles_p16_quant(
                q_idx_bgrtd=q_idx_5d,
                idx_k_sub4=summary_cache.idx_k_sub4,
                head_w_bgrt=hw_4d,
                seq_len=seq_len,
                q_offset=q_offset,
                q_tile_size=tile_sz,
                req_blocks=req_blocks,
            )
        else:
            k_sub4 = self._gather_sequence_sub4_keys(summary_cache, req_blocks, seq_len)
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

        # Analytical O(1) active-token telemetry for the final query tile (`0` GPU `.item()` syncs!):
        if plan.is_dense_passthrough:
            slc_act = seq_len
            cmp_act = 0
        else:
            qt_last = qt_start + num_tiles - 1
            t_first_last = max(q_offset, qt_last * tile_sz)
            t_last_p = (seq_len - 1) // 16
            tail_p_eff = max(1, plan.tail_pages16)
            t_tail_start_last = min(t_first_last // 16, max(0, t_last_p + 1 - tail_p_eff))
            sink_p_eff = min(num_pages, plan.sink_pages16)
            anc_p_last = sink_p_eff + max(0, num_pages - max(sink_p_eff, t_tail_start_last))
            avail_cand_last = max(0, t_tail_start_last - sink_p_eff)
            k_take_last = min(avail_cand_last, plan.slc_dyn_pages16)
            sel_pages_last = anc_p_last + k_take_last
            slc_act = min(seq_len, max(0, sel_pages_last * 16 - (num_pages * 16 - seq_len)))
            cmp_act = (
                min(plan.cmp_total_blocks, t_first_last // plan.cmp_block_size)
                if (bg_on and plan.cmp_total_blocks > 0)
                else 0
            )

        need_cmp_merge = bool(
            bg_on and (not plan.is_dense_passthrough) and plan.cmp_total_blocks > 0 and (seq_len // 64) > 0
        )
        max_slc_bhs: torch.Tensor | None = (
            torch.empty((1, self.num_qo_heads, q_len), dtype=torch.float32, device=q_thd.device)
            if (need_cmp_merge and is_bg_v2)
            else None
        )

        if (
            q_thd.is_cuda
            and self.head_dim == 128
            and self.gqa_group_size == 16
            and (not plan.is_dense_passthrough)
        ):
            # Direct mask-free GPU Top-K + Anchor page index builder (`0` dense boolean masks!):
            sel_p, sel_cnt, n_rem_direct = run_triton_build_prefill_sorted_sel_pages(
                tile_page_scores=tile_page_scores,
                seq_len=seq_len,
                q_offset=q_offset,
                q_len=q_len,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                config=core.config,
                budget_cap=self.config.budget_cap,
                budget_ratio=self.config.budget_ratio,
                enable_cmp=bg_on,
                bg_version=self.config.bg_version,
                bg_budget_ratio=self.config.bg_budget_ratio,
                compute_n_rem=need_cmp_merge,
            )
            u_bhsd, lse_bhs = _run_triton_p16_block_sparse_prefill_from_sel_pages(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                k_tilde_bhsd=k_pages,
                v_bhsd=v_pages,
                sel_p_bgrm=sel_p,
                sel_cnt_bgr=sel_cnt,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_offset,
                sm_scale=self.sm_scale,
                req_blocks=req_blocks,
                seq_len=seq_len,
                max_out=max_slc_bhs,
            )
            u_slc_thd = u_bhsd[0].transpose(0, 1).contiguous()
            lse_slc_th = lse_bhs[0].transpose(0, 1).contiguous()
            tile_page_mask: torch.Tensor | None = None
        else:
            n_rem_direct = None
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
                enable_cmp=bg_on,
                bg_version=self.config.bg_version,
                bg_budget_ratio=self.config.bg_budget_ratio,
            )
            max_sel_bound = (
                None
                if plan.is_dense_passthrough
                else min(
                    num_pages,
                    max(plan.total_slc_pages16, (plan.effective_budget + 15) // 16)
                    + ((tile_sz + 15) // 16)
                    + 2,
                )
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
                max_sel_pages=max_sel_bound,
                max_out_bhs=max_slc_bhs,
            )

        if not need_cmp_merge:
            return u_slc_thd, min(seq_len, slc_act)

        if n_rem_direct is not None:
            n_rem_tile = n_rem_direct
        else:
            assert tile_page_mask is not None
            n_rem_tile = NoPEIndexerCore._compute_prefill_n_rem_from_tile_p16_mask(
                tile_page_mask_2kv=tile_page_mask,
                seq_len=seq_len,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_offset,
                q_len=q_len,
                dyadic_level_m=plan.dyadic_level_m,
                base_cmp_block_size=core.config.base_cmp_block_size,
            )

        if is_bg_v2:
            summary_cache.update_bg_v2_blk64_for_request(
                req_blocks=req_blocks,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_len=seq_len,
            )
            base_v2 = summary_cache.gather_bg_v2_blk64_for_request(
                req_blocks=req_blocks, seq_len=seq_len
            )
            pooled_v2 = pool_dyadic_pyramid_with_energy(
                base_v2, dyadic_level_m=plan.dyadic_level_m, out_dtype=torch.float32
            )
            exact_tok_cap = max(16, plan.anchor_tokens + plan.slc_dyn_tokens)
            v2_res = core.bg_v2.forward_prefill(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                u_slc_bhsd=u_slc_thd.transpose(0, 1).unsqueeze(0),
                lse_slc_bhs=lse_slc_th.transpose(0, 1).unsqueeze(0),
                max_logit_slc_bhs=max_slc_bhs,
                k_bg_bgnd=pooled_v2.k_bar,
                v_bg_bgnd=pooled_v2.v_bar,
                e_k_bg_bgn=pooled_v2.e_k,
                n_rem_tile_bgmn=n_rem_tile,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_offset,
                exact_budget_tokens=exact_tok_cap,
                bg_budget_ratio=self.config.bg_budget_ratio,
                q_token_chunk=core.config.cmp_q_token_chunk,
                out_dtype=q_thd.dtype,
                backend="auto",
            )
            return v2_res.u_fused[0].transpose(0, 1), min(seq_len, slc_act + cmp_act)

        assert core.cmp_branch is not None and core.fusion is not None
        summary_cache.update_cmp64_for_request(
            req_blocks=req_blocks,
            k_pages=k_pages,
            v_pages=v_pages,
            cmp_branch=core.cmp_branch,
            seq_len=seq_len,
        )
        k_cmp64, v_cmp64, valid_c64 = summary_cache.gather_cmp64_for_request(
            req_blocks=req_blocks, seq_len=seq_len
        )
        k_cmp, v_cmp = core.cmp_branch.pool_dyadic_pyramid(
            k_cmp64, v_cmp64, dyadic_level_m=plan.dyadic_level_m, valid_counts64=valid_c64
        )
        slc_cap_prefill = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        if (
            q_thd.is_cuda
            and self.head_dim == 128
            and self.gqa_group_size == 16
            and core.fusion.fusion_mode == "online_lse"
        ):
            u_fused_bhsd, _, _, _ = _run_triton_v3_prefill_cmp_fuse(
                q_tilde_bhsd=q_thd.transpose(0, 1).unsqueeze(0),
                gate_bhsd=gate_thd.transpose(0, 1).unsqueeze(0),
                u_slc_bhsd=u_slc_thd.transpose(0, 1).unsqueeze(0),
                lse_slc_bhs=lse_slc_th.transpose(0, 1).unsqueeze(0),
                k_cmp_bgnd=k_cmp,
                v_cmp_bgnd=v_cmp,
                n_rem_tile_bgmn=n_rem_tile,
                fusion=core.fusion,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_offset,
                slc_budget_tokens=slc_cap_prefill,
            )
            return u_fused_bhsd[0].transpose(0, 1), min(seq_len, slc_act + cmp_act)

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
            slc_budget_tokens=slc_cap_prefill,
        )
        return fusion_res.u_fused[0].transpose(0, 1), min(seq_len, slc_act + cmp_act)

    @torch.no_grad()
    def _forward_decode_request(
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
        core: NoPEIndexerCore = self.indexer_cores[str(layer_idx)]  # type: ignore[assignment]
        k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
            kv_cache, head_dim=self.head_dim
        )
        device = q_bhd.device
        is_bg_v2 = self.config.bg_version == "v2"
        bg_on = self._is_bg_active(core)
        plan = compute_nope_indexer_budget_plan(
            seq_len=seq_len,
            budget_cap=self.config.budget_cap,
            budget_ratio=self.config.budget_ratio,
            enable_cmp=bg_on,
            bg_version=self.config.bg_version,
            bg_budget_ratio=self.config.bg_budget_ratio,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )
        if bg_on:
            if is_bg_v2:
                summary_cache.update_bg_v2_blk64_for_request(
                    req_blocks=req_blocks,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    seq_len=seq_len,
                )
            elif core.cmp_branch is not None:
                summary_cache.update_cmp64_for_request(
                    req_blocks=req_blocks,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    cmp_branch=core.cmp_branch,
                    seq_len=seq_len,
                )

        # Fast fused Triton 4-bit/FP8/BF16 decode path for mixed-batch CUDA requests:
        if q_bhd.is_cuda and self.head_dim == 128 and core.config.indexer_head_dim == 128:
            bt_1 = req_blocks.unsqueeze(0)
            s_1 = torch.tensor([seq_len], dtype=torch.int32, device=device)
            u_out = torch.empty_like(q_bhd)
            k_topk_max = max(1, min((plan.effective_budget + 15) // 16, int(bt_1.shape[1])))
            sc = self._get_or_init_decode_scratch(
                1, int(bt_1.shape[1]), k_topk_max, bg_on, is_capturing=False
            )
            run_triton_cudagraph_sparse_decode_v3(
                query=q_bhd,
                gate_sig=gate_bhd,
                q_idx=q_idx_tok,
                k_idx_raw=None,
                head_w=head_w_tok,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_lens=s_1,
                block_table=bt_1,
                slot_mapping=None,
                output=u_out,
                idx_partial_sum=None,
                idx_k_sub4=summary_cache.idx_k_sub4,
                k_norm_weight=None,
                budget_cap=self.config.budget_cap,
                budget_ratio=self.config.budget_ratio,
                frac_min_budget=self.config.fractional_min_budget,
                frac_hard_cap=self.config.fractional_hard_cap,
                enable_cmp=bg_on,
                bg_version=self.config.bg_version,
                bg_budget_ratio=self.config.bg_budget_ratio,
                blk64_k_cmp=summary_cache.blk64_k_cmp if bg_on else None,
                blk64_v_cmp=summary_cache.blk64_v_cmp if bg_on else None,
                blk64_ek=summary_cache.blk64_ek if (bg_on and is_bg_v2) else None,
                blk64_tag=summary_cache.blk64_tag if bg_on else None,
                cmp_pack=self._cmp_packs.get(layer_idx) if (bg_on and not is_bg_v2) else None,
                bg_v2_config=core.bg_v2.config if (bg_on and is_bg_v2) else None,
                scratch=sc,
                is_paged=True,
            )
            pad_tail = (16 - (seq_len % 16)) % 16 if plan.tail_pages16 > 0 else 0
            act_est = min(
                seq_len,
                plan.total_slc_pages16 * 16 - pad_tail + (plan.cmp_total_blocks if bg_on else 0),
            )
            return u_out, act_est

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
            k_sub4 = self._gather_sequence_sub4_keys(summary_cache, req_blocks, seq_len)
            q_idx_5d = q_idx_tok.permute(1, 2, 0, 3).unsqueeze(0)
            hw_4d = head_w_tok.permute(1, 2, 0).unsqueeze(0) if head_w_tok is not None else None
            s_sub4 = core.indexer.score_subblocks4(q_idx_5d, k_sub4, head_w_bgrt=hw_4d, q_token_chunk=1)
            s_page = core.indexer.aggregate_subblocks4_to_pages16(s_sub4, num_pages16=num_pages)[
                0, :, 0, :
            ]
            dyn_2kv = torch.topk(s_page[:, sink_p:mid_end], k=k_dyn, dim=-1).indices + sink_p
            sel_logical_2kv = torch.cat([anc_2kv, dyn_2kv], dim=1)
        else:
            sel_logical_2kv = anc_2kv

        max_slc_bh: torch.Tensor | None = (
            torch.empty((1, self.num_qo_heads), dtype=torch.float32, device=device)
            if (bg_on and is_bg_v2)
            else None
        )
        u_slc, lse_slc = self._attend_selected_pages_decode_2kv(
            q_bhd=q_bhd,
            k_pages=k_pages,
            v_pages=v_pages,
            req_blocks=req_blocks,
            sel_logical_2kv=sel_logical_2kv,
            seq_len=seq_len,
            max_out=max_slc_bh,
        )
        pad_tail = (16 - (seq_len % 16)) % 16 if tail_p > 0 else 0
        slc_active = min(seq_len, int(sel_logical_2kv.shape[1]) * 16 - pad_tail)

        if (not bg_on) or plan.is_dense_passthrough or plan.cmp_total_blocks <= 0:
            return u_slc, slc_active

        if is_bg_v2:
            base_v2 = summary_cache.gather_bg_v2_blk64_for_request(
                req_blocks=req_blocks, seq_len=seq_len
            )
            pooled_v2 = pool_dyadic_pyramid_with_energy(
                base_v2, dyadic_level_m=plan.dyadic_level_m, out_dtype=torch.float32
            )
            n_bg_b = int(pooled_v2.k_bar.shape[2])
            if n_bg_b == 0:
                return u_slc, slc_active
            n_rem = compute_decode_n_rem_from_selected_pages(
                sel_pages16_bgk=sel_logical_2kv.unsqueeze(0).to(torch.int32),
                seq_len=seq_len,
                bg_block_size=plan.cmp_block_size,
                page_size=16,
            )[:, :, :n_bg_b]
            v2_res = core.bg_v2.forward_decode(
                q_tilde_bhd=q_bhd,
                u_slc_bhd=u_slc,
                lse_slc_bh=lse_slc,
                max_logit_slc_bh=max_slc_bh,
                k_bg_bgnd=pooled_v2.k_bar,
                v_bg_bgnd=pooled_v2.v_bar,
                e_k_bg_bgn=pooled_v2.e_k,
                n_rem_bgn=n_rem,
                exact_budget_tokens=max(16, plan.anchor_tokens + plan.slc_dyn_tokens),
                bg_budget_ratio=self.config.bg_budget_ratio,
                out_dtype=q_bhd.dtype,
                backend="auto",
            )
            cmp_active = int((n_rem[0] > 0).sum(dim=-1).float().mean().item())
            return v2_res.u_fused, min(seq_len, slc_active + cmp_active)

        assert core.cmp_branch is not None and core.fusion is not None
        k_cmp64, v_cmp64, valid_c64 = summary_cache.gather_cmp64_for_request(
            req_blocks=req_blocks, seq_len=seq_len
        )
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
        gate_sig: torch.Tensor | None,
        q_idx: torch.Tensor | None,
        k_idx_raw: torch.Tensor,
        head_w: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        layer_slot_mapping: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        """Main ``NoPE-Indexer`` per-layer entry point (FULL CUDAGraph decode + tile-max prefill)."""
        if attn_metadata is None or kv_cache is None or kv_cache.numel() == 0:
            self.telemetry.profiling_dummy_calls += 1
            output.zero_()
            return

        core: NoPEIndexerCore = self.indexer_cores[str(layer_idx)]  # type: ignore[assignment]
        summary_cache = self.get_layer_summary_cache(layer_idx, kv_cache)
        geom = self._extract_paged_batch_geometry(attn_metadata, layer_slot_mapping)
        if geom is None:
            summary_cache.update_subblock4_from_slot_mapping(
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
            self.config.budget_cap is not None or self.config.budget_ratio is not None
        )
        is_bg_v2 = self.config.bg_version == "v2"
        bg_on = self._is_bg_active(core)
        is_pure_decode_cg = (
            query.is_cuda
            and has_budget
            and int(query.shape[0]) > 0
            and int(query.shape[0]) <= int(seq_lens.shape[0])
            and (
                is_capturing
                or int(getattr(attn_metadata, "max_query_len", 0)) == 1
            )
        )
        if is_pure_decode_cg:
            assert q_idx is not None
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
                kv_cache, head_dim=self.head_dim
            )
            bsz_cg = int(query.shape[0])
            max_bt_p = int(block_table.shape[1])
            if self.config.budget_ratio is not None:
                max_b_s = int(self.config.fractional_hard_cap)
                if self.config.budget_cap is not None:
                    max_b_s = min(max_b_s, int(self.config.budget_cap))
            elif self.config.budget_cap is not None:
                max_b_s = int(self.config.budget_cap)
            else:
                max_b_s = max_bt_p * 16
            k_topk_max = max(1, min((max_b_s + 15) // 16, max_bt_p))
            scratch = self._get_or_init_decode_scratch(
                bsz_cg, max_bt_p, k_topk_max, bg_on, is_capturing=is_capturing
            )
            run_triton_cudagraph_sparse_decode_v3(
                query=query,
                gate_sig=gate_sig if gate_sig is not None else query,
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
                enable_cmp=bg_on,
                bg_version=self.config.bg_version,
                bg_budget_ratio=self.config.bg_budget_ratio,
                norm_eps=core.indexer.k_norm.eps,
                blk64_k_cmp=summary_cache.blk64_k_cmp if bg_on else None,
                blk64_v_cmp=summary_cache.blk64_v_cmp if bg_on else None,
                blk64_ek=summary_cache.blk64_ek if (bg_on and is_bg_v2) else None,
                blk64_tag=summary_cache.blk64_tag if bg_on else None,
                cmp_pack=self._cmp_packs.get(layer_idx) if (bg_on and not is_bg_v2) else None,
                bg_v2_config=core.bg_v2.config if (bg_on and is_bg_v2) else None,
                scratch=scratch,
                is_paged=True,
            )
            if not is_capturing:
                self.telemetry.sparse_forward_calls += 1
                self.telemetry.sparse_decode_calls += 1
            return

        summary_cache.update_subblock4_from_slot_mapping(
            k_idx_raw,
            slot_mapping,
            core.indexer.k_norm.weight,
            num_actual_tokens=num_actual_tokens,
            norm_eps=core.indexer.k_norm.eps,
        )

        # Keep cached `blk64_k_cmp` / `blk64_v_cmp` (+ `blk64_ek` in v2) 100% up-to-date even during
        # dense-passthrough prefill when [Experimental] BG ON is enabled:
        meta_lists: tuple[list[int], list[int]] | None = None
        k_pages: torch.Tensor | None = None
        v_pages: torch.Tensor | None = None
        if num_actual_tokens > 0 and bg_on:
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
                kv_cache, head_dim=self.head_dim
            )
            if is_bg_v2:
                # Zero-host-sync Triton updater (0 .tolist(), 0 .item(), 0 MLPs!):
                summary_cache.update_bg_v2_blk64_for_batch(
                    k_pages=k_pages,
                    v_pages=v_pages,
                    block_table=block_table,
                    seq_lens=seq_lens,
                    max_seq_len=max_seq_len,
                )
            elif core.cmp_branch is not None:
                meta_lists = self._read_step_batch_seq_metadata(
                    layer_idx, attn_metadata, query_start_loc, seq_lens, num_actual_tokens, max_seq_len
                )
                q_starts_cmp, s_lens_cmp = meta_lists
                for req_i, s_len_i in enumerate(s_lens_cmp):
                    if q_starts_cmp[req_i + 1] - q_starts_cmp[req_i] <= 0:
                        continue
                    if s_len_i >= 64:
                        num_p_i = (s_len_i + 15) // 16
                        summary_cache.update_cmp64_for_request(
                            req_blocks=block_table[req_i, :num_p_i],
                            k_pages=k_pages,
                            v_pages=v_pages,
                            cmp_branch=core.cmp_branch,
                            seq_len=s_len_i,
                        )

        if num_actual_tokens <= 0 or self.config.is_dense_passthrough_for_len(max_seq_len):
            self.telemetry.dense_passthrough_calls += 1
            attn_layer.impl.forward(
                attn_layer, query, key, value, kv_cache, attn_metadata, output=output
            )
            return

        if k_pages is None or v_pages is None:
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(
                kv_cache, head_dim=self.head_dim
            )

        assert q_idx is not None, "q_idx must be projected for sparse prefill/decode batches."

        if output.shape[0] > num_actual_tokens:
            output[num_actual_tokens:].zero_()

        if meta_lists is None:
            meta_lists = self._read_step_batch_seq_metadata(
                layer_idx, attn_metadata, query_start_loc, seq_lens, num_actual_tokens, max_seq_len
            )
        q_starts_cpu, s_lens_cpu = meta_lists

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
            g_slice = (
                gate_sig[q0:q1]
                if (gate_sig is not None and int(gate_sig.shape[0]) >= q1)
                else q_slice[:1]
            )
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
                u_req, act_kv = self._forward_decode_request(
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
                u_req, act_kv = self._forward_prefill_request(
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


# ==============================================================================
# Process-Local Plugin Registration & vLLM V1 Hooks
# ==============================================================================

_PLUGIN_REGISTERED: bool = False
_CUSTOM_OP_REGISTERED: bool = False
_ACTIVE_CONFIG: SparseServingConfig | None = None
_RUNNERS_BY_DEVICE: dict[torch.device, VLLMPagedGlobalSparseRunner] = {}
_LAYER_NAME_TO_IDX: dict[str, int] = {}


def get_active_sparse_serving_config() -> SparseServingConfig:
    global _ACTIVE_CONFIG
    if _ACTIVE_CONFIG is None:
        _ACTIVE_CONFIG = SparseServingConfig.from_env()
    return _ACTIVE_CONFIG


def _get_or_create_runner(device: torch.device) -> VLLMPagedGlobalSparseRunner:
    runner = _RUNNERS_BY_DEVICE.get(device)
    if runner is None:
        cfg = get_active_sparse_serving_config()
        runner = VLLMPagedGlobalSparseRunner(cfg, device=device)
        _RUNNERS_BY_DEVICE[device] = runner
    return runner


def get_sparse_plugin_telemetry() -> dict[str, int | float]:
    agg = GlobalSparseTelemetry()
    for runner in _RUNNERS_BY_DEVICE.values():
        t = runner.telemetry
        agg.sparse_forward_calls += t.sparse_forward_calls
        agg.sparse_prefill_calls += t.sparse_prefill_calls
        agg.sparse_decode_calls += t.sparse_decode_calls
        agg.dense_passthrough_calls += t.dense_passthrough_calls
        agg.profiling_dummy_calls += t.profiling_dummy_calls
        agg.sparse_query_tokens_processed += t.sparse_query_tokens_processed
        agg.total_active_kv_tokens += t.total_active_kv_tokens
        agg.total_candidate_kv_tokens += t.total_candidate_kv_tokens
    return agg.to_dict()


def reset_sparse_plugin_telemetry() -> None:
    for runner in _RUNNERS_BY_DEVICE.values():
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


def _install_vllm_nvfp4_vision_and_embed_compat(mg_mod: Any) -> None:
    """Ensure vLLM supports streaming BF16 vision dequantization & W4A16_NVFP4 embeddings."""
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
    """Register ``vllm::muse_global_nope_indexer_attn_with_output`` for ``torch.compile`` & CUDAGraphs."""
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
        "hidden_states": torch.Tensor,
        "output": torch.Tensor,
        "layer_name": layer_name_type,
        "kv_cache_dummy_dep": torch.Tensor | None,
        "return": None,
    }

    def _op_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        hidden_states: torch.Tensor,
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
        if attn_metadata is None or kv_cache is None or kv_cache.numel() == 0:
            runner.telemetry.profiling_dummy_calls += 1
            output.zero_()
            return
        core: NoPEIndexerCore = runner.indexer_cores[str(layer_idx)]  # type: ignore[assignment]
        geom = runner._extract_paged_batch_geometry(attn_metadata, layer_slot_mapping)
        is_dense_prefill_only = False
        n_active_tok: int | None = None
        if geom is None:
            is_dense_prefill_only = True
        else:
            num_actual_tokens, max_seq_len, _qsl, seq_lens, _bt, _sm = geom
            is_capturing = bool(query.is_cuda and torch.cuda.is_current_stream_capturing())
            has_budget = (
                runner.config.budget_cap is not None
                or runner.config.budget_ratio is not None
            )
            is_pure_decode_cg = (
                query.is_cuda
                and has_budget
                and int(query.shape[0]) > 0
                and int(query.shape[0]) <= int(seq_lens.shape[0])
                and (
                    is_capturing
                    or int(getattr(attn_metadata, "max_query_len", 0)) == 1
                )
            )
            if not is_pure_decode_cg:
                n_active_tok = max(0, int(num_actual_tokens))
                if (
                    num_actual_tokens <= 0
                    or runner.config.is_dense_passthrough_for_len(max_seq_len)
                ):
                    is_dense_prefill_only = True

        h_proj = (
            hidden_states[:n_active_tok]
            if (n_active_tok is not None and n_active_tok < int(hidden_states.shape[0]))
            else hidden_states
        )
        if is_dense_prefill_only:
            # Skip redundant q_idx, q_norm, and head_w projections during <= budget dense prefill!
            k_idx_tok = core.indexer.project_raw_keys_tokens(h_proj)
            q_idx_tok = None
            hw_tok = None
        else:
            # Single-GEMM `[W_q; W_head; W_k]` (`[772, 6656]`) + fused Triton `q_norm + softplus`:
            q_idx_tok, k_idx_tok, hw_tok = core.indexer.project_qkh_fused_tokens(h_proj)

        runner.forward_global_layer(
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

    _op_impl.__annotations__ = dict(op_annotations)
    wrapped_op = _op_impl
    if maybe_transfer_dec is not None:
        wrapped_op = maybe_transfer_dec(wrapped_op)
        wrapped_op.__annotations__ = dict(op_annotations)
    if eager_break_dec is not None:
        wrapped_op = eager_break_dec(wrapped_op)
        wrapped_op.__annotations__ = dict(op_annotations)

    def _op_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_sig: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        layer_name: Any,
        kv_cache_dummy_dep: torch.Tensor | None = None,
    ) -> None:
        del query, key, value, gate_sig, hidden_states, output, layer_name, kv_cache_dummy_dep
        return None

    _op_fake.__annotations__ = dict(op_annotations)
    direct_register_custom_op(
        op_name=_CUSTOM_OP_NAME,
        op_func=wrapped_op,
        mutates_args=["output"],
        fake_impl=_op_fake,
    )

    if hasattr(CompilationConfig, "_attention_ops"):
        if _CUSTOM_OP_QUALNAME not in CompilationConfig._attention_ops:
            CompilationConfig._attention_ops = [
                *CompilationConfig._attention_ops,
                _CUSTOM_OP_QUALNAME,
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

    def _patched_forward(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        is_sliding = (
            getattr(self.attn, "per_layer_sliding_window", None) is not None
            or bool(getattr(self, "use_rope", False))
        )
        if is_sliding or int(self.layer_idx) not in GLOBAL_NOPE_LAYER_SET:
            return orig_forward(self, positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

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
        active_cfg = get_active_sparse_serving_config()
        need_pre_gate_sig = bool(
            active_cfg.background_summary and active_cfg.bg_version == "v1"
        )
        num_tokens = q.shape[0]
        q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
        k_3d = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v_3d = v.view(num_tokens, self.num_kv_heads, self.head_dim)

        gate_raw: torch.Tensor | None = None
        gate_sig: torch.Tensor | None = None
        if has_gate:
            gate_raw, _ = self.output_gate_proj(hidden_states)
            if need_pre_gate_sig:
                gate_sig = torch.sigmoid(gate_raw)
                gate_3d = gate_sig.view(num_tokens, self.num_heads, self.head_dim)
            else:
                # Defer sigmoid(gate_raw) * attn_output until after custom op so Inductor fuses
                # sigmoid + mul in registers without materializing a 64 MiB gate_sig tensor!
                gate_3d = q_3d[:1]
        elif need_pre_gate_sig:
            gate_3d = torch.ones_like(q_3d)
        else:
            gate_3d = q_3d[:1]

        out_3d = torch.empty_like(q_3d)

        attn_obj = self.attn
        need_kv_update = (
            not attn_obj.attn_backend.forward_includes_kv_cache_update
            and getattr(attn_obj, "kv_sharing_target_layer_name", None) is None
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

        torch.ops.vllm.muse_global_nope_indexer_attn_with_output(
            q_3d,
            k_3d,
            v_3d,
            gate_3d,
            hidden_states,
            out_3d,
            encoded,
            kv_dep,
        )

        attn_output = out_3d.view(num_tokens, self.q_size)
        if has_gate:
            if gate_sig is not None:
                attn_output = gate_sig * attn_output
            else:
                assert gate_raw is not None
                attn_output = torch.sigmoid(gate_raw) * attn_output
        output, _ = self.o_proj(attn_output)
        return output

    attn_cls.forward = _patched_forward
    attn_cls._muse_sparse_orig_forward = orig_forward
    attn_cls._muse_sparse_patched = True


def _install_kv_cache_zero_init_hook() -> None:
    """Zero freshly committed vLLM KV cache buffers once at startup."""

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

    import vllm.model_executor.models.muse_glimmer as mg_mod

    _install_vllm_nvfp4_vision_and_embed_compat(mg_mod)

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
    weights_display = (
        str(_ACTIVE_CONFIG.weights_path)
        if _ACTIVE_CONFIG.weights_path.is_file()
        or _ACTIVE_CONFIG.weights_path != DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
        else f"hf://{DEFAULT_NOPE_INDEXER_HF_REPO_ID} (auto)"
    )
    logger.warning(
        "[muse_sparse] Registered Global NoPE NoPE-Indexer plugin (13 layers=%s, "
        "mode=%s, budget=%s, background_summary=%s, index_cache=%s, weights=%s).",
        list(GLOBAL_NOPE_LAYER_INDICES),
        _ACTIVE_CONFIG.mode,
        _ACTIVE_CONFIG.budget_label,
        _ACTIVE_CONFIG.background_summary,
        _ACTIVE_CONFIG.index_cache_mode,
        weights_display,
    )
    return True
