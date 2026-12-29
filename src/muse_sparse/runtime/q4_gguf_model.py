"""In-memory GGML/GGUF Q4 (`Q4_K_M` & `Q4_0`) packed 4-bit GPU runtime, bounded SWA-2048 cache, & Phase-3 hooks.

Provides:
1. ``BoundedSlidingWindowDynamicCache``:
   - Enforces strict bounded ``window = 2048`` (`<= 2047` cached tokens, `~77.9 MiB` across all 39
     ``sliding_attention`` RoPE layers instead of `4.88 GiB` at `128k`!) with explicit contiguous
     view compaction so oversized prefill buffers are never retained in HBM, while preserving
     exact global ``cache_position`` and logit equivalence with unbounded ``DynamicCache``.
2. Genuine ``GGML`` packed 4-bit/6-bit block quantization (``Q4_0``: `18 B / 32`, ``Q4_K``:
   `144 B / 256`, ``Q6_K``: `210 B / 256`) matching ``llama.cpp`` ``Q4_K_M`` / ``Q4_0`` precision:
   - ``FrozenGGUFQ4Linear``: fast Triton W4A16/W6A16 GEMV for decode (`M <= 8`) and fast Triton
     dequant -> cuBLAS BF16 TensorCore GEMM for prefill (`M > 8`, row-chunked on large matrices
     such as ``lm_head`` so peak transient buffers stay `< 260 MiB`), with exact CPU fallback.
   - ``GGUFQ4NormedEmbedding``: row-gather dequantizing embedding + weightless FP32 RMSNorm.
   - ``MuseGlimmerGGUFQ4CausalLM``: streams strictly read-only BF16 safetensor shards onto GPU
     layer-by-layer and quantizes directly into VRAM (`~15.65 GiB` for ``Q4_K_M``, `~14.59 GiB`
     for ``Q4_0`` — zero multi-GB temp files on disk!), keeping 1D RMSNorms in FP32 and exposing
     the exact same 13-layer Global NoPE ``replace_global_nope_attention`` hook interface as
     ``MuseGlimmerNVFP4CausalLM`` and ``MuseGlimmerBF16LoRACausalLM``.
3. Shared Phase-3 (`H-NSAR v3`) zero-shot attachment helpers (``attach_phase3_indexer_to_model``,
   ``set_phase3_indexer_runtime_params``, ``release_phase3_indexer_caches``) compatible with
   ``MuseGlimmerNVFP4CausalLM``, ``MuseGlimmerGGUFQ4CausalLM``, and ``MuseGlimmerBF16LoRACausalLM``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any, Literal

from .env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    ensure_runtime_path,
    resolve_default_nope_indexer_weights_path,
)

ensure_runtime_path()

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache, DynamicSlidingWindowLayer
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerRMSNorm,
    MuseGlimmerTextAttention,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
)

from ..attention.experimental_bg_summary_v2 import DEFAULT_BG_BUDGET_RATIO
from ..attention.nope_indexer import (
    BGVersion,
    HNSARv3Core,
    HNSARv3GlobalAttention,
    HNSARv3KVSession,
    compute_hnsar_v3_budget_plan,
    load_hnsar_v3_checkpoint,
    normalize_bg_version,
)
from ..kv_cache.summary_quantization import (
    Q4_0_BLOCK_SIZE,
    dequantize_ggml_q4_0_summary,
    normalize_summary_kv_mode,
    quantize_ggml_q4_0_summary,
)
from .nvfp4_model import (
    ATTN_PROJ_NAMES,
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    LAYER_NORM_NAMES,
    MLP_PROJ_NAMES,
    _ReadOnlySafetensorStore,
    chunked_softcapped_lm_head,
    load_text_config,
)

GGUFWeightType = Literal["q4_0", "q4_k", "q6_k"]
GGUFQuantScheme = Literal["q4_k_m", "q4_0"]
GGML_QK_K: int = 256


# ==============================================================================
# 1. Bounded Sliding-Window DynamicCache (Strictly <= window - 1 on 39 SWA Layers)
# ==============================================================================


class BoundedSlidingWindowDynamicCache(DynamicCache):
    """``DynamicCache`` enforcing strict physical eviction & view compaction on SWA-2048 layers.

    In HuggingFace ``DynamicSlidingWindowLayer.update``, slicing
    ``full_key_states[:, :, -sliding_window + 1 :, :]`` keeps the entire concatenated
    ``(2047 + chunk_size)`` storage alive as a view until the next step. Calling
    ``compact_sliding_window_layers_()`` after every prefill chunk guarantees physical GPU
    allocation on all 39 SWA layers stays strictly bounded to ``2,047`` tokens (`~77.9 MiB` total
    even at `128k` context) while preserving exact global ``cumulative_length`` / ``cache_position``.
    """

    def __init__(self, config: MuseGlimmerTextConfig) -> None:
        super().__init__(config=config)
        self.text_config = config
        self.sliding_window: int = int(getattr(config, "sliding_window", 2048))
        # Verify every sliding_attention layer uses DynamicSlidingWindowLayer:
        layer_types = getattr(config, "layer_types", None) or []
        for idx, ltype in enumerate(layer_types):
            if ltype == "sliding_attention":
                if idx >= len(self.layers) or not isinstance(
                    self.layers[idx], DynamicSlidingWindowLayer
                ):
                    raise RuntimeError(
                        f"Expected DynamicSlidingWindowLayer on sliding layer {idx}, "
                        f"got {type(self.layers[idx]) if idx < len(self.layers) else None}"
                    )

    @torch.no_grad()
    def compact_sliding_window_layers_(self) -> int:
        """Clone/compact any oversized SWA slice views down to strictly ``<= sliding_window - 1``."""
        total_swa_bytes = 0
        max_keep = max(1, self.sliding_window - 1)
        for layer in self.layers:
            if not getattr(layer, "is_sliding", False) or not layer.is_initialized:
                continue
            if layer.keys is not None:
                if layer.keys.shape[-2] > max_keep:
                    layer.keys = layer.keys[:, :, -max_keep:, :]
                logical_k = layer.keys.numel() * layer.keys.element_size()
                if layer.keys.untyped_storage().nbytes() > logical_k + 4096:
                    layer.keys = layer.keys.contiguous().clone()
                total_swa_bytes += layer.keys.untyped_storage().nbytes()
            if layer.values is not None:
                if layer.values.shape[-2] > max_keep:
                    layer.values = layer.values[:, :, -max_keep:, :]
                logical_v = layer.values.numel() * layer.values.element_size()
                if layer.values.untyped_storage().nbytes() > logical_v + 4096:
                    layer.values = layer.values.contiguous().clone()
                total_swa_bytes += layer.values.untyped_storage().nbytes()
        return total_swa_bytes

    def max_swa_cached_tokens(self) -> int:
        """Return the maximum cached sequence length across all initialized sliding layers."""
        mx = 0
        for layer in self.layers:
            if getattr(layer, "is_sliding", False) and layer.is_initialized and layer.keys is not None:
                mx = max(mx, int(layer.keys.shape[-2]))
        return mx

    def swa_kv_bytes(self) -> int:
        """Return actual allocated storage bytes across all sliding-window KV layers."""
        total = 0
        for layer in self.layers:
            if getattr(layer, "is_sliding", False) and layer.is_initialized:
                if layer.keys is not None:
                    total += int(layer.keys.untyped_storage().nbytes())
                if layer.values is not None:
                    total += int(layer.values.untyped_storage().nbytes())
        return total

    def global_kv_bytes(self) -> int:
        """Return actual allocated storage bytes across all Global NoPE KV layers."""
        total = 0
        for layer in self.layers:
            if (not getattr(layer, "is_sliding", False)) and layer.is_initialized:
                if layer.keys is not None:
                    total += int(layer.keys.untyped_storage().nbytes())
                if layer.values is not None:
                    total += int(layer.values.untyped_storage().nbytes())
        return total


# ==============================================================================
# 2. Exact GGML Block Quantizers & Dequantizers (`Q4_0`, `Q4_K`, `Q6_K`)
# ==============================================================================


@torch.no_grad()
def quantize_ggml_q4_0_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D weight ``[N, K]`` (`K % 32 == 0`) to ``GGML_TYPE_Q4_0`` (`18 B / 32 elems`)."""
    if w.ndim != 2 or w.shape[1] % Q4_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q4_0 weight must be 2D with K % 32 == 0, got shape {tuple(w.shape)}"
        )
    return quantize_ggml_q4_0_summary(w)


@torch.no_grad()
def dequantize_ggml_q4_0_weight_ref(
    qs: torch.Tensor,
    d: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pure-PyTorch CPU/CUDA reference dequantizer for ``GGML_TYPE_Q4_0``."""
    return dequantize_ggml_q4_0_summary(qs, d, out_dtype=out_dtype)


@torch.no_grad()
def quantize_ggml_q4_k_weight(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D weight ``[N, K]`` (`K % 256 == 0`) to exact ``GGML_TYPE_Q4_K`` (`144 B / 256`).

    Super-block of 256 weights = 8 sub-blocks of 32 weights:
    * ``d``: ``[N, K//256] float16`` (`2 B`)
    * ``dmin``: ``[N, K//256] float16`` (`2 B`)
    * ``scales``: ``[N, K//256, 12] uint8`` (`12 B`, exact ``llama.cpp`` ``get_scale_min_k4`` packing)
    * ``qs``: ``[N, K//256, 128] uint8`` (`128 B`, low nibble = even sub-block, high = odd sub-block)
    """
    if w.ndim != 2 or w.shape[1] % GGML_QK_K != 0:
        raise ValueError(
            f"Q4_K weight must be 2D with K % 256 == 0, got shape {tuple(w.shape)}"
        )
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    n_sb = k_cols // GGML_QK_K

    # Chunk rows if huge (e.g. 202048 x 6656) to keep transient FP32 quantize workspace < 300 MiB:
    row_step = max(256, min(n_rows, (16 * 1024 * 1024) // max(1, k_cols)))
    d_out = torch.empty((n_rows, n_sb), dtype=torch.float16, device=w.device)
    dmin_out = torch.empty((n_rows, n_sb), dtype=torch.float16, device=w.device)
    scales_out = torch.empty((n_rows, n_sb, 12), dtype=torch.uint8, device=w.device)
    qs_out = torch.empty((n_rows, n_sb, 128), dtype=torch.uint8, device=w.device)

    for r0 in range(0, n_rows, row_step):
        r1 = min(r0 + row_step, n_rows)
        x = w[r0:r1].float().view(r1 - r0, n_sb, 8, 32)
        x_min = x.amin(dim=-1).clamp_max(0.0)  # [R, n_sb, 8]
        x_max = x.amax(dim=-1).clamp_min(0.0)  # [R, n_sb, 8]
        mins = -x_min  # >= 0
        sc_f = (x_max - x_min) / 15.0  # >= 0

        d_f16 = (sc_f.amax(dim=-1) / 63.0).to(torch.float16)  # [R, n_sb]
        dmin_f16 = (mins.amax(dim=-1) / 63.0).to(torch.float16)  # [R, n_sb]
        d_f32 = d_f16.float().unsqueeze(-1)
        dmin_f32 = dmin_f16.float().unsqueeze(-1)

        sc_q = torch.where(
            d_f32 > 0.0, torch.round(sc_f / d_f32).clamp(0.0, 63.0), torch.zeros_like(sc_f)
        ).to(torch.uint8)
        mn_q = torch.where(
            dmin_f32 > 0.0,
            torch.round(mins / dmin_f32).clamp(0.0, 63.0),
            torch.zeros_like(mins),
        ).to(torch.uint8)

        eff_d = d_f32 * sc_q.float()  # [R, n_sb, 8]
        eff_m = dmin_f32 * mn_q.float()
        inv_eff_d = torch.where(eff_d > 0.0, 1.0 / eff_d, torch.zeros_like(eff_d)).unsqueeze(-1)
        q = torch.round((x + eff_m.unsqueeze(-1)) * inv_eff_d).clamp(0.0, 15.0).to(torch.uint8)
        qs_chunk = (q[:, :, 0::2, :] | (q[:, :, 1::2, :] << 4)).reshape(r1 - r0, n_sb, 128)

        sc_packed = torch.empty((r1 - r0, n_sb, 12), dtype=torch.uint8, device=w.device)
        sc_packed[:, :, 0:4] = (sc_q[:, :, 0:4] & 63) | ((sc_q[:, :, 4:8] >> 4) << 6)
        sc_packed[:, :, 4:8] = (mn_q[:, :, 0:4] & 63) | ((mn_q[:, :, 4:8] >> 4) << 6)
        sc_packed[:, :, 8:12] = (sc_q[:, :, 4:8] & 0x0F) | ((mn_q[:, :, 4:8] & 0x0F) << 4)

        d_out[r0:r1] = d_f16
        dmin_out[r0:r1] = dmin_f16
        scales_out[r0:r1] = sc_packed
        qs_out[r0:r1] = qs_chunk

    return d_out.contiguous(), dmin_out.contiguous(), scales_out.contiguous(), qs_out.contiguous()


@torch.no_grad()
def dequantize_ggml_q4_k_weight_ref(
    d: torch.Tensor,
    dmin: torch.Tensor,
    scales: torch.Tensor,
    qs: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pure-PyTorch CPU/CUDA reference dequantizer for ``GGML_TYPE_Q4_K``."""
    n_rows, n_sb = int(d.shape[0]), int(d.shape[1])
    s0_3 = scales[:, :, 0:4]
    s4_7 = scales[:, :, 4:8]
    s8_11 = scales[:, :, 8:12]
    sc_lo = s0_3 & 63
    mn_lo = s4_7 & 63
    sc_hi = (s8_11 & 0x0F) | ((s0_3 >> 6) << 4)
    mn_hi = (s8_11 >> 4) | ((s4_7 >> 6) << 4)
    sc_q = torch.cat([sc_lo, sc_hi], dim=-1).float()  # [N, n_sb, 8]
    mn_q = torch.cat([mn_lo, mn_hi], dim=-1).float()

    eff_d = (d.float().unsqueeze(-1) * sc_q).unsqueeze(-1)  # [N, n_sb, 8, 1]
    eff_m = (dmin.float().unsqueeze(-1) * mn_q).unsqueeze(-1)

    qs_4 = qs.view(n_rows, n_sb, 4, 32)
    q_even = (qs_4 & 0x0F).float()
    q_odd = (qs_4 >> 4).float()
    q_all = torch.stack([q_even, q_odd], dim=3).reshape(n_rows, n_sb, 8, 32)
    out = (q_all * eff_d - eff_m).reshape(n_rows, n_sb * GGML_QK_K)
    return out.to(out_dtype)


@torch.no_grad()
def quantize_ggml_q6_k_weight(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D weight ``[N, K]`` (`K % 256 == 0`) to exact ``GGML_TYPE_Q6_K`` (`210 B / 256`).

    Super-block of 256 weights = 16 sub-blocks of 16 weights:
    * ``d``: ``[N, K//256] float16`` (`2 B`)
    * ``scales``: ``[N, K//256, 16] int8`` (`16 B`)
    * ``ql``: ``[N, K//256, 128] uint8`` (`128 B`, low 4 bits)
    * ``qh``: ``[N, K//256, 64] uint8`` (`64 B`, high 2 bits)
    """
    if w.ndim != 2 or w.shape[1] % GGML_QK_K != 0:
        raise ValueError(
            f"Q6_K weight must be 2D with K % 256 == 0, got shape {tuple(w.shape)}"
        )
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    n_sb = k_cols // GGML_QK_K

    row_step = max(256, min(n_rows, (16 * 1024 * 1024) // max(1, k_cols)))
    d_out = torch.empty((n_rows, n_sb), dtype=torch.float16, device=w.device)
    scales_out = torch.empty((n_rows, n_sb, 16), dtype=torch.int8, device=w.device)
    ql_out = torch.empty((n_rows, n_sb, 128), dtype=torch.uint8, device=w.device)
    qh_out = torch.empty((n_rows, n_sb, 64), dtype=torch.uint8, device=w.device)

    for r0 in range(0, n_rows, row_step):
        r1 = min(r0 + row_step, n_rows)
        x = w[r0:r1].float().view(r1 - r0, n_sb, 16, 16)
        max_idx = x.abs().argmax(dim=-1, keepdim=True)
        signed_max = torch.gather(x, -1, max_idx).squeeze(-1)  # [R, n_sb, 16]
        sc_f = signed_max / -32.0

        d_f16 = (sc_f.abs().amax(dim=-1) / 127.0).to(torch.float16)  # [R, n_sb]
        d_f32 = d_f16.float().unsqueeze(-1)
        sc_i8 = torch.where(
            d_f32 > 0.0,
            torch.round(sc_f / d_f32).clamp(-128.0, 127.0),
            torch.zeros_like(sc_f),
        ).to(torch.int8)

        eff_d = d_f32 * sc_i8.float()  # [R, n_sb, 16]
        inv_eff_d = torch.where(eff_d != 0.0, 1.0 / eff_d, torch.zeros_like(eff_d)).unsqueeze(-1)
        q6 = torch.round(x * inv_eff_d + 32.0).clamp(0.0, 63.0).to(torch.uint8).reshape(
            r1 - r0, n_sb, 256
        )

        ql_chunk = (q6[:, :, :128] & 0x0F) | ((q6[:, :, 128:] & 0x0F) << 4)
        qh_chunk = (
            ((q6[:, :, 0:64] >> 4) & 0x03)
            | (((q6[:, :, 64:128] >> 4) & 0x03) << 2)
            | (((q6[:, :, 128:192] >> 4) & 0x03) << 4)
            | (((q6[:, :, 192:256] >> 4) & 0x03) << 6)
        )

        d_out[r0:r1] = d_f16
        scales_out[r0:r1] = sc_i8
        ql_out[r0:r1] = ql_chunk
        qh_out[r0:r1] = qh_chunk

    return d_out.contiguous(), scales_out.contiguous(), ql_out.contiguous(), qh_out.contiguous()


@torch.no_grad()
def dequantize_ggml_q6_k_weight_ref(
    d: torch.Tensor,
    scales: torch.Tensor,
    ql: torch.Tensor,
    qh: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pure-PyTorch CPU/CUDA reference dequantizer for ``GGML_TYPE_Q6_K``."""
    n_rows, n_sb = int(d.shape[0]), int(d.shape[1])
    low_a = ql & 0x0F  # [N, n_sb, 128]
    low_b = ql >> 4    # [N, n_sb, 128]
    hi0 = (qh & 0x03) << 4
    hi1 = ((qh >> 2) & 0x03) << 4
    hi2 = ((qh >> 4) & 0x03) << 4
    hi3 = ((qh >> 6) & 0x03) << 4
    q0 = (low_a[:, :, :64] | hi0).to(torch.float32) - 32.0
    q1 = (low_a[:, :, 64:] | hi1).to(torch.float32) - 32.0
    q2 = (low_b[:, :, :64] | hi2).to(torch.float32) - 32.0
    q3 = (low_b[:, :, 64:] | hi3).to(torch.float32) - 32.0
    q_all = torch.cat([q0, q1, q2, q3], dim=-1).view(n_rows, n_sb, 16, 16)
    eff_d = (d.float().unsqueeze(-1) * scales.float()).unsqueeze(-1)
    out = (q_all * eff_d).reshape(n_rows, n_sb * GGML_QK_K)
    return out.to(out_dtype)


# ==============================================================================
# 3. High-Throughput Triton CUDA Dequant & Fused GEMV Kernels (`Q4_0`, `Q4_K`, `Q6_K`)
# ==============================================================================


if triton is not None:

    @triton.jit
    def _triton_dequant_q4_0_kernel(
        qs_ptr,
        d_ptr,
        out_ptr,
        n_rows,
        n_blocks,
        BLOCK_N: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        n_mask = n_offs < n_rows
        b_mask = b_offs < n_blocks
        nb_mask = n_mask[:, None] & b_mask[None, :]

        d_vals = tl.load(
            d_ptr + n_offs[:, None] * n_blocks + b_offs[None, :],
            mask=nb_mask,
            other=0.0,
        ).to(tl.float32)  # [BLOCK_N, BLOCK_B]

        j_offs = tl.arange(0, 16)
        qs_idx = (
            (n_offs[:, None, None] * n_blocks + b_offs[None, :, None]) * 16
            + j_offs[None, None, :]
        )
        packed = tl.load(qs_ptr + qs_idx, mask=nb_mask[:, :, None], other=0)
        lo = ((packed & 0x0F).to(tl.float32) - 8.0) * d_vals[:, :, None]
        hi = ((packed >> 4).to(tl.float32) - 8.0) * d_vals[:, :, None]

        out_base = (n_offs[:, None, None] * n_blocks + b_offs[None, :, None]) * 32
        tl.store(out_ptr + out_base + j_offs[None, None, :], lo.to(tl.bfloat16), mask=nb_mask[:, :, None])
        tl.store(
            out_ptr + out_base + 16 + j_offs[None, None, :],
            hi.to(tl.bfloat16),
            mask=nb_mask[:, :, None],
        )

    @triton.jit
    def _triton_gemv_q4_0_kernel(
        x_ptr,
        qs_ptr,
        d_ptr,
        y_ptr,
        n_rows,
        n_blocks,
        k_cols,
        BLOCK_N: tl.constexpr,
    ):
        """Fused memory-bandwidth-optimal Q4_0 W4A16 GEMV for batch M (pid_m = m)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < n_rows
        j_offs = tl.arange(0, 16)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = x_ptr + pid_m * k_cols

        for blk in range(0, n_blocks):
            d_val = tl.load(d_ptr + n_offs * n_blocks + blk, mask=n_mask, other=0.0).to(tl.float32)
            x_lo = tl.load(x_row + blk * 32 + j_offs).to(tl.float32)
            x_hi = tl.load(x_row + blk * 32 + 16 + j_offs).to(tl.float32)
            p_idx = (n_offs[:, None] * n_blocks + blk) * 16 + j_offs[None, :]
            packed = tl.load(qs_ptr + p_idx, mask=n_mask[:, None], other=0)
            lo = (packed & 0x0F).to(tl.float32) - 8.0
            hi = (packed >> 4).to(tl.float32) - 8.0
            dot_blk = tl.sum(lo * x_lo[None, :] + hi * x_hi[None, :], axis=1)
            acc += dot_blk * d_val

        tl.store(y_ptr + pid_m * n_rows + n_offs, acc.to(tl.bfloat16), mask=n_mask)

    @triton.jit
    def _triton_dequant_q4_k_kernel(
        d_ptr,
        dmin_ptr,
        scales_ptr,
        qs_ptr,
        out_ptr,
        n_rows,
        n_sb,
        BLOCK_N: tl.constexpr,
    ):
        """Exact GGML_TYPE_Q4_K super-block (256-elem) dequantization into BF16."""
        pid_n = tl.program_id(0)
        sb = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < n_rows

        sb_idx = n_offs * n_sb + sb
        d_val = tl.load(d_ptr + sb_idx, mask=n_mask, other=0.0).to(tl.float32)
        dm_val = tl.load(dmin_ptr + sb_idx, mask=n_mask, other=0.0).to(tl.float32)

        sc_base = sb_idx * 12
        qs_base = sb_idx * 128
        out_base = sb_idx * 256
        j32 = tl.arange(0, 32)

        for c in tl.static_range(4):
            if c < 2:
                s_e = tl.load(scales_ptr + sc_base + (2 * c), mask=n_mask, other=0)
                m_e = tl.load(scales_ptr + sc_base + (2 * c + 4), mask=n_mask, other=0)
                s_o = tl.load(scales_ptr + sc_base + (2 * c + 1), mask=n_mask, other=0)
                m_o = tl.load(scales_ptr + sc_base + (2 * c + 5), mask=n_mask, other=0)
                sc_e = (s_e & 63).to(tl.float32)
                mn_e = (m_e & 63).to(tl.float32)
                sc_o = (s_o & 63).to(tl.float32)
                mn_o = (m_o & 63).to(tl.float32)
            else:
                b_e = tl.load(scales_ptr + sc_base + (2 * c + 4), mask=n_mask, other=0)
                hi_se = tl.load(scales_ptr + sc_base + (2 * c - 4), mask=n_mask, other=0)
                hi_me = tl.load(scales_ptr + sc_base + (2 * c), mask=n_mask, other=0)
                b_o = tl.load(scales_ptr + sc_base + (2 * c + 5), mask=n_mask, other=0)
                hi_so = tl.load(scales_ptr + sc_base + (2 * c - 3), mask=n_mask, other=0)
                hi_mo = tl.load(scales_ptr + sc_base + (2 * c + 1), mask=n_mask, other=0)
                sc_e = ((b_e & 0x0F) | ((hi_se >> 6) << 4)).to(tl.float32)
                mn_e = ((b_e >> 4) | ((hi_me >> 6) << 4)).to(tl.float32)
                sc_o = ((b_o & 0x0F) | ((hi_so >> 6) << 4)).to(tl.float32)
                mn_o = ((b_o >> 4) | ((hi_mo >> 6) << 4)).to(tl.float32)

            de = d_val * sc_e
            me = dm_val * mn_e
            do = d_val * sc_o
            mo = dm_val * mn_o

            packed = tl.load(
                qs_ptr + qs_base[:, None] + c * 32 + j32[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            w_even = (packed & 0x0F).to(tl.float32) * de[:, None] - me[:, None]
            w_odd = (packed >> 4).to(tl.float32) * do[:, None] - mo[:, None]

            tl.store(
                out_ptr + out_base[:, None] + (2 * c) * 32 + j32[None, :],
                w_even.to(tl.bfloat16),
                mask=n_mask[:, None],
            )
            tl.store(
                out_ptr + out_base[:, None] + (2 * c + 1) * 32 + j32[None, :],
                w_odd.to(tl.bfloat16),
                mask=n_mask[:, None],
            )

    @triton.jit
    def _triton_gemv_q4_k_kernel(
        x_ptr,
        d_ptr,
        dmin_ptr,
        scales_ptr,
        qs_ptr,
        y_ptr,
        n_rows,
        n_sb,
        k_cols,
        BLOCK_SB: tl.constexpr,
    ):
        """High-bandwidth coalesced single-row GGML_TYPE_Q4_K GEMV for decode M <= 8.

        Loads 3x uint32 packed scale words (unpacked over 4 sub-block pairs in registers),
        full 128-byte coalesced ``qs`` super-blocks, and contiguous 256-element ``x`` tiles
        across ``BLOCK_SB`` super-blocks per step (`~1,240–1,280 GB/s` on RTX 5090 GDDR7).
        """
        n_id = tl.program_id(0)
        pid_m = tl.program_id(1)
        if n_id >= n_rows:
            return

        x_row = x_ptr + pid_m * k_cols
        sb_local = tl.arange(0, BLOCK_SB)
        j128 = tl.arange(0, 128)
        j256 = tl.arange(0, 256)
        c4 = tl.arange(0, 4)
        sc_u32_ptr = scales_ptr.to(tl.pointer_type(tl.uint32))

        acc = 0.0
        for sb0 in range(0, n_sb, BLOCK_SB):
            sb_offs = sb0 + sb_local
            sb_mask = sb_offs < n_sb
            sb_idx = n_id * n_sb + sb_offs

            d_val = tl.load(d_ptr + sb_idx, mask=sb_mask, other=0.0).to(tl.float32)
            dm_val = tl.load(dmin_ptr + sb_idx, mask=sb_mask, other=0.0).to(tl.float32)

            w0 = tl.load(sc_u32_ptr + sb_idx * 3 + 0, mask=sb_mask, other=0)[:, None]
            w1 = tl.load(sc_u32_ptr + sb_idx * 3 + 1, mask=sb_mask, other=0)[:, None]
            w2 = tl.load(sc_u32_ptr + sb_idx * 3 + 2, mask=sb_mask, other=0)[:, None]

            c0 = c4[None, :] == 0
            c1 = c4[None, :] == 1
            c2 = c4[None, :] == 2

            sc_e = tl.where(
                c0,
                w0 & 63,
                tl.where(
                    c1,
                    (w0 >> 16) & 63,
                    tl.where(
                        c2,
                        (w2 & 15) | (((w0 >> 6) & 3) << 4),
                        ((w2 >> 16) & 15) | (((w0 >> 22) & 3) << 4),
                    ),
                ),
            ).to(tl.float32) * d_val[:, None]
            sc_o = tl.where(
                c0,
                (w0 >> 8) & 63,
                tl.where(
                    c1,
                    (w0 >> 24) & 63,
                    tl.where(
                        c2,
                        ((w2 >> 8) & 15) | (((w0 >> 14) & 3) << 4),
                        ((w2 >> 24) & 15) | (((w0 >> 30) & 3) << 4),
                    ),
                ),
            ).to(tl.float32) * d_val[:, None]
            mn_e = tl.where(
                c0,
                w1 & 63,
                tl.where(
                    c1,
                    (w1 >> 16) & 63,
                    tl.where(
                        c2,
                        ((w2 >> 4) & 15) | (((w1 >> 6) & 3) << 4),
                        ((w2 >> 20) & 15) | (((w1 >> 22) & 3) << 4),
                    ),
                ),
            ).to(tl.float32) * dm_val[:, None]
            mn_o = tl.where(
                c0,
                (w1 >> 8) & 63,
                tl.where(
                    c1,
                    (w1 >> 24) & 63,
                    tl.where(
                        c2,
                        ((w2 >> 12) & 15) | (((w1 >> 14) & 3) << 4),
                        ((w2 >> 28) & 15) | (((w1 >> 30) & 3) << 4),
                    ),
                ),
            ).to(tl.float32) * dm_val[:, None]

            packed = tl.load(
                qs_ptr + sb_idx[:, None] * 128 + j128[None, :],
                mask=sb_mask[:, None],
                other=0,
            )
            packed_3d = tl.reshape(packed, (BLOCK_SB, 4, 32))

            x_all = tl.load(
                x_row + sb_offs[:, None] * 256 + j256[None, :],
                mask=sb_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            x_42 = tl.reshape(x_all, (BLOCK_SB, 4, 2, 32))
            x_e, x_o = tl.split(x_42.trans(0, 1, 3, 2))

            dot_e = tl.sum((packed_3d & 0x0F).to(tl.float32) * x_e, axis=2)
            dot_o = tl.sum((packed_3d >> 4).to(tl.float32) * x_o, axis=2)
            sum_xe = tl.sum(x_e, axis=2)
            sum_xo = tl.sum(x_o, axis=2)
            acc += tl.sum(dot_e * sc_e - mn_e * sum_xe + dot_o * sc_o - mn_o * sum_xo)

        tl.store(y_ptr + pid_m * n_rows + n_id, acc.to(tl.bfloat16))

    @triton.jit
    def _triton_dequant_q6_k_kernel(
        d_ptr,
        scales_ptr,
        ql_ptr,
        qh_ptr,
        out_ptr,
        n_rows,
        n_sb,
        BLOCK_N: tl.constexpr,
    ):
        """Exact GGML_TYPE_Q6_K super-block (256-elem) dequantization into BF16."""
        pid_n = tl.program_id(0)
        sb = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < n_rows

        sb_idx = n_offs * n_sb + sb
        d_val = tl.load(d_ptr + sb_idx, mask=n_mask, other=0.0).to(tl.float32)
        sc_base = sb_idx * 16
        ql_base = sb_idx * 128
        qh_base = sb_idx * 64
        out_base = sb_idx * 256
        j64 = tl.arange(0, 64)
        s_idx_in_q = j64 >> 4  # 0..3 within each 64-element quarter

        qh = tl.load(qh_ptr + qh_base[:, None] + j64[None, :], mask=n_mask[:, None], other=0)
        ql0 = tl.load(ql_ptr + ql_base[:, None] + j64[None, :], mask=n_mask[:, None], other=0)
        ql1 = tl.load(ql_ptr + ql_base[:, None] + 64 + j64[None, :], mask=n_mask[:, None], other=0)

        # Quarter 0 (elems 0..63, subblocks 0..3):
        sc0 = tl.load(scales_ptr + sc_base[:, None] + s_idx_in_q[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        w0 = (((ql0 & 0x0F) | ((qh & 0x03) << 4)).to(tl.float32) - 32.0) * sc0 * d_val[:, None]
        tl.store(out_ptr + out_base[:, None] + j64[None, :], w0.to(tl.bfloat16), mask=n_mask[:, None])

        # Quarter 1 (elems 64..127, subblocks 4..7):
        sc1 = tl.load(scales_ptr + sc_base[:, None] + 4 + s_idx_in_q[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        w1 = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).to(tl.float32) - 32.0) * sc1 * d_val[:, None]
        tl.store(out_ptr + out_base[:, None] + 64 + j64[None, :], w1.to(tl.bfloat16), mask=n_mask[:, None])

        # Quarter 2 (elems 128..191, subblocks 8..11):
        sc2 = tl.load(scales_ptr + sc_base[:, None] + 8 + s_idx_in_q[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        w2 = (((ql0 >> 4) | (((qh >> 4) & 0x03) << 4)).to(tl.float32) - 32.0) * sc2 * d_val[:, None]
        tl.store(out_ptr + out_base[:, None] + 128 + j64[None, :], w2.to(tl.bfloat16), mask=n_mask[:, None])

        # Quarter 3 (elems 192..255, subblocks 12..15):
        sc3 = tl.load(scales_ptr + sc_base[:, None] + 12 + s_idx_in_q[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        w3 = (((ql1 >> 4) | (((qh >> 6) & 0x03) << 4)).to(tl.float32) - 32.0) * sc3 * d_val[:, None]
        tl.store(out_ptr + out_base[:, None] + 192 + j64[None, :], w3.to(tl.bfloat16), mask=n_mask[:, None])

    @triton.jit
    def _triton_gemv_q6_k_kernel(
        x_ptr,
        d_ptr,
        scales_ptr,
        ql_ptr,
        qh_ptr,
        y_ptr,
        n_rows,
        n_sb,
        k_cols,
        BLOCK_SB: tl.constexpr,
    ):
        """High-bandwidth coalesced single-row GGML_TYPE_Q6_K GEMV (`~1,550–1,586 GB/s` on RTX 5090)."""
        n_id = tl.program_id(0)
        pid_m = tl.program_id(1)
        if n_id >= n_rows:
            return

        x_row = x_ptr + pid_m * k_cols
        sb_local = tl.arange(0, BLOCK_SB)
        j64 = tl.arange(0, 64)
        s_idx_in_q = j64 >> 4
        acc = 0.0

        for sb0 in range(0, n_sb, BLOCK_SB):
            sb_offs = sb0 + sb_local
            sb_mask = sb_offs < n_sb
            sb_idx = n_id * n_sb + sb_offs

            d_val = tl.load(d_ptr + sb_idx, mask=sb_mask, other=0.0).to(tl.float32)
            sc_base = sb_idx * 16
            ql_base = sb_idx * 128
            qh_base = sb_idx * 64

            qh = tl.load(qh_ptr + qh_base[:, None] + j64[None, :], mask=sb_mask[:, None], other=0)
            ql0 = tl.load(ql_ptr + ql_base[:, None] + j64[None, :], mask=sb_mask[:, None], other=0)
            ql1 = tl.load(ql_ptr + ql_base[:, None] + 64 + j64[None, :], mask=sb_mask[:, None], other=0)

            x0 = tl.load(x_row + sb_offs[:, None] * 256 + j64[None, :], mask=sb_mask[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(x_row + sb_offs[:, None] * 256 + 64 + j64[None, :], mask=sb_mask[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(x_row + sb_offs[:, None] * 256 + 128 + j64[None, :], mask=sb_mask[:, None], other=0.0).to(tl.float32)
            x3 = tl.load(x_row + sb_offs[:, None] * 256 + 192 + j64[None, :], mask=sb_mask[:, None], other=0.0).to(tl.float32)

            sc0 = tl.load(scales_ptr + sc_base[:, None] + s_idx_in_q[None, :], mask=sb_mask[:, None], other=0).to(tl.float32)
            sc1 = tl.load(scales_ptr + sc_base[:, None] + 4 + s_idx_in_q[None, :], mask=sb_mask[:, None], other=0).to(tl.float32)
            sc2 = tl.load(scales_ptr + sc_base[:, None] + 8 + s_idx_in_q[None, :], mask=sb_mask[:, None], other=0).to(tl.float32)
            sc3 = tl.load(scales_ptr + sc_base[:, None] + 12 + s_idx_in_q[None, :], mask=sb_mask[:, None], other=0).to(tl.float32)

            v0 = (((ql0 & 0x0F) | ((qh & 0x03) << 4)).to(tl.float32) - 32.0) * sc0
            v1 = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).to(tl.float32) - 32.0) * sc1
            v2 = (((ql0 >> 4) | (((qh >> 4) & 0x03) << 4)).to(tl.float32) - 32.0) * sc2
            v3 = (((ql1 >> 4) | (((qh >> 6) & 0x03) << 4)).to(tl.float32) - 32.0) * sc3

            dot_sb = tl.sum(v0 * x0 + v1 * x1 + v2 * x2 + v3 * x3, axis=1)
            acc += tl.sum(dot_sb * d_val)

        tl.store(y_ptr + pid_m * n_rows + n_id, acc.to(tl.bfloat16))


# ==============================================================================
# 4. FrozenGGUFQ4Linear & GGUFQ4NormedEmbedding
# ==============================================================================


class FrozenGGUFQ4Linear(nn.Module):
    """Frozen packed GGML 4-bit/6-bit linear layer (`q4_0 | q4_k | q6_k`) with fast GPU kernels.

    * Decode (`M <= 8` on CUDA + Triton): fused register-dequantizing Triton GEMV (zero transient
      BF16 weight materialization, memory-bandwidth bound).
    * Prefill (`M > 8` on CUDA + Triton): fast Triton block dequantization -> cuBLAS BF16 GEMM,
      automatically row-chunking giant matrices (such as ``lm_head [202048, 6656]``) so peak
      transient BF16 weight allocation stays strictly ``<= 260 MiB``.
    * CPU fallback: exact pure-PyTorch dequantize -> ``F.linear``.
    """

    MAX_TRANSIENT_BF16_ELEMS: int = 135 * 1024 * 1024  # ~257 MiB BF16 (fits full [19968, 6656] MLP in 1 pass!)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ggml_type: GGUFWeightType,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.ggml_type: GGUFWeightType = ggml_type
        self.compute_dtype = compute_dtype

    @classmethod
    @torch.no_grad()
    def from_float_weight(
        cls,
        weight: torch.Tensor,
        *,
        ggml_type: GGUFWeightType = "q4_k",
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "FrozenGGUFQ4Linear":
        """Quantize a floating-point weight ``[out_features, in_features]`` in-place into GGML blocks."""
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        # Automatically fall back from 256-superblock Q4_K/Q6_K to Q4_0 on tiny test tensors with K % 256 != 0:
        eff_type: GGUFWeightType = ggml_type
        if eff_type in ("q4_k", "q6_k") and (in_f % GGML_QK_K != 0):
            eff_type = "q4_0"

        mod = cls(
            in_features=in_f,
            out_features=out_f,
            ggml_type=eff_type,
            compute_dtype=compute_dtype,
        )
        if eff_type == "q4_0":
            qs, d = quantize_ggml_q4_0_weight(weight)
            mod.register_buffer("qs", qs)
            mod.register_buffer("d", d)
        elif eff_type == "q4_k":
            d, dmin, scales, qs = quantize_ggml_q4_k_weight(weight)
            mod.register_buffer("d", d)
            mod.register_buffer("dmin", dmin)
            mod.register_buffer("scales", scales)
            mod.register_buffer("qs", qs)
        elif eff_type == "q6_k":
            d, scales, ql, qh = quantize_ggml_q6_k_weight(weight)
            mod.register_buffer("d", d)
            mod.register_buffer("scales", scales)
            mod.register_buffer("ql", ql)
            mod.register_buffer("qh", qh)
        else:
            raise ValueError(f"Unsupported ggml_type: {ggml_type!r}")
        return mod

    @property
    def device(self) -> torch.device:
        return self.d.device

    def nbytes(self) -> int:
        return sum(int(b.numel() * b.element_size()) for b in self.buffers())

    def bits_per_weight(self) -> float:
        return (8.0 * float(self.nbytes())) / float(max(1, self.in_features * self.out_features))

    def _dequantize_slice(self, r0: int, r1: int, out_dtype: torch.dtype) -> torch.Tensor:
        n_rows = r1 - r0
        dev = self.d.device
        use_triton = (
            triton is not None
            and dev.type == "cuda"
            and out_dtype == torch.bfloat16
        )
        if self.ggml_type == "q4_0":
            qs_s = self.qs[r0:r1]
            d_s = self.d[r0:r1]
            if use_triton:
                n_blocks = self.in_features // Q4_0_BLOCK_SIZE
                out = torch.empty((n_rows, self.in_features), dtype=torch.bfloat16, device=dev)
                block_n = 16
                block_b = 8
                grid = (triton.cdiv(n_rows, block_n), triton.cdiv(n_blocks, block_b))
                _triton_dequant_q4_0_kernel[grid](
                    qs_s, d_s, out, n_rows, n_blocks, BLOCK_N=block_n, BLOCK_B=block_b, num_warps=4
                )
                return out
            return dequantize_ggml_q4_0_weight_ref(qs_s, d_s, out_dtype=out_dtype)

        if self.ggml_type == "q4_k":
            d_s = self.d[r0:r1]
            dm_s = self.dmin[r0:r1]
            sc_s = self.scales[r0:r1]
            qs_s = self.qs[r0:r1]
            if use_triton:
                n_sb = self.in_features // GGML_QK_K
                out = torch.empty((n_rows, self.in_features), dtype=torch.bfloat16, device=dev)
                block_n = 16
                grid = (triton.cdiv(n_rows, block_n), n_sb)
                _triton_dequant_q4_k_kernel[grid](
                    d_s, dm_s, sc_s, qs_s, out, n_rows, n_sb, BLOCK_N=block_n, num_warps=4
                )
                return out
            return dequantize_ggml_q4_k_weight_ref(d_s, dm_s, sc_s, qs_s, out_dtype=out_dtype)

        # q6_k
        d_s = self.d[r0:r1]
        sc_s = self.scales[r0:r1]
        ql_s = self.ql[r0:r1]
        qh_s = self.qh[r0:r1]
        if use_triton:
            n_sb = self.in_features // GGML_QK_K
            out = torch.empty((n_rows, self.in_features), dtype=torch.bfloat16, device=dev)
            block_n = 16
            grid = (triton.cdiv(n_rows, block_n), n_sb)
            _triton_dequant_q6_k_kernel[grid](
                d_s, sc_s, ql_s, qh_s, out, n_rows, n_sb, BLOCK_N=block_n, num_warps=4
            )
            return out
        return dequantize_ggml_q6_k_weight_ref(d_s, sc_s, ql_s, qh_s, out_dtype=out_dtype)

    def dequantize_weight(self, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = self.compute_dtype if out_dtype is None else out_dtype
        return self._dequantize_slice(0, self.out_features, out_dtype=dt)

    def _gemv_triton(self, x_2d: torch.Tensor) -> torch.Tensor:
        m_rows = int(x_2d.shape[0])
        dev = x_2d.device
        y = torch.empty((m_rows, self.out_features), dtype=torch.bfloat16, device=dev)
        if self.ggml_type == "q4_0":
            block_n = 16
            grid = (triton.cdiv(self.out_features, block_n), m_rows)
            n_blocks = self.in_features // Q4_0_BLOCK_SIZE
            _triton_gemv_q4_0_kernel[grid](
                x_2d,
                self.qs,
                self.d,
                y,
                self.out_features,
                n_blocks,
                self.in_features,
                BLOCK_N=block_n,
                num_warps=4,
            )
        elif self.ggml_type == "q4_k":
            n_sb = self.in_features // GGML_QK_K
            block_sb = 8 if n_sb >= 8 else (4 if n_sb >= 4 else 2)
            _triton_gemv_q4_k_kernel[(self.out_features, m_rows)](
                x_2d,
                self.d,
                self.dmin,
                self.scales,
                self.qs,
                y,
                self.out_features,
                n_sb,
                self.in_features,
                BLOCK_SB=block_sb,
                num_warps=4,
                num_stages=2,
            )
        else:
            n_sb = self.in_features // GGML_QK_K
            if self.out_features >= 100000:
                block_sb, n_warps = (2, 2)
            else:
                block_sb = 8 if n_sb >= 8 else (4 if n_sb >= 4 else 2)
                n_warps = 4
            _triton_gemv_q6_k_kernel[(self.out_features, m_rows)](
                x_2d,
                self.d,
                self.scales,
                self.ql,
                self.qh,
                y,
                self.out_features,
                n_sb,
                self.in_features,
                BLOCK_SB=block_sb,
                num_warps=n_warps,
                num_stages=2,
            )
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_in = x if x.dtype == self.compute_dtype else x.to(self.compute_dtype)
        x_2d = x_in.reshape(-1, self.in_features).contiguous()
        m_rows = int(x_2d.shape[0])

        # Fast fused register-dequantizing Triton GEMV for small-batch decode:
        if (
            triton is not None
            and x_2d.is_cuda
            and self.compute_dtype == torch.bfloat16
            and 0 < m_rows <= 8
        ):
            y_2d = self._gemv_triton(x_2d)
            return y_2d.view(*orig_shape[:-1], self.out_features).to(x.dtype)

        # Prefill / large M: Triton block dequant -> cuBLAS BF16 TensorCore GEMM (row-chunked if huge):
        total_elems = self.out_features * self.in_features
        if total_elems <= self.MAX_TRANSIENT_BF16_ELEMS:
            w_deq = self._dequantize_slice(0, self.out_features, out_dtype=self.compute_dtype)
            y_2d = F.linear(x_2d, w_deq)
            del w_deq
            return y_2d.view(*orig_shape[:-1], self.out_features).to(x.dtype)

        chunk_rows = max(256, self.MAX_TRANSIENT_BF16_ELEMS // max(1, self.in_features))
        chunk_rows = (chunk_rows // 16) * 16
        y_2d = torch.empty((m_rows, self.out_features), dtype=self.compute_dtype, device=x_2d.device)
        for r0 in range(0, self.out_features, chunk_rows):
            r1 = min(r0 + chunk_rows, self.out_features)
            w_chunk = self._dequantize_slice(r0, r1, out_dtype=self.compute_dtype)
            torch.matmul(x_2d, w_chunk.T, out=y_2d[:, r0:r1])
            del w_chunk
        return y_2d.view(*orig_shape[:-1], self.out_features).to(x.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"ggml_type={self.ggml_type!r}, bpw={self.bits_per_weight():.3f}"
        )


class GGUFQ4NormedEmbedding(nn.Module):
    """Row-gather packed GGML Q4_K / Q4_0 embedding + weightless FP32 RMSNorm."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        ggml_type: GGUFWeightType,
        *,
        padding_idx: int | None = None,
        norm_eps: float = 1e-5,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.ggml_type: GGUFWeightType = ggml_type
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype
        self.embed_norm = MuseGlimmerRMSNorm(eps=norm_eps, with_scale=False)

    @classmethod
    @torch.no_grad()
    def from_float_weight(
        cls,
        weight: torch.Tensor,
        *,
        ggml_type: GGUFWeightType = "q4_k",
        padding_idx: int | None = None,
        norm_eps: float = 1e-5,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> "GGUFQ4NormedEmbedding":
        num_emb, emb_dim = int(weight.shape[0]), int(weight.shape[1])
        eff_type: GGUFWeightType = ggml_type
        if eff_type in ("q4_k", "q6_k") and (emb_dim % GGML_QK_K != 0):
            eff_type = "q4_0"
        mod = cls(
            num_embeddings=num_emb,
            embedding_dim=emb_dim,
            ggml_type=eff_type,
            padding_idx=padding_idx,
            norm_eps=norm_eps,
            out_dtype=out_dtype,
        )
        if eff_type == "q4_0":
            qs, d = quantize_ggml_q4_0_weight(weight)
            mod.register_buffer("qs", qs)
            mod.register_buffer("d", d)
        elif eff_type == "q4_k":
            d, dmin, scales, qs = quantize_ggml_q4_k_weight(weight)
            mod.register_buffer("d", d)
            mod.register_buffer("dmin", dmin)
            mod.register_buffer("scales", scales)
            mod.register_buffer("qs", qs)
        else:
            d, scales, ql, qh = quantize_ggml_q6_k_weight(weight)
            mod.register_buffer("d", d)
            mod.register_buffer("scales", scales)
            mod.register_buffer("ql", ql)
            mod.register_buffer("qh", qh)
        return mod

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1).long()
        if self.ggml_type == "q4_0":
            emb = dequantize_ggml_q4_0_weight_ref(
                self.qs.index_select(0, flat_ids),
                self.d.index_select(0, flat_ids),
                out_dtype=self.out_dtype,
            )
        elif self.ggml_type == "q4_k":
            emb = dequantize_ggml_q4_k_weight_ref(
                self.d.index_select(0, flat_ids),
                self.dmin.index_select(0, flat_ids),
                self.scales.index_select(0, flat_ids),
                self.qs.index_select(0, flat_ids),
                out_dtype=self.out_dtype,
            )
        else:
            emb = dequantize_ggml_q6_k_weight_ref(
                self.d.index_select(0, flat_ids),
                self.scales.index_select(0, flat_ids),
                self.ql.index_select(0, flat_ids),
                self.qh.index_select(0, flat_ids),
                out_dtype=self.out_dtype,
            )
        return self.embed_norm(emb.view(*input_ids.shape, self.embedding_dim))


# ==============================================================================
# 5. Exact llama.cpp Q4_K_M / Q4_0 Tensor Precision Policy & Model Wrapper
# ==============================================================================


def gguf_q4_tensor_type(
    proj_role: str,
    layer_idx: int | None,
    num_layers: int,
    quant_scheme: GGUFQuantScheme = "q4_k_m",
) -> GGUFWeightType:
    """Return the exact ``llama.cpp`` GGML tensor type for ``Q4_K_M`` or ``Q4_0``.

    Matches ``llama.cpp`` ``llama_tensor_get_type`` for ``LLAMA_FTYPE_MOSTLY_Q4_K_M`` on GQA>=4 models:
    * ``lm_head`` (`output.weight`) -> ``q6_k`` (`6.5625 bpw`)
    * ``v_proj`` (`attn_v.weight`, 16:1 GQA) -> ``q6_k``
    * ``mlp.down_proj`` (`ffn_down.weight`): ``q6_k`` on edge layers
      (``i < L//8`` or ``i >= 7*L//8``) and every 3rd interior layer (``(i - L//8) % 3 == 2``);
      ``q4_k`` on the remaining layers
    * ``embed_tokens``, ``q_proj``, ``k_proj``, ``gate_proj``, ``o_proj``, ``mlp.gate_proj``,
      ``mlp.up_proj`` -> ``q4_k`` (`4.50 bpw`).
    """
    if quant_scheme == "q4_0":
        return "q4_0"
    if proj_role in ("lm_head", "v_proj"):
        return "q6_k"
    if proj_role == "mlp.down_proj" and layer_idx is not None:
        edge = max(1, int(num_layers) // 8)
        if layer_idx < edge or layer_idx >= int(num_layers) - edge or (layer_idx - edge) % 3 == 2:
            return "q6_k"
        return "q4_k"
    return "q4_k"


@dataclass
class GGUFQ4ModelMemoryReport:
    """VRAM and packed GGML byte accounting for ``MuseGlimmerGGUFQ4CausalLM``."""

    quant_scheme: GGUFQuantScheme
    parameter_bytes: int
    buffer_bytes: int
    cuda_allocated_bytes: int
    cuda_reserved_bytes: int
    q4_k_tensors: int
    q6_k_tensors: int
    q4_0_tensors: int

    @property
    def total_weight_gib(self) -> float:
        return (self.parameter_bytes + self.buffer_bytes) / float(1024**3)

    @property
    def cuda_allocated_gib(self) -> float:
        return self.cuda_allocated_bytes / float(1024**3)

    @property
    def cuda_reserved_gib(self) -> float:
        return self.cuda_reserved_bytes / float(1024**3)


class MuseGlimmerGGUFQ4CausalLM(nn.Module):
    """Text-only 52-layer ``MuseGlimmerTextModel`` quantized in-memory to genuine GGML ``Q4_K_M`` / ``Q4_0``.

    * Streams read-only BF16 safetensor shards onto GPU layer-by-layer and quantizes directly into
      packed GGML blocks in VRAM (`~15.65 GiB` for ``Q4_K_M``; `~14.59 GiB` for ``Q4_0``) with
      ZERO temporary weight files written to disk.
    * Keeps all 1D RMSNorm weights in FP32 (matching ``llama.cpp``).
    * Leaves all 39 ``sliding_attention`` (`window = 2048`, RoPE) layers intact.
    * Exposes the exact same 13-layer Global NoPE ``replace_global_nope_attention`` /
      ``restore_global_nope_attention`` hook interface as ``MuseGlimmerNVFP4CausalLM``.
    """

    GLOBAL_NOPE_LAYERS: tuple[int, ...] = GLOBAL_NOPE_LAYER_INDICES
    SLIDING_ROPE_LAYERS: tuple[int, ...] = SLIDING_ROPE_LAYER_INDICES

    def __init__(
        self,
        text_model: MuseGlimmerTextModel,
        lm_head: FrozenGGUFQ4Linear,
        config: MuseGlimmerTextConfig,
        *,
        quant_scheme: GGUFQuantScheme = "q4_k_m",
        lm_head_chunk_size: int = 512,
    ) -> None:
        super().__init__()
        self.config = config
        self.text_model = text_model
        self.lm_head = lm_head
        self.quant_scheme: GGUFQuantScheme = quant_scheme
        self.lm_head_chunk_size = int(lm_head_chunk_size)
        self.output_multiplier: float = float(
            getattr(config, "output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)
        )
        self.final_logit_softcapping: float = float(
            getattr(config, "final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAPPING)
        )
        self.global_nope_layers: tuple[int, ...] = tuple(
            i
            for i, lt in enumerate(config.layer_types)
            if lt == "full_attention"
        )
        self._original_global_attentions: dict[int, MuseGlimmerTextAttention] = {}

    @property
    def language_model(self) -> MuseGlimmerTextModel:
        return self.text_model

    @property
    def layers(self) -> nn.ModuleList:
        return self.text_model.layers

    @property
    def device(self) -> torch.device:
        return self.lm_head.device

    @classmethod
    @torch.no_grad()
    def from_pretrained_bf16(
        cls,
        bf16_checkpoint_dir: str | Path = DEFAULT_BF16_CHECKPOINT,
        *,
        device: str | torch.device = "cuda",
        quant_scheme: GGUFQuantScheme = "q4_k_m",
        attn_implementation: str = "flash_attention_2",
        lm_head_chunk_size: int = 512,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "MuseGlimmerGGUFQ4CausalLM":
        """Stream read-only BF16 shards onto GPU layer-by-layer and quantize directly into VRAM."""
        ensure_runtime_path()
        dev = torch.device(device)
        text_cfg = load_text_config(
            bf16_checkpoint_dir, attn_implementation=attn_implementation
        )
        num_layers = int(text_cfg.num_hidden_layers)

        with torch.device("meta"):
            text_model = MuseGlimmerTextModel(text_cfg)

        # Open read-only shards on CPU and transfer one tensor at a time to GPU for quantization
        # so peak transient VRAM during loading stays <= 16.5 GiB!
        with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device="cpu") as store:
            # 1. Embed tokens
            emb_w = store.get_tensor("model.language_model.embed_tokens.weight").to(
                device=dev, dtype=torch.bfloat16
            )
            emb_type = gguf_q4_tensor_type("embed_tokens", None, num_layers, quant_scheme)
            text_model.embed_tokens = GGUFQ4NormedEmbedding.from_float_weight(
                emb_w,
                ggml_type=emb_type,
                padding_idx=text_cfg.pad_token_id,
                norm_eps=text_cfg.rms_norm_eps,
                out_dtype=compute_dtype,
            )
            del emb_w

            # 2. All 52 decoder layers streamed one projection at a time:
            for layer_idx in range(num_layers):
                prefix = f"model.language_model.layers.{layer_idx}"
                layer = text_model.layers[layer_idx]
                for proj_name in ATTN_PROJ_NAMES:
                    w = store.get_tensor(f"{prefix}.self_attn.{proj_name}.weight").to(
                        device=dev, dtype=torch.bfloat16
                    )
                    gtype = gguf_q4_tensor_type(proj_name, layer_idx, num_layers, quant_scheme)
                    setattr(
                        layer.self_attn,
                        proj_name,
                        FrozenGGUFQ4Linear.from_float_weight(
                            w, ggml_type=gtype, compute_dtype=compute_dtype
                        ),
                    )
                    del w
                for proj_name in MLP_PROJ_NAMES:
                    w = store.get_tensor(f"{prefix}.mlp.{proj_name}.weight").to(
                        device=dev, dtype=torch.bfloat16
                    )
                    gtype = gguf_q4_tensor_type(
                        f"mlp.{proj_name}", layer_idx, num_layers, quant_scheme
                    )
                    setattr(
                        layer.mlp,
                        proj_name,
                        FrozenGGUFQ4Linear.from_float_weight(
                            w, ggml_type=gtype, compute_dtype=compute_dtype
                        ),
                    )
                    del w
                for norm_name in LAYER_NORM_NAMES:
                    norm_mod = getattr(layer, norm_name)
                    # Keep 1D RMSNorm weights in FP32 (matching llama.cpp GGUF F32 norms!)
                    w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(
                        device=dev, dtype=torch.float32
                    )
                    norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)
                if dev.type == "cuda" and (layer_idx % 8 == 7):
                    torch.cuda.empty_cache()

            # 3. Final RMSNorm (FP32)
            final_norm_w = store.get_tensor("model.language_model.norm.weight").to(
                device=dev, dtype=torch.float32
            )
            text_model.norm.weight = nn.Parameter(final_norm_w, requires_grad=False)

            # 4. Rotary inv_freq buffers
            rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
            rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
            rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
            text_model.rotary_emb = rotary_emb

            # 5. LM Head (`q6_k` under Q4_K_M; `q4_0` under Q4_0)
            lm_w = store.get_tensor("lm_head.weight").to(device=dev, dtype=torch.bfloat16)
            lm_type = gguf_q4_tensor_type("lm_head", None, num_layers, quant_scheme)
            lm_head = FrozenGGUFQ4Linear.from_float_weight(
                lm_w, ggml_type=lm_type, compute_dtype=compute_dtype
            )
            del lm_w

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=text_cfg,
            quant_scheme=quant_scheme,
            lm_head_chunk_size=lm_head_chunk_size,
        )
        model._assert_no_meta_tensors()
        model.eval()
        return model

    @classmethod
    @torch.no_grad()
    def from_config(
        cls,
        config: MuseGlimmerTextConfig,
        *,
        device: str | torch.device = "cpu",
        quant_scheme: GGUFQuantScheme = "q4_k_m",
        compute_dtype: torch.dtype = torch.bfloat16,
        seed: int = 202632,
    ) -> "MuseGlimmerGGUFQ4CausalLM":
        """Build a tiny deterministic synthetic ``MuseGlimmerGGUFQ4CausalLM`` for fast CPU/GPU unit tests."""
        dev = torch.device(device)
        torch.manual_seed(int(seed))
        num_layers = int(config.num_hidden_layers)
        text_model = MuseGlimmerTextModel(config).to(device=dev, dtype=compute_dtype)

        emb_type = gguf_q4_tensor_type("embed_tokens", None, num_layers, quant_scheme)
        text_model.embed_tokens = GGUFQ4NormedEmbedding.from_float_weight(
            text_model.embed_tokens.weight.data,
            ggml_type=emb_type,
            padding_idx=config.pad_token_id,
            norm_eps=config.rms_norm_eps,
            out_dtype=compute_dtype,
        )
        for layer_idx in range(num_layers):
            layer = text_model.layers[layer_idx]
            for proj_name in ATTN_PROJ_NAMES:
                orig = getattr(layer.self_attn, proj_name)
                gtype = gguf_q4_tensor_type(proj_name, layer_idx, num_layers, quant_scheme)
                setattr(
                    layer.self_attn,
                    proj_name,
                    FrozenGGUFQ4Linear.from_float_weight(
                        orig.weight.data, ggml_type=gtype, compute_dtype=compute_dtype
                    ),
                )
            for proj_name in MLP_PROJ_NAMES:
                orig = getattr(layer.mlp, proj_name)
                gtype = gguf_q4_tensor_type(
                    f"mlp.{proj_name}", layer_idx, num_layers, quant_scheme
                )
                setattr(
                    layer.mlp,
                    proj_name,
                    FrozenGGUFQ4Linear.from_float_weight(
                        orig.weight.data, ggml_type=gtype, compute_dtype=compute_dtype
                    ),
                )
            for norm_name in LAYER_NORM_NAMES:
                norm_mod = getattr(layer, norm_name)
                norm_mod.weight = nn.Parameter(
                    norm_mod.weight.data.to(device=dev, dtype=torch.float32), requires_grad=False
                )
        text_model.norm.weight = nn.Parameter(
            text_model.norm.weight.data.to(device=dev, dtype=torch.float32), requires_grad=False
        )
        lm_w = torch.randn((config.vocab_size, config.hidden_size), device=dev, dtype=compute_dtype) * 0.02
        lm_type = gguf_q4_tensor_type("lm_head", None, num_layers, quant_scheme)
        lm_head = FrozenGGUFQ4Linear.from_float_weight(
            lm_w, ggml_type=lm_type, compute_dtype=compute_dtype
        )
        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=config,
            quant_scheme=quant_scheme,
        )
        model.eval()
        return model

    def _assert_no_meta_tensors(self) -> None:
        for name, param in self.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"Unmaterialized meta parameter remaining: {name}")
        for name, buf in self.named_buffers():
            if buf.is_meta:
                raise RuntimeError(f"Unmaterialized meta buffer remaining: {name}")

    def _validate_global_layer_indices(
        self,
        layer_indices: Sequence[int] | None,
        allow_swa_override: bool = False,
    ) -> tuple[int, ...]:
        indices = self.global_nope_layers if layer_indices is None else tuple(int(i) for i in layer_indices)
        if not allow_swa_override:
            invalid = [i for i in indices if i not in self.global_nope_layers]
            if invalid:
                raise ValueError(
                    f"Refusing to modify SWA-2048 RoPE layers {invalid}; sparse routing must "
                    f"target only Global NoPE layers {self.global_nope_layers}."
                )
        return indices

    def replace_global_nope_attention(
        self,
        adapter_factory: Callable[[int, MuseGlimmerTextAttention], nn.Module],
        layer_indices: Sequence[int] | None = None,
        allow_swa_override: bool = False,
    ) -> dict[int, nn.Module]:
        validated = self._validate_global_layer_indices(
            layer_indices, allow_swa_override=allow_swa_override
        )
        installed: dict[int, nn.Module] = {}
        for idx in validated:
            if idx not in self._original_global_attentions:
                orig = self.text_model.layers[idx].self_attn
                assert isinstance(orig, MuseGlimmerTextAttention)
                self._original_global_attentions[idx] = orig
            base_attn = self._original_global_attentions[idx]
            replacement = adapter_factory(idx, base_attn)
            self.text_model.layers[idx].self_attn = replacement
            installed[idx] = replacement
        return installed

    def restore_global_nope_attention(
        self,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        targets = (
            tuple(self._original_global_attentions.keys())
            if layer_indices is None
            else tuple(int(i) for i in layer_indices)
        )
        for idx in targets:
            orig = self._original_global_attentions.pop(idx, None)
            if orig is not None:
                self.text_model.layers[idx].self_attn = orig

    def memory_report(self) -> GGUFQ4ModelMemoryReport:
        seen_ptrs: set[int] = set()
        param_bytes = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                param_bytes += p.nbytes
        buf_bytes = 0
        for b in self.buffers():
            ptr = b.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                buf_bytes += b.nbytes
        q4_k = q6_k = q4_0 = 0
        for m in self.modules():
            if isinstance(m, (FrozenGGUFQ4Linear, GGUFQ4NormedEmbedding)):
                if m.ggml_type == "q4_k":
                    q4_k += 1
                elif m.ggml_type == "q6_k":
                    q6_k += 1
                elif m.ggml_type == "q4_0":
                    q4_0 += 1
        dev = self.device
        alloc = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
        resv = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
        return GGUFQ4ModelMemoryReport(
            quant_scheme=self.quant_scheme,
            parameter_bytes=param_bytes,
            buffer_bytes=buf_bytes,
            cuda_allocated_bytes=alloc,
            cuda_reserved_bytes=resv,
            q4_k_tensors=q4_k,
            q6_k_tensors=q6_k,
            q4_0_tensors=q4_0,
        )

    def forward_logits_from_hidden(
        self,
        hidden_states: torch.Tensor,
        logits_to_keep: int | slice | torch.Tensor = 0,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        csize = self.lm_head_chunk_size if chunk_size is None else int(chunk_size)
        return chunked_softcapped_lm_head(
            hidden_states=hidden_states,
            lm_head=self.lm_head,
            chunk_size=csize,
            output_multiplier=self.output_multiplier,
            final_logit_softcapping=self.final_logit_softcapping,
            logits_to_keep=logits_to_keep,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | slice | torch.Tensor = 0,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> MuseGlimmerCausalLMOutputWithPast:
        outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        logits: torch.Tensor | None = None
        if return_logits or labels is not None:
            logits = self.forward_logits_from_hidden(
                hidden_states, logits_to_keep=logits_to_keep
            )
        loss: torch.Tensor | None = None
        if labels is not None and logits is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            )
        return MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=None,
        )


# ==============================================================================
# 6. Unified Phase-3 (`H-NSAR v3`) Zero-Shot Attachment Helpers (NVFP4 / GGUF Q4 / BF16)
# ==============================================================================


def attach_phase3_indexer_to_model(
    model: Any,
    checkpoint_path: str | Path = DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    *,
    enable_cmp: bool = False,
    bg_version: BGVersion = "v1",
    bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO,
    summary_kv_mode: str = "q4_0",
    budget_cap: int = 8192,
    q_tile_size: int = 16,
    prefill_backend: str | None = None,
    background_summary: bool | None = None,
    index_cache_mode: str | None = None,
) -> tuple[dict[int, HNSARv3GlobalAttention], dict[str, Any]]:
    """Attach the 13-layer NoPE-Indexer cleanly onto NVFP4, GGUF Q4, or BF16 models.

    Defaults to INT4 (`q4_0`, `72 B/vec`) Index Cache and `[Experimental]` Background Summary OFF.
    """
    model.restore_global_nope_attention()
    dev = model.device
    eff_cmp = bool(enable_cmp) if background_summary is None else bool(background_summary)
    eff_ver = normalize_bg_version(bg_version)
    eff_rat = float(bg_budget_ratio)
    sm = normalize_summary_kv_mode(
        summary_kv_mode if index_cache_mode is None else index_cache_mode
    )
    backend = (
        ("auto" if dev.type == "cuda" else "reference")
        if prefill_backend is None
        else str(prefill_backend)
    )
    ckpt_p = Path(checkpoint_path).expanduser()
    if ckpt_p.is_file():
        resolved_ckpt = ckpt_p
    elif Path(checkpoint_path) == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS:
        resolved_ckpt = resolve_default_nope_indexer_weights_path(
            require_safetensors=True
        )
    else:
        from ..export.merge_bf16_and_gguf import (
            _parse_hf_hub_spec,
            resolve_indexer_source,
        )

        raw_ckpt = str(checkpoint_path).strip()
        if ckpt_p.is_dir() or _parse_hf_hub_spec(raw_ckpt) is not None:
            resolved_ckpt = resolve_indexer_source(
                raw_ckpt, require_safetensors=True
            ).resolved_path
        else:
            resolved_ckpt = ckpt_p

    cores, payload = load_hnsar_v3_checkpoint(
        resolved_ckpt,
        config_overrides={
            "budget_cap": int(budget_cap),
            "enable_cmp": eff_cmp,
            "bg_version": eff_ver,
            "bg_budget_ratio": eff_rat,
            "summary_kv_mode": sm,
            "q_tile_size": int(q_tile_size),
            "prefill_backend": backend,
        },
        device=dev,
        param_dtype=torch.float32,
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
    return installed, payload


def set_phase3_indexer_runtime_params(
    installed: Mapping[int, HNSARv3GlobalAttention],
    *,
    budget_cap: int | None = None,
    enable_cmp: bool | None = None,
    bg_version: BGVersion | None = None,
    bg_budget_ratio: float | None = None,
    bg_tau_sharp: float | None = None,
    bg_margin_sharp: float | None = None,
    bg_variance_scale: float | None = None,
    bg_merge_logit_bias: float | None = None,
    summary_kv_mode: str | None = None,
    background_summary: bool | None = None,
    index_cache_mode: str | None = None,
) -> None:
    """Toggle budget, Background Summary (`v2` / `v1`, `bg_budget_ratio`), and 4-Bit Index Cache in-place."""
    eff_cmp = enable_cmp if background_summary is None else bool(background_summary)
    eff_sm = summary_kv_mode if index_cache_mode is None else index_cache_mode
    for mod in installed.values():
        if budget_cap is not None:
            mod.config.budget_cap = int(budget_cap)
            mod.hnsar_v3.config.budget_cap = int(budget_cap)
        if bg_version is not None:
            ver = normalize_bg_version(bg_version)
            mod.config.bg_version = ver
            mod.hnsar_v3.set_bg_version(ver)
        if bg_budget_ratio is not None:
            mod.config.bg_budget_ratio = float(bg_budget_ratio)
            mod.hnsar_v3.set_bg_budget_ratio(float(bg_budget_ratio))
        need_sync = False
        if bg_tau_sharp is not None:
            mod.config.bg_tau_sharp = float(bg_tau_sharp)
            mod.hnsar_v3.config.bg_tau_sharp = float(bg_tau_sharp)
            need_sync = True
        if bg_margin_sharp is not None:
            mod.config.bg_margin_sharp = float(bg_margin_sharp)
            mod.hnsar_v3.config.bg_margin_sharp = float(bg_margin_sharp)
            need_sync = True
        if bg_variance_scale is not None:
            mod.config.bg_variance_scale = float(bg_variance_scale)
            mod.hnsar_v3.config.bg_variance_scale = float(bg_variance_scale)
            need_sync = True
        if bg_merge_logit_bias is not None:
            mod.config.bg_merge_logit_bias = float(bg_merge_logit_bias)
            mod.hnsar_v3.config.bg_merge_logit_bias = float(bg_merge_logit_bias)
            need_sync = True
        if need_sync:
            mod.hnsar_v3.sync_bg_v2_config()
        if eff_cmp is not None:
            mod.hnsar_v3.set_enable_cmp(bool(eff_cmp))
            mod.config.enable_cmp = bool(eff_cmp)
        if eff_sm is not None:
            sm = normalize_summary_kv_mode(eff_sm)
            mod.hnsar_v3.set_summary_kv_mode(sm)
            mod.config.summary_kv_mode = sm


def release_phase3_indexer_caches(model: Any) -> None:
    """Release all lazy ``HNSARv3KVSession`` caches across Global NoPE layers."""
    global_layers = getattr(model, "global_nope_layers", GLOBAL_NOPE_LAYER_INDICES)
    for l_idx in global_layers:
        attn = model.text_model.layers[l_idx].self_attn
        if hasattr(attn, "release_dynamic_cache_session"):
            attn.release_dynamic_cache_session()
        if hasattr(attn, "hnsar") and hasattr(attn.hnsar, "release_workspaces"):
            attn.hnsar.release_workspaces()


# ==============================================================================
# 7. Zero-Copy Static-KV + 52-Layer CUDAGraph End-to-End Runner (`1k -> 256k+`)
# ==============================================================================


class GGUFQ4StaticCUDAGraphRunner:
    """Zero-copy pre-allocated Static-KV + single 52-layer ``torch.cuda.CUDAGraph`` runner.

    Eliminates both HuggingFace ``DynamicCache`` ``torch.cat`` reallocations during long
    prefill (`1k -> 256k`) and Python per-layer dispatch overhead during decode:
      * 39 Local ``SWA-2048`` layers: fixed ``[1, 2048, 2, 128]`` BF16 ring buffer (`78 MiB`
        total across all 39 layers regardless of context length!) + ``flash_attn_with_kvcache``
        (permutation-invariant single-token decode over pre-rotated RoPE keys).
      * 13 Global NoPE layers: pre-allocated ``[1, max_seq_len, 2, 128]`` BF16 main KV
        (`3.25 GiB` at `256k`), executing ``flash_attn_with_kvcache`` under ``full_attention``
        and static-shape 5-kernel ``run_triton_cudagraph_sparse_decode_v3(..., is_paged=False)``
        (``q4_0`` 4-bit Index Cache, ``BG ON`` & ``BG OFF``) under ``nope_indexer``.
      * All 52 decoder layers + ``embed_tokens`` + ``lm_head`` + ``argmax`` + position updates
        captured into ONE reusable ``torch.cuda.CUDAGraph`` per mode (`0` CPU-GPU syncs).
    """

    def __init__(
        self,
        model: MuseGlimmerGGUFQ4CausalLM,
        *,
        max_seq_len: int = 262208,
        index_cache_mode: str = "q4_0",
    ) -> None:
        if model.device.type != "cuda":
            raise RuntimeError("GGUFQ4StaticCUDAGraphRunner requires a CUDA model.")
        from flash_attn import flash_attn_func, flash_attn_with_kvcache
        from ..serving.triton_nope_decode import (
            get_or_create_decode_scratch,
            run_triton_cudagraph_sparse_decode_v3,
        )

        self._flash_attn_func = flash_attn_func
        self._flash_attn_with_kvcache = flash_attn_with_kvcache
        self._get_or_create_decode_scratch = get_or_create_decode_scratch
        self._run_triton_sparse_decode = run_triton_cudagraph_sparse_decode_v3

        self.model = model
        self.device = model.device
        self.config = model.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.num_q_heads = int(self.config.num_attention_heads)
        self.num_kv_heads = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", 128))
        self.sliding_window = int(getattr(self.config, "sliding_window", 2048))
        if (self.sliding_window & (self.sliding_window - 1)) != 0:
            raise ValueError(f"sliding_window must be a power of 2, got {self.sliding_window}")
        self.swa_mask = self.sliding_window - 1

        # Align max_seq_len up to a multiple of 64 (exact alignment for P=16 and cmp64):
        self.max_seq_len = ((int(max_seq_len) + 63) // 64) * 64
        self.max_pages = self.max_seq_len // 16
        self.index_cache_mode = normalize_summary_kv_mode(index_cache_mode)

        self.is_global_layer: list[bool] = [
            lt == "full_attention" for lt in self.config.layer_types
        ]
        self.global_layer_indices: tuple[int, ...] = tuple(
            i for i, is_g in enumerate(self.is_global_layer) if is_g
        )
        self.swa_layer_indices: tuple[int, ...] = tuple(
            i for i, is_g in enumerate(self.is_global_layer) if not is_g
        )

        # Precompute full RoPE cos/sin table ONCE for zero-sync GPU lookup (`[max_seq+64, 128]`):
        with torch.no_grad():
            pos_all = torch.arange(
                self.max_seq_len + 64, device=self.device, dtype=torch.long
            ).unsqueeze(0)
            dummy_x = torch.empty((1, 1, self.head_dim), device=self.device, dtype=torch.bfloat16)
            cos_full, sin_full = self.model.text_model.rotary_emb(dummy_x, pos_all)
            self.cos_table = cos_full.squeeze(0).contiguous()  # [max_seq+64, head_dim] BF16
            self.sin_table = sin_full.squeeze(0).contiguous()

        # Pre-allocate static 39-layer SWA-2048 ring KV buffers (`78 MiB` total fixed!):
        self.swa_k: dict[int, torch.Tensor] = {}
        self.swa_v: dict[int, torch.Tensor] = {}
        for l_idx in self.swa_layer_indices:
            self.swa_k[l_idx] = torch.zeros(
                (1, self.sliding_window, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.swa_v[l_idx] = torch.zeros(
                (1, self.sliding_window, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # Pre-allocate static 13-layer Global NoPE contiguous BF16 KV buffers (`3.25 GiB` @ 256k):
        self.glob_k: dict[int, torch.Tensor] = {}
        self.glob_v: dict[int, torch.Tensor] = {}
        for l_idx in self.global_layer_indices:
            self.glob_k[l_idx] = torch.zeros(
                (1, self.max_seq_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.glob_v[l_idx] = torch.zeros(
                (1, self.max_seq_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # Static single-token GPU state tensors for CUDAGraph replay:
        self.token_id_gpu = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.pos_i32_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.pos_i64_gpu = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.seq_len_gpu = torch.ones((1,), dtype=torch.int32, device=self.device)
        self.swa_slot_gpu = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.swa_len_gpu = torch.ones((1,), dtype=torch.int32, device=self.device)
        self.sparse_u_buf = torch.empty(
            (1, self.num_q_heads, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.last_logits_gpu = torch.empty(
            (1, 1, int(self.config.vocab_size)), dtype=torch.bfloat16, device=self.device
        )

        # Mode / sparse runtime state (default INT4 q4_0 + [Experimental] Background Summary OFF):
        self.sparse_mode: bool = False
        self.budget_cap: int = 4096
        self.enable_cmp: bool = False
        self.bg_version: BGVersion = "v2"
        self.bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO
        self.installed_global: dict[int, HNSARv3GlobalAttention] = {}
        self.kv_sessions: dict[int, HNSARv3KVSession] = {}
        self.idx_partial_sums: dict[int, torch.Tensor] = {}
        self.cmp_packs: dict[int, dict[str, Any] | None] = {}
        self._decode_scratch: Any = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_stream = torch.cuda.Stream(device=self.device)

    def _release_graph_and_sessions(self) -> None:
        self._graph = None
        self._decode_scratch = None
        self.kv_sessions.clear()
        self.idx_partial_sums.clear()
        self.cmp_packs.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def release(self) -> None:
        """Release all static KV buffers, sparse sessions, and captured CUDAGraphs cleanly."""
        self._release_graph_and_sessions()
        self.swa_k.clear()
        self.swa_v.clear()
        self.glob_k.clear()
        self.glob_v.clear()
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def configure_mode(
        self,
        *,
        sparse_mode: bool,
        installed_global: Mapping[int, HNSARv3GlobalAttention] | None = None,
        budget_cap: int = 4096,
        enable_cmp: bool = False,
        bg_version: BGVersion = "v2",
        bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO,
    ) -> None:
        """Configure dense ``full_attention`` vs ``nope_indexer`` (`4k/1k`, `[Experimental]` `BG OFF/ON`) & allocate sessions."""
        self._release_graph_and_sessions()
        self.sparse_mode = bool(sparse_mode)
        self.budget_cap = int(budget_cap)
        self.bg_version = normalize_bg_version(bg_version, default="v2")
        self.bg_budget_ratio = float(bg_budget_ratio)
        self.enable_cmp = bool(
            enable_cmp and (self.bg_version != "v2" or self.bg_budget_ratio > 0.0)
        )
        self.installed_global = dict(installed_global) if installed_global is not None else {}

        if self.sparse_mode:
            if not self.installed_global:
                raise RuntimeError("sparse_mode=True requires installed_global NoPE-Indexer modules.")
            set_phase3_indexer_runtime_params(
                self.installed_global,
                budget_cap=self.budget_cap,
                bg_version=self.bg_version,
                bg_budget_ratio=self.bg_budget_ratio,
                enable_cmp=self.enable_cmp,
                summary_kv_mode=self.index_cache_mode,
            )
            k_topk_max = max(1, min((self.budget_cap + 15) // 16, self.max_pages))
            self._decode_scratch = self._get_or_create_decode_scratch(
                self.device, 1, self.max_pages, k_topk_max, self.enable_cmp
            )
            for l_idx in self.global_layer_indices:
                mod = self.installed_global[l_idx]
                core = mod.hnsar_v3
                if self.device.type == "cuda":
                    core.indexer.attn_q_proj.to(dtype=torch.bfloat16)
                    core.indexer.attn_k_proj.to(dtype=torch.bfloat16)
                    if core.indexer.head_proj is not None:
                        core.indexer.head_proj.to(dtype=torch.bfloat16)
                    core.indexer._get_fused_qhk_weight_bf16()
                self.kv_sessions[l_idx] = HNSARv3KVSession(
                    batch_size=1,
                    max_seq_len=self.max_seq_len,
                    kv_mode=core.config.kv_mode,
                    summary_kv_mode=self.index_cache_mode,
                    enable_cmp=self.enable_cmp,
                    bg_version=self.bg_version,
                    store_kv=False,
                    num_qo_heads=self.num_q_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=core.config.indexer_head_dim,
                    subblock_size=core.config.subblock_size,
                    base_cmp_block_size=core.config.base_cmp_block_size,
                    device=self.device,
                )
                self.idx_partial_sums[l_idx] = torch.zeros(
                    (1, self.num_kv_heads, core.config.indexer_head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                self.cmp_packs[l_idx] = (
                    core._get_cmp_pack(self.device)
                    if (self.enable_cmp and self.bg_version == "v1")
                    else None
                )

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    @torch.no_grad()
    def _reset_sessions(self) -> None:
        for sess in self.kv_sessions.values():
            sess.reset()
        for psum in self.idx_partial_sums.values():
            psum.zero_()

    @torch.no_grad()
    def prefill_chunks(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 8192,
    ) -> tuple[int, int]:
        """Zero-copy static-KV chunked prefill up to ``max_seq_len`` returning ``(first_next_tok, seq_len)``."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        seq_len = int(input_ids.shape[1])
        if seq_len <= 0 or seq_len >= self.max_seq_len:
            raise ValueError(
                f"Prompt length {seq_len} must be in [1, {self.max_seq_len - 1}]"
            )
        self._reset_sessions()

        csize = max(1, int(chunk_size))
        w_keep = self.sliding_window - 1
        last_hidden: torch.Tensor | None = None

        for q0 in range(0, seq_len, csize):
            q1 = min(q0 + csize, seq_len)
            clen = q1 - q0
            chunk_ids = input_ids[:, q0:q1]
            h = self.model.text_model.embed_tokens(chunk_ids)
            cos_c = self.cos_table[q0:q1].view(1, clen, 1, self.head_dim)
            sin_c = self.sin_table[q0:q1].view(1, clen, 1, self.head_dim)

            # Precompute SWA tail/write indices once per chunk:
            if q0 > 0:
                keep = min(q0, w_keep)
                tail_slots = (
                    torch.arange(q0 - keep, q0, device=self.device, dtype=torch.long)
                    & self.swa_mask
                )
            else:
                tail_slots = None
            write_n = min(clen, self.sliding_window)
            write_src_start = clen - write_n
            write_slots = (
                torch.arange(q1 - write_n, q1, device=self.device, dtype=torch.long)
                & self.swa_mask
            )

            for l_idx in range(self.num_layers):
                layer = self.model.text_model.layers[l_idx]
                residual = h
                h_norm = layer.input_layernorm(h)

                if not self.is_global_layer[l_idx]:
                    attn = layer.self_attn
                    q = attn.q_proj(h_norm).view(1, clen, self.num_q_heads, self.head_dim)
                    k = attn.k_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                    v = attn.v_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                    q = attn.qk_norm(q) * float(attn.qk_scale_factor)
                    k = attn.qk_norm(k)
                    q = q * cos_c + self._rotate_half(q) * sin_c
                    k = k * cos_c + self._rotate_half(k) * sin_c

                    if tail_slots is not None:
                        k_cat = torch.cat(
                            [self.swa_k[l_idx].index_select(1, tail_slots), k], dim=1
                        )
                        v_cat = torch.cat(
                            [self.swa_v[l_idx].index_select(1, tail_slots), v], dim=1
                        )
                    else:
                        k_cat = k
                        v_cat = v

                    u = self._flash_attn_func(
                        q,
                        k_cat,
                        v_cat,
                        causal=True,
                        window_size=(w_keep, 0),
                        softmax_scale=float(attn.scaling),
                    )
                    self.swa_k[l_idx].index_copy_(1, write_slots, k[:, write_src_start:])
                    self.swa_v[l_idx].index_copy_(1, write_slots, v[:, write_src_start:])

                    u_flat = u.reshape(1, clen, -1) * torch.sigmoid(attn.gate_proj(h_norm))
                    attn_out = attn.o_proj(u_flat)
                else:
                    if self.sparse_mode:
                        mod = self.installed_global[l_idx]
                        base_attn = mod.base_attn
                        core = mod.hnsar_v3
                        q = base_attn.q_proj(h_norm).view(1, clen, self.num_q_heads, self.head_dim)
                        k = base_attn.k_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                        v = base_attn.v_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                        scale_f = float(
                            getattr(base_attn, "qk_scale_factor", core.config.qk_scale_factor)
                        )
                        q = base_attn.qk_norm(q) * scale_f
                        k = base_attn.qk_norm(k)

                        # Direct zero-copy write into pre-allocated static Global KV buffer:
                        self.glob_k[l_idx][:, q0:q1].copy_(k)
                        self.glob_v[l_idx][:, q0:q1].copy_(v)

                        gate_flat = torch.sigmoid(base_attn.gate_proj(h_norm))

                        sess = self.kv_sessions[l_idx]
                        sess.append(
                            h_norm,
                            k.transpose(1, 2),
                            v.transpose(1, 2),
                            core,
                        )
                        chunk_plan = compute_hnsar_v3_budget_plan(
                            seq_len=q1,
                            budget_cap=self.budget_cap,
                            budget_ratio=core.config.budget_ratio,
                            enable_cmp=self.enable_cmp,
                            bg_version=self.bg_version,
                            bg_budget_ratio=self.bg_budget_ratio,
                            fractional_min_budget=core.config.fractional_min_budget,
                            fractional_hard_cap=core.config.fractional_hard_cap,
                        )
                        if chunk_plan.is_dense_passthrough:
                            # Skip q_idx, q_norm, head_w, and BHSD transpose overhead during <= budget prefill!
                            u = self._flash_attn_func(
                                q,
                                self.glob_k[l_idx][:, :q1],
                                self.glob_v[l_idx][:, :q1],
                                causal=True,
                                softmax_scale=float(core.config.sm_scale),
                            )
                            u_flat = u.reshape(1, clen, -1) * gate_flat
                            attn_out = base_attn.o_proj(u_flat)
                        else:
                            gate_bhsd = gate_flat.view(
                                1, clen, self.num_q_heads, self.head_dim
                            ).transpose(1, 2)
                            res = core.forward_prefill(
                                hidden_states_q=h_norm,
                                hidden_states_k=h_norm,
                                q_tilde_bhsd=q.transpose(1, 2),
                                k_tilde_bhsd=self.glob_k[l_idx][:, :q1].transpose(1, 2),
                                v_bhsd=self.glob_v[l_idx][:, :q1].transpose(1, 2),
                                gate_bhsd=gate_bhsd,
                                budget_cap=self.budget_cap,
                                enable_cmp=self.enable_cmp,
                                bg_version=self.bg_version,
                                bg_budget_ratio=self.bg_budget_ratio,
                                summary_kv_mode=self.index_cache_mode,
                                kv_session=sess,
                                q_offset=q0,
                                session_already_updated=True,
                            )
                            u_flat = res.u_fused.transpose(1, 2).reshape(1, clen, -1).contiguous()
                            attn_out = base_attn.o_proj(u_flat * gate_flat)
                    else:
                        attn = getattr(layer.self_attn, "base_attn", layer.self_attn)
                        q = attn.q_proj(h_norm).view(1, clen, self.num_q_heads, self.head_dim)
                        k = attn.k_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                        v = attn.v_proj(h_norm).view(1, clen, self.num_kv_heads, self.head_dim)
                        q = attn.qk_norm(q) * float(attn.qk_scale_factor)
                        k = attn.qk_norm(k)

                        # Direct zero-copy write into pre-allocated static Global KV buffer:
                        self.glob_k[l_idx][:, q0:q1].copy_(k)
                        self.glob_v[l_idx][:, q0:q1].copy_(v)

                        u = self._flash_attn_func(
                            q,
                            self.glob_k[l_idx][:, :q1],
                            self.glob_v[l_idx][:, :q1],
                            causal=True,
                            softmax_scale=float(attn.scaling),
                        )
                        u_flat = u.reshape(1, clen, -1) * torch.sigmoid(attn.gate_proj(h_norm))
                        attn_out = attn.o_proj(u_flat)

                h = residual + layer.post_attention_layernorm(attn_out)
                res2 = h
                h_mlp = layer.pre_feedforward_layernorm(h)
                h = res2 + layer.post_feedforward_layernorm(layer.mlp(h_mlp))

            if q1 == seq_len:
                last_hidden = self.model.text_model.norm(h[:, -1:, :])

        assert last_hidden is not None
        logits = self.model.forward_logits_from_hidden(last_hidden, logits_to_keep=1)
        first_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        return first_tok, seq_len

    @torch.no_grad()
    def _decode_one_token_static(self) -> None:
        """Single-token 52-layer forward + lm_head + argmax + state increment (100% CUDAGraph-safe)."""
        h = self.model.text_model.embed_tokens(self.token_id_gpu)  # [1, 1, hidden]
        cos_t = self.cos_table.index_select(0, self.pos_i64_gpu).view(1, 1, 1, self.head_dim)
        sin_t = self.sin_table.index_select(0, self.pos_i64_gpu).view(1, 1, 1, self.head_dim)

        for l_idx in range(self.num_layers):
            layer = self.model.text_model.layers[l_idx]
            residual = h
            h_norm = layer.input_layernorm(h)

            if not self.is_global_layer[l_idx]:
                attn = layer.self_attn
                q = attn.q_proj(h_norm).view(1, 1, self.num_q_heads, self.head_dim)
                k = attn.k_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                v = attn.v_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                q = attn.qk_norm(q) * float(attn.qk_scale_factor)
                k = attn.qk_norm(k)
                q = q * cos_t + self._rotate_half(q) * sin_t
                k = k * cos_t + self._rotate_half(k) * sin_t

                self.swa_k[l_idx].index_copy_(1, self.swa_slot_gpu, k)
                self.swa_v[l_idx].index_copy_(1, self.swa_slot_gpu, v)
                u = self._flash_attn_with_kvcache(
                    q,
                    self.swa_k[l_idx],
                    self.swa_v[l_idx],
                    cache_seqlens=self.swa_len_gpu,
                    causal=False,
                    softmax_scale=float(attn.scaling),
                )
                u_flat = u.reshape(1, 1, -1) * torch.sigmoid(attn.gate_proj(h_norm))
                attn_out = attn.o_proj(u_flat)
            else:
                if self.sparse_mode:
                    mod = self.installed_global[l_idx]
                    base_attn = mod.base_attn
                    core = mod.hnsar_v3
                    q = base_attn.q_proj(h_norm).view(1, 1, self.num_q_heads, self.head_dim)
                    k = base_attn.k_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                    v = base_attn.v_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                    scale_f = float(
                        getattr(base_attn, "qk_scale_factor", core.config.qk_scale_factor)
                    )
                    q = base_attn.qk_norm(q) * scale_f
                    k = base_attn.qk_norm(k)

                    self.glob_k[l_idx].index_copy_(1, self.pos_i64_gpu, k)
                    self.glob_v[l_idx].index_copy_(1, self.pos_i64_gpu, v)

                    gate_flat = torch.sigmoid(base_attn.gate_proj(h_norm))
                    q_idx_4d, k_idx_raw, hw_3d = core.indexer.project_qkh_fused_tokens(h_norm)

                    sess = self.kv_sessions[l_idx]
                    self._run_triton_sparse_decode(
                        query=q.squeeze(1),
                        gate_sig=gate_flat.view(1, self.num_q_heads, self.head_dim),
                        q_idx=q_idx_4d,
                        k_idx_raw=k_idx_raw,
                        head_w=hw_3d,
                        k_pages=self.glob_k[l_idx].transpose(1, 2),
                        v_pages=self.glob_v[l_idx].transpose(1, 2),
                        seq_lens=self.seq_len_gpu,
                        block_table=None,
                        slot_mapping=None,
                        output=self.sparse_u_buf,
                        idx_partial_sum=self.idx_partial_sums[l_idx],
                        idx_k_sub4=sess.idx_k_sub4_cache,
                        k_norm_weight=core.indexer.k_norm.weight,
                        budget_cap=self.budget_cap,
                        budget_ratio=None,
                        frac_min_budget=core.config.fractional_min_budget,
                        frac_hard_cap=core.config.fractional_hard_cap,
                        enable_cmp=self.enable_cmp,
                        bg_version=self.bg_version,
                        bg_budget_ratio=self.bg_budget_ratio,
                        norm_eps=float(getattr(core.indexer.k_norm, "eps", 1e-5)),
                        blk64_k_cmp=sess.k_cmp64_cache if self.enable_cmp else None,
                        blk64_v_cmp=sess.v_cmp64_cache if self.enable_cmp else None,
                        blk64_ek=(
                            sess.e_k64_cache
                            if (self.enable_cmp and self.bg_version == "v2")
                            else None
                        ),
                        blk64_tag=None,
                        cmp_pack=self.cmp_packs[l_idx],
                        bg_v2_config=(
                            core.bg_v2.config
                            if (self.enable_cmp and self.bg_version == "v2")
                            else None
                        ),
                        scratch=self._decode_scratch,
                        is_paged=False,
                        output_lse=None,
                    )
                    u_flat = self.sparse_u_buf.reshape(1, 1, -1) * gate_flat
                    attn_out = base_attn.o_proj(u_flat)
                else:
                    attn = getattr(layer.self_attn, "base_attn", layer.self_attn)
                    q = attn.q_proj(h_norm).view(1, 1, self.num_q_heads, self.head_dim)
                    k = attn.k_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                    v = attn.v_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim)
                    q = attn.qk_norm(q) * float(attn.qk_scale_factor)
                    k = attn.qk_norm(k)

                    u = self._flash_attn_with_kvcache(
                        q,
                        self.glob_k[l_idx],
                        self.glob_v[l_idx],
                        k=k,
                        v=v,
                        cache_seqlens=self.pos_i32_gpu,
                        causal=True,
                        softmax_scale=float(attn.scaling),
                    )
                    u_flat = u.reshape(1, 1, -1) * torch.sigmoid(attn.gate_proj(h_norm))
                    attn_out = attn.o_proj(u_flat)

            h = residual + layer.post_attention_layernorm(attn_out)
            res2 = h
            h_mlp = layer.pre_feedforward_layernorm(h)
            h = res2 + layer.post_feedforward_layernorm(layer.mlp(h_mlp))

        h_final = self.model.text_model.norm(h)
        raw_logits = self.model.lm_head(h_final)
        scaled = raw_logits * float(self.model.output_multiplier)
        softcap = float(self.model.final_logit_softcapping)
        if softcap > 0.0:
            scaled = torch.tanh(scaled / softcap) * softcap
        self.last_logits_gpu.copy_(scaled)

        next_tok = scaled[:, -1:, :].argmax(dim=-1)
        self.token_id_gpu.copy_(next_tok)
        self.pos_i32_gpu.add_(1)
        self.pos_i64_gpu.add_(1)
        self.seq_len_gpu.add_(1)
        self.swa_slot_gpu.copy_(self.pos_i64_gpu & self.swa_mask)
        self.swa_len_gpu.copy_(torch.clamp_max(self.seq_len_gpu, self.sliding_window))

    @torch.no_grad()
    def _set_decode_state(self, first_token_id: int, prompt_len: int) -> None:
        self.token_id_gpu.fill_(int(first_token_id))
        self.pos_i32_gpu.fill_(int(prompt_len))
        self.pos_i64_gpu.fill_(int(prompt_len))
        self.seq_len_gpu.fill_(int(prompt_len) + 1)
        self.swa_slot_gpu.fill_(int(prompt_len) & self.swa_mask)
        self.swa_len_gpu.fill_(min(int(prompt_len) + 1, self.sliding_window))
        if self.sparse_mode:
            for l_idx in self.global_layer_indices:
                sess = self.kv_sessions[l_idx]
                if sess.tail_sub4_len > 0:
                    self.idx_partial_sums[l_idx].copy_(
                        sess.tail_idx_k_raw[:, :, : sess.tail_sub4_len, :].sum(dim=2)
                    )
                else:
                    self.idx_partial_sums[l_idx].zero_()

    @torch.no_grad()
    def capture_decode_graph(self, *, warmup_pos: int = 8192) -> None:
        """Warm up all Triton/FlashAttention kernels and capture ONE reusable 52-layer CUDAGraph."""
        self._graph = None
        wpos = min(max(64, int(warmup_pos)), self.max_seq_len - 16)
        self._set_decode_state(1, wpos)

        torch.cuda.synchronize(self.device)
        with torch.cuda.stream(self._graph_stream):
            for _ in range(3):
                self._decode_one_token_static()
        torch.cuda.synchronize(self.device)

        self._set_decode_state(1, wpos)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._graph_stream):
            self._decode_one_token_static()
        torch.cuda.synchronize(self.device)
        self._graph = graph

    @torch.no_grad()
    def decode_truncated(
        self,
        first_token_id: int,
        prompt_len: int,
        *,
        warmup_tokens: int = 3,
        timed_tokens: int = 32,
    ) -> tuple[float, float, int]:
        """Execute strictly truncated CUDAGraph decode (`warmup_tokens + timed_tokens`) -> `(tps, tpot_ms, last_tok)`."""
        if self._graph is None:
            self.capture_decode_graph()
        assert self._graph is not None
        if prompt_len + warmup_tokens + timed_tokens + 1 >= self.max_seq_len:
            raise OverflowError(
                f"Static KV capacity exceeded: {prompt_len} + {warmup_tokens + timed_tokens} >= {self.max_seq_len}"
            )

        self._set_decode_state(first_token_id, prompt_len)
        torch.cuda.synchronize(self.device)
        for _ in range(int(warmup_tokens)):
            self._graph.replay()
        torch.cuda.synchronize(self.device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(int(timed_tokens)):
            self._graph.replay()
        ev1.record()
        torch.cuda.synchronize(self.device)

        elapsed_ms = float(ev0.elapsed_time(ev1))
        tpot_ms = elapsed_ms / float(max(1, int(timed_tokens)))
        tps = 1000.0 / max(1e-6, tpot_ms)
        last_tok = int(self.token_id_gpu.item())
        return tps, tpot_ms, last_tok


# Clean public NoPE-Indexer aliases (100% backward compatible):
attach_nope_indexer_to_model = attach_phase3_indexer_to_model
set_nope_indexer_runtime_params = set_phase3_indexer_runtime_params
release_nope_indexer_caches = release_phase3_indexer_caches
