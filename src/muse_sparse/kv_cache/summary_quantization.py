"""Unit-scale NVFP4 (`FP4_E2M1 x FP8_E4M3`, `block_size=16`), GGML `Q4_0` (`block_size=32`), & FP8_E4M3 summary/indexer cache quantization.

Because post-RMSNorm 4-token sub-block indexer keys ``k_bar_u^{idx,(g)}`` (`d_idx = 128`) have unit
coordinate RMS (`~1.0`) — identical to ``Muse-Glimmer``'s ``qk_norm`` keys — 4-bit block quantization
compresses each 128-dim summary vector from:

* ``bfloat16``: ``256 B`` (`128 x 2 B`)
* ``fp8_e4m3``: ``132 B`` (`128 x 1 B` FP8 E4M3FN + `4 B` FP32 per-vector scale; ``1.939x`` smaller)
* ``nvfp4``:    ``72 B``  (`64 B` packed FP4 E2M1 `uint8` + `8 B` `float8_e4m3fn` group-16 scales;
  ``3.556x`` smaller than BF16!)
* ``q4_0``:     ``72 B``  (standard ``GGML_TYPE_Q4_0``: four 32-element blocks of `2 B` FP16 delta
  + `16 B` packed int4 = `18 B / 32 elems` = ``72 B`` per 128-dim vector; ``3.556x`` smaller!)

Across all 13 Global NoPE layers (`H_k = 2`, 4-token sub-blocks):
* At ``1M`` (`1,048,576`) tokens: ``1.625 GiB`` (BF16) -> ``0.457 GiB`` (`nvfp4` / `q4_0`)
* At ``128k`` (`131,072`) tokens: ``208.0 MiB`` (BF16) -> ``58.5 MiB`` (`nvfp4` / `q4_0`)

Provides exact pure-PyTorch CPU/CUDA reference quantize/dequantize with automatic FlashInfer
Blackwell fastpath when available on CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..runtime.env import ensure_runtime_path

ensure_runtime_path()

try:
    import flashinfer
except ImportError:
    flashinfer = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

import torch

SummaryKVMode = Literal["bfloat16", "fp8_e4m3", "nvfp4", "q4_0"]
IndexCacheMode = SummaryKVMode
SUPPORTED_SUMMARY_KV_MODES: tuple[SummaryKVMode, ...] = (
    "bfloat16",
    "fp8_e4m3",
    "nvfp4",
    "q4_0",
)

NVFP4_GROUP_SIZE: int = 16
Q4_0_BLOCK_SIZE: int = 32
FP4_E2M1_MAX: float = 6.0
FP8_E4M3_MAX: float = 448.0
FP8_E4M3_MIN_POS_SUBNORMAL: float = 2.0**-9  # 0.001953125


def normalize_summary_kv_mode(mode: str | None) -> SummaryKVMode:
    """Normalize summary/indexer cache quantization mode aliases to canonical ``SummaryKVMode``."""
    if mode is None:
        return "bfloat16"
    m = str(mode).strip().lower()
    if m in ("", "bf16", "bfloat16", "default"):
        return "bfloat16"
    if m in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "e4m3"):
        return "fp8_e4m3"
    if m in ("nvfp4", "fp4", "fp4_e2m1", "nvfp4_unit_scale", "fp4_index_cache"):
        return "nvfp4"
    if m in ("q4_0", "q4", "int4", "int4_q4_0", "int4_index_cache", "ggml_q4_0", "gguf_q4_0"):
        return "q4_0"
    raise ValueError(
        f"Unsupported summary_kv_mode={mode!r}; expected one of {SUPPORTED_SUMMARY_KV_MODES} "
        "or public aliases ('fp4', 'int4', 'fp8', 'bf16')."
    )


normalize_index_cache_mode = normalize_summary_kv_mode


def bytes_per_summary_vector(mode: SummaryKVMode, dim: int = 128) -> int:
    """Return exact storage footprint in bytes per ``dim``-element summary vector."""
    d = int(dim)
    m = normalize_summary_kv_mode(mode)
    if d <= 0 or d % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"Summary vector dim must be a positive multiple of {NVFP4_GROUP_SIZE}, got {d}"
        )
    if m == "q4_0":
        if d % Q4_0_BLOCK_SIZE != 0:
            raise ValueError(
                f"Q4_0 summary vector dim must be a positive multiple of {Q4_0_BLOCK_SIZE}, got {d}"
            )
        # GGML_TYPE_Q4_0: 18 B per 32-element block (16 B packed int4 + 2 B fp16 delta) = 72 B for dim=128
        return (d // 2) + (d // Q4_0_BLOCK_SIZE) * 2
    if m == "bfloat16":
        return d * 2
    if m == "fp8_e4m3":
        return d + 4
    # nvfp4: d/2 packed uint8 + d/16 float8_e4m3fn scales = 72 B for dim=128
    return (d // 2) + (d // NVFP4_GROUP_SIZE)


def estimate_indexer_cache_bytes(
    seq_len: int,
    *,
    mode: SummaryKVMode = "q4_0",
    num_global_layers: int = 13,
    num_kv_heads: int = 2,
    subblock_size: int = 4,
    indexer_head_dim: int = 128,
) -> dict[str, float | int | str]:
    """Compute exact total indexer 4-token sub-block key cache size across all Global NoPE layers."""
    n_sub = (int(seq_len) + int(subblock_size) - 1) // int(subblock_size)
    bpv = bytes_per_summary_vector(mode, dim=indexer_head_dim)
    bf16_bpv = bytes_per_summary_vector("bfloat16", dim=indexer_head_dim)
    per_layer_bytes = n_sub * int(num_kv_heads) * bpv
    total_bytes = int(num_global_layers) * per_layer_bytes
    bf16_total_bytes = int(num_global_layers) * n_sub * int(num_kv_heads) * bf16_bpv
    return {
        "mode": normalize_summary_kv_mode(mode),
        "seq_len": int(seq_len),
        "num_subblocks": n_sub,
        "bytes_per_vector": bpv,
        "per_layer_bytes": per_layer_bytes,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / float(1024**2), 4),
        "total_gib": round(total_bytes / float(1024**3), 6),
        "compression_vs_bf16": round(bf16_total_bytes / float(max(1, total_bytes)), 4),
    }


def _can_use_flashinfer_nvfp4(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda or flashinfer is None:
        return False
    if not (
        hasattr(flashinfer, "nvfp4_kv_quantize")
        and hasattr(flashinfer, "nvfp4_kv_dequantize")
    ):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(tensor.device)
        return major >= 10  # Blackwell (sm_100 / sm_120) native NVFP4 fastpath
    except Exception:  # noqa: BLE001
        return False


_UNIT_SCALE_TENSORS: dict[torch.device, torch.Tensor] = {}


def _get_device_unit_scale(device: torch.device) -> torch.Tensor:
    """Return a cached device-resident scalar `1.0` tensor (0 H2D syncs, CUDAGraph-safe)."""
    key = torch.device(device)
    cached = _UNIT_SCALE_TENSORS.get(key)
    if cached is None:
        cached = torch.ones((), dtype=torch.float32, device=key)
        _UNIT_SCALE_TENSORS[key] = cached
    return cached


def quantize_nvfp4_unit_scale(
    x: torch.Tensor,
    *,
    use_flashinfer: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., D]`` (`D % 16 == 0`) into unit-scale NVFP4 ``(packed_u8, scales_fp8)``.

    Uses ``global_scale = 1.0`` and ``group_size = 16``:
    * ``packed_u8``: ``[..., D // 2] uint8`` (low nibble = even index, high nibble = odd index)
    * ``scales_fp8``: ``[..., D // 16] float8_e4m3fn``
    """
    if x.ndim < 1:
        raise ValueError(f"Expected >=1D tensor, got shape {tuple(x.shape)}")
    dim = int(x.shape[-1])
    if dim % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"Last dimension {dim} must be divisible by NVFP4_GROUP_SIZE={NVFP4_GROUP_SIZE}."
        )
    lead_shape = x.shape[:-1]
    n_rows = int(x.numel() // dim)
    if n_rows == 0:
        return (
            torch.empty((*lead_shape, dim // 2), dtype=torch.uint8, device=x.device),
            torch.empty(
                (*lead_shape, dim // NVFP4_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                device=x.device,
            ),
        )

    if use_flashinfer and _can_use_flashinfer_nvfp4(x):
        unit_scale = _get_device_unit_scale(x.device)
        x_2d = x.reshape(n_rows, dim).to(torch.bfloat16).contiguous()
        packed_2d, scale_u8_2d = flashinfer.nvfp4_kv_quantize(x_2d, unit_scale)
        return (
            packed_2d.view(*lead_shape, dim // 2),
            scale_u8_2d.view(torch.float8_e4m3fn).view(
                *lead_shape, dim // NVFP4_GROUP_SIZE
            ),
        )

    # Pure-PyTorch bit-exact IEEE FP4 E2M1 round-to-nearest-even reference (CPU & CUDA):
    x_grp = x.float().reshape(n_rows, dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    amax = x_grp.abs().amax(dim=-1)  # [N, D//16]
    raw_scale = (amax / FP4_E2M1_MAX).clamp(min=0.0, max=FP8_E4M3_MAX)
    # Prevent non-zero tiny groups from collapsing to zero FP8 scale:
    raw_scale = torch.where(
        (amax > 0.0) & (raw_scale < FP8_E4M3_MIN_POS_SUBNORMAL),
        torch.full_like(raw_scale, FP8_E4M3_MIN_POS_SUBNORMAL),
        raw_scale,
    )
    scales_fp8 = raw_scale.to(torch.float8_e4m3fn)
    scale_eff = scales_fp8.float().unsqueeze(-1)  # [N, D//16, 1]

    scaled = torch.where(scale_eff > 0.0, x_grp / scale_eff, torch.zeros_like(x_grp))
    a = scaled.abs()

    # Exact IEEE E2M1 round-to-nearest-even onto {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    mag = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a > 5.00).to(torch.uint8)
    )
    sign_bit = ((scaled < 0.0) & (mag > 0)).to(torch.uint8) << 3
    codes = (sign_bit | mag).reshape(n_rows, dim)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return (
        packed.view(*lead_shape, dim // 2),
        scales_fp8.contiguous().view(*lead_shape, dim // NVFP4_GROUP_SIZE),
    )


def dequantize_nvfp4_unit_scale(
    packed_u8: torch.Tensor,
    scales_fp8: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    use_flashinfer: bool = True,
) -> torch.Tensor:
    """Bit-exact dequantization of unit-scale NVFP4 ``(packed_u8, scales_fp8)`` -> ``[..., D]``."""
    if packed_u8.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 packed_u8, got {packed_u8.dtype}")
    lead_shape = packed_u8.shape[:-1]
    half_dim = int(packed_u8.shape[-1])
    dim = half_dim * 2
    if dim % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"Unpacked dim {dim} must be divisible by {NVFP4_GROUP_SIZE}")
    n_rows = int(packed_u8.numel() // max(1, half_dim))
    if n_rows == 0:
        return torch.empty((*lead_shape, dim), dtype=out_dtype, device=packed_u8.device)

    sf_fp8 = (
        scales_fp8
        if scales_fp8.dtype == torch.float8_e4m3fn
        else scales_fp8.view(torch.float8_e4m3fn)
    )

    if use_flashinfer and _can_use_flashinfer_nvfp4(packed_u8):
        unit_scale = _get_device_unit_scale(packed_u8.device)
        deq_bf16 = flashinfer.nvfp4_kv_dequantize(
            packed_u8.reshape(n_rows, half_dim).contiguous(),
            sf_fp8.view(torch.uint8).reshape(n_rows, dim // NVFP4_GROUP_SIZE).contiguous(),
            unit_scale,
            output_dtype=torch.bfloat16,
        )
        return deq_bf16.to(out_dtype).view(*lead_shape, dim)

    # Bit-exact IEEE FP4 E2M1 -> FP8 E4M3FN isomorphism:
    # shifting (e2m1 & 0x7) << 2 with sign in bit 7 equals fp4_val * 2^-6 for all 16 codes!
    p2d = packed_u8.reshape(n_rows, half_dim)
    lo = ((p2d & 0x08) << 4) | ((p2d & 0x07) << 2)
    hi = (p2d & 0x80) | ((p2d & 0x70) >> 2)
    interleaved = torch.empty((n_rows, half_dim, 2), dtype=torch.uint8, device=packed_u8.device)
    interleaved[..., 0] = lo
    interleaved[..., 1] = hi
    vals_f32 = interleaved.view(torch.float8_e4m3fn).view(n_rows, dim).float()
    block_scales = (
        sf_fp8.reshape(n_rows, dim // NVFP4_GROUP_SIZE).float() * 64.0
    ).unsqueeze(-1)
    out = (vals_f32.view(n_rows, dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE) * block_scales).reshape(
        *lead_shape, dim
    )
    return out.to(out_dtype)


def quantize_fp8_e4m3_per_vector(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., D]`` into per-vector scaled ``FP8_E4M3FN`` (`128 B + 4 B` per 128-dim vec)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1)  # [...]
    scale = (amax / FP8_E4M3_MAX).clamp_min(1.0e-12)
    q_fp8 = (xf / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    return q_fp8.contiguous(), scale.to(torch.float32).contiguous()


def dequantize_fp8_e4m3_per_vector(
    q_fp8: torch.Tensor,
    scale_f32: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize per-vector scaled ``FP8_E4M3FN`` back to ``out_dtype``."""
    return (q_fp8.float() * scale_f32.float().unsqueeze(-1)).to(out_dtype)


if triton is not None:

    @triton.jit
    def _triton_quantize_q4_0_blocks_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        total_blocks,
        BLOCK_M: tl.constexpr,
    ):
        """Bit-exact GGML_TYPE_Q4_0 quantization across 32-element blocks on CUDA."""
        pid = tl.program_id(0)
        b_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        b_mask = b_offs < total_blocks
        idx32 = tl.arange(0, 32)
        x_b = tl.load(
            x_ptr + b_offs[:, None].to(tl.int64) * 32 + idx32[None, :],
            mask=b_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        abs_x = tl.abs(x_b)
        max_abs = tl.max(abs_x, axis=1, keep_dims=True)
        idx32_2d = idx32[None, :]
        first_idx = tl.min(tl.where(abs_x == max_abs, idx32_2d, 32), axis=1, keep_dims=True)
        signed_max = tl.sum(tl.where(idx32_2d == first_idx, x_b, 0.0), axis=1)

        d_f16 = (signed_max / -8.0).to(tl.float16)
        d_f32 = d_f16.to(tl.float32)[:, None]
        inv_d = tl.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
        q = tl.minimum(tl.maximum(tl.floor(x_b * inv_d + 8.5), 0.0), 15.0).to(tl.uint8)
        q_pairs = tl.trans(tl.reshape(q, (BLOCK_M, 2, 16)), (0, 2, 1))
        q_lo, q_hi = tl.split(q_pairs)
        packed = q_lo | (q_hi << 4)

        j16 = tl.arange(0, 16)
        tl.store(
            packed_ptr + b_offs[:, None].to(tl.int64) * 16 + j16[None, :],
            packed,
            mask=b_mask[:, None],
        )
        tl.store(scales_ptr + b_offs.to(tl.int64), d_f16, mask=b_mask)


def quantize_ggml_q4_0_summary(
    x: torch.Tensor,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., D]`` (`D % 32 == 0`) into exact ``GGML_TYPE_Q4_0`` ``(packed_u8, scales_f16)``.

    Matches ``llama.cpp`` ``quantize_row_q4_0_ref`` bit-for-bit per 32-element block:
    * Signed delta ``d = x[argmax(|x|)] / -8.0`` stored in IEEE ``float16`` (`2 B / 32 elems`)
    * 4-bit unsigned codes ``q = clamp(floor(x / d + 8.5), 0, 15)`` packed in GGML split-half
      nibble order: ``packed[j] = q[j] | (q[16 + j] << 4)`` (`16 B / 32 elems`)
    * Exact footprint: ``18 B / 32 elems`` = ``72 B`` per 128-dim vector (identical to ``nvfp4``).
    """
    if x.ndim < 1:
        raise ValueError(f"Expected >=1D tensor, got shape {tuple(x.shape)}")
    dim = int(x.shape[-1])
    if dim % Q4_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Last dimension {dim} must be divisible by Q4_0_BLOCK_SIZE={Q4_0_BLOCK_SIZE}."
        )
    lead_shape = x.shape[:-1]
    n_rows = int(x.numel() // dim)
    n_blocks = dim // Q4_0_BLOCK_SIZE
    if n_rows == 0:
        return (
            torch.empty((*lead_shape, dim // 2), dtype=torch.uint8, device=x.device),
            torch.empty((*lead_shape, n_blocks), dtype=torch.float16, device=x.device),
        )

    total_blocks = n_rows * n_blocks
    if use_triton and triton is not None and x.is_cuda and total_blocks >= 32:
        x_contig = x if x.is_contiguous() else x.contiguous()
        packed_out = torch.empty((*lead_shape, dim // 2), dtype=torch.uint8, device=x.device)
        scales_out = torch.empty((*lead_shape, n_blocks), dtype=torch.float16, device=x.device)
        block_m = 32
        _triton_quantize_q4_0_blocks_kernel[(triton.cdiv(total_blocks, block_m),)](
            x_contig,
            packed_out,
            scales_out,
            total_blocks,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return packed_out, scales_out

    x_blk = x.float().reshape(n_rows, n_blocks, Q4_0_BLOCK_SIZE)
    max_idx = x_blk.abs().argmax(dim=-1, keepdim=True)
    signed_max = torch.gather(x_blk, -1, max_idx).squeeze(-1)  # [N, n_blocks]
    d_f16 = (signed_max / -8.0).to(torch.float16)
    d_f32 = d_f16.float()
    inv_d = torch.where(d_f32 != 0.0, 1.0 / d_f32, torch.zeros_like(d_f32)).unsqueeze(-1)
    q = torch.clamp(torch.floor(x_blk * inv_d + 8.5), 0.0, 15.0).to(torch.uint8)
    packed = (q[..., :16] | (q[..., 16:] << 4)).reshape(*lead_shape, dim // 2).contiguous()
    return packed, d_f16.reshape(*lead_shape, n_blocks).contiguous()


def dequantize_ggml_q4_0_summary(
    packed_u8: torch.Tensor,
    scales_f16: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact ``GGML_TYPE_Q4_0`` dequantization of ``(packed_u8, scales_f16)`` -> ``[..., D]``."""
    if packed_u8.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 packed_u8, got {packed_u8.dtype}")
    lead_shape = packed_u8.shape[:-1]
    half_dim = int(packed_u8.shape[-1])
    dim = half_dim * 2
    if dim % Q4_0_BLOCK_SIZE != 0:
        raise ValueError(f"Unpacked dim {dim} must be divisible by {Q4_0_BLOCK_SIZE}")
    n_rows = int(packed_u8.numel() // max(1, half_dim))
    if n_rows == 0:
        return torch.empty((*lead_shape, dim), dtype=out_dtype, device=packed_u8.device)

    n_blocks = dim // Q4_0_BLOCK_SIZE
    p_blk = packed_u8.reshape(n_rows, n_blocks, 16)
    lo = (p_blk & 0x0F).to(torch.float32) - 8.0
    hi = (p_blk >> 4).to(torch.float32) - 8.0
    vals = torch.cat([lo, hi], dim=-1)  # [N, n_blocks, 32]
    d_f32 = scales_f16.reshape(n_rows, n_blocks, 1).float()
    out = (vals * d_f32).reshape(*lead_shape, dim)
    return out.to(out_dtype)


def quantize_dequantize_summary(
    x: torch.Tensor,
    mode: SummaryKVMode = "bfloat16",
    *,
    ste: bool = False,
    use_flashinfer: bool = True,
) -> torch.Tensor:
    """Round-trip ``x`` through the chosen summary quantization grid (with optional STE for training)."""
    m = normalize_summary_kv_mode(mode)
    if m == "bfloat16":
        q_deq = x.to(torch.bfloat16).to(x.dtype)
    elif m == "fp8_e4m3":
        q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(x.detach())
        q_deq = dequantize_fp8_e4m3_per_vector(q_fp8, s_f32, out_dtype=x.dtype)
    elif m == "q4_0":
        p_u8, s_f16 = quantize_ggml_q4_0_summary(x.detach())
        q_deq = dequantize_ggml_q4_0_summary(p_u8, s_f16, out_dtype=x.dtype)
    else:
        p_u8, s_fp8 = quantize_nvfp4_unit_scale(x.detach(), use_flashinfer=use_flashinfer)
        q_deq = dequantize_nvfp4_unit_scale(
            p_u8, s_fp8, out_dtype=x.dtype, use_flashinfer=use_flashinfer
        )
    if ste and x.requires_grad:
        return x + (q_deq - x).detach()
    return q_deq


@dataclass
class QuantizedSummaryStorageStats:
    """Memory accounting snapshot for a ``QuantizedSummaryTensor`` buffer."""

    mode: SummaryKVMode
    logical_shape: tuple[int, ...]
    nbytes: int
    bf16_equivalent_bytes: int

    @property
    def compression_ratio_vs_bf16(self) -> float:
        return float(self.bf16_equivalent_bytes) / float(max(1, self.nbytes))


class QuantizedSummaryTensor:
    """Pre-allocated summary/indexer cache tensor supporting ``bfloat16 | fp8_e4m3 | nvfp4 | q4_0``.

    Stores an arbitrary logical shape ``(*lead_shape, D)`` (with ``D % 16 == 0``, and ``D % 32 == 0``
    for ``q4_0``) directly in the requested compressed format and provides O(1) indexed writes/reads
    for both contiguous sequence caches (``[B, H_k, max_subblocks, D]``) and physical-block-indexed
    vLLM caches (``[num_blocks, H_k, 4, D]`` or ``[num_blocks, H_k, D]``).
    """

    def __init__(
        self,
        logical_shape: tuple[int, ...],
        *,
        mode: SummaryKVMode = "bfloat16",
        device: str | torch.device = "cpu",
    ) -> None:
        if len(logical_shape) < 1:
            raise ValueError(f"logical_shape must be >=1D, got {logical_shape}")
        dim = int(logical_shape[-1])
        self.mode: SummaryKVMode = normalize_summary_kv_mode(mode)
        if dim % NVFP4_GROUP_SIZE != 0:
            raise ValueError(
                f"Summary dim {dim} must be divisible by {NVFP4_GROUP_SIZE}."
            )
        if self.mode == "q4_0" and dim % Q4_0_BLOCK_SIZE != 0:
            raise ValueError(
                f"Q4_0 summary dim {dim} must be divisible by {Q4_0_BLOCK_SIZE}."
            )
        self.logical_shape: tuple[int, ...] = tuple(int(s) for s in logical_shape)
        self.lead_shape: tuple[int, ...] = self.logical_shape[:-1]
        self.dim: int = dim
        self.device = torch.device(device)

        if self.mode == "bfloat16":
            self.data = torch.zeros(
                self.logical_shape, dtype=torch.bfloat16, device=self.device
            )
            self.scales: torch.Tensor | None = None
        elif self.mode == "fp8_e4m3":
            self.data = torch.zeros(
                self.logical_shape, dtype=torch.float8_e4m3fn, device=self.device
            )
            self.scales = torch.ones(
                self.lead_shape, dtype=torch.float32, device=self.device
            )
        elif self.mode == "q4_0":
            self.data = torch.zeros(
                (*self.lead_shape, self.dim // 2), dtype=torch.uint8, device=self.device
            )
            self.scales = torch.zeros(
                (*self.lead_shape, self.dim // Q4_0_BLOCK_SIZE),
                dtype=torch.float16,
                device=self.device,
            )
        else:
            self.data = torch.zeros(
                (*self.lead_shape, self.dim // 2), dtype=torch.uint8, device=self.device
            )
            self.scales = torch.zeros(
                (*self.lead_shape, self.dim // NVFP4_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )

    @property
    def nbytes(self) -> int:
        total = int(self.data.numel() * self.data.element_size())
        if self.scales is not None:
            total += int(self.scales.numel() * self.scales.element_size())
        return total

    def stats(self) -> QuantizedSummaryStorageStats:
        bf16_bytes = 2
        for s in self.logical_shape:
            bf16_bytes *= int(s)
        return QuantizedSummaryStorageStats(
            mode=self.mode,
            logical_shape=self.logical_shape,
            nbytes=self.nbytes,
            bf16_equivalent_bytes=bf16_bytes,
        )

    def zero_(self) -> None:
        self.data.zero_()
        if self.scales is not None:
            if self.mode == "fp8_e4m3":
                self.scales.fill_(1.0)
            else:
                self.scales.zero_()

    @torch.no_grad()
    def copy_prefix_from(
        self, src: "QuantizedSummaryTensor", dim: int, count: int
    ) -> None:
        """Bit-exact copy of the first ``count`` entries along leading dim ``dim`` from ``src``."""
        c = int(count)
        if c <= 0:
            return
        if src.mode != self.mode or src.dim != self.dim:
            raise ValueError(
                f"Incompatible QuantizedSummaryTensor copy: src=({src.mode}, {src.dim}) vs dst=({self.mode}, {self.dim})"
            )
        d = dim if dim >= 0 else len(self.logical_shape) + dim
        if d < 0 or d >= len(self.lead_shape):
            raise ValueError(f"Invalid leading dim {dim} for shape {self.logical_shape}")
        slc = tuple(slice(0, c) if i == d else slice(None) for i in range(len(self.lead_shape)))
        self.data[slc].copy_(src.data[slc].to(device=self.device))
        if self.scales is not None and src.scales is not None:
            self.scales[slc].copy_(src.scales[slc].to(device=self.device))

    @torch.no_grad()
    def write_index(self, idx: Any, values: torch.Tensor) -> None:
        """Quantize and store ``values`` at arbitrary leading slice/index ``idx``."""
        if int(values.shape[-1]) != self.dim:
            raise ValueError(
                f"Expected trailing dim {self.dim}, got {tuple(values.shape)}"
            )
        vals = values.to(device=self.device)
        if self.mode == "bfloat16":
            self.data[idx] = vals.to(torch.bfloat16)
            return
        if self.mode == "fp8_e4m3":
            assert self.scales is not None
            q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(vals)
            self.data[idx] = q_fp8
            self.scales[idx] = s_f32
            return
        if self.mode == "q4_0":
            assert self.scales is not None
            p_u8, s_f16 = quantize_ggml_q4_0_summary(vals)
            self.data[idx] = p_u8
            self.scales[idx] = s_f16
            return
        assert self.scales is not None
        p_u8, s_fp8 = quantize_nvfp4_unit_scale(vals)
        self.data[idx] = p_u8
        self.scales[idx] = s_fp8

    @torch.no_grad()
    def index_copy_(self, dim: int, index: torch.Tensor, values: torch.Tensor) -> None:
        """In-place quantized ``index_copy_`` along any leading dimension ``dim``."""
        if dim < 0:
            dim = len(self.logical_shape) + dim
        if dim >= len(self.lead_shape):
            raise ValueError(f"Cannot index_copy_ along vector dim {dim}")
        idx = index.to(device=self.device, dtype=torch.long)
        vals = values.to(device=self.device)
        if self.mode == "bfloat16":
            self.data.index_copy_(dim, idx, vals.to(torch.bfloat16))
            return
        if self.mode == "fp8_e4m3":
            assert self.scales is not None
            q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(vals)
            self.data.view(torch.uint8).index_copy_(dim, idx, q_fp8.view(torch.uint8))
            self.scales.index_copy_(dim, idx, s_f32)
            return
        if self.mode == "q4_0":
            assert self.scales is not None
            p_u8, s_f16 = quantize_ggml_q4_0_summary(vals)
            self.data.index_copy_(dim, idx, p_u8)
            self.scales.index_copy_(dim, idx, s_f16)
            return
        assert self.scales is not None
        p_u8, s_fp8 = quantize_nvfp4_unit_scale(vals)
        self.data.index_copy_(dim, idx, p_u8)
        self.scales.view(torch.uint8).index_copy_(dim, idx, s_fp8.view(torch.uint8))

    def read_index(
        self,
        idx: Any = slice(None),
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Dequantize and return ``out_dtype`` values at arbitrary leading slice/index ``idx``."""
        if self.mode == "bfloat16":
            return self.data[idx].to(out_dtype)
        if self.mode == "fp8_e4m3":
            assert self.scales is not None
            return dequantize_fp8_e4m3_per_vector(
                self.data[idx], self.scales[idx], out_dtype=out_dtype
            )
        if self.mode == "q4_0":
            assert self.scales is not None
            return dequantize_ggml_q4_0_summary(
                self.data[idx], self.scales[idx], out_dtype=out_dtype
            )
        assert self.scales is not None
        return dequantize_nvfp4_unit_scale(
            self.data[idx], self.scales[idx], out_dtype=out_dtype
        )

    def index_select(
        self,
        dim: int,
        index: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Gather along leading dimension ``dim`` and dequantize strictly the gathered rows."""
        if dim < 0:
            dim = len(self.logical_shape) + dim
        if dim >= len(self.lead_shape):
            raise ValueError(f"Cannot index_select along vector dim {dim}")
        idx = index.to(device=self.device, dtype=torch.long)
        if self.mode == "bfloat16":
            return self.data.index_select(dim, idx).to(out_dtype)
        if self.mode == "fp8_e4m3":
            assert self.scales is not None
            return dequantize_fp8_e4m3_per_vector(
                self.data.index_select(dim, idx),
                self.scales.index_select(dim, idx),
                out_dtype=out_dtype,
            )
        if self.mode == "q4_0":
            assert self.scales is not None
            return dequantize_ggml_q4_0_summary(
                self.data.index_select(dim, idx),
                self.scales.index_select(dim, idx),
                out_dtype=out_dtype,
            )
        assert self.scales is not None
        return dequantize_nvfp4_unit_scale(
            self.data.index_select(dim, idx),
            self.scales.index_select(dim, idx),
            out_dtype=out_dtype,
        )
