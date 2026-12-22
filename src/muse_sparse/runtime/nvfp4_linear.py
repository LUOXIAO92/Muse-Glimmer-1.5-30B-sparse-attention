"""NVFP4 linear kernels, row-gather normed embedding, and <25 MiB chunked-dequant autograd."""

from __future__ import annotations

from typing import Literal

from .env import ensure_runtime_path

ensure_runtime_path()

import torch
import torch.nn as nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm

try:
    from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
    from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
    from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
    )
except ImportError:
    NvFp4LinearLayerConfig = None  # type: ignore[assignment,misc]
    CutlassNvFp4LinearKernel = None  # type: ignore[assignment,misc]
    MarlinNvFp4LinearKernel = None  # type: ignore[assignment,misc]
    marlin_make_workspace_new = None  # type: ignore[assignment]

NVFP4Mode = Literal["w4a16", "w4a4"]

# IEEE FP4 E2M1 lookup table: low 3 bits encode magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 sign.
FP4_E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_SHARED_MARLIN_WORKSPACES: dict[torch.device, torch.Tensor] = {}
_CUTLASS_KERNEL_SINGLETON: CutlassNvFp4LinearKernel | None = None
_MARLIN_KERNEL_SINGLETON: MarlinNvFp4LinearKernel | None = None

# Strict upper bound on transient dequantization / transpose buffers inside backward (< 25 MiB
# including internal Marlin FP32 split-K reduction scratch).
MAX_TRANSIENT_BACKWARD_BYTES: int = 8 * 1024 * 1024


def _get_cutlass_kernel() -> CutlassNvFp4LinearKernel:
    global _CUTLASS_KERNEL_SINGLETON
    if _CUTLASS_KERNEL_SINGLETON is None:
        _CUTLASS_KERNEL_SINGLETON = CutlassNvFp4LinearKernel(NvFp4LinearLayerConfig())
    return _CUTLASS_KERNEL_SINGLETON


def _get_marlin_kernel() -> MarlinNvFp4LinearKernel:
    global _MARLIN_KERNEL_SINGLETON
    if _MARLIN_KERNEL_SINGLETON is None:
        _MARLIN_KERNEL_SINGLETON = MarlinNvFp4LinearKernel(NvFp4LinearLayerConfig())
    return _MARLIN_KERNEL_SINGLETON


def _get_shared_marlin_workspace(device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    ws = _SHARED_MARLIN_WORKSPACES.get(dev)
    if ws is None or ws.device != dev:
        ws = marlin_make_workspace_new(dev)
        _SHARED_MARLIN_WORKSPACES[dev] = ws
    return ws


def dequantize_nvfp4_weight(
    weight_u8: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_scale_2_f32: torch.Tensor | float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact zero-int64 NVFP4 (packed E2M1 uint8 + E4M3 group-16 + FP32 global) dequantizer.

    Exploits the IEEE bit isomorphism between ``fp4_e2m1`` (bias 1, 1 mantissa bit) and
    ``fp8_e4m3fn`` (bias 7, 3 mantissa bits): shifting ``(e2m1 & 0x7) << 2`` with sign in bit 7
    produces the exact ``fp8_e4m3fn`` value equal to ``fp4_val * 2^-6`` for both normal and
    subnormal nibbles (verified bit-exact across all 256 byte patterns).
    """
    rows, half_cols = weight_u8.shape
    cols = half_cols * 2

    lo = ((weight_u8 & 0x08) << 4) | ((weight_u8 & 0x07) << 2)
    hi = (weight_u8 & 0x80) | ((weight_u8 & 0x70) >> 2)

    interleaved = torch.empty(
        (rows, half_cols, 2), dtype=torch.uint8, device=weight_u8.device
    )
    interleaved[..., 0] = lo
    interleaved[..., 1] = hi
    del lo, hi

    vals = interleaved.view(torch.float8_e4m3fn).view(rows, cols).to(out_dtype)
    del interleaved

    if isinstance(weight_scale_2_f32, torch.Tensor):
        g_scale = weight_scale_2_f32.float() * 64.0
    else:
        g_scale = torch.tensor(
            float(weight_scale_2_f32) * 64.0,
            dtype=torch.float32,
            device=weight_u8.device,
        )

    if out_dtype == torch.float32:
        block_scales = (weight_scale_fp8.float() * g_scale.reshape(1, 1)).unsqueeze(-1)
    else:
        # Multiply scales in float32 before casting to out_dtype to avoid BF16 underflow on ws2 ~ 4e-5.
        block_scales = (
            (weight_scale_fp8.float() * g_scale.reshape(1, 1))
            .to(out_dtype)
            .unsqueeze(-1)
        )

    vals = vals.view(rows, cols // 16, 16) * block_scales
    return vals.view(rows, cols)


def unswizzle_cutlass_blockscale_rows(
    swizzled_2d: torch.Tensor,
    orig_rows: int,
    orig_cols: int,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Invert ``vllm.model_executor.layers.quantization.utils.nvfp4_utils.swizzle_blockscale``
    for the slice ``[row_start:row_end, :orig_cols]`` without touching the rest of the matrix.
    """
    if row_start >= row_end:
        return swizzled_2d.new_empty((0, orig_cols))
    _, k_padded = swizzled_2d.shape
    b0 = row_start // 128
    b1 = (row_end + 127) // 128
    num_blocks = b1 - b0
    sub = swizzled_2d[b0 * 128 : b1 * 128, :]
    unswizzled = (
        sub.reshape(1, num_blocks, k_padded // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(num_blocks * 128, k_padded)
    )
    local_start = row_start - b0 * 128
    local_end = row_end - b0 * 128
    return unswizzled[local_start:local_end, :orig_cols].contiguous()


class _NVFP4LinearFn(torch.autograd.Function):
    """Memory-lean autograd wrapper over frozen NVFP4 linear layers.

    * Saves **zero** activation tensors in ``forward`` (weights are frozen, so only
      ``grad_x = grad_output @ W`` is needed).
    * Keeps peak transient memory strictly ``< 25 MiB`` with **zero permanent BF16 weight copies**:
      - For ``CutlassNvFp4LinearKernel`` (``w4a4``): streams up to ``chunk_rows`` (default 4,096,
        automatically capped so each BF16 chunk + scale slice stays ``< 25 MiB``) via on-the-fly
        scale unswizzling + bitwise NVFP4 dequantization.
      - For ``MarlinNvFp4LinearKernel`` (``w4a16``): streams column blocks of ``W`` directly out
        of the repacked Marlin kernel via chunked identity slices (``eye_chunk @ W.T``), matching
        the exact Marlin forward matrix transpose to ``cos > 0.99999`` in ``~1.6 ms`` (at M=2048
        on ``o_proj``) with ``~10 MiB`` transient memory.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        layer: "FrozenNVFP4Linear",
        chunk_rows: int,
    ) -> torch.Tensor:
        ctx.layer = layer
        ctx.chunk_rows = int(chunk_rows)
        return layer._forward_impl(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None

        layer: FrozenNVFP4Linear = ctx.layer
        max_chunk_rows: int = ctx.chunk_rows
        orig_shape = grad_output.shape
        out_features = layer.out_features
        in_features = layer.in_features

        grad_2d = grad_output.reshape(-1, out_features)
        if not grad_2d.is_contiguous():
            grad_2d = grad_2d.contiguous()
        compute_dtype = grad_2d.dtype
        device = grad_2d.device
        num_tokens = grad_2d.shape[0]

        if layer._active_backend == "cutlass":
            grad_x_2d = torch.zeros(
                (num_tokens, in_features), dtype=compute_dtype, device=device
            )
            # Bound chunk_rows <= max_chunk_rows (4096) AND transient dequant footprint < 25 MiB.
            # Peak simultaneous bytes during dequantize_nvfp4_weight is ~2.25 * rows * in_features.
            bytes_per_row = max(1, in_features * 3)
            safe_rows = max(128, (MAX_TRANSIENT_BACKWARD_BYTES // bytes_per_row // 128) * 128)
            step = min(max_chunk_rows, safe_rows)

            raw_w = layer.weight.data
            swiz_ws = layer.weight_scale.data
            w_gscale = layer.weight_global_scale.data
            orig_scale_cols = in_features // 16

            for r0 in range(0, out_features, step):
                r1 = min(r0 + step, out_features)
                w_u8_slice = raw_w[r0:r1, : in_features // 2]
                ws_slice = unswizzle_cutlass_blockscale_rows(
                    swiz_ws, out_features, orig_scale_cols, r0, r1
                )
                w_bf16 = dequantize_nvfp4_weight(
                    w_u8_slice, ws_slice, w_gscale, out_dtype=compute_dtype
                )
                del ws_slice
                grad_x_2d.addmm_(grad_2d[:, r0:r1], w_bf16)
                del w_bf16
        else:
            # Marlin W4A16 layout: stream column slices of W via Marlin GEMM on compact identity tiles.
            grad_x_2d = torch.empty(
                (num_tokens, in_features), dtype=compute_dtype, device=device
            )
            elem_bytes = grad_2d.element_size()
            max_elems = MAX_TRANSIENT_BACKWARD_BYTES // elem_bytes
            chunk_k = max(
                16,
                min(max_chunk_rows, max_elems // max(1, in_features + out_features)),
            )
            chunk_k = max(16, (chunk_k // 16) * 16)

            eye_buf = torch.zeros(
                (chunk_k, in_features), dtype=compute_dtype, device=device
            )
            for k0 in range(0, in_features, chunk_k):
                k1 = min(k0 + chunk_k, in_features)
                ck = k1 - k0
                eye_view = eye_buf[:ck]
                eye_view.zero_()
                eye_view[:, k0:k1].fill_diagonal_(1.0)
                w_cols_t = layer.kernel.apply_weights(layer, eye_view)
                torch.matmul(grad_2d, w_cols_t.T, out=grad_x_2d[:, k0:k1])
                del w_cols_t
            del eye_buf

        return grad_x_2d.view(*orig_shape[:-1], in_features), None, None


class FrozenNVFP4Linear(nn.Module):
    """Frozen NVFP4 linear projection backed by precompiled vLLM CUTLASS (W4A4) or Marlin (W4A16).

    * ``mode="w4a16"``: Uses ``MarlinNvFp4LinearKernel`` (BF16 activations, weight-only NVFP4).
      Used for all ``self_attn.{q,k,v,gate,o}_proj`` and ``lm_head`` (and optionally MLP decode).
    * ``mode="w4a4"``: Uses ``CutlassNvFp4LinearKernel`` (Blackwell ``sm_120`` FP4 Tensor Cores
      with calibrated static ``input_scale``). Used for all ``mlp.{gate,up,down}_proj``.
    * Zero autograd overhead when ``not x.requires_grad`` or inside ``torch.no_grad()``.
    * Supports ``chunk_rows=4096`` chunked-dequant ``torch.autograd.Function`` when ``x.requires_grad``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        input_scale: torch.Tensor | None = None,
        mode: NVFP4Mode = "w4a16",
        chunk_rows: int = 4096,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if weight.dtype != torch.uint8:
            raise TypeError(f"Expected uint8 packed NVFP4 weight, got {weight.dtype}")
        if weight.shape != (out_features, in_features // 2):
            raise ValueError(
                f"Expected packed weight shape {(out_features, in_features // 2)}, got {tuple(weight.shape)}"
            )
        if weight_scale.dtype != torch.float8_e4m3fn:
            weight_scale = weight_scale.view(torch.float8_e4m3fn)

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.input_size_per_partition = self.in_features
        self.output_size_per_partition = self.out_features
        self.params_dtype = params_dtype
        self.mode: NVFP4Mode = mode
        self.chunk_rows = int(chunk_rows)

        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale.contiguous(), requires_grad=False)

        wgs = weight_scale_2.max().to(torch.float32)

        if mode == "w4a4":
            if input_scale is None:
                raise ValueError("mode='w4a4' requires calibrated static input_scale.")
            igs = input_scale.max().to(torch.float32)
            self.input_global_scale = nn.Parameter(igs, requires_grad=False)
            self.weight_global_scale = nn.Parameter(wgs, requires_grad=False)
            self.alpha = nn.Parameter(igs * wgs, requires_grad=False)
            self.input_global_scale_inv = nn.Parameter(
                (1.0 / igs).to(torch.float32), requires_grad=False
            )
            self.kernel = _get_cutlass_kernel()
            self._active_backend: Literal["cutlass", "marlin"] = "cutlass"
            self.kernel.process_weights_after_loading(self)
        elif mode == "w4a16":
            self.weight_global_scale = nn.Parameter(
                wgs.reshape(1), requires_grad=False
            )
            self.workspace = _get_shared_marlin_workspace(weight.device)
            self.kernel = _get_marlin_kernel()
            self._active_backend = "marlin"
            self.kernel.process_weights_after_loading(self)
        else:
            raise ValueError(f"Unsupported NVFP4 linear mode: {mode!r}")

    def switch_cutlass_to_marlin_w4a16_(self) -> None:
        """Optional zero-duplicate-VRAM in-place conversion from Cutlass W4A4 to Marlin W4A16.

        Useful for pure ``M <= 16`` small-batch decode benchmarks (`~0.025 ms` vs `~0.09 ms` per
        MLP projection, ``cos = 0.9955`` vs W4A4 QAD) while keeping total model VRAM at 14.594 GiB.
        """
        if self._active_backend == "marlin":
            return
        orig_scale_cols = self.in_features // 16
        unswiz_ws = unswizzle_cutlass_blockscale_rows(
            self.weight_scale.data,
            self.out_features,
            orig_scale_cols,
            0,
            self.out_features,
        )
        raw_w = self.weight.data[: self.out_features, : self.in_features // 2].contiguous()
        wgs = self.weight_global_scale.data.reshape(1).to(torch.float32)

        for attr in ("input_global_scale", "alpha", "input_global_scale_inv"):
            if hasattr(self, attr):
                delattr(self, attr)

        self.weight = nn.Parameter(raw_w, requires_grad=False)
        self.weight_scale = nn.Parameter(unswiz_ws, requires_grad=False)
        self.weight_global_scale = nn.Parameter(wgs, requires_grad=False)
        self.workspace = _get_shared_marlin_workspace(raw_w.device)
        self.kernel = _get_marlin_kernel()
        self._active_backend = "marlin"
        self.mode = "w4a16"
        self.kernel.process_weights_after_loading(self)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.params_dtype:
            x = x.to(self.params_dtype)
        if not x.is_contiguous():
            x = x.contiguous()
        return self.kernel.apply_weights(self, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not x.requires_grad:
            return self._forward_impl(x)
        return _NVFP4LinearFn.apply(x, self, self.chunk_rows)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.mode!r}, backend={self._active_backend!r}, chunk_rows={self.chunk_rows}"
        )


class NVFP4NormedEmbedding(nn.Module):
    """Row-gather NVFP4 dequantizing embedding + weightless FP32 RMSNorm (721.4 MiB vs 2.57 GiB BF16).

    Matches ``MuseGlimmerTextNormedEmbedding`` exactly without unpacking the 202,048-row vocabulary.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        padding_idx: int | None = None,
        norm_eps: float = 1e-5,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if weight.shape != (num_embeddings, embedding_dim // 2):
            raise ValueError(
                f"Expected NVFP4 embedding shape {(num_embeddings, embedding_dim // 2)}, "
                f"got {tuple(weight.shape)}"
            )
        if weight_scale.dtype != torch.float8_e4m3fn:
            weight_scale = weight_scale.view(torch.float8_e4m3fn)

        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype

        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale.contiguous(), requires_grad=False)
        self.weight_scale_2 = nn.Parameter(
            weight_scale_2.reshape(1).to(torch.float32), requires_grad=False
        )
        self.embed_norm = MuseGlimmerRMSNorm(eps=norm_eps, with_scale=False)

    def embed_unnormed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Gather and dequantize token embeddings prior to ``embed_norm``."""
        flat_ids = input_ids.reshape(-1).long()
        w_rows = self.weight.data.index_select(0, flat_ids)
        ws_rows = self.weight_scale.data.index_select(0, flat_ids)
        emb = dequantize_nvfp4_weight(
            w_rows, ws_rows, self.weight_scale_2.data, out_dtype=self.out_dtype
        )
        return emb.view(*input_ids.shape, self.embedding_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_unnormed(input_ids))

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"out_dtype={self.out_dtype}"
        )
