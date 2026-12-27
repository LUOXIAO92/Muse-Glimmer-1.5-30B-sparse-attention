"""Tier-2 H-NSAR sparse attention module for Muse-Glimmer-1.5-30B-NVFP4 Global NoPE layers.

Implements the complete Task-4 / Task-8 H-NSAR specification (`6,287,840` trainable parameters
across the 13 Global NoPE layers `[3, 7, 11, ..., 51]`; `483,680` per layer):

1. ``slc`` Fine Selection Branch (``SeerAttentionRAttnGate`` + ``H-NSAR-Fine16``):
   - Post-``qk_norm`` (`qk_scale_factor = 3.87`) block-64 ``[Max64, Min64, Avg64]`` key feature
     cache (`d_g = 64`), gate-weighted max aggregation across the 16 Q heads per KV group (`32Q:2KV`).
   - Pinned initial sink (`64` tok) + recent causal tail (`448` tok for `B >= 4096`, `192` tok for
     `B = 2048`).
   - ``Block64-as-4x16`` mode at `16k`/`8k`, and two-stage ``H-NSAR-Fine16`` (`Quest P=16`
     sub-page refinement inside top `2 * K_blk` candidate 64-token blocks) at `4k`/`2k`.
   - Prefill / training execution via ``torch.compile(flex_attention, enable_gqa=True)`` (with
     zero-vmap ``BlockMask.from_kv_blocks``) or ``flashinfer.BlockSparseAttentionWrapper (64x64)``,
     and paged decode via ``flashinfer.top_k_page_table_transform`` + ``FlashInfer xqa`` (`2*B`
     independent per-KV-head page tables, supporting both BF16 and unit-scale NVFP4 KV).

2. ``cmp`` Coarse Compression Branch (``HNSARCoarseCompressionBranch``):
   - Retrofitted 2-branch NSA / InfLLM-v2 summary branch with unnormalized post-``qk_norm``
     mean-pooling warm-start (satisfying Jensen's exact cumulant bound at step 0), learnable
     intra-block NoPE position embeddings ``E_intra_K/V [2, 64, 128]``, DMA-inspired V-salience
     softmax weights (`init w_dma = 0`), zero-init residual 2-layer SiLU MLP (`128 -> 128 -> 128`),
     and adaptive dyadic ``2^m`` pyramid pooling capping ``B_cmp_active <= B_cmp_cap`` up to `1M`.

3. Branch Fusion (``HNSARBranchFusion``):
   - Strict zero double-counting: masks out fully selected blocks (``n_rem == 0 -> -inf``) and
     adds exact ``log(n_rem)`` multiplicity bias for remaining unselected tokens in each block.
   - Primary ``fusion_mode="online_lse"``: Convex Online-LSE Partition Merge pre-``gate_proj``
     with query+gate calibration ``psi_{l,h}([q_tilde; g])``.
   - Ablation ``fusion_mode="nsa_sigmoid"``: Independent per-head sigmoid branch gate
     (``g_slc * u_slc + g_cmp * u_cmp``, ``init g_slc ~ 0.98, g_cmp ~ 0.02``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    DEFAULT_BUNDLED_HNSAR_MANIFEST,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
    ensure_runtime_path,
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
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint as _torch_ckpt

from ..kv_cache.hierarchical_paged_kv import HierarchicalPagedKVCache, KVCacheMode

FusionMode = Literal["online_lse", "nsa_sigmoid"]
PrefillBackend = Literal["flex", "flashinfer_bsr", "reference"]
DecodeGranularity = Literal["auto", "block64_as_4x16", "fine16"]
ResolvedDecodeGranularity = Literal["dense", "block64_as_4x16", "fine16"]

_LN2: float = math.log(2.0)

# Exact architectural parameter counts from configs/selected_architecture_spec.json:
EXPECTED_ATTNGATE_PARAMS_PER_LAYER: int = 311_328  # 32*128*64 + 2*384*64 + 32
EXPECTED_CMP_PARAMS_PER_LAYER: int = 164_096  # 2*2*64*128 + 2*128 + 4*2*128*128
EXPECTED_FUSION_PARAMS_PER_LAYER: int = 8_256  # 32*256 + 32 + 32
EXPECTED_TOTAL_PARAMS_PER_LAYER: int = (
    EXPECTED_ATTNGATE_PARAMS_PER_LAYER
    + EXPECTED_CMP_PARAMS_PER_LAYER
    + EXPECTED_FUSION_PARAMS_PER_LAYER
)  # 483,680

EXPECTED_ATTNGATE_PARAMS_13_LAYERS: int = 13 * EXPECTED_ATTNGATE_PARAMS_PER_LAYER  # 4,047,264
EXPECTED_CMP_PARAMS_13_LAYERS: int = 13 * EXPECTED_CMP_PARAMS_PER_LAYER  # 2,133,248
EXPECTED_FUSION_PARAMS_13_LAYERS: int = 13 * EXPECTED_FUSION_PARAMS_PER_LAYER  # 107,328
EXPECTED_TOTAL_PARAMS_13_LAYERS: int = 13 * EXPECTED_TOTAL_PARAMS_PER_LAYER  # 6,287,840


_COMPILED_FLEX_ATTENTION: Callable[..., Any] | None = None


def _get_compiled_flex_attention() -> Callable[..., Any]:
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        try:
            torch._dynamo.config.cache_size_limit = max(
                64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            )
            torch._dynamo.config.recompile_limit = max(
                64, int(getattr(torch._dynamo.config, "recompile_limit", 8))
            )
        except Exception:  # noqa: BLE001
            pass
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=False)
    return _COMPILED_FLEX_ATTENTION


def _causal_mask_mod(
    b: torch.Tensor,
    h: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
) -> torch.Tensor:
    return q_idx >= kv_idx


def build_flex_block_mask_from_2kv(
    blk_mask_2kv: torch.Tensor,
    seq_len: int,
    num_qo_heads: int = 32,
    block_size: int = 64,
) -> BlockMask:
    """Build a ``64x64`` ``FlexAttention`` ``BlockMask`` directly from ``[B, 2, MB, NB]`` bool mask.

    Uses ``BlockMask.from_kv_blocks`` instead of ``create_block_mask``'s eager 4D vmap so peak
    mask construction memory stays ``< 10 MiB`` even at ``S = 16,384..32,768`` (avoiding multi-GiB
    ``[B, 32, S, S]`` allocations) while separating full off-diagonal tiles from partial causal
    diagonal tiles for maximum Triton TensorCore throughput.
    """
    if blk_mask_2kv.ndim != 4:
        raise ValueError(f"Expected 4D [B, H_kv, MB, NB] block mask, got {tuple(blk_mask_2kv.shape)}")
    _, num_kv_heads, mb, nb = blk_mask_2kv.shape
    if num_qo_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_qo_heads ({num_qo_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    group_size = num_qo_heads // num_kv_heads
    device = blk_mask_2kv.device

    q_blk = torch.arange(mb, device=device, dtype=torch.int32).view(1, 1, mb, 1)
    k_blk = torch.arange(nb, device=device, dtype=torch.int32).view(1, 1, 1, nb)

    causal_blk = blk_mask_2kv & (k_blk <= q_blk)
    num_full_k_blocks = seq_len // block_size
    full_mask = causal_blk & (k_blk < q_blk) & (k_blk < num_full_k_blocks)
    part_mask = causal_blk & (~full_mask)

    def _pack_true_cols(mask_bool: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = mask_bool.sum(dim=-1, dtype=torch.int32)
        order = torch.argsort(
            (~mask_bool).to(torch.int32), dim=-1, stable=True
        ).to(torch.int32)
        return counts, order

    kv_num, kv_idx = _pack_true_cols(part_mask)
    full_num, full_idx = _pack_true_cols(full_mask)

    kv_num_q = kv_num.repeat_interleave(group_size, dim=1).contiguous()
    kv_idx_q = kv_idx.repeat_interleave(group_size, dim=1).contiguous()
    full_num_q = full_num.repeat_interleave(group_size, dim=1).contiguous()
    full_idx_q = full_idx.repeat_interleave(group_size, dim=1).contiguous()

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_q,
        kv_indices=kv_idx_q,
        full_kv_num_blocks=full_num_q,
        full_kv_indices=full_idx_q,
        BLOCK_SIZE=block_size,
        mask_mod=_causal_mask_mod,
        seq_lengths=(int(seq_len), int(seq_len)),
    )


def count_trainable_parameters(module: nn.Module) -> int:
    """Count unique trainable scalar elements (`requires_grad=True`) inside ``module``."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if p.requires_grad and p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


@dataclass
class HNSARConfig:
    """Hyperparameters and execution settings for Tier-2 ``H-NSAR`` on Global NoPE layers."""

    hidden_size: int = 6656
    num_qo_heads: int = 32
    num_kv_heads: int = 2
    head_dim: int = 128
    qk_scale_factor: float = 3.87
    qk_norm_eps: float = 1e-5
    gate_dim: int = 64
    page_size: int = 16
    base_block_size: int = 64

    # Budget configuration: fixed ladder (`16384, 8192, 4096, 2048`) or fractional (`0.01..0.02`).
    budget_cap: int | None = 8192
    budget_ratio: float | None = None
    fractional_min_budget: int = 2048
    fractional_hard_cap: int = 16384

    # Branch fusion & kernel selection:
    fusion_mode: FusionMode = "online_lse"
    prefill_backend: PrefillBackend = "flex"
    decode_granularity: DecodeGranularity = "auto"
    fine16_budget_threshold: int = 4096
    fine16_candidate_multiplier: int = 2
    page_continuity_alpha: float = 0.0

    # Zero-forward-bias Straight-Through Estimator coupling AttnGate to end-to-end Stage-2/3 loss:
    enable_router_ste: bool = True
    router_ste_weight: float = 0.05

    # Chunking guards keeping transient prefill/decode scratch strictly bounded:
    router_q_block_chunk: int = 256
    cmp_q_token_chunk: int = 1024

    # KV cache precision & pre-allocated sequence horizon for DynamicCache paged decode:
    kv_mode: KVCacheMode = "bfloat16"
    default_max_seq_len: int = 132096

    # Keep small trainable adapter weights in FP32 by default so 1e-4 AdamW steps never underflow BF16:
    param_dtype: torch.dtype = torch.float32

    @property
    def gqa_group_size(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    @property
    def sm_scale(self) -> float:
        return self.head_dim**-0.5


@dataclass(frozen=True)
class HNSARBudgetPlan:
    """Deterministic per-sequence token budget decomposition satisfying ``anchor + slc + cmp <= B_eff``."""

    seq_len: int
    effective_budget: int
    is_dense_passthrough: bool
    sink_tokens: int
    tail_tokens: int
    anchor_tokens: int
    anchor_pages16: int
    anchor_blocks64: int
    dyadic_level_m: int
    cmp_block_size: int
    cmp_max_tokens: int
    cmp_total_blocks: int
    slc_dyn_tokens: int
    slc_dyn_blocks64: int
    slc_dyn_pages16: int
    decode_granularity: ResolvedDecodeGranularity
    fine16_candidate_blocks64: int

    @property
    def max_total_active_tokens(self) -> int:
        cmp_bound = 0 if self.is_dense_passthrough else self.cmp_total_blocks
        return self.anchor_tokens + self.slc_dyn_tokens + cmp_bound


def compute_hnsar_budget_plan(
    seq_len: int,
    budget_cap: int | None = 8192,
    budget_ratio: float | None = None,
    fractional_min_budget: int = 2048,
    fractional_hard_cap: int = 16384,
    decode_granularity: DecodeGranularity = "auto",
    fine16_candidate_multiplier: int = 2,
    fine16_budget_threshold: int = 4096,
) -> HNSARBudgetPlan:
    """Compute exact ``H-NSAR`` budget allocation for context length ``N = seq_len``.

    Matches Table 4 of ``reports/t3_synthesis_and_design_decision.md`` and
    ``configs/selected_architecture_spec.json`` across all fixed budgets
    ``{16384, 8192, 4096, 2048}`` and fractional ``top 1%..2%`` sweeps up to ``N = 1,048,576``.
    """
    n_tok = int(seq_len)
    if n_tok <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    if budget_ratio is not None:
        rho = float(budget_ratio)
        if rho <= 0.0:
            raise ValueError(f"budget_ratio must be positive, got {rho}")
        scaled_16 = 16 * int(math.floor((rho * n_tok) / 16.0))
        b_eff = min(
            n_tok,
            int(fractional_hard_cap),
            max(int(fractional_min_budget), max(16, scaled_16)),
        )
        if budget_cap is not None:
            b_eff = min(b_eff, int(budget_cap))
    elif budget_cap is not None:
        if int(budget_cap) <= 0:
            raise ValueError(f"budget_cap must be positive, got {budget_cap}")
        b_eff = min(n_tok, int(budget_cap))
    else:
        b_eff = n_tok

    base_blocks64 = (n_tok + 63) // 64
    total_pages16 = (n_tok + 15) // 16

    # Dense passthrough whenever B_eff(N) >= N: select 100% of tokens in slc -> n_rem == 0 -> cmp_active == 0!
    if b_eff >= n_tok:
        nominal_sink = min(n_tok, 64)
        nominal_tail = min(max(0, n_tok - nominal_sink), 448 if b_eff >= 4096 else 192)
        anc_tok = nominal_sink + nominal_tail
        anc_pages = min(total_pages16, (anc_tok + 15) // 16)
        anc_blks = min(base_blocks64, (anc_tok + 63) // 64)
        slc_dyn_tok = n_tok - anc_tok
        slc_dyn_pages = max(0, total_pages16 - anc_pages)
        slc_dyn_blks = max(0, base_blocks64 - anc_blks)
        return HNSARBudgetPlan(
            seq_len=n_tok,
            effective_budget=b_eff,
            is_dense_passthrough=True,
            sink_tokens=nominal_sink,
            tail_tokens=nominal_tail,
            anchor_tokens=anc_tok,
            anchor_pages16=anc_pages,
            anchor_blocks64=anc_blks,
            dyadic_level_m=0,
            cmp_block_size=64,
            cmp_max_tokens=0,
            cmp_total_blocks=base_blocks64,
            slc_dyn_tokens=slc_dyn_tok,
            slc_dyn_blocks64=slc_dyn_blks,
            slc_dyn_pages16=slc_dyn_pages,
            decode_granularity="dense",
            fine16_candidate_blocks64=0,
        )

    # Sparse regime (B_eff < N):
    if b_eff >= 4096:
        sink_tokens = 64
        tail_tokens = 448
    elif b_eff >= 512:
        sink_tokens = 64
        tail_tokens = 192
    elif b_eff >= 256:
        sink_tokens = 64
        tail_tokens = 64
    elif b_eff >= 128:
        sink_tokens = 0
        tail_tokens = 64
    else:
        # Graceful scaling for tiny synthetic decode budgets (< 128):
        anc_pages_small = max(1, (b_eff // 16) // 2)
        sink_p_small = anc_pages_small // 4
        tail_p_small = max(1, anc_pages_small - sink_p_small)
        sink_tokens = sink_p_small * 16
        tail_tokens = tail_p_small * 16

    anchor_tokens = sink_tokens + tail_tokens
    anchor_pages16 = anchor_tokens // 16
    anchor_blocks64 = (anchor_tokens + 63) // 64

    quarter_raw = int(0.25 * b_eff)
    if quarter_raw >= 64:
        cmp_quarter_cap = (quarter_raw // 64) * 64
    else:
        cmp_quarter_cap = max(1, (quarter_raw // 16) * 16)
    cmp_quarter_cap = min(cmp_quarter_cap, max(1, b_eff - anchor_tokens))

    cmp_max_tokens = min(base_blocks64, cmp_quarter_cap)
    ratio = float(n_tok) / float(64 * max(1, cmp_max_tokens))
    dyadic_m = max(0, int(math.ceil(math.log2(ratio)))) if ratio > 1.0 else 0
    cmp_block_size = 64 * (1 << dyadic_m)
    cmp_total_blocks = (n_tok + cmp_block_size - 1) // cmp_block_size

    if decode_granularity == "auto":
        resolved_gran: ResolvedDecodeGranularity = (
            "block64_as_4x16"
            if b_eff > int(fine16_budget_threshold)
            else "fine16"
        )
    else:
        resolved_gran = decode_granularity

    slc_budget_raw = max(0, b_eff - anchor_tokens - cmp_total_blocks)
    if resolved_gran == "block64_as_4x16":
        slc_dyn_blocks64 = slc_budget_raw // 64
        slc_dyn_tokens = slc_dyn_blocks64 * 64
        slc_dyn_pages16 = slc_dyn_blocks64 * 4
        fine16_cand = 0
    else:
        slc_dyn_pages16 = slc_budget_raw // 16
        slc_dyn_tokens = slc_dyn_pages16 * 16
        slc_dyn_blocks64 = slc_dyn_tokens // 64
        equiv_blks = (slc_dyn_pages16 + 3) // 4
        fine16_cand = int(fine16_candidate_multiplier) * equiv_blks

    return HNSARBudgetPlan(
        seq_len=n_tok,
        effective_budget=b_eff,
        is_dense_passthrough=False,
        sink_tokens=sink_tokens,
        tail_tokens=tail_tokens,
        anchor_tokens=anchor_tokens,
        anchor_pages16=anchor_pages16,
        anchor_blocks64=anchor_blocks64,
        dyadic_level_m=dyadic_m,
        cmp_block_size=cmp_block_size,
        cmp_max_tokens=cmp_max_tokens,
        cmp_total_blocks=cmp_total_blocks,
        slc_dyn_tokens=slc_dyn_tokens,
        slc_dyn_blocks64=slc_dyn_blocks64,
        slc_dyn_pages16=slc_dyn_pages16,
        decode_granularity=resolved_gran,
        fine16_candidate_blocks64=fine16_cand,
    )


def _pool_block64_mean(x_bhsd: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Exact valid-token ``AvgPool64`` over ``[B, H, S, D]`` -> ``[B, H, ceil(S/64), D]`` (float32)."""
    bsz, heads, seq_len, dim = x_bhsd.shape
    num_full = seq_len // block_size
    rem = seq_len % block_size
    xf = x_bhsd.float()
    parts: list[torch.Tensor] = []
    if num_full > 0:
        full = xf[:, :, : num_full * block_size, :].reshape(
            bsz, heads, num_full, block_size, dim
        )
        parts.append(full.mean(dim=3))
    if rem > 0:
        tail = xf[:, :, num_full * block_size :, :].mean(dim=2, keepdim=True)
        parts.append(tail)
    return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]


def _pool_block64_max_min_avg(
    k_bhsd: torch.Tensor,
    block_size: int = 64,
) -> torch.Tensor:
    """Exact valid-token ``[Max64, Min64, Avg64]`` key features ``[B, 2, ceil(S/64), 384]`` (float32)."""
    bsz, h_kv, seq_len, dim = k_bhsd.shape
    num_full = seq_len // block_size
    rem = seq_len % block_size
    kf = k_bhsd.float()
    chunks: list[torch.Tensor] = []
    if num_full > 0:
        full = kf[:, :, : num_full * block_size, :].reshape(
            bsz, h_kv, num_full, block_size, dim
        )
        chunks.append(
            torch.cat([full.amax(dim=3), full.amin(dim=3), full.mean(dim=3)], dim=-1)
        )
    if rem > 0:
        tail = kf[:, :, num_full * block_size :, :]
        chunks.append(
            torch.cat(
                [
                    tail.amax(dim=2, keepdim=True),
                    tail.amin(dim=2, keepdim=True),
                    tail.mean(dim=2, keepdim=True),
                ],
                dim=-1,
            )
        )
    return torch.cat(chunks, dim=2) if len(chunks) > 1 else chunks[0]


def _masked_zscore_last_dim(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Standardize finite values along ``dim=-1`` strictly over ``valid_mask`` (`-inf` outside mask)."""
    cnt = valid_mask.sum(dim=-1, keepdim=True).float()
    safe_x = torch.where(
        valid_mask, scores.float(), torch.zeros_like(scores, dtype=torch.float32)
    )
    mean = safe_x.sum(dim=-1, keepdim=True) / cnt.clamp_min(1.0)
    diff = torch.where(valid_mask, safe_x - mean, torch.zeros_like(safe_x))
    var = (diff * diff).sum(dim=-1, keepdim=True) / cnt.clamp_min(1.0)
    std = torch.sqrt(var + eps * eps)
    return torch.where(
        valid_mask, diff / std, torch.full_like(safe_x, float("-inf"))
    )


def apply_page_continuity_propagation(
    hybrid_scores: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Causal neighborhood continuity propagation on z-scored Quest+AttnGate page scores.

    Strictly preserves the active ``<= B_eff`` token budget while preventing 16-token page
    boundaries from splitting multi-token needles (e.g., 36-char UUIDs), variable chains,
    or answer spans. Only strictly positive retrieval peaks propagate: right +1 (``alpha``),
    right +2 (``alpha**2``), and left -1 (``0.5 * alpha``).
    """
    a = float(alpha)
    if a <= 0.0 or hybrid_scores.shape[-1] <= 1:
        return hybrid_scores
    pos = torch.where(
        valid_mask & (hybrid_scores > 0.0),
        hybrid_scores,
        torch.zeros_like(hybrid_scores),
    )
    out = hybrid_scores
    r1 = F.pad(pos[..., :-1], (1, 0), value=0.0)
    has_r1 = F.pad(valid_mask[..., :-1], (1, 0), value=False) & (r1 > 0.0)
    out = torch.where(has_r1, torch.maximum(out, a * r1), out)
    if hybrid_scores.shape[-1] > 2:
        r2 = F.pad(pos[..., :-2], (2, 0), value=0.0)
        has_r2 = F.pad(valid_mask[..., :-2], (2, 0), value=False) & (r2 > 0.0)
        out = torch.where(has_r2, torch.maximum(out, (a * a) * r2), out)
    l1 = F.pad(pos[..., 1:], (0, 1), value=0.0)
    has_l1 = F.pad(valid_mask[..., 1:], (0, 1), value=False) & (l1 > 0.0)
    out = torch.where(has_l1, torch.maximum(out, (0.5 * a) * l1), out)
    return torch.where(valid_mask, out, torch.full_like(out, float("-inf")))


class SeerAttentionRAttnGate(nn.Module):
    """Post-``qk_norm`` GQA-grouped ``[Max64, Min64, Avg64]`` SeerAttention-R ``AttnGate`` (`311,328` params/layer).

    Parameter breakdown per Global NoPE layer (`13 * 311,328 = 4,047,264` total):
    * ``w_q``: ``[32, 128, 64]`` = ``262,144``
    * ``w_k``: ``[2, 384, 64]``  = ``49,152``
    * ``log_q_head_weights``: ``[32]`` = ``32`` (``w_{l,h} = exp(log_q_head_weights)``, ``init = 1.0``)
    """

    def __init__(
        self,
        num_qo_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        gate_dim: int = 64,
        block_size: int = 64,
        param_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if num_qo_heads % num_kv_heads != 0:
            raise ValueError("num_qo_heads must be divisible by num_kv_heads")
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa_group_size = self.num_qo_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.gate_dim = int(gate_dim)
        self.block_size = int(block_size)
        self.gate_scale: float = self.gate_dim**-0.5

        factory_kwargs = {"dtype": param_dtype, "device": device}
        self.w_q = nn.Parameter(
            torch.empty((self.num_qo_heads, self.head_dim, self.gate_dim), **factory_kwargs)
        )
        self.w_k = nn.Parameter(
            torch.empty(
                (self.num_kv_heads, 3 * self.head_dim, self.gate_dim), **factory_kwargs
            )
        )
        self.log_q_head_weights = nn.Parameter(
            torch.zeros((self.num_qo_heads,), **factory_kwargs)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.w_q, mean=0.0, std=self.head_dim**-0.5)
        nn.init.normal_(self.w_k, mean=0.0, std=(3.0 * self.head_dim) ** -0.5)
        nn.init.zeros_(self.log_q_head_weights)

    def q_head_weights(self) -> torch.Tensor:
        """Return strictly positive per-Q-head retrieval weights ``w_{l,h}`` (`[32] float32`, init `1.0`)."""
        return torch.exp(self.log_q_head_weights.float().clamp(-10.0, 10.0))

    def compute_block64_key_gate(self, k_tilde_bhsd: torch.Tensor) -> torch.Tensor:
        """Compute ``k_b^{gate,(g)} = [Max64, Min64, Avg64](K_b) @ W_K^{(g)}`` (`[B, 2, N_blk64, 64]`)."""
        phi = _pool_block64_max_min_avg(k_tilde_bhsd, block_size=self.block_size)
        return torch.einsum("bgnd,gdf->bgnf", phi, self.w_k.float())

    def project_queries(self, q_bhsd_or_bhd: torch.Tensor) -> torch.Tensor:
        """Project post-``qk_norm`` queries ``[..., 32, ..., 128]`` -> ``[..., 32, ..., 64]``."""
        qf = q_bhsd_or_bhd.float()
        if qf.ndim == 3:
            # Decode: [B, 32, 128] -> [B, 32, 64]
            return torch.einsum("bhd,hdf->bhf", qf, self.w_q.float())
        if qf.ndim == 4:
            # Prefill pooled blocks: [B, 32, MB, 128] -> [B, 32, MB, 64]
            return torch.einsum("bhmd,hdf->bhmf", qf, self.w_q.float())
        raise ValueError(f"Expected 3D or 4D query tensor, got {tuple(qf.shape)}")

    def score_decode_blocks(
        self,
        q_tilde_bhd: torch.Tensor,
        k_gate_bgnd: torch.Tensor,
        gate_bhd: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score coarse 64-token blocks for single-token decode.

        Returns:
            ``(group_scores [B, 2, N_blk64], head_scores [B, 32, N_blk64])`` in ``float32``.
        """
        if q_tilde_bhd.ndim == 4:
            q_tilde_bhd = (
                q_tilde_bhd.squeeze(2)
                if q_tilde_bhd.shape[2] == 1
                else q_tilde_bhd.squeeze(1)
            )
        bsz = q_tilde_bhd.shape[0]
        n_blk = k_gate_bgnd.shape[2]
        q_proj = self.project_queries(q_tilde_bhd).view(
            bsz, self.num_kv_heads, self.gqa_group_size, self.gate_dim
        )
        r_h = (
            torch.einsum("bghf,bgnf->bghn", q_proj, k_gate_bgnd.float())
            * self.gate_scale
        )  # [B, 2, 16, N_blk]

        if gate_bhd is not None:
            gf = gate_bhd.float().view(bsz, self.num_qo_heads, self.head_dim)
            gamma = gf.norm(p=2, dim=-1) / math.sqrt(float(self.head_dim))
        else:
            gamma = torch.ones(
                (bsz, self.num_qo_heads),
                dtype=torch.float32,
                device=q_tilde_bhd.device,
            )

        w_lh = self.q_head_weights().view(1, self.num_qo_heads)
        head_bias = torch.log(w_lh * gamma + eps).view(
            bsz, self.num_kv_heads, self.gqa_group_size, 1
        )
        head_scores = (r_h + head_bias).reshape(bsz, self.num_qo_heads, n_blk)
        group_scores = (r_h + head_bias).amax(dim=2)  # [B, 2, N_blk]
        return group_scores, head_scores

    def score_prefill_blocks(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_gate_bgnd: torch.Tensor,
        gate_bhsd: torch.Tensor | None = None,
        q_block_chunk: int = 256,
        q_offset: int = 0,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score ``(MB, NB)`` 64-token block pairs for full or chunked (`q_offset >= 0`) prefill.

        Returns:
            ``(group_scores [B, 2, MB, NB], head_scores [B, 32, MB, NB])`` in ``float32``.
        """
        bsz, _, q_len, dim = q_tilde_bhsd.shape
        nb = k_gate_bgnd.shape[2]
        blk = self.block_size
        q_off = int(q_offset)

        if q_off == 0 or (q_off % blk == 0):
            q_blk = _pool_block64_mean(q_tilde_bhsd, block_size=blk)  # [B, 32, MB, 128]
            mb = q_blk.shape[2]
            if gate_bhsd is not None:
                tok_gamma = gate_bhsd.float().norm(p=2, dim=-1, keepdim=True) / math.sqrt(
                    float(self.head_dim)
                )  # [B, 32, q_len, 1]
                blk_gamma = _pool_block64_mean(
                    tok_gamma, block_size=blk
                ).squeeze(-1)  # [B, 32, MB]
            else:
                blk_gamma = torch.ones(
                    (bsz, self.num_qo_heads, mb),
                    dtype=torch.float32,
                    device=q_tilde_bhsd.device,
                )
        else:
            qb_start = q_off // blk
            qb_end = (q_off + q_len + blk - 1) // blk
            mb = max(1, qb_end - qb_start)
            qf = q_tilde_bhsd.float()
            q_slices: list[torch.Tensor] = []
            if gate_bhsd is not None:
                tok_gamma_1d = gate_bhsd.float().norm(p=2, dim=-1) / math.sqrt(
                    float(self.head_dim)
                )  # [B, 32, q_len]
                g_slices: list[torch.Tensor] = []
            else:
                tok_gamma_1d = None
                g_slices = []

            for r in range(mb):
                qb_g = qb_start + r
                loc0 = max(0, qb_g * blk - q_off)
                loc1 = min(q_len, (qb_g + 1) * blk - q_off)
                if loc0 < loc1:
                    q_slices.append(qf[:, :, loc0:loc1, :].mean(dim=2, keepdim=True))
                    if tok_gamma_1d is not None:
                        g_slices.append(tok_gamma_1d[:, :, loc0:loc1].mean(dim=2, keepdim=True))
                else:
                    q_slices.append(torch.zeros((bsz, self.num_qo_heads, 1, dim), dtype=torch.float32, device=qf.device))
                    if tok_gamma_1d is not None:
                        g_slices.append(torch.zeros((bsz, self.num_qo_heads, 1), dtype=torch.float32, device=qf.device))

            q_blk = torch.cat(q_slices, dim=2)
            if tok_gamma_1d is not None:
                blk_gamma = torch.cat(g_slices, dim=2)
            else:
                blk_gamma = torch.ones(
                    (bsz, self.num_qo_heads, mb),
                    dtype=torch.float32,
                    device=q_tilde_bhsd.device,
                )

        q_proj = self.project_queries(q_blk).view(
            bsz, self.num_kv_heads, self.gqa_group_size, mb, self.gate_dim
        )

        w_lh = self.q_head_weights().view(1, self.num_qo_heads, 1)
        head_bias = torch.log(w_lh * blk_gamma + eps).view(
            bsz, self.num_kv_heads, self.gqa_group_size, mb, 1
        )

        k_gf = k_gate_bgnd.float()  # [B, 2, NB, 64]
        group_chunks: list[torch.Tensor] = []
        head_chunks: list[torch.Tensor] = []
        step = max(1, int(q_block_chunk))
        for m0 in range(0, mb, step):
            m1 = min(m0 + step, mb)
            r_chunk = (
                torch.einsum("bghmf,bgnf->bghmn", q_proj[:, :, :, m0:m1, :], k_gf)
                * self.gate_scale
            )
            scored = r_chunk + head_bias[:, :, :, m0:m1, :]
            group_chunks.append(scored.amax(dim=2))
            head_chunks.append(scored.reshape(bsz, self.num_qo_heads, m1 - m0, nb))

        group_scores = (
            torch.cat(group_chunks, dim=2) if len(group_chunks) > 1 else group_chunks[0]
        )
        head_scores = (
            torch.cat(head_chunks, dim=2) if len(head_chunks) > 1 else head_chunks[0]
        )
        return group_scores, head_scores

    def build_prefill_block_mask(
        self,
        group_scores: torch.Tensor,
        seq_len: int,
        config: HNSARConfig,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        qb_start: int = 0,
    ) -> torch.Tensor:
        """Select causal ``[B, 2, MB, NB]`` boolean block-64 mask (anchors + top-``K_slc_blk``)."""
        bsz, n_kv, mb, nb = group_scores.shape
        device = group_scores.device
        b_cap = config.budget_cap if budget_cap is None and budget_ratio is None else budget_cap
        b_rat = config.budget_ratio if budget_ratio is None else budget_ratio

        # Global sequence budget plan sets anchor tail width & per-row dynamic block cap:
        seq_plan = compute_hnsar_budget_plan(
            seq_len=seq_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=config.fractional_min_budget,
            fractional_hard_cap=config.fractional_hard_cap,
            decode_granularity="block64_as_4x16",
            fine16_candidate_multiplier=config.fine16_candidate_multiplier,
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

        k_dyn = seq_plan.slc_dyn_blocks64
        if k_dyn <= 0:
            return mask_out

        # Candidate dynamic blocks: strictly causal AND not already pinned as anchors.
        cand_2d = causal_2d & (~anchor_2d)
        cand_counts_cpu = cand_2d.sum(dim=-1).tolist()
        masked_scores = group_scores.detach().masked_fill(
            ~cand_2d.view(1, 1, mb, nb), float("-inf")
        )

        # Group query block rows by exact `k_take` for batched vectorized top-k selection:
        dense_rows: list[int] = []
        take_all_cand_rows: list[int] = []
        rows_by_k: dict[int, list[int]] = {}

        for r in range(mb):
            qb_glob = qb_start + r
            prefix_len = min(seq_len, (qb_glob + 1) * self.block_size)
            row_plan = compute_hnsar_budget_plan(
                seq_len=prefix_len,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                fractional_min_budget=config.fractional_min_budget,
                fractional_hard_cap=config.fractional_hard_cap,
                decode_granularity="block64_as_4x16",
                fine16_candidate_multiplier=config.fine16_candidate_multiplier,
            )
            if row_plan.is_dense_passthrough:
                dense_rows.append(r)
                continue
            avail_cand = int(cand_counts_cpu[r])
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

    def compute_stage1_block_kl_loss(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        gate_bhsd: torch.Tensor | None = None,
        q_token_chunk: int = 256,
        min_query_block: int = 0,
        query_block_indices: torch.Tensor | None = None,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Compute Stage-1 GQA-group-max Block-64 KL loss ``L_S1`` without materializing ``[B, 32, S, S]``.

        Matches Section 5.1 of ``reports/t3_synthesis_and_design_decision.md``:
        ``sum_{g=0}^1 D_KL( normalize_b(max_{h in G_g, j in I_b} gamma_{t,h} alpha_{t,j}^{dense}) || softmax_b(R_{q,b}^{(g)}) )``.
        """
        bsz, _, seq_len, dim = q_tilde_bhsd.shape
        device = q_tilde_bhsd.device
        blk = self.block_size
        nb = (seq_len + blk - 1) // blk
        qb0_min = max(0, min(int(min_query_block), nb - 1))
        sm_scale = dim**-0.5

        if query_block_indices is not None:
            qb_sel = query_block_indices.to(device=device, dtype=torch.long).unique(sorted=True)
            qb_sel = qb_sel[(qb_sel >= qb0_min) & (qb_sel < nb)]
            if qb_sel.numel() == 0:
                qb_sel = torch.arange(qb0_min, nb, device=device, dtype=torch.long)
        else:
            qb_sel = torch.arange(qb0_min, nb, device=device, dtype=torch.long)

        m_qb = int(qb_sel.numel())
        k_gate = self.compute_block64_key_gate(k_tilde_bhsd)

        # Pool queries & gate norms only for selected query blocks `qb_sel`:
        q_blk_all = _pool_block64_mean(q_tilde_bhsd, block_size=blk).index_select(2, qb_sel)
        q_proj = self.project_queries(q_blk_all).view(
            bsz, self.num_kv_heads, self.gqa_group_size, m_qb, self.gate_dim
        )
        if gate_bhsd is not None:
            tok_gamma_4d = gate_bhsd.float().norm(p=2, dim=-1, keepdim=True) / math.sqrt(
                float(dim)
            )
            blk_gamma = (
                _pool_block64_mean(tok_gamma_4d, block_size=blk)
                .squeeze(-1)
                .index_select(2, qb_sel)
            )
        else:
            blk_gamma = torch.ones(
                (bsz, self.num_qo_heads, m_qb), dtype=torch.float32, device=device
            )
        w_lh = self.q_head_weights().view(1, self.num_qo_heads, 1)
        head_bias = torch.log(w_lh * blk_gamma + 1e-6).view(
            bsz, self.num_kv_heads, self.gqa_group_size, m_qb, 1
        )
        group_scores = (
            torch.einsum("bghmf,bgnf->bghmn", q_proj, k_gate.float()) * self.gate_scale
            + head_bias
        ).amax(dim=2)  # [B, 2, M_qb, NB]

        # Build teacher block-max probability targets using BF16 TensorCore GEMMs + FP32 softmax:
        with torch.no_grad():
            use_bf16_tc = seq_len >= 2048 and device.type == "cuda"
            q_mat_dtype = torch.bfloat16 if use_bf16_tc else torch.float32
            q_grouped = q_tilde_bhsd.to(q_mat_dtype).reshape(
                bsz, self.num_kv_heads, self.gqa_group_size, seq_len, dim
            )
            k_grouped = k_tilde_bhsd.to(q_mat_dtype).contiguous()  # [B, 2, S, D]

            if gate_bhsd is not None:
                gamma_tok = (
                    gate_bhsd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))
                ).view(bsz, self.num_kv_heads, self.gqa_group_size, seq_len, 1)
            else:
                gamma_tok = torch.ones(
                    (bsz, self.num_kv_heads, self.gqa_group_size, seq_len, 1),
                    dtype=torch.float32,
                    device=device,
                )

            teacher_probs = torch.zeros(
                (bsz, self.num_kv_heads, m_qb, nb), dtype=torch.float32, device=device
            )
            tok_pos_all = torch.arange(seq_len, device=device)
            qb_list = qb_sel.tolist()

            for m_i, qb in enumerate(qb_list):
                t0 = qb * blk
                t1 = min(seq_len, (qb + 1) * blk)
                k_end = t1
                tq = t1 - t0
                q_sl = q_grouped[:, :, :, t0:t1, :].reshape(
                    bsz * self.num_kv_heads, self.gqa_group_size * tq, dim
                )
                k_sl = k_grouped[:, :, :k_end, :].reshape(
                    bsz * self.num_kv_heads, k_end, dim
                )
                logits = (
                    torch.bmm(q_sl, k_sl.transpose(1, 2))
                    .float()
                    .view(bsz, self.num_kv_heads, self.gqa_group_size, tq, k_end)
                    * sm_scale
                )
                q_pos = tok_pos_all[t0:t1].view(1, 1, 1, tq, 1)
                k_pos = tok_pos_all[:k_end].view(1, 1, 1, 1, k_end)
                logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
                alpha = torch.softmax(logits, dim=-1) * gamma_tok[:, :, :, t0:t1, :]
                blk_tok_max = alpha.amax(dim=(2, 3))  # [B, 2, k_end]

                n_full_kb = k_end // blk
                if n_full_kb > 0:
                    teacher_probs[:, :, m_i, :n_full_kb] = (
                        blk_tok_max[:, :, : n_full_kb * blk]
                        .view(bsz, self.num_kv_heads, n_full_kb, blk)
                        .amax(dim=-1)
                    )
                if k_end % blk != 0:
                    teacher_probs[:, :, m_i, n_full_kb] = blk_tok_max[
                        :, :, n_full_kb * blk : k_end
                    ].amax(dim=-1)

            row_sums = teacher_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
            teacher_probs = teacher_probs / row_sums

        q_idx = qb_sel.view(1, 1, m_qb, 1)
        k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)
        causal_blk = k_idx <= q_idx

        masked_student = group_scores.masked_fill(~causal_blk, float("-inf"))
        log_p_student = F.log_softmax(masked_student, dim=-1)
        safe_log_p_student = torch.where(
            causal_blk, log_p_student, torch.zeros_like(log_p_student)
        )
        safe_log_p_teacher = torch.where(
            causal_blk & (teacher_probs > 0.0),
            torch.log(teacher_probs.clamp_min(eps)),
            torch.zeros_like(teacher_probs),
        )
        kl_per_row = (
            teacher_probs * (safe_log_p_teacher - safe_log_p_student)
        ).sum(dim=-1)  # [B, 2, M_qb]
        return kl_per_row.sum(dim=1).mean()


class HNSARCoarseCompressionBranch(nn.Module):
    """Retrofitted 2-branch NSA / InfLLM-v2 coarse ``cmp`` branch + dyadic ``2^m`` pyramid (`164,096` params/layer).

    Parameter breakdown per Global NoPE layer (`13 * 164,096 = 2,133,248` total):
    * ``e_intra_k``: ``[2, 64, 128]``  = ``16,384`` (intra-block NoPE key position embedding)
    * ``e_intra_v``: ``[2, 64, 128]``  = ``16,384`` (intra-block NoPE value position embedding)
    * ``w_dma``:     ``[2, 128]``      = ``256``    (DMA V-salience intra-block vector, ``init = 0``)
    * ``w_cmp_k1``:  ``[2, 128, 128]`` = ``32,768``
    * ``w_cmp_k2``:  ``[2, 128, 128]`` = ``32,768`` (``init = 0`` -> exact unnormalized mean-key warm-start)
    * ``w_cmp_v1``:  ``[2, 128, 128]`` = ``32,768``
    * ``w_cmp_v2``:  ``[2, 128, 128]`` = ``32,768`` (``init = 0`` -> exact mean-value warm-start)
    """

    def __init__(
        self,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        base_block_size: int = 64,
        param_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.base_block_size = int(base_block_size)

        factory_kwargs = {"dtype": param_dtype, "device": device}
        self.e_intra_k = nn.Parameter(
            torch.empty(
                (self.num_kv_heads, self.base_block_size, self.head_dim),
                **factory_kwargs,
            )
        )
        self.e_intra_v = nn.Parameter(
            torch.empty(
                (self.num_kv_heads, self.base_block_size, self.head_dim),
                **factory_kwargs,
            )
        )
        self.w_dma = nn.Parameter(
            torch.zeros((self.num_kv_heads, self.head_dim), **factory_kwargs)
        )
        self.w_cmp_k1 = nn.Parameter(
            torch.empty((self.num_kv_heads, self.head_dim, self.head_dim), **factory_kwargs)
        )
        self.w_cmp_k2 = nn.Parameter(
            torch.zeros((self.num_kv_heads, self.head_dim, self.head_dim), **factory_kwargs)
        )
        self.w_cmp_v1 = nn.Parameter(
            torch.empty((self.num_kv_heads, self.head_dim, self.head_dim), **factory_kwargs)
        )
        self.w_cmp_v2 = nn.Parameter(
            torch.zeros((self.num_kv_heads, self.head_dim, self.head_dim), **factory_kwargs)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Small non-zero intra-block NoPE position symmetry breaking; zero effect at step 0 since W2 == 0!
        nn.init.normal_(self.e_intra_k, mean=0.0, std=0.02)
        nn.init.normal_(self.e_intra_v, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_dma)
        nn.init.normal_(self.w_cmp_k1, mean=0.0, std=self.head_dim**-0.5)
        nn.init.zeros_(self.w_cmp_k2)
        nn.init.normal_(self.w_cmp_v1, mean=0.0, std=self.head_dim**-0.5)
        nn.init.zeros_(self.w_cmp_v2)

    def compress_base_blocks64(
        self,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress ``[B, 2, S, 128]`` into base 64-token summaries ``(k_cmp64, v_cmp64, valid_counts64)``.

        * Preserves unnormalized post-``qk_norm`` mean-key geometry (NEVER re-applies ``RMSNorm``),
          guaranteeing Jensen's exact cumulant bound at initialization.
        * Handles partial trailing blocks (``S % 64 != 0``) cleanly by masking padded slots out of
          the intra-block DMA softmax ``pi_{b,i}``.
        """
        bsz, h_kv, seq_len, dim = k_tilde_bhsd.shape
        if h_kv != self.num_kv_heads or dim != self.head_dim:
            raise ValueError(
                f"Expected KV shape [B, {self.num_kv_heads}, S, {self.head_dim}], got {tuple(k_tilde_bhsd.shape)}"
            )
        blk = self.base_block_size
        n_blk64 = (seq_len + blk - 1) // blk
        pad_len = n_blk64 * blk - seq_len

        kf = k_tilde_bhsd.float()
        vf = v_bhsd.float()
        if pad_len > 0:
            kf = F.pad(kf, (0, 0, 0, pad_len))
            vf = F.pad(vf, (0, 0, 0, pad_len))

        # [B, 2, N_blk64, 64, 128]
        k_blk = kf.view(bsz, h_kv, n_blk64, blk, dim)
        v_blk = vf.view(bsz, h_kv, n_blk64, blk, dim)

        tok_idx = torch.arange(n_blk64 * blk, device=k_tilde_bhsd.device).view(
            1, 1, n_blk64, blk
        )
        valid_slot = tok_idx < seq_len
        valid_counts64 = (
            valid_slot.sum(dim=-1).squeeze(0).squeeze(0).to(torch.int32)
        )  # [N_blk64]

        # DMA-inspired V-salience intra-block weights: softmax_i(<w_dma^(g), v_{64b+i}^(g)>)
        dma_logits = torch.einsum("gd,bgnid->bgni", self.w_dma.float(), v_blk)
        dma_logits = dma_logits.masked_fill(~valid_slot, float("-inf"))
        pi = torch.softmax(dma_logits, dim=-1).unsqueeze(-1)  # [B, 2, N_blk64, 64, 1]

        # Zero-init residual 2-layer SiLU MLPs with intra-block NoPE position embeddings:
        # W^(2) * SiLU(W^(1) * (x + E_intra)) where W^(1), W^(2) have shape [2, out_dim, in_dim].
        ek = self.e_intra_k.float().unsqueeze(0).unsqueeze(2)  # [1, 2, 1, 64, 128]
        ev = self.e_intra_v.float().unsqueeze(0).unsqueeze(2)

        n_flat = n_blk64 * blk
        k_in = (k_blk + ek).reshape(bsz, h_kv, n_flat, dim)
        k_hidden = F.silu(torch.matmul(k_in, self.w_cmp_k1.float().transpose(-1, -2)))
        k_res = torch.matmul(k_hidden, self.w_cmp_k2.float().transpose(-1, -2)).view(
            bsz, h_kv, n_blk64, blk, dim
        )

        v_in = (v_blk + ev).reshape(bsz, h_kv, n_flat, dim)
        v_hidden = F.silu(torch.matmul(v_in, self.w_cmp_v1.float().transpose(-1, -2)))
        v_res = torch.matmul(v_hidden, self.w_cmp_v2.float().transpose(-1, -2)).view(
            bsz, h_kv, n_blk64, blk, dim
        )

        k_cmp64 = (pi * (k_blk + k_res)).sum(dim=3)  # [B, 2, N_blk64, 128]
        v_cmp64 = (pi * (v_blk + v_res)).sum(dim=3)  # [B, 2, N_blk64, 128]
        return k_cmp64, v_cmp64, valid_counts64

    @staticmethod
    def pool_dyadic_pyramid(
        k_cmp64: torch.Tensor,
        v_cmp64: torch.Tensor,
        dyadic_level_m: int,
        valid_counts64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ``m`` stages of parameter-free dyadic ``2^m`` pooling (`B_cmp = 64 * 2^m`).

        Uses valid-token-count weighting across consecutive base blocks, which is identically
        ``1 / 2^m`` uniform 2-to-1 mean-pooling on every full super-block while remaining exact on
        any partial trailing super-block when ``N % (64 * 2^m) != 0``.
        """
        m = int(dyadic_level_m)
        if m <= 0:
            return k_cmp64, v_cmp64

        group = 1 << m
        bsz, h_kv, n_blk64, dim = k_cmp64.shape
        n_super = (n_blk64 + group - 1) // group
        pad_blks = n_super * group - n_blk64

        kf = k_cmp64.float()
        vf = v_cmp64.float()
        if valid_counts64 is None:
            counts = torch.full(
                (n_blk64,), 64.0, dtype=torch.float32, device=k_cmp64.device
            )
        else:
            counts = valid_counts64.float().to(k_cmp64.device)

        if pad_blks > 0:
            kf = F.pad(kf, (0, 0, 0, pad_blks))
            vf = F.pad(vf, (0, 0, 0, pad_blks))
            counts = F.pad(counts, (0, pad_blks), value=0.0)

        kf_grp = kf.view(bsz, h_kv, n_super, group, dim)
        vf_grp = vf.view(bsz, h_kv, n_super, group, dim)
        w_grp = counts.view(1, 1, n_super, group, 1)
        w_norm = w_grp / w_grp.sum(dim=3, keepdim=True).clamp_min(1.0)

        k_super = (kf_grp * w_norm).sum(dim=3)
        v_super = (vf_grp * w_norm).sum(dim=3)
        return k_super, v_super


@dataclass
class HNSARFusionResult:
    """Outputs and diagnostics from ``HNSARBranchFusion``."""

    u_fused: torch.Tensor
    u_cmp: torch.Tensor
    lse_cmp: torch.Tensor
    lambda_cmp: torch.Tensor
    lambda_slc: torch.Tensor


class HNSARBranchFusion(nn.Module):
    """Strict zero-double-counting ``cmp`` attention + Pre-``gate_proj`` Branch Fusion (`8,256` params/layer).

    Primary ``fusion_mode="online_lse"`` parameter breakdown (`13 * 8,256 = 107,328` total):
    * ``alpha_cmp``: ``[32]``      = ``32``    (``init = 1.0``)
    * ``delta_lh``:  ``[32]``      = ``32``    (``init = -2.0``)
    * ``w_psi``:     ``[32, 256]`` = ``8,192`` (``init = 0.0``, operates on ``[q_tilde; gate]``)

    Ablation ``fusion_mode="nsa_sigmoid"``:
    * Independent per-head sigmoid gates ``g_slc * u_slc + g_cmp * u_cmp``
      initialized at ``g_slc = 0.98`` (``logit = +3.89182``), ``g_cmp = 0.02`` (``logit = -3.89182``).
    """

    def __init__(
        self,
        num_qo_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        fusion_mode: FusionMode = "online_lse",
        param_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if fusion_mode not in ("online_lse", "nsa_sigmoid"):
            raise ValueError(
                f"Unsupported fusion_mode={fusion_mode!r}; expected 'online_lse' or 'nsa_sigmoid'."
            )
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa_group_size = self.num_qo_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.sm_scale: float = self.head_dim**-0.5
        self.fusion_mode: FusionMode = fusion_mode

        factory_kwargs = {"dtype": param_dtype, "device": device}
        if self.fusion_mode == "online_lse":
            self.alpha_cmp = nn.Parameter(
                torch.ones((self.num_qo_heads,), **factory_kwargs)
            )
            self.delta_lh = nn.Parameter(
                torch.full((self.num_qo_heads,), -2.0, **factory_kwargs)
            )
            self.w_psi = nn.Parameter(
                torch.zeros((self.num_qo_heads, 2 * self.head_dim), **factory_kwargs)
            )
        else:
            init_hi = math.log(0.98 / 0.02)
            self.nsa_b_slc = nn.Parameter(
                torch.full((self.num_qo_heads,), init_hi, **factory_kwargs)
            )
            self.nsa_w_slc = nn.Parameter(
                torch.zeros((self.num_qo_heads, 2 * self.head_dim), **factory_kwargs)
            )
            self.nsa_b_cmp = nn.Parameter(
                torch.full((self.num_qo_heads,), -init_hi, **factory_kwargs)
            )
            self.nsa_w_cmp = nn.Parameter(
                torch.zeros((self.num_qo_heads, 2 * self.head_dim), **factory_kwargs)
            )

    def forward_decode(
        self,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        u_slc_bhd: torch.Tensor,
        lse_slc_bh: torch.Tensor,
        k_cmp_bgnd: torch.Tensor,
        v_cmp_bgnd: torch.Tensor,
        n_rem_bgn: torch.Tensor,
        out_dtype: torch.dtype | None = None,
        slc_budget_tokens: float | None = None,
    ) -> HNSARFusionResult:
        """Fuse decode ``slc`` (`[B, 32, 128]`) and ``cmp`` (`[B, 2, N_cmp, 128]`) with zero double-counting."""
        target_dtype = u_slc_bhd.dtype if out_dtype is None else out_dtype
        bsz = q_tilde_bhd.shape[0]
        n_cmp = k_cmp_bgnd.shape[2]

        qf = q_tilde_bhd.float()  # [B, 32, 128]
        gf = gate_bhd.float()  # [B, 32, 128]
        uf_slc = u_slc_bhd.float()  # [B, 32, 128]
        lf_slc = lse_slc_bh.float()  # [B, 32]

        q_grp = qf.view(bsz, self.num_kv_heads, self.gqa_group_size, self.head_dim)
        raw_dots = (
            torch.einsum("bghd,bgnd->bghn", q_grp, k_cmp_bgnd.float()) * self.sm_scale
        )  # [B, 2, 16, N_cmp]

        if self.fusion_mode == "online_lse":
            alpha = self.alpha_cmp.float().view(
                1, self.num_kv_heads, self.gqa_group_size, 1
            )
            scaled_dots = alpha * raw_dots
        else:
            scaled_dots = raw_dots

        valid_rem = n_rem_bgn > 0  # [B, 2, N_cmp]
        log_n_rem = torch.where(
            valid_rem,
            torch.log(n_rem_bgn.float().clamp_min(1.0)),
            torch.zeros_like(n_rem_bgn, dtype=torch.float32),
        ).unsqueeze(2)  # [B, 2, 1, N_cmp]

        valid_rem_h = valid_rem.unsqueeze(2).expand(
            bsz, self.num_kv_heads, self.gqa_group_size, n_cmp
        )
        row_has_rem_g = valid_rem.any(dim=-1)  # [B, 2]
        row_has_rem_h = row_has_rem_g.repeat_interleave(
            self.gqa_group_size, dim=1
        )  # [B, 32]

        s_cmp = torch.where(
            valid_rem_h,
            scaled_dots + log_n_rem,
            torch.full_like(scaled_dots, float("-inf")),
        )
        # Guard empty rows (`row_has_rem == False`) before logsumexp/softmax so autograd never sees -inf - (-inf) = NaN!
        safe_s_cmp = torch.where(
            row_has_rem_g.view(bsz, self.num_kv_heads, 1, 1),
            s_cmp,
            torch.zeros_like(s_cmp),
        )
        lse_cmp_raw = torch.logsumexp(safe_s_cmp, dim=-1).reshape(
            bsz, self.num_qo_heads
        )
        probs_cmp = torch.softmax(safe_s_cmp, dim=-1)  # [B, 2, 16, N_cmp]
        u_cmp_raw = torch.einsum(
            "bghn,bgnd->bghd", probs_cmp, v_cmp_bgnd.float()
        ).reshape(bsz, self.num_qo_heads, self.head_dim)

        u_cmp = torch.where(
            row_has_rem_h.unsqueeze(-1), u_cmp_raw, torch.zeros_like(u_cmp_raw)
        )
        lse_cmp = torch.where(
            row_has_rem_h,
            lse_cmp_raw,
            torch.full_like(lse_cmp_raw, float("-inf")),
        )

        qg_cat = torch.cat([qf, gf], dim=-1)  # [B, 32, 256]
        if self.fusion_mode == "online_lse":
            if slc_budget_tokens is not None:
                n_rem_row_sum = (
                    n_rem_bgn.float()
                    .sum(dim=-1)
                    .repeat_interleave(self.gqa_group_size, dim=1)
                )
                scale_rem = torch.clamp(
                    float(slc_budget_tokens) / n_rem_row_sum.clamp_min(1.0),
                    max=1.0,
                )
                log_scale_rem: torch.Tensor | float = torch.log(
                    scale_rem.clamp_min(1.0e-12)
                )
            else:
                log_scale_rem = 0.0
            psi = self.delta_lh.float().unsqueeze(0) + torch.einsum(
                "bhd,hd->bh", qg_cat, self.w_psi.float()
            )
            merge_logit = lse_cmp_raw + log_scale_rem + psi - lf_slc
            lam_cmp = torch.where(
                row_has_rem_h,
                torch.sigmoid(merge_logit),
                torch.zeros_like(merge_logit),
            )
            lam_slc = 1.0 - lam_cmp
        else:
            g_slc = torch.sigmoid(
                self.nsa_b_slc.float().unsqueeze(0)
                + torch.einsum("bhd,hd->bh", qg_cat, self.nsa_w_slc.float())
            )
            g_cmp_raw = torch.sigmoid(
                self.nsa_b_cmp.float().unsqueeze(0)
                + torch.einsum("bhd,hd->bh", qg_cat, self.nsa_w_cmp.float())
            )
            lam_slc = g_slc
            lam_cmp = torch.where(row_has_rem_h, g_cmp_raw, torch.zeros_like(g_cmp_raw))

        u_fused = (
            lam_slc.unsqueeze(-1) * uf_slc + lam_cmp.unsqueeze(-1) * u_cmp
        ).to(target_dtype)
        return HNSARFusionResult(
            u_fused=u_fused,
            u_cmp=u_cmp.to(target_dtype),
            lse_cmp=lse_cmp,
            lambda_cmp=lam_cmp,
            lambda_slc=lam_slc,
        )

    def forward_prefill(
        self,
        q_tilde_bhsd: torch.Tensor,
        gate_bhsd: torch.Tensor,
        u_slc_bhsd: torch.Tensor,
        lse_slc_bhs: torch.Tensor,
        k_cmp_bgnd: torch.Tensor,
        v_cmp_bgnd: torch.Tensor,
        n_rem_per_qblk_bgmn: torch.Tensor,
        base_block_size: int = 64,
        q_token_chunk: int = 1024,
        router_ste_per_qblk_bhm: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        q_offset: int = 0,
        qb_start: int = 0,
        slc_budget_tokens: float | None = None,
    ) -> HNSARFusionResult:
        """Streamed prefill ``cmp`` attention + zero-double-counting fusion across ``[B, 32, q_len, 128]``.

        Streams over ``q_token_chunk`` tokens (`1024` default) so transient ``cmp`` attention
        buffers stay ``< 64 MiB`` even at ``S = 32,768..131,072``.
        """
        target_dtype = u_slc_bhsd.dtype if out_dtype is None else out_dtype
        bsz, _, seq_len, _ = q_tilde_bhsd.shape
        n_cmp = k_cmp_bgnd.shape[2]
        device = q_tilde_bhsd.device
        q_off = int(q_offset)
        qb0 = int(qb_start)

        k_cf = k_cmp_bgnd.float()
        v_cf = v_cmp_bgnd.float()

        fused_chunks: list[torch.Tensor] = []
        ucmp_chunks: list[torch.Tensor] = []
        lsecmp_chunks: list[torch.Tensor] = []
        lam_cmp_chunks: list[torch.Tensor] = []
        lam_slc_chunks: list[torch.Tensor] = []

        step = max(base_block_size, int(q_token_chunk))
        use_chunk_ckpt = bool(torch.is_grad_enabled() and seq_len > step)

        for t0 in range(0, seq_len, step):
            t1 = min(t0 + step, seq_len)
            t_len = t1 - t0

            qblk_ids = (
                (torch.arange(q_off + t0, q_off + t1, device=device, dtype=torch.long) // base_block_size)
                - qb0
            )
            n_rem_tok = n_rem_per_qblk_bgmn.index_select(2, qblk_ids)
            ste_slice = (
                router_ste_per_qblk_bhm.index_select(2, qblk_ids)
                if router_ste_per_qblk_bhm is not None
                else None
            )

            def _fuse_chunk(
                q_c_in: torch.Tensor,
                g_c_in: torch.Tensor,
                u_slc_in: torch.Tensor,
                l_slc_in: torch.Tensor,
                k_cf_in: torch.Tensor,
                v_cf_in: torch.Tensor,
                ste_in: torch.Tensor | None = ste_slice,
                n_rem_in: torch.Tensor = n_rem_tok,
                tl: int = t_len,
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]:
                q_chunk = q_c_in.float()
                g_chunk = g_c_in.float()
                u_slc_c = u_slc_in.float()
                l_slc_c = l_slc_in.float()
                if ste_in is not None:
                    l_slc_c = l_slc_c + (ste_in - ste_in.detach())

                valid_rem = n_rem_in > 0
                row_has_rem_g = valid_rem.any(dim=-1)
                row_has_rem_h = row_has_rem_g.repeat_interleave(
                    self.gqa_group_size, dim=1
                )

                q_grp = q_chunk.reshape(
                    bsz, self.num_kv_heads, self.gqa_group_size, tl, self.head_dim
                )
                raw_dots = (
                    torch.einsum("bghtd,bgnd->bghtn", q_grp, k_cf_in) * self.sm_scale
                )
                if self.fusion_mode == "online_lse":
                    alpha = self.alpha_cmp.float().view(
                        1, self.num_kv_heads, self.gqa_group_size, 1, 1
                    )
                    scaled_dots = alpha * raw_dots
                else:
                    scaled_dots = raw_dots

                log_n_rem = torch.where(
                    valid_rem,
                    torch.log(n_rem_in.float().clamp_min(1.0)),
                    torch.zeros_like(n_rem_in, dtype=torch.float32),
                ).unsqueeze(2)

                valid_rem_h = valid_rem.unsqueeze(2).expand(
                    bsz, self.num_kv_heads, self.gqa_group_size, tl, n_cmp
                )
                s_cmp = torch.where(
                    valid_rem_h,
                    scaled_dots + log_n_rem,
                    torch.full_like(scaled_dots, float("-inf")),
                )
                safe_s_cmp = torch.where(
                    row_has_rem_g.view(bsz, self.num_kv_heads, 1, tl, 1),
                    s_cmp,
                    torch.zeros_like(s_cmp),
                )

                lse_cmp_raw = torch.logsumexp(safe_s_cmp, dim=-1).reshape(
                    bsz, self.num_qo_heads, tl
                )
                probs_cmp = torch.softmax(safe_s_cmp, dim=-1)
                u_cmp_raw = torch.einsum(
                    "bghtn,bgnd->bghtd", probs_cmp, v_cf_in
                ).reshape(bsz, self.num_qo_heads, tl, self.head_dim)

                u_cmp_c = torch.where(
                    row_has_rem_h.unsqueeze(-1), u_cmp_raw, torch.zeros_like(u_cmp_raw)
                )
                lse_cmp_c = torch.where(
                    row_has_rem_h,
                    lse_cmp_raw,
                    torch.full_like(lse_cmp_raw, float("-inf")),
                )

                qg_cat = torch.cat([q_chunk, g_chunk], dim=-1)
                if self.fusion_mode == "online_lse":
                    if slc_budget_tokens is not None:
                        n_rem_row_sum = (
                            n_rem_in.float()
                            .sum(dim=-1)
                            .repeat_interleave(self.gqa_group_size, dim=1)
                        )
                        scale_rem = torch.clamp(
                            float(slc_budget_tokens) / n_rem_row_sum.clamp_min(1.0),
                            max=1.0,
                        )
                        log_scale_rem_c: torch.Tensor | float = torch.log(
                            scale_rem.clamp_min(1.0e-12)
                        )
                    else:
                        log_scale_rem_c = 0.0
                    psi = self.delta_lh.float().view(
                        1, self.num_qo_heads, 1
                    ) + torch.einsum("bhtd,hd->bht", qg_cat, self.w_psi.float())
                    merge_logit = lse_cmp_raw + log_scale_rem_c + psi - l_slc_c
                    lam_cmp_c = torch.where(
                        row_has_rem_h,
                        torch.sigmoid(merge_logit),
                        torch.zeros_like(merge_logit),
                    )
                    lam_slc_c = 1.0 - lam_cmp_c
                else:
                    g_slc = torch.sigmoid(
                        self.nsa_b_slc.float().view(1, self.num_qo_heads, 1)
                        + torch.einsum("bhtd,hd->bht", qg_cat, self.nsa_w_slc.float())
                    )
                    g_cmp_raw = torch.sigmoid(
                        self.nsa_b_cmp.float().view(1, self.num_qo_heads, 1)
                        + torch.einsum("bhtd,hd->bht", qg_cat, self.nsa_w_cmp.float())
                    )
                    lam_slc_c = g_slc
                    lam_cmp_c = torch.where(
                        row_has_rem_h, g_cmp_raw, torch.zeros_like(g_cmp_raw)
                    )

                u_fused_c = (
                    lam_slc_c.unsqueeze(-1) * u_slc_c
                    + lam_cmp_c.unsqueeze(-1) * u_cmp_c
                ).to(target_dtype)
                return (
                    u_fused_c,
                    u_cmp_c.detach().to(target_dtype),
                    lse_cmp_c.detach(),
                    lam_cmp_c.detach(),
                    lam_slc_c.detach(),
                )

            if use_chunk_ckpt:
                u_fused_c, u_cmp_d, lse_cmp_d, lam_cmp_d, lam_slc_d = _torch_ckpt(
                    _fuse_chunk,
                    q_tilde_bhsd[:, :, t0:t1, :],
                    gate_bhsd[:, :, t0:t1, :],
                    u_slc_bhsd[:, :, t0:t1, :],
                    lse_slc_bhs[:, :, t0:t1],
                    k_cf,
                    v_cf,
                    use_reentrant=False,
                )
            else:
                u_fused_c, u_cmp_d, lse_cmp_d, lam_cmp_d, lam_slc_d = _fuse_chunk(
                    q_tilde_bhsd[:, :, t0:t1, :],
                    gate_bhsd[:, :, t0:t1, :],
                    u_slc_bhsd[:, :, t0:t1, :],
                    lse_slc_bhs[:, :, t0:t1],
                    k_cf,
                    v_cf,
                )

            fused_chunks.append(u_fused_c)
            ucmp_chunks.append(u_cmp_d)
            lsecmp_chunks.append(lse_cmp_d)
            lam_cmp_chunks.append(lam_cmp_d)
            lam_slc_chunks.append(lam_slc_d)

        return HNSARFusionResult(
            u_fused=torch.cat(fused_chunks, dim=2)
            if len(fused_chunks) > 1
            else fused_chunks[0],
            u_cmp=torch.cat(ucmp_chunks, dim=2)
            if len(ucmp_chunks) > 1
            else ucmp_chunks[0],
            lse_cmp=torch.cat(lsecmp_chunks, dim=2)
            if len(lsecmp_chunks) > 1
            else lsecmp_chunks[0],
            lambda_cmp=torch.cat(lam_cmp_chunks, dim=2)
            if len(lam_cmp_chunks) > 1
            else lam_cmp_chunks[0],
            lambda_slc=torch.cat(lam_slc_chunks, dim=2)
            if len(lam_slc_chunks) > 1
            else lam_slc_chunks[0],
        )


class HNSARKVSession:
    """Unified ``P=16`` paged KV + incremental block-64 ``AttnGate`` & ``cmp_64`` summary cache.

    Wraps Task 5's ``HierarchicalPagedKVCache`` (supporting both ``bfloat16`` and unit-scale
    ``nvfp4`` KV modes up to ``N = 1,048,576`` tokens) while incrementally caching:
    * ``k_gate_cache``: ``[B, 2, max_blocks64, 64] bfloat16`` (`6.5 MiB` across 13 layers at `128k`)
    * ``k_cmp64_cache`` & ``v_cmp64_cache``: ``[B, 2, max_blocks64, 128] bfloat16`` (`26.0 MiB` at `128k`)
    * ``tail_k_buf`` & ``tail_v_buf``: rolling ``[B, 2, 64, 128] bfloat16`` buffer for any active
      in-progress 64-token block (`N % 64 != 0`) so single-token decode updates run in ``O(1)``.
    """

    def __init__(
        self,
        kv_cache: HierarchicalPagedKVCache | None = None,
        *,
        batch_size: int = 1,
        max_seq_len: int = 131072,
        kv_mode: str = "bfloat16",
        num_qo_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        gate_dim: int = 64,
        base_block_size: int = 64,
        device: str | torch.device = "cuda",
        workspace_buffer: torch.Tensor | None = None,
    ) -> None:
        if kv_cache is None:
            kv_cache = HierarchicalPagedKVCache(
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                page_size=16,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                kv_mode=kv_mode,
                device=device,
                workspace_buffer=workspace_buffer,
            )
        self.kv_cache = kv_cache
        self.batch_size = kv_cache.batch_size
        self.num_qo_heads = kv_cache.num_qo_heads
        self.num_kv_heads = kv_cache.num_kv_heads
        self.head_dim = kv_cache.head_dim
        self.gate_dim = int(gate_dim)
        self.base_block_size = int(base_block_size)
        self.device = kv_cache.device

        self.max_blocks64 = (
            kv_cache.max_seq_len + self.base_block_size - 1
        ) // self.base_block_size

        self.k_gate_cache = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.max_blocks64, self.gate_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.k_cmp64_cache = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.max_blocks64, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.v_cmp64_cache = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.max_blocks64, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

        # Rolling 64-token tail buffer for O(1) incremental decode updates when seq_len % 64 != 0:
        self.tail_k_buf = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.base_block_size, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.tail_v_buf = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.base_block_size, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.num_committed_blocks64 = 0
        self.tail_len = 0

        # O(1) physical_page -> logical_page inverse lookup supporting arbitrary non-contiguous page tables:
        self._phys_to_logical = torch.full(
            (self.kv_cache.max_pages,), -1, dtype=torch.int32, device=self.device
        )
        self.refresh_page_table_inverse()

    def refresh_page_table_inverse(self) -> None:
        """Rebuild ``physical_page -> logical_page`` inverse lookup from ``kv_cache.page_table``."""
        self._phys_to_logical.fill_(-1)
        logical_ids = (
            torch.arange(
                self.kv_cache.max_pages_per_seq,
                dtype=torch.int32,
                device=self.device,
            )
            .unsqueeze(0)
            .expand(self.batch_size, -1)
        )
        flat_phys = self.kv_cache.page_table.reshape(-1).long()
        self._phys_to_logical[flat_phys] = logical_ids.reshape(-1)

    def reset(self) -> None:
        self.kv_cache.reset()
        self.num_committed_blocks64 = 0
        self.tail_len = 0

    @property
    def seq_len(self) -> int:
        return self.kv_cache.get_seq_length(0)

    @torch.no_grad()
    def append(
        self,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        core: "HNSARCore",
    ) -> None:
        """Append ``[B, 2, S_add, 128]`` tokens into ``kv_cache`` and incrementally update ``AttnGate`` & ``cmp_64``."""
        seq_add = int(k_tilde_bhsd.shape[2])
        if seq_add == 0:
            return
        self.kv_cache.append(k_tilde_bhsd, v_bhsd, kv_input_layout="BHSD")

        kb = k_tilde_bhsd.to(torch.bfloat16)
        vb = v_bhsd.to(torch.bfloat16)
        blk = self.base_block_size
        cursor = 0

        # 1. Fill any existing partial 64-token tail block first:
        if self.tail_len > 0:
            take = min(blk - self.tail_len, seq_add)
            self.tail_k_buf[:, :, self.tail_len : self.tail_len + take, :] = kb[
                :, :, :take, :
            ]
            self.tail_v_buf[:, :, self.tail_len : self.tail_len + take, :] = vb[
                :, :, :take, :
            ]
            self.tail_len += take
            cursor += take
            if self.tail_len == blk:
                b_idx = self.num_committed_blocks64
                kg = core.attn_gate.compute_block64_key_gate(self.tail_k_buf)
                kc, vc, _ = core.cmp_branch.compress_base_blocks64(
                    self.tail_k_buf, self.tail_v_buf
                )
                self.k_gate_cache[:, :, b_idx : b_idx + 1, :] = kg.to(torch.bfloat16)
                self.k_cmp64_cache[:, :, b_idx : b_idx + 1, :] = kc.to(torch.bfloat16)
                self.v_cmp64_cache[:, :, b_idx : b_idx + 1, :] = vc.to(torch.bfloat16)
                self.num_committed_blocks64 += 1
                self.tail_len = 0

        # 2. Vectorized bulk commit of all complete 64-token blocks:
        rem_add = seq_add - cursor
        num_full = rem_add // blk
        if num_full > 0:
            full_end = cursor + num_full * blk
            k_full = kb[:, :, cursor:full_end, :]
            v_full = vb[:, :, cursor:full_end, :]
            kg_full = core.attn_gate.compute_block64_key_gate(k_full)
            kc_full, vc_full, _ = core.cmp_branch.compress_base_blocks64(k_full, v_full)
            b0 = self.num_committed_blocks64
            b1 = b0 + num_full
            self.k_gate_cache[:, :, b0:b1, :] = kg_full.to(torch.bfloat16)
            self.k_cmp64_cache[:, :, b0:b1, :] = kc_full.to(torch.bfloat16)
            self.v_cmp64_cache[:, :, b0:b1, :] = vc_full.to(torch.bfloat16)
            self.num_committed_blocks64 = b1
            cursor = full_end

        # 3. Buffer any remaining `< 64`-token tail tokens:
        if cursor < seq_add:
            left = seq_add - cursor
            self.tail_k_buf[:, :, :left, :] = kb[:, :, cursor:seq_add, :]
            self.tail_v_buf[:, :, :left, :] = vb[:, :, cursor:seq_add, :]
            self.tail_len = left

    @torch.no_grad()
    def truncate_to(
        self,
        target_len: int,
        k_prefix_bhsd: torch.Tensor | None = None,
        v_prefix_bhsd: torch.Tensor | None = None,
    ) -> None:
        """O(1) exact rollback of ``kv_cache`` and 64-token summaries to ``target_len <= seq_len``."""
        tgt = int(target_len)
        cur = self.seq_len
        if tgt <= 0:
            self.reset()
            return
        if tgt >= cur:
            return

        blk = self.base_block_size
        rem64 = tgt % blk
        need_tail_restore = (tgt > (tgt // 16) * 16) or (rem64 > 0)
        if need_tail_restore and (k_prefix_bhsd is None or v_prefix_bhsd is None):
            k_log, v_log = self.kv_cache.dequantize_logical_kv(0)
            k_prefix_bhsd = k_log[:tgt].permute(1, 0, 2).unsqueeze(0).contiguous()
            v_prefix_bhsd = v_log[:tgt].permute(1, 0, 2).unsqueeze(0).contiguous()

        old_pages = (cur + 15) // 16
        full_pages = tgt // 16
        max_clear_p = min(old_pages + 1, self.kv_cache.max_pages_per_seq)
        if full_pages < max_clear_p:
            clear_phys = self.kv_cache.page_table[:, full_pages:max_clear_p].reshape(-1).long()
            self.kv_cache.k_min[clear_phys] = float("inf")
            self.kv_cache.k_max[clear_phys] = float("-inf")

        self.kv_cache.seq_lens.fill_(full_pages * 16)
        if tgt > full_pages * 16:
            assert k_prefix_bhsd is not None and v_prefix_bhsd is not None
            self.kv_cache.append(
                k_prefix_bhsd[:, :, full_pages * 16 : tgt, :],
                v_prefix_bhsd[:, :, full_pages * 16 : tgt, :],
                kv_input_layout="BHSD",
            )

        self.num_committed_blocks64 = tgt // blk
        self.tail_len = rem64
        if rem64 > 0:
            assert k_prefix_bhsd is not None and v_prefix_bhsd is not None
            self.tail_k_buf[:, :, :rem64, :] = k_prefix_bhsd[
                :, :, tgt - rem64 : tgt, :
            ].to(torch.bfloat16)
            self.tail_v_buf[:, :, :rem64, :] = v_prefix_bhsd[
                :, :, tgt - rem64 : tgt, :
            ].to(torch.bfloat16)

    @torch.no_grad()
    def active_block64_summaries(
        self,
        core: "HNSARCore",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(k_gate, k_cmp64, v_cmp64, valid_counts64)`` across all ``ceil(N / 64)`` cached blocks."""
        n_full = self.num_committed_blocks64
        if self.tail_len == 0:
            counts = torch.full(
                (n_full,),
                self.base_block_size,
                dtype=torch.int32,
                device=self.device,
            )
            return (
                self.k_gate_cache[:, :, :n_full, :],
                self.k_cmp64_cache[:, :, :n_full, :],
                self.v_cmp64_cache[:, :, :n_full, :],
                counts,
            )

        k_tail = self.tail_k_buf[:, :, : self.tail_len, :]
        v_tail = self.tail_v_buf[:, :, : self.tail_len, :]
        kg_tail = core.attn_gate.compute_block64_key_gate(k_tail).to(torch.bfloat16)
        kc_tail, vc_tail, _ = core.cmp_branch.compress_base_blocks64(k_tail, v_tail)
        kc_tail = kc_tail.to(torch.bfloat16)
        vc_tail = vc_tail.to(torch.bfloat16)

        if n_full == 0:
            counts = torch.tensor(
                [self.tail_len], dtype=torch.int32, device=self.device
            )
            return kg_tail, kc_tail, vc_tail, counts

        counts = torch.full(
            (n_full + 1,),
            self.base_block_size,
            dtype=torch.int32,
            device=self.device,
        )
        counts[-1] = self.tail_len
        return (
            torch.cat([self.k_gate_cache[:, :, :n_full, :], kg_tail], dim=2),
            torch.cat([self.k_cmp64_cache[:, :, :n_full, :], kc_tail], dim=2),
            torch.cat([self.v_cmp64_cache[:, :, :n_full, :], vc_tail], dim=2),
            counts,
        )


class _SharedHNSARKernelWorkspaces:
    """Process-local shared FlashInfer scratch buffers so 13 Global layers share 1 workspace."""

    _decode_ws_by_dev: dict[torch.device, torch.Tensor] = {}
    _bsr_by_dev: dict[torch.device, tuple[torch.Tensor, flashinfer.BlockSparseAttentionWrapper]] = {}
    _session_counter: int = 0

    @classmethod
    def get_decode_workspace(
        cls,
        device: torch.device,
        min_bytes: int = 64 * 1024 * 1024,
    ) -> torch.Tensor:
        buf = cls._decode_ws_by_dev.get(device)
        if buf is None or buf.nbytes < min_bytes:
            buf = torch.zeros(min_bytes, dtype=torch.uint8, device=device)
            cls._decode_ws_by_dev[device] = buf
        return buf

    @classmethod
    def get_bsr_wrapper(
        cls,
        device: torch.device,
        min_bytes: int = 400 * 1024 * 1024,
    ) -> flashinfer.BlockSparseAttentionWrapper:
        pair = cls._bsr_by_dev.get(device)
        if pair is None or pair[0].nbytes < min_bytes:
            ws = torch.empty(min_bytes, dtype=torch.uint8, device=device)
            wrapper = flashinfer.BlockSparseAttentionWrapper(ws)
            cls._bsr_by_dev[device] = (ws, wrapper)
            return wrapper
        return pair[1]

    @classmethod
    def release_all(cls) -> None:
        cls._bsr_by_dev.clear()
        cls._decode_ws_by_dev.clear()
        try:
            from muse_sparse.attention.baseline_quest_xattention import (
                _SharedTier1KernelWorkspaces,
            )

            _SharedTier1KernelWorkspaces.release_all()
        except Exception:
            pass

    @classmethod
    def mint_session_token(cls) -> int:
        cls._session_counter += 1
        return cls._session_counter


@dataclass
class HNSARForwardResult:
    """Rich output bundle from ``HNSARCore`` for forward execution, unit tests, and Stage 1-3 training."""

    u_fused: torch.Tensor
    u_slc: torch.Tensor
    u_cmp: torch.Tensor
    lse_slc: torch.Tensor
    lse_cmp: torch.Tensor
    lambda_cmp: torch.Tensor
    lambda_slc: torch.Tensor
    n_rem: torch.Tensor
    budget_plan: HNSARBudgetPlan
    slc_active_tokens_per_kv: torch.Tensor
    cmp_active_blocks_per_kv: torch.Tensor
    total_active_tokens_per_kv: torch.Tensor


class HNSARCore(nn.Module):
    """Complete per-layer Tier-2 ``H-NSAR`` engine (`483,680` trainable params/layer; `6,287,840` across 13 layers)."""

    def __init__(
        self,
        config: HNSARConfig | None = None,
        layer_idx: int = 3,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = HNSARConfig() if config is None else config
        self.layer_idx = int(layer_idx)

        self.attn_gate = SeerAttentionRAttnGate(
            num_qo_heads=self.config.num_qo_heads,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            gate_dim=self.config.gate_dim,
            block_size=self.config.base_block_size,
            param_dtype=self.config.param_dtype,
            device=device,
        )
        self.cmp_branch = HNSARCoarseCompressionBranch(
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            base_block_size=self.config.base_block_size,
            param_dtype=self.config.param_dtype,
            device=device,
        )
        self.fusion = HNSARBranchFusion(
            num_qo_heads=self.config.num_qo_heads,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            fusion_mode=self.config.fusion_mode,
            param_dtype=self.config.param_dtype,
            device=device,
        )
        self._bsr_workspace: torch.Tensor | None = None
        self._bsr_wrapper: flashinfer.BlockSparseAttentionWrapper | None = None

    def _get_bsr_wrapper(
        self, device: torch.device, min_bytes: int = 400 * 1024 * 1024
    ) -> flashinfer.BlockSparseAttentionWrapper:
        return _SharedHNSARKernelWorkspaces.get_bsr_wrapper(
            device=device, min_bytes=min_bytes
        )

    def release_workspaces(self) -> None:
        """Release lazy FlashInfer BSR scratch workspace when switching back to Flex/decode."""
        self._bsr_wrapper = None
        self._bsr_workspace = None
        _SharedHNSARKernelWorkspaces.release_all()

    def _execute_prefill_slc(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        blk_mask_2kv: torch.Tensor,
        backend: PrefillBackend,
        qb_start: int = 0,
        q_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 64x64 causal block-sparse ``slc`` attention returning ``(u_slc [B,32,q_len,128], lse_slc [B,32,q_len] ln)``."""
        bsz, h_q, q_len, dim = q_tilde_bhsd.shape
        _, _, k_len, _ = k_tilde_bhsd.shape
        h_kv = self.config.num_kv_heads
        grp = self.config.gqa_group_size
        blk = self.config.base_block_size
        mb, nb = blk_mask_2kv.shape[2], blk_mask_2kv.shape[3]
        device = q_tilde_bhsd.device
        q_off = int(q_offset)
        qb0 = int(qb_start)

        # 1. Full-sequence FlexAttention BlockMask backend (`q_offset == 0` & `q_len == k_len`):
        if backend == "flex" and q_off == 0 and q_len == k_len:
            q_bf16 = (
                q_tilde_bhsd
                if q_tilde_bhsd.dtype == torch.bfloat16
                else q_tilde_bhsd.to(torch.bfloat16)
            )
            k_bf16 = (
                k_tilde_bhsd
                if k_tilde_bhsd.dtype == torch.bfloat16
                else k_tilde_bhsd.to(torch.bfloat16)
            )
            v_bf16 = (
                v_bhsd if v_bhsd.dtype == torch.bfloat16 else v_bhsd.to(torch.bfloat16)
            )
            bm = build_flex_block_mask_from_2kv(
                blk_mask_2kv=blk_mask_2kv,
                seq_len=k_len,
                num_qo_heads=h_q,
                block_size=blk,
            )
            compiled_flex = _get_compiled_flex_attention()
            u_slc, lse_slc = compiled_flex(
                q_bf16,
                k_bf16,
                v_bf16,
                block_mask=bm,
                scale=self.config.sm_scale,
                enable_gqa=True,
                return_lse=True,
                kernel_options={"BLOCK_M": blk, "BLOCK_N": blk},
            )
            return u_slc.to(q_tilde_bhsd.dtype), lse_slc.float()

        # 2. Vectorized exact float32 block-masked reference:
        if backend == "reference":
            u_ref = torch.zeros(
                (bsz, h_q, q_len, dim), dtype=torch.float32, device=device
            )
            lse_ref = torch.zeros(
                (bsz, h_q, q_len), dtype=torch.float32, device=device
            )
            if q_off == 0 and q_len == k_len:
                q_pos = torch.arange(q_len, device=device).view(q_len, 1)
                k_pos = torch.arange(k_len, device=device).view(1, k_len)
                qb_of_t = q_pos // blk
                kb_of_j = k_pos // blk
                causal_tok = k_pos <= q_pos
                for b in range(bsz):
                    for g in range(h_kv):
                        tok_mask = blk_mask_2kv[b, g][qb_of_t, kb_of_j] & causal_tok
                        qh = q_tilde_bhsd[b, g * grp : (g + 1) * grp].float()
                        kh = k_tilde_bhsd[b, g].float()
                        vh = v_bhsd[b, g].float()
                        logits = torch.matmul(qh, kh.T) * self.config.sm_scale
                        logits = logits.masked_fill(~tok_mask.unsqueeze(0), float("-inf"))
                        lse_ref[b, g * grp : (g + 1) * grp] = torch.logsumexp(
                            logits, dim=-1
                        )
                        u_ref[b, g * grp : (g + 1) * grp] = torch.matmul(
                            torch.softmax(logits, dim=-1), vh
                        )
                return u_ref.to(q_tilde_bhsd.dtype), lse_ref

            kf = k_tilde_bhsd.float()
            vf = v_bhsd.float()
            qf = q_tilde_bhsd.float().view(bsz, h_kv, grp, q_len, dim)
            intra_off = torch.arange(blk, device=device, dtype=torch.long).unsqueeze(0)

            for r in range(mb):
                qb_g = qb0 + r
                t_glob0 = max(q_off, qb_g * blk)
                t_glob1 = min(q_off + q_len, (qb_g + 1) * blk)
                if t_glob0 >= t_glob1:
                    continue
                loc0 = t_glob0 - q_off
                loc1 = t_glob1 - q_off
                q_pos_r = torch.arange(t_glob0, t_glob1, device=device).unsqueeze(1)

                for b in range(bsz):
                    for g in range(h_kv):
                        sel_kb = torch.nonzero(blk_mask_2kv[b, g, r], as_tuple=True)[0]
                        if sel_kb.numel() == 0:
                            continue
                        cand_idx = (sel_kb.unsqueeze(1) * blk + intra_off).reshape(-1)
                        valid_idx = cand_idx[cand_idx < k_len]
                        k_cat = kf[b, g].index_select(0, valid_idx)
                        v_cat = vf[b, g].index_select(0, valid_idx)
                        k_pos_r = valid_idx.unsqueeze(0)
                        logits = (
                            torch.matmul(qf[b, g, :, loc0:loc1, :], k_cat.T)
                            * self.config.sm_scale
                        )
                        logits = logits.masked_fill(
                            (k_pos_r > q_pos_r).unsqueeze(0), float("-inf")
                        )
                        row_lse = torch.logsumexp(logits, dim=-1)
                        probs = torch.exp(logits - row_lse.unsqueeze(-1))
                        u_ref[b, g * grp : (g + 1) * grp, loc0:loc1, :] = torch.matmul(
                            probs, v_cat
                        )
                        lse_ref[b, g * grp : (g + 1) * grp, loc0:loc1] = row_lse

            return u_ref.to(q_tilde_bhsd.dtype), lse_ref

        # 3. FlashInfer BlockSparseAttentionWrapper (`64x64`), supporting full (`q_offset == 0`)
        #    and rectangular chunked (`q_offset >= 0`, including arbitrary unaligned `q_offset % 64 != 0`
        #    via `pad_q_left = q_off - qb0 * 64` block-grid alignment!) KV-cached prefill!
        if backend not in ("flashinfer_bsr", "flex"):
            raise ValueError(f"Unsupported prefill_backend={backend!r}")
        if torch.is_grad_enabled() and (
            q_tilde_bhsd.requires_grad
            or k_tilde_bhsd.requires_grad
            or v_bhsd.requires_grad
        ):
            raise RuntimeError(
                "flashinfer_bsr / rectangular chunked prefill is forward-only; use full-sequence prefill_backend='flex' for autograd."
            )

        s_q_pad = mb * blk
        s_k_pad = nb * blk
        pad_q_left = q_off - qb0 * blk
        pad_q_right = s_q_pad - pad_q_left - q_len
        pad_k = s_k_pad - k_len

        q_bf16 = q_tilde_bhsd.to(torch.bfloat16)
        k_bf16 = k_tilde_bhsd.to(torch.bfloat16)
        v_bf16 = v_bhsd.to(torch.bfloat16)
        if pad_q_left > 0 or pad_q_right > 0:
            q_bf16 = F.pad(q_bf16, (0, 0, pad_q_left, pad_q_right))
        if pad_k > 0:
            k_bf16 = F.pad(k_bf16, (0, 0, 0, pad_k))
            v_bf16 = F.pad(v_bf16, (0, 0, 0, pad_k))

        bsr = self._get_bsr_wrapper(device)
        u_out = torch.empty(
            (bsz, h_q, q_len, dim), dtype=torch.bfloat16, device=device
        )
        lse_out = torch.empty(
            (bsz, h_q, q_len), dtype=torch.float32, device=device
        )

        # Square top-left causal fastpath (`q_offset == 0` and `s_q_pad == s_k_pad`):
        # Note: when `q_offset == 0`, even if `pad_k > 0` (`k_len % 64 != 0`), causal masking
        # guarantees queries `0..k_len-1` never attend to padded keys `>= k_len`!
        if q_off == 0 and s_q_pad == s_k_pad:
            q_blk = torch.arange(nb, device=device).view(nb, 1)
            k_blk = torch.arange(nb, device=device).view(1, nb)
            for b in range(bsz):
                for g in range(h_kv):
                    m_bg = blk_mask_2kv[b, g] & (k_blk <= q_blk)  # [NB, NB]
                    counts = m_bg.sum(dim=-1, dtype=torch.int32)
                    indptr = torch.zeros((nb + 1,), dtype=torch.int32, device=device)
                    indptr[1:] = torch.cumsum(counts, dim=0)
                    _, cols = torch.nonzero(m_bg, as_tuple=True)
                    indices = cols.to(torch.int32).contiguous()

                    bsr.plan(
                        indptr,
                        indices,
                        M=s_k_pad,
                        N=s_k_pad,
                        R=blk,
                        C=blk,
                        num_qo_heads=grp,
                        num_kv_heads=1,
                        head_dim=dim,
                        causal=True,
                        pos_encoding_mode="NONE",
                        sm_scale=self.config.sm_scale,
                        q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16,
                        o_data_type=torch.bfloat16,
                    )
                    qg = (
                        q_bf16[b, g * grp : (g + 1) * grp]
                        .transpose(0, 1)
                        .contiguous()
                    )
                    kg = k_bf16[b, g : g + 1].transpose(0, 1).contiguous()
                    vg = v_bf16[b, g : g + 1].transpose(0, 1).contiguous()
                    out_g, lse_g_base2 = bsr.run(qg, kg, vg, return_lse=True)
                    u_out[b, g * grp : (g + 1) * grp] = out_g[:q_len].transpose(0, 1)
                    lse_g_hs = (
                        lse_g_base2[:q_len].transpose(0, 1)
                        if lse_g_base2.shape[0] == s_k_pad
                        else lse_g_base2[:, :q_len]
                    )
                    lse_out[b, g * grp : (g + 1) * grp] = lse_g_hs.float() * _LN2

            return u_out.to(q_tilde_bhsd.dtype), lse_out

        # Rectangular chunked KV-cached prefill (`q_offset > 0, q_offset % 64 == 0`):
        # Split strictly-past full 64x64 blocks (`causal=False` BSR) + batched causal diagonal 64x64 Online-LSE merge!
        num_full_k_blks = k_len // blk
        qb_glob_vec = torch.arange(qb0, qb0 + mb, device=device).view(mb, 1)
        kb_glob_vec = torch.arange(nb, device=device).view(1, nb)
        full_off_mask_2d = (kb_glob_vec < qb_glob_vec) & (kb_glob_vec < num_full_k_blks)

        intra_i = torch.arange(blk, device=device).view(1, 1, blk, 1)
        intra_j = torch.arange(blk, device=device).view(1, 1, 1, blk)

        for b in range(bsz):
            for g in range(h_kv):
                off_m = blk_mask_2kv[b, g] & full_off_mask_2d  # [MB, NB]
                qg = q_bf16[b, g * grp : (g + 1) * grp].transpose(0, 1).contiguous()
                kg = k_bf16[b, g : g + 1].transpose(0, 1).contiguous()
                vg = v_bf16[b, g : g + 1].transpose(0, 1).contiguous()

                if bool(off_m.any().item()):
                    counts = off_m.sum(dim=-1, dtype=torch.int32)
                    indptr = torch.zeros((mb + 1,), dtype=torch.int32, device=device)
                    indptr[1:] = torch.cumsum(counts, dim=0)
                    _, cols = torch.nonzero(off_m, as_tuple=True)
                    indices = cols.to(torch.int32).contiguous()
                    bsr.plan(
                        indptr,
                        indices,
                        M=s_q_pad,
                        N=s_k_pad,
                        R=blk,
                        C=blk,
                        num_qo_heads=grp,
                        num_kv_heads=1,
                        head_dim=dim,
                        causal=False,
                        pos_encoding_mode="NONE",
                        sm_scale=self.config.sm_scale,
                        q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16,
                        o_data_type=torch.bfloat16,
                    )
                    out_off_raw, lse_off_b2 = bsr.run(qg, kg, vg, return_lse=True)
                    out_off = out_off_raw.float()
                    lse_off = (
                        lse_off_b2.float()
                        if lse_off_b2.shape[0] == s_q_pad
                        else lse_off_b2.T.float()
                    ) * _LN2
                    row_has_off = counts.repeat_interleave(blk).unsqueeze(1) > 0
                    lse_off = torch.where(
                        row_has_off, lse_off, torch.full_like(lse_off, float("-inf"))
                    )
                    out_off = torch.where(
                        row_has_off.unsqueeze(-1), out_off, torch.zeros_like(out_off)
                    )
                else:
                    out_off = torch.zeros(
                        (s_q_pad, grp, dim), dtype=torch.float32, device=device
                    )
                    lse_off = torch.full(
                        (s_q_pad, grp), float("-inf"), dtype=torch.float32, device=device
                    )

                diag_kb = torch.arange(qb0, qb0 + mb, device=device, dtype=torch.long)
                q_blks = qg.view(mb, blk, grp, dim).permute(0, 2, 1, 3).float()
                k_all_blks = kg[:, 0, :].view(nb, blk, dim).float()
                v_all_blks = vg[:, 0, :].view(nb, blk, dim).float()
                k_diag = k_all_blks[diag_kb].unsqueeze(1)
                v_diag = v_all_blks[diag_kb].unsqueeze(1)

                diag_logits = (
                    torch.matmul(q_blks, k_diag.transpose(-1, -2)) * self.config.sm_scale
                )
                k_glob_diag = diag_kb.view(mb, 1, 1, 1) * blk + intra_j
                diag_sel = blk_mask_2kv[
                    b, g, torch.arange(mb, device=device), diag_kb
                ].view(mb, 1, 1, 1)
                diag_valid = (intra_j <= intra_i) & (k_glob_diag < k_len) & diag_sel
                diag_has_any = diag_valid.any(dim=-1, keepdim=True)
                diag_logits = diag_logits.masked_fill(~diag_valid, float("-inf"))
                safe_diag_logits = torch.where(
                    diag_has_any, diag_logits, torch.zeros_like(diag_logits)
                )
                lse_diag_blk = torch.where(
                    diag_has_any.squeeze(-1),
                    torch.logsumexp(safe_diag_logits, dim=-1),
                    torch.full((mb, grp, blk), float("-inf"), device=device),
                )
                probs_diag = (
                    torch.softmax(safe_diag_logits, dim=-1) * diag_has_any.float()
                )
                out_diag_blk = torch.matmul(probs_diag, v_diag)

                lse_diag = lse_diag_blk.permute(0, 2, 1).reshape(s_q_pad, grp)
                out_diag = out_diag_blk.permute(0, 2, 1, 3).reshape(s_q_pad, grp, dim)

                lse_tot = torch.logaddexp(lse_off, lse_diag)
                safe_tot = torch.where(
                    torch.isfinite(lse_tot), lse_tot, torch.zeros_like(lse_tot)
                )
                w_off = torch.where(
                    torch.isfinite(lse_off),
                    torch.exp(lse_off - safe_tot),
                    torch.zeros_like(lse_off),
                ).unsqueeze(-1)
                w_diag = torch.where(
                    torch.isfinite(lse_diag),
                    torch.exp(lse_diag - safe_tot),
                    torch.zeros_like(lse_diag),
                ).unsqueeze(-1)
                merged = (w_off * out_off + w_diag * out_diag)[
                    pad_q_left : pad_q_left + q_len
                ]
                u_out[b, g * grp : (g + 1) * grp] = merged.transpose(0, 1).to(
                    torch.bfloat16
                )
                lse_out[b, g * grp : (g + 1) * grp] = lse_tot[
                    pad_q_left : pad_q_left + q_len
                ].transpose(0, 1)

        return u_out.to(q_tilde_bhsd.dtype), lse_out

    @staticmethod
    def _compute_prefill_n_rem_per_qblk(
        blk_mask_2kv: torch.Tensor,
        valid_counts64: torch.Tensor,
        dyadic_level_m: int,
        seq_len: int,
        base_block_size: int = 64,
        qb_start: int = 0,
    ) -> torch.Tensor:
        """Compute exact remaining unselected causal tokens ``n_rem [B, 2, MB, N_cmp]`` (`int32`).

        Enforces strict causal safety: a dyadic coarse block ``b`` of span ``B_cmp = 64 * 2^m`` is
        eligible for query block ``q`` ONLY when its entire span lies strictly in the completed
        causal past of query block ``q`` (``(b + 1) * 2^m <= q``), preventing any future-token
        leakage inside coarse summaries!
        """
        bsz, n_kv, mb, nb = blk_mask_2kv.shape
        device = blk_mask_2kv.device
        qb0 = int(qb_start)

        q_idx = torch.arange(qb0, qb0 + mb, device=device).view(1, 1, mb, 1)
        k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)

        # Completed past 64-token blocks strictly before diagonal block q (`k < q`):
        # Diagonal block `k == q` is ALWAYS selected in `blk_mask_2kv`, so its causal tokens `[64q..t]`
        # always have 0 unselected remainder!
        past_unselected_64 = (k_idx < q_idx) & (~blk_mask_2kv)
        rem_64 = torch.where(
            past_unselected_64,
            valid_counts64.view(1, 1, 1, nb),
            torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=device),
        )  # [B, 2, MB, NB]

        if dyadic_level_m <= 0:
            return rem_64

        group = 1 << int(dyadic_level_m)
        n_super = (nb + group - 1) // group
        pad_blks = n_super * group - nb
        if pad_blks > 0:
            rem_64 = F.pad(rem_64, (0, pad_blks), value=0)

        rem_super = rem_64.view(bsz, n_kv, mb, n_super, group).sum(dim=-1).to(torch.int32)

        # Mask out any dyadic super-block whose span extends into or beyond query block q
        # (`(b + 1) * group > q`) so no future tokens (> t) ever enter a coarse summary logit!
        super_end_blk64 = (
            torch.arange(1, n_super + 1, device=device).view(1, 1, 1, n_super) * group
        )
        completed_super = super_end_blk64 <= q_idx
        return torch.where(completed_super, rem_super, torch.zeros_like(rem_super))

    def forward_prefill(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        gate_bhsd: torch.Tensor,
        *,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        backend: PrefillBackend | None = None,
        kv_session: HNSARKVSession | None = None,
        q_offset: int | None = None,
        session_already_updated: bool = False,
    ) -> HNSARForwardResult:
        """Execute full (`q_offset=0`) or chunked (`q_offset = k_len - q_len`) ``H-NSAR`` prefill."""
        bsz, h_q, q_len, _ = q_tilde_bhsd.shape
        _, h_kv, k_len, _ = k_tilde_bhsd.shape
        device = q_tilde_bhsd.device
        blk = self.config.base_block_size
        q_off = (k_len - q_len) if q_offset is None else int(q_offset)
        if q_off < 0 or q_off + q_len != k_len:
            raise ValueError(
                f"Invalid chunked prefill geometry: q_len={q_len}, k_len={k_len}, q_offset={q_off}"
            )
        qb_start = q_off // blk

        b_cap = (
            self.config.budget_cap
            if budget_cap is None and budget_ratio is None
            else budget_cap
        )
        b_rat = self.config.budget_ratio if budget_ratio is None else budget_ratio
        active_backend: PrefillBackend = (
            self.config.prefill_backend if backend is None else backend
        )

        if kv_session is not None and not session_already_updated:
            kv_session.append(
                k_tilde_bhsd[:, :, q_off:k_len, :].detach(),
                v_bhsd[:, :, q_off:k_len, :].detach(),
                self,
            )

        plan = compute_hnsar_budget_plan(
            seq_len=k_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            decode_granularity="block64_as_4x16",
            fine16_candidate_multiplier=self.config.fine16_candidate_multiplier,
        )

        # Fast exact FlashAttention-2 dense causal passthrough for KV-cached inference chunks
        # whenever `B_eff >= prefix_len` holds across the entire chunk (`n_rem == 0` everywhere):
        if (
            not torch.is_grad_enabled()
            and q_off > 0
            and plan.is_dense_passthrough
            and active_backend != "reference"
        ):
            min_plan = compute_hnsar_budget_plan(
                seq_len=q_off + 1,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                fractional_min_budget=self.config.fractional_min_budget,
                fractional_hard_cap=self.config.fractional_hard_cap,
                decode_granularity="block64_as_4x16",
                fine16_candidate_multiplier=self.config.fine16_candidate_multiplier,
            )
            if min_plan.is_dense_passthrough:
                u_bshd = flash_attn_func(
                    q_tilde_bhsd.transpose(1, 2).to(torch.bfloat16),
                    k_tilde_bhsd.transpose(1, 2).to(torch.bfloat16),
                    v_bhsd.transpose(1, 2).to(torch.bfloat16),
                    causal=True,
                    softmax_scale=self.config.sm_scale,
                )
                u_slc_fast = u_bshd.transpose(1, 2).to(q_tilde_bhsd.dtype)
                if self.fusion.fusion_mode == "nsa_sigmoid":
                    qg_cat = torch.cat(
                        [q_tilde_bhsd.float(), gate_bhsd.float()], dim=-1
                    )
                    lam_slc_fast = torch.sigmoid(
                        self.fusion.nsa_b_slc.float().view(1, h_q, 1)
                        + torch.einsum(
                            "bhtd,hd->bht", qg_cat, self.fusion.nsa_w_slc.float()
                        )
                    )
                    u_fused_fast = (
                        u_slc_fast.float() * lam_slc_fast.unsqueeze(-1)
                    ).to(q_tilde_bhsd.dtype)
                else:
                    lam_slc_fast = torch.ones(
                        (bsz, h_q, q_len), dtype=torch.float32, device=device
                    )
                    u_fused_fast = u_slc_fast

                mb_fast = max(1, ((k_len + blk - 1) // blk) - qb_start)
                n_rem_zero = torch.zeros(
                    (bsz, h_kv, mb_fast, plan.cmp_total_blocks),
                    dtype=torch.int32,
                    device=device,
                )
                slc_tok_fast = torch.full(
                    (bsz, h_kv), k_len, dtype=torch.int32, device=device
                )
                cmp_zero = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
                return HNSARForwardResult(
                    u_fused=u_fused_fast,
                    u_slc=u_slc_fast,
                    u_cmp=torch.zeros_like(u_slc_fast),
                    lse_slc=torch.zeros(
                        (bsz, h_q, q_len), dtype=torch.float32, device=device
                    ),
                    lse_cmp=torch.full(
                        (bsz, h_q, q_len),
                        float("-inf"),
                        dtype=torch.float32,
                        device=device,
                    ),
                    lambda_cmp=torch.zeros(
                        (bsz, h_q, q_len), dtype=torch.float32, device=device
                    ),
                    lambda_slc=lam_slc_fast,
                    n_rem=n_rem_zero,
                    budget_plan=plan,
                    slc_active_tokens_per_kv=slc_tok_fast,
                    cmp_active_blocks_per_kv=cmp_zero,
                    total_active_tokens_per_kv=slc_tok_fast,
                )

        # 1. Fine `slc` routing (`SeerAttention-R AttnGate`) & block-sparse kernel execution:
        #    Reuse incremental `kv_session` block-64 summaries during `no_grad` chunked prefill!
        can_reuse_session_summaries = (
            not torch.is_grad_enabled()
            and kv_session is not None
            and kv_session.seq_len == k_len
            and kv_session.batch_size == bsz
        )
        if can_reuse_session_summaries:
            assert kv_session is not None
            k_gate, k_cmp64, v_cmp64, valid_counts64 = (
                kv_session.active_block64_summaries(self)
            )
        else:
            k_gate = self.attn_gate.compute_block64_key_gate(k_tilde_bhsd)
            k_cmp64, v_cmp64, valid_counts64 = self.cmp_branch.compress_base_blocks64(
                k_tilde_bhsd, v_bhsd
            )

        group_scores, head_scores = self.attn_gate.score_prefill_blocks(
            q_tilde_bhsd,
            k_gate,
            gate_bhsd=gate_bhsd,
            q_block_chunk=self.config.router_q_block_chunk,
            q_offset=q_off,
        )
        # Tight-budget (`B_eff <= fine16_budget_threshold`) inference hybrid scoring: combine learned
        # semantic AttnGate scores with exact strided-antidiagonal XAttention (`stride=8`) inner-product
        # scores so random verbatim hex needles and multi-file code symbols are never dropped by `d_g=64` pooling.
        if (
            not torch.is_grad_enabled()
            and not plan.is_dense_passthrough
            and plan.effective_budget <= int(self.config.fine16_budget_threshold)
        ):
            from .baseline_quest_xattention import score_xattention_blocks

            xattn_scores, _, _ = score_xattention_blocks(
                q_tilde_bhsd=q_tilde_bhsd,
                k_tilde_bhsd=k_tilde_bhsd,
                gate_bhsd=gate_bhsd,
                q_head_weights=self.attn_gate.q_head_weights(),
                q_offset=q_off,
                block_size=blk,
                stride=8,
            )
            mb_s, nb_s = group_scores.shape[2], group_scores.shape[3]
            q_idx_s = torch.arange(qb_start, qb_start + mb_s, device=device).view(
                mb_s, 1
            )
            k_idx_s = torch.arange(nb_s, device=device).view(1, nb_s)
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

        blk_mask_2kv = self.attn_gate.build_prefill_block_mask(
            group_scores,
            seq_len=k_len,
            config=self.config,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            qb_start=qb_start,
        )  # [B, 2, MB, NB]

        u_slc, lse_slc = self._execute_prefill_slc(
            q_tilde_bhsd=q_tilde_bhsd,
            k_tilde_bhsd=k_tilde_bhsd,
            v_bhsd=v_bhsd,
            blk_mask_2kv=blk_mask_2kv,
            backend=active_backend,
            qb_start=qb_start,
            q_offset=q_off,
        )

        # Optional zero-forward-bias Straight-Through Estimator for end-to-end Stage-2/3 router gradients:
        ste_term: torch.Tensor | None = None
        if (
            torch.is_grad_enabled()
            and self.config.enable_router_ste
            and not plan.is_dense_passthrough
        ):
            mb, nb = group_scores.shape[2], group_scores.shape[3]
            q_idx = torch.arange(qb_start, qb_start + mb, device=device).view(1, 1, mb, 1)
            k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)
            causal_4d = k_idx <= q_idx
            log_p_head = F.log_softmax(
                head_scores.masked_fill(~causal_4d, float("-inf")), dim=-1
            )
            log_p_head = torch.where(causal_4d, log_p_head, torch.zeros_like(log_p_head))
            sel_32 = (
                (blk_mask_2kv & (k_idx <= q_idx))
                .repeat_interleave(self.config.gqa_group_size, dim=1)
                .float()
            )
            sel_mean = (log_p_head * sel_32).sum(dim=-1) / sel_32.sum(dim=-1).clamp_min(
                1.0
            )
            ste_term = -float(self.config.router_ste_weight) * sel_mean  # [B, 32, MB]

        # 2. Coarse `cmp` summaries + dyadic 2^m pyramid + strict zero-double-counting `n_rem`:
        k_cmp, v_cmp = self.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        n_rem_qblk = self._compute_prefill_n_rem_per_qblk(
            blk_mask_2kv=blk_mask_2kv,
            valid_counts64=valid_counts64,
            dyadic_level_m=plan.dyadic_level_m,
            seq_len=k_len,
            base_block_size=self.config.base_block_size,
            qb_start=qb_start,
        )  # [B, 2, MB, N_cmp]

        # 3. Convex Online-LSE Partition Merge (or NSA Sigmoid Gate ablation):
        slc_cap_prefill = (
            None
            if plan.is_dense_passthrough
            else float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        )
        fusion_res = self.fusion.forward_prefill(
            q_tilde_bhsd=q_tilde_bhsd,
            gate_bhsd=gate_bhsd,
            u_slc_bhsd=u_slc,
            lse_slc_bhs=lse_slc,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_per_qblk_bgmn=n_rem_qblk,
            base_block_size=self.config.base_block_size,
            q_token_chunk=self.config.cmp_q_token_chunk,
            router_ste_per_qblk_bhm=ste_term,
            out_dtype=q_tilde_bhsd.dtype,
            q_offset=q_off,
            qb_start=qb_start,
            slc_budget_tokens=slc_cap_prefill,
        )

        # Final query block (`mb - 1`, causal length `seq_len`) active budget accounting:
        last_mask = blk_mask_2kv[:, :, -1, :]  # [B, 2, NB]
        slc_tok_last = (
            last_mask.to(torch.int32) * valid_counts64.view(1, 1, -1)
        ).sum(dim=-1)  # [B, 2]
        cmp_active_last = (n_rem_qblk[:, :, -1, :] > 0).sum(
            dim=-1, dtype=torch.int32
        )  # [B, 2]
        total_active_last = slc_tok_last + cmp_active_last

        return HNSARForwardResult(
            u_fused=fusion_res.u_fused,
            u_slc=u_slc,
            u_cmp=fusion_res.u_cmp,
            lse_slc=lse_slc,
            lse_cmp=fusion_res.lse_cmp,
            lambda_cmp=fusion_res.lambda_cmp,
            lambda_slc=fusion_res.lambda_slc,
            n_rem=n_rem_qblk,
            budget_plan=plan,
            slc_active_tokens_per_kv=slc_tok_last,
            cmp_active_blocks_per_kv=cmp_active_last,
            total_active_tokens_per_kv=total_active_last,
        )

    def _score_candidate_subpages_fine16(
        self,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_session: HNSARKVSession,
        cand_blocks_bgk: torch.Tensor,
        sink_pages: int,
        tail_pages: int,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score ONLY the ``4 * M_cand`` candidate 16-token sub-pages via exact NoPE Quest upper bounds.

        Complexity is ``O(M_cand)`` (`320` pages at `4k`, `160` pages at `2k`) regardless of
        whether total cached sequence length is `128k` or `1,048,576` (`1M`) tokens!

        Returns:
            ``(cand_logical_pages [B, 2, 4*M_cand], cand_quest_scores [B, 2, 4*M_cand])``.
        """
        kv_cache = kv_session.kv_cache
        bsz = q_tilde_bhd.shape[0]
        h_kv = self.config.num_kv_heads
        grp = self.config.gqa_group_size
        dim = self.config.head_dim
        device = q_tilde_bhd.device

        num_pages_vec = kv_cache.num_valid_pages_tensor()  # [B]
        m_cand = cand_blocks_bgk.shape[-1]
        sub_offsets = torch.arange(4, device=device, dtype=torch.long).view(1, 1, 1, 4)
        cand_pages = (
            cand_blocks_bgk.long().unsqueeze(-1) * 4 + sub_offsets
        ).reshape(bsz, h_kv, m_cand * 4)  # [B, 2, P_cand]
        p_cand = cand_pages.shape[-1]

        valid_cand = cand_pages < num_pages_vec.view(bsz, 1, 1)
        safe_logical = cand_pages.clamp(min=0, max=kv_cache.max_pages_per_seq - 1)

        # Gather physical pages per batch row: page_table is [B, max_pages_per_seq]
        pt_exp = kv_cache.page_table.unsqueeze(1).expand(bsz, h_kv, -1)
        phys_pages = torch.gather(pt_exp, 2, safe_logical).long()  # [B, 2, P_cand]

        # Gather Quest (k_min, k_max) ONLY for the candidate physical pages & matching KV head!
        b_grid = torch.arange(h_kv, device=device, dtype=torch.long).view(1, h_kv, 1)
        m_sub = kv_cache.k_min[phys_pages, b_grid, :]  # [B, 2, P_cand, 128]
        M_sub = kv_cache.k_max[phys_pages, b_grid, :]  # [B, 2, P_cand, 128]

        if kv_cache.metadata_dtype == torch.float8_e4m3fn:
            m_f = m_sub.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            M_f = M_sub.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        else:
            m_f = m_sub.float()
            M_f = M_sub.float()

        m_f = torch.where(valid_cand.unsqueeze(-1), m_f, torch.zeros_like(m_f))
        M_f = torch.where(valid_cand.unsqueeze(-1), M_f, torch.zeros_like(M_f))

        qf = q_tilde_bhd.float().view(bsz, h_kv, grp, dim)
        q_cat = torch.cat([F.relu(qf), -F.relu(-qf)], dim=-1)  # [B, 2, 16, 256]
        bounds_cat = torch.cat([M_f, m_f], dim=-1)  # [B, 2, P_cand, 256]
        ub = (
            torch.matmul(q_cat, bounds_cat.transpose(-1, -2)) * self.config.sm_scale
        )  # [B, 2, 16, P_cand]

        anc_lse = kv_cache.compute_anchor_lse(
            q_tilde_bhd, sink_pages=sink_pages, recent_pages=tail_pages
        ).view(bsz, h_kv, grp, 1)

        gamma = gate_bhd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))  # [B, 32]
        w_lh = self.attn_gate.q_head_weights().view(1, self.config.num_qo_heads)
        head_bias = torch.log(w_lh * gamma + eps).view(bsz, h_kv, grp, 1)

        cand_scores = (ub - anc_lse + head_bias).amax(dim=2)  # [B, 2, P_cand]
        cand_scores = cand_scores.masked_fill(~valid_cand, float("-inf"))
        return cand_pages, cand_scores

    def _score_all_full_pages_quest_fine16(
        self,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_session: HNSARKVSession,
        max_full_pages: int,
        sink_pages: int,
        tail_pages: int,
        page_chunk: int = 8192,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Score all ``max_full_pages`` 16-token pages via exact NoPE Quest `(k_min, k_max)` bounds.

        Streams in ``8,192``-page BF16 TensorCore chunks (`< 0.04 ms/layer` at `128k`, `< 4 MiB`
        transient VRAM even at `N = 1,048,576` = `65,536` pages) so verbatim hex needle spikes are
        never pre-pruned by `d_g=64` coarse block pooling.
        """
        kv_cache = kv_session.kv_cache
        bsz = q_tilde_bhd.shape[0]
        h_kv = self.config.num_kv_heads
        grp = self.config.gqa_group_size
        dim = self.config.head_dim
        device = q_tilde_bhd.device

        if max_full_pages <= 0:
            return torch.empty((bsz, h_kv, 0), dtype=torch.float32, device=device)

        anc_lse = kv_cache.compute_anchor_lse(
            q_tilde_bhd, sink_pages=sink_pages, recent_pages=tail_pages
        ).view(bsz, h_kv, grp, 1)
        gamma = gate_bhd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))
        w_lh = self.attn_gate.q_head_weights().view(1, self.config.num_qo_heads)
        head_shift = (
            torch.log(w_lh * gamma + eps).view(bsz, h_kv, grp, 1) - anc_lse
        )  # [B, 2, 16, 1]

        q_f32 = q_tilde_bhd.to(torch.bfloat16).float().view(bsz * h_kv, grp, dim)
        q_pos = F.relu(q_f32)
        q_neg = -F.relu(-q_f32)

        quest_scores = torch.empty(
            (bsz, h_kv, max_full_pages), dtype=torch.float32, device=device
        )
        step = max(256, int(page_chunk))
        use_fp8_meta = kv_cache.metadata_dtype == torch.float8_e4m3fn

        for p0 in range(0, max_full_pages, step):
            p1 = min(p0 + step, max_full_pages)
            pc = p1 - p0
            pt_slice = kv_cache.page_table[:, p0:p1].long()  # [B, pc]
            m_sub = kv_cache.k_min[pt_slice.reshape(-1)].view(bsz, pc, h_kv, dim)
            M_sub = kv_cache.k_max[pt_slice.reshape(-1)].view(bsz, pc, h_kv, dim)
            if use_fp8_meta:
                m_sub = (
                    m_sub.float()
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .to(torch.bfloat16)
                )
                M_sub = (
                    M_sub.float()
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .to(torch.bfloat16)
                )
            else:
                m_sub = m_sub.to(torch.bfloat16)
                M_sub = M_sub.to(torch.bfloat16)

            m_bmm = m_sub.permute(0, 2, 3, 1).reshape(bsz * h_kv, dim, pc).float()
            M_bmm = M_sub.permute(0, 2, 3, 1).reshape(bsz * h_kv, dim, pc).float()
            ub = (
                torch.bmm(q_pos, M_bmm) + torch.bmm(q_neg, m_bmm)
            ).view(bsz, h_kv, grp, pc) * self.config.sm_scale
            quest_scores[:, :, p0:p1] = (ub + head_shift).amax(dim=2)

        return quest_scores

    def _select_compact_page_tables_2b(
        self,
        kv_session: HNSARKVSession,
        cand_logical_pages_bgc: torch.Tensor,
        cand_scores_bgc: torch.Tensor,
        top_k_pages: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``flashinfer.top_k_page_table_transform`` over the compact ``O(B_eff/16)`` candidate table.

        Because ``cand_logical_pages_bgc`` has width ``C <= ~1,100 << 32,768`` regardless of context
        length ``N`` (even at ``N = 1,048,576``), FlashInfer always dispatches to single-CTA
        ``FilteredTopKPageTableTransform`` (`FILTERED_TOPK_MAX_K = 2048`) in ``O(1)`` time and memory,
        avoiding ``O(N/16)`` 65k-wide score allocations and multi-CTA radix scratch contention while
        preserving partial-tail-page (`seq_len % 16 != 0`) placement at the final valid slot for ``xqa``.
        """
        kv_cache = kv_session.kv_cache
        bsz = kv_cache.batch_size
        h_kv = self.config.num_kv_heads
        b2 = bsz * h_kv
        device = kv_cache.device

        c_width = cand_logical_pages_bgc.shape[-1]
        safe_cand_log = cand_logical_pages_bgc.clamp(
            min=0, max=kv_cache.max_pages_per_seq - 1
        ).long()
        pt_exp = kv_cache.page_table.unsqueeze(1).expand(bsz, h_kv, -1)
        cand_phys = torch.gather(pt_exp, 2, safe_cand_log).to(torch.int32)  # [B, 2, C]
        kv_offsets = torch.arange(h_kv, dtype=torch.int32, device=device).view(1, h_kv, 1)
        cand_1kv_2b = (cand_phys * h_kv + kv_offsets).reshape(b2, c_width).contiguous()
        scores_2b = cand_scores_bgc.reshape(b2, c_width).contiguous()

        # Ensure `max_len > top_k_val` so FlashInfer always selects single-CTA FilteredTopK (`<= 2048`):
        if c_width <= top_k_pages:
            pad_extra = top_k_pages - c_width + 4
            scores_2b = F.pad(scores_2b, (0, pad_extra), value=float("-inf")).contiguous()
            cand_1kv_2b = F.pad(cand_1kv_2b, (0, pad_extra), value=0).contiguous()
            c_width = scores_2b.shape[1]

        compact_lens_2b = torch.full((b2,), c_width, dtype=torch.int32, device=device)
        seq_lens_2b = kv_cache.seq_lens.repeat_interleave(h_kv)  # [2*B]
        tail_rems_2b = seq_lens_2b % 16
        has_partial_tail = bool((tail_rems_2b != 0).any().item())

        valid_full_counts_2b = torch.isfinite(scores_2b).sum(dim=-1, dtype=torch.int32)

        if not has_partial_tail:
            k_eff = max(1, min(int(top_k_pages), int(valid_full_counts_2b.max().item())))
            raw_topk = flashinfer.top_k_page_table_transform(
                scores_2b, cand_1kv_2b, compact_lens_2b, k_eff
            )
            n_sel_2b = torch.minimum(
                valid_full_counts_2b,
                torch.full_like(valid_full_counts_2b, k_eff),
            )
            col_idx = torch.arange(k_eff, device=device, dtype=torch.int32).unsqueeze(0)
            valid_col = (col_idx < n_sel_2b.unsqueeze(1)) & (raw_topk >= 0)
            safe_tables_2b = torch.where(valid_col, raw_topk, torch.zeros_like(raw_topk))
            phys_sel = (safe_tables_2b // h_kv).long()
            log_sel_2b = torch.where(
                valid_col,
                kv_session._phys_to_logical[phys_sel],
                torch.full_like(safe_tables_2b, -1),
            )
            return safe_tables_2b, n_sel_2b * 16, log_sel_2b

        k_eff = max(1, int(top_k_pages))
        if c_width <= k_eff:
            pad_extra = k_eff - c_width + 4
            scores_2b = F.pad(scores_2b, (0, pad_extra), value=float("-inf")).contiguous()
            cand_1kv_2b = F.pad(cand_1kv_2b, (0, pad_extra), value=0).contiguous()
            c_width = scores_2b.shape[1]
            compact_lens_2b = torch.full((b2,), c_width, dtype=torch.int32, device=device)

        out_tables = torch.zeros((b2, k_eff), dtype=torch.int32, device=device)
        out_logical = torch.full((b2, k_eff), -1, dtype=torch.int32, device=device)
        sparse_lens_2b = torch.zeros((b2,), dtype=torch.int32, device=device)

        topk_k = flashinfer.top_k_page_table_transform(
            scores_2b, cand_1kv_2b, compact_lens_2b, k_eff
        )
        topk_km1 = (
            flashinfer.top_k_page_table_transform(
                scores_2b, cand_1kv_2b, compact_lens_2b, k_eff - 1
            )
            if k_eff > 1
            else None
        )

        for row in range(b2):
            b_idx = row // h_kv
            g_idx = row % h_kv
            s_len = int(seq_lens_2b[row].item())
            if s_len == 0:
                continue
            rem = s_len % 16
            n_full_seq = s_len // 16
            n_avail_full = int(valid_full_counts_2b[row].item())
            if rem == 0:
                n_take = min(k_eff, n_avail_full)
                if n_take > 0:
                    sel_row = topk_k[row, :n_take]
                    out_tables[row, :n_take] = torch.where(
                        sel_row >= 0, sel_row, torch.zeros_like(sel_row)
                    )
                    out_logical[row, :n_take] = kv_session._phys_to_logical[
                        (out_tables[row, :n_take] // h_kv).long()
                    ]
                    sparse_lens_2b[row] = n_take * 16
            else:
                tail_log_p = n_full_seq
                tail_phys = int(kv_cache.page_table[b_idx, tail_log_p].item())
                tail_1kv = tail_phys * h_kv + g_idx
                if k_eff == 1 or n_avail_full == 0:
                    out_tables[row, 0] = tail_1kv
                    out_logical[row, 0] = tail_log_p
                    sparse_lens_2b[row] = rem
                else:
                    assert topk_km1 is not None
                    n_take = min(k_eff - 1, n_avail_full)
                    sel_row = topk_km1[row, :n_take]
                    out_tables[row, :n_take] = torch.where(
                        sel_row >= 0, sel_row, torch.zeros_like(sel_row)
                    )
                    out_logical[row, :n_take] = kv_session._phys_to_logical[
                        (out_tables[row, :n_take] // h_kv).long()
                    ]
                    out_tables[row, n_take] = tail_1kv
                    out_logical[row, n_take] = tail_log_p
                    sparse_lens_2b[row] = n_take * 16 + rem

        return out_tables, sparse_lens_2b, out_logical

    @torch.no_grad()
    def forward_decode_paged(
        self,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_session: HNSARKVSession,
        *,
        k_new_bhsd: torch.Tensor | None = None,
        v_new_bhsd: torch.Tensor | None = None,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        decode_granularity: DecodeGranularity | None = None,
    ) -> HNSARForwardResult:
        """Execute ``2*B`` independent-KV-head FlashInfer ``xqa`` paged decode + ``cmp`` + Online-LSE merge."""
        if k_new_bhsd is not None and v_new_bhsd is not None:
            kv_session.append(k_new_bhsd, v_new_bhsd, self)

        if q_tilde_bhd.ndim == 4:
            q_tilde_bhd = (
                q_tilde_bhd.squeeze(2)
                if q_tilde_bhd.shape[2] == 1
                else q_tilde_bhd.squeeze(1)
            )
        if gate_bhd.ndim == 4:
            gate_bhd = (
                gate_bhd.squeeze(2) if gate_bhd.shape[2] == 1 else gate_bhd.squeeze(1)
            )

        kv_cache = kv_session.kv_cache
        bsz = kv_cache.batch_size
        h_kv = self.config.num_kv_heads
        device = kv_cache.device

        seq_lens = kv_cache.seq_lens  # [B] int32
        max_n = int(seq_lens.max().item())
        if max_n <= 0:
            raise RuntimeError("kv_session is empty; append prefill/decode tokens before forward_decode_paged.")

        b_cap = (
            self.config.budget_cap
            if budget_cap is None and budget_ratio is None
            else budget_cap
        )
        b_rat = self.config.budget_ratio if budget_ratio is None else budget_ratio
        gran_cfg: DecodeGranularity = (
            self.config.decode_granularity
            if decode_granularity is None
            else decode_granularity
        )

        plan = compute_hnsar_budget_plan(
            seq_len=max_n,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            decode_granularity=gran_cfg,
            fine16_candidate_multiplier=self.config.fine16_candidate_multiplier,
            fine16_budget_threshold=self.config.fine16_budget_threshold,
        )

        k_gate, k_cmp64, v_cmp64, valid_counts64 = kv_session.active_block64_summaries(
            self
        )
        k_cmp, v_cmp = self.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        n_cmp = k_cmp.shape[2]

        # Dense passthrough path whenever B_eff >= N:
        if plan.is_dense_passthrough:
            dec_res = kv_cache.decode_dense(q_tilde_bhd, return_lse=True)
            assert dec_res.lse is not None
            n_rem_zero = torch.zeros(
                (bsz, h_kv, n_cmp), dtype=torch.int32, device=device
            )
            fusion_res = self.fusion.forward_decode(
                q_tilde_bhd=q_tilde_bhd,
                gate_bhd=gate_bhd,
                u_slc_bhd=dec_res.output,
                lse_slc_bh=dec_res.lse,
                k_cmp_bgnd=k_cmp,
                v_cmp_bgnd=v_cmp,
                n_rem_bgn=n_rem_zero,
                out_dtype=q_tilde_bhd.dtype,
            )
            slc_tok = seq_lens.unsqueeze(1).expand(bsz, h_kv).contiguous()
            cmp_act = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
            return HNSARForwardResult(
                u_fused=fusion_res.u_fused,
                u_slc=dec_res.output.to(q_tilde_bhd.dtype),
                u_cmp=fusion_res.u_cmp,
                lse_slc=dec_res.lse,
                lse_cmp=fusion_res.lse_cmp,
                lambda_cmp=fusion_res.lambda_cmp,
                lambda_slc=fusion_res.lambda_slc,
                n_rem=n_rem_zero,
                budget_plan=plan,
                slc_active_tokens_per_kv=slc_tok,
                cmp_active_blocks_per_kv=cmp_act,
                total_active_tokens_per_kv=slc_tok,
            )

        # Sparse paged decode path (`Block64-as-4x16` for 16k/8k; `H-NSAR-Fine16` for 4k/2k):
        num_pages_vec = kv_cache.num_valid_pages_tensor()  # [B] int32
        num_full_pages_vec = seq_lens // 16  # [B] int32 (excludes any partial tail page)
        max_p = int(num_pages_vec.max().item())
        n_blk64 = k_gate.shape[2]
        sink_pages = plan.sink_tokens // 16
        tail_pages = plan.tail_tokens // 16
        tail_start_vec = torch.clamp(num_pages_vec - tail_pages, min=0)  # [B]

        # 1. Build compact unique full-anchor-page slots [B, 2, sink_pages + tail_pages]:
        anc_slots_list: list[torch.Tensor] = []
        if sink_pages > 0:
            s_grid = (
                torch.arange(sink_pages, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            anc_slots_list.append(s_grid)
        if tail_pages > 0:
            t_grid = tail_start_vec.long().unsqueeze(1) + torch.arange(
                tail_pages, device=device, dtype=torch.long
            ).unsqueeze(0)
            anc_slots_list.append(t_grid)
        anc_pages_b = (
            torch.cat(anc_slots_list, dim=1)
            if len(anc_slots_list) > 0
            else torch.empty((bsz, 0), dtype=torch.long, device=device)
        )
        anc_in_full = anc_pages_b < num_full_pages_vec.long().unsqueeze(1)
        if sink_pages > 0 and tail_pages > 0:
            tail_col_mask = torch.arange(
                anc_pages_b.shape[1], device=device
            ).unsqueeze(0) >= sink_pages
            dup_with_sink = tail_col_mask & (anc_pages_b < sink_pages)
            anc_in_full = anc_in_full & (~dup_with_sink)

        anc_pages_bg = anc_pages_b.unsqueeze(1).expand(bsz, h_kv, -1)
        anc_scores_bg = torch.where(
            anc_in_full.unsqueeze(1).expand(bsz, h_kv, -1),
            torch.full_like(anc_pages_bg, 1.0e6, dtype=torch.float32),
            torch.full_like(anc_pages_bg, float("-inf"), dtype=torch.float32),
        )

        # 2. Score coarse 64-token blocks via SeerAttention-R AttnGate (`[B, 2, N_blk64]`):
        blk_scores, _ = self.attn_gate.score_decode_blocks(
            q_tilde_bhd=q_tilde_bhd,
            k_gate_bgnd=k_gate,
            gate_bhd=gate_bhd,
        )

        blk_idx = torch.arange(n_blk64, device=device, dtype=torch.int32).unsqueeze(0)
        blk_start_p = blk_idx * 4
        blk_end_p = blk_start_p + 4
        blk_any_anchored = (blk_start_p < sink_pages) | (
            blk_end_p > tail_start_vec.unsqueeze(1)
        )
        sub_offsets_4 = torch.arange(4, device=device, dtype=torch.int32).view(1, 1, 4)
        blk_sub_p = blk_start_p.unsqueeze(-1) + sub_offsets_4  # [B, N_blk64, 4]
        sub_is_non_anc_full = (
            (blk_sub_p >= sink_pages)
            & (blk_sub_p < tail_start_vec.view(bsz, 1, 1))
            & (blk_sub_p < num_full_pages_vec.view(bsz, 1, 1))
        )
        blk_all_anchored = ~sub_is_non_anc_full.any(dim=-1)  # [B, N_blk64]

        if plan.decode_granularity == "block64_as_4x16":
            cand_blk_scores = blk_scores.masked_fill(
                blk_any_anchored.unsqueeze(1), float("-inf")
            )
            avail_blks = int((~blk_any_anchored).sum(dim=-1).max().item())
            k_cand_blk = min(avail_blks, plan.slc_dyn_blocks64 + 8)
            if k_cand_blk > 0 and plan.slc_dyn_blocks64 > 0:
                top_res = torch.topk(cand_blk_scores, k=k_cand_blk, dim=-1)
                top_blks = top_res.indices.long()  # [B, 2, k_cand_blk]
                top_vals = top_res.values  # [B, 2, k_cand_blk]
                dyn_pages_bg = (
                    top_blks.unsqueeze(-1) * 4
                    + torch.arange(4, device=device, dtype=torch.long).view(1, 1, 1, 4)
                ).reshape(bsz, h_kv, k_cand_blk * 4)
                intra_tie = torch.tensor(
                    [3e-4, 2e-4, 1e-4, 0.0], device=device
                ).view(1, 1, 1, 4)
                dyn_raw_scores = (
                    top_vals.clamp(-5.0e4, 5.0e4).unsqueeze(-1) + intra_tie
                ).reshape(bsz, h_kv, k_cand_blk * 4)
                val_fin_sub = (
                    torch.isfinite(top_vals)
                    .unsqueeze(-1)
                    .expand(-1, -1, -1, 4)
                    .reshape(bsz, h_kv, k_cand_blk * 4)
                )
                dyn_valid = val_fin_sub & (
                    dyn_pages_bg < num_full_pages_vec.long().view(bsz, 1, 1)
                )
                dyn_scores_bg = torch.where(
                    dyn_valid,
                    dyn_raw_scores,
                    torch.full_like(dyn_raw_scores, float("-inf")),
                )
            else:
                dyn_pages_bg = torch.empty((bsz, h_kv, 0), dtype=torch.long, device=device)
                dyn_scores_bg = torch.empty((bsz, h_kv, 0), dtype=torch.float32, device=device)
            top_k_pages = min(max_p, plan.anchor_pages16 + plan.slc_dyn_pages16)
        else:
            max_full_p = int(num_full_pages_vec.max().item())
            if max_full_p > 0 and plan.slc_dyn_pages16 > 0:
                quest_page_scores = self._score_all_full_pages_quest_fine16(
                    q_tilde_bhd=q_tilde_bhd,
                    gate_bhd=gate_bhd,
                    kv_session=kv_session,
                    max_full_pages=max_full_p,
                    sink_pages=sink_pages,
                    tail_pages=tail_pages,
                )
                attngate_page_scores = blk_scores.repeat_interleave(4, dim=-1)[
                    :, :, :max_full_p
                ]
                p_idx_all = torch.arange(
                    max_full_p, device=device, dtype=torch.int32
                ).unsqueeze(0)
                non_anc_full = (
                    (p_idx_all >= sink_pages)
                    & (p_idx_all < tail_start_vec.unsqueeze(1))
                    & (p_idx_all < num_full_pages_vec.unsqueeze(1))
                ).unsqueeze(1) & torch.isfinite(quest_page_scores) & torch.isfinite(
                    attngate_page_scores
                )

                avail_non_anc = int(non_anc_full.sum(dim=-1).max().item())
                k_dyn_take = min(avail_non_anc, plan.slc_dyn_pages16 + 4)
                if k_dyn_take > 0:
                    z_quest = _masked_zscore_last_dim(quest_page_scores, non_anc_full)
                    z_ag = _masked_zscore_last_dim(attngate_page_scores, non_anc_full)
                    hybrid_scores = torch.where(
                        non_anc_full,
                        z_quest + 0.35 * z_ag,
                        torch.full_like(quest_page_scores, float("-inf")),
                    )
                    if float(self.config.page_continuity_alpha) > 0.0:
                        hybrid_scores = apply_page_continuity_propagation(
                            hybrid_scores,
                            non_anc_full,
                            float(self.config.page_continuity_alpha),
                        )
                    top_dyn = torch.topk(hybrid_scores, k=k_dyn_take, dim=-1)
                    dyn_pages_bg = top_dyn.indices.long()
                    dyn_scores_bg = torch.where(
                        torch.isfinite(top_dyn.values),
                        top_dyn.values.clamp(-5.0e4, 5.0e4),
                        torch.full_like(top_dyn.values, float("-inf")),
                    )
                else:
                    dyn_pages_bg = torch.empty(
                        (bsz, h_kv, 0), dtype=torch.long, device=device
                    )
                    dyn_scores_bg = torch.empty(
                        (bsz, h_kv, 0), dtype=torch.float32, device=device
                    )
            else:
                dyn_pages_bg = torch.empty((bsz, h_kv, 0), dtype=torch.long, device=device)
                dyn_scores_bg = torch.empty((bsz, h_kv, 0), dtype=torch.float32, device=device)
            top_k_pages = min(max_p, plan.anchor_pages16 + plan.slc_dyn_pages16)

        all_cand_pages = torch.cat([anc_pages_bg, dyn_pages_bg], dim=-1)
        all_cand_scores = torch.cat([anc_scores_bg, dyn_scores_bg], dim=-1)

        block_tables_2b, sparse_lens_2b, sel_logical_2b = (
            self._select_compact_page_tables_2b(
                kv_session=kv_session,
                cand_logical_pages_bgc=all_cand_pages,
                cand_scores_bgc=all_cand_scores,
                top_k_pages=top_k_pages,
            )
        )
        u_slc_out, lse_slc_out = kv_cache.decode_with_page_tables_2b(
            query=q_tilde_bhd,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=sparse_lens_2b,
            return_lse=True,
        )
        assert lse_slc_out is not None

        b2 = bsz * h_kv
        sel_page_counts_2b = torch.zeros(
            (b2, max_p), dtype=torch.int32, device=device
        )
        safe_log_p = sel_logical_2b.clamp(0, max_p - 1).long()
        valid_add = ((sel_logical_2b >= 0) & (sel_logical_2b < max_p)).to(torch.int32)
        sel_page_counts_2b.scatter_add_(1, safe_log_p, valid_add)
        sel_page_mask = (sel_page_counts_2b > 0).view(bsz, h_kv, max_p)

        page_start_tok = (
            torch.arange(max_p, device=device, dtype=torch.int32).unsqueeze(0) * 16
        )
        page_valid_tok = torch.clamp(
            seq_lens.unsqueeze(1) - page_start_tok, min=0, max=16
        )  # [B, max_p]

        sel_tok_per_page = sel_page_mask.to(torch.int32) * page_valid_tok.unsqueeze(
            1
        )  # [B, 2, max_p]
        slc_active_tok = sel_tok_per_page.sum(dim=-1, dtype=torch.int32)  # [B, 2]

        pages_per_cmp = plan.cmp_block_size // 16
        pad_cmp_p = n_cmp * pages_per_cmp - max_p
        if pad_cmp_p > 0:
            sel_tok_padded = F.pad(sel_tok_per_page, (0, pad_cmp_p), value=0)
            valid_tok_padded = F.pad(page_valid_tok, (0, pad_cmp_p), value=0)
        else:
            sel_tok_padded = sel_tok_per_page
            valid_tok_padded = page_valid_tok

        sel_tok_in_cmp = (
            sel_tok_padded.view(bsz, h_kv, n_cmp, pages_per_cmp)
            .sum(dim=-1)
            .to(torch.int32)
        )
        total_tok_in_cmp = (
            valid_tok_padded.view(bsz, 1, n_cmp, pages_per_cmp)
            .sum(dim=-1)
            .to(torch.int32)
        )
        n_rem = (total_tok_in_cmp - sel_tok_in_cmp).clamp_min(0)  # [B, 2, N_cmp]

        slc_cap_decode = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        fusion_res = self.fusion.forward_decode(
            q_tilde_bhd=q_tilde_bhd,
            gate_bhd=gate_bhd,
            u_slc_bhd=u_slc_out,
            lse_slc_bh=lse_slc_out,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_bgn=n_rem,
            out_dtype=q_tilde_bhd.dtype,
            slc_budget_tokens=slc_cap_decode,
        )

        cmp_active_blks = (n_rem > 0).sum(dim=-1, dtype=torch.int32)  # [B, 2]
        total_active = slc_active_tok + cmp_active_blks

        return HNSARForwardResult(
            u_fused=fusion_res.u_fused,
            u_slc=u_slc_out.to(q_tilde_bhd.dtype),
            u_cmp=fusion_res.u_cmp,
            lse_slc=lse_slc_out,
            lse_cmp=fusion_res.lse_cmp,
            lambda_cmp=fusion_res.lambda_cmp,
            lambda_slc=fusion_res.lambda_slc,
            n_rem=n_rem,
            budget_plan=plan,
            slc_active_tokens_per_kv=slc_active_tok,
            cmp_active_blocks_per_kv=cmp_active_blks,
            total_active_tokens_per_kv=total_active,
        )


class HNSARGlobalAttention(nn.Module):
    """Drop-in Global NoPE ``self_attn`` wrapper compatible with ``MuseGlimmerNVFP4CausalLM.replace_global_nope_attention``.

    * Reuses ``base_attn.{q_proj, k_proj, v_proj, gate_proj, o_proj, qk_norm}`` in-place with all
      backbone weights frozen (`requires_grad=False`) and zero duplicate weight memory.
    * Enforces the Global NoPE invariant (`position_embeddings is None`).
    * Fuses ``slc`` and ``cmp`` strictly **pre-``gate_proj``**, then applies
      ``z_t = u_t * sigmoid(gate_proj(x_t))`` -> ``y_t = o_proj(z_t)`` (and optional
      ``post_attention_layernorm`` via ``forward_residual_delta``).
    """

    def __init__(
        self,
        base_attn: nn.Module,
        layer_idx: int,
        config: HNSARConfig | None = None,
        core: HNSARCore | None = None,
        freeze_base_attn: bool = True,
    ) -> None:
        super().__init__()
        if getattr(base_attn, "is_local_attention", False):
            raise ValueError(
                f"HNSARGlobalAttention targets only Global NoPE layers {GLOBAL_NOPE_LAYER_INDICES}, "
                f"got sliding_attention layer {layer_idx}."
            )
        self.layer_idx = int(layer_idx)
        self.base_attn = base_attn
        if freeze_base_attn:
            for p in self.base_attn.parameters():
                p.requires_grad_(False)

        ref_param = next(self.base_attn.parameters(), None)
        dev = ref_param.device if ref_param is not None else None
        self.config = HNSARConfig() if config is None else config
        self.hnsar = (
            HNSARCore(config=self.config, layer_idx=self.layer_idx, device=dev)
            if core is None
            else core
        )
        self._kv_session: HNSARKVSession | None = None
        self._active_session_token: int = -1
        self.last_result: HNSARForwardResult | None = None

    def release_dynamic_cache_session(self) -> None:
        """Release lazy ``HNSARKVSession`` and shared FlashInfer workspaces."""
        self._kv_session = None
        self._active_session_token = -1

    def _ensure_kv_session(
        self,
        batch_size: int,
        required_seq_len: int,
        device: torch.device,
    ) -> HNSARKVSession:
        target_max = max(
            int(self.config.default_max_seq_len), int(required_seq_len) + 1024
        )
        target_max = ((target_max + 63) // 64) * 64
        if (
            self._kv_session is None
            or self._kv_session.batch_size != batch_size
            or self._kv_session.kv_cache.max_seq_len < required_seq_len
            or self._kv_session.device != device
            or self._kv_session.kv_cache.kv_mode != self.config.kv_mode
        ):
            ws = _SharedHNSARKernelWorkspaces.get_decode_workspace(device)
            self._kv_session = HNSARKVSession(
                batch_size=batch_size,
                max_seq_len=target_max,
                kv_mode=self.config.kv_mode,
                num_qo_heads=self.config.num_qo_heads,
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.head_dim,
                gate_dim=self.config.gate_dim,
                base_block_size=self.config.base_block_size,
                device=device,
                workspace_buffer=ws,
            )
        return self._kv_session

    @torch.no_grad()
    def _sync_dynamic_cache_to_session(
        self,
        past_key_values: Any,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
        k_full_bhsd: torch.Tensor,
        v_full_bhsd: torch.Tensor,
    ) -> HNSARKVSession:
        """Keep ``self._kv_session`` (`P=16 xqa` + `AttnGate` + `cmp_64`) strictly synced to ``DynamicCache``."""
        bsz, _, k_len, _ = k_full_bhsd.shape
        seq_add = k_new_bhsd.shape[2]
        q_offset = k_len - seq_add
        session = self._ensure_kv_session(bsz, k_len, k_full_bhsd.device)

        token_map = getattr(past_key_values, "_hnsar_layer_tokens", None)
        if token_map is None:
            token_map = {}
            setattr(past_key_values, "_hnsar_layer_tokens", token_map)

        sess_map = getattr(past_key_values, "_hnsar_sessions", None)
        if sess_map is None:
            sess_map = {}
            setattr(past_key_values, "_hnsar_sessions", sess_map)
        sess_map[self.layer_idx] = session

        cached_tok = token_map.get(self.layer_idx, None)
        if cached_tok is not None and cached_tok == self._active_session_token:
            cur_len = session.seq_len
            if cur_len == q_offset:
                session.append(k_new_bhsd, v_new_bhsd, self.hnsar)
                return session
            if 0 <= q_offset < cur_len:
                # Shared-prefix evaluation rollback (`DynamicCache` truncated to `q_offset`):
                session.truncate_to(
                    target_len=q_offset,
                    k_prefix_bhsd=k_full_bhsd[:, :, :q_offset, :],
                    v_prefix_bhsd=v_full_bhsd[:, :, :q_offset, :],
                )
                session.append(k_new_bhsd, v_new_bhsd, self.hnsar)
                return session

        # Brand-new DynamicCache instance (or pre-populated external cache): reset & sync cleanly.
        new_tok = _SharedHNSARKernelWorkspaces.mint_session_token()
        token_map[self.layer_idx] = new_tok
        self._active_session_token = new_tok
        session.reset()
        session.append(k_full_bhsd, v_full_bhsd, self.hnsar)
        return session

    @torch.no_grad()
    def _sync_paged_only_dynamic_cache(
        self,
        past_key_values: Any,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
    ) -> tuple[HNSARKVSession, int, int]:
        """Zero-duplicate-BF16 sync storing Global KV exclusively inside ``HNSARKVSession``."""
        bsz, _, seq_add, _ = k_new_bhsd.shape
        token_map = getattr(past_key_values, "_hnsar_layer_tokens", None)
        if token_map is None:
            token_map = {}
            setattr(past_key_values, "_hnsar_layer_tokens", token_map)

        sess_map = getattr(past_key_values, "_hnsar_sessions", None)
        if sess_map is None:
            sess_map = {}
            setattr(past_key_values, "_hnsar_sessions", sess_map)

        trunc_map = getattr(past_key_values, "_paged_global_truncate_len", None)
        cached_tok = token_map.get(self.layer_idx, None)

        if (
            cached_tok is not None
            and cached_tok == self._active_session_token
            and self._kv_session is not None
        ):
            if isinstance(trunc_map, dict) and self.layer_idx in trunc_map:
                tgt_len = int(trunc_map.pop(self.layer_idx))
                self._kv_session.truncate_to(target_len=tgt_len)
            prev_len = self._kv_session.seq_len
            session = self._ensure_kv_session(
                bsz, prev_len + seq_add, k_new_bhsd.device
            )
            sess_map[self.layer_idx] = session
            session.append(k_new_bhsd, v_new_bhsd, self.hnsar)
            return session, prev_len, session.seq_len

        session = self._ensure_kv_session(bsz, seq_add, k_new_bhsd.device)
        new_tok = _SharedHNSARKernelWorkspaces.mint_session_token()
        token_map[self.layer_idx] = new_tok
        self._active_session_token = new_tok
        sess_map[self.layer_idx] = session
        session.reset()
        session.append(k_new_bhsd, v_new_bhsd, self.hnsar)
        return session, 0, session.seq_len

    def _resolve_session(
        self,
        past_key_values: Any,
        kwargs: Mapping[str, Any],
    ) -> HNSARKVSession | None:
        sess = kwargs.get("hnsar_session", None)
        if isinstance(sess, HNSARKVSession):
            return sess
        if isinstance(sess, Mapping):
            maybe = sess.get(self.layer_idx, None)
            if isinstance(maybe, HNSARKVSession):
                return maybe
        if isinstance(past_key_values, HNSARKVSession):
            return past_key_values
        if isinstance(past_key_values, Mapping):
            maybe = past_key_values.get(self.layer_idx, None)
            if isinstance(maybe, HNSARKVSession):
                return maybe
        return None

    def project_qkv_and_gate(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``q_proj, k_proj, v_proj, qk_norm(3.87), sigmoid(gate_proj)`` on ``[B, S, 6656]``."""
        bsz, seq_len, _ = hidden_states.shape
        dim = self.config.head_dim
        h_q = self.config.num_qo_heads
        h_kv = self.config.num_kv_heads

        q = (
            self.base_attn.q_proj(hidden_states)
            .view(bsz, seq_len, h_q, dim)
            .transpose(1, 2)
        )
        k = (
            self.base_attn.k_proj(hidden_states)
            .view(bsz, seq_len, h_kv, dim)
            .transpose(1, 2)
        )
        v = (
            self.base_attn.v_proj(hidden_states)
            .view(bsz, seq_len, h_kv, dim)
            .transpose(1, 2)
        )

        scale_factor = float(
            getattr(self.base_attn, "qk_scale_factor", self.config.qk_scale_factor)
        )
        q_tilde = self.base_attn.qk_norm(q) * scale_factor
        k_tilde = self.base_attn.qk_norm(k)

        gate_flat = torch.sigmoid(self.base_attn.gate_proj(hidden_states))  # [B, S, 4096]
        gate_bhsd = gate_flat.view(bsz, seq_len, h_q, dim).transpose(1, 2)  # [B, 32, S, 128]
        return q_tilde, k_tilde, v, gate_bhsd, gate_flat

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, HNSARForwardResult | None]:
        if position_embeddings is not None:
            raise ValueError(
                f"Global NoPE layer {self.layer_idx} must receive position_embeddings=None."
            )
        del attention_mask  # Causal masking handled inside H-NSAR block/page kernels.
        if past_key_values is None:
            past_key_values = kwargs.get("cache", None)

        bsz, seq_len, _ = hidden_states.shape
        q_tilde, k_tilde, v, gate_bhsd, gate_flat = self.project_qkv_and_gate(
            hidden_states
        )

        b_cap = kwargs.get("budget_cap", None)
        b_rat = kwargs.get("budget_ratio", None)
        return_result = bool(kwargs.get("return_hnsar_result", False))

        # Branch A: HuggingFace `DynamicCache` chunked prefill (`seq_len > 1`) & greedy decode (`seq_len == 1`):
        if past_key_values is not None and hasattr(past_key_values, "update"):
            paged_only = bool(getattr(past_key_values, "_paged_global_only", False))
            if paged_only:
                dyn_session, q_offset, k_len = self._sync_paged_only_dynamic_cache(
                    past_key_values=past_key_values,
                    k_new_bhsd=k_tilde.detach(),
                    v_new_bhsd=v.detach(),
                )
                k_full = None
                v_full = None
            else:
                k_full, v_full = past_key_values.update(k_tilde, v, self.layer_idx)
                dyn_session = self._sync_dynamic_cache_to_session(
                    past_key_values=past_key_values,
                    k_new_bhsd=k_tilde.detach(),
                    v_new_bhsd=v.detach(),
                    k_full_bhsd=k_full.detach(),
                    v_full_bhsd=v_full.detach(),
                )
                k_len = k_full.shape[2]
                q_offset = k_len - seq_len

            if seq_len == 1 and dyn_session.seq_len > 0 and (paged_only or not torch.is_grad_enabled()):
                res = self.hnsar.forward_decode_paged(
                    q_tilde_bhd=q_tilde.squeeze(2),
                    gate_bhd=gate_bhsd.squeeze(2),
                    kv_session=dyn_session,
                    k_new_bhsd=None,
                    v_new_bhsd=None,
                    budget_cap=b_cap,
                    budget_ratio=b_rat,
                    decode_granularity=kwargs.get("decode_granularity", None),
                )
                u_flat = res.u_fused.reshape(bsz, 1, -1)
            else:
                if k_full is None or v_full is None:
                    k_log, v_log = dyn_session.kv_cache.dequantize_logical_kv(0)
                    k_full = k_log.permute(1, 0, 2).unsqueeze(0).contiguous()
                    v_full = v_log.permute(1, 0, 2).unsqueeze(0).contiguous()
                chunk_backend = kwargs.get("prefill_backend", None)
                if chunk_backend is None and not torch.is_grad_enabled():
                    chunk_backend = "flashinfer_bsr"
                res = self.hnsar.forward_prefill(
                    q_tilde_bhsd=q_tilde,
                    k_tilde_bhsd=k_full,
                    v_bhsd=v_full,
                    gate_bhsd=gate_bhsd,
                    budget_cap=b_cap,
                    budget_ratio=b_rat,
                    backend=chunk_backend,
                    kv_session=dyn_session,
                    q_offset=q_offset,
                    session_already_updated=True,
                )
                u_flat = res.u_fused.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()

            self.last_result = res if (return_result or not torch.is_grad_enabled()) else None
            gated = u_flat * gate_flat
            attn_out = self.base_attn.o_proj(gated)
            return attn_out, (res if return_result else None)

        # Branch B: Standalone `HNSARKVSession` decode or uncached full-sequence prefill / Stage 1-3 training:
        session = self._resolve_session(past_key_values, kwargs)
        if session is not None and seq_len == 1 and session.seq_len > 0:
            res = self.hnsar.forward_decode_paged(
                q_tilde_bhd=q_tilde.squeeze(2),
                gate_bhd=gate_bhsd.squeeze(2),
                kv_session=session,
                k_new_bhsd=k_tilde,
                v_new_bhsd=v,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                decode_granularity=kwargs.get("decode_granularity", None),
            )
            u_flat = res.u_fused.reshape(bsz, 1, -1)
        else:
            res = self.hnsar.forward_prefill(
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_tilde,
                v_bhsd=v,
                gate_bhsd=gate_bhsd,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                backend=kwargs.get("prefill_backend", None),
                kv_session=session,
            )
            u_flat = res.u_fused.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()

        self.last_result = res if (return_result or not torch.is_grad_enabled()) else None
        gated = u_flat * gate_flat
        attn_out = self.base_attn.o_proj(gated)
        return attn_out, (res if return_result else None)

    def forward_residual_delta(
        self,
        normed_hidden_states: torch.Tensor,
        post_attention_layernorm: nn.Module,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, HNSARForwardResult]:
        """Run ``H-NSAR -> gate_proj -> o_proj -> post_attention_layernorm`` for Stage-2 alignment."""
        y_t, res = self.forward(
            normed_hidden_states,
            position_embeddings=None,
            return_hnsar_result=True,
            **kwargs,
        )
        assert res is not None
        delta_h = post_attention_layernorm(y_t)
        return y_t, delta_h, res


def seed_hnsar_cores_from_calibrated_json(
    cores: nn.ModuleDict,
    json_path: str | Path,
    seed_delta_lh: bool = True,
) -> dict[str, Any]:
    """Seed 13-layer ``HNSARCore`` ``w_{l,h}`` and ``delta_{l,h}`` from Task 7's calibrated JSON.

    * Sets ``attn_gate.log_q_head_weights = log(clamp(w_{l,h}, 1e-4, 10.0))`` so step-0 retrieval
      head vote weights match Task 7's exact ``w_{l,h} in [0.04, 1.0]``.
    * For ``fusion_mode == 'online_lse'``, maps Task 7's per-head ``remainder_offsets_delta_lh``
      (which in Tier-1 represented total mean logit + cumulant variance when ``cmp = 0``) into
      centered, conservative cumulant-variance warm-start offsets in ``[-3.5, -0.5]`` around ``-2.0``,
      preserving Jensen mean-key stability at step 0 while encoding relative head diffuseness.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    layers_dict = payload["layers"]

    seeded_layers: list[int] = []
    with torch.no_grad():
        for l_key, core_mod in cores.items():
            assert isinstance(core_mod, HNSARCore)
            entry = layers_dict.get(str(l_key))
            if entry is None:
                continue
            l_idx = int(l_key)
            w_vals = torch.tensor(
                [float(x) for x in entry["q_head_weights_w_lh"]],
                dtype=torch.float32,
                device=core_mod.attn_gate.log_q_head_weights.device,
            ).clamp(1e-4, 10.0)
            core_mod.attn_gate.log_q_head_weights.copy_(
                torch.log(w_vals).to(core_mod.attn_gate.log_q_head_weights.dtype)
            )

            if seed_delta_lh and core_mod.fusion.fusion_mode == "online_lse":
                d_t7 = torch.tensor(
                    [float(x) for x in entry["remainder_offsets_delta_lh"]],
                    dtype=torch.float32,
                    device=core_mod.fusion.delta_lh.device,
                )
                active_mask = d_t7 > -10.0
                if bool(active_mask.any().item()):
                    med = d_t7[active_mask].clamp(-6.0, 12.0).median()
                else:
                    med = torch.tensor(4.0, dtype=torch.float32, device=d_t7.device)
                mapped_delta = torch.where(
                    active_mask,
                    (-2.0 + 0.125 * (d_t7.clamp(-6.0, 12.0) - med)).clamp(-3.2, -0.5),
                    torch.full_like(d_t7, -3.5),
                )
                core_mod.fusion.delta_lh.copy_(
                    mapped_delta.to(core_mod.fusion.delta_lh.dtype)
                )
            seeded_layers.append(l_idx)

    return {
        "calibrated_json_path": str(json_path),
        "num_layers_seeded": len(seeded_layers),
        "layers_seeded": sorted(seeded_layers),
        "seeded_w_scalars": len(seeded_layers) * 32,
        "seeded_delta_scalars": (
            len(seeded_layers) * 32
            if seed_delta_lh
            and any(
                isinstance(c, HNSARCore) and c.fusion.fusion_mode == "online_lse"
                for c in cores.values()
            )
            else 0
        ),
    }


def build_13_layer_hnsar_cores(
    config: HNSARConfig | None = None,
    layer_indices: Sequence[int] = GLOBAL_NOPE_LAYER_INDICES,
    device: str | torch.device | None = None,
) -> nn.ModuleDict:
    """Instantiate ``HNSARCore`` across all 13 Global NoPE layers (`6,287,840` trainable params)."""
    cfg = HNSARConfig() if config is None else config
    return nn.ModuleDict(
        {
            str(int(idx)): HNSARCore(config=cfg, layer_idx=int(idx), device=device)
            for idx in layer_indices
        }
    )


def make_hnsar_adapter_factory(
    config: HNSARConfig | None = None,
    cores: nn.ModuleDict | None = None,
    freeze_base_attn: bool = True,
) -> Callable[[int, nn.Module], HNSARGlobalAttention]:
    """Build an ``adapter_factory`` directly consumable by ``MuseGlimmerNVFP4CausalLM.replace_global_nope_attention``."""
    cfg = HNSARConfig() if config is None else config

    def _factory(layer_idx: int, orig_self_attn: nn.Module) -> HNSARGlobalAttention:
        core = cores[str(int(layer_idx))] if cores is not None else None
        return HNSARGlobalAttention(
            base_attn=orig_self_attn,
            layer_idx=layer_idx,
            config=cfg,
            core=core,
            freeze_base_attn=freeze_base_attn,
        )

    return _factory
