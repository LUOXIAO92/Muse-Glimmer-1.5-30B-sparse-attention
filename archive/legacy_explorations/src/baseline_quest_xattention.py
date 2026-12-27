"""Tier-1 Mature Baseline (`NoPE Gate-Weighted Quest/LServe P=16 + XAttention B=64`) + `Loki` (`d=32`) Control.

Implements Section 3.3 of ``reports/t3_synthesis_and_design_decision.md`` and
``configs/selected_architecture_spec.json`` exclusively for the 13 Global NoPE (`32Q:2KV`) layers
``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`` of ``Muse-Glimmer-1.5-30B-NVFP4``:

1. **Prefill (`XAttention`, `B = 64`, stride `S = 16` at `B_eff >= 16k` and `S = 8` at `B_eff <= 8k`)**:
   - Exact strided antidiagonal ``(i + r) == S - 1 (mod S)`` ``O(N^2 / S)`` block scoring probing
     every key column and query row in each ``64x64`` tile (`6.25%` FLOPs at `S = 16`, `12.5%` at `S = 8`).
   - Gate-weighted probability sum over the 16 Q heads in each KV group (`[B, 2, MB, NB]` mask),
     weighted by optional self-replay calibrated per-Q-head retrieval weights ``w_{l,h} in [0, 1]``.
   - Supports both HuggingFace ``DynamicCache`` chunked prefill (arbitrary ``q_offset = k_len - q_len``
     via rectangular FlashInfer ``BlockSparseAttentionWrapper`` + diagonal causal Online-LSE merge,
     zero `torch.compile` recompilation latency!) and standalone full-sequence ``FlexAttention``
     ``BlockMask`` prefill for TTFT benchmarking.

2. **Decode (`NoPE Gate-Weighted Quest/LServe`, `P = 16`)**:
   - Exact NoPE (`rope_theta = 0`) channelwise ``(k_min, k_max)`` 16-token page upper bounds
     (`0%` RoPE phase inflation) via ``HierarchicalPagedKVCache``.
   - **Gate-Weighted Anchor-Normalized Softmax-Margin Max** across the 16 Q heads per KV group:
     ``S_p^(g)(x_t) = max_{h in G_g} [U_p^(h)(q_tilde) - l_{t,anchor}^(h) + log(w_{l,h} * gamma_{t,h} + eps)]``.
   - Always pins initial sink pages covering `[0:64]` and recent local window pages within ``B_eff``
     (shrinking proportionally only when ``B_eff < 576``), and dispatches ``2*B`` (`16Q:1KV`)
     independent per-KV-head page tables to FlashInfer ``xqa``.
   - Optional lightweight self-replay calibration (`832` total scalars across 13 layers: `416`
     ``w_{l,h} in [0, 1]`` + `416` ``delta_{l,h}``) corrects softmax denominator shrinkage via
     ``u_t^(h) <- sigmoid(L_slc^(h) - L_rem_hat^(h)) * u_slc^(h)`` whenever ``n_rem > 0``.

3. **Diagnostic Zero-SGD Control (`Loki`, `d = 32` Key PCA)**:
   - Exploits stationary NoPE post-``qk_norm`` key covariance to project queries and keys into the
     top ``d = 32`` principal subspace (`0` SGD steps), selecting ``B = 64`` prefill blocks and
     ``P = 16`` decode pages over the identical ``2*B`` FlashInfer ``xqa`` / ``BSR`` kernel stack.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import GLOBAL_NOPE_LAYER_INDICES, ensure_runtime_path

ensure_runtime_path()

try:
    import flashinfer
except ImportError:
    flashinfer = None  # type: ignore[assignment]
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..runtime.env import compat_flash_attn_func as flash_attn_func

from ..kv_cache.hierarchical_paged_kv import HierarchicalPagedKVCache, KVCacheMode
from .hnsar_attention import (
    _get_compiled_flex_attention,
    build_flex_block_mask_from_2kv,
)

Tier1MethodMode = Literal["quest_xattention", "loki"]
Tier1PrefillBackend = Literal["flashinfer_bsr", "flex", "reference"]

_LN2: float = math.log(2.0)
EXPECTED_TIER1_CALIBRATED_W_SCALARS: int = 13 * 32  # 416
EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS: int = 13 * 32  # 416
EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS: int = (
    EXPECTED_TIER1_CALIBRATED_W_SCALARS + EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS
)  # 832


@dataclass
class Tier1BaselineConfig:
    """Configuration for Tier-1 (`Quest/LServe P=16 + XAttention B=64`) and `Loki` (`d=32`) baselines."""

    hidden_size: int = 6656
    num_qo_heads: int = 32
    num_kv_heads: int = 2
    head_dim: int = 128
    qk_scale_factor: float = 3.87
    page_size: int = 16
    block_size: int = 64

    # Method & calibration mode:
    method_mode: Tier1MethodMode = "quest_xattention"
    calibrated: bool = False
    remainder_scale_with_log_n_rem: bool = True

    # Budget ladder (`16384, 8192, 4096, 2048`) or fractional (`0.02, 0.01`):
    budget_cap: int | None = 8192
    budget_ratio: float | None = None
    fractional_min_budget: int = 0
    fractional_hard_cap: int = 16384

    # XAttention antidiagonal strides:
    xattention_stride_16k: int = 16
    xattention_stride_sub16k: int = 8

    # Loki PCA rank:
    loki_pca_dim: int = 32

    # Kernel & KV settings:
    kv_mode: KVCacheMode = "bfloat16"
    prefill_backend: Tier1PrefillBackend = "flashinfer_bsr"
    default_max_seq_len: int = 132096
    xattention_mb_chunk: int = 32

    @property
    def gqa_group_size(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    @property
    def sm_scale(self) -> float:
        return self.head_dim**-0.5


@dataclass(frozen=True)
class Tier1BudgetPlan:
    """Deterministic Tier-1 active token, `P=16` page, and `B=64` block budget decomposition."""

    seq_len: int
    effective_budget: int
    is_dense_passthrough: bool
    sink_tokens: int
    local_tokens: int
    anchor_tokens: int
    sink_pages16: int
    local_pages16: int
    anchor_pages16: int
    dyn_pages16: int
    total_active_pages16: int
    sink_blocks64: int
    local_blocks64: int
    anchor_blocks64: int
    dyn_blocks64: int
    total_active_blocks64: int
    xattention_stride: int

    @property
    def total_active_decode_tokens(self) -> int:
        if self.is_dense_passthrough:
            return self.seq_len
        return min(self.seq_len, self.total_active_pages16 * 16)

    @property
    def total_active_prefill_tokens(self) -> int:
        if self.is_dense_passthrough:
            return self.seq_len
        return min(self.seq_len, self.total_active_blocks64 * 64)


def compute_tier1_budget_plan(
    seq_len: int,
    budget_cap: int | None = 8192,
    budget_ratio: float | None = None,
    fractional_min_budget: int = 0,
    fractional_hard_cap: int = 16384,
    stride_16k: int = 16,
    stride_sub16k: int = 8,
) -> Tier1BudgetPlan:
    """Compute exact Tier-1 (`cmp = 0`) page-16 and block-64 budget allocation for length ``N``.

    * Matches ``configs/selected_architecture_spec.json`` (`tier1_baseline_quest_lserve_p16`):
      - ``B >= 4096``: ``512`` anchor tokens (`4` sink + `28` local = `32` pages) + ``B - 512`` dynamic.
      - ``576 <= B < 4096`` (including ``B = 2048``): ``256`` anchor tokens (`4` sink + `12` local =
        `16` pages) + ``B - 256`` dynamic (`112` pages = `1,792` tokens at `B = 2048`).
      - ``B < 576`` (e.g. fractional `top 1%` at `16k/32k`): shrinks anchor window proportionally
        so ``anchor_pages <= (B // 16) // 2`` while preserving at least half the budget for dynamic
        retrieval pages.
    * Prefill (`B = 64` blocks): pins ``N_sink = 64`` (`1` block) + ``W_local = 512`` (`8` blocks)
      whenever ``B_eff >= 768`` (`>= 12` blocks), shrinking proportionally for smaller ``B_eff``,
      with ``anchor_blocks64 + dyn_blocks64 <= B_eff // 64`` everywhere.
    """
    n_tok = int(seq_len)
    if n_tok <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    if budget_ratio is not None:
        rho = float(budget_ratio)
        if rho <= 0.0:
            raise ValueError(f"budget_ratio must be positive, got {budget_ratio}")
        raw_16 = 16 * int(math.ceil((rho * n_tok) / 16.0))
        b_eff = min(
            n_tok,
            int(fractional_hard_cap),
            max(int(fractional_min_budget), max(16, raw_16)),
        )
        if budget_cap is not None:
            b_eff = min(b_eff, int(budget_cap))
    elif budget_cap is not None:
        if int(budget_cap) <= 0:
            raise ValueError(f"budget_cap must be positive, got {budget_cap}")
        b_eff = min(n_tok, int(budget_cap))
    else:
        b_eff = n_tok

    if b_eff < n_tok:
        b_eff = max(16, (b_eff // 16) * 16)

    total_seq_pages = (n_tok + 15) // 16
    total_seq_blocks = (n_tok + 63) // 64
    stride = int(stride_16k) if b_eff >= 16384 else int(stride_sub16k)

    if b_eff >= n_tok:
        sink_tok = min(n_tok, 64)
        loc_tok = min(max(0, n_tok - sink_tok), 448 if b_eff >= 4096 else 192)
        anc_tok = sink_tok + loc_tok
        sink_p = min(total_seq_pages, (sink_tok + 15) // 16)
        loc_p = min(max(0, total_seq_pages - sink_p), (loc_tok + 15) // 16)
        anc_p = sink_p + loc_p
        dyn_p = max(0, total_seq_pages - anc_p)
        sink_b = min(total_seq_blocks, 1)
        loc_b = min(max(0, total_seq_blocks - sink_b), 8)
        anc_b = sink_b + loc_b
        dyn_b = max(0, total_seq_blocks - anc_b)
        return Tier1BudgetPlan(
            seq_len=n_tok,
            effective_budget=b_eff,
            is_dense_passthrough=True,
            sink_tokens=sink_tok,
            local_tokens=loc_tok,
            anchor_tokens=anc_tok,
            sink_pages16=sink_p,
            local_pages16=loc_p,
            anchor_pages16=anc_p,
            dyn_pages16=dyn_p,
            total_active_pages16=total_seq_pages,
            sink_blocks64=sink_b,
            local_blocks64=loc_b,
            anchor_blocks64=anc_b,
            dyn_blocks64=dyn_b,
            total_active_blocks64=total_seq_blocks,
            xattention_stride=stride,
        )

    # Sparse P=16 decode allocation:
    cap_pages = max(1, b_eff // 16)
    if b_eff >= 4096:
        sink_p = 4
        loc_p = 28
    elif b_eff >= 576:
        sink_p = 4
        loc_p = 12
    else:
        anc_p_small = max(1, cap_pages // 2)
        if anc_p_small >= 4:
            sink_p = min(4, max(1, anc_p_small // 4))
            loc_p = anc_p_small - sink_p
        elif anc_p_small >= 2:
            sink_p = 1
            loc_p = anc_p_small - 1
        else:
            sink_p = 0
            loc_p = 1
    anc_p = sink_p + loc_p
    dyn_p = max(0, cap_pages - anc_p)

    # Sparse B=64 prefill allocation (N_sink=64 + W_local=512 inside B_eff; proportional shrink < 768):
    cap_blocks = max(1, b_eff // 64)
    if cap_blocks >= 12:
        sink_b = 1
        loc_b = 8  # 512-token local causal window
    elif cap_blocks >= 6:
        sink_b = 1
        loc_b = 3
    elif cap_blocks >= 2:
        anc_b_small = max(1, cap_blocks // 2)
        sink_b = 1 if anc_b_small >= 2 else 0
        loc_b = max(1, anc_b_small - sink_b)
    else:
        sink_b = 0
        loc_b = 1
    anc_b = min(cap_blocks, sink_b + loc_b)
    dyn_b = max(0, cap_blocks - anc_b)

    return Tier1BudgetPlan(
        seq_len=n_tok,
        effective_budget=b_eff,
        is_dense_passthrough=False,
        sink_tokens=sink_p * 16,
        local_tokens=loc_p * 16,
        anchor_tokens=anc_p * 16,
        sink_pages16=sink_p,
        local_pages16=loc_p,
        anchor_pages16=anc_p,
        dyn_pages16=dyn_p,
        total_active_pages16=anc_p + dyn_p,
        sink_blocks64=sink_b,
        local_blocks64=loc_b,
        anchor_blocks64=anc_b,
        dyn_blocks64=dyn_b,
        total_active_blocks64=anc_b + dyn_b,
        xattention_stride=stride,
    )


@dataclass
class CalibratedQHeadParameters:
    """Compact container for the `832` calibrated Tier-1 scalars (`416` `w_{l,h}` + `416` `delta_{l,h}`)."""

    w_by_layer: dict[int, torch.Tensor]
    delta_by_layer: dict[int, torch.Tensor]
    remainder_scale_with_log_n_rem: bool = True

    @classmethod
    def load_json(
        cls,
        json_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "CalibratedQHeadParameters":
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        layers_dict = payload["layers"]
        w_map: dict[int, torch.Tensor] = {}
        d_map: dict[int, torch.Tensor] = {}
        for l_str, entry in layers_dict.items():
            l_idx = int(l_str)
            w_vals = [float(x) for x in entry["q_head_weights_w_lh"]]
            d_vals = [float(x) for x in entry["remainder_offsets_delta_lh"]]
            if len(w_vals) != 32 or len(d_vals) != 32:
                raise ValueError(
                    f"Layer {l_idx} expected 32 w_lh and 32 delta_lh values, "
                    f"got {len(w_vals)} and {len(d_vals)}."
                )
            w_map[l_idx] = torch.tensor(w_vals, dtype=torch.float32, device=device).clamp(
                0.0, 1.0
            )
            d_map[l_idx] = torch.tensor(d_vals, dtype=torch.float32, device=device)
        scale_log_n = bool(payload.get("remainder_scale_with_log_n_rem", True))
        return cls(
            w_by_layer=w_map,
            delta_by_layer=d_map,
            remainder_scale_with_log_n_rem=scale_log_n,
        )


def make_orthonormal_fallback_pca_basis(
    num_kv_heads: int = 2,
    head_dim: int = 128,
    pca_dim: int = 32,
    seed: int = 202607,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Construct a deterministic orthonormal ``[2, 128, 32]`` basis when no pre-fit PCA is given."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    bases: list[torch.Tensor] = []
    for _ in range(num_kv_heads):
        mat = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float32)
        q_orth, _ = torch.linalg.qr(mat)
        bases.append(q_orth[:, :pca_dim].contiguous())
    return torch.stack(bases, dim=0).to(device=device)


def fit_loki_pca_basis_from_covariance(
    cov_2dd: torch.Tensor,
    pca_dim: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form NoPE Key PCA eigendecomposition (`0` SGD steps) for one Global layer.

    Args:
        cov_2dd: Symmetric key second-moment/covariance matrix ``[2, 128, 128]`` (`float64`/`float32`).
        pca_dim: Principal subspace rank (`d = 32`).

    Returns:
        ``(basis [2, 128, pca_dim] float32, explained_variance_ratio [2, pca_dim] float32)``
    """
    if cov_2dd.ndim != 3 or cov_2dd.shape[1] != cov_2dd.shape[2]:
        raise ValueError(f"Expected [2, D, D] covariance tensor, got {tuple(cov_2dd.shape)}")
    sym = 0.5 * (cov_2dd.double() + cov_2dd.double().transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)  # ascending order
    evals = evals.clamp_min(0.0)
    top_vecs = evecs[:, :, -pca_dim:].flip(dims=[-1]).float().contiguous()
    top_vals = evals[:, -pca_dim:].flip(dims=[-1])
    tot_var = evals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    ev_ratio = (top_vals / tot_var).float().contiguous()
    return top_vecs, ev_ratio


def score_xattention_blocks(
    q_tilde_bhsd: torch.Tensor,
    k_tilde_bhsd: torch.Tensor,
    gate_bhsd: torch.Tensor | None = None,
    q_head_weights: torch.Tensor | None = None,
    q_offset: int = 0,
    block_size: int = 64,
    stride: int = 8,
    mb_chunk: int = 32,
) -> tuple[torch.Tensor, int, int]:
    """Compute exact XAttention strided-antidiagonal `64x64` block scores ``[B, 2, MB, NB]``.

    Probes every key column and query row via ``(i + r) == S - 1 (mod S)`` (`1 / S` of dense FLOPs),
    weights each query head's block probability sum by ``w_{l,h} * gamma_{t,h}``, and sums over the
    16 Q heads sharing each Global KV head (`g in {0, 1}`).

    Returns:
        ``(group_block_scores [B, 2, MB, NB] float32, qb_start, qb_end)`` where ``MB = qb_end - qb_start``
        aligns cleanly to global 64-token query block indices ``[qb_start .. qb_end - 1]``.
    """
    if block_size != 64 or block_size % stride != 0:
        raise ValueError(f"block_size=64 must be divisible by stride, got block_size={block_size}, stride={stride}")

    bsz, h_q, q_len, dim = q_tilde_bhsd.shape
    _, h_kv, k_len, _ = k_tilde_bhsd.shape
    grp = h_q // h_kv
    g_per_blk = block_size // stride
    sm_scale = dim**-0.5
    device = q_tilde_bhsd.device

    qb_start = int(q_offset) // block_size
    qb_end = (int(q_offset) + q_len + block_size - 1) // block_size
    mb = max(1, qb_end - qb_start)
    nb = max(1, (k_len + block_size - 1) // block_size)

    pad_q_left = int(q_offset) - qb_start * block_size
    pad_q_right = qb_end * block_size - (int(q_offset) + q_len)
    pad_k_right = nb * block_size - k_len

    q_bf16 = q_tilde_bhsd.to(torch.bfloat16)
    k_bf16 = k_tilde_bhsd.to(torch.bfloat16)
    if pad_q_left > 0 or pad_q_right > 0:
        q_bf16 = F.pad(q_bf16, (0, 0, pad_q_left, pad_q_right))
    if pad_k_right > 0:
        k_bf16 = F.pad(k_bf16, (0, 0, 0, pad_k_right))

    # Token-level gate activity w_{l,h} * gamma_{t,h}: [B, 2, 16, MB * 64]
    if gate_bhsd is not None:
        gamma_tok = gate_bhsd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))  # [B, 32, q_len]
        if pad_q_left > 0 or pad_q_right > 0:
            gamma_tok = F.pad(gamma_tok, (pad_q_left, pad_q_right), value=0.0)
    else:
        gamma_tok = torch.ones((bsz, h_q, mb * block_size), dtype=torch.float32, device=device)
        if pad_q_left > 0:
            gamma_tok[:, :, :pad_q_left] = 0.0
        if pad_q_right > 0:
            gamma_tok[:, :, mb * block_size - pad_q_right :] = 0.0

    if q_head_weights is not None:
        gamma_tok = gamma_tok * q_head_weights.float().to(device).view(1, h_q, 1)
    gamma_view = gamma_tok.view(bsz, h_kv, grp, mb, g_per_blk, stride)

    # Reshape into antidiagonal residue pairs: (a) on Q paired with (S - 1 - a) on K
    q_grid = q_bf16.view(bsz, h_kv, grp, mb, g_per_blk, stride, dim)
    k_grid = k_bf16.view(bsz, h_kv, nb, g_per_blk, stride, dim).flip(dims=[4])

    out_scores = torch.zeros((bsz, h_kv, mb, nb), dtype=torch.float32, device=device)

    nb_idx = torch.arange(nb, device=device, dtype=torch.int32).view(nb, 1)
    g2_idx = torch.arange(g_per_blk, device=device, dtype=torch.int32).view(1, g_per_blk)

    step_mb = max(1, int(mb_chunk))
    for a in range(stride):
        # k_a: [B * 2, NB * G, 128] bf16
        k_a = k_grid[:, :, :, :, a, :].reshape(bsz * h_kv, nb * g_per_blk, dim)
        k_pos_a = (nb_idx * block_size + g2_idx * stride + (stride - 1 - a)).reshape(
            1, nb * g_per_blk
        )
        k_valid_a = k_pos_a < k_len

        for m0 in range(0, mb, step_mb):
            m1 = min(m0 + step_mb, mb)
            mc = m1 - m0
            q_a = q_grid[:, :, :, m0:m1, :, a, :].reshape(
                bsz * h_kv, grp * mc * g_per_blk, dim
            )
            mb_idx = torch.arange(
                qb_start + m0, qb_start + m1, device=device, dtype=torch.int32
            ).view(mc, 1)
            g1_idx = torch.arange(
                g_per_blk, device=device, dtype=torch.int32
            ).view(1, g_per_blk)
            q_pos_a = (mb_idx * block_size + g1_idx * stride + a).reshape(
                mc * g_per_blk, 1
            )
            q_valid_a = (q_pos_a >= int(q_offset)) & (q_pos_a < int(q_offset) + q_len)

            # For padded query rows (~q_valid_a, where gamma_view == 0), keep col 0 unmasked
            # so BF16 softmax runs in-place with zero NaN and zero extra FP32 tensor copies!
            causal_valid_2d = (k_pos_a <= q_pos_a) & k_valid_a
            has_any_k = causal_valid_2d.any(dim=-1, keepdim=True)
            safe_mask_2d = torch.where(
                has_any_k,
                causal_valid_2d,
                torch.arange(nb * g_per_blk, device=device).view(1, -1) == 0,
            )

            logits_bf16 = torch.bmm(q_a, k_a.transpose(1, 2)).view(
                bsz * h_kv, grp, mc * g_per_blk, nb * g_per_blk
            )
            logits_bf16.mul_(sm_scale)
            logits_bf16.masked_fill_(
                ~safe_mask_2d.view(1, 1, mc * g_per_blk, nb * g_per_blk),
                float("-inf"),
            )
            probs_bf16 = torch.softmax(logits_bf16, dim=-1)

            blk_probs = (
                probs_bf16.view(bsz, h_kv, grp, mc, g_per_blk, nb, g_per_blk)
                .sum(dim=-1, dtype=torch.float32)
            )
            valid_row_f = (has_any_k & q_valid_a).float().view(1, 1, 1, mc, g_per_blk, 1)
            w_gamma = gamma_view[:, :, :, m0:m1, :, a].unsqueeze(-1) * valid_row_f
            out_scores[:, :, m0:m1, :] += (blk_probs * w_gamma).sum(dim=(2, 4))

    return out_scores, qb_start, qb_end


def score_loki_prefill_blocks(
    q_tilde_bhsd: torch.Tensor,
    k_tilde_bhsd: torch.Tensor,
    pca_basis_2dr: torch.Tensor,
    gate_bhsd: torch.Tensor | None = None,
    q_offset: int = 0,
    block_size: int = 64,
    stride: int = 8,
    mb_chunk: int = 32,
) -> tuple[torch.Tensor, int, int]:
    """Score `64x64` prefill blocks exclusively inside Loki's ``d = 32`` NoPE Key PCA subspace."""
    bsz, h_q, q_len, dim = q_tilde_bhsd.shape
    _, h_kv, k_len, _ = k_tilde_bhsd.shape
    grp = h_q // h_kv
    pca_dim = pca_basis_2dr.shape[-1]
    basis = pca_basis_2dr.to(device=q_tilde_bhsd.device, dtype=torch.bfloat16)

    q_grp = q_tilde_bhsd.to(torch.bfloat16).view(bsz, h_kv, grp, q_len, dim)
    q_pca = torch.einsum("bghtd,gdr->bghtr", q_grp, basis).reshape(
        bsz, h_q, q_len, pca_dim
    )
    k_pca = torch.einsum("bgkd,gdr->bgkr", k_tilde_bhsd.to(torch.bfloat16), basis)

    # Preserve exact 1/sqrt(128) logit temperature when scoring in d=32 subspace:
    scale_corr = math.sqrt(float(pca_dim) / float(dim))
    return score_xattention_blocks(
        q_tilde_bhsd=q_pca * scale_corr,
        k_tilde_bhsd=k_pca,
        gate_bhsd=gate_bhsd,
        q_head_weights=None,
        q_offset=q_offset,
        block_size=block_size,
        stride=stride,
        mb_chunk=mb_chunk,
    )


def build_tier1_prefill_block_mask(
    group_scores: torch.Tensor,
    qb_start: int,
    k_len: int,
    config: Tier1BaselineConfig,
    budget_cap: int | None = None,
    budget_ratio: float | None = None,
) -> torch.Tensor:
    """Build causal ``[B, 2, MB, NB]`` boolean block-64 mask via vectorized top-k selection."""
    bsz, h_kv, mb, nb = group_scores.shape
    device = group_scores.device
    blk = config.block_size

    b_cap = config.budget_cap if (budget_cap is None and budget_ratio is None) else budget_cap
    b_rat = config.budget_ratio if budget_ratio is None else budget_ratio

    qb_glob = torch.arange(qb_start, qb_start + mb, device=device).view(mb, 1)
    kb_glob = torch.arange(nb, device=device).view(1, nb)
    causal_2d = kb_glob <= qb_glob

    # Fast vectorized path for fixed `budget_cap` (`16384, 8192, 4096, 2048` or dense `None`):
    if b_rat is None:
        if b_cap is None or int(b_cap) >= k_len:
            return causal_2d.view(1, 1, mb, nb).expand(bsz, h_kv, mb, nb).contiguous()

        ref_plan = compute_tier1_budget_plan(
            seq_len=max(k_len, int(b_cap) + blk),
            budget_cap=b_cap,
            budget_ratio=None,
            fractional_min_budget=config.fractional_min_budget,
            fractional_hard_cap=config.fractional_hard_cap,
            stride_16k=config.xattention_stride_16k,
            stride_sub16k=config.xattention_stride_sub16k,
        )
        max_kb_row = torch.clamp(qb_glob + 1, max=nb)  # [MB, 1]
        dense_rows = ((qb_glob + 1) * blk <= int(b_cap)) | (
            max_kb_row <= ref_plan.total_active_blocks64
        )
        sink_end = ref_plan.sink_blocks64
        loc_start_row = torch.clamp(max_kb_row - ref_plan.local_blocks64, min=sink_end)

        anchor_2d = causal_2d & (
            dense_rows | (kb_glob < sink_end) | (kb_glob >= loc_start_row)
        )
        mask_out = anchor_2d.view(1, 1, mb, nb).expand(bsz, h_kv, mb, nb).clone()

        k_dyn = ref_plan.dyn_blocks64
        if k_dyn <= 0:
            return mask_out

        cand_2d = causal_2d & (~anchor_2d)  # [MB, NB]
        cand_counts = cand_2d.sum(dim=-1)  # [MB]
        take_all_rows = (cand_counts > 0) & (cand_counts <= k_dyn)
        if bool(take_all_rows.any().item()):
            mask_out = mask_out | (cand_2d & take_all_rows.unsqueeze(1)).view(1, 1, mb, nb)

        topk_rows = torch.nonzero(cand_counts > k_dyn, as_tuple=True)[0]
        if topk_rows.numel() > 0:
            sub_scores = group_scores[:, :, topk_rows, :].masked_fill(
                ~cand_2d[topk_rows].view(1, 1, -1, nb), float("-inf")
            )
            top_idx = torch.topk(sub_scores, k=k_dyn, dim=-1).indices
            sub_mask = mask_out[:, :, topk_rows, :]
            sub_mask.scatter_(-1, top_idx, True)
            mask_out[:, :, topk_rows, :] = sub_mask
        return mask_out

    # Fractional `budget_ratio` path grouped by unique `(sink_b, loc_b, dyn_b)`:
    mask_out = torch.zeros((bsz, h_kv, mb, nb), dtype=torch.bool, device=device)
    for r in range(mb):
        q_blk_idx = qb_start + r
        prefix_len = min(k_len, (q_blk_idx + 1) * blk)
        plan = compute_tier1_budget_plan(
            seq_len=prefix_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=config.fractional_min_budget,
            fractional_hard_cap=config.fractional_hard_cap,
            stride_16k=config.xattention_stride_16k,
            stride_sub16k=config.xattention_stride_sub16k,
        )
        max_kb = min(nb, q_blk_idx + 1)
        if plan.is_dense_passthrough or max_kb <= plan.total_active_blocks64:
            mask_out[:, :, r, :max_kb] = True
            continue

        sink_end = min(max_kb, plan.sink_blocks64)
        loc_start = max(sink_end, max_kb - plan.local_blocks64)
        if sink_end > 0:
            mask_out[:, :, r, :sink_end] = True
        if loc_start < max_kb:
            mask_out[:, :, r, loc_start:max_kb] = True

        avail_mid = loc_start - sink_end
        k_dyn = min(avail_mid, plan.dyn_blocks64)
        if k_dyn > 0:
            mid_scores = group_scores[:, :, r, sink_end:loc_start]
            top_rel = torch.topk(mid_scores, k=k_dyn, dim=-1).indices + sink_end
            mask_out[:, :, r, :max_kb].scatter_(-1, top_rel, True)

    return mask_out & causal_2d.view(1, 1, mb, nb)


@torch.no_grad()
def score_pages_quest_fast_b1_bf16(
    paged_kv: HierarchicalPagedKVCache,
    query_bhd: torch.Tensor,
    gate_bhd: torch.Tensor | None = None,
    q_head_weights: torch.Tensor | None = None,
    sink_pages: int = 4,
    recent_pages: int = 28,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-copy BF16 TensorCore `Quest P=16` page scorer for `B=1` identity page table (`~0.03 ms/layer`)."""
    seq_len = int(paged_kv.seq_lens[0].item())
    n_p = max(1, (seq_len + 15) // 16)
    device = paged_kv.device

    # Zero-copy slice directly on pre-partitioned B=1 physical pages `[0 .. n_p)`:
    m_bf16 = paged_kv.k_min[:n_p].permute(1, 2, 0)  # [2, 128, n_p] view
    M_bf16 = paged_kv.k_max[:n_p].permute(1, 2, 0)  # [2, 128, n_p] view

    q_bf16 = query_bhd.to(torch.bfloat16).view(2, 16, 128)
    q_pos = F.relu(q_bf16)
    q_neg = -F.relu(-q_bf16)
    ub = (
        torch.bmm(q_pos, M_bf16).float() + torch.bmm(q_neg, m_bf16).float()
    ) * paged_kv.sm_scale  # [2, 16, n_p]

    if sink_pages + recent_pages > 0 and paged_kv.kv_mode == "bfloat16":
        if n_p <= sink_pages + recent_pages:
            k_anc = paged_kv.k_cache[:n_p]
            has_tail = True
        else:
            s_end = min(sink_pages, n_p)
            r_start = max(s_end, n_p - recent_pages)
            k_anc = torch.cat(
                [paged_kv.k_cache[:s_end], paged_kv.k_cache[r_start:n_p]], dim=0
            )
            has_tail = recent_pages > 0
        # k_anc: [P_anc, 2, 16, 128] -> [2, P_anc * 16, 128]
        k_anc_g = k_anc.permute(1, 0, 2, 3).reshape(2, -1, 128)
        anc_lg = (
            torch.bmm(q_bf16, k_anc_g.transpose(1, 2)).float() * paged_kv.sm_scale
        )
        rem = seq_len % 16
        if rem != 0 and has_tail:
            anc_lg[:, :, -(16 - rem) :] = float("-inf")
        anc_lse = torch.logsumexp(anc_lg, dim=-1, keepdim=True)  # [2, 16, 1]
    elif sink_pages + recent_pages > 0:
        anc_lse = paged_kv.compute_anchor_lse(
            query_bhd, sink_pages=sink_pages, recent_pages=recent_pages
        ).view(2, 16, 1)
    else:
        anc_lse = torch.zeros((2, 16, 1), dtype=torch.float32, device=device)

    if gate_bhd is not None:
        gamma = gate_bhd.float().view(2, 16, 128).norm(p=2, dim=-1) / math.sqrt(128.0)
    else:
        gamma = torch.ones((2, 16), dtype=torch.float32, device=device)

    if q_head_weights is not None:
        gamma = gamma * q_head_weights.float().to(device).view(2, 16)

    group_scores = (
        (ub - anc_lse + torch.log(gamma + eps).unsqueeze(-1)).amax(dim=1).unsqueeze(0).contiguous()
    )  # [1, 2, n_p]
    if sink_pages > 0:
        group_scores[0, :, : min(sink_pages, n_p)] = 1.0e6
    if recent_pages > 0:
        group_scores[0, :, max(0, n_p - recent_pages) : n_p] = 1.0e6
    return group_scores


def apply_remainder_offset_scaling(
    u_slc: torch.Tensor,
    lse_slc: torch.Tensor,
    n_rem: torch.Tensor,
    delta_lh: torch.Tensor,
    scale_with_log_n_rem: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply calibrated softmax denominator shrinkage ``sigma(L_slc - L_rem_hat) * u_slc``.

    Whenever ``n_rem == 0`` (all causal tokens selected, e.g. dense passthrough or early causal
    prefix ``t < B_eff``), scaling is **identically `1.0`**.

    Args:
        u_slc: ``[B, 32, D]`` (decode) or ``[B, 32, S, D]`` (prefill).
        lse_slc: ``[B, 32]`` (decode) or ``[B, 32, S]`` (prefill) natural-log LSE.
        n_rem: ``[B, 2]`` (decode) or ``[B, 2, S]`` (prefill) unselected token count per KV group.
        delta_lh: ``[32]`` calibrated log-remainder offsets.
    """
    bsz = u_slc.shape[0]
    h_q = u_slc.shape[1]
    h_kv = n_rem.shape[1]
    grp = h_q // h_kv
    device = u_slc.device

    n_rem_q = n_rem.repeat_interleave(grp, dim=1).float()
    has_rem = n_rem_q > 0.0

    if u_slc.ndim == 3:
        delta_view = delta_lh.float().to(device).view(1, h_q)
    else:
        delta_view = delta_lh.float().to(device).view(1, h_q, 1)

    if scale_with_log_n_rem:
        safe_log_n = torch.log(n_rem_q.clamp_min(1.0))
        l_rem_hat = delta_view + safe_log_n
    else:
        l_rem_hat = delta_view.expand_as(lse_slc)

    keep_scale = torch.where(
        has_rem,
        torch.sigmoid(lse_slc.float() - l_rem_hat),
        torch.ones_like(lse_slc, dtype=torch.float32),
    )
    u_scaled = (u_slc.float() * keep_scale.unsqueeze(-1)).to(u_slc.dtype)
    return u_scaled, keep_scale


@dataclass
class Tier1ForwardResult:
    """Diagnostic metadata returned when ``return_tier1_result=True``."""

    u_out: torch.Tensor
    budget_plan: Tier1BudgetPlan
    active_tokens_per_kv: torch.Tensor
    n_rem_per_kv: torch.Tensor
    keep_scale: torch.Tensor | None = None
    lse_slc: torch.Tensor | None = None


class _SharedTier1KernelWorkspaces:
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
        min_bytes: int = 512 * 1024 * 1024,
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

    @classmethod
    def mint_session_token(cls) -> int:
        cls._session_counter += 1
        return cls._session_counter


class Tier1QuestXAttentionGlobalAttention(nn.Module):
    """Drop-in Global NoPE ``self_attn`` adapter for Tier-1 (`Quest/LServe + XAttention`) & `Loki`.

    * Reuses frozen NVFP4 ``base_attn.{q_proj, k_proj, v_proj, gate_proj, o_proj, qk_norm}`` in-place.
    * Seamlessly supports HuggingFace ``DynamicCache`` across chunked prefill (`q_len > 1`, arbitrary
      ``q_offset``) and single-token greedy decode (`q_len == 1`), syncing a zero-reallocation
      ``HierarchicalPagedKVCache`` (`page_size = 16`, ``2*B`` independent-KV-head FlashInfer ``xqa``).
    * Also supports uncached full-sequence prefill (`past_key_values=None`) via ``flashinfer_bsr``,
      ``flex`` (`FlexAttention` `BlockMask`), or exact FP32 ``reference``.
    """

    def __init__(
        self,
        base_attn: nn.Module,
        layer_idx: int,
        config: Tier1BaselineConfig | None = None,
        q_head_weights: torch.Tensor | None = None,
        remainder_offsets: torch.Tensor | None = None,
        loki_pca_basis: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if getattr(base_attn, "is_local_attention", False):
            raise ValueError(
                f"Tier1QuestXAttentionGlobalAttention targets only Global NoPE layers "
                f"{GLOBAL_NOPE_LAYER_INDICES}, got sliding_attention layer {layer_idx}."
            )
        self.layer_idx = int(layer_idx)
        self.base_attn = base_attn
        for p in self.base_attn.parameters():
            p.requires_grad_(False)

        ref_param = next(self.base_attn.parameters(), None)
        dev = ref_param.device if ref_param is not None else torch.device("cuda")
        self.config = Tier1BaselineConfig() if config is None else config

        if q_head_weights is None:
            w_init = torch.ones((self.config.num_qo_heads,), dtype=torch.float32, device=dev)
        else:
            w_init = q_head_weights.detach().float().to(dev).clamp(0.0, 1.0)
        self.register_buffer("q_head_weights", w_init, persistent=False)

        if remainder_offsets is None:
            d_init = torch.zeros((self.config.num_qo_heads,), dtype=torch.float32, device=dev)
        else:
            d_init = remainder_offsets.detach().float().to(dev)
        self.register_buffer("remainder_offsets", d_init, persistent=False)

        if self.config.method_mode == "loki":
            if loki_pca_basis is None:
                pca_init = make_orthonormal_fallback_pca_basis(
                    num_kv_heads=self.config.num_kv_heads,
                    head_dim=self.config.head_dim,
                    pca_dim=self.config.loki_pca_dim,
                    seed=202600 + self.layer_idx,
                    device=dev,
                )
            else:
                pca_init = loki_pca_basis.detach().float().to(dev)
            self.register_buffer("loki_pca_basis", pca_init, persistent=False)
        else:
            self.loki_pca_basis: torch.Tensor | None = None

        self._paged_kv: HierarchicalPagedKVCache | None = None
        self._loki_k_pages: torch.Tensor | None = None  # [max_pages, 2, 16, d_pca] bf16
        self._active_session_token: int = -1
        self.last_result: Tier1ForwardResult | None = None

    def project_qkv_and_gate(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute ``q_proj, k_proj, v_proj, qk_norm(3.87), sigmoid(gate_proj)``."""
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

        gate_flat = torch.sigmoid(self.base_attn.gate_proj(hidden_states))
        gate_bhsd = gate_flat.view(bsz, seq_len, h_q, dim).transpose(1, 2)
        return q_tilde, k_tilde, v, gate_bhsd, gate_flat

    def _ensure_paged_kv(
        self,
        batch_size: int,
        required_seq_len: int,
        device: torch.device,
    ) -> HierarchicalPagedKVCache:
        target_max = max(int(self.config.default_max_seq_len), int(required_seq_len) + 1024)
        target_max = ((target_max + 15) // 16) * 16
        if (
            self._paged_kv is None
            or self._paged_kv.batch_size != batch_size
            or self._paged_kv.max_seq_len < required_seq_len
            or self._paged_kv.device != device
            or self._paged_kv.kv_mode != self.config.kv_mode
        ):
            ws = _SharedTier1KernelWorkspaces.get_decode_workspace(device)
            self._paged_kv = HierarchicalPagedKVCache(
                batch_size=batch_size,
                max_seq_len=target_max,
                page_size=self.config.page_size,
                num_qo_heads=self.config.num_qo_heads,
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.head_dim,
                kv_mode=self.config.kv_mode,
                device=device,
                workspace_buffer=ws,
            )
            if self.config.method_mode == "loki":
                self._loki_k_pages = torch.zeros(
                    (
                        self._paged_kv.max_pages,
                        self.config.num_kv_heads,
                        self.config.page_size,
                        self.config.loki_pca_dim,
                    ),
                    dtype=torch.bfloat16,
                    device=device,
                )
        return self._paged_kv

    @torch.no_grad()
    def _append_loki_pca_keys(
        self,
        paged_kv: HierarchicalPagedKVCache,
        k_new_bhsd: torch.Tensor,
        prev_len: int,
    ) -> None:
        if self.config.method_mode != "loki":
            return
        assert self.loki_pca_basis is not None
        if self._loki_k_pages is None or self._loki_k_pages.shape[0] < paged_kv.max_pages:
            self._loki_k_pages = torch.zeros(
                (
                    paged_kv.max_pages,
                    self.config.num_kv_heads,
                    self.config.page_size,
                    self.config.loki_pca_dim,
                ),
                dtype=torch.bfloat16,
                device=paged_kv.device,
            )
        bsz, _, seq_add, _ = k_new_bhsd.shape
        if seq_add == 0:
            return
        basis = self.loki_pca_basis.to(dtype=torch.bfloat16, device=k_new_bhsd.device)
        k_proj = torch.einsum("bgtd,gdr->btgr", k_new_bhsd.to(torch.bfloat16), basis).contiguous()

        t_off = torch.arange(seq_add, dtype=torch.int32, device=paged_kv.device).unsqueeze(0)
        abs_pos = prev_len + t_off  # [1, seq_add]
        abs_pos = abs_pos.expand(bsz, -1)
        log_pages = (abs_pos // 16).long()
        slots = (abs_pos % 16).long()
        phys = torch.gather(paged_kv.page_table[:bsz], 1, log_pages).long()
        self._loki_k_pages[phys.reshape(-1), :, slots.reshape(-1), :] = k_proj.reshape(
            -1, self.config.num_kv_heads, self.config.loki_pca_dim
        )

    @torch.no_grad()
    def _sync_dynamic_cache_to_paged_kv(
        self,
        past_key_values: Any,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
        k_full_bhsd: torch.Tensor,
        v_full_bhsd: torch.Tensor,
    ) -> HierarchicalPagedKVCache:
        """Keep ``self._paged_kv`` (`P=16` bounds + `xqa` pages) strictly synced to ``DynamicCache``."""
        bsz, _, k_len, _ = k_full_bhsd.shape
        seq_add = k_new_bhsd.shape[2]
        q_offset = k_len - seq_add
        paged_kv = self._ensure_paged_kv(bsz, k_len, k_full_bhsd.device)

        token_map = getattr(past_key_values, "_tier1_layer_tokens", None)
        if token_map is None:
            token_map = {}
            setattr(past_key_values, "_tier1_layer_tokens", token_map)

        cached_tok = token_map.get(self.layer_idx, None)
        if (
            cached_tok is not None
            and cached_tok == self._active_session_token
            and paged_kv.get_seq_length(0) == q_offset
        ):
            self._append_loki_pca_keys(paged_kv, k_new_bhsd, prev_len=q_offset)
            paged_kv.append(k_new_bhsd, v_new_bhsd, kv_input_layout="BHSD")
            return paged_kv

        # Brand-new DynamicCache session (or externally cropped/pre-filled cache): reset & sync cleanly.
        new_tok = _SharedTier1KernelWorkspaces.mint_session_token()
        token_map[self.layer_idx] = new_tok
        self._active_session_token = new_tok
        paged_kv.reset()
        self._append_loki_pca_keys(paged_kv, k_full_bhsd, prev_len=0)
        paged_kv.append(k_full_bhsd, v_full_bhsd, kv_input_layout="BHSD")
        return paged_kv

    def release_dynamic_cache_session(self) -> None:
        """Release lazy ``HierarchicalPagedKVCache`` and Loki scratch buffers."""
        self._paged_kv = None
        self._loki_k_pages = None
        self._active_session_token = -1

    @torch.no_grad()
    def _truncate_paged_kv_to(self, target_len: int) -> None:
        if self._paged_kv is None:
            return
        tgt = int(target_len)
        cur = self._paged_kv.get_seq_length(0)
        if tgt <= 0:
            self._paged_kv.reset()
            return
        if tgt >= cur:
            return
        old_pages = (cur + 15) // 16
        full_pages = tgt // 16
        rem16 = tgt % 16
        k_tail_bhsd: torch.Tensor | None = None
        v_tail_bhsd: torch.Tensor | None = None
        if rem16 > 0:
            k_log, v_log = self._paged_kv.dequantize_logical_kv(0)
            k_tail_bhsd = (
                k_log[full_pages * 16 : tgt].permute(1, 0, 2).unsqueeze(0).contiguous()
            )
            v_tail_bhsd = (
                v_log[full_pages * 16 : tgt].permute(1, 0, 2).unsqueeze(0).contiguous()
            )
        max_clear_p = min(old_pages + 1, self._paged_kv.max_pages_per_seq)
        if full_pages < max_clear_p:
            clear_phys = (
                self._paged_kv.page_table[:, full_pages:max_clear_p]
                .reshape(-1)
                .long()
            )
            self._paged_kv.k_min[clear_phys] = float("inf")
            self._paged_kv.k_max[clear_phys] = float("-inf")
        self._paged_kv.seq_lens.fill_(full_pages * 16)
        if rem16 > 0 and k_tail_bhsd is not None and v_tail_bhsd is not None:
            self._paged_kv.append(k_tail_bhsd, v_tail_bhsd, kv_input_layout="BHSD")

    @torch.no_grad()
    def _sync_paged_only_dynamic_cache(
        self,
        past_key_values: Any,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
    ) -> tuple[HierarchicalPagedKVCache, int, int]:
        """Zero-duplicate-BF16 sync storing Global KV exclusively in ``HierarchicalPagedKVCache``."""
        bsz, _, seq_add, _ = k_new_bhsd.shape
        token_map = getattr(past_key_values, "_tier1_layer_tokens", None)
        if token_map is None:
            token_map = {}
            setattr(past_key_values, "_tier1_layer_tokens", token_map)

        trunc_map = getattr(past_key_values, "_paged_global_truncate_len", None)
        cached_tok = token_map.get(self.layer_idx, None)
        if (
            cached_tok is not None
            and cached_tok == self._active_session_token
            and self._paged_kv is not None
        ):
            if isinstance(trunc_map, dict) and self.layer_idx in trunc_map:
                tgt_len = int(trunc_map.pop(self.layer_idx))
                self._truncate_paged_kv_to(tgt_len)
            prev_len = self._paged_kv.get_seq_length(0)
            paged_kv = self._ensure_paged_kv(bsz, prev_len + seq_add, k_new_bhsd.device)
            self._append_loki_pca_keys(paged_kv, k_new_bhsd, prev_len=prev_len)
            paged_kv.append(k_new_bhsd, v_new_bhsd, kv_input_layout="BHSD")
            return paged_kv, prev_len, paged_kv.get_seq_length(0)

        paged_kv = self._ensure_paged_kv(bsz, seq_add, k_new_bhsd.device)
        new_tok = _SharedTier1KernelWorkspaces.mint_session_token()
        token_map[self.layer_idx] = new_tok
        self._active_session_token = new_tok
        paged_kv.reset()
        self._append_loki_pca_keys(paged_kv, k_new_bhsd, prev_len=0)
        paged_kv.append(k_new_bhsd, v_new_bhsd, kv_input_layout="BHSD")
        return paged_kv, 0, paged_kv.get_seq_length(0)

    @torch.no_grad()
    def _score_pages_loki(
        self,
        paged_kv: HierarchicalPagedKVCache,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor | None,
        sink_pages: int,
        recent_pages: int,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Score `P=16` decode pages exclusively inside Loki's ``d = 32`` NoPE Key PCA subspace."""
        assert self.loki_pca_basis is not None and self._loki_k_pages is not None
        bsz = paged_kv.batch_size
        h_kv = self.config.num_kv_heads
        grp = self.config.gqa_group_size
        dim = self.config.head_dim
        d_pca = self.config.loki_pca_dim
        device = paged_kv.device

        num_pages_vec = paged_kv.num_valid_pages_tensor()
        max_p = max(1, int(num_pages_vec.max().item()))
        pt = paged_kv.page_table[:, :max_p].long()  # [B, max_p]

        # Project decode query [B, 2, 16, 128] -> [B, 2, 16, 32]
        q_grp = q_tilde_bhd.float().view(bsz, h_kv, grp, dim)
        q_pca = torch.einsum("bghd,gdr->bghr", q_grp, self.loki_pca_basis.float()) * (
            dim**-0.5
        )

        # Gather cached d=32 keys [B, max_p, 2, 16, 32] -> [B, 2, max_p * 16, 32]
        k_pages = (
            self._loki_k_pages[pt]
            .permute(0, 2, 1, 3, 4)
            .reshape(bsz, h_kv, max_p * 16, d_pca)
            .float()
        )
        tok_logits = torch.matmul(q_pca, k_pages.transpose(-1, -2))  # [B, 2, 16, max_p*16]

        tok_pos = torch.arange(max_p * 16, dtype=torch.int32, device=device).view(
            1, 1, 1, max_p * 16
        )
        valid_tok = tok_pos < paged_kv.seq_lens.view(bsz, 1, 1, 1)
        tok_logits = tok_logits.masked_fill(~valid_tok, float("-inf"))

        # Page-max approximation in d=32 subspace: [B, 2, 16, max_p]
        page_ub = tok_logits.view(bsz, h_kv, grp, max_p, 16).amax(dim=-1)

        # Anchor LSE inside Loki's d=32 subspace so margin normalization stays 100% d=32 self-contained:
        anc_lse = torch.zeros((bsz, h_kv, grp, 1), dtype=torch.float32, device=device)
        if sink_pages + recent_pages > 0:
            tok_by_page = tok_logits.view(bsz, h_kv, grp, max_p, 16)
            for b in range(bsz):
                n_p = int(num_pages_vec[b].item())
                if n_p <= 0:
                    anc_lse[b].fill_(float("-inf"))
                    continue
                if n_p <= sink_pages + recent_pages:
                    anc_idx = torch.arange(n_p, device=device, dtype=torch.long)
                else:
                    s_i = torch.arange(min(sink_pages, n_p), device=device, dtype=torch.long)
                    r0 = max(int(s_i.numel()), n_p - recent_pages)
                    r_i = torch.arange(r0, n_p, device=device, dtype=torch.long)
                    anc_idx = torch.cat([s_i, r_i], dim=0)
                anc_toks = tok_by_page[b, :, :, anc_idx, :].reshape(h_kv, grp, -1)
                anc_lse[b, :, :, 0] = torch.logsumexp(anc_toks, dim=-1)

        if gate_bhd is not None:
            gamma = (
                gate_bhd.float().view(bsz, h_kv, grp, dim).norm(p=2, dim=-1, keepdim=True)
                / math.sqrt(float(dim))
            )
        else:
            gamma = torch.ones((bsz, h_kv, grp, 1), dtype=torch.float32, device=device)

        group_scores = (page_ub - anc_lse + torch.log(gamma + eps)).amax(dim=2).contiguous()

        for b in range(bsz):
            n_p = int(num_pages_vec[b].item())
            if n_p == 0:
                continue
            if sink_pages > 0:
                group_scores[b, :, : min(sink_pages, n_p)] = 1.0e6
            if recent_pages > 0:
                r0 = max(0, n_p - recent_pages)
                group_scores[b, :, r0:n_p] = 1.0e6

        return group_scores

    def _execute_sparse_prefill_chunk(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_full_bhsd: torch.Tensor,
        v_full_bhsd: torch.Tensor,
        blk_mask_2kv: torch.Tensor,
        qb_start: int,
        q_offset: int,
        backend: Tier1PrefillBackend,
        need_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute `64x64` causal block-sparse attention for full or chunked prefill."""
        bsz, h_q, q_len, dim = q_tilde_bhsd.shape
        _, h_kv, k_len, _ = k_full_bhsd.shape
        grp = h_q // h_kv
        blk = self.config.block_size
        mb, nb = blk_mask_2kv.shape[2], blk_mask_2kv.shape[3]
        device = q_tilde_bhsd.device

        # 1. Exact float32 reference backend (also handles arbitrary unaligned q_offset % 64 != 0):
        if backend == "reference" or (q_offset % blk != 0):
            u_ref = torch.zeros((bsz, h_q, q_len, dim), dtype=torch.float32, device=device)
            lse_ref = (
                torch.zeros((bsz, h_q, q_len), dtype=torch.float32, device=device)
                if need_lse
                else None
            )
            kf = k_full_bhsd.float()
            vf = v_full_bhsd.float()
            qf = q_tilde_bhsd.float().view(bsz, h_kv, grp, q_len, dim)

            for r in range(mb):
                qb_g = qb_start + r
                t_glob0 = max(q_offset, qb_g * blk)
                t_glob1 = min(q_offset + q_len, (qb_g + 1) * blk)
                if t_glob0 >= t_glob1:
                    continue
                loc0 = t_glob0 - q_offset
                loc1 = t_glob1 - q_offset
                q_pos = torch.arange(t_glob0, t_glob1, device=device).unsqueeze(1)

                for b in range(bsz):
                    for g in range(h_kv):
                        sel_kb = torch.nonzero(blk_mask_2kv[b, g, r], as_tuple=True)[0]
                        if sel_kb.numel() == 0:
                            continue
                        k_slices = []
                        v_slices = []
                        pos_slices = []
                        for kb_i in sel_kb.tolist():
                            j0 = kb_i * blk
                            j1 = min(k_len, (kb_i + 1) * blk)
                            if j0 < j1:
                                k_slices.append(kf[b, g, j0:j1])
                                v_slices.append(vf[b, g, j0:j1])
                                pos_slices.append(torch.arange(j0, j1, device=device))
                        k_cat = torch.cat(k_slices, dim=0)
                        v_cat = torch.cat(v_slices, dim=0)
                        k_pos = torch.cat(pos_slices, dim=0).unsqueeze(0)
                        logits = (
                            torch.matmul(qf[b, g, :, loc0:loc1, :], k_cat.T)
                            * self.config.sm_scale
                        )
                        logits = logits.masked_fill(
                            (k_pos > q_pos).unsqueeze(0), float("-inf")
                        )
                        row_lse = torch.logsumexp(logits, dim=-1)  # [16, Tq]
                        probs = torch.exp(logits - row_lse.unsqueeze(-1))
                        u_ref[b, g * grp : (g + 1) * grp, loc0:loc1, :] = torch.matmul(
                            probs, v_cat
                        )
                        if lse_ref is not None:
                            lse_ref[b, g * grp : (g + 1) * grp, loc0:loc1] = row_lse

            return u_ref.to(q_tilde_bhsd.dtype), lse_ref

        # 2. Full-sequence FlexAttention BlockMask backend (`q_offset == 0`, `q_len == k_len`):
        if backend == "flex" and q_offset == 0 and q_len == k_len:
            q_bf16 = q_tilde_bhsd.to(torch.bfloat16)
            k_bf16 = k_full_bhsd.to(torch.bfloat16)
            v_bf16 = v_full_bhsd.to(torch.bfloat16)
            bm = build_flex_block_mask_from_2kv(
                blk_mask_2kv=blk_mask_2kv,
                seq_len=k_len,
                num_qo_heads=h_q,
                block_size=blk,
            )
            compiled_flex = _get_compiled_flex_attention()
            if need_lse:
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
            u_slc = compiled_flex(
                q_bf16,
                k_bf16,
                v_bf16,
                block_mask=bm,
                scale=self.config.sm_scale,
                enable_gqa=True,
                return_lse=False,
                kernel_options={"BLOCK_M": blk, "BLOCK_N": blk},
            )
            return u_slc.to(q_tilde_bhsd.dtype), None

        # 3. FlashInfer BlockSparseAttentionWrapper (`64x64`), supporting BOTH full (`q_offset == 0`)
        #    and chunked (`q_offset > 0`, `q_offset % 64 == 0`) prefill with zero recompile overhead!
        s_q_pad = mb * blk
        s_k_pad = nb * blk
        pad_q = s_q_pad - q_len
        pad_k = s_k_pad - k_len

        q_bf16 = q_tilde_bhsd.to(torch.bfloat16)
        k_bf16 = k_full_bhsd.to(torch.bfloat16)
        v_bf16 = v_full_bhsd.to(torch.bfloat16)
        if pad_q > 0:
            q_bf16 = F.pad(q_bf16, (0, 0, 0, pad_q))
        if pad_k > 0:
            k_bf16 = F.pad(k_bf16, (0, 0, 0, pad_k))
            v_bf16 = F.pad(v_bf16, (0, 0, 0, pad_k))

        bsr = _SharedTier1KernelWorkspaces.get_bsr_wrapper(device)
        u_out = torch.empty((bsz, h_q, q_len, dim), dtype=torch.bfloat16, device=device)
        lse_out = (
            torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)
            if need_lse
            else None
        )

        if q_offset == 0 and s_q_pad == s_k_pad and pad_k == 0:
            # Square top-left causal fastpath: single BSR call per KV group!
            q_blk = torch.arange(nb, device=device).view(nb, 1)
            k_blk = torch.arange(nb, device=device).view(1, nb)
            for b in range(bsz):
                for g in range(h_kv):
                    m_bg = blk_mask_2kv[b, g] & (k_blk <= q_blk)
                    counts = m_bg.sum(dim=-1, dtype=torch.int32)
                    indptr = torch.zeros((nb + 1,), dtype=torch.int32, device=device)
                    indptr[1:] = torch.cumsum(counts, dim=0)
                    _, cols = torch.nonzero(m_bg, as_tuple=True)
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
                        causal=True,
                        pos_encoding_mode="NONE",
                        sm_scale=self.config.sm_scale,
                        q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16,
                        o_data_type=torch.bfloat16,
                    )
                    qg = q_bf16[b, g * grp : (g + 1) * grp].transpose(0, 1).contiguous()
                    kg = k_bf16[b, g : g + 1].transpose(0, 1).contiguous()
                    vg = v_bf16[b, g : g + 1].transpose(0, 1).contiguous()
                    if need_lse:
                        out_g, lse_g_b2 = bsr.run(qg, kg, vg, return_lse=True)
                        u_out[b, g * grp : (g + 1) * grp] = out_g[:q_len].transpose(0, 1)
                        lse_hs = (
                            lse_g_b2[:q_len].transpose(0, 1)
                            if lse_g_b2.shape[0] == s_q_pad
                            else lse_g_b2[:, :q_len]
                        )
                        assert lse_out is not None
                        lse_out[b, g * grp : (g + 1) * grp] = lse_hs.float() * _LN2
                    else:
                        out_g = bsr.run(qg, kg, vg, return_lse=False)
                        assert isinstance(out_g, torch.Tensor)
                        u_out[b, g * grp : (g + 1) * grp] = out_g[:q_len].transpose(0, 1)
            return u_out.to(q_tilde_bhsd.dtype), lse_out

        # General rectangular chunked prefill (`q_offset >= 0`, including partial final tail block `pad_k > 0`):
        # Split into strictly-past full 64x64 key blocks (`kb < qb_glob` & `kb < k_len // 64`) via
        # `causal=False` BSR + exact batched diagonal/partial-tail causal 64x64 merge!
        num_full_k_blks = k_len // blk
        qb_glob_vec = torch.arange(qb_start, qb_start + mb, device=device).view(mb, 1)
        kb_glob_vec = torch.arange(nb, device=device).view(1, nb)
        full_off_mask_2d = (kb_glob_vec < qb_glob_vec) & (kb_glob_vec < num_full_k_blks)

        intra_i = torch.arange(blk, device=device).view(1, 1, blk, 1)
        intra_j = torch.arange(blk, device=device).view(1, 1, 1, blk)

        for b in range(bsz):
            for g in range(h_kv):
                off_m = blk_mask_2kv[b, g] & full_off_mask_2d  # [MB, NB]
                qg = q_bf16[b, g * grp : (g + 1) * grp].transpose(0, 1).contiguous()  # [s_q_pad, 16, 128]
                kg = k_bf16[b, g : g + 1].transpose(0, 1).contiguous()  # [s_k_pad, 1, 128]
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
                    out_off = out_off_raw.float()  # [s_q_pad, 16, 128]
                    lse_off = (
                        lse_off_b2.float()
                        if lse_off_b2.shape[0] == s_q_pad
                        else lse_off_b2.T.float()
                    ) * _LN2  # [s_q_pad, 16]
                    row_has_off = (
                        counts.repeat_interleave(blk).unsqueeze(1) > 0
                    )  # [s_q_pad, 1]
                    lse_off = torch.where(
                        row_has_off, lse_off, torch.full_like(lse_off, float("-inf"))
                    )
                    out_off = torch.where(
                        row_has_off.unsqueeze(-1), out_off, torch.zeros_like(out_off)
                    )
                else:
                    out_off = torch.zeros((s_q_pad, grp, dim), dtype=torch.float32, device=device)
                    lse_off = torch.full((s_q_pad, grp), float("-inf"), dtype=torch.float32, device=device)

                # Batched causal diagonal `64x64` blocks (`kb == qb_glob` for each `r in 0..MB-1`):
                diag_kb = torch.arange(qb_start, qb_start + mb, device=device, dtype=torch.long)
                q_blks = qg.view(mb, blk, grp, dim).permute(0, 2, 1, 3).float()  # [MB, 16, 64, 128]
                k_all_blks = kg[:, 0, :].view(nb, blk, dim).float()
                v_all_blks = vg[:, 0, :].view(nb, blk, dim).float()
                k_diag = k_all_blks[diag_kb].unsqueeze(1)  # [MB, 1, 64, 128]
                v_diag = v_all_blks[diag_kb].unsqueeze(1)  # [MB, 1, 64, 128]

                diag_logits = (
                    torch.matmul(q_blks, k_diag.transpose(-1, -2)) * self.config.sm_scale
                )  # [MB, 16, 64, 64]
                k_glob_diag = diag_kb.view(mb, 1, 1, 1) * blk + intra_j
                diag_sel = blk_mask_2kv[b, g, torch.arange(mb, device=device), diag_kb].view(
                    mb, 1, 1, 1
                )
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
                )  # [MB, 16, 64]
                probs_diag = torch.softmax(safe_diag_logits, dim=-1) * diag_has_any.float()
                out_diag_blk = torch.matmul(probs_diag, v_diag)  # [MB, 16, 64, 128]

                lse_diag = lse_diag_blk.permute(0, 2, 1).reshape(s_q_pad, grp)
                out_diag = out_diag_blk.permute(0, 2, 1, 3).reshape(s_q_pad, grp, dim)

                lse_tot = torch.logaddexp(lse_off, lse_diag)
                safe_tot = torch.where(torch.isfinite(lse_tot), lse_tot, torch.zeros_like(lse_tot))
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
                merged = (w_off * out_off + w_diag * out_diag)[:q_len]  # [q_len, 16, 128]
                u_out[b, g * grp : (g + 1) * grp] = merged.transpose(0, 1).to(torch.bfloat16)
                if lse_out is not None:
                    lse_out[b, g * grp : (g + 1) * grp] = lse_tot[:q_len].transpose(0, 1)

        return u_out.to(q_tilde_bhsd.dtype), lse_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Tier1ForwardResult | None]:
        if position_embeddings is not None:
            raise ValueError(
                f"Global NoPE layer {self.layer_idx} must receive position_embeddings=None."
            )
        del attention_mask

        bsz, q_len, _ = hidden_states.shape
        device = hidden_states.device
        h_kv = self.config.num_kv_heads
        blk = self.config.block_size

        q_tilde, k_tilde, v, gate_bhsd, gate_flat = self.project_qkv_and_gate(
            hidden_states
        )

        b_cap = kwargs.get("budget_cap", None)
        b_rat = kwargs.get("budget_ratio", None)
        if b_cap is None and b_rat is None:
            b_cap = self.config.budget_cap
            b_rat = self.config.budget_ratio
        return_result = bool(kwargs.get("return_tier1_result", False))
        use_calibrated = bool(self.config.calibrated and self.config.method_mode == "quest_xattention")
        w_q = self.q_head_weights if use_calibrated else None

        paged_kv: HierarchicalPagedKVCache | None = None
        paged_only = bool(
            past_key_values is not None
            and hasattr(past_key_values, "update")
            and getattr(past_key_values, "_paged_global_only", False)
        )
        q_offset_override: int | None = None
        k_len_override: int | None = None

        if paged_only:
            paged_kv, q_offset_override, k_len_override = (
                self._sync_paged_only_dynamic_cache(
                    past_key_values=past_key_values,
                    k_new_bhsd=k_tilde,
                    v_new_bhsd=v,
                )
            )
            k_full, v_full = None, None
        elif past_key_values is not None and hasattr(past_key_values, "update"):
            k_full, v_full = past_key_values.update(k_tilde, v, self.layer_idx)
            paged_kv = self._sync_dynamic_cache_to_paged_kv(
                past_key_values=past_key_values,
                k_new_bhsd=k_tilde,
                v_new_bhsd=v,
                k_full_bhsd=k_full,
                v_full_bhsd=v_full,
            )
        elif isinstance(past_key_values, HierarchicalPagedKVCache):
            paged_kv = past_key_values
            prev_len = paged_kv.get_seq_length(0)
            self._append_loki_pca_keys(paged_kv, k_tilde, prev_len=prev_len)
            paged_kv.append(k_tilde, v, kv_input_layout="BHSD")
            k_full, v_full = k_tilde, v
        else:
            k_full, v_full = k_tilde, v

        # ====================================================================
        # Branch 1: Single-Token Paged Decode (`q_len == 1` with `paged_kv`)
        # ====================================================================
        if q_len == 1 and paged_kv is not None and paged_kv.get_seq_length(0) > 0:
            k_len = paged_kv.get_seq_length(0)
            plan = compute_tier1_budget_plan(
                seq_len=k_len,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                fractional_min_budget=self.config.fractional_min_budget,
                fractional_hard_cap=self.config.fractional_hard_cap,
                stride_16k=self.config.xattention_stride_16k,
                stride_sub16k=self.config.xattention_stride_sub16k,
            )
            q_step = q_tilde.squeeze(2)  # [B, 32, 128]
            g_step = gate_bhsd.squeeze(2)  # [B, 32, 128]

            if plan.is_dense_passthrough:
                dec_res = paged_kv.decode_dense(q_step, return_lse=return_result)
                u_step = dec_res.output
                act_tok = paged_kv.seq_lens.unsqueeze(1).expand(bsz, h_kv).contiguous()
                n_rem = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
                keep_scale = None
                lse_slc = dec_res.lse
            else:
                if self.config.method_mode == "loki":
                    page_scores = self._score_pages_loki(
                        paged_kv=paged_kv,
                        q_tilde_bhd=q_step,
                        gate_bhd=g_step,
                        sink_pages=plan.sink_pages16,
                        recent_pages=plan.local_pages16,
                    )
                elif (
                    paged_kv.batch_size == 1
                    and paged_kv.metadata_dtype == torch.bfloat16
                ):
                    page_scores = score_pages_quest_fast_b1_bf16(
                        paged_kv=paged_kv,
                        query_bhd=q_step,
                        gate_bhd=g_step,
                        q_head_weights=w_q,
                        sink_pages=plan.sink_pages16,
                        recent_pages=plan.local_pages16,
                    )
                else:
                    page_scores = None

                dec_res = paged_kv.decode_sparse(
                    query=q_step,
                    top_k_pages=plan.total_active_pages16,
                    page_scores=page_scores,
                    gate=g_step,
                    q_head_weights=w_q,
                    sink_pages=plan.sink_pages16,
                    recent_pages=plan.local_pages16,
                    pin_anchors=True,
                    return_lse=use_calibrated or return_result,
                )
                assert dec_res.sparse_seq_lens_2b is not None
                act_tok = dec_res.sparse_seq_lens_2b.view(bsz, h_kv)
                n_rem = (paged_kv.seq_lens.unsqueeze(1) - act_tok).clamp_min(0)
                lse_slc = dec_res.lse

                if use_calibrated:
                    assert lse_slc is not None
                    u_step, keep_scale = apply_remainder_offset_scaling(
                        u_slc=dec_res.output,
                        lse_slc=lse_slc,
                        n_rem=n_rem,
                        delta_lh=self.remainder_offsets,
                        scale_with_log_n_rem=self.config.remainder_scale_with_log_n_rem,
                    )
                else:
                    u_step = dec_res.output
                    keep_scale = None

            u_flat = u_step.to(hidden_states.dtype).reshape(bsz, 1, -1)
            res = Tier1ForwardResult(
                u_out=u_step.to(hidden_states.dtype),
                budget_plan=plan,
                active_tokens_per_kv=act_tok,
                n_rem_per_kv=n_rem,
                keep_scale=keep_scale,
                lse_slc=lse_slc,
            )
            self.last_result = res
            attn_out = self.base_attn.o_proj(u_flat * gate_flat)
            return attn_out, (res if return_result else None)

        # ====================================================================
        # Branch 2: Full-Sequence or Chunked KV-Cached Prefill (`XAttention` / `Loki`)
        # ====================================================================
        if k_full is None or v_full is None:
            assert paged_kv is not None
            k_log, v_log = paged_kv.dequantize_logical_kv(0)
            k_full = k_log.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_full = v_log.permute(1, 0, 2).unsqueeze(0).contiguous()
        k_len = k_full.shape[2] if k_len_override is None else int(k_len_override)
        q_offset = (
            (k_len - q_len) if q_offset_override is None else int(q_offset_override)
        )
        plan = compute_tier1_budget_plan(
            seq_len=k_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            stride_16k=self.config.xattention_stride_16k,
            stride_sub16k=self.config.xattention_stride_sub16k,
        )
        backend: Tier1PrefillBackend = kwargs.get(
            "prefill_backend", self.config.prefill_backend
        )

        # Exact dense FlashAttention-2 passthrough whenever B_eff >= k_len for the entire chunk:
        min_prefix_in_chunk = q_offset + 1
        min_plan = compute_tier1_budget_plan(
            seq_len=min_prefix_in_chunk,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
            stride_16k=self.config.xattention_stride_16k,
            stride_sub16k=self.config.xattention_stride_sub16k,
        )
        if (
            plan.is_dense_passthrough
            and min_plan.is_dense_passthrough
            and backend != "flex"
            and backend != "reference"
        ):
            u_bshd = flash_attn_func(
                q_tilde.transpose(1, 2).to(torch.bfloat16),
                k_full.transpose(1, 2).to(torch.bfloat16),
                v_full.transpose(1, 2).to(torch.bfloat16),
                causal=True,
                softmax_scale=self.config.sm_scale,
            )
            u_bhsd = u_bshd.transpose(1, 2).to(hidden_states.dtype)
            act_tok = torch.full((bsz, h_kv), k_len, dtype=torch.int32, device=device)
            n_rem = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
            res = Tier1ForwardResult(
                u_out=u_bhsd,
                budget_plan=plan,
                active_tokens_per_kv=act_tok,
                n_rem_per_kv=n_rem,
            )
            self.last_result = res
            u_flat = u_bshd.reshape(bsz, q_len, -1).contiguous()
            attn_out = self.base_attn.o_proj(u_flat * gate_flat)
            return attn_out, (res if return_result else None)

        # Sparse block-64 scoring (`XAttention` strided antidiagonal or `Loki` d=32 PCA):
        if self.config.method_mode == "loki":
            assert self.loki_pca_basis is not None
            group_scores, qb_start, _ = score_loki_prefill_blocks(
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_full,
                pca_basis_2dr=self.loki_pca_basis,
                gate_bhsd=gate_bhsd,
                q_offset=q_offset,
                block_size=blk,
                stride=plan.xattention_stride,
                mb_chunk=self.config.xattention_mb_chunk,
            )
        else:
            group_scores, qb_start, _ = score_xattention_blocks(
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_full,
                gate_bhsd=gate_bhsd,
                q_head_weights=w_q,
                q_offset=q_offset,
                block_size=blk,
                stride=plan.xattention_stride,
                mb_chunk=self.config.xattention_mb_chunk,
            )

        blk_mask_2kv = build_tier1_prefill_block_mask(
            group_scores=group_scores,
            qb_start=qb_start,
            k_len=k_len,
            config=self.config,
            budget_cap=b_cap,
            budget_ratio=b_rat,
        )
        u_slc, lse_slc = self._execute_sparse_prefill_chunk(
            q_tilde_bhsd=q_tilde,
            k_full_bhsd=k_full,
            v_full_bhsd=v_full,
            blk_mask_2kv=blk_mask_2kv,
            qb_start=qb_start,
            q_offset=q_offset,
            backend=backend,
            need_lse=use_calibrated or return_result,
        )

        # Compute exact per-token unselected causal token count `n_rem` [B, 2, q_len]:
        nb = blk_mask_2kv.shape[-1]
        kb_starts = torch.arange(nb, device=device, dtype=torch.int32) * blk
        kb_valid_lens = (k_len - kb_starts).clamp(min=0, max=blk)  # [NB]

        t_glob = torch.arange(q_offset, q_offset + q_len, device=device, dtype=torch.int32)
        qb_of_t = (t_glob // blk) - qb_start  # [q_len]
        diag_kb_of_t = t_glob // blk  # [q_len]
        diag_causal_len_t = (t_glob - diag_kb_of_t * blk + 1).clamp_min(0)  # [q_len]

        # Selected tokens in strictly-prior blocks (`kb < diag_kb`) + selected tokens in `diag_kb`:
        kb_grid = torch.arange(nb, device=device, dtype=torch.int32).view(1, nb)
        qb_glob_rows = (
            torch.arange(qb_start, qb_start + blk_mask_2kv.shape[2], device=device, dtype=torch.int32)
        ).view(-1, 1)
        prior_sel_tok_per_row = (
            (blk_mask_2kv & (kb_grid < qb_glob_rows).view(1, 1, -1, nb)).to(torch.int32)
            * kb_valid_lens.view(1, 1, 1, nb)
        ).sum(dim=-1)  # [B, 2, MB]

        diag_is_sel_per_row = blk_mask_2kv.gather(
            -1,
            qb_glob_rows.clamp(0, nb - 1).view(1, 1, -1, 1).expand(bsz, h_kv, -1, 1).long(),
        ).squeeze(-1)  # [B, 2, MB]

        sel_tok_t = prior_sel_tok_per_row[:, :, qb_of_t.long()] + (
            diag_is_sel_per_row[:, :, qb_of_t.long()].to(torch.int32)
            * diag_causal_len_t.view(1, 1, q_len)
        )  # [B, 2, q_len]
        n_rem_t = ((t_glob + 1).view(1, 1, q_len) - sel_tok_t).clamp_min(0)

        if use_calibrated:
            assert lse_slc is not None
            u_out, keep_scale = apply_remainder_offset_scaling(
                u_slc=u_slc,
                lse_slc=lse_slc,
                n_rem=n_rem_t,
                delta_lh=self.remainder_offsets,
                scale_with_log_n_rem=self.config.remainder_scale_with_log_n_rem,
            )
        else:
            u_out = u_slc
            keep_scale = None

        res = Tier1ForwardResult(
            u_out=u_out.to(hidden_states.dtype),
            budget_plan=plan,
            active_tokens_per_kv=sel_tok_t[:, :, -1],
            n_rem_per_kv=n_rem_t[:, :, -1],
            keep_scale=keep_scale,
            lse_slc=lse_slc,
        )
        self.last_result = res
        u_flat = u_out.to(hidden_states.dtype).transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        attn_out = self.base_attn.o_proj(u_flat * gate_flat)
        return attn_out, (res if return_result else None)


def make_tier1_adapter_factory(
    config: Tier1BaselineConfig | None = None,
    calibrated_params: CalibratedQHeadParameters | None = None,
    loki_pca_by_layer: Mapping[int, torch.Tensor] | None = None,
) -> Callable[[int, nn.Module], Tier1QuestXAttentionGlobalAttention]:
    """Build an ``adapter_factory`` consumable by ``MuseGlimmerNVFP4CausalLM.replace_global_nope_attention``."""
    base_cfg = Tier1BaselineConfig() if config is None else config
    if calibrated_params is not None and (
        base_cfg.remainder_scale_with_log_n_rem
        != calibrated_params.remainder_scale_with_log_n_rem
    ):
        base_cfg = Tier1BaselineConfig(
            **{
                **base_cfg.__dict__,
                "remainder_scale_with_log_n_rem": calibrated_params.remainder_scale_with_log_n_rem,
            }
        )

    def _factory(
        layer_idx: int, orig_self_attn: nn.Module
    ) -> Tier1QuestXAttentionGlobalAttention:
        w_l = (
            calibrated_params.w_by_layer[int(layer_idx)]
            if calibrated_params is not None
            else None
        )
        d_l = (
            calibrated_params.delta_by_layer[int(layer_idx)]
            if calibrated_params is not None
            else None
        )
        pca_l = (
            loki_pca_by_layer[int(layer_idx)]
            if loki_pca_by_layer is not None and int(layer_idx) in loki_pca_by_layer
            else None
        )
        return Tier1QuestXAttentionGlobalAttention(
            base_attn=orig_self_attn,
            layer_idx=layer_idx,
            config=base_cfg,
            q_head_weights=w_l,
            remainder_offsets=d_l,
            loki_pca_basis=pca_l,
        )

    return _factory
