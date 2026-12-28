"""Optional Adaptive Background Summary (`cmp`) branch & Online-LSE fusion for `NoPE-Indexer`.

Provides the clean building blocks used by ``muse_sparse.attention.nope_indexer`` when
``MUSE_SPARSE_BACKGROUND_SUMMARY=1`` (optional coarse-summary tail fusion):
  * ``BackgroundSummaryBranch`` (`HNSARCoarseCompressionBranch` alias for checkpoint compatibility):
    base 64-token intra-block compression + parameter-free dyadic ``2^m`` pyramid pooling.
  * ``OnlineLSEBranchFusion`` (`HNSARBranchFusion` alias): disjoint zero-double-counting
    ``Online-LSE`` merge with ``n_rem`` masking and horizon-remainder ``scale_rem`` stabilization.
  * ``build_flex_block_mask_from_2kv`` & ``_get_compiled_flex_attention``: optional FlexAttention
    block-mask helper.
  * ``_SharedKernelWorkspaces`` (`_SharedHNSARKernelWorkspaces` alias): shared FlashInfer scratch
    buffers reused across the 13 Global NoPE layers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Literal

from ..runtime.env import ensure_runtime_path

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint as _torch_ckpt

try:
    import flashinfer
except ImportError:  # pragma: no cover - CPU-only environments
    flashinfer = None  # type: ignore[assignment]

FusionMode = Literal["online_lse", "nsa_sigmoid"]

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
    """Build a ``FlexAttention`` ``BlockMask`` directly from a ``[B, 2, MB, NB]`` bool mask."""
    if blk_mask_2kv.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, H_kv, MB, NB] block mask, got {tuple(blk_mask_2kv.shape)}"
        )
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


class BackgroundSummaryBranch(nn.Module):
    """Coarse 64-token Background Summary compression + parameter-free dyadic ``2^m`` pyramid.

    Preserves exact parameter tensor names (`e_intra_k`, `e_intra_v`, `w_dma`, `w_cmp_k1`,
    `w_cmp_k2`, `w_cmp_v1`, `w_cmp_v2`) so the bundled ``weights/nope_indexer_fp8.safetensors``
    checkpoint loads bit-for-bit identically.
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
        """Compress ``[B, 2, S, 128]`` into base 64-token summaries ``(k_cmp64, v_cmp64, valid_counts64)``."""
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

        k_blk = kf.view(bsz, h_kv, n_blk64, blk, dim)
        v_blk = vf.view(bsz, h_kv, n_blk64, blk, dim)

        tok_idx = torch.arange(n_blk64 * blk, device=k_tilde_bhsd.device).view(
            1, 1, n_blk64, blk
        )
        valid_slot = tok_idx < seq_len
        valid_counts64 = (
            valid_slot.sum(dim=-1).squeeze(0).squeeze(0).to(torch.int32)
        )

        dma_logits = torch.einsum("gd,bgnid->bgni", self.w_dma.float(), v_blk)
        dma_logits = dma_logits.masked_fill(~valid_slot, float("-inf"))
        pi = torch.softmax(dma_logits, dim=-1).unsqueeze(-1)

        ek = self.e_intra_k.float().unsqueeze(0).unsqueeze(2)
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

        k_cmp64 = (pi * (k_blk + k_res)).sum(dim=3)
        v_cmp64 = (pi * (v_blk + v_res)).sum(dim=3)
        return k_cmp64, v_cmp64, valid_counts64

    @staticmethod
    def pool_dyadic_pyramid(
        k_cmp64: torch.Tensor,
        v_cmp64: torch.Tensor,
        dyadic_level_m: int,
        valid_counts64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ``m`` stages of parameter-free dyadic ``2^m`` pooling (`B_cmp = 64 * 2^m`)."""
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
class BranchFusionResult:
    """Outputs and diagnostics from ``OnlineLSEBranchFusion``."""

    u_fused: torch.Tensor
    u_cmp: torch.Tensor
    lse_cmp: torch.Tensor
    lambda_cmp: torch.Tensor
    lambda_slc: torch.Tensor


class OnlineLSEBranchFusion(nn.Module):
    """Zero-double-counting Background Summary attention + Pre-``gate_proj`` Online-LSE fusion."""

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
    ) -> BranchFusionResult:
        """Fuse decode selected pages (`[B, 32, 128]`) and Background Summaries (`[B, 2, N_cmp, 128]`)."""
        target_dtype = u_slc_bhd.dtype if out_dtype is None else out_dtype
        bsz = q_tilde_bhd.shape[0]
        n_cmp = k_cmp_bgnd.shape[2]

        qf = q_tilde_bhd.float()
        gf = gate_bhd.float()
        uf_slc = u_slc_bhd.float()
        lf_slc = lse_slc_bh.float()

        q_grp = qf.view(bsz, self.num_kv_heads, self.gqa_group_size, self.head_dim)
        raw_dots = (
            torch.einsum("bghd,bgnd->bghn", q_grp, k_cmp_bgnd.float()) * self.sm_scale
        )

        if self.fusion_mode == "online_lse":
            alpha = self.alpha_cmp.float().view(
                1, self.num_kv_heads, self.gqa_group_size, 1
            )
            scaled_dots = alpha * raw_dots
        else:
            scaled_dots = raw_dots

        valid_rem = n_rem_bgn > 0
        log_n_rem = torch.where(
            valid_rem,
            torch.log(n_rem_bgn.float().clamp_min(1.0)),
            torch.zeros_like(n_rem_bgn, dtype=torch.float32),
        ).unsqueeze(2)

        valid_rem_h = valid_rem.unsqueeze(2).expand(
            bsz, self.num_kv_heads, self.gqa_group_size, n_cmp
        )
        row_has_rem_g = valid_rem.any(dim=-1)
        row_has_rem_h = row_has_rem_g.repeat_interleave(
            self.gqa_group_size, dim=1
        )

        s_cmp = torch.where(
            valid_rem_h,
            scaled_dots + log_n_rem,
            torch.full_like(scaled_dots, float("-inf")),
        )
        safe_s_cmp = torch.where(
            row_has_rem_g.view(bsz, self.num_kv_heads, 1, 1),
            s_cmp,
            torch.zeros_like(s_cmp),
        )
        lse_cmp_raw = torch.logsumexp(safe_s_cmp, dim=-1).reshape(
            bsz, self.num_qo_heads
        )
        probs_cmp = torch.softmax(safe_s_cmp, dim=-1)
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

        qg_cat = torch.cat([qf, gf], dim=-1)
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
        return BranchFusionResult(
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
    ) -> BranchFusionResult:
        """Streamed prefill Background Summary attention + zero-double-counting fusion."""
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

        return BranchFusionResult(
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


class _SharedKernelWorkspaces:
    """Process-local shared FlashInfer scratch buffers so 13 Global layers share 1 workspace."""

    _decode_ws_by_dev: dict[torch.device, torch.Tensor] = {}
    _bsr_by_dev: dict[torch.device, tuple[torch.Tensor, Any]] = {}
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
    ) -> Any:
        if flashinfer is None:
            raise RuntimeError("flashinfer is required for BlockSparseAttentionWrapper.")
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


# Compatibility aliases used internally by NoPE-Indexer checkpoint schemas:
HNSARCoarseCompressionBranch = BackgroundSummaryBranch
HNSARBranchFusion = OnlineLSEBranchFusion
HNSARFusionResult = BranchFusionResult
_SharedHNSARKernelWorkspaces = _SharedKernelWorkspaces

# Experimental Background Summary v2 opt-in re-exports (100% additive; all v1 APIs unchanged):
from .experimental_bg_summary_v2 import (  # noqa: E402, F401
    AdditiveBGBudgetPlan,
    BlockSummaryV2Cache,
    DEFAULT_BG_BUDGET_RATIO,
    ExperimentalBackgroundSummaryV2,
    ExperimentalBGv2Config,
    ExperimentalBGv2Result,
    GateMode,
    build_block64_mean_and_energy,
    compute_additive_bg_budget_plan,
    compute_concentration_hard_gate,
    compute_decode_n_rem_from_selected_pages,
    compute_exact_selected_branch_stats,
    compute_prefill_n_rem_from_tile_mask,
    pool_dyadic_pyramid_with_energy,
)
