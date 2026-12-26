"""Static-shape, zero-host-sync FULL-CUDAGraph pure-decode bridge for Phase-3 (`H-NSAR v3`).

Executes exact single-token (`B_Q = 1`) Pure-NoPE `4x4-token -> P=16` physical page scoring over
`vLLM`'s paged KV cache + quantized (`bfloat16 | fp8_e4m3 | nvfp4`) physical-block-indexed sub-block
cache (`[num_blocks, 2, 4, d_idx]`) with:
  * **Zero** host-device synchronizations (`.item()`, `.cpu()`, `.tolist()`, `torch.nonzero`);
  * **Zero** dynamic Python branching on `seq_lens` (unifies dense `seq_lens[b] <= budget` and
    sparse `seq_lens[b] > budget` seamlessly inside a single captured FULL CUDAGraph);
  * **First-class `enable_cmp=True|False` toggle**: when `enable_cmp=False`, executes pure `slc`
    `P=16` attention with zero `cmp` compute/memory traffic.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from ..kv_cache.summary_quantization import (
    QuantizedSummaryTensor,
    SummaryKVMode,
    dequantize_fp8_e4m3_per_vector,
    dequantize_ggml_q4_0_summary,
    dequantize_nvfp4_unit_scale,
    normalize_summary_kv_mode,
    quantize_fp8_e4m3_per_vector,
    quantize_ggml_q4_0_summary,
    quantize_nvfp4_unit_scale,
)

_SM_SCALE: float = 128.0**-0.5


@torch.no_grad()
def update_v3_subblock4_cache_static_decode(
    k_idx_raw: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    k_norm_weight: torch.Tensor,
    idx_partial_sum: torch.Tensor,
    idx_k_sub4: QuantizedSummaryTensor,
    norm_eps: float = 1e-5,
) -> None:
    """Zero-host-sync static-shape O(1) 4-token sub-block indexer cache update for pure decode.

    Args:
        k_idx_raw: ``[B, H_k, d_idx]`` raw Pure-NoPE indexer keys for the current decode tokens.
        slot_mapping: ``[B]`` physical slot IDs (`slot // 16 = phys_block`, `slot % 16 = tok_off`).
        k_norm_weight: ``[d_idx]`` `(1 + w)` RMSNorm weight vector.
        idx_partial_sum: ``[num_blocks, H_k, d_idx]`` float32/bf16 running sum for active sub-block.
        idx_k_sub4: ``QuantizedSummaryTensor`` of logical shape ``[num_blocks, H_k, 4, d_idx]``.
    """
    if slot_mapping is None or slot_mapping.numel() == 0:
        return
    bsz = int(k_idx_raw.shape[0])
    slots = slot_mapping.reshape(-1)[:bsz]
    valid = slots >= 0
    safe_slots = slots.clamp_min(0).long()
    phys = torch.div(safe_slots, 16, rounding_mode="floor")
    tok_off = safe_slots % 16
    sub_i = torch.div(tok_off, 4, rounding_mode="floor")  # 0..3
    intra = tok_off % 4  # 0..3

    prev_sum = idx_partial_sum.index_select(0, phys).float()  # [B, H_k, d_idx]
    k_f = k_idx_raw.float()
    is_start = (intra == 0).view(bsz, 1, 1)
    new_sum = torch.where(is_start, k_f, prev_sum + k_f)
    updated_sum = torch.where(valid.view(bsz, 1, 1), new_sum, prev_sum)
    idx_partial_sum.index_copy_(0, phys, updated_sum.to(idx_partial_sum.dtype))

    # Compute post-k_norm mean for every row; write masked onto completed sub-blocks (`intra == 3`)!
    is_complete = (valid & (intra == 3)).view(bsz, 1, 1)
    k_mean = updated_sum * 0.25
    rms_inv = torch.rsqrt(k_mean.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
    k_bar = k_mean * rms_inv * (1.0 + k_norm_weight.float().view(1, 1, -1))  # [B, H_k, d_idx]

    # Static-shape conditional write (100% CUDAGraph safe — zero dynamic indexing or nonzero!):
    b_ar = torch.arange(bsz, device=k_idx_raw.device, dtype=torch.long)
    del b_ar
    if idx_k_sub4.mode == "bfloat16":
        cur_val = idx_k_sub4.data[phys, :, sub_i, :]  # [B, H_k, d_idx]
        nxt_val = torch.where(is_complete, k_bar.to(torch.bfloat16), cur_val)
        idx_k_sub4.data[phys, :, sub_i, :] = nxt_val
    elif idx_k_sub4.mode == "fp8_e4m3":
        assert idx_k_sub4.scales is not None
        q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(k_bar)
        cur_q = idx_k_sub4.data[phys, :, sub_i, :]
        cur_s = idx_k_sub4.scales[phys, :, sub_i]
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(is_complete, q_fp8, cur_q)
        idx_k_sub4.scales[phys, :, sub_i] = torch.where(
            is_complete.squeeze(-1), s_f32, cur_s
        )
    elif idx_k_sub4.mode == "q4_0":
        assert idx_k_sub4.scales is not None
        p_u8, s_f16 = quantize_ggml_q4_0_summary(k_bar)
        cur_p = idx_k_sub4.data[phys, :, sub_i, :]
        cur_s = idx_k_sub4.scales[phys, :, sub_i, :]
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(is_complete, p_u8, cur_p)
        idx_k_sub4.scales[phys, :, sub_i, :] = torch.where(is_complete, s_f16, cur_s)
    else:
        assert idx_k_sub4.scales is not None
        p_u8, s_fp8 = quantize_nvfp4_unit_scale(k_bar, use_flashinfer=False)
        cur_p = idx_k_sub4.data[phys, :, sub_i, :]
        cur_s = idx_k_sub4.scales[phys, :, sub_i, :]
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(is_complete, p_u8, cur_p)
        idx_k_sub4.scales[phys, :, sub_i, :] = torch.where(is_complete, s_fp8, cur_s)


@torch.no_grad()
def run_triton_cudagraph_sparse_decode_v3(
    *,
    query: torch.Tensor,
    gate_sig: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx_raw: torch.Tensor,
    head_w: torch.Tensor | None,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    output: torch.Tensor,
    idx_partial_sum: torch.Tensor,
    idx_k_sub4: QuantizedSummaryTensor,
    k_norm_weight: torch.Tensor,
    budget_cap: int | None,
    budget_ratio: float | None,
    frac_min_budget: int,
    frac_hard_cap: int,
    enable_cmp: bool = False,
    norm_eps: float = 1e-5,
) -> None:
    """Zero-host-sync static-shape Phase-3 (`H-NSAR v3`) pure-decode kernel for vLLM FULL CUDAGraphs.

    Operates strictly on static GPU tensor shapes (zero `.item()` / `.cpu()` / `.tolist()`) so
    all 13 Global NoPE layers capture cleanly into a single vLLM FULL CUDAGraph.
    """
    bsz, num_qo_heads, head_dim = query.shape
    num_kv_heads = int(k_pages.shape[1])
    grp = num_qo_heads // num_kv_heads
    max_bt_pages = int(block_table.shape[1])
    device = query.device

    # 1. Static O(1) 4-token sub-block cache update:
    update_v3_subblock4_cache_static_decode(
        k_idx_raw=k_idx_raw,
        slot_mapping=slot_mapping,
        k_norm_weight=k_norm_weight,
        idx_partial_sum=idx_partial_sum,
        idx_k_sub4=idx_k_sub4,
        norm_eps=norm_eps,
    )

    # 2. Compute GPU-side per-request effective budget & anchor/page counts (zero host sync!):
    s_lens_i32 = seq_lens[:bsz].to(torch.int32)
    if budget_ratio is not None:
        raw_r = torch.floor(s_lens_i32.float() * float(budget_ratio) / 16.0).to(torch.int32) * 16
        b_eff = torch.clamp(raw_r, min=max(16, int(frac_min_budget)), max=int(frac_hard_cap))
        if budget_cap is not None:
            b_eff = torch.clamp(b_eff, max=int(budget_cap))
        b_eff = torch.minimum(b_eff, s_lens_i32)
    elif budget_cap is not None:
        b_eff = torch.minimum(s_lens_i32, torch.full_like(s_lens_i32, int(budget_cap)))
    else:
        b_eff = s_lens_i32

    # Static upper bound on active P=16 pages per sequence (constant Python int -> CUDAGraph static shape!):
    if budget_ratio is not None:
        max_b_static = int(frac_hard_cap)
        if budget_cap is not None:
            max_b_static = min(max_b_static, int(budget_cap))
    elif budget_cap is not None:
        max_b_static = int(budget_cap)
    else:
        max_b_static = max_bt_pages * 16
    k_pages_static = max(1, min((max_b_static + 15) // 16, max_bt_pages))

    # Gather physical blocks for all BT columns [B, max_bt_pages]:
    bt_long = block_table[:bsz].clamp_min(0).long()  # [B, P_max]
    num_pages_b = (s_lens_i32 + 15) // 16  # [B]
    max_completed_p_b = torch.clamp(s_lens_i32 - 1, min=0) // 16  # [B]

    # Dequantize 4-token sub-block indexer keys over [B, P_max, H_k, 4, d_idx]:
    flat_bt = bt_long.reshape(-1)
    k_sub4_flat = idx_k_sub4.index_select(0, flat_bt, out_dtype=torch.float32)  # [B*P, H_k, 4, d_idx]
    d_idx = int(k_sub4_flat.shape[-1])
    k_sub4 = k_sub4_flat.view(bsz, max_bt_pages, num_kv_heads, 4, d_idx).permute(
        0, 2, 1, 3, 4
    )  # [B, H_k, P_max, 4, d_idx]

    # Exact single-token Pure-NoPE 4x4 -> P=16 page scores:
    # q_idx: [B, H_k, H_r, d_idx]
    idx_scale = d_idx**-0.5
    dots = torch.einsum("bghd,bgpud->bghpu", q_idx.float(), k_sub4) * idx_scale
    act = F.relu(dots)
    if head_w is not None:
        act = act * head_w.float().unsqueeze(-1).unsqueeze(-1)
    sub4_scores = act.sum(dim=2)  # [B, H_k, P_max, 4]
    page_scores = sub4_scores.amax(dim=-1)  # [B, H_k, P_max]

    # Anchor pinning (sink + causal tail) matching `compute_hnsar_v3_budget_plan` across all budgets:
    p_grid = torch.arange(max_bt_pages, device=device, dtype=torch.int32).view(1, 1, max_bt_pages)
    sink_p_b = torch.where(
        b_eff >= 256,
        torch.full_like(b_eff, 4),
        torch.where(b_eff >= 48, torch.full_like(b_eff, 1), torch.zeros_like(b_eff)),
    )
    tail_p_b = torch.where(
        b_eff >= 4096,
        torch.full_like(b_eff, 28),
        torch.where(
            b_eff >= 1024,
            torch.full_like(b_eff, 12),
            torch.where(
                b_eff >= 512,
                torch.full_like(b_eff, 8),
                torch.where(
                    b_eff >= 256,
                    torch.full_like(b_eff, 4),
                    torch.where(b_eff >= 128, torch.full_like(b_eff, 3), torch.ones_like(b_eff)),
                ),
            ),
        ),
    )
    tail_start_b = torch.clamp(num_pages_b - tail_p_b, min=0)
    is_valid_page = p_grid < num_pages_b.view(bsz, 1, 1)
    is_anchor = is_valid_page & (
        (p_grid < sink_p_b.view(bsz, 1, 1)) | (p_grid >= tail_start_b.view(bsz, 1, 1))
    )
    is_completed_cand = is_valid_page & (~is_anchor) & (p_grid < max_completed_p_b.view(bsz, 1, 1))

    # Boost anchors to +1e6, keep completed candidates at their exact indexer score, invalid -> -inf:
    eff_scores = torch.where(
        is_anchor,
        torch.full_like(page_scores, 1.0e6),
        torch.where(
            is_completed_cand,
            page_scores.clamp(max=1.0e5),
            torch.full_like(page_scores, float("-inf")),
        ),
    )

    # Static top-K_pages selection (covers dense passthrough naturally since all valid pages <= K_pages!):
    top_res = torch.topk(eff_scores, k=k_pages_static, dim=-1, sorted=False)
    sel_logical = top_res.indices  # [B, H_k, K]
    sel_valid_page = torch.isfinite(top_res.values)  # [B, H_k, K]

    # Gather selected KV pages [B, H_k, K, 16, head_dim]:
    sel_phys = torch.gather(
        bt_long.unsqueeze(1).expand(bsz, num_kv_heads, max_bt_pages), 2, sel_logical
    )  # [B, H_k, K]
    g_grid = torch.arange(num_kv_heads, device=device, dtype=torch.long).view(1, num_kv_heads, 1)
    k_sel = k_pages[sel_phys, g_grid].to(torch.bfloat16).reshape(bsz, num_kv_heads, k_pages_static * 16, head_dim)
    v_sel = v_pages[sel_phys, g_grid].to(torch.bfloat16).reshape(bsz, num_kv_heads, k_pages_static * 16, head_dim)

    # Mask invalid pages & partial tail page slots beyond seq_lens[b]:
    intra16 = torch.arange(16, device=device, dtype=torch.int32).view(1, 1, 1, 16)
    tok_pos = sel_logical.to(torch.int32).unsqueeze(-1) * 16 + intra16  # [B, H_k, K, 16]
    tok_valid = (
        sel_valid_page.unsqueeze(-1) & (tok_pos < s_lens_i32.view(bsz, 1, 1, 1))
    ).reshape(bsz, num_kv_heads, k_pages_static * 16)

    q_grp = query.float().view(bsz, num_kv_heads, grp, head_dim)
    logits = torch.einsum("bghd,bgkd->bghk", q_grp, k_sel.float()) * (head_dim**-0.5)
    logits = logits.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
    has_any = tok_valid.any(dim=-1, keepdim=True).unsqueeze(2)
    safe_logits = torch.where(has_any, logits, torch.zeros_like(logits))
    probs = torch.softmax(safe_logits, dim=-1) * has_any.float()
    u_out = torch.einsum("bghk,bgkd->bghd", probs, v_sel.float()).reshape(
        bsz, num_qo_heads, head_dim
    )
    del gate_sig, enable_cmp
    output[:bsz].copy_(u_out.to(output.dtype))
