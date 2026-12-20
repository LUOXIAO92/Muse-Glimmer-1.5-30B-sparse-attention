"""Zero-host-sync, static-shape Triton sparse-attention pure-decode kernels for vLLM FULL CUDAGraphs.

Designed specifically for the 13 Global NoPE (`32Q:2KV`, `16:1` GQA, `head_dim=128`, `block_size=16`)
layers of ``Muse-Glimmer-1.5-30B-NVFP4``. Every kernel in this module operates strictly on GPU
tensors (`seq_lens`, `block_table`, `slot_mapping`, `kv_cache`, pre-allocated page summaries, and
static scratch buffers) with:
  * **Zero** host-device synchronizations (no `.item()`, `.cpu()`, `.tolist()`, `torch.nonzero`);
  * **Zero** dynamic shapes or Python branching on `seq_len` / `max_seq_len`;
  * **Unified Dense & Sparse Execution**: when `seq_lens[b] <= effective_budget`, all valid pages
    `0 .. ceil(seq_len / 16) - 1` are selected with `n_rem == 0` (`cmp` masked out / skipped),
    yielding bit-exact Full Dense Attention (`cos > 0.9999`) inside the exact same captured
    `FULL` CUDAGraph;
  * **Zero-Copy Paged Execution**: reads selected K/V pages directly through `vLLM`'s physical
    `block_table` and KV cache strides (supporting both 4D `[num_blocks, 2, 16, 256]` and 5D
    `[2, num_blocks, 16, 2, 128]` layouts) with zero intermediate page-gathering copies.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

_SM_SCALE: float = 128.0**-0.5


# ==============================================================================
# Kernel 1: O(1) In-Place Decode Slot Summary + H-NSAR cmp16 Update
# ==============================================================================


@triton.jit
def _triton_decode_slot_update_kernel(
    k_ptr,
    v_ptr,
    sk_b,
    sk_h,
    sk_p,
    sk_d,
    sv_b,
    sv_h,
    sv_p,
    sv_d,
    slot_mapping_ptr,
    seq_lens_ptr,
    page_k_min_ptr,
    page_k_max_ptr,
    page_k_avg_ptr,
    page_k_cmp16_ptr,
    page_v_cmp16_ptr,
    page_dma_lse16_ptr,
    page_cmp_quad_ptr,
    e_intra_k_ptr,
    e_intra_v_ptr,
    w_dma_ptr,
    wk1_t_ptr,
    wk2_t_ptr,
    wv1_t_ptr,
    wv2_t_ptr,
    HAS_HNSAR: tl.constexpr,
):
    b = tl.program_id(0)
    g = tl.program_id(1)

    slot = tl.load(slot_mapping_ptr + b).to(tl.int64)
    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if (slot < 0) or (s_len <= 0):
        return

    phys_blk = slot // 16
    tok_off = (slot % 16).to(tl.int32)

    p_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    valid_p = p_offs <= tok_off

    k_tile = tl.load(
        k_ptr
        + phys_blk * sk_b
        + g * sk_h
        + p_offs[:, None] * sk_p
        + d_offs[None, :] * sk_d
    ).to(tl.float32)

    k_min = tl.min(tl.where(valid_p[:, None], k_tile, float("inf")), axis=0)
    k_max = tl.max(tl.where(valid_p[:, None], k_tile, float("-inf")), axis=0)

    pg_base = (phys_blk * 2 + g) * 128 + d_offs
    tl.store(page_k_min_ptr + pg_base, k_min.to(tl.bfloat16))
    tl.store(page_k_max_ptr + pg_base, k_max.to(tl.bfloat16))

    if HAS_HNSAR:
        n_valid = (tok_off + 1).to(tl.float32)
        k_avg = tl.sum(tl.where(valid_p[:, None], k_tile, 0.0), axis=0) / n_valid
        tl.store(page_k_avg_ptr + pg_base, k_avg)

        # Whenever a 16-token page just reached completion (tok_off == 15), compute its exact
        # quadrant-specific DMA-weighted 16-token cmp summary in-place with zero host sync:
        if tok_off == 15:
            log_page = (s_len - 1) // 16
            quad = log_page & 3

            v_tile = tl.load(
                v_ptr
                + phys_blk * sv_b
                + g * sv_h
                + p_offs[:, None] * sv_p
                + d_offs[None, :] * sv_d
            ).to(tl.float32)

            w_dma = tl.load(w_dma_ptr + g * 128 + d_offs)
            dma_logits = tl.sum(v_tile * w_dma[None, :], axis=1)
            m_dma = tl.max(dma_logits, axis=0)
            exp_dma = tl.exp(dma_logits - m_dma)
            sum_dma = tl.sum(exp_dma, axis=0)
            lse16 = m_dma + tl.log(sum_dma)
            pi16 = exp_dma / sum_dma

            qp_offs = quad * 16 + p_offs
            ek = tl.load(
                e_intra_k_ptr + g * 64 * 128 + qp_offs[:, None] * 128 + d_offs[None, :]
            )
            ev = tl.load(
                e_intra_v_ptr + g * 64 * 128 + qp_offs[:, None] * 128 + d_offs[None, :]
            )

            # 2-tile [16, 128] @ [128, 64] MLP pass keeping register footprint tiny:
            k_in = k_tile + ek
            v_in = v_tile + ev
            h_offs0 = tl.arange(0, 64)
            h_offs1 = h_offs0 + 64
            w_base = g * 128 * 128

            wk1_0 = tl.load(wk1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs0[None, :])
            kh0 = tl.dot(k_in, wk1_0, input_precision="ieee")
            kh0 = kh0 * tl.sigmoid(kh0)

            wk1_1 = tl.load(wk1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs1[None, :])
            kh1 = tl.dot(k_in, wk1_1, input_precision="ieee")
            kh1 = kh1 * tl.sigmoid(kh1)

            wk2_0 = tl.load(wk2_t_ptr + w_base + h_offs0[:, None] * 128 + d_offs[None, :])
            wk2_1 = tl.load(wk2_t_ptr + w_base + h_offs1[:, None] * 128 + d_offs[None, :])
            kr = tl.dot(kh0, wk2_0, input_precision="ieee") + tl.dot(
                kh1, wk2_1, input_precision="ieee"
            )

            wv1_0 = tl.load(wv1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs0[None, :])
            vh0 = tl.dot(v_in, wv1_0, input_precision="ieee")
            vh0 = vh0 * tl.sigmoid(vh0)

            wv1_1 = tl.load(wv1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs1[None, :])
            vh1 = tl.dot(v_in, wv1_1, input_precision="ieee")
            vh1 = vh1 * tl.sigmoid(vh1)

            wv2_0 = tl.load(wv2_t_ptr + w_base + h_offs0[:, None] * 128 + d_offs[None, :])
            wv2_1 = tl.load(wv2_t_ptr + w_base + h_offs1[:, None] * 128 + d_offs[None, :])
            vr = tl.dot(vh0, wv2_0, input_precision="ieee") + tl.dot(
                vh1, wv2_1, input_precision="ieee"
            )

            k_cmp = tl.sum(pi16[:, None] * (k_tile + kr), axis=0)
            v_cmp = tl.sum(pi16[:, None] * (v_tile + vr), axis=0)

            tl.store(page_k_cmp16_ptr + pg_base, k_cmp.to(tl.bfloat16))
            tl.store(page_v_cmp16_ptr + pg_base, v_cmp.to(tl.bfloat16))
            tl.store(page_dma_lse16_ptr + phys_blk * 2 + g, lse16)
            if g == 0:
                tl.store(page_cmp_quad_ptr + phys_blk, quad.to(tl.int8))


# ==============================================================================
# Kernel 2a: Per-Request GPU Budget Plan + Anchor LSE + Head Shifts
# ==============================================================================


@triton.jit
def _triton_decode_prep_plan_and_anchors_kernel(
    q_ptr,
    g_ptr,
    k_ptr,
    sq_b,
    sq_h,
    sq_d,
    sg_b,
    sg_h,
    sg_d,
    sk_b,
    sk_h,
    sk_p,
    sk_d,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    w_head_ptr,
    plan_buf_ptr,
    head_shift_ptr,
    ag_bias_ptr,
    K_TOPK_MAX: tl.constexpr,
    BUDGET_CAP: tl.constexpr,
    USE_RATIO: tl.constexpr,
    BUDGET_RATIO: tl.constexpr,
    FRAC_MIN_BUDGET: tl.constexpr,
    FRAC_HARD_CAP: tl.constexpr,
    FINE16_THRESH: tl.constexpr,
    IS_HNSAR: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    b = tl.program_id(0)
    g = tl.program_id(1)

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    p_base = b * 8

    if s_len <= 0:
        if g == 0:
            tl.store(plan_buf_ptr + p_base + 0, 0)
            tl.store(plan_buf_ptr + p_base + 1, 0)
            tl.store(plan_buf_ptr + p_base + 2, 0)
            tl.store(plan_buf_ptr + p_base + 3, 0)
            tl.store(plan_buf_ptr + p_base + 4, 0)
            tl.store(plan_buf_ptr + p_base + 5, 0)
            tl.store(plan_buf_ptr + p_base + 6, 1)
            tl.store(plan_buf_ptr + p_base + 7, 1)
        return

    # 1. Exact on-GPU budget plan matching compute_hnsar_budget_plan / compute_tier1_budget_plan:
    if USE_RATIO:
        if IS_HNSAR:
            raw_16 = 16 * tl.floor((BUDGET_RATIO * s_len.to(tl.float32)) / 16.0).to(tl.int32)
        else:
            raw_16 = 16 * tl.ceil((BUDGET_RATIO * s_len.to(tl.float32)) / 16.0).to(tl.int32)
        b_eff = tl.maximum(16, raw_16)
        b_eff = tl.maximum(FRAC_MIN_BUDGET, b_eff)
        b_eff = tl.minimum(FRAC_HARD_CAP, b_eff)
        b_eff = tl.minimum(s_len, b_eff)
        if BUDGET_CAP > 0:
            b_eff = tl.minimum(b_eff, BUDGET_CAP)
    else:
        b_eff = tl.minimum(s_len, BUDGET_CAP)

    if (not IS_HNSAR) and (b_eff < s_len):
        b_eff = tl.maximum(16, (b_eff // 16) * 16)

    num_pages = (s_len + 15) // 16
    is_sparse = 1 if (b_eff < s_len) else 0

    sink_p = 0
    tail_p = 0
    k_active = num_pages
    dyadic_m = 0
    n_sup = 0
    slc_cap_tok = s_len
    is_fine16 = 1

    if is_sparse == 1:
        if IS_HNSAR:
            if b_eff >= 4096:
                sink_tok = 64
                tail_tok = 448
            elif b_eff >= 512:
                sink_tok = 64
                tail_tok = 192
            elif b_eff >= 256:
                sink_tok = 64
                tail_tok = 64
            elif b_eff >= 128:
                sink_tok = 0
                tail_tok = 64
            else:
                anc_ps = tl.maximum(1, (b_eff // 16) // 2)
                sp_s = anc_ps // 4
                tp_s = tl.maximum(1, anc_ps - sp_s)
                sink_tok = sp_s * 16
                tail_tok = tp_s * 16

            anc_tok = sink_tok + tail_tok
            sink_p = tl.minimum(num_pages, sink_tok // 16)
            tail_p = tl.minimum(tl.maximum(0, num_pages - sink_p), tail_tok // 16)

            q_raw = b_eff // 4
            if q_raw >= 64:
                cmp_qcap = (q_raw // 64) * 64
            else:
                cmp_qcap = tl.maximum(1, (q_raw // 16) * 16)
            cmp_qcap = tl.minimum(cmp_qcap, tl.maximum(1, b_eff - anc_tok))

            base_blk64 = (s_len + 63) // 64
            cmp_max = tl.minimum(base_blk64, cmp_qcap)
            dyadic_m = 0
            # At most 10 doublings covers up to 64 * 1024 * cmp_max > 100M tokens:
            for _ in tl.static_range(10):
                if ((64 << dyadic_m) * cmp_max) < s_len:
                    dyadic_m += 1
            cmp_blk_sz = 64 << dyadic_m
            n_sup = (s_len + cmp_blk_sz - 1) // cmp_blk_sz

            is_fine16 = 1 if (b_eff <= FINE16_THRESH) else 0
            slc_raw = tl.maximum(0, b_eff - anc_tok - n_sup)
            if is_fine16 == 1:
                slc_dyn_p = slc_raw // 16
                mid_end = tl.minimum(num_pages - tail_p, s_len // 16)
                avail_mid = tl.maximum(0, mid_end - sink_p)
                k_take_p = tl.minimum(avail_mid, slc_dyn_p)
                k_active = sink_p + tail_p + k_take_p
                slc_cap_tok = tl.maximum(1, anc_tok + slc_dyn_p * 16)
            else:
                slc_dyn_b = slc_raw // 64
                first_dyn_b = (sink_p + 3) // 4
                last_dyn_b = tl.minimum(s_len // 64, (num_pages - tail_p) // 4)
                avail_b = tl.maximum(0, last_dyn_b - first_dyn_b)
                k_take_b = tl.minimum(avail_b, slc_dyn_b)
                k_active = sink_p + tail_p + k_take_b * 4
                slc_cap_tok = tl.maximum(1, anc_tok + slc_dyn_b * 64)
        else:
            # Quest-Calibrated / Quest-Free exact compute_tier1_budget_plan:
            cap_pages = tl.maximum(1, b_eff // 16)
            if b_eff >= 4096:
                sp_raw = 4
                lp_raw = 28
            elif b_eff >= 576:
                sp_raw = 4
                lp_raw = 12
            else:
                anc_ps = tl.maximum(1, cap_pages // 2)
                if anc_ps >= 4:
                    sp_raw = tl.minimum(4, tl.maximum(1, anc_ps // 4))
                    lp_raw = anc_ps - sp_raw
                elif anc_ps >= 2:
                    sp_raw = 1
                    lp_raw = anc_ps - 1
                else:
                    sp_raw = 0
                    lp_raw = 1
            sink_p = tl.minimum(num_pages, sp_raw)
            tail_p = tl.minimum(tl.maximum(0, num_pages - sink_p), lp_raw)
            dyn_p = tl.maximum(0, cap_pages - (sp_raw + lp_raw))
            mid_end = tl.minimum(num_pages - tail_p, s_len // 16)
            avail_mid = tl.maximum(0, mid_end - sink_p)
            k_active = sink_p + tail_p + tl.minimum(avail_mid, dyn_p)
            is_fine16 = 1

    k_active = tl.minimum(k_active, K_TOPK_MAX)

    if g == 0:
        tl.store(plan_buf_ptr + p_base + 0, is_sparse)
        tl.store(plan_buf_ptr + p_base + 1, sink_p)
        tl.store(plan_buf_ptr + p_base + 2, tail_p)
        tl.store(plan_buf_ptr + p_base + 3, k_active)
        tl.store(plan_buf_ptr + p_base + 4, dyadic_m)
        tl.store(plan_buf_ptr + p_base + 5, n_sup)
        tl.store(plan_buf_ptr + p_base + 6, slc_cap_tok)
        tl.store(plan_buf_ptr + p_base + 7, is_fine16)

    # Fast exit when dense passthrough: no anchor LSE or router scoring needed!
    if is_sparse == 0:
        return

    # 2. Compute gamma_h = ||gate_h||_2 / sqrt(128) and head bias log(w_h * gamma_h + 1e-6):
    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs

    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)
    g_f = tl.load(
        g_ptr + b * sg_b + hq_offs[:, None] * sg_h + d_offs[None, :] * sg_d
    ).to(tl.float32)

    gamma = tl.sqrt(tl.sum(g_f * g_f, axis=1)) * SM_SCALE
    w_h = tl.load(w_head_ptr + hq_offs).to(tl.float32)
    head_bias = tl.log(w_h * gamma + 1.0e-6)
    tl.store(ag_bias_ptr + (b * 2 + g) * 16 + h_offs, head_bias)

    # If H-NSAR block64_as_4x16 (not fine16), Quest anchor LSE is unused:
    if IS_HNSAR and (is_fine16 == 0):
        return

    # 3. Compute exact anchor LSE over pinned sink pages [0..sink_p) U tail pages [tail_start..num_pages):
    s_end = tl.minimum(sink_p, num_pages)
    tail_start = tl.maximum(s_end, num_pages - tail_p) if (tail_p > 0) else num_pages
    last_page = (s_len - 1) // 16
    last_rem = s_len - last_page * 16
    p_intra = tl.arange(0, 16)

    m_a = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_a = tl.zeros((16,), dtype=tl.float32)

    # Sink pages (0 .. s_end - 1):
    for lp in range(0, s_end):
        phys = tl.load(bt_ptr + b * bt_stride + lp).to(tl.int64)
        k_p = tl.load(
            k_ptr + phys * sk_b + g * sk_h + p_intra[:, None] * sk_p + d_offs[None, :] * sk_d
        ).to(tl.bfloat16)
        lg = tl.dot(q_bf16, tl.trans(k_p)).to(tl.float32) * SM_SCALE
        valid_t = (lp < last_page) | (p_intra < last_rem)
        lg = tl.where(valid_t[None, :], lg, float("-inf"))
        m_ij = tl.max(lg, axis=1)
        m_new = tl.maximum(m_a, m_ij)
        m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
        alpha = tl.where(m_a > -1.0e30, tl.exp(m_a - m_safe), 0.0)
        p_exp = tl.where(lg > -1.0e30, tl.exp(lg - m_safe[:, None]), 0.0)
        l_a = l_a * alpha + tl.sum(p_exp, axis=1)
        m_a = m_new

    # Recent tail pages (tail_start .. num_pages - 1):
    for lp in range(tail_start, num_pages):
        phys = tl.load(bt_ptr + b * bt_stride + lp).to(tl.int64)
        k_p = tl.load(
            k_ptr + phys * sk_b + g * sk_h + p_intra[:, None] * sk_p + d_offs[None, :] * sk_d
        ).to(tl.bfloat16)
        lg = tl.dot(q_bf16, tl.trans(k_p)).to(tl.float32) * SM_SCALE
        valid_t = (lp < last_page) | (p_intra < last_rem)
        lg = tl.where(valid_t[None, :], lg, float("-inf"))
        m_ij = tl.max(lg, axis=1)
        m_new = tl.maximum(m_a, m_ij)
        m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
        alpha = tl.where(m_a > -1.0e30, tl.exp(m_a - m_safe), 0.0)
        p_exp = tl.where(lg > -1.0e30, tl.exp(lg - m_safe[:, None]), 0.0)
        l_a = l_a * alpha + tl.sum(p_exp, axis=1)
        m_a = m_new

    anc_lse = tl.where(l_a > 0.0, m_a + tl.log(l_a), 0.0)
    tl.store(head_shift_ptr + (b * 2 + g) * 16 + h_offs, head_bias - anc_lse)


# ==============================================================================
# Kernel 2a-bis: Fused H-NSAR Folded Query Projection (Zero-Alloc, Dense Early-Exit)
# ==============================================================================


@triton.jit
def _triton_hnsar_fold_v_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    plan_buf_ptr,
    w_q_ptr,
    w_k_scaled_t_ptr,
    v_max_ptr,
    v_min_ptr,
    v_avg_ptr,
):
    """Fused `V = gate_scale * (q @ W_q) @ W_k^T` per `(b, h)` with instant early-exit if dense."""
    b = tl.program_id(0)
    hq = tl.program_id(1)

    is_sparse = tl.load(plan_buf_ptr + b * 8 + 0)
    if is_sparse == 0:
        return

    g = hq // 16
    h_in_g = hq % 16
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, 64)

    # qp[64] = sum_d q_h[d] * w_q[hq, d, 0:64] in two 64-row chunks (16 KiB live):
    d0 = tl.arange(0, 64)
    d1 = d0 + 64
    q_h0 = tl.load(q_ptr + b * sq_b + hq * sq_h + d0 * sq_d).to(tl.float32)
    q_h1 = tl.load(q_ptr + b * sq_b + hq * sq_h + d1 * sq_d).to(tl.float32)
    wq_base = hq * 128 * 64
    wq0 = tl.load(w_q_ptr + wq_base + d0[:, None] * 64 + k_offs[None, :])
    wq1 = tl.load(w_q_ptr + wq_base + d1[:, None] * 64 + k_offs[None, :])
    qp = tl.sum(q_h0[:, None] * wq0 + q_h1[:, None] * wq1, axis=0)  # [64]

    # Multiply qp[64] @ w_k_scaled_t[g, 64, 3*128] -> v_max, v_min, v_avg [128]:
    wk_base = g * 64 * 384
    out_base = ((b * 2 + g) * 16 + h_in_g) * 128 + d_offs

    wk_max = tl.load(w_k_scaled_t_ptr + wk_base + k_offs[:, None] * 384 + d_offs[None, :])
    v_max = tl.sum(qp[:, None] * wk_max, axis=0)
    tl.store(v_max_ptr + out_base, v_max)

    wk_min = tl.load(
        w_k_scaled_t_ptr + wk_base + k_offs[:, None] * 384 + (128 + d_offs[None, :])
    )
    v_min = tl.sum(qp[:, None] * wk_min, axis=0)
    tl.store(v_min_ptr + out_base, v_min)

    wk_avg = tl.load(
        w_k_scaled_t_ptr + wk_base + k_offs[:, None] * 384 + (256 + d_offs[None, :])
    )
    v_avg = tl.sum(qp[:, None] * wk_avg, axis=0)
    tl.store(v_avg_ptr + out_base, v_avg)


# ==============================================================================
# Kernel 2b: Direct-block_table Quest / H-NSAR Single-Pass Router Scorer
# ==============================================================================


@triton.jit
def _triton_direct_bt_score_quest_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    plan_buf_ptr,
    head_shift_ptr,
    page_k_min_ptr,
    page_k_max_ptr,
    final_scores_ptr,
    scores_stride_g,
    max_blocks,
    BLOCK_P: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Direct-`block_table` Quest P=16 scorer with instant early exit for `p0 >= num_pages` or dense."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    tile_id = tl.program_id(2)

    p0 = tile_id * BLOCK_P
    p_offs = p0 + tl.arange(0, BLOCK_P)
    in_max = p_offs < max_blocks
    out_base = (b * 2 + g) * scores_stride_g + p_offs

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16

    if p0 >= num_pages:
        tl.store(final_scores_ptr + out_base, float("-inf"), mask=in_max)
        return

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        # Dense passthrough inside FULL CUDAGraph: pin ALL valid pages 0..num_pages-1!
        sc_dense = tl.where(
            p_offs < num_pages, 1.0e9 - p_offs.to(tl.float32), float("-inf")
        )
        tl.store(final_scores_ptr + out_base, sc_dense, mask=in_max)
        return

    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    tail_start = num_pages - tail_p
    mid_end = tl.minimum(tail_start, s_len // 16)

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs

    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)
    zero_bf = tl.zeros((16, 128), dtype=tl.bfloat16)
    q_pos = tl.maximum(q_bf16, zero_bf).to(tl.bfloat16)
    q_neg = tl.minimum(q_bf16, zero_bf).to(tl.bfloat16)
    h_shift = tl.load(head_shift_ptr + (b * 2 + g) * 16 + h_offs)

    p_valid = p_offs < num_pages
    phys = tl.load(bt_ptr + b * bt_stride + p_offs, mask=p_valid, other=0).to(tl.int64)
    kv_ptrs = (phys[:, None] * 2 + g) * 128 + d_offs[None, :]
    k_min = tl.load(page_k_min_ptr + kv_ptrs, mask=p_valid[:, None], other=0.0).to(
        tl.bfloat16
    )
    k_max = tl.load(page_k_max_ptr + kv_ptrs, mask=p_valid[:, None], other=0.0).to(
        tl.bfloat16
    )

    ub = (
        tl.dot(q_pos, tl.trans(k_max)).to(tl.float32)
        + tl.dot(q_neg, tl.trans(k_min)).to(tl.float32)
    ) * SM_SCALE
    q_sc = tl.max(ub + h_shift[:, None], axis=0)

    is_anc = (p_offs < sink_p) | ((p_offs >= tail_start) & (p_offs < num_pages))
    is_cand = (p_offs >= sink_p) & (p_offs < mid_end)
    final_sc = tl.where(
        is_anc, 1.0e9, tl.where(is_cand, q_sc, float("-inf"))
    )
    tl.store(final_scores_ptr + out_base, final_sc, mask=in_max)


@triton.jit
def _triton_direct_bt_score_hnsar_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    v_max_ptr,
    v_min_ptr,
    v_avg_ptr,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    plan_buf_ptr,
    head_shift_ptr,
    ag_bias_ptr,
    page_k_min_ptr,
    page_k_max_ptr,
    page_k_avg_ptr,
    quest_buf_ptr,
    ag_buf_ptr,
    final_scores_ptr,
    scores_stride_g,
    ag_stride_g,
    max_blocks,
    max_blk64,
    SM_SCALE: tl.constexpr,
):
    """Single-pass fused Quest P=16 + AttnGate B=64 scorer over 16 blocks (=64 pages) per CTA."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    tile_id = tl.program_id(2)

    blk0 = tile_id * 16
    p0 = blk0 * 4
    p64_offs = p0 + tl.arange(0, 64)
    in_max64 = p64_offs < max_blocks
    out_base64 = (b * 2 + g) * scores_stride_g + p64_offs

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16

    if p0 >= num_pages:
        tl.store(final_scores_ptr + out_base64, float("-inf"), mask=in_max64)
        return

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        sc_dense = tl.where(
            p64_offs < num_pages, 1.0e9 - p64_offs.to(tl.float32), float("-inf")
        )
        tl.store(final_scores_ptr + out_base64, sc_dense, mask=in_max64)
        return

    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    is_fine16 = tl.load(plan_buf_ptr + p_base + 7)
    tail_start = num_pages - tail_p
    n_full_blk64 = s_len // 64

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs

    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)
    zero_bf = tl.zeros((16, 128), dtype=tl.bfloat16)
    q_pos = tl.maximum(q_bf16, zero_bf).to(tl.bfloat16)
    q_neg = tl.minimum(q_bf16, zero_bf).to(tl.bfloat16)

    h_shift = tl.load(head_shift_ptr + (b * 2 + g) * 16 + h_offs)
    ag_bias = tl.load(ag_bias_ptr + (b * 2 + g) * 16 + h_offs)

    # Loop over the 4 intra-block64 quadrants (16 pages/iter -> tiny register footprint):
    b_offs = blk0 + tl.arange(0, 16)
    blk_max = tl.full((16, 128), float("-inf"), dtype=tl.float32)
    blk_min = tl.full((16, 128), float("inf"), dtype=tl.float32)
    blk_avg = tl.zeros((16, 128), dtype=tl.float32)

    for r in tl.static_range(4):
        pr_offs = b_offs * 4 + r
        pr_valid = pr_offs < num_pages
        phys = tl.load(bt_ptr + b * bt_stride + pr_offs, mask=pr_valid, other=0).to(
            tl.int64
        )
        kv_ptrs = (phys[:, None] * 2 + g) * 128 + d_offs[None, :]
        k_min = tl.load(page_k_min_ptr + kv_ptrs, mask=pr_valid[:, None], other=0.0)
        k_max = tl.load(page_k_max_ptr + kv_ptrs, mask=pr_valid[:, None], other=0.0)
        k_avg = tl.load(page_k_avg_ptr + kv_ptrs, mask=pr_valid[:, None], other=0.0)

        blk_max = tl.maximum(blk_max, k_max.to(tl.float32))
        blk_min = tl.minimum(blk_min, k_min.to(tl.float32))
        blk_avg += k_avg.to(tl.float32) * 0.25

        if is_fine16 == 1:
            ub = (
                tl.dot(q_pos, tl.trans(k_max.to(tl.bfloat16))).to(tl.float32)
                + tl.dot(q_neg, tl.trans(k_min.to(tl.bfloat16))).to(tl.float32)
            ) * SM_SCALE
            q_sc = tl.max(ub + h_shift[:, None], axis=0)
            tl.store(
                quest_buf_ptr + (b * 2 + g) * scores_stride_g + pr_offs,
                q_sc,
                mask=pr_offs < max_blocks,
            )

    # Exact AttnGate block-64 score via folded V = gate_scale * (q @ W_q) @ W_k^T:
    v_base = ((b * 2 + g) * 16 + h_offs[:, None]) * 128 + d_offs[None, :]
    v_max = tl.load(v_max_ptr + v_base).to(tl.float32)
    v_min = tl.load(v_min_ptr + v_base).to(tl.float32)
    v_avg = tl.load(v_avg_ptr + v_base).to(tl.float32)

    r_h = (
        tl.dot(v_max, tl.trans(blk_max), input_precision="ieee")
        + tl.dot(v_min, tl.trans(blk_min), input_precision="ieee")
        + tl.dot(v_avg, tl.trans(blk_avg), input_precision="ieee")
    )
    ag_sc = tl.max(r_h + ag_bias[:, None], axis=0)

    if is_fine16 == 1:
        tl.store(
            ag_buf_ptr + (b * 2 + g) * ag_stride_g + b_offs,
            ag_sc,
            mask=b_offs < max_blk64,
        )
    else:
        # block64_as_4x16 mode (e.g., budget=16384): write final scores directly without z-score pass!
        first_dyn_b = (sink_p + 3) // 4
        last_dyn_b = tl.minimum(n_full_blk64, tail_start // 4)
        # Tiny deterministic per-block tiebreaker prevents topk from splitting equal-score blocks:
        ag_tie = ag_sc + b_offs.to(tl.float32) * 1.0e-7
        is_cand_b = (b_offs >= first_dyn_b) & (b_offs < last_dyn_b)
        for r in tl.static_range(4):
            pr_offs = b_offs * 4 + r
            is_anc = (pr_offs < sink_p) | (
                (pr_offs >= tail_start) & (pr_offs < num_pages)
            )
            sc_r = tl.where(
                is_anc, 1.0e9, tl.where(is_cand_b, ag_tie, float("-inf"))
            )
            tl.store(
                final_scores_ptr + (b * 2 + g) * scores_stride_g + pr_offs,
                sc_r,
                mask=pr_offs < max_blocks,
            )


# ==============================================================================
# Kernel 2c & 2d: Exact Two-Pass Z-Score Stats + Hybrid Fine16 Score Combine
# ==============================================================================


@triton.jit
def _triton_hnsar_zscore_stats_kernel(
    seq_lens_ptr,
    plan_buf_ptr,
    quest_buf_ptr,
    ag_buf_ptr,
    zstat_buf_ptr,
    scores_stride_g,
    ag_stride_g,
    BLOCK_R: tl.constexpr,
):
    """Exact two-pass population (mean, inv_std) for Quest & AttnGate over [sink_p, mid_end)."""
    b = tl.program_id(0)
    g = tl.program_id(1)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    is_fine16 = tl.load(plan_buf_ptr + p_base + 7)
    if (is_sparse == 0) or (is_fine16 == 0):
        return

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16
    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    mid_end = tl.minimum(num_pages - tail_p, s_len // 16)
    cnt = tl.maximum(0, mid_end - sink_p)

    z_base = (b * 2 + g) * 4
    if cnt <= 0:
        tl.store(zstat_buf_ptr + z_base + 0, 0.0)
        tl.store(zstat_buf_ptr + z_base + 1, 1.0)
        tl.store(zstat_buf_ptr + z_base + 2, 0.0)
        tl.store(zstat_buf_ptr + z_base + 3, 1.0)
        return

    q_base = (b * 2 + g) * scores_stride_g
    a_base = (b * 2 + g) * ag_stride_g
    offs = tl.arange(0, BLOCK_R)

    # Pass 1: exact sums
    sum_q = 0.0
    sum_a = 0.0
    for start in range(sink_p, mid_end, BLOCK_R):
        p = start + offs
        m = p < mid_end
        qv = tl.load(quest_buf_ptr + q_base + p, mask=m, other=0.0)
        av = tl.load(ag_buf_ptr + a_base + (p >> 2), mask=m, other=0.0)
        sum_q += tl.sum(tl.where(m, qv, 0.0), axis=0)
        sum_a += tl.sum(tl.where(m, av, 0.0), axis=0)

    inv_cnt = 1.0 / cnt.to(tl.float32)
    mean_q = sum_q * inv_cnt
    mean_a = sum_a * inv_cnt

    # Pass 2: exact centered variance (zero catastrophic cancellation)
    var_q = 0.0
    var_a = 0.0
    for start in range(sink_p, mid_end, BLOCK_R):
        p = start + offs
        m = p < mid_end
        qv = tl.load(quest_buf_ptr + q_base + p, mask=m, other=mean_q)
        av = tl.load(ag_buf_ptr + a_base + (p >> 2), mask=m, other=mean_a)
        dq = tl.where(m, qv - mean_q, 0.0)
        da = tl.where(m, av - mean_a, 0.0)
        var_q += tl.sum(dq * dq, axis=0)
        var_a += tl.sum(da * da, axis=0)

    inv_std_q = tl.rsqrt(var_q * inv_cnt + 1.0e-10)
    inv_std_a = tl.rsqrt(var_a * inv_cnt + 1.0e-10)

    tl.store(zstat_buf_ptr + z_base + 0, mean_q)
    tl.store(zstat_buf_ptr + z_base + 1, inv_std_q)
    tl.store(zstat_buf_ptr + z_base + 2, mean_a)
    tl.store(zstat_buf_ptr + z_base + 3, inv_std_a)


@triton.jit
def _triton_hnsar_hybrid_finalize_kernel(
    seq_lens_ptr,
    plan_buf_ptr,
    quest_buf_ptr,
    ag_buf_ptr,
    zstat_buf_ptr,
    final_scores_ptr,
    scores_stride_g,
    ag_stride_g,
    max_blocks,
    BLOCK_F: tl.constexpr,
):
    """Write `z_quest + 0.35 * z_attngate` with pinned anchors (`+1e9`) and masked tail (`-inf`)."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    tile_id = tl.program_id(2)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    is_fine16 = tl.load(plan_buf_ptr + p_base + 7)
    if (is_sparse == 0) or (is_fine16 == 0):
        return

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16
    p0 = tile_id * BLOCK_F
    if p0 >= num_pages:
        return

    p_offs = p0 + tl.arange(0, BLOCK_F)
    in_max = p_offs < max_blocks

    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    tail_start = num_pages - tail_p
    mid_end = tl.minimum(tail_start, s_len // 16)

    z_base = (b * 2 + g) * 4
    mean_q = tl.load(zstat_buf_ptr + z_base + 0)
    inv_std_q = tl.load(zstat_buf_ptr + z_base + 1)
    mean_a = tl.load(zstat_buf_ptr + z_base + 2)
    inv_std_a = tl.load(zstat_buf_ptr + z_base + 3)

    q_base = (b * 2 + g) * scores_stride_g
    a_base = (b * 2 + g) * ag_stride_g
    is_cand = (p_offs >= sink_p) & (p_offs < mid_end)
    is_anc = (p_offs < sink_p) | ((p_offs >= tail_start) & (p_offs < num_pages))

    qv = tl.load(quest_buf_ptr + q_base + p_offs, mask=is_cand, other=0.0)
    av = tl.load(ag_buf_ptr + a_base + (p_offs >> 2), mask=is_cand, other=0.0)
    hyb = (qv - mean_q) * inv_std_q + 0.35 * (av - mean_a) * inv_std_a

    out_sc = tl.where(is_anc, 1.0e9, tl.where(is_cand, hyb, float("-inf")))
    tl.store(final_scores_ptr + q_base + p_offs, out_sc, mask=in_max)


# ==============================================================================
# Kernel 3a & 3b: Zero-Copy Split-K Paged Sparse GQA Flash-Decode + Combine
# ==============================================================================


@triton.jit
def _triton_paged_sparse_gqa_splitk_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    k_ptr,
    v_ptr,
    sk_b,
    sk_h,
    sk_p,
    sk_d,
    sv_b,
    sv_h,
    sv_p,
    sv_d,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    plan_buf_ptr,
    sel_logical_ptr,
    sel_stride_b,
    sel_stride_g,
    part_o_ptr,
    part_lse_ptr,
    NUM_SPLITS: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Zero-copy Split-K 16Q:1KV paged flash-decode reading directly from vLLM's physical KV cache."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    split_id = tl.program_id(2)

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    k_active = tl.load(plan_buf_ptr + b * 8 + 3)

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    lse_out_base = ((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs
    o_out_base = (
        (((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs[:, None]) * 128
        + d_offs[None, :]
    )

    if (s_len <= 0) or (k_active <= 0):
        tl.store(part_lse_ptr + lse_out_base, float("-inf"))
        tl.store(part_o_ptr + o_out_base, tl.zeros((16, 128), dtype=tl.float32))
        return

    pages_per_split = (k_active + NUM_SPLITS - 1) // NUM_SPLITS
    r0 = split_id * pages_per_split
    r1 = tl.minimum(r0 + pages_per_split, k_active)

    if r0 >= r1:
        tl.store(part_lse_ptr + lse_out_base, float("-inf"))
        tl.store(part_o_ptr + o_out_base, tl.zeros((16, 128), dtype=tl.float32))
        return

    hq_offs = g * 16 + h_offs
    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)

    num_pages = (s_len + 15) // 16
    last_page = (s_len - 1) // 16
    last_rem = s_len - last_page * 16
    p_intra = tl.arange(0, 16)
    sel_base = b * sel_stride_b + g * sel_stride_g

    m_i = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, 128), dtype=tl.float32)

    for r in range(r0, r1):
        log_p = tl.load(sel_logical_ptr + sel_base + r).to(tl.int32)
        if (log_p >= 0) and (log_p < num_pages):
            phys = tl.load(bt_ptr + b * bt_stride + log_p).to(tl.int64)
            k_p = tl.load(
                k_ptr
                + phys * sk_b
                + g * sk_h
                + p_intra[:, None] * sk_p
                + d_offs[None, :] * sk_d
            ).to(tl.bfloat16)
            v_p = tl.load(
                v_ptr
                + phys * sv_b
                + g * sv_h
                + p_intra[:, None] * sv_p
                + d_offs[None, :] * sv_d
            ).to(tl.bfloat16)

            qk = tl.dot(q_bf16, tl.trans(k_p)).to(tl.float32) * SM_SCALE
            valid_t = (log_p < last_page) | (p_intra < last_rem)
            qk = tl.where(valid_t[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.exp(m_i - m_safe), 0.0)
            p_exp = tl.where(qk > -1.0e30, tl.exp(qk - m_safe[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_p).to(
                tl.float32
            )
            m_i = m_new

    has_val = l_i > 0.0
    lse_part = tl.where(has_val, m_i + tl.log(tl.where(has_val, l_i, 1.0)), float("-inf"))
    inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_i, 1.0), 0.0)
    o_part = acc * inv_l[:, None]

    tl.store(part_lse_ptr + lse_out_base, lse_part)
    tl.store(part_o_ptr + o_out_base, o_part)


@triton.jit
def _triton_paged_sparse_gqa_combine_kernel(
    part_o_ptr,
    part_lse_ptr,
    seq_lens_ptr,
    plan_buf_ptr,
    delta_lh_ptr,
    u_slc_ptr,
    lse_slc_ptr,
    out_ptr,
    so_b,
    so_h,
    so_d,
    NUM_SPLITS: tl.constexpr,
    IS_HNSAR: tl.constexpr,
    IS_CALIBRATED: tl.constexpr,
    SCALE_LOG_N_REM: tl.constexpr,
):
    """Exact Split-K Online-LSE reduction; directly writes final output for Quest and dense H-NSAR."""
    b = tl.program_id(0)
    g = tl.program_id(1)

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs
    out_ptrs = out_ptr + b * so_b + hq_offs[:, None] * so_h + d_offs[None, :] * so_d

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if s_len <= 0:
        tl.store(out_ptrs, tl.zeros((16, 128), dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (b * 2 + g) * NUM_SPLITS * 16
    lse_s = tl.load(part_lse_ptr + lse_base + s_offs[:, None] * 16 + h_offs[None, :])

    m_tot = tl.max(lse_s, axis=0)
    m_safe = tl.where(m_tot > -1.0e30, m_tot, 0.0)
    w_s = tl.where(lse_s > -1.0e30, tl.exp(lse_s - m_safe[None, :]), 0.0)
    l_tot = tl.sum(w_s, axis=0)
    has_val = l_tot > 0.0
    lse_slc = tl.where(
        has_val, m_tot + tl.log(tl.where(has_val, l_tot, 1.0)), float("-inf")
    )

    u_acc = tl.zeros((16, 128), dtype=tl.float32)
    for sid in tl.static_range(NUM_SPLITS):
        l_sid = tl.load(part_lse_ptr + lse_base + sid * 16 + h_offs)
        w_sid = tl.where(l_sid > -1.0e30, tl.exp(l_sid - m_safe), 0.0)
        o_sid = tl.load(
            part_o_ptr
            + (((b * 2 + g) * NUM_SPLITS + sid) * 16 + h_offs[:, None]) * 128
            + d_offs[None, :]
        )
        u_acc += w_sid[:, None] * o_sid

    inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_tot, 1.0), 0.0)
    u_slc = u_acc * inv_l[:, None]

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)

    if IS_HNSAR:
        tl.store(lse_slc_ptr + (b * 2 + g) * 16 + h_offs, lse_slc)
        tl.store(
            u_slc_ptr + ((b * 2 + g) * 16 + h_offs[:, None]) * 128 + d_offs[None, :],
            u_slc,
        )
        if is_sparse == 0:
            tl.store(out_ptrs, u_slc.to(tl.bfloat16))
        return

    # Quest-Calibrated / Quest-Free final output (with calibrated log-remainder scaling when sparse):
    if IS_CALIBRATED and (is_sparse == 1):
        tail_p = tl.load(plan_buf_ptr + p_base + 2)
        k_active = tl.load(plan_buf_ptr + p_base + 3)
        pad_tail = ((16 - (s_len % 16)) % 16) if (tail_p > 0) else 0
        act_tok = tl.minimum(s_len, k_active * 16 - pad_tail)
        n_rem = tl.maximum(0, s_len - act_tok)
        if n_rem > 0:
            delta_h = tl.load(delta_lh_ptr + hq_offs).to(tl.float32)
            l_rem_hat = delta_h + (
                tl.log(n_rem.to(tl.float32)) if SCALE_LOG_N_REM else 0.0
            )
            keep_scale = tl.sigmoid(lse_slc - l_rem_hat)
            u_slc = u_slc * keep_scale[:, None]

    tl.store(out_ptrs, u_slc.to(tl.bfloat16))


# ==============================================================================
# Kernel 4a, 4b, 4c: H-NSAR Disjoint cmp Remainder Count + Split-K Pyramid + Fusion
# ==============================================================================


@triton.jit
def _triton_hnsar_count_rem64_kernel(
    seq_lens_ptr,
    plan_buf_ptr,
    sel_logical_ptr,
    sel_stride_b,
    sel_stride_g,
    sel_blk64_cnt_ptr,
    max_blk64,
    BLOCK_Z: tl.constexpr,
):
    """Count selected 16-token pages inside each completed 64-token block (`0..4`) with zero sync."""
    b = tl.program_id(0)
    g = tl.program_id(1)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if (is_sparse == 0) or (s_len <= 0):
        return

    n_full_blk64 = s_len // 64
    if n_full_blk64 <= 0:
        return

    cnt_base = (b * 2 + g) * max_blk64
    z_offs = tl.arange(0, BLOCK_Z)
    for start in range(0, n_full_blk64, BLOCK_Z):
        idx = start + z_offs
        tl.store(sel_blk64_cnt_ptr + cnt_base + idx, 0, mask=idx < n_full_blk64)

    tl.debug_barrier()

    k_active = tl.load(plan_buf_ptr + p_base + 3)
    sel_base = b * sel_stride_b + g * sel_stride_g
    r_offs = tl.arange(0, 64)
    for r0 in range(0, k_active, 64):
        r = r0 + r_offs
        m_r = r < k_active
        log_p = tl.load(sel_logical_ptr + sel_base + r, mask=m_r, other=-1).to(tl.int32)
        blk64 = log_p >> 2
        m_v = m_r & (log_p >= 0) & (blk64 < n_full_blk64)
        safe_blk64 = tl.where(m_v, blk64, 0)
        tl.atomic_add(sel_blk64_cnt_ptr + cnt_base + safe_blk64, 1, mask=m_v)


@triton.jit
def _triton_hnsar_cmp_splitk_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    plan_buf_ptr,
    sel_blk64_cnt_ptr,
    page_k_cmp16_ptr,
    page_v_cmp16_ptr,
    page_dma_lse16_ptr,
    alpha_cmp_ptr,
    cmp_part_o_ptr,
    cmp_part_lse_ptr,
    cmp_part_nrem_ptr,
    max_blk64,
    CMP_SPLITS: tl.constexpr,
    IS_ONLINE_LSE: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Vectorized TensorCore Split-K on-the-fly dyadic-2^m disjoint `cmp` attention (BLOCK_SUP=16)."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    split_id = tl.program_id(2)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if (is_sparse == 0) or (s_len <= 0):
        return

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    lse_out_base = ((b * 2 + g) * CMP_SPLITS + split_id) * 16 + h_offs
    o_out_base = (
        (((b * 2 + g) * CMP_SPLITS + split_id) * 16 + h_offs[:, None]) * 128
        + d_offs[None, :]
    )
    nrem_out_idx = (b * 2 + g) * CMP_SPLITS + split_id

    n_full_blk64 = s_len // 64
    dyadic_m = tl.load(plan_buf_ptr + p_base + 4)
    grp_m = 1 << dyadic_m
    n_sup_full = (n_full_blk64 + grp_m - 1) // grp_m

    sup_per_split = (n_sup_full + CMP_SPLITS - 1) // CMP_SPLITS
    s0 = split_id * sup_per_split
    s1 = tl.minimum(s0 + sup_per_split, n_sup_full)

    if s0 >= s1:
        tl.store(cmp_part_lse_ptr + lse_out_base, float("-inf"))
        tl.store(cmp_part_o_ptr + o_out_base, tl.zeros((16, 128), dtype=tl.float32))
        tl.store(cmp_part_nrem_ptr + nrem_out_idx, 0.0)
        return

    hq_offs = g * 16 + h_offs
    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)
    if IS_ONLINE_LSE:
        alpha_h = tl.load(alpha_cmp_ptr + hq_offs).to(tl.float32)
    else:
        alpha_h = tl.full((16,), 1.0, dtype=tl.float32)

    cnt_base = (b * 2 + g) * max_blk64
    t_offs = tl.arange(0, 16)

    m_c = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_c = tl.zeros((16,), dtype=tl.float32)
    acc_c = tl.zeros((16, 128), dtype=tl.float32)
    n_rem_sum = 0.0

    # Process 16 superblocks per iteration via vectorized loads & BF16 TensorCore tl.dot:
    for sup_base in range(s0, s1, 16):
        sup_ids = sup_base + t_offs  # [16]
        in_sup = sup_ids < s1

        n_rem_vec = tl.zeros((16,), dtype=tl.int32)
        valid_sub_cnt = tl.zeros((16,), dtype=tl.float32)
        for c in range(0, grp_m):
            b64 = sup_ids * grp_m + c
            m_b = in_sup & (b64 < n_full_blk64)
            sel_cnt = tl.load(sel_blk64_cnt_ptr + cnt_base + b64, mask=m_b, other=4)
            n_rem_vec += tl.where(m_b, tl.maximum(0, 64 - sel_cnt * 16), 0)
            valid_sub_cnt += tl.where(m_b, 1.0, 0.0)

        has_any_rem = n_rem_vec > 0
        if tl.max(n_rem_vec, axis=0) > 0:
            n_rem_f = tl.where(has_any_rem, n_rem_vec.to(tl.float32), 0.0)
            n_rem_sum += tl.sum(n_rem_f, axis=0)

            k_sup = tl.zeros((16, 128), dtype=tl.float32)
            v_sup = tl.zeros((16, 128), dtype=tl.float32)
            for c in range(0, grp_m):
                b64 = sup_ids * grp_m + c
                m_b = has_any_rem & (b64 < n_full_blk64)

                # Load all 4 quadrant LSEs [16] to compute exact 4-page softmax weights:
                p0_log = b64 * 4
                phys0 = tl.load(bt_ptr + b * bt_stride + p0_log + 0, mask=m_b, other=0).to(tl.int64)
                phys1 = tl.load(bt_ptr + b * bt_stride + p0_log + 1, mask=m_b, other=0).to(tl.int64)
                phys2 = tl.load(bt_ptr + b * bt_stride + p0_log + 2, mask=m_b, other=0).to(tl.int64)
                phys3 = tl.load(bt_ptr + b * bt_stride + p0_log + 3, mask=m_b, other=0).to(tl.int64)

                l0 = tl.load(page_dma_lse16_ptr + phys0 * 2 + g, mask=m_b, other=0.0).to(tl.float32)
                l1 = tl.load(page_dma_lse16_ptr + phys1 * 2 + g, mask=m_b, other=0.0).to(tl.float32)
                l2 = tl.load(page_dma_lse16_ptr + phys2 * 2 + g, mask=m_b, other=0.0).to(tl.float32)
                l3 = tl.load(page_dma_lse16_ptr + phys3 * 2 + g, mask=m_b, other=0.0).to(tl.float32)

                m4 = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
                e0 = tl.exp(l0 - m4)
                e1 = tl.exp(l1 - m4)
                e2 = tl.exp(l2 - m4)
                e3 = tl.exp(l3 - m4)
                inv_e = tl.where(m_b, 1.0 / (e0 + e1 + e2 + e3), 0.0)
                w0 = e0 * inv_e
                w1 = e1 * inv_e
                w2 = e2 * inv_e
                w3 = e3 * inv_e

                m2d = m_b[:, None]
                k0 = tl.load(page_k_cmp16_ptr + (phys0[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                k1 = tl.load(page_k_cmp16_ptr + (phys1[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                k2 = tl.load(page_k_cmp16_ptr + (phys2[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                k3 = tl.load(page_k_cmp16_ptr + (phys3[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                k_sup += w0[:, None] * k0 + w1[:, None] * k1 + w2[:, None] * k2 + w3[:, None] * k3

                v0 = tl.load(page_v_cmp16_ptr + (phys0[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                v1 = tl.load(page_v_cmp16_ptr + (phys1[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                v2 = tl.load(page_v_cmp16_ptr + (phys2[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                v3 = tl.load(page_v_cmp16_ptr + (phys3[:, None] * 2 + g) * 128 + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
                v_sup += w0[:, None] * v0 + w1[:, None] * v1 + w2[:, None] * v2 + w3[:, None] * v3

            inv_nb = tl.where(has_any_rem, 1.0 / tl.maximum(valid_sub_cnt, 1.0), 0.0)
            k_sup_bf16 = (k_sup * inv_nb[:, None]).to(tl.bfloat16)
            v_sup_bf16 = (v_sup * inv_nb[:, None]).to(tl.bfloat16)

            raw_dots = tl.dot(q_bf16, tl.trans(k_sup_bf16)).to(tl.float32) * SM_SCALE
            log_nrem = tl.log(tl.maximum(n_rem_f, 1.0))
            sc = tl.where(
                has_any_rem[None, :],
                alpha_h[:, None] * raw_dots + log_nrem[None, :],
                float("-inf"),
            )

            m_ij = tl.max(sc, axis=1)
            m_new = tl.maximum(m_c, m_ij)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            a_old = tl.where(m_c > -1.0e30, tl.exp(m_c - m_safe), 0.0)
            p_exp = tl.where(sc > -1.0e30, tl.exp(sc - m_safe[:, None]), 0.0)
            l_c = l_c * a_old + tl.sum(p_exp, axis=1)
            acc_c = acc_c * a_old[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_sup_bf16).to(
                tl.float32
            )
            m_c = m_new

    has_c = l_c > 0.0
    lse_part = tl.where(has_c, m_c + tl.log(tl.where(has_c, l_c, 1.0)), float("-inf"))
    inv_lc = tl.where(has_c, 1.0 / tl.where(has_c, l_c, 1.0), 0.0)
    o_part = acc_c * inv_lc[:, None]

    tl.store(cmp_part_lse_ptr + lse_out_base, lse_part)
    tl.store(cmp_part_o_ptr + o_out_base, o_part)
    tl.store(cmp_part_nrem_ptr + nrem_out_idx, n_rem_sum)


@triton.jit
def _triton_hnsar_online_lse_fuse_kernel(
    q_ptr,
    g_ptr,
    sq_b,
    sq_h,
    sq_d,
    sg_b,
    sg_h,
    sg_d,
    seq_lens_ptr,
    plan_buf_ptr,
    u_slc_ptr,
    lse_slc_ptr,
    cmp_part_o_ptr,
    cmp_part_lse_ptr,
    cmp_part_nrem_ptr,
    delta_or_bslc_ptr,
    w_psi_q_or_slc_q_ptr,
    w_psi_g_or_slc_g_ptr,
    nsa_b_cmp_ptr,
    nsa_w_cmp_q_ptr,
    nsa_w_cmp_g_ptr,
    out_ptr,
    so_b,
    so_h,
    so_d,
    CMP_SPLITS: tl.constexpr,
    IS_ONLINE_LSE: tl.constexpr,
):
    """Combine Split-K `cmp` partials and perform Convex Online-LSE (or NSA-sigmoid) fusion into `output`."""
    b = tl.program_id(0)
    g = tl.program_id(1)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if (is_sparse == 0) or (s_len <= 0):
        return

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs

    s_offs = tl.arange(0, CMP_SPLITS)
    lse_base = (b * 2 + g) * CMP_SPLITS * 16
    lse_s = tl.load(cmp_part_lse_ptr + lse_base + s_offs[:, None] * 16 + h_offs[None, :])
    nrem_s = tl.load(cmp_part_nrem_ptr + (b * 2 + g) * CMP_SPLITS + s_offs)
    total_n_rem = tl.sum(nrem_s, axis=0)

    u_slc = tl.load(
        u_slc_ptr + ((b * 2 + g) * 16 + h_offs[:, None]) * 128 + d_offs[None, :]
    )
    lse_slc = tl.load(lse_slc_ptr + (b * 2 + g) * 16 + h_offs)

    m_tot = tl.max(lse_s, axis=0)
    m_safe = tl.where(m_tot > -1.0e30, m_tot, 0.0)
    w_s = tl.where(lse_s > -1.0e30, tl.exp(lse_s - m_safe[None, :]), 0.0)
    l_tot = tl.sum(w_s, axis=0)
    has_rem = (total_n_rem > 0.0) & (l_tot > 0.0)
    lse_cmp = tl.where(
        has_rem, m_tot + tl.log(tl.where(has_rem, l_tot, 1.0)), float("-inf")
    )

    u_cmp_acc = tl.zeros((16, 128), dtype=tl.float32)
    for sid in tl.static_range(CMP_SPLITS):
        l_sid = tl.load(cmp_part_lse_ptr + lse_base + sid * 16 + h_offs)
        w_sid = tl.where(l_sid > -1.0e30, tl.exp(l_sid - m_safe), 0.0)
        o_sid = tl.load(
            cmp_part_o_ptr
            + (((b * 2 + g) * CMP_SPLITS + sid) * 16 + h_offs[:, None]) * 128
            + d_offs[None, :]
        )
        u_cmp_acc += w_sid[:, None] * o_sid

    inv_l = tl.where(has_rem, 1.0 / tl.where(has_rem, l_tot, 1.0), 0.0)
    u_cmp = u_cmp_acc * inv_l[:, None]

    q_f = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.float32)
    g_f = tl.load(
        g_ptr + b * sg_b + hq_offs[:, None] * sg_h + d_offs[None, :] * sg_d
    ).to(tl.float32)

    w_ptrs = hq_offs[:, None] * 128 + d_offs[None, :]
    if IS_ONLINE_LSE:
        slc_cap = tl.load(plan_buf_ptr + p_base + 6).to(tl.float32)
        scale_rem = tl.minimum(1.0, slc_cap / tl.maximum(1.0, total_n_rem))
        log_scale_rem = tl.log(tl.maximum(scale_rem, 1.0e-12))

        delta_h = tl.load(delta_or_bslc_ptr + hq_offs)
        w_pq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs)
        w_pg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs)
        psi = (
            delta_h
            + tl.sum(q_f * w_pq, axis=1)
            + tl.sum(g_f * w_pg, axis=1)
        )
        merge_logit = lse_cmp + log_scale_rem + psi - lse_slc
        lam_cmp = tl.where(has_rem, tl.sigmoid(merge_logit), 0.0)
        lam_slc = 1.0 - lam_cmp
    else:
        b_slc = tl.load(delta_or_bslc_ptr + hq_offs)
        w_sq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs)
        w_sg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs)
        lam_slc = tl.sigmoid(
            b_slc + tl.sum(q_f * w_sq, axis=1) + tl.sum(g_f * w_sg, axis=1)
        )
        b_cmp = tl.load(nsa_b_cmp_ptr + hq_offs)
        w_cq = tl.load(nsa_w_cmp_q_ptr + w_ptrs)
        w_cg = tl.load(nsa_w_cmp_g_ptr + w_ptrs)
        g_cmp = tl.sigmoid(
            b_cmp + tl.sum(q_f * w_cq, axis=1) + tl.sum(g_f * w_cg, axis=1)
        )
        lam_cmp = tl.where(has_rem, g_cmp, 0.0)

    u_fused = lam_slc[:, None] * u_slc + lam_cmp[:, None] * u_cmp
    out_ptrs = out_ptr + b * so_b + hq_offs[:, None] * so_h + d_offs[None, :] * so_d
    tl.store(out_ptrs, u_fused.to(tl.bfloat16))


# ==============================================================================
# Shared Static Decode Scratch Buffers & Orchestrator (Zero-Sync, CUDAGraph-Safe)
# ==============================================================================


class StaticSparseDecodeScratch:
    """Process-local reusable static GPU scratch buffers shared sequentially across all 13 Global layers."""

    def __init__(
        self,
        max_batch: int,
        max_blocks: int,
        num_splits: int,
        cmp_splits: int,
        need_hnsar: bool,
        device: torch.device,
    ) -> None:
        self.max_batch = int(max_batch)
        self.max_blocks = int(max_blocks)
        self.max_blk64 = max(1, (self.max_blocks + 3) // 4)
        self.num_splits = int(num_splits)
        self.cmp_splits = int(cmp_splits)
        self.need_hnsar = bool(need_hnsar)
        self.device = device

        # Always needed (~10.5 MiB at max_batch=16, max_blocks=16640):
        self.plan_buf = torch.zeros((self.max_batch, 8), dtype=torch.int32, device=device)
        self.head_shift = torch.zeros((self.max_batch, 2, 16), dtype=torch.float32, device=device)
        self.ag_bias = torch.zeros((self.max_batch, 2, 16), dtype=torch.float32, device=device)
        self.final_scores = torch.full(
            (self.max_batch, 2, self.max_blocks), float("-inf"), dtype=torch.float32, device=device
        )
        self.part_o = torch.zeros(
            (self.max_batch, 2, self.num_splits, 16, 128), dtype=torch.float32, device=device
        )
        self.part_lse = torch.full(
            (self.max_batch, 2, self.num_splits, 16),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )

        # Dummy tensor fallback when a branch is unused:
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        self.dummy_bf16 = torch.zeros((1,), dtype=torch.bfloat16, device=device)
        self.dummy_i8 = torch.zeros((1,), dtype=torch.int8, device=device)

        if self.need_hnsar:
            # Additional scratch for H-NSAR folded queries, scoring, & cmp pyramid:
            self.v_max_buf = torch.zeros(
                (self.max_batch, 2, 16, 128), dtype=torch.float32, device=device
            )
            self.v_min_buf = torch.zeros(
                (self.max_batch, 2, 16, 128), dtype=torch.float32, device=device
            )
            self.v_avg_buf = torch.zeros(
                (self.max_batch, 2, 16, 128), dtype=torch.float32, device=device
            )
            self.quest_buf = torch.zeros(
                (self.max_batch, 2, self.max_blocks), dtype=torch.float32, device=device
            )
            self.ag_buf = torch.zeros(
                (self.max_batch, 2, self.max_blk64), dtype=torch.float32, device=device
            )
            self.zstat_buf = torch.zeros(
                (self.max_batch, 2, 4), dtype=torch.float32, device=device
            )
            self.u_slc_buf = torch.zeros(
                (self.max_batch, 2, 16, 128), dtype=torch.float32, device=device
            )
            self.lse_slc_buf = torch.zeros(
                (self.max_batch, 2, 16), dtype=torch.float32, device=device
            )
            self.sel_blk64_cnt = torch.zeros(
                (self.max_batch, 2, self.max_blk64), dtype=torch.int32, device=device
            )
            self.cmp_part_o = torch.zeros(
                (self.max_batch, 2, self.cmp_splits, 16, 128), dtype=torch.float32, device=device
            )
            self.cmp_part_lse = torch.full(
                (self.max_batch, 2, self.cmp_splits, 16),
                float("-inf"),
                dtype=torch.float32,
                device=device,
            )
            self.cmp_part_nrem = torch.zeros(
                (self.max_batch, 2, self.cmp_splits), dtype=torch.float32, device=device
            )
        else:
            self.v_max_buf = None
            self.v_min_buf = None
            self.v_avg_buf = None
            self.quest_buf = None
            self.ag_buf = None
            self.zstat_buf = None
            self.u_slc_buf = None
            self.lse_slc_buf = None
            self.sel_blk64_cnt = None
            self.cmp_part_o = None
            self.cmp_part_lse = None
            self.cmp_part_nrem = None


def run_triton_cudagraph_sparse_decode(
    *,
    query: torch.Tensor,
    gate_sig: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    output: torch.Tensor,
    summary_cache: Any,
    scratch: StaticSparseDecodeScratch,
    is_hnsar: bool,
    is_calibrated: bool,
    scale_log_n_rem: bool,
    budget_cap: int | None,
    budget_ratio: float | None,
    frac_min_budget: int,
    frac_hard_cap: int,
    fine16_thresh: int,
    w_head_32: torch.Tensor,
    delta_lh_32: torch.Tensor,
    hnsar_pack: dict[str, Any] | None = None,
) -> None:
    """Execute 100% host-sync-free static-shape sparse (and dense-unified) decode into ``output``."""
    bsz = int(query.shape[0])
    max_blocks = int(block_table.shape[1])
    if bsz <= 0 or max_blocks <= 0:
        return

    # 1. O(1) In-place slot summary (+ cmp16 on completed pages) update:
    if slot_mapping is not None:
        slots_1d = slot_mapping.reshape(-1)
        if is_hnsar:
            assert hnsar_pack is not None
            _triton_decode_slot_update_kernel[(bsz, 2)](
                k_pages,
                v_pages,
                k_pages.stride(0),
                k_pages.stride(1),
                k_pages.stride(2),
                k_pages.stride(3),
                v_pages.stride(0),
                v_pages.stride(1),
                v_pages.stride(2),
                v_pages.stride(3),
                slots_1d,
                seq_lens,
                summary_cache.page_k_min,
                summary_cache.page_k_max,
                summary_cache.page_k_avg,
                summary_cache.page_k_cmp16,
                summary_cache.page_v_cmp16,
                summary_cache.page_dma_lse16,
                summary_cache.page_cmp_quadrant,
                hnsar_pack["e_intra_k"],
                hnsar_pack["e_intra_v"],
                hnsar_pack["w_dma"],
                hnsar_pack["wk1_t"],
                hnsar_pack["wk2_t"],
                hnsar_pack["wv1_t"],
                hnsar_pack["wv2_t"],
                HAS_HNSAR=True,
                num_warps=4,
            )
        else:
            d_bf16 = scratch.dummy_bf16
            d_f32 = scratch.dummy_f32
            d_i8 = scratch.dummy_i8
            _triton_decode_slot_update_kernel[(bsz, 2)](
                k_pages,
                v_pages,
                k_pages.stride(0),
                k_pages.stride(1),
                k_pages.stride(2),
                k_pages.stride(3),
                v_pages.stride(0),
                v_pages.stride(1),
                v_pages.stride(2),
                v_pages.stride(3),
                slots_1d,
                seq_lens,
                summary_cache.page_k_min,
                summary_cache.page_k_max,
                d_f32,
                d_bf16,
                d_bf16,
                d_f32,
                d_i8,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                HAS_HNSAR=False,
                num_warps=4,
            )

    # Static top-k page cap (100% invariant of runtime seq_lens!):
    if budget_ratio is not None:
        raw_cap = int(frac_hard_cap)
        if budget_cap is not None:
            raw_cap = min(raw_cap, int(budget_cap))
    else:
        raw_cap = int(budget_cap) if budget_cap is not None else max_blocks * 16
    k_topk = max(1, min(raw_cap // 16, max_blocks))

    # 2a. Compute exact per-request plan + anchor LSE + head shifts on GPU:
    _triton_decode_prep_plan_and_anchors_kernel[(bsz, 2)](
        query,
        gate_sig,
        k_pages,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        gate_sig.stride(0),
        gate_sig.stride(1),
        gate_sig.stride(2),
        k_pages.stride(0),
        k_pages.stride(1),
        k_pages.stride(2),
        k_pages.stride(3),
        block_table,
        block_table.stride(0),
        seq_lens,
        w_head_32,
        scratch.plan_buf,
        scratch.head_shift,
        scratch.ag_bias,
        K_TOPK_MAX=k_topk,
        BUDGET_CAP=int(budget_cap) if budget_cap is not None else 0,
        USE_RATIO=(budget_ratio is not None),
        BUDGET_RATIO=float(budget_ratio) if budget_ratio is not None else 0.0,
        FRAC_MIN_BUDGET=int(frac_min_budget),
        FRAC_HARD_CAP=int(frac_hard_cap),
        FINE16_THRESH=int(fine16_thresh),
        IS_HNSAR=is_hnsar,
        SM_SCALE=_SM_SCALE,
        num_warps=4,
    )

    # 2b. Direct-block_table router scoring:
    scores_stride_g = scratch.max_blocks
    ag_stride_g = scratch.max_blk64
    if not is_hnsar:
        block_p = 32
        n_tiles = triton.cdiv(max_blocks, block_p)
        _triton_direct_bt_score_quest_kernel[(bsz, 2, n_tiles)](
            query,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            block_table,
            block_table.stride(0),
            seq_lens,
            scratch.plan_buf,
            scratch.head_shift,
            summary_cache.page_k_min,
            summary_cache.page_k_max,
            scratch.final_scores,
            scores_stride_g,
            max_blocks,
            BLOCK_P=block_p,
            SM_SCALE=_SM_SCALE,
            num_warps=4,
        )
    else:
        assert hnsar_pack is not None
        assert (
            scratch.v_max_buf is not None
            and scratch.v_min_buf is not None
            and scratch.v_avg_buf is not None
            and scratch.quest_buf is not None
            and scratch.ag_buf is not None
            and scratch.zstat_buf is not None
        )
        # Fused zero-alloc folded AttnGate query vectors (early-exits immediately if dense):
        _triton_hnsar_fold_v_kernel[(bsz, 32)](
            query,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            scratch.plan_buf,
            hnsar_pack["w_q_32"],
            hnsar_pack["w_k_scaled_t"],
            scratch.v_max_buf,
            scratch.v_min_buf,
            scratch.v_avg_buf,
            num_warps=4,
        )

        max_blk64 = max(1, (max_blocks + 3) // 4)
        n_blk_tiles = triton.cdiv(max_blocks, 64)
        _triton_direct_bt_score_hnsar_kernel[(bsz, 2, n_blk_tiles)](
            query,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            scratch.v_max_buf,
            scratch.v_min_buf,
            scratch.v_avg_buf,
            block_table,
            block_table.stride(0),
            seq_lens,
            scratch.plan_buf,
            scratch.head_shift,
            scratch.ag_bias,
            summary_cache.page_k_min,
            summary_cache.page_k_max,
            summary_cache.page_k_avg,
            scratch.quest_buf,
            scratch.ag_buf,
            scratch.final_scores,
            scores_stride_g,
            ag_stride_g,
            max_blocks,
            max_blk64,
            SM_SCALE=_SM_SCALE,
            num_warps=4,
        )

        # Two-pass exact z-score stats + hybrid fine16 finalize (instant early-exit if dense or block64):
        _triton_hnsar_zscore_stats_kernel[(bsz, 2)](
            seq_lens,
            scratch.plan_buf,
            scratch.quest_buf,
            scratch.ag_buf,
            scratch.zstat_buf,
            scores_stride_g,
            ag_stride_g,
            BLOCK_R=512,
            num_warps=4,
        )
        n_fin_tiles = triton.cdiv(max_blocks, 256)
        _triton_hnsar_hybrid_finalize_kernel[(bsz, 2, n_fin_tiles)](
            seq_lens,
            scratch.plan_buf,
            scratch.quest_buf,
            scratch.ag_buf,
            scratch.zstat_buf,
            scratch.final_scores,
            scores_stride_g,
            ag_stride_g,
            max_blocks,
            BLOCK_F=256,
            num_warps=4,
        )

    # 2c. Static-shape top-k page selection (`[B, 2, k_topk]`):
    scores_view = scratch.final_scores[:bsz, :, :max_blocks]
    _, sel_logical = torch.topk(scores_view, k=k_topk, dim=-1, largest=True, sorted=True)

    # 3a & 3b. Zero-copy Split-K paged sparse GQA flash-decode + exact LSE reduction:
    num_splits = scratch.num_splits
    _triton_paged_sparse_gqa_splitk_kernel[(bsz, 2, num_splits)](
        query,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_pages,
        v_pages,
        k_pages.stride(0),
        k_pages.stride(1),
        k_pages.stride(2),
        k_pages.stride(3),
        v_pages.stride(0),
        v_pages.stride(1),
        v_pages.stride(2),
        v_pages.stride(3),
        block_table,
        block_table.stride(0),
        seq_lens,
        scratch.plan_buf,
        sel_logical,
        sel_logical.stride(0),
        sel_logical.stride(1),
        scratch.part_o,
        scratch.part_lse,
        NUM_SPLITS=num_splits,
        SM_SCALE=_SM_SCALE,
        num_warps=4,
    )

    u_slc_target = scratch.u_slc_buf if is_hnsar else scratch.dummy_f32
    lse_slc_target = scratch.lse_slc_buf if is_hnsar else scratch.dummy_f32
    assert u_slc_target is not None and lse_slc_target is not None
    _triton_paged_sparse_gqa_combine_kernel[(bsz, 2)](
        scratch.part_o,
        scratch.part_lse,
        seq_lens,
        scratch.plan_buf,
        delta_lh_32,
        u_slc_target,
        lse_slc_target,
        output,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        NUM_SPLITS=num_splits,
        IS_HNSAR=is_hnsar,
        IS_CALIBRATED=is_calibrated,
        SCALE_LOG_N_REM=scale_log_n_rem,
        num_warps=4,
    )

    if not is_hnsar:
        return

    # 4a, 4b, 4c. H-NSAR disjoint cmp pyramid + Online-LSE fusion (early-exits immediately if dense!):
    assert hnsar_pack is not None
    assert (
        scratch.sel_blk64_cnt is not None
        and scratch.cmp_part_o is not None
        and scratch.cmp_part_lse is not None
        and scratch.cmp_part_nrem is not None
        and scratch.u_slc_buf is not None
        and scratch.lse_slc_buf is not None
    )
    max_blk64 = scratch.max_blk64
    cmp_splits = scratch.cmp_splits
    is_online_lse = hnsar_pack["fusion_mode"] == "online_lse"

    _triton_hnsar_count_rem64_kernel[(bsz, 2)](
        seq_lens,
        scratch.plan_buf,
        sel_logical,
        sel_logical.stride(0),
        sel_logical.stride(1),
        scratch.sel_blk64_cnt,
        max_blk64,
        BLOCK_Z=256,
        num_warps=4,
    )

    alpha_ptr = (
        hnsar_pack["alpha_cmp_32"] if is_online_lse else scratch.dummy_f32
    )
    _triton_hnsar_cmp_splitk_kernel[(bsz, 2, cmp_splits)](
        query,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        block_table,
        block_table.stride(0),
        seq_lens,
        scratch.plan_buf,
        scratch.sel_blk64_cnt,
        summary_cache.page_k_cmp16,
        summary_cache.page_v_cmp16,
        summary_cache.page_dma_lse16,
        alpha_ptr,
        scratch.cmp_part_o,
        scratch.cmp_part_lse,
        scratch.cmp_part_nrem,
        max_blk64,
        CMP_SPLITS=cmp_splits,
        IS_ONLINE_LSE=is_online_lse,
        SM_SCALE=_SM_SCALE,
        num_warps=4,
    )

    if is_online_lse:
        d_or_b = hnsar_pack["delta_lh"]
        wq_or_sq = hnsar_pack["w_psi_q"]
        wg_or_sg = hnsar_pack["w_psi_g"]
        nbc = scratch.dummy_f32
        wcq = scratch.dummy_f32
        wcg = scratch.dummy_f32
    else:
        d_or_b = hnsar_pack["nsa_b_slc"]
        wq_or_sq = hnsar_pack["nsa_w_slc_q"]
        wg_or_sg = hnsar_pack["nsa_w_slc_g"]
        nbc = hnsar_pack["nsa_b_cmp"]
        wcq = hnsar_pack["nsa_w_cmp_q"]
        wcg = hnsar_pack["nsa_w_cmp_g"]

    _triton_hnsar_online_lse_fuse_kernel[(bsz, 2)](
        query,
        gate_sig,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        gate_sig.stride(0),
        gate_sig.stride(1),
        gate_sig.stride(2),
        seq_lens,
        scratch.plan_buf,
        scratch.u_slc_buf,
        scratch.lse_slc_buf,
        scratch.cmp_part_o,
        scratch.cmp_part_lse,
        scratch.cmp_part_nrem,
        d_or_b,
        wq_or_sq,
        wg_or_sg,
        nbc,
        wcq,
        wcg,
        output,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        CMP_SPLITS=cmp_splits,
        IS_ONLINE_LSE=is_online_lse,
        num_warps=4,
    )
