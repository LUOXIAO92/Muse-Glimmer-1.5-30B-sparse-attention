"""Zero-copy Triton paged block-sparse prefill, O(chunk) summary, paged XAttention, and cmp fusion kernels.

Designed for the 13 Global NoPE (`32Q:2KV`, `16:1` GQA, `head_dim=128`, `block_size=16`) layers
of ``Muse-Glimmer-1.5-30B-NVFP4`` inside ``vLLM V1`` chunked prefill with Automatic Prefix Caching:
  * **Arbitrary Alignment, Zero Fallback**: handles ANY ``q_offset`` (including ``q_offset = 16``
    from APC chat-header prefix hits), ANY ``q_len``, and ANY ``seq_len`` (even ``% 64 != 0`` or
    ``% 16 != 0``) purely on GPU with zero Python block loops and zero FlashInfer BSR CPU plan().
  * **Zero-Copy Paged Execution**: reads ONLY the selected ``64``-token key blocks directly in-place
    from ``vLLM``'s physical ``k_pages`` / ``v_pages`` via ``req_blocks`` (`0` bytes of full-history
    KV gather copy).
  * **O(chunk) Summary & Block64 Cache Pipeline**: updates ``page_k_min/max/avg (bf16)``,
    ``page_k_cmp16/v_cmp16/dma_lse16``, and ``phys3``-keyed ``block64`` summaries
    (``blk64_k_gate``, ``blk64_k_cmp``, ``blk64_v_cmp`` with int32x3 ``(phys0, phys1, phys2)`` tag)
    strictly on touched pages/blocks with zero host-device synchronizations.
  * **Zero-Copy Paged XAttention & Fused Triton ``cmp`` Online-LSE Merge**: eliminates full
    ``k_seq`` materialization and massive FP32 ``[2, 16, T, N_cmp]`` einsum intermediates.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

_SM_SCALE: float = 128.0**-0.5
_LOG2E: float = 1.4426950408889634
_LN2: float = math.log(2.0)
_SM_SCALE_LOG2: float = _SM_SCALE * _LOG2E


# ==============================================================================
# Kernel P1: O(chunk) Triton Paged Summary + H-NSAR cmp16 Update
# ==============================================================================


@triton.jit
def _triton_prefill_update_req_pages_kernel(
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
    p_start,
    s_len,
    page_k_min_ptr,
    page_k_max_ptr,
    page_k_avg_ptr,
    page_k_cmp16_ptr,
    page_v_cmp16_ptr,
    page_dma_lse16_ptr,
    page_cmp_quad_ptr,
    blk64_tag_ptr,
    e_intra_k_ptr,
    e_intra_v_ptr,
    w_dma_ptr,
    wk1_t_ptr,
    wk2_t_ptr,
    wv1_t_ptr,
    wv2_t_ptr,
    HAS_HNSAR: tl.constexpr,
    ONLY_IF_DIRTY: tl.constexpr,
):
    """Update page_k_min/max/avg (BF16) and quadrant-aware cmp16 over logical pages `[p_start, p_end)`."""
    lp = p_start + tl.program_id(0)
    g = tl.program_id(1)

    phys = tl.load(bt_ptr + lp).to(tl.int64)
    if phys < 0:
        return

    valid_toks = tl.minimum(16, s_len - lp * 16)
    if valid_toks <= 0:
        return

    quad = lp & 3
    if ONLY_IF_DIRTY and HAS_HNSAR:
        cached_q = tl.load(page_cmp_quad_ptr + phys * 2 + g).to(tl.int32)
        if (valid_toks == 16) and (cached_q == quad):
            return

    p_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    valid_p = p_offs < valid_toks

    k_tile = tl.load(
        k_ptr
        + phys * sk_b
        + g * sk_h
        + p_offs[:, None] * sk_p
        + d_offs[None, :] * sk_d,
        mask=valid_p[:, None],
        other=0.0,
    ).to(tl.float32)

    pg_base = (phys * 2 + g) * 128 + d_offs
    if not ONLY_IF_DIRTY:
        k_min = tl.min(tl.where(valid_p[:, None], k_tile, float("inf")), axis=0)
        k_max = tl.max(tl.where(valid_p[:, None], k_tile, float("-inf")), axis=0)
        tl.store(page_k_min_ptr + pg_base, k_min.to(tl.bfloat16))
        tl.store(page_k_max_ptr + pg_base, k_max.to(tl.bfloat16))
        if HAS_HNSAR:
            k_avg = (
                tl.sum(tl.where(valid_p[:, None], k_tile, 0.0), axis=0)
                / valid_toks.to(tl.float32)
            )
            tl.store(page_k_avg_ptr + pg_base, k_avg.to(tl.bfloat16))
            # Invalidate any stale phys3-keyed block64 cache entry on this physical block:
            tl.store(blk64_tag_ptr + (phys * 2 + g) * 3 + 0, -1)

    if not HAS_HNSAR:
        return

    if valid_toks < 16:
        tl.store(page_cmp_quad_ptr + phys * 2 + g, -1)
        return

    v_tile = tl.load(
        v_ptr
        + phys * sv_b
        + g * sv_h
        + p_offs[:, None] * sv_p
        + d_offs[None, :] * sv_d,
        mask=valid_p[:, None],
        other=0.0,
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
    tl.store(page_dma_lse16_ptr + phys * 2 + g, lse16)
    tl.store(page_cmp_quad_ptr + phys * 2 + g, quad.to(tl.int8))


# ==============================================================================
# Kernel P2: O(chunk) + Fast Tag-Check Block64 Cache Builder (Keyed on phys3!)
# ==============================================================================


@triton.jit
def _triton_prefill_update_req_blk64_kernel(
    bt_ptr,
    n_full_blk64,
    b64_force_start,
    page_k_min_ptr,
    page_k_max_ptr,
    page_k_avg_ptr,
    page_k_cmp16_ptr,
    page_v_cmp16_ptr,
    page_dma_lse16_ptr,
    w_k_ptr,
    blk64_k_gate_ptr,
    blk64_k_cmp_ptr,
    blk64_v_cmp_ptr,
    blk64_tag_ptr,
    BLOCK_B: tl.constexpr,
):
    """Build `phys3`-keyed BF16 `(blk64_k_gate, blk64_k_cmp, blk64_v_cmp)` with `(phys0,phys1,phys2)` tag.

    Tiles strictly before `b64_force_start` whose validity tags already match exit in 2 instructions,
    making per-chunk cost strictly `O(chunk_tokens)` while remaining 100% safe under APC prefix trees.
    """
    tile_id = tl.program_id(0)
    g = tl.program_id(1)

    b_offs = tile_id * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = b_offs < n_full_blk64

    p0_log = b_offs * 4
    phys0 = tl.load(bt_ptr + p0_log + 0, mask=in_b, other=0).to(tl.int64)
    phys1 = tl.load(bt_ptr + p0_log + 1, mask=in_b, other=0).to(tl.int64)
    phys2 = tl.load(bt_ptr + p0_log + 2, mask=in_b, other=0).to(tl.int64)
    phys3 = tl.load(bt_ptr + p0_log + 3, mask=in_b, other=0).to(tl.int64)

    tag_base = (phys3 * 2 + g) * 3
    t0 = tl.load(blk64_tag_ptr + tag_base + 0, mask=in_b, other=-1).to(tl.int64)
    t1 = tl.load(blk64_tag_ptr + tag_base + 1, mask=in_b, other=-1).to(tl.int64)
    t2 = tl.load(blk64_tag_ptr + tag_base + 2, mask=in_b, other=-1).to(tl.int64)

    tag_ok = (t0 == phys0) & (t1 == phys1) & (t2 == phys2)
    need_work = in_b & ((b_offs >= b64_force_start) | (~tag_ok))
    if tl.max(need_work.to(tl.int32), axis=0) == 0:
        return

    d_offs = tl.arange(0, 128)
    f_offs = tl.arange(0, 64)
    m2d = need_work[:, None]

    # 1. Merge 4 pages -> exact Block-64 [Max64, Min64, Avg64] -> k_gate64 (BF16):
    ptr0 = (phys0[:, None] * 2 + g) * 128 + d_offs[None, :]
    ptr1 = (phys1[:, None] * 2 + g) * 128 + d_offs[None, :]
    ptr2 = (phys2[:, None] * 2 + g) * 128 + d_offs[None, :]
    ptr3 = (phys3[:, None] * 2 + g) * 128 + d_offs[None, :]

    kmax0 = tl.load(page_k_max_ptr + ptr0, mask=m2d, other=0.0).to(tl.float32)
    kmax1 = tl.load(page_k_max_ptr + ptr1, mask=m2d, other=0.0).to(tl.float32)
    kmax2 = tl.load(page_k_max_ptr + ptr2, mask=m2d, other=0.0).to(tl.float32)
    kmax3 = tl.load(page_k_max_ptr + ptr3, mask=m2d, other=0.0).to(tl.float32)
    blk_max = tl.maximum(tl.maximum(kmax0, kmax1), tl.maximum(kmax2, kmax3))

    kmin0 = tl.load(page_k_min_ptr + ptr0, mask=m2d, other=0.0).to(tl.float32)
    kmin1 = tl.load(page_k_min_ptr + ptr1, mask=m2d, other=0.0).to(tl.float32)
    kmin2 = tl.load(page_k_min_ptr + ptr2, mask=m2d, other=0.0).to(tl.float32)
    kmin3 = tl.load(page_k_min_ptr + ptr3, mask=m2d, other=0.0).to(tl.float32)
    blk_min = tl.minimum(tl.minimum(kmin0, kmin1), tl.minimum(kmin2, kmin3))

    kavg0 = tl.load(page_k_avg_ptr + ptr0, mask=m2d, other=0.0).to(tl.float32)
    kavg1 = tl.load(page_k_avg_ptr + ptr1, mask=m2d, other=0.0).to(tl.float32)
    kavg2 = tl.load(page_k_avg_ptr + ptr2, mask=m2d, other=0.0).to(tl.float32)
    kavg3 = tl.load(page_k_avg_ptr + ptr3, mask=m2d, other=0.0).to(tl.float32)
    blk_avg = (kavg0 + kavg1 + kavg2 + kavg3) * 0.25

    wk_base = g * 384 * 64
    wk_max = tl.load(w_k_ptr + wk_base + d_offs[:, None] * 64 + f_offs[None, :])
    k_gate = tl.dot(blk_max, wk_max, input_precision="ieee")
    wk_min = tl.load(w_k_ptr + wk_base + (128 + d_offs[:, None]) * 64 + f_offs[None, :])
    k_gate += tl.dot(blk_min, wk_min, input_precision="ieee")
    wk_avg = tl.load(w_k_ptr + wk_base + (256 + d_offs[:, None]) * 64 + f_offs[None, :])
    k_gate += tl.dot(blk_avg, wk_avg, input_precision="ieee")
    kg_ptrs = (phys3[:, None] * 2 + g) * 64 + f_offs[None, :]
    tl.store(blk64_k_gate_ptr + kg_ptrs, k_gate.to(tl.bfloat16), mask=m2d)

    # 2. Exact 4-page DMA log-partition merge -> blk64_k_cmp, blk64_v_cmp (BF16):
    l0 = tl.load(page_dma_lse16_ptr + phys0 * 2 + g, mask=need_work, other=0.0).to(tl.float32)
    l1 = tl.load(page_dma_lse16_ptr + phys1 * 2 + g, mask=need_work, other=0.0).to(tl.float32)
    l2 = tl.load(page_dma_lse16_ptr + phys2 * 2 + g, mask=need_work, other=0.0).to(tl.float32)
    l3 = tl.load(page_dma_lse16_ptr + phys3 * 2 + g, mask=need_work, other=0.0).to(tl.float32)

    m4 = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
    e0 = tl.exp(l0 - m4)
    e1 = tl.exp(l1 - m4)
    e2 = tl.exp(l2 - m4)
    e3 = tl.exp(l3 - m4)
    inv_e = tl.where(need_work, 1.0 / (e0 + e1 + e2 + e3), 0.0)
    w0 = e0 * inv_e
    w1 = e1 * inv_e
    w2 = e2 * inv_e
    w3 = e3 * inv_e

    kc0 = tl.load(page_k_cmp16_ptr + ptr0, mask=m2d, other=0.0).to(tl.float32)
    kc1 = tl.load(page_k_cmp16_ptr + ptr1, mask=m2d, other=0.0).to(tl.float32)
    kc2 = tl.load(page_k_cmp16_ptr + ptr2, mask=m2d, other=0.0).to(tl.float32)
    kc3 = tl.load(page_k_cmp16_ptr + ptr3, mask=m2d, other=0.0).to(tl.float32)
    k_cmp64 = w0[:, None] * kc0 + w1[:, None] * kc1 + w2[:, None] * kc2 + w3[:, None] * kc3

    vc0 = tl.load(page_v_cmp16_ptr + ptr0, mask=m2d, other=0.0).to(tl.float32)
    vc1 = tl.load(page_v_cmp16_ptr + ptr1, mask=m2d, other=0.0).to(tl.float32)
    vc2 = tl.load(page_v_cmp16_ptr + ptr2, mask=m2d, other=0.0).to(tl.float32)
    vc3 = tl.load(page_v_cmp16_ptr + ptr3, mask=m2d, other=0.0).to(tl.float32)
    v_cmp64 = w0[:, None] * vc0 + w1[:, None] * vc1 + w2[:, None] * vc2 + w3[:, None] * vc3

    tl.store(blk64_k_cmp_ptr + ptr3, k_cmp64.to(tl.bfloat16), mask=m2d)
    tl.store(blk64_v_cmp_ptr + ptr3, v_cmp64.to(tl.bfloat16), mask=m2d)

    tl.store(blk64_tag_ptr + tag_base + 0, phys0.to(tl.int32), mask=need_work)
    tl.store(blk64_tag_ptr + tag_base + 1, phys1.to(tl.int32), mask=need_work)
    tl.store(blk64_tag_ptr + tag_base + 2, phys2.to(tl.int32), mask=need_work)


# ==============================================================================
# Kernel P3: Zero-Sync GPU Boolean Block-Mask Compactor (`blk_mask_2kv -> sel_kb`)
# ==============================================================================


@triton.jit
def _triton_compact_block_mask_kernel(
    mask_ptr,
    sm_g,
    sm_r,
    sm_k,
    sel_kb_ptr,
    sel_cnt_ptr,
    nb,
    max_sel_kb,
    mb,
    BLOCK_K: tl.constexpr,
):
    """Compact `[2, mb, nb]` bool mask into `(sel_kb [2, mb, max_sel_kb], sel_cnt [2, mb])` with 0 sync."""
    g = tl.program_id(0)
    r = tl.program_id(1)

    row_base = g * sm_g + r * sm_r
    out_base = (g * mb + r) * max_sel_kb
    offs = tl.arange(0, BLOCK_K)
    cnt = 0

    for k0 in range(0, nb, BLOCK_K):
        k_idx = k0 + offs
        in_nb = k_idx < nb
        m_val = tl.load(mask_ptr + row_base + k_idx * sm_k, mask=in_nb, other=0) != 0
        m_i = m_val.to(tl.int32)
        cs = tl.cumsum(m_i, axis=0)
        out_pos = cnt + cs - 1
        tl.store(
            sel_kb_ptr + out_base + out_pos,
            k_idx.to(tl.int32),
            mask=m_val & (out_pos < max_sel_kb),
        )
        cnt += tl.sum(m_i, axis=0)

    tl.store(sel_cnt_ptr + g * mb + r, tl.minimum(cnt, max_sel_kb))


# ==============================================================================
# Kernel P4: Zero-Copy Triton Paged Block-Sparse Flash-Prefill (`GQA 16:1`)
# ==============================================================================


@triton.jit
def _triton_paged_block_sparse_prefill_kernel(
    q_ptr,
    sq_t,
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
    sel_kb_ptr,
    sel_cnt_ptr,
    u_out_ptr,
    su_t,
    su_h,
    su_d,
    lse_out_ptr,
    sl_t,
    sl_h,
    q_len,
    seq_len,
    num_pages,
    q_offset,
    qb_start,
    mb,
    max_sel_kb,
    TOKENS_PER_CTA: tl.constexpr,
    SM_SCALE_LOG2: tl.constexpr,
    LN2: tl.constexpr,
):
    """Zero-copy GQA-packed (`TOKENS_PER_CTA x 16` Q rows) paged block-64 sparse Flash-Prefill.

    Handles ANY `q_offset` (including `q_offset = 16`), ANY `q_len`, and ANY `seq_len` directly
    from `vLLM`'s physical 16-token KV pages with zero intermediate KV gather copies.
    """
    g = tl.program_id(0)
    r = tl.program_id(1)
    sub = tl.program_id(2)

    qb_g = qb_start + r
    t0_glob = qb_g * 64 + sub * TOKENS_PER_CTA
    t1_glob = t0_glob + TOKENS_PER_CTA
    # Instant exit for padded left/right sub-tiles on unaligned chunk boundaries:
    if (t1_glob <= q_offset) or (t0_glob >= q_offset + q_len):
        return

    BLOCK_M: tl.constexpr = TOKENS_PER_CTA * 16
    m_offs = tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, 128)
    k_offs = tl.arange(0, 64)
    sub_p = k_offs >> 4
    intra = k_offs & 15

    tok_in_sub = m_offs >> 4
    h_in_g = m_offs & 15
    t_glob = t0_glob + tok_in_sub
    t_loc = t_glob - q_offset
    row_valid = (t_loc >= 0) & (t_loc < q_len)
    hq = g * 16 + h_in_g

    q_tile = tl.load(
        q_ptr + t_loc[:, None] * sq_t + hq[:, None] * sq_h + d_offs[None, :] * sq_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    cnt = tl.load(sel_cnt_ptr + g * mb + r).to(tl.int32)
    sel_base = (g * mb + r) * max_sel_kb

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

    for idx in range(0, cnt):
        kb = tl.load(sel_kb_ptr + sel_base + idx).to(tl.int32)
        if kb <= qb_g:
            log_p = kb * 4 + sub_p
            k_glob = kb * 64 + k_offs
            p_valid = log_p < num_pages
            tok_valid = p_valid & (k_glob < seq_len)
            phys = tl.load(bt_ptr + log_p, mask=p_valid, other=0).to(tl.int64)

            k_tile = tl.load(
                k_ptr
                + phys[:, None] * sk_b
                + g * sk_h
                + intra[:, None] * sk_p
                + d_offs[None, :] * sk_d,
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            v_tile = tl.load(
                v_ptr
                + phys[:, None] * sv_b
                + g * sv_h
                + intra[:, None] * sv_p
                + d_offs[None, :] * sv_d,
                mask=tok_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2

            # Skip per-token causal/bounds mask on strictly-past full blocks (~99% of tiles!):
            if (kb == qb_g) or ((kb + 1) * 64 > seq_len):
                qk = tl.where(
                    (k_glob[None, :] <= t_glob[:, None]) & (k_glob[None, :] < seq_len),
                    qk,
                    float("-inf"),
                )

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.math.exp2(m_i - m_safe), 0.0)
            p_exp = tl.where(
                qk > -1.0e30, tl.math.exp2(qk - m_safe[:, None]), 0.0
            )

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p_exp.to(tl.bfloat16), v_tile
            ).to(tl.float32)
            m_i = m_new

    has_val = l_i > 0.0
    lse_nat = tl.where(
        has_val,
        (m_i + tl.math.log2(tl.where(has_val, l_i, 1.0))) * LN2,
        float("-inf"),
    )
    inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_i, 1.0), 0.0)
    o_tile = (acc * inv_l[:, None]).to(tl.bfloat16)

    tl.store(
        u_out_ptr + t_loc[:, None] * su_t + hq[:, None] * su_h + d_offs[None, :] * su_d,
        o_tile,
        mask=row_valid[:, None],
    )
    tl.store(
        lse_out_ptr + t_loc * sl_t + hq * sl_h,
        lse_nat,
        mask=row_valid,
    )


# ==============================================================================
# Kernel P5: Zero-Copy Paged Strided-Antidiagonal XAttention Block Scorer
# ==============================================================================


@triton.jit
def _triton_xattention_paged_scores_kernel(
    q_ptr,
    sq_t,
    sq_h,
    sq_d,
    g_ptr,
    sg_t,
    sg_h,
    sg_d,
    k_ptr,
    sk_b,
    sk_h,
    sk_p,
    sk_d,
    bt_ptr,
    w_head_ptr,
    out_partial_ptr,
    q_len,
    seq_len,
    q_offset,
    qb_start,
    mb,
    nb,
    STRIDE: tl.constexpr,
    G_PER_BLK: tl.constexpr,
    BLOCK_KB: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_WHEAD: tl.constexpr,
    SM_SCALE: tl.constexpr,
    SM_SCALE_LOG2: tl.constexpr,
):
    """Exact zero-copy paged XAttention block scorer reading ONLY 1/STRIDE keys from `k_pages`."""
    g = tl.program_id(0)
    m = tl.program_id(1)
    a = tl.program_id(2)

    qb_g = qb_start + m
    ROWS: tl.constexpr = G_PER_BLK * 16
    row_offs = tl.arange(0, ROWS)
    d_offs = tl.arange(0, 128)

    g1 = row_offs >> 4
    h_in_g = row_offs & 15
    q_glob = qb_g * 64 + g1 * STRIDE + a
    q_loc = q_glob - q_offset
    q_valid = (q_loc >= 0) & (q_loc < q_len)
    hq = g * 16 + h_in_g

    if tl.max(q_valid.to(tl.int32), axis=0) == 0:
        return

    q_tile = tl.load(
        q_ptr + q_loc[:, None] * sq_t + hq[:, None] * sq_h + d_offs[None, :] * sq_d,
        mask=q_valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    if HAS_GATE:
        g_tile = tl.load(
            g_ptr + q_loc[:, None] * sg_t + hq[:, None] * sg_h + d_offs[None, :] * sg_d,
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        gamma = tl.sqrt(tl.sum(g_tile * g_tile, axis=1)) * SM_SCALE
    else:
        gamma = tl.full((ROWS,), 1.0, dtype=tl.float32)

    if HAS_WHEAD:
        w_h = tl.load(w_head_ptr + hq).to(tl.float32)
        w_gamma = tl.where(q_valid, w_h * gamma, 0.0)
    else:
        w_gamma = tl.where(q_valid, gamma, 0.0)

    n_offs = tl.arange(0, 64)
    kb_rel = n_offs // G_PER_BLK
    g2 = n_offs % G_PER_BLK
    k_res = STRIDE - 1 - a

    # Pass 1: exact online base-2 LSE per query row (zero logits materialization!):
    m_row = tl.full((ROWS,), float("-inf"), dtype=tl.float32)
    l_row = tl.zeros((ROWS,), dtype=tl.float32)
    max_kb_excl = tl.minimum(nb, qb_g + 1)

    for kb0 in range(0, max_kb_excl, BLOCK_KB):
        kb = kb0 + kb_rel
        k_glob = kb * 64 + g2 * STRIDE + k_res
        k_valid = (kb < max_kb_excl) & (k_glob < seq_len)
        log_p = k_glob >> 4
        intra = k_glob & 15
        phys = tl.load(bt_ptr + log_p, mask=k_valid, other=0).to(tl.int64)

        k_tile = tl.load(
            k_ptr
            + phys[:, None] * sk_b
            + g * sk_h
            + intra[:, None] * sk_p
            + d_offs[None, :] * sk_d,
            mask=k_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2
        c_valid = k_valid[None, :] & (k_glob[None, :] <= q_glob[:, None])
        qk = tl.where(c_valid, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_row, m_ij)
        m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
        alpha = tl.where(m_row > -1.0e30, tl.math.exp2(m_row - m_safe), 0.0)
        p_exp = tl.where(qk > -1.0e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        l_row = l_row * alpha + tl.sum(p_exp, axis=1)
        m_row = m_new

    has_any = l_row > 0.0
    lse_row = tl.where(
        has_any, m_row + tl.math.log2(tl.where(has_any, l_row, 1.0)), 0.0
    )
    w_eff = tl.where(has_any, w_gamma, 0.0)

    # Pass 2: weighted block-probability reduction directly into partial_scores[g, m, a, kb]:
    out_base = ((g * mb + m) * STRIDE + a) * nb
    kb_tile_offs = tl.arange(0, BLOCK_KB)

    for kb0 in range(0, max_kb_excl, BLOCK_KB):
        kb = kb0 + kb_rel
        k_glob = kb * 64 + g2 * STRIDE + k_res
        k_valid = (kb < max_kb_excl) & (k_glob < seq_len)
        log_p = k_glob >> 4
        intra = k_glob & 15
        phys = tl.load(bt_ptr + log_p, mask=k_valid, other=0).to(tl.int64)

        k_tile = tl.load(
            k_ptr
            + phys[:, None] * sk_b
            + g * sk_h
            + intra[:, None] * sk_p
            + d_offs[None, :] * sk_d,
            mask=k_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2
        c_valid = k_valid[None, :] & (k_glob[None, :] <= q_glob[:, None])
        probs = tl.where(c_valid, tl.math.exp2(qk - lse_row[:, None]), 0.0)

        # Sum over (h, g1) rows first -> [64], then sum over G_PER_BLK intra-block keys -> [BLOCK_KB]:
        col_sum = tl.sum(probs * w_eff[:, None], axis=0)  # [64]
        blk_sc = tl.sum(tl.reshape(col_sum, (BLOCK_KB, G_PER_BLK)), axis=1)
        kb_out = kb0 + kb_tile_offs
        tl.store(out_partial_ptr + out_base + kb_out, blk_sc, mask=kb_out < max_kb_excl)


# ==============================================================================
# Kernel P6: Fused Triton H-NSAR Prefill `cmp` + Online-LSE / NSA-Sigmoid Merge
# ==============================================================================


@triton.jit
def _triton_hnsar_prefill_cmp_fuse_kernel(
    q_ptr,
    sq_t,
    sq_h,
    sq_d,
    g_ptr,
    sg_t,
    sg_h,
    sg_d,
    u_slc_ptr,
    sus_t,
    sus_h,
    sus_d,
    lse_slc_ptr,
    sls_t,
    sls_h,
    k_cmp_ptr,
    v_cmp_ptr,
    skc_g,
    skc_n,
    skc_d,
    svc_g,
    svc_n,
    svc_d,
    n_rem_ptr,
    sn_g,
    sn_r,
    sn_c,
    alpha_cmp_ptr,
    delta_or_bslc_ptr,
    w_psi_q_or_slc_q_ptr,
    w_psi_g_or_slc_g_ptr,
    nsa_b_cmp_ptr,
    nsa_w_cmp_q_ptr,
    nsa_w_cmp_g_ptr,
    u_out_ptr,
    suo_t,
    suo_h,
    suo_d,
    q_len,
    q_offset,
    qb_start,
    n_cmp,
    grp_m,
    slc_cap_f,
    TOKENS_PER_CTA: tl.constexpr,
    IS_ONLINE_LSE: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Fused BF16 TensorCore `cmp` Flash-Prefill + Convex Online-LSE merge (zero 268 MB FP32 intermediates)."""
    g = tl.program_id(0)
    r = tl.program_id(1)
    sub = tl.program_id(2)

    qb_g = qb_start + r
    t0_glob = qb_g * 64 + sub * TOKENS_PER_CTA
    t1_glob = t0_glob + TOKENS_PER_CTA
    if (t1_glob <= q_offset) or (t0_glob >= q_offset + q_len):
        return

    BLOCK_M: tl.constexpr = TOKENS_PER_CTA * 16
    m_offs = tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, 128)
    c_tile = tl.arange(0, 64)

    tok_in_sub = m_offs >> 4
    h_in_g = m_offs & 15
    t_glob = t0_glob + tok_in_sub
    t_loc = t_glob - q_offset
    row_valid = (t_loc >= 0) & (t_loc < q_len)
    hq = g * 16 + h_in_g

    u_slc = tl.load(
        u_slc_ptr + t_loc[:, None] * sus_t + hq[:, None] * sus_h + d_offs[None, :] * sus_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.float32)

    max_c = tl.minimum(n_cmp, qb_g // grp_m)
    nrem_base = g * sn_g + r * sn_r

    if IS_ONLINE_LSE and (max_c <= 0):
        tl.store(
            u_out_ptr + t_loc[:, None] * suo_t + hq[:, None] * suo_h + d_offs[None, :] * suo_d,
            u_slc.to(tl.bfloat16),
            mask=row_valid[:, None],
        )
        return

    q_bf16 = tl.load(
        q_ptr + t_loc[:, None] * sq_t + hq[:, None] * sq_h + d_offs[None, :] * sq_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    if IS_ONLINE_LSE:
        alpha_row = tl.load(alpha_cmp_ptr + hq).to(tl.float32)
    else:
        alpha_row = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

    m_c = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_c = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    total_n_rem = 0.0

    for c0 in range(0, max_c, 64):
        c_idx = c0 + c_tile
        in_c = c_idx < max_c
        n_rem_64 = tl.load(
            n_rem_ptr + nrem_base + c_idx * sn_c, mask=in_c, other=0
        ).to(tl.int32)
        if tl.max(n_rem_64, axis=0) > 0:
            has_rem_c = n_rem_64 > 0
            n_rem_f = tl.where(has_rem_c, n_rem_64.to(tl.float32), 0.0)
            total_n_rem += tl.sum(n_rem_f, axis=0)

            k_c = tl.load(
                k_cmp_ptr + g * skc_g + c_idx[:, None] * skc_n + d_offs[None, :] * skc_d,
                mask=has_rem_c[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            v_c = tl.load(
                v_cmp_ptr + g * svc_g + c_idx[:, None] * svc_n + d_offs[None, :] * svc_d,
                mask=has_rem_c[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            raw_dots = tl.dot(q_bf16, tl.trans(k_c)).to(tl.float32) * SM_SCALE
            log_nrem = tl.log(tl.maximum(n_rem_f, 1.0))
            sc = tl.where(
                has_rem_c[None, :],
                alpha_row[:, None] * raw_dots + log_nrem[None, :],
                float("-inf"),
            )

            m_ij = tl.max(sc, axis=1)
            m_new = tl.maximum(m_c, m_ij)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            a_old = tl.where(m_c > -1.0e30, tl.exp(m_c - m_safe), 0.0)
            p_exp = tl.where(sc > -1.0e30, tl.exp(sc - m_safe[:, None]), 0.0)
            l_c = l_c * a_old + tl.sum(p_exp, axis=1)
            acc_c = acc_c * a_old[:, None] + tl.dot(
                p_exp.to(tl.bfloat16), v_c
            ).to(tl.float32)
            m_c = m_new

    if IS_ONLINE_LSE and (total_n_rem <= 0.0):
        tl.store(
            u_out_ptr + t_loc[:, None] * suo_t + hq[:, None] * suo_h + d_offs[None, :] * suo_d,
            u_slc.to(tl.bfloat16),
            mask=row_valid[:, None],
        )
        return

    has_rem = (total_n_rem > 0.0) & (l_c > 0.0)
    lse_cmp = tl.where(
        has_rem, m_c + tl.log(tl.where(has_rem, l_c, 1.0)), float("-inf")
    )
    inv_lc = tl.where(has_rem, 1.0 / tl.where(has_rem, l_c, 1.0), 0.0)
    u_cmp = acc_c * inv_lc[:, None]

    q_f = q_bf16.to(tl.float32)
    g_f = tl.load(
        g_ptr + t_loc[:, None] * sg_t + hq[:, None] * sg_h + d_offs[None, :] * sg_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.float32)

    w_ptrs = hq[:, None] * 128 + d_offs[None, :]
    if IS_ONLINE_LSE:
        lse_slc = tl.load(
            lse_slc_ptr + t_loc * sls_t + hq * sls_h, mask=row_valid, other=0.0
        ).to(tl.float32)
        scale_rem = tl.minimum(1.0, slc_cap_f / tl.maximum(1.0, total_n_rem))
        log_scale_rem = tl.log(tl.maximum(scale_rem, 1.0e-12))

        delta_h = tl.load(delta_or_bslc_ptr + hq).to(tl.float32)
        w_pq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs).to(tl.float32)
        w_pg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs).to(tl.float32)
        psi = delta_h + tl.sum(q_f * w_pq, axis=1) + tl.sum(g_f * w_pg, axis=1)
        merge_logit = lse_cmp + log_scale_rem + psi - lse_slc
        lam_cmp = tl.where(has_rem, tl.sigmoid(merge_logit), 0.0)
        lam_slc = 1.0 - lam_cmp
    else:
        b_slc = tl.load(delta_or_bslc_ptr + hq).to(tl.float32)
        w_sq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs).to(tl.float32)
        w_sg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs).to(tl.float32)
        lam_slc = tl.sigmoid(
            b_slc + tl.sum(q_f * w_sq, axis=1) + tl.sum(g_f * w_sg, axis=1)
        )
        b_cmp = tl.load(nsa_b_cmp_ptr + hq).to(tl.float32)
        w_cq = tl.load(nsa_w_cmp_q_ptr + w_ptrs).to(tl.float32)
        w_cg = tl.load(nsa_w_cmp_g_ptr + w_ptrs).to(tl.float32)
        g_cmp = tl.sigmoid(
            b_cmp + tl.sum(q_f * w_cq, axis=1) + tl.sum(g_f * w_cg, axis=1)
        )
        lam_cmp = tl.where(has_rem, g_cmp, 0.0)

    u_fused = lam_slc[:, None] * u_slc + lam_cmp[:, None] * u_cmp
    tl.store(
        u_out_ptr + t_loc[:, None] * suo_t + hq[:, None] * suo_h + d_offs[None, :] * suo_d,
        u_fused.to(tl.bfloat16),
        mask=row_valid[:, None],
    )


# ==============================================================================
# Python Launch Wrappers
# ==============================================================================


def triton_update_prefill_req_summaries(
    *,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    req_blocks: torch.Tensor,
    p_start: int,
    seq_len: int,
    summary_cache: Any,
    hnsar_pack: dict[str, Any] | None,
    only_if_dirty: bool = False,
) -> None:
    """Update page summaries (+ `cmp16` + `phys3`-keyed `blk64`) in `O(chunk)` via Triton."""
    num_pages = (seq_len + 15) // 16
    p0 = max(0, min(int(p_start), num_pages))
    n_pages = num_pages - p0
    has_hnsar = hnsar_pack is not None and summary_cache.need_hnsar_cmp

    if n_pages > 0:
        if has_hnsar:
            assert hnsar_pack is not None
            _triton_prefill_update_req_pages_kernel[(n_pages, 2)](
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
                req_blocks,
                p0,
                seq_len,
                summary_cache.page_k_min,
                summary_cache.page_k_max,
                summary_cache.page_k_avg,
                summary_cache.page_k_cmp16,
                summary_cache.page_v_cmp16,
                summary_cache.page_dma_lse16,
                summary_cache.page_cmp_quadrant,
                summary_cache.blk64_tag,
                hnsar_pack["e_intra_k"],
                hnsar_pack["e_intra_v"],
                hnsar_pack["w_dma"],
                hnsar_pack["wk1_t"],
                hnsar_pack["wk2_t"],
                hnsar_pack["wv1_t"],
                hnsar_pack["wv2_t"],
                HAS_HNSAR=True,
                ONLY_IF_DIRTY=only_if_dirty,
                num_warps=4,
            )
        else:
            d_bf16 = summary_cache.page_k_min
            d_f32 = summary_cache._dummy_f32
            d_i8 = summary_cache._dummy_i8
            d_i32 = summary_cache._dummy_i32
            _triton_prefill_update_req_pages_kernel[(n_pages, 2)](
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
                req_blocks,
                p0,
                seq_len,
                summary_cache.page_k_min,
                summary_cache.page_k_max,
                d_bf16,
                d_bf16,
                d_bf16,
                d_f32,
                d_i8,
                d_i32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                HAS_HNSAR=False,
                ONLY_IF_DIRTY=False,
                num_warps=4,
            )

    if has_hnsar:
        assert hnsar_pack is not None
        n_full_blk64 = seq_len // 64
        if n_full_blk64 > 0:
            b64_force_start = n_full_blk64 if only_if_dirty else (p0 // 4)
            block_b = 16
            n_tiles = triton.cdiv(n_full_blk64, block_b)
            _triton_prefill_update_req_blk64_kernel[(n_tiles, 2)](
                req_blocks,
                n_full_blk64,
                b64_force_start,
                summary_cache.page_k_min,
                summary_cache.page_k_max,
                summary_cache.page_k_avg,
                summary_cache.page_k_cmp16,
                summary_cache.page_v_cmp16,
                summary_cache.page_dma_lse16,
                hnsar_pack["w_k_f"],
                summary_cache.blk64_k_gate,
                summary_cache.blk64_k_cmp,
                summary_cache.blk64_v_cmp,
                summary_cache.blk64_tag,
                BLOCK_B=block_b,
                num_warps=4,
                num_stages=1,
            )


def run_triton_paged_block_sparse_prefill(
    *,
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
    """Execute zero-copy Triton paged block-sparse prefill returning `(u_thd [q_len, 32, 128], lse_th [q_len, 32])`."""
    q_len = int(q_thd.shape[0])
    device = q_thd.device
    mask_2mn = blk_mask_2kv[0].contiguous()  # [2, mb, nb]
    mb = int(mask_2mn.shape[1])
    nb = int(mask_2mn.shape[2])
    k_cap = max(1, min(int(max_sel_kb), nb))
    num_pages = (seq_len + 15) // 16

    sel_kb = torch.empty((2, mb, k_cap), dtype=torch.int32, device=device)
    sel_cnt = torch.empty((2, mb), dtype=torch.int32, device=device)
    _triton_compact_block_mask_kernel[(2, mb)](
        mask_2mn,
        mask_2mn.stride(0),
        mask_2mn.stride(1),
        mask_2mn.stride(2),
        sel_kb,
        sel_cnt,
        nb,
        k_cap,
        mb,
        BLOCK_K=256,
        num_warps=4,
    )

    u_out = torch.empty((q_len, 32, 128), dtype=q_thd.dtype, device=device)
    lse_out = torch.empty((q_len, 32), dtype=torch.float32, device=device)

    tokens_per_cta = 4
    n_sub = 64 // tokens_per_cta  # 16
    _triton_paged_block_sparse_prefill_kernel[(2, mb, n_sub)](
        q_thd,
        q_thd.stride(0),
        q_thd.stride(1),
        q_thd.stride(2),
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
        req_blocks,
        sel_kb,
        sel_cnt,
        u_out,
        u_out.stride(0),
        u_out.stride(1),
        u_out.stride(2),
        lse_out,
        lse_out.stride(0),
        lse_out.stride(1),
        q_len,
        seq_len,
        num_pages,
        q_offset,
        qb_start,
        mb,
        k_cap,
        TOKENS_PER_CTA=tokens_per_cta,
        SM_SCALE_LOG2=_SM_SCALE_LOG2,
        LN2=_LN2,
        num_warps=4,
    )
    return u_out, lse_out


def run_triton_xattention_paged_scores(
    *,
    q_thd: torch.Tensor,
    gate_thd: torch.Tensor | None,
    k_pages: torch.Tensor,
    req_blocks: torch.Tensor,
    w_head_32: torch.Tensor | None,
    q_offset: int,
    seq_len: int,
    stride: int = 8,
) -> tuple[torch.Tensor, int, int]:
    """Compute exact XAttention `[1, 2, mb, nb]` block-64 scores directly from paged `k_pages`."""
    if stride not in (8, 16):
        raise ValueError(f"Triton paged XAttention supports stride in (8, 16), got {stride}.")
    q_len = int(q_thd.shape[0])
    device = q_thd.device
    qb_start = int(q_offset) // 64
    qb_end = (int(q_offset) + q_len + 63) // 64
    mb = max(1, qb_end - qb_start)
    nb = max(1, (seq_len + 63) // 64)

    g_per_blk = 64 // stride
    block_kb = 64 // g_per_blk  # 16 for stride=16, 8 for stride=8
    partial_scores = torch.zeros((2, mb, stride, nb), dtype=torch.float32, device=device)

    has_gate = gate_thd is not None
    has_whead = w_head_32 is not None
    g_arg = gate_thd if gate_thd is not None else q_thd
    w_arg = (
        w_head_32.contiguous()
        if w_head_32 is not None
        else torch.ones((32,), dtype=torch.float32, device=device)
    )

    _triton_xattention_paged_scores_kernel[(2, mb, stride)](
        q_thd,
        q_thd.stride(0),
        q_thd.stride(1),
        q_thd.stride(2),
        g_arg,
        g_arg.stride(0),
        g_arg.stride(1),
        g_arg.stride(2),
        k_pages,
        k_pages.stride(0),
        k_pages.stride(1),
        k_pages.stride(2),
        k_pages.stride(3),
        req_blocks,
        w_arg,
        partial_scores,
        q_len,
        seq_len,
        q_offset,
        qb_start,
        mb,
        nb,
        STRIDE=stride,
        G_PER_BLK=g_per_blk,
        BLOCK_KB=block_kb,
        HAS_GATE=has_gate,
        HAS_WHEAD=has_whead,
        SM_SCALE=_SM_SCALE,
        SM_SCALE_LOG2=_SM_SCALE_LOG2,
        num_warps=4 if stride == 16 else 8,
    )
    out_scores = partial_scores.sum(dim=2).unsqueeze(0)  # [1, 2, mb, nb]
    return out_scores, qb_start, qb_end


def run_triton_hnsar_prefill_cmp_fuse(
    *,
    q_thd: torch.Tensor,
    gate_thd: torch.Tensor,
    u_slc_thd: torch.Tensor,
    lse_slc_th: torch.Tensor,
    k_cmp_2nd: torch.Tensor,
    v_cmp_2nd: torch.Tensor,
    n_rem_2mn: torch.Tensor,
    hnsar_pack: dict[str, Any],
    q_offset: int,
    qb_start: int,
    dyadic_level_m: int,
    slc_budget_tokens: float,
) -> torch.Tensor:
    """Execute fused Triton H-NSAR prefill `cmp` + Online-LSE / NSA-sigmoid merge into `[q_len, 32, 128]`."""
    q_len = int(q_thd.shape[0])
    device = q_thd.device
    mb = int(n_rem_2mn.shape[1])
    n_cmp = int(k_cmp_2nd.shape[1])
    grp_m = 1 << int(dyadic_level_m)
    is_online_lse = hnsar_pack["fusion_mode"] == "online_lse"

    k_cmp_bf16 = k_cmp_2nd.to(torch.bfloat16).contiguous()
    v_cmp_bf16 = v_cmp_2nd.to(torch.bfloat16).contiguous()
    n_rem_c = n_rem_2mn.contiguous()
    u_out = torch.empty((q_len, 32, 128), dtype=q_thd.dtype, device=device)

    dummy_f32 = hnsar_pack["w_dma"]
    if is_online_lse:
        alpha_ptr = hnsar_pack["alpha_cmp_32"]
        d_or_b = hnsar_pack["delta_lh"]
        wq_or_sq = hnsar_pack["w_psi_q"]
        wg_or_sg = hnsar_pack["w_psi_g"]
        nbc = dummy_f32
        wcq = dummy_f32
        wcg = dummy_f32
    else:
        alpha_ptr = dummy_f32
        d_or_b = hnsar_pack["nsa_b_slc"]
        wq_or_sq = hnsar_pack["nsa_w_slc_q"]
        wg_or_sg = hnsar_pack["nsa_w_slc_g"]
        nbc = hnsar_pack["nsa_b_cmp"]
        wcq = hnsar_pack["nsa_w_cmp_q"]
        wcg = hnsar_pack["nsa_w_cmp_g"]

    tokens_per_cta = 4
    n_sub = 64 // tokens_per_cta
    _triton_hnsar_prefill_cmp_fuse_kernel[(2, mb, n_sub)](
        q_thd,
        q_thd.stride(0),
        q_thd.stride(1),
        q_thd.stride(2),
        gate_thd,
        gate_thd.stride(0),
        gate_thd.stride(1),
        gate_thd.stride(2),
        u_slc_thd,
        u_slc_thd.stride(0),
        u_slc_thd.stride(1),
        u_slc_thd.stride(2),
        lse_slc_th,
        lse_slc_th.stride(0),
        lse_slc_th.stride(1),
        k_cmp_bf16,
        v_cmp_bf16,
        k_cmp_bf16.stride(0),
        k_cmp_bf16.stride(1),
        k_cmp_bf16.stride(2),
        v_cmp_bf16.stride(0),
        v_cmp_bf16.stride(1),
        v_cmp_bf16.stride(2),
        n_rem_c,
        n_rem_c.stride(0),
        n_rem_c.stride(1),
        n_rem_c.stride(2),
        alpha_ptr,
        d_or_b,
        wq_or_sq,
        wg_or_sg,
        nbc,
        wcq,
        wcg,
        u_out,
        u_out.stride(0),
        u_out.stride(1),
        u_out.stride(2),
        q_len,
        q_offset,
        qb_start,
        n_cmp,
        grp_m,
        float(slc_budget_tokens),
        TOKENS_PER_CTA=tokens_per_cta,
        IS_ONLINE_LSE=is_online_lse,
        SM_SCALE=_SM_SCALE,
        num_warps=4,
    )
    return u_out
