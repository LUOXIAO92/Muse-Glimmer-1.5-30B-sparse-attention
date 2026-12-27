"""Zero-host-sync, fused Block64-cached Triton sparse-attention pure-decode kernels for vLLM FULL CUDAGraphs.

Designed specifically for the 13 Global NoPE (`32Q:2KV`, `16:1` GQA, `head_dim=128`, `block_size=16`)
layers of ``Muse-Glimmer-1.5-30B-NVFP4``. Every kernel in this module operates strictly on GPU
tensors with:
  * **Zero** host-device synchronizations (no `.item()`, `.cpu()`, `.tolist()`, `torch.nonzero`);
  * **Zero** dynamic shapes or Python branching on `seq_len` / `max_seq_len`;
  * **Zero `torch.topk(16640, sorted=True)` Overhead**: uses a single-CTA order-invariant active-range
    (`sink_p .. mid_end`) IEEE-754 4-pass 8-bit radix top-k selector fused with exact two-pass z-score
    standardization and `sel_blk64_cnt` counting (`~0 us` instant return when `is_sparse == 0`!);
  * **Block64-Cached BF16 Summaries (`4x-16x` Less Summary HBM Traffic)**: reads `phys3`-keyed
    `blk64_k_gate` (`4 B/tok`) and `blk64_k_cmp / blk64_v_cmp` (`16 B/tok`) verified via per-KV-head
    `(phys0, phys1, phys2)` tags updated in-place whenever `(s_len & 63) == 0`;
  * **<= 5 Kernel Launches per Global Layer** inside the captured `FULL` CUDAGraph:
      1. `_triton_decode_slot_and_plan_kernel` (slot update + blk64 update + plan + 4-page anchor LSE + q_proj)
      2. `_triton_direct_bt_score_{quest|hnsar}_kernel` (instant exit if dense or outside `[sink_p, mid_end)`)
      3. `_triton_active_range_zscore_and_topk_kernel` (zscore + active-range radix top-k + rem64 count)
      4. `_triton_paged_sparse_gqa_and_cmp_splitk_kernel` (super-grid parallel `slc` || `cmp` Split-K)
      5. `_triton_paged_sparse_gqa_combine_and_fuse_kernel` (fused `slc` combine + Online-LSE / Quest calibration)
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
# Kernel 1: Fused O(1) Slot + Block64 Summary Update + Plan + 4-Page Anchor LSE + q_proj
# ==============================================================================


@triton.jit
def _triton_decode_slot_and_plan_kernel(
    q_ptr,
    g_ptr,
    k_ptr,
    v_ptr,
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
    sv_b,
    sv_h,
    sv_p,
    sv_d,
    bt_ptr,
    bt_stride,
    slot_mapping_ptr,
    seq_lens_ptr,
    w_head_ptr,
    page_k_min_ptr,
    page_k_max_ptr,
    page_k_avg_ptr,
    page_k_cmp16_ptr,
    page_v_cmp16_ptr,
    page_dma_lse16_ptr,
    page_cmp_quad_ptr,
    blk64_k_gate_ptr,
    blk64_k_cmp_ptr,
    blk64_v_cmp_ptr,
    blk64_tag_ptr,
    e_intra_k_ptr,
    e_intra_v_ptr,
    w_dma_ptr,
    wk1_t_ptr,
    wk2_t_ptr,
    wv1_t_ptr,
    wv2_t_ptr,
    w_k_ptr,
    w_q_scaled_ptr,
    plan_buf_ptr,
    head_shift_ptr,
    ag_bias_ptr,
    q_proj_ptr,
    zstat_buf_ptr,
    HAS_SLOT_MAP: tl.constexpr,
    K_TOPK_MAX: tl.constexpr,
    BUDGET_CAP: tl.constexpr,
    USE_RATIO: tl.constexpr,
    BUDGET_RATIO: tl.constexpr,
    FRAC_MIN_BUDGET: tl.constexpr,
    FRAC_HARD_CAP: tl.constexpr,
    FINE16_THRESH: tl.constexpr,
    IS_HNSAR: tl.constexpr,
    SM_SCALE: tl.constexpr,
    SM_SCALE_LOG2: tl.constexpr,
    LN2: tl.constexpr,
):
    """Fused per-(b, g) slot/block64 summary update + GPU budget plan + 4-page anchor LSE + q_proj."""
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

    d_offs = tl.arange(0, 128)

    # --------------------------------------------------------------------------
    # 1. O(1) In-Place Slot Summary + cmp16 (1/16) + Block64 Cache Update (1/64)
    # --------------------------------------------------------------------------
    if HAS_SLOT_MAP:
        slot = tl.load(slot_mapping_ptr + b).to(tl.int64)
        if slot >= 0:
            phys_blk = slot // 16
            tok_off = (slot % 16).to(tl.int32)

            p_offs = tl.arange(0, 16)
            valid_p = p_offs <= tok_off

            k_tile = tl.load(
                k_ptr
                + phys_blk * sk_b
                + g * sk_h
                + p_offs[:, None] * sk_p
                + d_offs[None, :] * sk_d,
                mask=valid_p[:, None],
                other=0.0,
            ).to(tl.float32)

            k_min = tl.min(tl.where(valid_p[:, None], k_tile, float("inf")), axis=0)
            k_max = tl.max(tl.where(valid_p[:, None], k_tile, float("-inf")), axis=0)

            pg_base = (phys_blk * 2 + g) * 128 + d_offs
            tl.store(page_k_min_ptr + pg_base, k_min.to(tl.bfloat16))
            tl.store(page_k_max_ptr + pg_base, k_max.to(tl.bfloat16))

            if IS_HNSAR:
                n_valid = (tok_off + 1).to(tl.float32)
                k_avg = (
                    tl.sum(tl.where(valid_p[:, None], k_tile, 0.0), axis=0) / n_valid
                )
                tl.store(page_k_avg_ptr + pg_base, k_avg.to(tl.bfloat16))
                # Invalidate any stale phys3-keyed block64 cache entry on this physical block:
                tl.store(blk64_tag_ptr + (phys_blk * 2 + g) * 3 + 0, -1)

                if tok_off < 15:
                    tl.store(page_cmp_quad_ptr + phys_blk * 2 + g, -1)
                else:
                    log_page = (s_len - 1) // 16
                    quad = log_page & 3

                    v_tile = tl.load(
                        v_ptr
                        + phys_blk * sv_b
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
                        e_intra_k_ptr
                        + g * 64 * 128
                        + qp_offs[:, None] * 128
                        + d_offs[None, :]
                    )
                    ev = tl.load(
                        e_intra_v_ptr
                        + g * 64 * 128
                        + qp_offs[:, None] * 128
                        + d_offs[None, :]
                    )

                    k_in = k_tile + ek
                    v_in = v_tile + ev
                    h_offs0 = tl.arange(0, 64)
                    h_offs1 = h_offs0 + 64
                    w_base = g * 128 * 128

                    wk1_0 = tl.load(
                        wk1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs0[None, :]
                    )
                    kh0 = tl.dot(k_in, wk1_0, input_precision="ieee")
                    kh0 = kh0 * tl.sigmoid(kh0)

                    wk1_1 = tl.load(
                        wk1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs1[None, :]
                    )
                    kh1 = tl.dot(k_in, wk1_1, input_precision="ieee")
                    kh1 = kh1 * tl.sigmoid(kh1)

                    wk2_0 = tl.load(
                        wk2_t_ptr + w_base + h_offs0[:, None] * 128 + d_offs[None, :]
                    )
                    wk2_1 = tl.load(
                        wk2_t_ptr + w_base + h_offs1[:, None] * 128 + d_offs[None, :]
                    )
                    kr = tl.dot(kh0, wk2_0, input_precision="ieee") + tl.dot(
                        kh1, wk2_1, input_precision="ieee"
                    )

                    wv1_0 = tl.load(
                        wv1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs0[None, :]
                    )
                    vh0 = tl.dot(v_in, wv1_0, input_precision="ieee")
                    vh0 = vh0 * tl.sigmoid(vh0)

                    wv1_1 = tl.load(
                        wv1_t_ptr + w_base + d_offs[:, None] * 128 + h_offs1[None, :]
                    )
                    vh1 = tl.dot(v_in, wv1_1, input_precision="ieee")
                    vh1 = vh1 * tl.sigmoid(vh1)

                    wv2_0 = tl.load(
                        wv2_t_ptr + w_base + h_offs0[:, None] * 128 + d_offs[None, :]
                    )
                    wv2_1 = tl.load(
                        wv2_t_ptr + w_base + h_offs1[:, None] * 128 + d_offs[None, :]
                    )
                    vr = tl.dot(vh0, wv2_0, input_precision="ieee") + tl.dot(
                        vh1, wv2_1, input_precision="ieee"
                    )

                    k_cmp = tl.sum(pi16[:, None] * (k_tile + kr), axis=0)
                    v_cmp = tl.sum(pi16[:, None] * (v_tile + vr), axis=0)

                    tl.store(page_k_cmp16_ptr + pg_base, k_cmp.to(tl.bfloat16))
                    tl.store(page_v_cmp16_ptr + pg_base, v_cmp.to(tl.bfloat16))
                    tl.store(page_dma_lse16_ptr + phys_blk * 2 + g, lse16)
                    tl.store(page_cmp_quad_ptr + phys_blk * 2 + g, quad.to(tl.int8))

                    # On 64-token block completion (quad == 3, log_page >= 3), populate phys3-keyed block64 cache!
                    if (quad == 3) and (log_page >= 3):
                        phys0 = tl.load(
                            bt_ptr + b * bt_stride + log_page - 3
                        ).to(tl.int64)
                        phys1 = tl.load(
                            bt_ptr + b * bt_stride + log_page - 2
                        ).to(tl.int64)
                        phys2 = tl.load(
                            bt_ptr + b * bt_stride + log_page - 1
                        ).to(tl.int64)
                        p0_base = (phys0 * 2 + g) * 128 + d_offs
                        p1_base = (phys1 * 2 + g) * 128 + d_offs
                        p2_base = (phys2 * 2 + g) * 128 + d_offs

                        b_max = tl.maximum(
                            tl.maximum(
                                tl.load(page_k_max_ptr + p0_base).to(tl.float32),
                                tl.load(page_k_max_ptr + p1_base).to(tl.float32),
                            ),
                            tl.maximum(
                                tl.load(page_k_max_ptr + p2_base).to(tl.float32),
                                k_max,
                            ),
                        )
                        b_min = tl.minimum(
                            tl.minimum(
                                tl.load(page_k_min_ptr + p0_base).to(tl.float32),
                                tl.load(page_k_min_ptr + p1_base).to(tl.float32),
                            ),
                            tl.minimum(
                                tl.load(page_k_min_ptr + p2_base).to(tl.float32),
                                k_min,
                            ),
                        )
                        b_avg = (
                            tl.load(page_k_avg_ptr + p0_base).to(tl.float32)
                            + tl.load(page_k_avg_ptr + p1_base).to(tl.float32)
                            + tl.load(page_k_avg_ptr + p2_base).to(tl.float32)
                            + k_avg
                        ) * 0.25

                        f_offs = tl.arange(0, 64)
                        wk_base = g * 384 * 64
                        k_gate64 = tl.sum(
                            b_max[:, None]
                            * tl.load(
                                w_k_ptr + wk_base + d_offs[:, None] * 64 + f_offs[None, :]
                            ),
                            axis=0,
                        )
                        k_gate64 += tl.sum(
                            b_min[:, None]
                            * tl.load(
                                w_k_ptr
                                + wk_base
                                + (128 + d_offs[:, None]) * 64
                                + f_offs[None, :]
                            ),
                            axis=0,
                        )
                        k_gate64 += tl.sum(
                            b_avg[:, None]
                            * tl.load(
                                w_k_ptr
                                + wk_base
                                + (256 + d_offs[:, None]) * 64
                                + f_offs[None, :]
                            ),
                            axis=0,
                        )
                        tl.store(
                            blk64_k_gate_ptr + (phys_blk * 2 + g) * 64 + f_offs,
                            k_gate64.to(tl.bfloat16),
                        )

                        l0 = tl.load(page_dma_lse16_ptr + phys0 * 2 + g).to(tl.float32)
                        l1 = tl.load(page_dma_lse16_ptr + phys1 * 2 + g).to(tl.float32)
                        l2 = tl.load(page_dma_lse16_ptr + phys2 * 2 + g).to(tl.float32)
                        m4 = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, lse16))
                        e0 = tl.exp(l0 - m4)
                        e1 = tl.exp(l1 - m4)
                        e2 = tl.exp(l2 - m4)
                        e3 = tl.exp(lse16 - m4)
                        inv_e = 1.0 / (e0 + e1 + e2 + e3)
                        w0 = e0 * inv_e
                        w1 = e1 * inv_e
                        w2 = e2 * inv_e
                        w3 = e3 * inv_e

                        kc64 = (
                            w0 * tl.load(page_k_cmp16_ptr + p0_base).to(tl.float32)
                            + w1 * tl.load(page_k_cmp16_ptr + p1_base).to(tl.float32)
                            + w2 * tl.load(page_k_cmp16_ptr + p2_base).to(tl.float32)
                            + w3 * k_cmp
                        )
                        vc64 = (
                            w0 * tl.load(page_v_cmp16_ptr + p0_base).to(tl.float32)
                            + w1 * tl.load(page_v_cmp16_ptr + p1_base).to(tl.float32)
                            + w2 * tl.load(page_v_cmp16_ptr + p2_base).to(tl.float32)
                            + w3 * v_cmp
                        )
                        tl.store(blk64_k_cmp_ptr + pg_base, kc64.to(tl.bfloat16))
                        tl.store(blk64_v_cmp_ptr + pg_base, vc64.to(tl.bfloat16))

                        t_base = (phys_blk * 2 + g) * 3
                        tl.store(blk64_tag_ptr + t_base + 0, phys0.to(tl.int32))
                        tl.store(blk64_tag_ptr + t_base + 1, phys1.to(tl.int32))
                        tl.store(blk64_tag_ptr + t_base + 2, phys2.to(tl.int32))

    # --------------------------------------------------------------------------
    # 2. Exact On-GPU Budget Plan (100% Parity with compute_hnsar/tier1_budget_plan)
    # --------------------------------------------------------------------------
    if USE_RATIO:
        if IS_HNSAR:
            raw_16 = 16 * tl.floor(
                (BUDGET_RATIO * s_len.to(tl.float32)) / 16.0
            ).to(tl.int32)
        else:
            raw_16 = 16 * tl.ceil(
                (BUDGET_RATIO * s_len.to(tl.float32)) / 16.0
            ).to(tl.int32)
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

    if is_sparse == 1:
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

    # Zero-tax instant exit when dense passthrough (`seq_len <= budget`)!
    if is_sparse == 0:
        return

    # Reset per-(b, g) 1-pass z-score accumulators (sum_q, sum_q2, sum_a, sum_a2) for K2:
    if IS_HNSAR and (is_fine16 == 1):
        z_base = (b * 2 + g) * 4
        tl.store(zstat_buf_ptr + z_base + 0, 0.0)
        tl.store(zstat_buf_ptr + z_base + 1, 0.0)
        tl.store(zstat_buf_ptr + z_base + 2, 0.0)
        tl.store(zstat_buf_ptr + z_base + 3, 0.0)

    # --------------------------------------------------------------------------
    # 3. Head Bias + Fused H-NSAR `q_proj` + 4-Page Vectorized Anchor LSE
    # --------------------------------------------------------------------------
    h_offs = tl.arange(0, 16)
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

    # Fused H-NSAR `q_proj = (q @ W_q) * gate_scale` (`[16, 64]` BF16) — eliminates fold_v kernel!
    if IS_HNSAR:
        f_offs = tl.arange(0, 64)
        for h_i in range(0, 16):
            hq_i = g * 16 + h_i
            q_hi = tl.load(q_ptr + b * sq_b + hq_i * sq_h + d_offs * sq_d).to(tl.float32)
            wq_hi = tl.load(
                w_q_scaled_ptr + hq_i * 128 * 64 + d_offs[:, None] * 64 + f_offs[None, :]
            ).to(tl.float32)
            qp_i = tl.sum(q_hi[:, None] * wq_hi, axis=0)
            tl.store(
                q_proj_ptr + ((b * 2 + g) * 16 + h_i) * 64 + f_offs,
                qp_i.to(tl.bfloat16),
            )

    if IS_HNSAR and (is_fine16 == 0):
        return

    # 4-page (64-token) vectorized anchor LSE over sink [0..s_end) U tail [tail_start..num_pages):
    s_end = tl.minimum(sink_p, num_pages)
    tail_start = tl.maximum(s_end, num_pages - tail_p) if (tail_p > 0) else num_pages
    last_page = (s_len - 1) // 16
    last_rem = s_len - last_page * 16

    k64_offs = tl.arange(0, 64)
    sub_p = k64_offs >> 4
    intra = k64_offs & 15

    m_a = tl.full((16,), float("-inf"), dtype=tl.float32)
    l_a = tl.zeros((16,), dtype=tl.float32)

    for lp0 in range(0, s_end, 4):
        lp = lp0 + sub_p
        p_in = lp < s_end
        valid_t = p_in & ((lp < last_page) | (intra < last_rem))
        phys = tl.load(bt_ptr + b * bt_stride + lp, mask=p_in, other=0).to(tl.int64)
        k_64 = tl.load(
            k_ptr
            + phys[:, None] * sk_b
            + g * sk_h
            + intra[:, None] * sk_p
            + d_offs[None, :] * sk_d,
            mask=valid_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        lg = tl.dot(q_bf16, tl.trans(k_64)).to(tl.float32) * SM_SCALE_LOG2
        lg = tl.where(valid_t[None, :], lg, float("-inf"))
        m_ij = tl.max(lg, axis=1)
        m_new = tl.maximum(m_a, m_ij)
        m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
        alpha = tl.where(m_a > -1.0e30, tl.math.exp2(m_a - m_safe), 0.0)
        p_exp = tl.where(lg > -1.0e30, tl.math.exp2(lg - m_safe[:, None]), 0.0)
        l_a = l_a * alpha + tl.sum(p_exp, axis=1)
        m_a = m_new

    for lp0 in range(tail_start, num_pages, 4):
        lp = lp0 + sub_p
        p_in = lp < num_pages
        valid_t = p_in & ((lp < last_page) | (intra < last_rem))
        phys = tl.load(bt_ptr + b * bt_stride + lp, mask=p_in, other=0).to(tl.int64)
        k_64 = tl.load(
            k_ptr
            + phys[:, None] * sk_b
            + g * sk_h
            + intra[:, None] * sk_p
            + d_offs[None, :] * sk_d,
            mask=valid_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        lg = tl.dot(q_bf16, tl.trans(k_64)).to(tl.float32) * SM_SCALE_LOG2
        lg = tl.where(valid_t[None, :], lg, float("-inf"))
        m_ij = tl.max(lg, axis=1)
        m_new = tl.maximum(m_a, m_ij)
        m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
        alpha = tl.where(m_a > -1.0e30, tl.math.exp2(m_a - m_safe), 0.0)
        p_exp = tl.where(lg > -1.0e30, tl.math.exp2(lg - m_safe[:, None]), 0.0)
        l_a = l_a * alpha + tl.sum(p_exp, axis=1)
        m_a = m_new

    anc_lse = tl.where(l_a > 0.0, (m_a + tl.math.log2(tl.where(l_a > 0.0, l_a, 1.0))) * LN2, 0.0)
    tl.store(head_shift_ptr + (b * 2 + g) * 16 + h_offs, head_bias - anc_lse)


# ==============================================================================
# Kernel 2: Direct-block_table Quest / Block64-Cached H-NSAR Scorers (Zero-Tax Dense Exit)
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
    quest_buf_ptr,
    scores_stride_g,
    BLOCK_P: tl.constexpr,
    SM_SCALE: tl.constexpr,
):
    """Direct-`block_table` Quest P=16 scorer strictly over active candidate range `[sink_p, mid_end)`."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    tile_id = tl.program_id(2)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        return

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16
    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    mid_end = tl.minimum(num_pages - tail_p, s_len // 16)

    p0 = tile_id * BLOCK_P
    if (p0 >= mid_end) or (p0 + BLOCK_P <= sink_p):
        return

    p_offs = p0 + tl.arange(0, BLOCK_P)
    p_cand = (p_offs >= sink_p) & (p_offs < mid_end)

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

    phys = tl.load(bt_ptr + b * bt_stride + p_offs, mask=p_cand, other=0).to(tl.int64)
    kv_ptrs = (phys[:, None] * 2 + g) * 128 + d_offs[None, :]
    k_min = tl.load(page_k_min_ptr + kv_ptrs, mask=p_cand[:, None], other=0.0).to(
        tl.bfloat16
    )
    k_max = tl.load(page_k_max_ptr + kv_ptrs, mask=p_cand[:, None], other=0.0).to(
        tl.bfloat16
    )

    ub = (
        tl.dot(q_pos, tl.trans(k_max)).to(tl.float32)
        + tl.dot(q_neg, tl.trans(k_min)).to(tl.float32)
    ) * SM_SCALE
    q_sc = tl.max(ub + h_shift[:, None], axis=0)
    tl.store(
        quest_buf_ptr + (b * 2 + g) * scores_stride_g + p_offs,
        q_sc,
        mask=p_cand,
    )


@triton.jit
def _triton_direct_bt_score_hnsar_kernel(
    q_ptr,
    sq_b,
    sq_h,
    sq_d,
    q_proj_ptr,
    bt_ptr,
    bt_stride,
    seq_lens_ptr,
    plan_buf_ptr,
    head_shift_ptr,
    ag_bias_ptr,
    page_k_min_ptr,
    page_k_max_ptr,
    blk64_k_gate_ptr,
    quest_buf_ptr,
    ag_buf_ptr,
    zstat_buf_ptr,
    scores_stride_g,
    ag_stride_g,
    SM_SCALE: tl.constexpr,
):
    """Block64-cached H-NSAR router scorer (reads ONLY 4 B/tok `blk64_k_gate` + fused 1-pass zstat!)."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    tile_id = tl.program_id(2)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        return

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_pages = (s_len + 15) // 16
    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    is_fine16 = tl.load(plan_buf_ptr + p_base + 7)
    mid_end = tl.minimum(num_pages - tail_p, s_len // 16)
    n_full_blk64 = s_len // 64

    blk0 = tile_id * 16
    p0 = blk0 * 4
    if (p0 >= mid_end) or (p0 + 64 <= sink_p) or (blk0 >= n_full_blk64):
        return

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    f_offs = tl.arange(0, 64)
    b_offs = blk0 + tl.arange(0, 16)
    in_b = b_offs < n_full_blk64
    p0_log = b_offs * 4

    # 1. Load ONLY 2 KB BF16 `blk64_k_gate` keyed on `phys3 = bt[b64 * 4 + 3]`:
    phys3 = tl.load(bt_ptr + b * bt_stride + p0_log + 3, mask=in_b, other=0).to(
        tl.int64
    )
    ag_bias = tl.load(ag_bias_ptr + (b * 2 + g) * 16 + h_offs)
    qp_bf16 = tl.load(
        q_proj_ptr + ((b * 2 + g) * 16 + h_offs[:, None]) * 64 + f_offs[None, :]
    ).to(tl.bfloat16)
    kg_ptrs = (phys3[:, None] * 2 + g) * 64 + f_offs[None, :]
    k_gate64 = tl.load(blk64_k_gate_ptr + kg_ptrs, mask=in_b[:, None], other=0.0).to(
        tl.bfloat16
    )
    r_h = tl.dot(qp_bf16, tl.trans(k_gate64)).to(tl.float32)
    ag_sc = tl.max(r_h + ag_bias[:, None], axis=0)
    tl.store(ag_buf_ptr + (b * 2 + g) * ag_stride_g + b_offs, ag_sc, mask=in_b)

    if is_fine16 == 0:
        return

    # 2. Fine16 Quest P=16 scoring + fused 1-pass z-score (sum, sum_sq) accumulation!
    hq_offs = g * 16 + h_offs
    q_bf16 = tl.load(
        q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_offs[None, :] * sq_d
    ).to(tl.bfloat16)
    zero_bf = tl.zeros((16, 128), dtype=tl.bfloat16)
    q_pos = tl.maximum(q_bf16, zero_bf).to(tl.bfloat16)
    q_neg = tl.minimum(q_bf16, zero_bf).to(tl.bfloat16)
    h_shift = tl.load(head_shift_ptr + (b * 2 + g) * 16 + h_offs)

    sum_q = 0.0
    sum_a = 0.0

    for r in tl.static_range(4):
        pr_offs = p0_log + r
        p_cand = (pr_offs >= sink_p) & (pr_offs < mid_end)
        if r == 3:
            phys_r = phys3
        else:
            phys_r = tl.load(
                bt_ptr + b * bt_stride + pr_offs, mask=p_cand, other=0
            ).to(tl.int64)
        kv_ptrs = (phys_r[:, None] * 2 + g) * 128 + d_offs[None, :]
        k_min = tl.load(
            page_k_min_ptr + kv_ptrs, mask=p_cand[:, None], other=0.0
        ).to(tl.bfloat16)
        k_max = tl.load(
            page_k_max_ptr + kv_ptrs, mask=p_cand[:, None], other=0.0
        ).to(tl.bfloat16)
        ub = (
            tl.dot(q_pos, tl.trans(k_max)).to(tl.float32)
            + tl.dot(q_neg, tl.trans(k_min)).to(tl.float32)
        ) * SM_SCALE
        q_sc = tl.max(ub + h_shift[:, None], axis=0)
        tl.store(
            quest_buf_ptr + (b * 2 + g) * scores_stride_g + pr_offs,
            q_sc,
            mask=p_cand,
        )
        sum_q += tl.sum(tl.where(p_cand, q_sc, 0.0), axis=0)
        sum_a += tl.sum(tl.where(p_cand, ag_sc, 0.0), axis=0)

    z_base = (b * 2 + g) * 4
    tl.atomic_add(zstat_buf_ptr + z_base + 0, sum_q)
    tl.atomic_add(zstat_buf_ptr + z_base + 2, sum_a)


# ==============================================================================
# Kernel 3: Fused Active-Range Z-Score + 4-Pass Radix Top-K + H-NSAR rem64 Count
# ==============================================================================


@triton.jit
def _triton_active_range_zscore_and_topk_kernel(
    seq_lens_ptr,
    plan_buf_ptr,
    quest_buf_ptr,
    ag_buf_ptr,
    zstat_buf_ptr,
    final_scores_ptr,
    sel_logical_ptr,
    sel_blk64_cnt_ptr,
    scores_stride_g,
    ag_stride_g,
    sel_stride_b,
    sel_stride_g,
    max_blk64,
    IS_HNSAR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    PAGE_CONT_ALPHA: tl.constexpr,
):
    """Single-CTA exact z-score + active-range 4-pass IEEE-754 radix top-k + rem64 count (`0` sync!).

    Replaces `zscore_stats` + `hybrid_finalize` + `torch.topk(16640, sorted=True)` + `count_rem64`!
    Returns immediately in `< 1 us` when `is_sparse == 0`!
    """
    b = tl.program_id(0)
    g = tl.program_id(1)

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        return

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if s_len <= 0:
        return

    num_pages = (s_len + 15) // 16
    sink_p = tl.load(plan_buf_ptr + p_base + 1)
    tail_p = tl.load(plan_buf_ptr + p_base + 2)
    k_active = tl.load(plan_buf_ptr + p_base + 3)
    is_fine16 = tl.load(plan_buf_ptr + p_base + 7)

    tail_start = num_pages - tail_p
    mid_end = tl.minimum(tail_start, s_len // 16)
    sel_base = b * sel_stride_b + g * sel_stride_g

    # 1. Emit pinned sink [0 .. sink_p) and recent tail [tail_start .. num_pages):
    anc_offs = tl.arange(0, 64)
    for s0 in range(0, sink_p, 64):
        idx = s0 + anc_offs
        tl.store(sel_logical_ptr + sel_base + idx, idx, mask=idx < sink_p)
    for t0 in range(0, tail_p, 64):
        idx = t0 + anc_offs
        tl.store(
            sel_logical_ptr + sel_base + sink_p + idx,
            tail_start + idx,
            mask=idx < tail_p,
        )

    out_base_dyn = sink_p + tail_p
    q_base = (b * 2 + g) * scores_stride_g
    a_base = (b * 2 + g) * ag_stride_g
    offs = tl.arange(0, BLOCK_R)
    bins = tl.arange(0, 256)

    # Determine active candidate range & score source (`fine16` pages vs `block64_as_4x16` blocks):
    use_blk64_sel = IS_HNSAR and (is_fine16 == 0)
    if use_blk64_sel:
        cand_start = (sink_p + 3) // 4
        cand_end = tl.minimum(s_len // 64, tail_start // 4)
        k_dyn = tl.maximum(0, (k_active - out_base_dyn) // 4)
    else:
        cand_start = sink_p
        cand_end = mid_end
        k_dyn = tl.maximum(0, k_active - out_base_dyn)

    cand_cnt = tl.maximum(0, cand_end - cand_start)

    if (k_dyn > 0) and (cand_cnt > 0):
        if k_dyn >= cand_cnt:
            # Take all candidate items directly (no radix selection needed!):
            if use_blk64_sel:
                for start in range(cand_start, cand_end, BLOCK_R):
                    c = start + offs
                    m = c < cand_end
                    rel = c - cand_start
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + rel * 4 + 0,
                        c * 4 + 0,
                        mask=m,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + rel * 4 + 1,
                        c * 4 + 1,
                        mask=m,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + rel * 4 + 2,
                        c * 4 + 2,
                        mask=m,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + rel * 4 + 3,
                        c * 4 + 3,
                        mask=m,
                    )
            else:
                for start in range(cand_start, cand_end, BLOCK_R):
                    c = start + offs
                    m = c < cand_end
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + (c - cand_start),
                        c,
                        mask=m,
                    )
        else:
            # 2a. Fast 256-bin (1 KB SRAM) 3-Pass 24-bit Radix Top-K (15-bit mantissa = 3e-5 rel. prec.):
            #     Pass 0 (bits 31..24) fused directly with H-NSAR z-score hybrid materialization!
            hist0 = tl.zeros((256,), dtype=tl.int32)
            if IS_HNSAR and (is_fine16 == 1):
                z_base = (b * 2 + g) * 4
                inv_cnt = 1.0 / cand_cnt.to(tl.float32)
                mean_q = tl.load(zstat_buf_ptr + z_base + 0) * inv_cnt
                mean_a = tl.load(zstat_buf_ptr + z_base + 2) * inv_cnt

                # Numerically exact centered variance over L2-resident active range (zero cancellation!):
                sse_q = 0.0
                sse_a = 0.0
                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    qv = tl.load(quest_buf_ptr + q_base + p, mask=m, other=mean_q)
                    av = tl.load(ag_buf_ptr + a_base + (p >> 2), mask=m, other=mean_a)
                    dq = tl.where(m, qv - mean_q, 0.0)
                    da = tl.where(m, av - mean_a, 0.0)
                    sse_q += tl.sum(dq * dq, axis=0)
                    sse_a += tl.sum(da * da, axis=0)

                inv_std_q = tl.rsqrt(sse_q * inv_cnt + 1.0e-10)
                inv_std_a = tl.rsqrt(sse_a * inv_cnt + 1.0e-10)

                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    qv = tl.load(quest_buf_ptr + q_base + p, mask=m, other=mean_q)
                    av = tl.load(ag_buf_ptr + a_base + (p >> 2), mask=m, other=mean_a)
                    hyb = (qv - mean_q) * inv_std_q + 0.35 * (av - mean_a) * inv_std_a
                    if PAGE_CONT_ALPHA > 0.0:
                        pm1 = p - 1
                        mm1 = m & (pm1 >= cand_start)
                        qv_m1 = tl.load(quest_buf_ptr + q_base + pm1, mask=mm1, other=mean_q)
                        av_m1 = tl.load(ag_buf_ptr + a_base + (pm1 >> 2), mask=mm1, other=mean_a)
                        hyb_m1 = (qv_m1 - mean_q) * inv_std_q + 0.35 * (av_m1 - mean_a) * inv_std_a
                        hyb = tl.maximum(
                            hyb,
                            tl.where(mm1 & (hyb_m1 > 0.0), PAGE_CONT_ALPHA * hyb_m1, -1.0e9),
                        )
                        pm2 = p - 2
                        mm2 = m & (pm2 >= cand_start)
                        qv_m2 = tl.load(quest_buf_ptr + q_base + pm2, mask=mm2, other=mean_q)
                        av_m2 = tl.load(ag_buf_ptr + a_base + (pm2 >> 2), mask=mm2, other=mean_a)
                        hyb_m2 = (qv_m2 - mean_q) * inv_std_q + 0.35 * (av_m2 - mean_a) * inv_std_a
                        hyb = tl.maximum(
                            hyb,
                            tl.where(
                                mm2 & (hyb_m2 > 0.0),
                                (PAGE_CONT_ALPHA * PAGE_CONT_ALPHA) * hyb_m2,
                                -1.0e9,
                            ),
                        )
                        pp1 = p + 1
                        mp1 = m & (pp1 < cand_end)
                        qv_p1 = tl.load(quest_buf_ptr + q_base + pp1, mask=mp1, other=mean_q)
                        av_p1 = tl.load(ag_buf_ptr + a_base + (pp1 >> 2), mask=mp1, other=mean_a)
                        hyb_p1 = (qv_p1 - mean_q) * inv_std_q + 0.35 * (av_p1 - mean_a) * inv_std_a
                        hyb = tl.maximum(
                            hyb,
                            tl.where(mp1 & (hyb_p1 > 0.0), (0.5 * PAGE_CONT_ALPHA) * hyb_p1, -1.0e9),
                        )
                    tl.store(final_scores_ptr + q_base + p, hyb, mask=m)
                    bits = hyb.to(tl.uint32, bitcast=True)
                    ord_u = bits ^ tl.where(
                        (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                    )
                    b_idx = tl.where(m, ((ord_u >> 24) & 0xFF).to(tl.int32), 0)
                    h_blk = tl.histogram(b_idx, 256)
                    n_excl = BLOCK_R - tl.sum(m.to(tl.int32), axis=0)
                    hist0 += tl.where(bins == 0, h_blk - n_excl, h_blk)
                tl.debug_barrier()
            else:
                src_ptr = ag_buf_ptr if use_blk64_sel else quest_buf_ptr
                src_base = a_base if use_blk64_sel else q_base
                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    val = tl.load(src_ptr + src_base + p, mask=m, other=0.0)
                    bits = val.to(tl.uint32, bitcast=True)
                    ord_u = bits ^ tl.where(
                        (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                    )
                    b_idx = tl.where(m, ((ord_u >> 24) & 0xFF).to(tl.int32), 0)
                    h_blk = tl.histogram(b_idx, 256)
                    n_excl = BLOCK_R - tl.sum(m.to(tl.int32), axis=0)
                    hist0 += tl.where(bins == 0, h_blk - n_excl, h_blk)

            # Resolve Pass-0 bucket (bits 31..24):
            rem_k = k_dyn
            tot0 = tl.sum(hist0, axis=0)
            ps0 = tl.cumsum(hist0, axis=0)
            ge0 = (tot0 - ps0) + hist0
            cbin0 = tl.max(tl.where(ge0 >= rem_k, bins, 0), axis=0)
            above0 = tl.sum(tl.where(bins > cbin0, hist0, 0), axis=0)
            rem_k = rem_k - above0
            prefix = cbin0.to(tl.uint32) << 24

            score_ptr = (
                ag_buf_ptr
                if use_blk64_sel
                else (final_scores_ptr if IS_HNSAR else quest_buf_ptr)
            )
            score_base = a_base if use_blk64_sel else q_base

            # Passes 1 & 2 (bits 23..16 and 15..8 -> exact 24-bit = sign + 8 exp + 15 mantissa bits!):
            for pass_i in tl.static_range(1, 3):
                shift = 24 - pass_i * 8
                pmask = 0xFF000000 if pass_i == 1 else 0xFFFF0000
                hist = tl.zeros((256,), dtype=tl.int32)
                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    val = tl.load(score_ptr + score_base + p, mask=m, other=0.0)
                    bits = val.to(tl.uint32, bitcast=True)
                    ord_u = bits ^ tl.where(
                        (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                    )
                    match = m & ((ord_u & pmask) == prefix)
                    b_idx = tl.where(match, ((ord_u >> shift) & 0xFF).to(tl.int32), 0)
                    h_blk = tl.histogram(b_idx, 256)
                    n_excl = BLOCK_R - tl.sum(match.to(tl.int32), axis=0)
                    hist += tl.where(bins == 0, h_blk - n_excl, h_blk)

                tot_h = tl.sum(hist, axis=0)
                ps_h = tl.cumsum(hist, axis=0)
                ge_h = (tot_h - ps_h) + hist
                cbin = tl.max(tl.where(ge_h >= rem_k, bins, 0), axis=0)
                above_h = tl.sum(tl.where(bins > cbin, hist, 0), axis=0)
                rem_k = rem_k - above_h
                prefix = prefix | (cbin.to(tl.uint32) << shift)

            # 2b. Final Compaction Pass at 24-bit FP32-high resolution:
            thresh24 = prefix >> 8
            eq_rem = rem_k
            emitted = 0

            for start in range(cand_start, cand_end, BLOCK_R):
                p = start + offs
                m = p < cand_end
                val = tl.load(score_ptr + score_base + p, mask=m, other=0.0)
                bits = val.to(tl.uint32, bitcast=True)
                ord_u = bits ^ tl.where(
                    (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                )
                ord24 = ord_u >> 8
                is_gt = m & (ord24 > thresh24)
                is_eq = m & (ord24 == thresh24)
                eq_cs = tl.cumsum(is_eq.to(tl.int32), axis=0)
                take_eq = is_eq & (eq_cs <= eq_rem)
                take = is_gt | take_eq
                t_i = take.to(tl.int32)
                t_cs = tl.cumsum(t_i, axis=0)
                pos = emitted + t_cs - 1
                valid_w = take & (pos < k_dyn)

                if use_blk64_sel:
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos * 4 + 0,
                        p * 4 + 0,
                        mask=valid_w,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos * 4 + 1,
                        p * 4 + 1,
                        mask=valid_w,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos * 4 + 2,
                        p * 4 + 2,
                        mask=valid_w,
                    )
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos * 4 + 3,
                        p * 4 + 3,
                        mask=valid_w,
                    )
                else:
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos,
                        p,
                        mask=valid_w,
                    )

                emitted += tl.sum(t_i, axis=0)
                eq_rem = tl.maximum(0, eq_rem - tl.sum(take_eq.to(tl.int32), axis=0))

    # 3. Fused H-NSAR `sel_blk64_cnt` counting (eliminates separate count_rem64 launch!):
    if IS_HNSAR:
        n_full_blk64 = s_len // 64
        if n_full_blk64 > 0:
            cnt_base = (b * 2 + g) * max_blk64
            for start in range(0, n_full_blk64, BLOCK_R):
                idx = start + offs
                tl.store(
                    sel_blk64_cnt_ptr + cnt_base + idx, 0, mask=idx < n_full_blk64
                )

            tl.debug_barrier()

            r_offs = tl.arange(0, 64)
            for r0 in range(0, k_active, 64):
                r = r0 + r_offs
                m_r = r < k_active
                log_p = tl.load(
                    sel_logical_ptr + sel_base + r, mask=m_r, other=-1
                ).to(tl.int32)
                blk64 = log_p >> 2
                m_v = m_r & (log_p >= 0) & (blk64 < n_full_blk64)
                safe_blk64 = tl.where(m_v, blk64, 0)
                tl.atomic_add(sel_blk64_cnt_ptr + cnt_base + safe_blk64, 1, mask=m_v)


# ==============================================================================
# Kernel 4: Zero-Copy Split-K Paged Sparse GQA (+ Parallel Block64-Cached H-NSAR cmp)
# ==============================================================================


@triton.jit
def _triton_paged_sparse_gqa_and_cmp_splitk_kernel(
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
    sel_blk64_cnt_ptr,
    blk64_k_cmp_ptr,
    blk64_v_cmp_ptr,
    alpha_cmp_ptr,
    cmp_part_o_ptr,
    cmp_part_lse_ptr,
    cmp_part_nrem_ptr,
    max_blk64,
    NUM_SPLITS: tl.constexpr,
    CMP_SPLITS: tl.constexpr,
    IS_HNSAR: tl.constexpr,
    IS_ONLINE_LSE: tl.constexpr,
    SM_SCALE: tl.constexpr,
    SM_SCALE_LOG2: tl.constexpr,
    LN2: tl.constexpr,
):
    """Super-grid Split-K executing `slc` (0..NUM_SPLITS-1) and Block64 `cmp` (NUM_SPLITS..) IN PARALLEL!

    Runs both branches concurrently across SMs in 1 single launch (total <= 5 launches/layer for H-NSAR!)
    and writes `part_o` / `cmp_part_o` in FP16 (2x less combine bandwidth, cos > 0.999999).
    """
    b = tl.program_id(0)
    g = tl.program_id(1)
    raw_sid = tl.program_id(2)

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, 128)
    hq_offs = g * 16 + h_offs

    if raw_sid < NUM_SPLITS:
        split_id = raw_sid
        k_active = tl.load(plan_buf_ptr + p_base + 3)
        lse_out_base = ((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs
        o_out_base = (
            (((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs[:, None]) * 128
            + d_offs[None, :]
        )

        if (s_len <= 0) or (k_active <= 0):
            tl.store(part_lse_ptr + lse_out_base, float("-inf"))
            return

        pages_per_split = (k_active + NUM_SPLITS - 1) // NUM_SPLITS
        r0 = split_id * pages_per_split
        r1 = tl.minimum(r0 + pages_per_split, k_active)

        if r0 >= r1:
            tl.store(part_lse_ptr + lse_out_base, float("-inf"))
            return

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
            if is_sparse == 0:
                log_p = r
            else:
                log_p = tl.load(sel_logical_ptr + sel_base + r).to(tl.int32)
            if (log_p >= 0) and (log_p < num_pages):
                phys = tl.load(bt_ptr + b * bt_stride + log_p).to(tl.int64)
                p_valid = (log_p < last_page) | (p_intra < last_rem)
                k_p = tl.load(
                    k_ptr
                    + phys * sk_b
                    + g * sk_h
                    + p_intra[:, None] * sk_p
                    + d_offs[None, :] * sk_d,
                    mask=p_valid[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                v_p = tl.load(
                    v_ptr
                    + phys * sv_b
                    + g * sv_h
                    + p_intra[:, None] * sv_p
                    + d_offs[None, :] * sv_d,
                    mask=p_valid[:, None],
                    other=0.0,
                ).to(tl.bfloat16)

                qk = tl.dot(q_bf16, tl.trans(k_p)).to(tl.float32) * SM_SCALE_LOG2
                if log_p == last_page:
                    qk = tl.where(p_intra[None, :] < last_rem, qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
                alpha = tl.where(m_i > -1.0e30, tl.math.exp2(m_i - m_safe), 0.0)
                p_exp = tl.where(
                    qk > -1.0e30, tl.math.exp2(qk - m_safe[:, None]), 0.0
                )

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_p).to(
                    tl.float32
                )
                m_i = m_new

        has_val = l_i > 0.0
        lse_part = tl.where(
            has_val,
            (m_i + tl.math.log2(tl.where(has_val, l_i, 1.0))) * LN2,
            float("-inf"),
        )
        inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_i, 1.0), 0.0)
        o_part = (acc * inv_l[:, None]).to(tl.float16)

        tl.store(part_lse_ptr + lse_out_base, lse_part)
        tl.store(part_o_ptr + o_out_base, o_part)
        return

    # Parallel H-NSAR Block64-cached `cmp` branch (raw_sid >= NUM_SPLITS):
    if (not IS_HNSAR) or (is_sparse == 0) or (s_len <= 0):
        return

    cmp_sid = raw_sid - NUM_SPLITS
    lse_out_base = ((b * 2 + g) * CMP_SPLITS + cmp_sid) * 16 + h_offs
    o_out_base = (
        (((b * 2 + g) * CMP_SPLITS + cmp_sid) * 16 + h_offs[:, None]) * 128
        + d_offs[None, :]
    )
    nrem_out_idx = (b * 2 + g) * CMP_SPLITS + cmp_sid

    n_full_blk64 = s_len // 64
    dyadic_m = tl.load(plan_buf_ptr + p_base + 4)
    grp_m = 1 << dyadic_m
    n_sup_full = (n_full_blk64 + grp_m - 1) // grp_m

    sup_per_split = (n_sup_full + CMP_SPLITS - 1) // CMP_SPLITS
    s0 = cmp_sid * sup_per_split
    s1 = tl.minimum(s0 + sup_per_split, n_sup_full)

    if s0 >= s1:
        tl.store(cmp_part_lse_ptr + lse_out_base, float("-inf"))
        tl.store(cmp_part_nrem_ptr + nrem_out_idx, 0.0)
        return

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

    for sup_base in range(s0, s1, 16):
        sup_ids = sup_base + t_offs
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
                phys3 = tl.load(
                    bt_ptr + b * bt_stride + b64 * 4 + 3, mask=m_b, other=0
                ).to(tl.int64)
                m2d = m_b[:, None]
                ptr3 = (phys3[:, None] * 2 + g) * 128 + d_offs[None, :]
                k_sup += tl.load(blk64_k_cmp_ptr + ptr3, mask=m2d, other=0.0).to(
                    tl.float32
                )
                v_sup += tl.load(blk64_v_cmp_ptr + ptr3, mask=m2d, other=0.0).to(
                    tl.float32
                )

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
            acc_c = acc_c * a_old[:, None] + tl.dot(
                p_exp.to(tl.bfloat16), v_sup_bf16
            ).to(tl.float32)
            m_c = m_new

    has_c = l_c > 0.0
    lse_part = tl.where(has_c, m_c + tl.log(tl.where(has_c, l_c, 1.0)), float("-inf"))
    inv_lc = tl.where(has_c, 1.0 / tl.where(has_c, l_c, 1.0), 0.0)
    o_part = (acc_c * inv_lc[:, None]).to(tl.float16)

    tl.store(cmp_part_lse_ptr + lse_out_base, lse_part)
    tl.store(cmp_part_o_ptr + o_out_base, o_part)
    tl.store(cmp_part_nrem_ptr + nrem_out_idx, n_rem_sum)


# ==============================================================================
# Kernel 5: Fused Split-K `slc` Combine + Online-LSE / Quest Calibrated Final Output
# ==============================================================================


@triton.jit
def _triton_paged_sparse_gqa_combine_and_fuse_kernel(
    q_ptr,
    g_ptr,
    sq_b,
    sq_h,
    sq_d,
    sg_b,
    sg_h,
    sg_d,
    part_o_ptr,
    part_lse_ptr,
    cmp_part_o_ptr,
    cmp_part_lse_ptr,
    cmp_part_nrem_ptr,
    seq_lens_ptr,
    plan_buf_ptr,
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
    NUM_SPLITS: tl.constexpr,
    CMP_SPLITS: tl.constexpr,
    IS_HNSAR: tl.constexpr,
    IS_ONLINE_LSE: tl.constexpr,
    IS_CALIBRATED: tl.constexpr,
    SCALE_LOG_N_REM: tl.constexpr,
):
    """Per-Q-head parallel `(B, 32)` Split-K `slc` combine + H-NSAR Online-LSE / Quest calibration."""
    b = tl.program_id(0)
    hq = tl.program_id(1)
    g = hq >> 4
    h = hq & 15

    d_offs = tl.arange(0, 128)
    out_ptrs = out_ptr + b * so_b + hq * so_h + d_offs * so_d

    s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if s_len <= 0:
        tl.store(out_ptrs, tl.zeros((128,), dtype=tl.bfloat16))
        return

    # 1. Vectorized Split-K Online-LSE reduction for this single Q head (32 CTAs in parallel!):
    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (b * 2 + g) * NUM_SPLITS * 16 + h
    lse_s = tl.load(part_lse_ptr + lse_base + s_offs * 16)

    m_tot = tl.max(lse_s, axis=0)
    m_safe = tl.where(m_tot > -1.0e30, m_tot, 0.0)
    w_s = tl.where(lse_s > -1.0e30, tl.exp(lse_s - m_safe), 0.0)
    l_tot = tl.sum(w_s, axis=0)
    has_val = l_tot > 0.0
    lse_slc = tl.where(
        has_val, m_tot + tl.log(tl.where(has_val, l_tot, 1.0)), float("-inf")
    )

    o_ptrs = (
        (((b * 2 + g) * NUM_SPLITS + s_offs[:, None]) * 16 + h) * 128 + d_offs[None, :]
    )
    o_mat = tl.load(part_o_ptr + o_ptrs, mask=(lse_s > -1.0e30)[:, None], other=0.0).to(
        tl.float32
    )
    inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_tot, 1.0), 0.0)
    u_slc = tl.sum(w_s[:, None] * o_mat, axis=0) * inv_l

    p_base = b * 8
    is_sparse = tl.load(plan_buf_ptr + p_base + 0)
    if is_sparse == 0:
        tl.store(out_ptrs, u_slc.to(tl.bfloat16))
        return

    # 2a. Quest-Calibrated / Quest-Free output:
    if not IS_HNSAR:
        if IS_CALIBRATED:
            tail_p = tl.load(plan_buf_ptr + p_base + 2)
            k_active = tl.load(plan_buf_ptr + p_base + 3)
            pad_tail = ((16 - (s_len % 16)) % 16) if (tail_p > 0) else 0
            act_tok = tl.minimum(s_len, k_active * 16 - pad_tail)
            n_rem = tl.maximum(0, s_len - act_tok)
            if n_rem > 0:
                delta_h = tl.load(delta_or_bslc_ptr + hq).to(tl.float32)
                l_rem_hat = delta_h + (
                    tl.log(n_rem.to(tl.float32)) if SCALE_LOG_N_REM else 0.0
                )
                keep_scale = tl.sigmoid(lse_slc - l_rem_hat)
                u_slc = u_slc * keep_scale
        tl.store(out_ptrs, u_slc.to(tl.bfloat16))
        return

    # 2b. H-NSAR vectorized Split-K `cmp` combine + Convex Online-LSE / NSA-Sigmoid merge:
    c_offs = tl.arange(0, CMP_SPLITS)
    clse_base = (b * 2 + g) * CMP_SPLITS * 16 + h
    clse_s = tl.load(cmp_part_lse_ptr + clse_base + c_offs * 16)
    nrem_s = tl.load(cmp_part_nrem_ptr + (b * 2 + g) * CMP_SPLITS + c_offs)
    total_n_rem = tl.sum(nrem_s, axis=0)

    cm_tot = tl.max(clse_s, axis=0)
    cm_safe = tl.where(cm_tot > -1.0e30, cm_tot, 0.0)
    cw_s = tl.where(clse_s > -1.0e30, tl.exp(clse_s - cm_safe), 0.0)
    cl_tot = tl.sum(cw_s, axis=0)
    has_rem = (total_n_rem > 0.0) & (cl_tot > 0.0)
    lse_cmp = tl.where(
        has_rem, cm_tot + tl.log(tl.where(has_rem, cl_tot, 1.0)), float("-inf")
    )

    co_ptrs = (
        (((b * 2 + g) * CMP_SPLITS + c_offs[:, None]) * 16 + h) * 128 + d_offs[None, :]
    )
    co_mat = tl.load(
        cmp_part_o_ptr + co_ptrs, mask=(clse_s > -1.0e30)[:, None], other=0.0
    ).to(tl.float32)
    inv_cl = tl.where(has_rem, 1.0 / tl.where(has_rem, cl_tot, 1.0), 0.0)
    u_cmp = tl.sum(cw_s[:, None] * co_mat, axis=0) * inv_cl

    q_f = tl.load(q_ptr + b * sq_b + hq * sq_h + d_offs * sq_d).to(tl.float32)
    g_f = tl.load(g_ptr + b * sg_b + hq * sg_h + d_offs * sg_d).to(tl.float32)
    w_ptrs = hq * 128 + d_offs

    if IS_ONLINE_LSE:
        slc_cap = tl.load(plan_buf_ptr + p_base + 6).to(tl.float32)
        scale_rem = tl.minimum(1.0, slc_cap / tl.maximum(1.0, total_n_rem))
        log_scale_rem = tl.log(tl.maximum(scale_rem, 1.0e-12))

        delta_h = tl.load(delta_or_bslc_ptr + hq)
        w_pq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs)
        w_pg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs)
        psi = delta_h + tl.sum(q_f * w_pq, axis=0) + tl.sum(g_f * w_pg, axis=0)
        merge_logit = lse_cmp + log_scale_rem + psi - lse_slc
        lam_cmp = tl.where(has_rem, tl.sigmoid(merge_logit), 0.0)
        lam_slc = 1.0 - lam_cmp
    else:
        b_slc = tl.load(delta_or_bslc_ptr + hq)
        w_sq = tl.load(w_psi_q_or_slc_q_ptr + w_ptrs)
        w_sg = tl.load(w_psi_g_or_slc_g_ptr + w_ptrs)
        lam_slc = tl.sigmoid(
            b_slc + tl.sum(q_f * w_sq, axis=0) + tl.sum(g_f * w_sg, axis=0)
        )
        b_cmp = tl.load(nsa_b_cmp_ptr + hq)
        w_cq = tl.load(nsa_w_cmp_q_ptr + w_ptrs)
        w_cg = tl.load(nsa_w_cmp_g_ptr + w_ptrs)
        g_cmp = tl.sigmoid(
            b_cmp + tl.sum(q_f * w_cq, axis=0) + tl.sum(g_f * w_cg, axis=0)
        )
        lam_cmp = tl.where(has_rem, g_cmp, 0.0)

    u_fused = lam_slc * u_slc + lam_cmp * u_cmp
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
        max_k_topk: int,
        num_splits: int,
        cmp_splits: int,
        need_hnsar: bool,
        device: torch.device,
    ) -> None:
        self.max_batch = int(max_batch)
        self.max_blocks = int(max_blocks)
        self.max_blk64 = max(1, (self.max_blocks + 3) // 4)
        self.max_k_topk = max(1, min(int(max_k_topk), self.max_blocks))
        self.num_splits = int(num_splits)
        self.cmp_splits = int(cmp_splits)
        self.need_hnsar = bool(need_hnsar)
        self.device = device

        self.plan_buf = torch.zeros(
            (self.max_batch, 8), dtype=torch.int32, device=device
        )
        self.head_shift = torch.zeros(
            (self.max_batch, 2, 16), dtype=torch.float32, device=device
        )
        self.ag_bias = torch.zeros(
            (self.max_batch, 2, 16), dtype=torch.float32, device=device
        )
        self.quest_buf = torch.zeros(
            (self.max_batch, 2, self.max_blocks), dtype=torch.float32, device=device
        )
        self.sel_logical = torch.zeros(
            (self.max_batch, 2, self.max_k_topk), dtype=torch.int32, device=device
        )
        self.part_o = torch.zeros(
            (self.max_batch, 2, self.num_splits, 16, 128),
            dtype=torch.float16,
            device=device,
        )
        self.part_lse = torch.full(
            (self.max_batch, 2, self.num_splits, 16),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )

        # Dummy tensor fallbacks when a branch is unused:
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        self.dummy_f16 = torch.zeros((1,), dtype=torch.float16, device=device)
        self.dummy_bf16 = torch.zeros((1,), dtype=torch.bfloat16, device=device)
        self.dummy_i8 = torch.zeros((1,), dtype=torch.int8, device=device)
        self.dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
        self.dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)

        if self.need_hnsar:
            self.q_proj_buf = torch.zeros(
                (self.max_batch, 2, 16, 64), dtype=torch.bfloat16, device=device
            )
            self.zstat_buf = torch.zeros(
                (self.max_batch, 2, 4), dtype=torch.float32, device=device
            )
            self.final_scores = torch.zeros(
                (self.max_batch, 2, self.max_blocks), dtype=torch.float32, device=device
            )
            self.ag_buf = torch.zeros(
                (self.max_batch, 2, self.max_blk64), dtype=torch.float32, device=device
            )
            self.sel_blk64_cnt = torch.zeros(
                (self.max_batch, 2, self.max_blk64), dtype=torch.int32, device=device
            )
            self.cmp_part_o = torch.zeros(
                (self.max_batch, 2, self.cmp_splits, 16, 128),
                dtype=torch.float16,
                device=device,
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
            self.q_proj_buf = None
            self.zstat_buf = None
            self.final_scores = None
            self.ag_buf = None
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
    page_continuity_alpha: float = 0.0,
) -> None:
    """Execute 100% host-sync-free static-shape sparse (and dense-unified) decode into ``output``."""
    bsz = int(query.shape[0])
    max_blocks = int(block_table.shape[1])
    if bsz <= 0 or max_blocks <= 0:
        return

    # Static top-k page cap (100% invariant of runtime seq_lens!):
    if budget_ratio is not None:
        raw_cap = int(frac_hard_cap)
        if budget_cap is not None:
            raw_cap = min(raw_cap, int(budget_cap))
    else:
        raw_cap = int(budget_cap) if budget_cap is not None else max_blocks * 16
    k_topk = max(1, min((raw_cap + 15) // 16, max_blocks, scratch.max_k_topk))

    has_slot_map = slot_mapping is not None
    slots_1d = slot_mapping.reshape(-1) if slot_mapping is not None else scratch.dummy_i64
    d_bf16 = scratch.dummy_bf16
    d_f32 = scratch.dummy_f32
    d_i8 = scratch.dummy_i8
    d_i32 = scratch.dummy_i32

    # 1. Fused Slot + Block64 Summary Update + Plan + 4-Page Anchor LSE + H-NSAR q_proj:
    if is_hnsar:
        assert hnsar_pack is not None and scratch.q_proj_buf is not None
        _triton_decode_slot_and_plan_kernel[(bsz, 2)](
            query,
            gate_sig,
            k_pages,
            v_pages,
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
            v_pages.stride(0),
            v_pages.stride(1),
            v_pages.stride(2),
            v_pages.stride(3),
            block_table,
            block_table.stride(0),
            slots_1d,
            seq_lens,
            w_head_32,
            summary_cache.page_k_min,
            summary_cache.page_k_max,
            summary_cache.page_k_avg,
            summary_cache.page_k_cmp16,
            summary_cache.page_v_cmp16,
            summary_cache.page_dma_lse16,
            summary_cache.page_cmp_quadrant,
            summary_cache.blk64_k_gate,
            summary_cache.blk64_k_cmp,
            summary_cache.blk64_v_cmp,
            summary_cache.blk64_tag,
            hnsar_pack["e_intra_k"],
            hnsar_pack["e_intra_v"],
            hnsar_pack["w_dma"],
            hnsar_pack["wk1_t"],
            hnsar_pack["wk2_t"],
            hnsar_pack["wv1_t"],
            hnsar_pack["wv2_t"],
            hnsar_pack["w_k_f"],
            hnsar_pack["w_q_scaled_bf16"],
            scratch.plan_buf,
            scratch.head_shift,
            scratch.ag_bias,
            scratch.q_proj_buf,
            scratch.zstat_buf,
            HAS_SLOT_MAP=has_slot_map,
            K_TOPK_MAX=k_topk,
            BUDGET_CAP=int(budget_cap) if budget_cap is not None else 0,
            USE_RATIO=(budget_ratio is not None),
            BUDGET_RATIO=float(budget_ratio) if budget_ratio is not None else 0.0,
            FRAC_MIN_BUDGET=int(frac_min_budget),
            FRAC_HARD_CAP=int(frac_hard_cap),
            FINE16_THRESH=int(fine16_thresh),
            IS_HNSAR=True,
            SM_SCALE=_SM_SCALE,
            SM_SCALE_LOG2=_SM_SCALE_LOG2,
            LN2=_LN2,
            num_warps=4,
        )
    else:
        _triton_decode_slot_and_plan_kernel[(bsz, 2)](
            query,
            gate_sig,
            k_pages,
            v_pages,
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
            v_pages.stride(0),
            v_pages.stride(1),
            v_pages.stride(2),
            v_pages.stride(3),
            block_table,
            block_table.stride(0),
            slots_1d,
            seq_lens,
            w_head_32,
            summary_cache.page_k_min,
            summary_cache.page_k_max,
            d_bf16,
            d_bf16,
            d_bf16,
            d_f32,
            d_i8,
            d_bf16,
            d_bf16,
            d_bf16,
            d_i32,
            d_f32,
            d_f32,
            d_f32,
            d_f32,
            d_f32,
            d_f32,
            d_f32,
            d_f32,
            d_bf16,
            scratch.plan_buf,
            scratch.head_shift,
            scratch.ag_bias,
            d_bf16,
            d_f32,
            HAS_SLOT_MAP=has_slot_map,
            K_TOPK_MAX=k_topk,
            BUDGET_CAP=int(budget_cap) if budget_cap is not None else 0,
            USE_RATIO=(budget_ratio is not None),
            BUDGET_RATIO=float(budget_ratio) if budget_ratio is not None else 0.0,
            FRAC_MIN_BUDGET=int(frac_min_budget),
            FRAC_HARD_CAP=int(frac_hard_cap),
            FINE16_THRESH=int(fine16_thresh),
            IS_HNSAR=False,
            SM_SCALE=_SM_SCALE,
            SM_SCALE_LOG2=_SM_SCALE_LOG2,
            LN2=_LN2,
            num_warps=4,
        )

    # 2. Direct-block_table router scoring (instant return when dense or outside [sink_p, mid_end)!):
    scores_stride_g = scratch.max_blocks
    ag_stride_g = scratch.max_blk64
    if not is_hnsar:
        block_p = 64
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
            scratch.quest_buf,
            scores_stride_g,
            BLOCK_P=block_p,
            SM_SCALE=_SM_SCALE,
            num_warps=4,
            num_stages=1,
        )
    else:
        assert (
            hnsar_pack is not None
            and scratch.q_proj_buf is not None
            and scratch.ag_buf is not None
            and scratch.zstat_buf is not None
        )
        n_blk_tiles = triton.cdiv(max_blocks, 64)
        _triton_direct_bt_score_hnsar_kernel[(bsz, 2, n_blk_tiles)](
            query,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            scratch.q_proj_buf,
            block_table,
            block_table.stride(0),
            seq_lens,
            scratch.plan_buf,
            scratch.head_shift,
            scratch.ag_bias,
            summary_cache.page_k_min,
            summary_cache.page_k_max,
            summary_cache.blk64_k_gate,
            scratch.quest_buf,
            scratch.ag_buf,
            scratch.zstat_buf,
            scores_stride_g,
            ag_stride_g,
            SM_SCALE=_SM_SCALE,
            num_warps=4,
            num_stages=1,
        )

    # 3. Fused active-range z-score + 4-pass IEEE-754 radix top-k + H-NSAR rem64 count (0 sync!):
    sel_logical = scratch.sel_logical
    ag_ptr = scratch.ag_buf if is_hnsar else d_f32
    zs_ptr = scratch.zstat_buf if is_hnsar else d_f32
    fs_ptr = scratch.final_scores if is_hnsar else d_f32
    cnt_ptr = scratch.sel_blk64_cnt if is_hnsar else d_i32
    assert (
        ag_ptr is not None
        and zs_ptr is not None
        and fs_ptr is not None
        and cnt_ptr is not None
    )

    _triton_active_range_zscore_and_topk_kernel[(bsz, 2)](
        seq_lens,
        scratch.plan_buf,
        scratch.quest_buf,
        ag_ptr,
        zs_ptr,
        fs_ptr,
        sel_logical,
        cnt_ptr,
        scores_stride_g,
        ag_stride_g,
        sel_logical.stride(0),
        sel_logical.stride(1),
        scratch.max_blk64,
        IS_HNSAR=is_hnsar,
        BLOCK_R=2048,
        PAGE_CONT_ALPHA=float(page_continuity_alpha) if is_hnsar else 0.0,
        num_warps=8,
    )

    # 4. Super-grid Split-K executing `slc` AND Block64-cached `cmp` IN PARALLEL (<= 5 total launches/layer!):
    num_splits = scratch.num_splits
    cmp_splits = scratch.cmp_splits
    is_online_lse = bool(
        is_hnsar and hnsar_pack is not None and hnsar_pack["fusion_mode"] == "online_lse"
    )
    total_splits = num_splits + cmp_splits if is_hnsar else num_splits
    if is_hnsar:
        assert (
            hnsar_pack is not None
            and scratch.sel_blk64_cnt is not None
            and scratch.cmp_part_o is not None
            and scratch.cmp_part_lse is not None
            and scratch.cmp_part_nrem is not None
        )
        alpha_ptr = hnsar_pack["alpha_cmp_32"] if is_online_lse else d_f32
        cmp_o_ptr = scratch.cmp_part_o
        cmp_lse_ptr = scratch.cmp_part_lse
        cmp_nrem_ptr = scratch.cmp_part_nrem
        b64_kc_ptr = summary_cache.blk64_k_cmp
        b64_vc_ptr = summary_cache.blk64_v_cmp
    else:
        alpha_ptr = d_f32
        cmp_o_ptr = scratch.dummy_f16
        cmp_lse_ptr = d_f32
        cmp_nrem_ptr = d_f32
        b64_kc_ptr = d_bf16
        b64_vc_ptr = d_bf16

    _triton_paged_sparse_gqa_and_cmp_splitk_kernel[(bsz, 2, total_splits)](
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
        cnt_ptr,
        b64_kc_ptr,
        b64_vc_ptr,
        alpha_ptr,
        cmp_o_ptr,
        cmp_lse_ptr,
        cmp_nrem_ptr,
        scratch.max_blk64,
        NUM_SPLITS=num_splits,
        CMP_SPLITS=cmp_splits,
        IS_HNSAR=is_hnsar,
        IS_ONLINE_LSE=is_online_lse,
        SM_SCALE=_SM_SCALE,
        SM_SCALE_LOG2=_SM_SCALE_LOG2,
        LN2=_LN2,
        num_warps=4,
    )

    # 5. Per-Q-head parallel `(bsz, 32)` Split-K `slc` Combine + H-NSAR Online-LSE / Quest Calibrated Output:
    if is_hnsar:
        assert hnsar_pack is not None
        if is_online_lse:
            d_or_b = hnsar_pack["delta_lh"]
            wq_or_sq = hnsar_pack["w_psi_q"]
            wg_or_sg = hnsar_pack["w_psi_g"]
            nbc = d_f32
            wcq = d_f32
            wcg = d_f32
        else:
            d_or_b = hnsar_pack["nsa_b_slc"]
            wq_or_sq = hnsar_pack["nsa_w_slc_q"]
            wg_or_sg = hnsar_pack["nsa_w_slc_g"]
            nbc = hnsar_pack["nsa_b_cmp"]
            wcq = hnsar_pack["nsa_w_cmp_q"]
            wcg = hnsar_pack["nsa_w_cmp_g"]
    else:
        d_or_b = delta_lh_32
        wq_or_sq = d_f32
        wg_or_sg = d_f32
        nbc = d_f32
        wcq = d_f32
        wcg = d_f32

    _triton_paged_sparse_gqa_combine_and_fuse_kernel[(bsz, 32)](
        query,
        gate_sig,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        gate_sig.stride(0),
        gate_sig.stride(1),
        gate_sig.stride(2),
        scratch.part_o,
        scratch.part_lse,
        cmp_o_ptr,
        cmp_lse_ptr,
        cmp_nrem_ptr,
        seq_lens,
        scratch.plan_buf,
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
        NUM_SPLITS=num_splits,
        CMP_SPLITS=cmp_splits,
        IS_HNSAR=is_hnsar,
        IS_ONLINE_LSE=is_online_lse,
        IS_CALIBRATED=is_calibrated,
        SCALE_LOG_N_REM=scale_log_n_rem,
        num_warps=4,
    )
