"""Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE `4x4-Token -> P=16` Page Indexer & Adaptive `cmp`.

Eliminates all 4 architectural blind spots of Landmark-1 (`hnsar` / `hnsar_lora`) while keeping
100% frozen 30.5B base weights + 1.8B ViT-G/14 (with optional composable `GlobalNoPELoRA`):

1. **Blind Spot 1 Fix — Exact Single-Token Query `q_t` up to `1M` + Tile-Max `P=16` Coalescing**:
   - Zero `AvgPool64(Q)` anywhere: every query token ``t`` (`B_Q = 1`) projects its own exact
     indexer query ``q_{t,r}^{idx,(g)}``.
   - Prefill groups consecutive queries into execution tiles (`Q_TILE = 16` or `64`) and aggregates
     strictly-causal completed `P=16` page scores via **tile-max**:
     ``S_{Tile, p}^{(g)} = max_{t in Tile} S_{t, p}^{(g)}`` (never averaging ``q_t`` before
     the dot product!).
2. **Blind Spot 2 & 3 Fix — Decoupled Pure-NoPE `4x4-Token` Linear-Mean -> `P=16` Indexer**:
   - Projects post-``input_layernorm`` ``hidden_states`` (`[B, T, 6656]`) directly into a dedicated
     Pure-NoPE Indexer across the 13 Global NoPE layers (`[3, 7, ..., 51]`) with **zero RoPE**.
   - Standard GGUF-clean linear + `(1 + w)` RMSNorm layout (`attn_q_proj`, `attn_k_proj`, `q_norm`,
     `k_norm`, plus optional `head_proj`) mapping 1-to-1 onto HF safetensors and `llama.cpp`
     `blk.{bid}.indexer.*` tensors.
   - Pure linear mean over every **4-token sub-block** followed by `(1 + w)` `k_norm` (unit RMS
     `~1.0`, zero channelwise Quest min/max phantom vectors!), scoring physical `P=16` page ``p``
     via:
     ``S_{t,p}^{(g)} = max_{u in {0,1,2,3}} sum_{r=1}^{H_q_per_kv} w_{t,r}^{(g)} ReLU(<q_{t,r}^{idx,(g)}, k_bar_{4p+u}^{idx,(g)}> / sqrt(d_idx))``.
3. **Unit-Scale `NVFP4` & `FP8_E4M3` Summary / Indexer Cache Quantization**:
   - Stores both `4-token` sub-block indexer keys (`72 B` vs `256 B` BF16 = `3.556x` smaller;
     `1.625 GiB -> 0.457 GiB` across 13 layers at `1M` tokens!) and optional `cmp` coarse
     summaries (`k_cmp64`, `v_cmp64`) in ``summary_kv_mode in {"bfloat16", "fp8_e4m3", "nvfp4"}``.
4. **Blind Spot 4 Fix — Adaptive Low-Budget `cmp` Cap + First-Class `enable_cmp` Switch**:
   - ``enable_cmp=False``: ``cmp = 0``, `100%` of ``B_eff - anchor`` goes to `slc` `P=16` pages
     (zero `cmp` tensors needed — clean standalone GGUF export & exact `cmp=ON` vs `cmp=OFF`
     ablation on the identical checkpoint).
   - ``enable_cmp=True``: adaptive `cmp` cap (`<= 64` at `B <= 1,024`, `<= 128` at `B = 2,048`,
     `<= 512` at `B = 4,096`, `<= 1,024` at `B >= 8,192`) via dyadic ``2^m`` Online-LSE merge.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    compat_flash_attn_func,
    ensure_runtime_path,
)

ensure_runtime_path()

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kv_cache.hierarchical_paged_kv import HierarchicalPagedKVCache, KVCacheMode
from ..kv_cache.summary_quantization import (
    QuantizedSummaryTensor,
    SummaryKVMode,
    dequantize_fp8_e4m3_per_vector,
    normalize_summary_kv_mode,
    quantize_dequantize_summary,
    quantize_fp8_e4m3_per_vector,
)
from .background_summary import (
    FusionMode,
    HNSARBranchFusion,
    HNSARCoarseCompressionBranch,
    _SharedHNSARKernelWorkspaces,
    build_flex_block_mask_from_2kv,
    _get_compiled_flex_attention,
)
from .experimental_bg_summary_v2 import (
    DEFAULT_BG_BUDGET_RATIO,
    AdditiveBGBudgetPlan,
    BlockSummaryV2Cache,
    ExperimentalBackgroundSummaryV2,
    ExperimentalBGv2Config,
    GateMode,
    build_block64_mean_and_energy,
    compute_additive_bg_budget_plan,
    compute_decode_n_rem_from_selected_pages,
    pool_dyadic_pyramid_with_energy,
)

HNSARv3PrefillBackend = Literal["auto", "triton", "flex", "reference"]
BGVersion = Literal["v1", "v2"]


def normalize_bg_version(raw: str | None, default: BGVersion = "v1") -> BGVersion:
    """Normalize Background Summary version specifier (`'v1' | 'v2'`)."""
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if not s:
        return default
    if s in ("v1", "1", "legacy"):
        return "v1"
    if s in ("v2", "2", "additive", "experimental_v2"):
        return "v2"
    raise ValueError(f"Unsupported bg_version={raw!r}; expected 'v1' or 'v2'.")
HNSAR_V3_SCHEMA_VERSION: str = "3.0"
_INV_SOFTPLUS_1: float = math.log(math.e - 1.0)  # softplus(0 + _INV_SOFTPLUS_1) == 1.0
_LOG2E: float = 1.4426950408889634
_LN2: float = math.log(2.0)


if triton is not None:

    @triton.jit
    def _triton_fused_qnorm_softplus_kernel(
        qkh_ptr,
        s_row,
        q_norm_w_ptr,
        q_out_ptr,
        sb_q,
        sh_q,
        st_q,
        hw_out_ptr,
        sb_w,
        sh_w,
        st_w,
        n_total,
        t_len,
        H_Q: tl.constexpr,
        H_Q_PAD: tl.constexpr,
        HAS_HEAD_PROJ: tl.constexpr,
        NORM_EPS: tl.constexpr,
        INV_SOFTPLUS_1: tl.constexpr,
    ):
        """Fused `(1 + w)` `q_norm` + `softplus(x + ln(e-1))` epilogue after single `[W_q; W_head; W_k]` GEMM."""
        n = tl.program_id(0)
        if n >= n_total:
            return
        zero64 = tl.zeros((), dtype=tl.int64)
        n64 = n + zero64
        b64 = (n // t_len) + zero64
        t64 = (n % t_len) + zero64
        row_ptr = qkh_ptr + n64 * s_row

        d128 = tl.arange(0, 128)
        qw = 1.0 + tl.load(q_norm_w_ptr + d128).to(tl.float32)

        for h in tl.static_range(0, H_Q):
            q_vec = tl.load(row_ptr + h * 128 + d128).to(tl.float32)
            rms_inv = tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) * (1.0 / 128.0) + NORM_EPS)
            q_normed = q_vec * rms_inv * qw
            tl.store(
                q_out_ptr + b64 * sb_q + h * sh_q + t64 * st_q + d128,
                q_normed.to(q_out_ptr.dtype.element_ty),
            )

        if HAS_HEAD_PROJ:
            h_offs = tl.arange(0, H_Q_PAD)
            h_mask = h_offs < H_Q
            raw_w = tl.load(row_ptr + H_Q * 128 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            z = raw_w + INV_SOFTPLUS_1
            sp = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
            tl.store(
                hw_out_ptr + b64 * sb_w + h_offs * sh_w + t64 * st_w,
                sp,
                mask=h_mask,
            )

    @triton.jit
    def _triton_build_prefill_sorted_sel_pages_kernel(
        scores_ptr,
        ss_bg,
        ss_r,
        ss_p,
        sel_p_ptr,
        sel_cnt_ptr,
        n_rem_ptr,
        seq_len,
        q_offset,
        q_len,
        q_tile_size,
        qt_start,
        num_tiles,
        num_pages,
        max_sel_p,
        seq_sink_p,
        seq_tail_p,
        seq_dyadic_m,
        n_cmp,
        BUDGET_CAP: tl.constexpr,
        USE_RATIO: tl.constexpr,
        BUDGET_RATIO: tl.constexpr,
        FRAC_MIN_BUDGET: tl.constexpr,
        FRAC_HARD_CAP: tl.constexpr,
        ENABLE_CMP: tl.constexpr,
        BASE_CMP_BLK: tl.constexpr,
        WRITE_N_REM: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Mask-free GPU Top-K + Anchor page index builder emitting strictly sorted `sel_p` & `sel_cnt`."""
        bg = tl.program_id(0)
        r = tl.program_id(1)

        qt_g = qt_start + r
        t_first = tl.maximum(q_offset, qt_g * q_tile_size)
        q_end_tok = q_offset + q_len - 1
        t_last = tl.minimum(seq_len - 1, tl.minimum(q_end_tok, (qt_g + 1) * q_tile_size - 1))

        offs = tl.arange(0, BLOCK_R)
        out_base = (bg * num_tiles + r) * max_sel_p
        cnt_idx = bg * num_tiles + r

        if (t_last < 0) or (t_first > q_end_tok):
            tl.store(sel_cnt_ptr + cnt_idx, 0)
            if WRITE_N_REM:
                nrem_base = (bg * num_tiles + r) * n_cmp
                for c0 in range(0, n_cmp, BLOCK_R):
                    c = c0 + offs
                    tl.store(n_rem_ptr + nrem_base + c, 0, mask=c < n_cmp)
            return

        prefix_len = t_last + 1
        if USE_RATIO:
            scaled_16 = 16 * tl.floor((BUDGET_RATIO * prefix_len.to(tl.float32)) / 16.0).to(tl.int32)
            b_eff = tl.maximum(16, scaled_16)
            b_eff = tl.maximum(FRAC_MIN_BUDGET, b_eff)
            b_eff = tl.minimum(FRAC_HARD_CAP, b_eff)
            b_eff = tl.minimum(prefix_len, b_eff)
            if BUDGET_CAP > 0:
                b_eff = tl.minimum(b_eff, BUDGET_CAP)
        elif BUDGET_CAP > 0:
            b_eff = tl.minimum(prefix_len, BUDGET_CAP)
        else:
            b_eff = prefix_len

        t_first_p = t_first // 16
        t_last_p = tl.minimum(num_pages - 1, t_last // 16)
        total_causal_p = t_last_p + 1
        is_row_dense = 1 if (b_eff >= prefix_len) else 0

        row_slc_dyn_p = total_causal_p
        if is_row_dense == 0:
            if b_eff >= 4096:
                anc_tok = 512
            elif b_eff >= 1024:
                anc_tok = 256
            elif b_eff >= 512:
                anc_tok = 192
            elif b_eff >= 256:
                anc_tok = 128
            elif b_eff >= 128:
                anc_tok = 64
            else:
                anc_ps = tl.maximum(1, (b_eff // 16) // 2)
                sp_s = 1 if (anc_ps >= 3) else 0
                tp_s = tl.maximum(1, anc_ps - sp_s)
                anc_tok = (sp_s + tp_s) * 16

            if ENABLE_CMP:
                avail = tl.maximum(0, b_eff - anc_tok)
                if avail <= 0:
                    cmp_cap = 0
                elif b_eff <= 1024:
                    raw_c = tl.minimum(64, tl.maximum(16, avail // 4)) if (avail >= 16) else avail
                    cmp_cap = tl.minimum(raw_c, avail)
                elif b_eff <= 2048:
                    cmp_cap = tl.minimum(128, avail)
                elif b_eff <= 4096:
                    cmp_cap = tl.minimum(512, avail)
                else:
                    cmp_cap = tl.minimum(1024, avail)

                base_blk64 = (prefix_len + BASE_CMP_BLK - 1) // BASE_CMP_BLK
                cmp_max = tl.minimum(base_blk64, cmp_cap)
                if cmp_max <= 0:
                    cmp_total_blocks = 0
                else:
                    dm = 0
                    for _ in tl.static_range(12):
                        if ((BASE_CMP_BLK << dm) * cmp_max) < prefix_len:
                            dm += 1
                    row_cmp_blk = BASE_CMP_BLK << dm
                    cmp_total_blocks = (prefix_len + row_cmp_blk - 1) // row_cmp_blk
                row_slc_dyn_p = tl.maximum(0, b_eff - anc_tok - cmp_total_blocks) // 16
            else:
                row_slc_dyn_p = tl.maximum(0, b_eff - anc_tok) // 16

        t_tail_start = tl.minimum(t_first_p, tl.maximum(0, t_last_p + 1 - seq_tail_p))
        avail_cand = tl.maximum(0, t_tail_start - seq_sink_p)
        k_take = tl.minimum(avail_cand, row_slc_dyn_p)

        if (is_row_dense == 1) or (k_take >= avail_cand):
            total_cnt = tl.minimum(total_causal_p, max_sel_p)
            for p0 in range(0, total_cnt, BLOCK_R):
                p = p0 + offs
                tl.store(sel_p_ptr + out_base + p, p, mask=p < total_cnt)
            tl.store(sel_cnt_ptr + cnt_idx, total_cnt)
        else:
            # 1. Sink anchors [0 .. seq_sink_p):
            for s0 in range(0, seq_sink_p, BLOCK_R):
                p = s0 + offs
                tl.store(sel_p_ptr + out_base + p, p, mask=(p < seq_sink_p) & (p < max_sel_p))

            # 2. Exact 4-pass 32-bit IEEE-754 Radix Top-K over [seq_sink_p .. t_tail_start), emitted sorted!
            if k_take > 0:
                cand_start = seq_sink_p
                cand_end = t_tail_start
                sc_base = bg * ss_bg + r * ss_r
                bins = tl.arange(0, 256)
                rem_k = k_take
                prefix = tl.zeros((), dtype=tl.uint32)

                for pass_i in tl.static_range(0, 4):
                    shift = 24 - pass_i * 8
                    hist = tl.zeros((256,), dtype=tl.int32)
                    for start in range(cand_start, cand_end, BLOCK_R):
                        p = start + offs
                        m = p < cand_end
                        val = tl.load(scores_ptr + sc_base + p * ss_p, mask=m, other=float("-inf"))
                        bits = val.to(tl.uint32, bitcast=True)
                        ord_u = bits ^ tl.where(
                            (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                        )
                        if pass_i == 0:
                            match = m
                        elif pass_i == 1:
                            match = m & ((ord_u & 0xFF000000) == prefix)
                        elif pass_i == 2:
                            match = m & ((ord_u & 0xFFFF0000) == prefix)
                        else:
                            match = m & ((ord_u & 0xFFFFFF00) == prefix)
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

                thresh32 = prefix
                eq_rem = rem_k
                emitted = 0
                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    val = tl.load(scores_ptr + sc_base + p * ss_p, mask=m, other=float("-inf"))
                    bits = val.to(tl.uint32, bitcast=True)
                    ord_u = bits ^ tl.where(
                        (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                    )
                    is_gt = m & (ord_u > thresh32)
                    is_eq = m & (ord_u == thresh32)
                    eq_cs = tl.cumsum(is_eq.to(tl.int32), axis=0)
                    take_eq = is_eq & (eq_cs <= eq_rem)
                    take = is_gt | take_eq
                    t_i = take.to(tl.int32)
                    t_cs = tl.cumsum(t_i, axis=0)
                    pos = seq_sink_p + emitted + t_cs - 1
                    valid_w = take & ((emitted + t_cs) <= k_take) & (pos < max_sel_p)
                    tl.store(sel_p_ptr + out_base + pos, p, mask=valid_w)
                    emitted += tl.sum(t_i, axis=0)
                    eq_rem = tl.maximum(0, eq_rem - tl.sum(take_eq.to(tl.int32), axis=0))

            # 3. Tail anchors [t_tail_start .. t_last_p]:
            tail_cnt = t_last_p - t_tail_start + 1
            tail_out_start = seq_sink_p + k_take
            for t0 in range(0, tail_cnt, BLOCK_R):
                idx = t0 + offs
                out_pos = tail_out_start + idx
                tl.store(
                    sel_p_ptr + out_base + out_pos,
                    t_tail_start + idx,
                    mask=(idx < tail_cnt) & (out_pos < max_sel_p),
                )
            total_cnt = tl.minimum(tail_out_start + tail_cnt, max_sel_p)
            tl.store(sel_cnt_ptr + cnt_idx, total_cnt)

        # Optional direct `n_rem_tile` builder for `[Experimental]` BG ON (zero dense mask needed!):
        if WRITE_N_REM:
            cmp_blk = BASE_CMP_BLK << seq_dyadic_m
            pages_per_cmp = cmp_blk >> 4
            nrem_base = (bg * num_tiles + r) * n_cmp
            for c0 in range(0, n_cmp, BLOCK_R):
                c = c0 + offs
                in_c = c < n_cmp
                completed = ((c + 1) * cmp_blk) <= t_first
                valid_c_tok = tl.minimum(cmp_blk, tl.maximum(0, seq_len - c * cmp_blk))
                tl.store(
                    n_rem_ptr + nrem_base + c,
                    tl.where(in_c & completed, valid_c_tok, 0),
                    mask=in_c,
                )
            tl.debug_barrier()

            cur_cnt = tl.load(sel_cnt_ptr + cnt_idx).to(tl.int32)
            for i0 in range(0, cur_cnt, BLOCK_R):
                idx = i0 + offs
                in_i = idx < cur_cnt
                p_sel = tl.load(sel_p_ptr + out_base + idx, mask=in_i, other=0).to(tl.int32)
                c_sel = p_sel // pages_per_cmp
                m_sub = in_i & (c_sel < n_cmp) & (((c_sel + 1) * cmp_blk) <= t_first)
                p_tok = tl.minimum(16, tl.maximum(0, seq_len - p_sel * 16))
                safe_c = tl.where(m_sub, c_sel, 0)
                tl.atomic_add(n_rem_ptr + nrem_base + safe_c, -p_tok, mask=m_sub)

    @triton.jit
    def _triton_compact_p16_mask_kernel(
        mask_ptr,
        sm_g,
        sm_r,
        sm_p,
        sel_p_ptr,
        sel_cnt_ptr,
        num_tiles,
        num_pages,
        max_sel_p,
        BLOCK_P: tl.constexpr,
    ):
        g = tl.program_id(0)
        r = tl.program_id(1)
        row_base = g * sm_g + r * sm_r
        out_base = (g * num_tiles + r) * max_sel_p
        cnt = tl.zeros((), dtype=tl.int32)
        p_offs = tl.arange(0, BLOCK_P)
        for p0 in range(0, num_pages, BLOCK_P):
            p_idx = p0 + p_offs
            in_p = p_idx < num_pages
            m_val = tl.load(mask_ptr + row_base + p_idx * sm_p, mask=in_p, other=0) != 0
            m_i = m_val.to(tl.int32)
            cs = tl.cumsum(m_i, axis=0)
            out_pos = cnt + cs - 1
            tl.store(
                sel_p_ptr + out_base + out_pos,
                p_idx.to(tl.int32),
                mask=m_val & (out_pos < max_sel_p),
            )
            cnt += tl.sum(m_i, axis=0)
        tl.store(sel_cnt_ptr + g * num_tiles + r, tl.minimum(cnt, max_sel_p))

    @triton.jit
    def _triton_score_prefill_tiles_p16_kernel(
        q_ptr,
        sq_bg,
        sq_hr,
        sq_t,
        sq_d,
        k_ptr,
        sk_bg,
        sk_u,
        sk_d,
        w_ptr,
        sw_bg,
        sw_hr,
        sw_t,
        out_ptr,
        so_bg,
        so_r,
        so_p,
        q_len,
        u_len,
        num_pages,
        q_offset,
        qt_start,
        p_per_cta,
        H_R: tl.constexpr,
        HAS_HEAD_W: tl.constexpr,
        SM_SCALE: tl.constexpr,
    ):
        """Fused Triton `4x4 -> P=16` exact single-token query + tile-max indexer scorer (`q_tile_size=16`).

        Keeps `[16 * H_R, 128]` query tile in SRAM, streams 16-page (`64` sub-block) chunks of `k_sub4`
        with strict causal completion `(p + 1) * 16 <= t_global` BEFORE tile-max reduction, eliminating
        multi-GB intermediate score tensors.
        """
        bg = tl.program_id(0)
        r = tl.program_id(1)
        p_chunk = tl.program_id(2)

        t_tile_start = (qt_start + r) * 16
        t_tile_last = tl.minimum(q_offset + q_len - 1, t_tile_start + 15)
        max_completed_p = t_tile_last // 16
        p_cta_start = p_chunk * p_per_cta
        if (t_tile_last < q_offset) or (p_cta_start >= max_completed_p) or (p_cta_start >= num_pages):
            return
        p_cta_end = tl.minimum(tl.minimum(p_cta_start + p_per_cta, max_completed_p), num_pages)

        BLOCK_M: tl.constexpr = 16 * H_R
        m_offs = tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, 128)
        tok_in_m = m_offs // H_R
        hr_in_m = m_offs % H_R
        t_glob_m = t_tile_start + tok_in_m
        t_loc_m = t_glob_m - q_offset
        m_valid = (t_loc_m >= 0) & (t_loc_m < q_len)

        q_tile = tl.load(
            q_ptr
            + bg * sq_bg
            + hr_in_m[:, None] * sq_hr
            + t_loc_m[:, None] * sq_t
            + d_offs[None, :] * sq_d,
            mask=m_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_HEAD_W:
            w_tile = tl.load(
                w_ptr + bg * sw_bg + hr_in_m * sw_hr + t_loc_m * sw_t,
                mask=m_valid,
                other=0.0,
            ).to(tl.float32)
        else:
            w_tile = tl.where(m_valid, 1.0, 0.0)

        tok_16 = tl.arange(0, 16)
        t_glob_16 = t_tile_start + tok_16
        t_valid_16 = (t_glob_16 >= q_offset) & (t_glob_16 < q_offset + q_len)
        u_local = tl.arange(0, 64)
        p_local = tl.arange(0, 16)

        out_row_base = out_ptr + bg * so_bg + r * so_r
        k_bg_base = k_ptr + bg * sk_bg

        for p0 in range(p_cta_start, p_cta_end, 16):
            u_idx = p0 * 4 + u_local
            u_valid = u_idx < u_len
            k_tile = tl.load(
                k_bg_base + u_idx[:, None] * sk_u + d_offs[None, :] * sk_d,
                mask=u_valid[:, None],
                other=0.0,
            ).to(tl.float32)

            dots = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * SM_SCALE
            act = tl.maximum(dots, 0.0) * w_tile[:, None]
            s_sub4 = tl.sum(tl.reshape(act, (16, H_R, 64)), axis=1)
            s_sub4 = tl.where(u_valid[None, :], s_sub4, float("-inf"))
            s_page = tl.max(tl.reshape(s_sub4, (16, 16, 4)), axis=2)

            p_idx = p0 + p_local
            causal_ok = (
                t_valid_16[:, None]
                & (((p_idx[None, :] + 1) * 16) <= t_glob_16[:, None])
                & (p_idx[None, :] < p_cta_end)
            )
            s_page = tl.where(causal_ok, s_page, float("-inf"))
            tile_max = tl.max(s_page, axis=0)
            tl.store(
                out_row_base + p_idx * so_p,
                tile_max,
                mask=p_idx < p_cta_end,
            )

    @triton.jit
    def _triton_p16_block_sparse_prefill_kernel(
        q_ptr,
        sq_h,
        sq_t,
        sq_d,
        k_ptr,
        sk_b,
        sk_g,
        sk_t,
        sk_d,
        v_ptr,
        sv_b,
        sv_g,
        sv_t,
        sv_d,
        bt_ptr,
        sel_p_ptr,
        sel_cnt_ptr,
        u_out_ptr,
        su_h,
        su_t,
        su_d,
        lse_out_ptr,
        sl_h,
        sl_t,
        max_out_ptr,
        sm_h,
        sm_t,
        q_len,
        k_len,
        q_offset,
        qt_start,
        q_tile_size,
        num_tiles,
        max_sel_p,
        TOKENS_PER_CTA: tl.constexpr,
        SM_SCALE_LOG2: tl.constexpr,
        LN2: tl.constexpr,
        IS_PAGED: tl.constexpr,
        WRITE_MAX: tl.constexpr,
    ):
        """Exact GQA-16:1 `P=16` block-sparse BF16 TensorCore Flash-Prefill (`PAGES_PER_STEP=4`, `BLOCK_N=64`).

        Packs 4 selected `P=16` pages (`64` KV tokens) per TensorCore `tl.dot` iteration for 4x fewer
        softmax/rescaling passes while preserving exact `P=16` granularity, arbitrary `q_offset >= 0`
        chunked prefill, partial trailing pages (`k_len % 16 != 0`), and both contiguous (`IS_PAGED=False`)
        and vLLM scrambled physical block-table (`IS_PAGED=True`) KV layouts.
        """
        g = tl.program_id(0)
        r = tl.program_id(1)
        sub = tl.program_id(2)

        qt_g = qt_start + r
        t0_glob = qt_g * q_tile_size + sub * TOKENS_PER_CTA
        t1_glob = t0_glob + TOKENS_PER_CTA
        if (t1_glob <= q_offset) or (t0_glob >= q_offset + q_len):
            return

        BLOCK_M: tl.constexpr = TOKENS_PER_CTA * 16
        m_offs = tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, 128)
        k_offs = tl.arange(0, 64)
        slot_p = k_offs >> 4
        intra = k_offs & 15

        tok_in_sub = m_offs >> 4
        h_in_g = m_offs & 15
        t_glob = t0_glob + tok_in_sub
        t_loc = t_glob - q_offset
        row_valid = (t_loc >= 0) & (t_loc < q_len)
        hq = g * 16 + h_in_g

        q_tile = tl.load(
            q_ptr + hq[:, None] * sq_h + t_loc[:, None] * sq_t + d_offs[None, :] * sq_d,
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        cnt = tl.load(sel_cnt_ptr + g * num_tiles + r).to(tl.int32)
        sel_base = (g * num_tiles + r) * max_sel_p

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        for idx in range(0, cnt, 4):
            p_first = tl.load(sel_p_ptr + sel_base + idx).to(tl.int32)
            if p_first * 16 < t1_glob:
                p_pos = idx + slot_p
                in_cnt = p_pos < cnt
                p_vals = tl.load(
                    sel_p_ptr + sel_base + p_pos, mask=in_cnt, other=0
                ).to(tl.int32)
                k_glob = p_vals * 16 + intra
                k_valid = in_cnt & (k_glob < k_len)

                if IS_PAGED:
                    phys = tl.load(bt_ptr + p_vals, mask=in_cnt, other=0).to(tl.int64)
                    k_tile = tl.load(
                        k_ptr
                        + phys[:, None] * sk_b
                        + g * sk_g
                        + intra[:, None] * sk_t
                        + d_offs[None, :] * sk_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    v_tile = tl.load(
                        v_ptr
                        + phys[:, None] * sv_b
                        + g * sv_g
                        + intra[:, None] * sv_t
                        + d_offs[None, :] * sv_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                else:
                    k_tile = tl.load(
                        k_ptr + g * sk_g + k_glob[:, None] * sk_t + d_offs[None, :] * sk_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    v_tile = tl.load(
                        v_ptr + g * sv_g + k_glob[:, None] * sv_t + d_offs[None, :] * sv_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)

                qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2

                last_pos = tl.minimum(idx + 3, cnt - 1)
                p_last = tl.load(sel_p_ptr + sel_base + last_pos).to(tl.int32)
                if (idx + 4 > cnt) or ((p_last + 1) * 16 > t0_glob) or ((p_last + 1) * 16 > k_len):
                    qk = tl.where(
                        k_valid[None, :] & (k_glob[None, :] <= t_glob[:, None]),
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
            u_out_ptr + hq[:, None] * su_h + t_loc[:, None] * su_t + d_offs[None, :] * su_d,
            o_tile,
            mask=row_valid[:, None],
        )
        tl.store(
            lse_out_ptr + hq * sl_h + t_loc * sl_t,
            lse_nat,
            mask=row_valid,
        )
        if WRITE_MAX:
            max_nat = tl.where(has_val, m_i * LN2, float("-inf"))
            tl.store(
                max_out_ptr + hq * sm_h + t_loc * sm_t,
                max_nat,
                mask=row_valid,
            )

    @triton.jit
    def _triton_v3_prefill_cmp_fuse_kernel(
        q_ptr,
        sq_h,
        sq_t,
        sq_d,
        g_ptr,
        sg_h,
        sg_t,
        sg_d,
        u_slc_ptr,
        sus_h,
        sus_t,
        sus_d,
        lse_slc_ptr,
        sls_h,
        sls_t,
        k_cmp_ptr,
        skc_g,
        skc_n,
        skc_d,
        v_cmp_ptr,
        svc_g,
        svc_n,
        svc_d,
        n_rem_ptr,
        sn_g,
        sn_r,
        sn_c,
        alpha_cmp_ptr,
        delta_lh_ptr,
        w_psi_q_ptr,
        w_psi_g_ptr,
        u_out_ptr,
        suo_h,
        suo_t,
        suo_d,
        lse_cmp_out_ptr,
        slc_h,
        slc_t,
        lam_cmp_out_ptr,
        slam_h,
        slam_t,
        q_len,
        q_offset,
        qt_start,
        q_tile_size,
        n_cmp,
        slc_cap_f,
        TOKENS_PER_CTA: tl.constexpr,
        SM_SCALE: tl.constexpr,
    ):
        """Fused BF16 TensorCore `Background Summary` (`cmp`) + Online-LSE merge for arbitrary `q_tile_size`."""
        g = tl.program_id(0)
        r = tl.program_id(1)
        sub = tl.program_id(2)

        qt_g = qt_start + r
        t0_glob = qt_g * q_tile_size + sub * TOKENS_PER_CTA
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
            u_slc_ptr + hq[:, None] * sus_h + t_loc[:, None] * sus_t + d_offs[None, :] * sus_d,
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        nrem_base = g * sn_g + r * sn_r
        q_bf16 = tl.load(
            q_ptr + hq[:, None] * sq_h + t_loc[:, None] * sq_t + d_offs[None, :] * sq_d,
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        alpha_row = tl.load(alpha_cmp_ptr + hq).to(tl.float32)

        m_c = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_c = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        total_n_rem = 0.0

        for c0 in range(0, n_cmp, 64):
            c_idx = c0 + c_tile
            in_c = c_idx < n_cmp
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

        if total_n_rem <= 0.0:
            tl.store(
                u_out_ptr + hq[:, None] * suo_h + t_loc[:, None] * suo_t + d_offs[None, :] * suo_d,
                u_slc.to(tl.bfloat16),
                mask=row_valid[:, None],
            )
            tl.store(
                lse_cmp_out_ptr + hq * slc_h + t_loc * slc_t,
                tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32),
                mask=row_valid,
            )
            tl.store(
                lam_cmp_out_ptr + hq * slam_h + t_loc * slam_t,
                tl.zeros((BLOCK_M,), dtype=tl.float32),
                mask=row_valid,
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
            g_ptr + hq[:, None] * sg_h + t_loc[:, None] * sg_t + d_offs[None, :] * sg_d,
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        lse_slc = tl.load(
            lse_slc_ptr + hq * sls_h + t_loc * sls_t, mask=row_valid, other=0.0
        ).to(tl.float32)

        scale_rem = tl.minimum(1.0, slc_cap_f / tl.maximum(1.0, total_n_rem))
        log_scale_rem = tl.log(tl.maximum(scale_rem, 1.0e-12))

        delta_h = tl.load(delta_lh_ptr + hq).to(tl.float32)
        w_ptrs = hq[:, None] * 128 + d_offs[None, :]
        w_pq = tl.load(w_psi_q_ptr + w_ptrs).to(tl.float32)
        w_pg = tl.load(w_psi_g_ptr + w_ptrs).to(tl.float32)
        psi = delta_h + tl.sum(q_f * w_pq, axis=1) + tl.sum(g_f * w_pg, axis=1)
        merge_logit = lse_cmp + log_scale_rem + psi - lse_slc
        lam_cmp = tl.where(has_rem, tl.sigmoid(merge_logit), 0.0)
        lam_slc = 1.0 - lam_cmp

        u_fused = lam_slc[:, None] * u_slc + lam_cmp[:, None] * u_cmp
        tl.store(
            u_out_ptr + hq[:, None] * suo_h + t_loc[:, None] * suo_t + d_offs[None, :] * suo_d,
            u_fused.to(tl.bfloat16),
            mask=row_valid[:, None],
        )
        tl.store(lse_cmp_out_ptr + hq * slc_h + t_loc * slc_t, lse_cmp, mask=row_valid)
        tl.store(lam_cmp_out_ptr + hq * slam_h + t_loc * slam_t, lam_cmp, mask=row_valid)

    @triton.jit
    def _triton_p16_sparse_decode_stage1_kernel(
        q_ptr,
        sq_bg,
        sq_h,
        sq_d,
        k_ptr,
        sk_bg,
        sk_t,
        sk_d,
        v_ptr,
        sv_bg,
        sv_t,
        sv_d,
        sel_p_ptr,
        sp_bg,
        sp_k,
        m_part_ptr,
        l_part_ptr,
        acc_part_ptr,
        k_cnt,
        seq_len,
        pages_per_split,
        num_splits,
        SM_SCALE_LOG2: tl.constexpr,
    ):
        """Zero-gather split-K BF16 TensorCore `P=16` sparse decode stage 1 (`16Q:1KV`, `head_dim=128`)."""
        bg = tl.program_id(0)
        sp = tl.program_id(1)
        p_start = sp * pages_per_split
        p_end = tl.minimum(k_cnt, p_start + pages_per_split)

        h_offs = tl.arange(0, 16)
        d_offs = tl.arange(0, 128)
        out_idx = bg * num_splits + sp
        if p_start >= p_end:
            tl.store(m_part_ptr + out_idx * 16 + h_offs, tl.full((16,), float("-inf"), dtype=tl.float32))
            tl.store(l_part_ptr + out_idx * 16 + h_offs, tl.zeros((16,), dtype=tl.float32))
            tl.store(
                acc_part_ptr + (out_idx * 16 + h_offs[:, None]) * 128 + d_offs[None, :],
                tl.zeros((16, 128), dtype=tl.float32),
            )
            return

        q_tile = tl.load(
            q_ptr + bg * sq_bg + h_offs[:, None] * sq_h + d_offs[None, :] * sq_d
        ).to(tl.bfloat16)

        k_offs = tl.arange(0, 64)
        slot_p = k_offs >> 4
        intra = k_offs & 15

        m_i = tl.full((16,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((16,), dtype=tl.float32)
        acc = tl.zeros((16, 128), dtype=tl.float32)

        k_base = k_ptr + bg * sk_bg
        v_base = v_ptr + bg * sv_bg
        sp_base = sel_p_ptr + bg * sp_bg

        for idx in range(p_start, p_end, 4):
            p_pos = idx + slot_p
            in_end = p_pos < p_end
            p_vals = tl.load(sp_base + p_pos * sp_k, mask=in_end, other=0).to(tl.int32)
            k_glob = p_vals * 16 + intra
            k_valid = in_end & (k_glob < seq_len)

            k_tile = tl.load(
                k_base + k_glob[:, None] * sk_t + d_offs[None, :] * sk_d,
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            v_tile = tl.load(
                v_base + k_glob[:, None] * sv_t + d_offs[None, :] * sv_d,
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)

            qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2
            qk = tl.where(k_valid[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.math.exp2(m_i - m_safe), 0.0)
            p_exp = tl.where(qk > -1.0e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_tile).to(tl.float32)
            m_i = m_new

        tl.store(m_part_ptr + out_idx * 16 + h_offs, m_i)
        tl.store(l_part_ptr + out_idx * 16 + h_offs, l_i)
        tl.store(
            acc_part_ptr + (out_idx * 16 + h_offs[:, None]) * 128 + d_offs[None, :],
            acc,
        )


def _run_triton_score_prefill_tiles_p16(
    q_idx_bgrtd: torch.Tensor,
    k_sub4_bgud: torch.Tensor,
    head_w_bgrt: torch.Tensor | None,
    *,
    seq_len: int,
    q_offset: int,
    q_tile_size: int,
) -> tuple[torch.Tensor, int]:
    """Launch fused Triton `4x4 -> P=16` tile-max indexer scorer (`q_tile_size % 16 == 0`)."""
    assert triton is not None
    bsz, h_kv, h_r, q_len, dim = q_idx_bgrtd.shape
    u_len = int(k_sub4_bgud.shape[2])
    device = q_idx_bgrtd.device
    tile_sz = int(q_tile_size)
    q_off = int(q_offset)
    num_pages = (int(seq_len) + 15) // 16

    qt_start = q_off // tile_sz
    qt_end = (q_off + q_len + tile_sz - 1) // tile_sz
    num_tiles = max(1, qt_end - qt_start)

    if q_len == 0 or num_pages == 0 or u_len == 0:
        return (
            torch.full(
                (bsz, h_kv, num_tiles, num_pages),
                float("-inf"),
                dtype=torch.float32,
                device=device,
            ),
            qt_start,
        )

    sub_ratio = tile_sz // 16
    qt16_start = qt_start * sub_ratio
    num_tiles16 = num_tiles * sub_ratio

    q_4d = q_idx_bgrtd.float().contiguous().view(bsz * h_kv, h_r, q_len, dim)
    k_3d = k_sub4_bgud.float().contiguous().view(bsz * h_kv, u_len, dim)
    has_hw = head_w_bgrt is not None
    if has_hw:
        assert head_w_bgrt is not None
        w_3d = head_w_bgrt.float().contiguous().view(bsz * h_kv, h_r, q_len)
    else:
        w_3d = q_4d[:, :, :, 0]

    tile_scores16 = torch.full(
        (bsz * h_kv, num_tiles16, num_pages),
        float("-inf"),
        dtype=torch.float32,
        device=device,
    )
    p_per_cta = 256 if num_tiles16 < 64 else 1024
    n_p_chunks = triton.cdiv(num_pages, p_per_cta)
    _triton_score_prefill_tiles_p16_kernel[(bsz * h_kv, num_tiles16, n_p_chunks)](
        q_4d,
        q_4d.stride(0),
        q_4d.stride(1),
        q_4d.stride(2),
        q_4d.stride(3),
        k_3d,
        k_3d.stride(0),
        k_3d.stride(1),
        k_3d.stride(2),
        w_3d,
        w_3d.stride(0),
        w_3d.stride(1),
        w_3d.stride(2),
        tile_scores16,
        tile_scores16.stride(0),
        tile_scores16.stride(1),
        tile_scores16.stride(2),
        q_len,
        u_len,
        num_pages,
        q_off,
        qt16_start,
        p_per_cta,
        H_R=h_r,
        HAS_HEAD_W=has_hw,
        SM_SCALE=float(dim**-0.5),
        num_warps=4,
        num_stages=2,
    )
    if sub_ratio == 1:
        return tile_scores16.view(bsz, h_kv, num_tiles, num_pages), qt_start
    return (
        tile_scores16.view(bsz, h_kv, num_tiles, sub_ratio, num_pages).amax(dim=3),
        qt_start,
    )


@torch.no_grad()
def run_triton_build_prefill_sorted_sel_pages(
    tile_page_scores: torch.Tensor,
    *,
    seq_len: int,
    q_offset: int,
    q_len: int,
    q_tile_size: int,
    qt_start: int,
    config: "HNSARv3Config",
    budget_cap: int | None = None,
    budget_ratio: float | None = None,
    enable_cmp: bool | None = None,
    bg_version: BGVersion | None = None,
    bg_budget_ratio: float | None = None,
    compute_n_rem: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Direct mask-free GPU Top-K + Anchor builder returning `(sel_p, sel_cnt, n_rem_tile | None)`."""
    assert triton is not None and tile_page_scores.is_cuda
    bsz, h_kv, num_tiles, num_pages = tile_page_scores.shape
    device = tile_page_scores.device
    b_cap = config.budget_cap if (budget_cap is None and budget_ratio is None) else budget_cap
    b_rat = config.budget_ratio if budget_ratio is None else budget_ratio
    cmp_on = config.enable_cmp if enable_cmp is None else bool(enable_cmp)
    eff_bg_ver = normalize_bg_version(
        config.bg_version if bg_version is None else bg_version
    )
    eff_bg_rat = float(
        config.bg_budget_ratio if bg_budget_ratio is None else bg_budget_ratio
    )
    is_bg_v2 = bool(eff_bg_ver == "v2")

    seq_plan = compute_hnsar_v3_budget_plan(
        seq_len=seq_len,
        budget_cap=b_cap,
        budget_ratio=b_rat,
        enable_cmp=cmp_on,
        bg_version=eff_bg_ver,
        bg_budget_ratio=eff_bg_rat,
        fractional_min_budget=config.fractional_min_budget,
        fractional_hard_cap=config.fractional_hard_cap,
    )
    if seq_plan.is_dense_passthrough:
        max_sel_p = max(1, num_pages)
    else:
        max_sel_p = max(
            1,
            min(
                num_pages,
                max(seq_plan.total_slc_pages16, (seq_plan.effective_budget + 15) // 16)
                + ((int(q_tile_size) + 15) // 16)
                + 2,
            ),
        )

    sel_p = torch.empty((bsz, h_kv, num_tiles, max_sel_p), dtype=torch.int32, device=device)
    sel_cnt = torch.empty((bsz, h_kv, num_tiles), dtype=torch.int32, device=device)

    write_n_rem = bool(
        compute_n_rem
        and cmp_on
        and (not seq_plan.is_dense_passthrough)
        and seq_plan.cmp_total_blocks > 0
    )
    if write_n_rem:
        cmp_blk = int(config.base_cmp_block_size) * (1 << int(seq_plan.dyadic_level_m))
        n_cmp = (int(seq_len) + cmp_blk - 1) // cmp_blk
        n_rem_out = torch.empty((bsz, h_kv, num_tiles, n_cmp), dtype=torch.int32, device=device)
    else:
        n_cmp = 0
        n_rem_out = None
    n_rem_arg = n_rem_out if n_rem_out is not None else sel_cnt

    sc_3d = tile_page_scores.view(bsz * h_kv, num_tiles, num_pages)
    block_r = 1024 if num_pages <= 4096 else 2048
    # BG v2 uses additive extra summary slots with ZERO exact-page cannibalization:
    kernel_deduct_cmp = bool(cmp_on and (not is_bg_v2))

    _triton_build_prefill_sorted_sel_pages_kernel[(bsz * h_kv, num_tiles)](
        sc_3d,
        sc_3d.stride(0),
        sc_3d.stride(1),
        sc_3d.stride(2),
        sel_p,
        sel_cnt,
        n_rem_arg,
        int(seq_len),
        int(q_offset),
        int(q_len),
        int(q_tile_size),
        int(qt_start),
        num_tiles,
        num_pages,
        max_sel_p,
        int(seq_plan.sink_pages16),
        max(1, int(seq_plan.tail_pages16)),
        int(seq_plan.dyadic_level_m),
        n_cmp,
        BUDGET_CAP=int(b_cap) if b_cap is not None else 0,
        USE_RATIO=(b_rat is not None),
        BUDGET_RATIO=float(b_rat) if b_rat is not None else 0.0,
        FRAC_MIN_BUDGET=int(config.fractional_min_budget),
        FRAC_HARD_CAP=int(config.fractional_hard_cap),
        ENABLE_CMP=kernel_deduct_cmp,
        BASE_CMP_BLK=int(config.base_cmp_block_size),
        WRITE_N_REM=write_n_rem,
        BLOCK_R=block_r,
        num_warps=8 if block_r >= 2048 else 4,
    )
    return sel_p, sel_cnt, n_rem_out


def _run_triton_p16_block_sparse_prefill_from_sel_pages(
    q_tilde_bhsd: torch.Tensor,
    k_tilde_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    sel_p_bgrm: torch.Tensor,
    sel_cnt_bgr: torch.Tensor,
    *,
    q_tile_size: int,
    qt_start: int,
    q_offset: int,
    sm_scale: float,
    req_blocks: torch.Tensor | None = None,
    seq_len: int | None = None,
    max_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch exact BF16 TensorCore Triton `P=16` block-sparse Flash-Prefill directly from `(sel_p, sel_cnt)`."""
    assert triton is not None
    bsz, h_q, q_len, dim = q_tilde_bhsd.shape
    is_paged = req_blocks is not None
    h_kv = int(k_tilde_bhsd.shape[1])
    k_len = (
        int(seq_len)
        if (is_paged and seq_len is not None)
        else int(k_tilde_bhsd.shape[2])
    )
    num_tiles = int(sel_p_bgrm.shape[2])
    max_sel_p = int(sel_p_bgrm.shape[3])
    device = q_tilde_bhsd.device

    q_bf16 = (
        q_tilde_bhsd
        if (q_tilde_bhsd.dtype == torch.bfloat16 and q_tilde_bhsd.stride(-1) == 1)
        else q_tilde_bhsd.to(torch.bfloat16).contiguous()
    )
    k_bf16 = (
        k_tilde_bhsd
        if (k_tilde_bhsd.dtype == torch.bfloat16 and k_tilde_bhsd.stride(-1) == 1)
        else k_tilde_bhsd.to(torch.bfloat16).contiguous()
    )
    v_bf16 = (
        v_bhsd
        if (v_bhsd.dtype == torch.bfloat16 and v_bhsd.stride(-1) == 1)
        else v_bhsd.to(torch.bfloat16).contiguous()
    )
    u_out = torch.empty((bsz, h_q, q_len, dim), dtype=torch.bfloat16, device=device)
    lse_out = torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)
    write_max = max_out is not None

    tokens_per_cta = 8 if int(q_tile_size) >= 8 else 4
    n_sub = max(1, (int(q_tile_size) + tokens_per_cta - 1) // tokens_per_cta)
    sm_scale_log2 = float(sm_scale) * _LOG2E
    bt_arg = (
        req_blocks.contiguous()
        if req_blocks is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )

    for b in range(bsz):
        qb = q_bf16[b]
        ub = u_out[b]
        lb = lse_out[b]
        mb = max_out[b] if max_out is not None else lb
        sm_h, sm_t = (mb.stride(0), mb.stride(1)) if write_max else (0, 0)
        if is_paged:
            kb = k_bf16
            vb = v_bf16
            sk_b, sk_g, sk_t, sk_d = kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3)
            sv_b, sv_g, sv_t, sv_d = vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3)
        else:
            kb = k_bf16[b]
            vb = v_bf16[b]
            sk_b, sk_g, sk_t, sk_d = 0, kb.stride(0), kb.stride(1), kb.stride(2)
            sv_b, sv_g, sv_t, sv_d = 0, vb.stride(0), vb.stride(1), vb.stride(2)

        _triton_p16_block_sparse_prefill_kernel[(h_kv, num_tiles, n_sub)](
            qb,
            qb.stride(0),
            qb.stride(1),
            qb.stride(2),
            kb,
            sk_b,
            sk_g,
            sk_t,
            sk_d,
            vb,
            sv_b,
            sv_g,
            sv_t,
            sv_d,
            bt_arg,
            sel_p_bgrm[b],
            sel_cnt_bgr[b],
            ub,
            ub.stride(0),
            ub.stride(1),
            ub.stride(2),
            lb,
            lb.stride(0),
            lb.stride(1),
            mb,
            sm_h,
            sm_t,
            q_len,
            k_len,
            int(q_offset),
            int(qt_start),
            int(q_tile_size),
            num_tiles,
            max_sel_p,
            TOKENS_PER_CTA=tokens_per_cta,
            SM_SCALE_LOG2=sm_scale_log2,
            LN2=_LN2,
            IS_PAGED=is_paged,
            WRITE_MAX=write_max,
            num_warps=8 if tokens_per_cta == 8 else 4,
            num_stages=2,
        )

    return u_out.to(q_tilde_bhsd.dtype), lse_out


def _run_triton_p16_block_sparse_prefill(
    q_tilde_bhsd: torch.Tensor,
    k_tilde_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    tile_page_mask_2kv: torch.Tensor,
    *,
    q_tile_size: int,
    qt_start: int,
    q_offset: int,
    sm_scale: float,
    max_sel_pages: int | None = None,
    req_blocks: torch.Tensor | None = None,
    seq_len: int | None = None,
    max_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch exact BF16 TensorCore Triton `P=16` block-sparse Flash-Prefill (`GQA 16:1, head_dim=128`).

    Supports BOTH contiguous `[B, H_k, k_len, 128]` (`req_blocks=None`) and scrambled vLLM paged
    `[num_blocks, H_k, 16, 128]` (`req_blocks` provided, `B=1`) layouts with zero host syncs.
    """
    assert triton is not None
    bsz, h_q, q_len, dim = q_tilde_bhsd.shape
    is_paged = req_blocks is not None
    if is_paged:
        h_kv = int(k_tilde_bhsd.shape[1])
        k_len = int(seq_len) if seq_len is not None else int(tile_page_mask_2kv.shape[3]) * 16
    else:
        h_kv = int(k_tilde_bhsd.shape[1])
        k_len = int(k_tilde_bhsd.shape[2])
    num_tiles = int(tile_page_mask_2kv.shape[2])
    num_pages = int(tile_page_mask_2kv.shape[3])
    device = q_tilde_bhsd.device

    q_bf16 = (
        q_tilde_bhsd
        if (q_tilde_bhsd.dtype == torch.bfloat16 and q_tilde_bhsd.stride(-1) == 1)
        else q_tilde_bhsd.to(torch.bfloat16).contiguous()
    )
    k_bf16 = (
        k_tilde_bhsd
        if (k_tilde_bhsd.dtype == torch.bfloat16 and k_tilde_bhsd.stride(-1) == 1)
        else k_tilde_bhsd.to(torch.bfloat16).contiguous()
    )
    v_bf16 = (
        v_bhsd
        if (v_bhsd.dtype == torch.bfloat16 and v_bhsd.stride(-1) == 1)
        else v_bhsd.to(torch.bfloat16).contiguous()
    )
    u_out = torch.empty((bsz, h_q, q_len, dim), dtype=torch.bfloat16, device=device)
    lse_out = torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)
    write_max = max_out is not None

    tokens_per_cta = 8 if int(q_tile_size) >= 8 else 4
    n_sub = max(1, (int(q_tile_size) + tokens_per_cta - 1) // tokens_per_cta)
    sm_scale_log2 = float(sm_scale) * _LOG2E
    bt_arg = (
        req_blocks.contiguous()
        if req_blocks is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )

    for b in range(bsz):
        mask_b = tile_page_mask_2kv[b].to(torch.uint8).contiguous()  # [H_k, num_tiles, num_pages]
        if max_sel_pages is not None and int(max_sel_pages) > 0:
            max_sel_p = max(1, min(num_pages, int(max_sel_pages)))
        else:
            max_sel_p = max(1, num_pages)
        sel_p = torch.empty((h_kv, num_tiles, max_sel_p), dtype=torch.int32, device=device)
        sel_cnt = torch.empty((h_kv, num_tiles), dtype=torch.int32, device=device)
        _triton_compact_p16_mask_kernel[(h_kv, num_tiles)](
            mask_b,
            mask_b.stride(0),
            mask_b.stride(1),
            mask_b.stride(2),
            sel_p,
            sel_cnt,
            num_tiles,
            num_pages,
            max_sel_p,
            BLOCK_P=256,
            num_warps=4,
        )
        qb = q_bf16[b]
        ub = u_out[b]
        lb = lse_out[b]
        mb = max_out[b] if max_out is not None else lb
        sm_h, sm_t = (mb.stride(0), mb.stride(1)) if write_max else (0, 0)
        if is_paged:
            kb = k_bf16
            vb = v_bf16
            sk_b, sk_g, sk_t, sk_d = kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3)
            sv_b, sv_g, sv_t, sv_d = vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3)
        else:
            kb = k_bf16[b]
            vb = v_bf16[b]
            sk_b, sk_g, sk_t, sk_d = 0, kb.stride(0), kb.stride(1), kb.stride(2)
            sv_b, sv_g, sv_t, sv_d = 0, vb.stride(0), vb.stride(1), vb.stride(2)

        _triton_p16_block_sparse_prefill_kernel[(h_kv, num_tiles, n_sub)](
            qb,
            qb.stride(0),
            qb.stride(1),
            qb.stride(2),
            kb,
            sk_b,
            sk_g,
            sk_t,
            sk_d,
            vb,
            sv_b,
            sv_g,
            sv_t,
            sv_d,
            bt_arg,
            sel_p,
            sel_cnt,
            ub,
            ub.stride(0),
            ub.stride(1),
            ub.stride(2),
            lb,
            lb.stride(0),
            lb.stride(1),
            mb,
            sm_h,
            sm_t,
            q_len,
            k_len,
            int(q_offset),
            int(qt_start),
            int(q_tile_size),
            num_tiles,
            max_sel_p,
            TOKENS_PER_CTA=tokens_per_cta,
            SM_SCALE_LOG2=sm_scale_log2,
            LN2=_LN2,
            IS_PAGED=is_paged,
            WRITE_MAX=write_max,
            num_warps=8 if tokens_per_cta == 8 else 4,
            num_stages=2,
        )

    return u_out.to(q_tilde_bhsd.dtype), lse_out


def _run_triton_v3_prefill_cmp_fuse(
    *,
    q_tilde_bhsd: torch.Tensor,
    gate_bhsd: torch.Tensor,
    u_slc_bhsd: torch.Tensor,
    lse_slc_bhs: torch.Tensor,
    k_cmp_bgnd: torch.Tensor,
    v_cmp_bgnd: torch.Tensor,
    n_rem_tile_bgmn: torch.Tensor,
    fusion: HNSARBranchFusion,
    q_tile_size: int,
    qt_start: int,
    q_offset: int,
    slc_budget_tokens: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused Triton `Background Summary` (`cmp`) + Online-LSE merge for `HNSARv3Core`."""
    assert triton is not None
    bsz, h_q, q_len, dim = q_tilde_bhsd.shape
    h_kv = int(k_cmp_bgnd.shape[1])
    n_cmp = int(k_cmp_bgnd.shape[2])
    num_tiles = int(n_rem_tile_bgmn.shape[2])
    device = q_tilde_bhsd.device

    q_bf16 = q_tilde_bhsd.to(torch.bfloat16).contiguous()
    g_bf16 = gate_bhsd.to(torch.bfloat16).contiguous()
    u_bf16 = u_slc_bhsd.to(torch.bfloat16).contiguous()
    lse_f32 = lse_slc_bhs.float().contiguous()
    kc_bf16 = k_cmp_bgnd.to(torch.bfloat16).contiguous()
    vc_bf16 = v_cmp_bgnd.to(torch.bfloat16).contiguous()
    nrem_i32 = n_rem_tile_bgmn.to(torch.int32).contiguous()

    alpha_f = fusion.alpha_cmp.float().contiguous()
    delta_f = fusion.delta_lh.float().contiguous()
    w_psi_f = fusion.w_psi.float()
    w_psi_q = w_psi_f[:, :dim].contiguous()
    w_psi_g = w_psi_f[:, dim:].contiguous()

    u_out = torch.empty((bsz, h_q, q_len, dim), dtype=torch.bfloat16, device=device)
    lse_cmp_out = torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)
    lam_cmp_out = torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)

    tokens_per_cta = 8 if int(q_tile_size) >= 8 else 4
    n_sub = max(1, (int(q_tile_size) + tokens_per_cta - 1) // tokens_per_cta)
    sm_scale = float(dim**-0.5)

    for b in range(bsz):
        qb, gb, ub, lb = q_bf16[b], g_bf16[b], u_bf16[b], lse_f32[b]
        kcb, vcb, nrb = kc_bf16[b], vc_bf16[b], nrem_i32[b]
        uob, lcb, lmb = u_out[b], lse_cmp_out[b], lam_cmp_out[b]
        _triton_v3_prefill_cmp_fuse_kernel[(h_kv, num_tiles, n_sub)](
            qb, qb.stride(0), qb.stride(1), qb.stride(2),
            gb, gb.stride(0), gb.stride(1), gb.stride(2),
            ub, ub.stride(0), ub.stride(1), ub.stride(2),
            lb, lb.stride(0), lb.stride(1),
            kcb, kcb.stride(0), kcb.stride(1), kcb.stride(2),
            vcb, vcb.stride(0), vcb.stride(1), vcb.stride(2),
            nrb, nrb.stride(0), nrb.stride(1), nrb.stride(2),
            alpha_f,
            delta_f,
            w_psi_q,
            w_psi_g,
            uob, uob.stride(0), uob.stride(1), uob.stride(2),
            lcb, lcb.stride(0), lcb.stride(1),
            lmb, lmb.stride(0), lmb.stride(1),
            q_len,
            int(q_offset),
            int(qt_start),
            int(q_tile_size),
            n_cmp,
            float(slc_budget_tokens),
            TOKENS_PER_CTA=tokens_per_cta,
            SM_SCALE=sm_scale,
            num_warps=4,
            num_stages=2,
        )

    lam_slc_out = 1.0 - lam_cmp_out
    return u_out.to(q_tilde_bhsd.dtype), lse_cmp_out, lam_cmp_out, lam_slc_out


def _run_triton_p16_sparse_decode(
    q_tilde_bhd: torch.Tensor,
    k_full_bhsd: torch.Tensor,
    v_full_bhsd: torch.Tensor,
    sel_pages_bgk: torch.Tensor,
    *,
    seq_len: int,
    sm_scale: float,
    max_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch zero-gather split-K Triton `P=16` sparse decode (`16Q:1KV`, `head_dim=128`)."""
    assert triton is not None
    bsz, h_q, dim = q_tilde_bhd.shape
    h_kv = int(k_full_bhsd.shape[1])
    k_cnt = int(sel_pages_bgk.shape[-1])
    device = q_tilde_bhd.device

    q_bg = q_tilde_bhd.to(torch.bfloat16).contiguous().view(bsz * h_kv, 16, dim)
    k_bf = (
        k_full_bhsd
        if (k_full_bhsd.dtype == torch.bfloat16 and k_full_bhsd.stride(-1) == 1)
        else k_full_bhsd.to(torch.bfloat16).contiguous()
    )
    v_bf = (
        v_full_bhsd
        if (v_full_bhsd.dtype == torch.bfloat16 and v_full_bhsd.stride(-1) == 1)
        else v_full_bhsd.to(torch.bfloat16).contiguous()
    )
    k_bg = k_bf.reshape(bsz * h_kv, k_bf.shape[2], dim)
    v_bg = v_bf.reshape(bsz * h_kv, v_bf.shape[2], dim)
    sp_bg = sel_pages_bgk.to(torch.int32).contiguous().view(bsz * h_kv, k_cnt)

    target_splits = 32 if k_cnt >= 128 else (16 if k_cnt >= 64 else (4 if k_cnt >= 16 else 1))
    pages_per_split = max(4, ((k_cnt + target_splits - 1) // target_splits + 3) // 4 * 4)
    num_splits = max(1, (k_cnt + pages_per_split - 1) // pages_per_split)

    m_part = torch.empty((bsz * h_kv, num_splits, 16), dtype=torch.float32, device=device)
    l_part = torch.empty((bsz * h_kv, num_splits, 16), dtype=torch.float32, device=device)
    acc_part = torch.empty((bsz * h_kv, num_splits, 16, dim), dtype=torch.float32, device=device)

    _triton_p16_sparse_decode_stage1_kernel[(bsz * h_kv, num_splits)](
        q_bg, q_bg.stride(0), q_bg.stride(1), q_bg.stride(2),
        k_bg, k_bg.stride(0), k_bg.stride(1), k_bg.stride(2),
        v_bg, v_bg.stride(0), v_bg.stride(1), v_bg.stride(2),
        sp_bg, sp_bg.stride(0), sp_bg.stride(1),
        m_part,
        l_part,
        acc_part,
        k_cnt,
        int(seq_len),
        pages_per_split,
        num_splits,
        SM_SCALE_LOG2=float(sm_scale) * _LOG2E,
        num_warps=4,
        num_stages=2,
    )

    m_max = m_part.amax(dim=1, keepdim=True)  # [B*H_k, 1, 16]
    m_safe = torch.where(m_max > -1.0e30, m_max, torch.zeros_like(m_max))
    valid_sp = l_part > 0.0
    w = torch.where(valid_sp, torch.exp2(m_part - m_safe), torch.zeros_like(l_part))
    l_tot = (l_part * w).sum(dim=1)  # [B*H_k, 16]
    has_val = l_tot > 0.0
    inv_l = torch.where(has_val, 1.0 / torch.where(has_val, l_tot, torch.ones_like(l_tot)), torch.zeros_like(l_tot))
    acc_safe = torch.where(valid_sp.unsqueeze(-1), acc_part, torch.zeros_like(acc_part))
    u_out = ((acc_safe * w.unsqueeze(-1)).sum(dim=1) * inv_l.unsqueeze(-1)).view(bsz, h_q, dim)
    lse_nat = torch.where(
        has_val,
        (m_max.squeeze(1) + torch.log2(torch.where(has_val, l_tot, torch.ones_like(l_tot)))) * _LN2,
        torch.full_like(l_tot, float("-inf")),
    ).view(bsz, h_q)
    if max_out is not None:
        max_nat = torch.where(
            has_val,
            m_max.squeeze(1) * _LN2,
            torch.full_like(l_tot, float("-inf")),
        ).view(bsz, h_q)
        max_out.copy_(max_nat)
    return u_out.to(q_tilde_bhd.dtype), lse_nat


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class UnitOffsetRMSNorm(nn.Module):
    """`(1 + w)` RMSNorm initialized at `w = 0` (`scale = 1.0`), preserving unit coordinate RMS.

    Maps directly onto HF safetensors `*.q_norm.weight` / `*.k_norm.weight` (stored as `w`) and
    GGUF `blk.{bid}.indexer.{q_norm,k_norm}.weight` (exported as effective `(1 + w)` FP32 scale).
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        param_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(
            torch.zeros((self.dim,), dtype=param_dtype, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rms_inv * (1.0 + self.weight.float())
        return out.to(dtype=x.dtype)


@dataclass
class HNSARv3Config:
    """Configuration for Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE `4x4 -> P=16` Page Indexer."""

    # Base model Global NoPE geometry (Muse-Glimmer-1.5-30B defaults):
    hidden_size: int = 6656
    num_qo_heads: int = 32
    num_kv_heads: int = 2
    head_dim: int = 128
    qk_scale_factor: float = 3.87
    rms_norm_eps: float = 1e-5

    # Decoupled Pure-NoPE 4x4-token -> P=16 Page Indexer geometry:
    num_indexer_q_heads_per_kv: int = 4  # 4 * 2 = 8 total indexer Q heads (configurable 2..8)
    indexer_head_dim: int = 128
    subblock_size: int = 4
    page_size: int = 16
    q_tile_size: int = 16  # 16 or 64 consecutive query tokens coalesced via tile-max
    use_head_proj: bool = True  # optional GGUF `blk.{bid}.indexer.proj` per-head scalar weight
    indexer_q_token_chunk: int = 512  # streaming chunk for exact single-token scoring

    # [Experimental] Adaptive low-budget Background Summary (`cmp` / `bg_v2`) branch (default OFF):
    enable_cmp: bool = False
    bg_version: BGVersion = "v1"
    bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO
    bg_gate_mode: GateMode = "peak_mass"
    bg_tau_sharp: float = 0.25
    bg_margin_sharp: float = 0.15
    # Calibrated on 30B Muse-Glimmer Global NoPE (qk_scale_factor=3.87) for upper-tail-truncated
    # anisotropic unselected keys after Top-K page extraction:
    bg_variance_scale: float = 0.35
    bg_use_rem_cap: bool = True
    bg_use_horizon_rem_cap: bool = True
    bg_merge_logit_bias: float = -1.25
    include_cmp_modules: bool = True  # keep cmp modules instantiated for same-ckpt on/off ablation
    base_cmp_block_size: int = 64
    fusion_mode: FusionMode = "online_lse"
    cmp_q_token_chunk: int = 1024

    # Budget configuration (`512..16384` fixed caps or `top_1pct` / `top_2pct` fractional ratio):
    budget_cap: int | None = 8192
    budget_ratio: float | None = None
    fractional_min_budget: int = 2048
    fractional_hard_cap: int = 16384

    # KV & summary/indexer cache precision (default INT4 GGML Q4_0, 72 B/vec):
    kv_mode: KVCacheMode = "bfloat16"
    summary_kv_mode: SummaryKVMode = "q4_0"
    default_max_seq_len: int = 163840

    # Execution & training dtype:
    prefill_backend: HNSARv3PrefillBackend = "auto"
    param_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.page_size != 16:
            raise ValueError(f"H-NSAR v3 requires physical page_size=16, got {self.page_size}")
        if self.subblock_size != 4:
            raise ValueError(
                f"H-NSAR v3 requires 4x4 sub-block geometry (subblock_size=4), got {self.subblock_size}"
            )
        if self.page_size % self.subblock_size != 0:
            raise ValueError("page_size must be divisible by subblock_size")
        if self.num_qo_heads % self.num_kv_heads != 0:
            raise ValueError("num_qo_heads must be divisible by num_kv_heads")
        if self.num_indexer_q_heads_per_kv < 1:
            raise ValueError("num_indexer_q_heads_per_kv must be >= 1")
        if self.indexer_head_dim <= 0 or self.indexer_head_dim % 16 != 0:
            raise ValueError(
                f"indexer_head_dim must be a positive multiple of 16 for NVFP4, got {self.indexer_head_dim}"
            )
        if self.q_tile_size <= 0:
            raise ValueError(f"q_tile_size must be positive, got {self.q_tile_size}")
        self.summary_kv_mode = normalize_summary_kv_mode(self.summary_kv_mode)
        self.bg_version = normalize_bg_version(self.bg_version)
        if not math.isfinite(float(self.bg_budget_ratio)) or float(self.bg_budget_ratio) < 0.0:
            raise ValueError(
                f"bg_budget_ratio must be finite and >= 0.0, got {self.bg_budget_ratio}"
            )
        self.bg_budget_ratio = float(self.bg_budget_ratio)
        if self.enable_cmp and self.bg_version == "v1" and not self.include_cmp_modules:
            self.include_cmp_modules = True

    @property
    def gqa_group_size(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    @property
    def num_indexer_q_heads(self) -> int:
        return self.num_kv_heads * self.num_indexer_q_heads_per_kv

    @property
    def subblocks_per_page(self) -> int:
        return self.page_size // self.subblock_size  # 4

    @property
    def sm_scale(self) -> float:
        return self.head_dim**-0.5

    @property
    def indexer_sm_scale(self) -> float:
        return self.indexer_head_dim**-0.5

    @property
    def background_summary(self) -> bool:
        """Public alias for ``enable_cmp`` (Background Summary ON/OFF)."""
        return self.enable_cmp

    @background_summary.setter
    def background_summary(self, value: bool) -> None:
        self.enable_cmp = bool(value)

    @property
    def index_cache_mode(self) -> SummaryKVMode:
        """Public alias for ``summary_kv_mode`` (4-Bit Index Cache precision)."""
        return self.summary_kv_mode

    @index_cache_mode.setter
    def index_cache_mode(self, value: str) -> None:
        self.summary_kv_mode = normalize_summary_kv_mode(value)


def expected_indexer_params_per_layer(
    hidden_size: int = 6656,
    num_kv_heads: int = 2,
    num_indexer_q_heads_per_kv: int = 4,
    indexer_head_dim: int = 128,
    use_head_proj: bool = True,
) -> int:
    """Return exact trainable parameter count of one ``DecoupledNoPEPageIndexer`` layer."""
    h_q = int(num_kv_heads) * int(num_indexer_q_heads_per_kv)
    q_params = h_q * int(indexer_head_dim) * int(hidden_size)
    k_params = int(num_kv_heads) * int(indexer_head_dim) * int(hidden_size)
    norm_params = 2 * int(indexer_head_dim)
    head_params = (h_q * int(hidden_size)) if use_head_proj else 0
    return q_params + k_params + norm_params + head_params


@dataclass(frozen=True)
class HNSARv3BudgetPlan:
    """Exact Phase-3 budget plan satisfying ``anchor_tokens + slc_dyn_tokens + cmp_active <= B_eff``."""

    seq_len: int
    effective_budget: int
    is_dense_passthrough: bool
    enable_cmp: bool
    sink_tokens: int
    tail_tokens: int
    anchor_tokens: int
    sink_pages16: int
    tail_pages16: int
    anchor_pages16: int
    cmp_cap_limit: int
    dyadic_level_m: int
    cmp_block_size: int
    cmp_max_tokens: int
    cmp_total_blocks: int
    slc_dyn_pages16: int
    slc_dyn_tokens: int

    @property
    def total_slc_pages16(self) -> int:
        return self.anchor_pages16 + self.slc_dyn_pages16

    @property
    def max_total_active_tokens(self) -> int:
        cmp_bound = 0 if (self.is_dense_passthrough or not self.enable_cmp) else self.cmp_total_blocks
        return self.anchor_tokens + self.slc_dyn_tokens + cmp_bound


def adaptive_cmp_cap_for_budget(effective_budget: int, anchor_tokens: int) -> int:
    """Blind Spot 4 Fix — adaptive low-budget ``cmp`` slot cap.

    * ``B <= 1,024``:  ``<= 64`` slots
    * ``B <= 2,048``:  ``<= 128`` slots
    * ``B <= 4,096``:  ``<= 512`` slots
    * ``B >= 8,192``:  ``<= 1,024`` slots
    """
    b = int(effective_budget)
    avail = max(0, b - int(anchor_tokens))
    if avail <= 0:
        return 0
    if b <= 1024:
        raw_cap = min(64, max(16, avail // 4)) if avail >= 16 else avail
    elif b <= 2048:
        raw_cap = 128
    elif b <= 4096:
        raw_cap = 512
    else:
        raw_cap = 1024
    return min(raw_cap, avail)


def compute_hnsar_v3_budget_plan(
    seq_len: int,
    budget_cap: int | None = 8192,
    budget_ratio: float | None = None,
    *,
    enable_cmp: bool = False,
    bg_version: BGVersion = "v1",
    bg_budget_ratio: float = DEFAULT_BG_BUDGET_RATIO,
    fractional_min_budget: int = 2048,
    fractional_hard_cap: int = 16384,
) -> HNSARv3BudgetPlan:
    """Compute Phase-3 ``P=16`` fine selection + adaptive ``cmp`` (`on/off`) budget plan up to ``1M``."""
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

    total_pages16 = (n_tok + 15) // 16
    base_blocks64 = (n_tok + 63) // 64

    # Dense passthrough whenever B_eff >= N:
    if b_eff >= n_tok:
        nominal_sink = min(n_tok, 64)
        nominal_tail = min(max(0, n_tok - nominal_sink), 448 if b_eff >= 4096 else 192)
        anc_tok = nominal_sink + nominal_tail
        sink_p = min(total_pages16, (nominal_sink + 15) // 16)
        tail_p = min(max(0, total_pages16 - sink_p), (nominal_tail + 15) // 16)
        anc_p = sink_p + tail_p
        return HNSARv3BudgetPlan(
            seq_len=n_tok,
            effective_budget=b_eff,
            is_dense_passthrough=True,
            enable_cmp=bool(enable_cmp),
            sink_tokens=nominal_sink,
            tail_tokens=nominal_tail,
            anchor_tokens=anc_tok,
            sink_pages16=sink_p,
            tail_pages16=tail_p,
            anchor_pages16=anc_p,
            cmp_cap_limit=0,
            dyadic_level_m=0,
            cmp_block_size=64,
            cmp_max_tokens=0,
            cmp_total_blocks=0,
            slc_dyn_pages16=max(0, total_pages16 - anc_p),
            slc_dyn_tokens=max(0, n_tok - anc_tok),
        )

    # Sparse regime (B_eff < N): page-16-aligned anchors scaling down cleanly to ultra-low budgets:
    if b_eff >= 4096:
        sink_tokens = 64
        tail_tokens = 448
    elif b_eff >= 1024:
        sink_tokens = 64
        tail_tokens = 192
    elif b_eff >= 512:
        sink_tokens = 64
        tail_tokens = 128
    elif b_eff >= 256:
        sink_tokens = 64
        tail_tokens = 64
    elif b_eff >= 128:
        sink_tokens = 16
        tail_tokens = 48
    else:
        anc_p_small = max(1, (b_eff // 16) // 2)
        sink_p_small = 1 if anc_p_small >= 3 else 0
        tail_p_small = max(1, anc_p_small - sink_p_small)
        sink_tokens = sink_p_small * 16
        tail_tokens = tail_p_small * 16

    anchor_tokens = sink_tokens + tail_tokens
    sink_pages16 = sink_tokens // 16
    tail_pages16 = tail_tokens // 16
    anchor_pages16 = sink_pages16 + tail_pages16

    if not enable_cmp:
        slc_dyn_pages16 = max(0, b_eff - anchor_tokens) // 16
        return HNSARv3BudgetPlan(
            seq_len=n_tok,
            effective_budget=b_eff,
            is_dense_passthrough=False,
            enable_cmp=False,
            sink_tokens=sink_tokens,
            tail_tokens=tail_tokens,
            anchor_tokens=anchor_tokens,
            sink_pages16=sink_pages16,
            tail_pages16=tail_pages16,
            anchor_pages16=anchor_pages16,
            cmp_cap_limit=0,
            dyadic_level_m=0,
            cmp_block_size=64,
            cmp_max_tokens=0,
            cmp_total_blocks=0,
            slc_dyn_pages16=slc_dyn_pages16,
            slc_dyn_tokens=slc_dyn_pages16 * 16,
        )

    if normalize_bg_version(bg_version) == "v2":
        v2p = compute_additive_bg_budget_plan(
            seq_len=n_tok,
            exact_budget=b_eff,
            bg_budget_ratio=float(bg_budget_ratio),
            base_block_size=64,
            page_size=16,
        )
        return HNSARv3BudgetPlan(
            seq_len=n_tok,
            effective_budget=b_eff,
            is_dense_passthrough=False,
            enable_cmp=bool(v2p.bg_enabled),
            sink_tokens=sink_tokens,
            tail_tokens=tail_tokens,
            anchor_tokens=anchor_tokens,
            sink_pages16=sink_pages16,
            tail_pages16=tail_pages16,
            anchor_pages16=anchor_pages16,
            cmp_cap_limit=v2p.bg_max_blocks,
            dyadic_level_m=v2p.dyadic_level_m,
            cmp_block_size=v2p.bg_block_size,
            cmp_max_tokens=v2p.bg_max_blocks,
            cmp_total_blocks=v2p.bg_total_blocks,
            slc_dyn_pages16=v2p.slc_dyn_pages16,
            slc_dyn_tokens=v2p.slc_dyn_pages16 * 16,
        )

    cmp_cap_limit = adaptive_cmp_cap_for_budget(b_eff, anchor_tokens)
    cmp_max_tokens = min(base_blocks64, cmp_cap_limit)
    if cmp_max_tokens <= 0:
        dyadic_m = 0
        cmp_block_size = 64
        cmp_total_blocks = 0
    else:
        ratio = float(n_tok) / float(64 * cmp_max_tokens)
        dyadic_m = max(0, int(math.ceil(math.log2(ratio)))) if ratio > 1.0 else 0
        cmp_block_size = 64 * (1 << dyadic_m)
        cmp_total_blocks = (n_tok + cmp_block_size - 1) // cmp_block_size

    slc_budget_raw = max(0, b_eff - anchor_tokens - cmp_total_blocks)
    slc_dyn_pages16 = slc_budget_raw // 16
    slc_dyn_tokens = slc_dyn_pages16 * 16

    return HNSARv3BudgetPlan(
        seq_len=n_tok,
        effective_budget=b_eff,
        is_dense_passthrough=False,
        enable_cmp=True,
        sink_tokens=sink_tokens,
        tail_tokens=tail_tokens,
        anchor_tokens=anchor_tokens,
        sink_pages16=sink_pages16,
        tail_pages16=tail_pages16,
        anchor_pages16=anchor_pages16,
        cmp_cap_limit=cmp_cap_limit,
        dyadic_level_m=dyadic_m,
        cmp_block_size=cmp_block_size,
        cmp_max_tokens=cmp_max_tokens,
        cmp_total_blocks=cmp_total_blocks,
        slc_dyn_pages16=slc_dyn_pages16,
        slc_dyn_tokens=slc_dyn_tokens,
    )


class DecoupledNoPEPageIndexer(nn.Module):
    """Decoupled Pure-NoPE `4x4-Token -> P=16` Physical Page Indexer (`hidden_states [B, T, D]`).

    Architecture invariants:
    * Reads post-``input_layernorm`` ``hidden_states`` directly (100% decoupled from base `Q/K`,
      compatible with both 100% frozen 30.5B base weights AND composable `GlobalNoPELoRA`).
    * **ZERO RoPE** anywhere (Pure NoPE).
    * **ZERO `AvgPool64(Q)`**: every query token ``t`` (`B_Q = 1`) projects its own exact
      ``q_{t,r}^{idx,(g)}``.
    * **4-token linear-mean sub-blocks + `(1 + w)` `k_norm`** (zero Quest min/max phantom vectors,
      unit RMS `~1.0` directly compatible with unit-scale `NVFP4` cache quantization).
    * Clean standard tensors (`attn_q_proj`, `attn_k_proj`, `q_norm`, `k_norm`, optional
      `head_proj`) mapping 1-to-1 onto HF safetensors and `llama.cpp` GGUF `blk.{bid}.indexer.*`.
    """

    def __init__(
        self,
        hidden_size: int = 6656,
        num_kv_heads: int = 2,
        num_q_heads_per_kv: int = 4,
        head_dim: int = 128,
        subblock_size: int = 4,
        page_size: int = 16,
        norm_eps: float = 1e-5,
        use_head_proj: bool = True,
        param_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if page_size != 16 or subblock_size != 4:
            raise ValueError(
                f"Expected 4x4 -> P=16 geometry, got subblock_size={subblock_size}, page_size={page_size}"
            )
        self.hidden_size = int(hidden_size)
        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads_per_kv = int(num_q_heads_per_kv)
        self.num_q_heads = self.num_kv_heads * self.num_q_heads_per_kv
        self.head_dim = int(head_dim)
        self.subblock_size = int(subblock_size)
        self.page_size = int(page_size)
        self.subblocks_per_page = self.page_size // self.subblock_size  # 4
        self.sm_scale: float = self.head_dim**-0.5
        self.use_head_proj = bool(use_head_proj)

        factory_kwargs = {"dtype": param_dtype, "device": device}
        self.attn_q_proj = nn.Linear(
            self.hidden_size, self.num_q_heads * self.head_dim, bias=False, **factory_kwargs
        )
        self.attn_k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, **factory_kwargs
        )
        self.q_norm = UnitOffsetRMSNorm(
            self.head_dim, eps=norm_eps, param_dtype=param_dtype, device=device
        )
        self.k_norm = UnitOffsetRMSNorm(
            self.head_dim, eps=norm_eps, param_dtype=param_dtype, device=device
        )
        if self.use_head_proj:
            self.head_proj: nn.Linear | None = nn.Linear(
                self.hidden_size, self.num_q_heads, bias=False, **factory_kwargs
            )
        else:
            self.head_proj = None
        self._fused_qhk_weight_bf16: torch.Tensor | None = None
        self._fused_qhk_sig: tuple[Any, ...] | None = None
        self.register_load_state_dict_post_hook(
            lambda module, _inc: module.invalidate_fused_weights()
        )
        self.reset_parameters()

    def invalidate_fused_weights(self) -> None:
        """Invalidate lazy concatenated `[W_q; W_head; W_k]` BF16 weight cache."""
        self._fused_qhk_weight_bf16 = None
        self._fused_qhk_sig = None

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        self.invalidate_fused_weights()
        return super()._apply(fn, recurse=recurse)

    @staticmethod
    def _safe_tensor_version(t: Optional[torch.Tensor]) -> int:
        """Return autograd version counter, or `-1` for `@torch.inference_mode()` tensors."""
        if t is None or t.is_inference():
            return -1
        return int(t._version)

    def _get_fused_qhk_weight_bf16(self) -> torch.Tensor:
        """Return cached contiguous `[W_q; W_head; W_k]` weight (`[772, 6656]` BF16 on serving models)."""
        wq = self.attn_q_proj.weight
        wk = self.attn_k_proj.weight
        wh = self.head_proj.weight if self.head_proj is not None else None
        target_dtype = (
            wq.dtype
            if wq.dtype in (torch.bfloat16, torch.float16, torch.float32)
            else torch.bfloat16
        )
        sig = (
            wq.device,
            target_dtype,
            wq.data_ptr(),
            self._safe_tensor_version(wq),
            wk.data_ptr(),
            self._safe_tensor_version(wk),
            wh.data_ptr() if wh is not None else 0,
            self._safe_tensor_version(wh),
        )
        cached = self._fused_qhk_weight_bf16
        if cached is not None and self._fused_qhk_sig == sig and cached.device == wq.device:
            return cached
        parts = [wq.detach().to(target_dtype)]
        if wh is not None:
            parts.append(wh.detach().to(target_dtype))
        parts.append(wk.detach().to(target_dtype))
        fused = torch.cat(parts, dim=0).contiguous()
        self._fused_qhk_weight_bf16 = fused
        self._fused_qhk_sig = sig
        return fused

    def reset_parameters(self) -> None:
        self.invalidate_fused_weights()
        std = self.hidden_size**-0.5
        nn.init.normal_(self.attn_q_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.attn_k_proj.weight, mean=0.0, std=std)
        nn.init.zeros_(self.q_norm.weight)
        nn.init.zeros_(self.k_norm.weight)
        if self.head_proj is not None:
            # Zero-init so w_{t,r}^{(g)} = softplus(0 + inv_softplus(1)) == 1.0 identically at init!
            nn.init.zeros_(self.head_proj.weight)

    @torch.no_grad()
    def project_qkh_fused_tokens(
        self,
        hidden_states: torch.Tensor,
        *,
        q_out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Single-GEMM `[W_q; W_head; W_k]` + fused Triton `q_norm + softplus` in token-major layout.

        Returns:
            ``(q_idx_tok [N, H_k, H_r, d_idx], k_raw_tok [N, H_k, d_idx], hw_tok [N, H_k, H_r] | None)``
            with zero `.permute().contiguous()` copies!
        """
        h_2d = hidden_states.reshape(-1, self.hidden_size)
        n_tok = int(h_2d.shape[0])
        q_dim = self.num_q_heads * self.head_dim
        h_dim = self.num_q_heads if self.head_proj is not None else 0
        k_dim = self.num_kv_heads * self.head_dim
        device = h_2d.device

        if n_tok == 0:
            q_empty = torch.empty(
                (0, self.num_kv_heads, self.num_q_heads_per_kv, self.head_dim),
                dtype=q_out_dtype,
                device=device,
            )
            k_empty = torch.empty(
                (0, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=device
            )
            hw_empty = (
                torch.empty(
                    (0, self.num_kv_heads, self.num_q_heads_per_kv),
                    dtype=torch.float32,
                    device=device,
                )
                if self.head_proj is not None
                else None
            )
            return q_empty, k_empty, hw_empty

        w_qhk = self._get_fused_qhk_weight_bf16()
        h_in = h_2d if h_2d.dtype == w_qhk.dtype else h_2d.to(w_qhk.dtype)
        qhk = F.linear(h_in, w_qhk)  # [N, q_dim + h_dim + k_dim] (1 single GEMM/GEMV!)
        k_raw_tok = qhk[:, q_dim + h_dim : q_dim + h_dim + k_dim].view(
            n_tok, self.num_kv_heads, self.head_dim
        )

        if triton is not None and device.type == "cuda" and self.head_dim == 128:
            q_out = torch.empty(
                (n_tok, self.num_kv_heads, self.num_q_heads_per_kv, 128),
                dtype=q_out_dtype,
                device=device,
            )
            has_hp = self.head_proj is not None
            hw_out = (
                torch.empty(
                    (n_tok, self.num_kv_heads, self.num_q_heads_per_kv),
                    dtype=torch.float32,
                    device=device,
                )
                if has_hp
                else None
            )
            hw_arg = hw_out if hw_out is not None else q_out.view(-1)[:1]
            qw_c = self.q_norm.weight if self.q_norm.weight.stride(0) == 1 else self.q_norm.weight.contiguous()
            hq_pad = max(1, 1 << (self.num_q_heads - 1).bit_length())
            _triton_fused_qnorm_softplus_kernel[(n_tok,)](
                qhk,
                qhk.stride(0),
                qw_c,
                q_out,
                0,
                128,
                self.num_q_heads * 128,
                hw_arg,
                0,
                1,
                self.num_q_heads if has_hp else 0,
                n_tok,
                n_tok,
                H_Q=self.num_q_heads,
                H_Q_PAD=hq_pad,
                HAS_HEAD_PROJ=has_hp,
                NORM_EPS=float(self.q_norm.eps),
                INV_SOFTPLUS_1=float(_INV_SOFTPLUS_1),
                num_warps=2,
            )
            return q_out, k_raw_tok, hw_out

        q_raw = qhk[:, :q_dim].view(
            n_tok, self.num_kv_heads, self.num_q_heads_per_kv, self.head_dim
        )
        q_normed = self.q_norm(q_raw.float()).to(q_out_dtype).contiguous()
        if self.head_proj is not None:
            raw_w = qhk[:, q_dim : q_dim + h_dim].float()
            hw_out = F.softplus(raw_w + _INV_SOFTPLUS_1).view(
                n_tok, self.num_kv_heads, self.num_q_heads_per_kv
            ).contiguous()
        else:
            hw_out = None
        return q_normed, k_raw_tok, hw_out

    @torch.no_grad()
    def project_raw_keys_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project only `k_idx_raw` `[N, H_k, d_idx]` (skips `q_idx`, `q_norm`, and `head_w`!)."""
        h_2d = hidden_states.reshape(-1, self.hidden_size)
        n_tok = int(h_2d.shape[0])
        if n_tok == 0:
            return torch.empty(
                (0, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=h_2d.device,
            )
        q_dim = self.num_q_heads * self.head_dim
        h_dim = self.num_q_heads if self.head_proj is not None else 0
        w_k = self._get_fused_qhk_weight_bf16()[q_dim + h_dim :]
        h_in = h_2d if h_2d.dtype == w_k.dtype else h_2d.to(w_k.dtype)
        return F.linear(h_in, w_k).view(n_tok, self.num_kv_heads, self.head_dim)

    def project_queries(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project exact per-token indexer queries ``q_{t,r}^{idx,(g)}`` (ZERO query pooling!).

        Args:
            hidden_states: Post-``input_layernorm`` hidden states ``[B, T, hidden_size]`` or
                ``[T, hidden_size]``.

        Returns:
            ``(q_idx [B, H_k, H_q_per_kv, T, d_idx] float32, head_w [B, H_k, H_q_per_kv, T] | None)``
        """
        squeezed = hidden_states.ndim == 2
        h = hidden_states.unsqueeze(0) if squeezed else hidden_states
        bsz, t_len, d_in = h.shape
        if d_in != self.hidden_size:
            raise ValueError(
                f"Expected hidden_states trailing dim {self.hidden_size}, got {d_in}"
            )
        if (
            not torch.is_grad_enabled()
            and triton is not None
            and h.is_cuda
            and self.head_dim == 128
            and t_len > 0
        ):
            q_dim = self.num_q_heads * 128
            has_hp = self.head_proj is not None
            h_dim = self.num_q_heads if has_hp else 0
            w_qh = self._get_fused_qhk_weight_bf16()[: q_dim + h_dim]
            h_2d = h.reshape(bsz * t_len, d_in)
            h_in = h_2d if h_2d.dtype == w_qh.dtype else h_2d.to(w_qh.dtype)
            qh = F.linear(h_in, w_qh)
            q_out = torch.empty(
                (bsz, self.num_kv_heads, self.num_q_heads_per_kv, t_len, 128),
                dtype=torch.float32,
                device=h.device,
            )
            hw_out = (
                torch.empty(
                    (bsz, self.num_kv_heads, self.num_q_heads_per_kv, t_len),
                    dtype=torch.float32,
                    device=h.device,
                )
                if has_hp
                else None
            )
            hw_arg = hw_out if hw_out is not None else q_out.view(-1)[:1]
            qw_c = self.q_norm.weight if self.q_norm.weight.stride(0) == 1 else self.q_norm.weight.contiguous()
            hq_pad = max(1, 1 << (self.num_q_heads - 1).bit_length())
            n_total = bsz * t_len
            _triton_fused_qnorm_softplus_kernel[(n_total,)](
                qh,
                qh.stride(0),
                qw_c,
                q_out,
                self.num_q_heads * t_len * 128,
                t_len * 128,
                128,
                hw_arg,
                (self.num_q_heads * t_len) if has_hp else 0,
                t_len if has_hp else 0,
                1 if has_hp else 0,
                n_total,
                t_len,
                H_Q=self.num_q_heads,
                H_Q_PAD=hq_pad,
                HAS_HEAD_PROJ=has_hp,
                NORM_EPS=float(self.q_norm.eps),
                INV_SOFTPLUS_1=float(_INV_SOFTPLUS_1),
                num_warps=2,
            )
            return q_out, hw_out

        w_q = self.attn_q_proj.weight
        h_cast = h.to(dtype=w_q.dtype)
        q_raw = F.linear(h_cast, w_q).view(
            bsz, t_len, self.num_kv_heads, self.num_q_heads_per_kv, self.head_dim
        )
        # Apply `(1 + w)` RMSNorm on the exact single-token query vectors (pure NoPE!):
        q_normed = self.q_norm(q_raw).permute(0, 2, 3, 1, 4).float().contiguous()

        if self.head_proj is not None:
            w_h = self.head_proj.weight
            raw_w = F.linear(h.to(dtype=w_h.dtype), w_h).float()
            head_w = F.softplus(raw_w + _INV_SOFTPLUS_1).view(
                bsz, t_len, self.num_kv_heads, self.num_q_heads_per_kv
            ).permute(0, 2, 3, 1).contiguous()
        else:
            head_w = None

        return q_normed, head_w

    def project_raw_keys(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project per-token raw Pure-NoPE indexer keys ``k_j^{raw,(g)}`` (`[B, H_k, S, d_idx]`)."""
        h = hidden_states.unsqueeze(0) if hidden_states.ndim == 2 else hidden_states
        bsz, s_len, d_in = h.shape
        if d_in != self.hidden_size:
            raise ValueError(
                f"Expected hidden_states trailing dim {self.hidden_size}, got {d_in}"
            )
        w_k = self.attn_k_proj.weight
        k_raw = F.linear(h.to(dtype=w_k.dtype), w_k).view(
            bsz, s_len, self.num_kv_heads, self.head_dim
        )
        return k_raw.permute(0, 2, 1, 3).contiguous()

    def pool_subblocks4_from_raw_keys(
        self,
        k_raw_bgsd: torch.Tensor,
        *,
        summary_kv_mode: SummaryKVMode | None = None,
        ste: bool = False,
    ) -> torch.Tensor:
        """Linear-mean pool every 4-token sub-block + `(1 + w)` `k_norm` -> ``[B, H_k, ceil(S/4), d_idx]``.

        Handles partial trailing sub-blocks (`S % 4 != 0`) by exact valid-token averaging.
        """
        bsz, h_kv, s_len, dim = k_raw_bgsd.shape
        if s_len == 0:
            return torch.empty(
                (bsz, h_kv, 0, dim), dtype=torch.float32, device=k_raw_bgsd.device
            )
        sb = self.subblock_size
        num_full = s_len // sb
        rem = s_len % sb
        kf = k_raw_bgsd.float()
        parts: list[torch.Tensor] = []
        if num_full > 0:
            full_mean = kf[:, :, : num_full * sb, :].reshape(
                bsz, h_kv, num_full, sb, dim
            ).mean(dim=3)
            parts.append(full_mean)
        if rem > 0:
            tail_mean = kf[:, :, num_full * sb :, :].mean(dim=2, keepdim=True)
            parts.append(tail_mean)
        k_mean = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        k_bar = self.k_norm(k_mean).float()
        if summary_kv_mode is not None and normalize_summary_kv_mode(summary_kv_mode) != "bfloat16":
            k_bar = quantize_dequantize_summary(
                k_bar, mode=summary_kv_mode, ste=ste
            )
        return k_bar

    def build_subblock4_keys(
        self,
        hidden_states: torch.Tensor,
        *,
        summary_kv_mode: SummaryKVMode | None = None,
        ste: bool = False,
    ) -> torch.Tensor:
        """Project ``hidden_states [B, S, D]`` -> post-`k_norm` 4-token sub-block keys ``[B, H_k, U, d_idx]``."""
        k_raw = self.project_raw_keys(hidden_states)
        return self.pool_subblocks4_from_raw_keys(
            k_raw, summary_kv_mode=summary_kv_mode, ste=ste
        )

    def score_subblocks4(
        self,
        q_idx_bgrtd: torch.Tensor,
        k_sub4_bgud: torch.Tensor,
        *,
        head_w_bgrt: torch.Tensor | None = None,
        q_token_chunk: int = 512,
    ) -> torch.Tensor:
        """Compute exact per-token 4-token sub-block scores ``s_{t,u}^{(g)}`` (`[B, H_k, T, U]`).

        Formula:
            ``s_{t,u}^{(g)} = sum_{r=1}^{H_q_per_kv} w_{t,r}^{(g)} ReLU(<q_{t,r}^{idx,(g)}, k_bar_u^{idx,(g)}> / sqrt(d_idx))``
        """
        bsz, h_kv, h_r, t_len, dim = q_idx_bgrtd.shape
        u_len = int(k_sub4_bgud.shape[2])
        if t_len == 0 or u_len == 0:
            return torch.empty(
                (bsz, h_kv, t_len, u_len),
                dtype=torch.float32,
                device=q_idx_bgrtd.device,
            )

        qf = q_idx_bgrtd.float()
        kf_t = k_sub4_bgud.float().transpose(-1, -2).contiguous()  # [B, H_k, d_idx, U]
        kf_t_b = kf_t.reshape(bsz * h_kv, dim, u_len)
        step = max(1, int(q_token_chunk))
        chunks: list[torch.Tensor] = []

        for t0 in range(0, t_len, step):
            t1 = min(t0 + step, t_len)
            tc = t1 - t0
            q_c = qf[:, :, :, t0:t1, :].reshape(bsz * h_kv, h_r * tc, dim)
            dots = (
                torch.bmm(q_c, kf_t_b)
                .view(bsz, h_kv, h_r, tc, u_len)
                * self.sm_scale
            )
            act = F.relu(dots)
            if head_w_bgrt is not None:
                act = act * head_w_bgrt[:, :, :, t0:t1].float().unsqueeze(-1)
            chunks.append(act.sum(dim=2))  # [B, H_k, tc, U]

        return torch.cat(chunks, dim=2) if len(chunks) > 1 else chunks[0]

    @staticmethod
    def aggregate_subblocks4_to_pages16(
        sub4_scores_bgtu: torch.Tensor,
        num_pages16: int | None = None,
    ) -> torch.Tensor:
        """Aggregate 4-token sub-block scores to physical ``P=16`` pages via ``max_{u in {0,1,2,3}}``."""
        bsz, h_kv, t_len, u_len = sub4_scores_bgtu.shape
        n_pages = ((u_len + 3) // 4) if num_pages16 is None else int(num_pages16)
        if n_pages == 0:
            return torch.empty(
                (bsz, h_kv, t_len, 0),
                dtype=sub4_scores_bgtu.dtype,
                device=sub4_scores_bgtu.device,
            )
        target_u = n_pages * 4
        if u_len < target_u:
            padded = F.pad(sub4_scores_bgtu, (0, target_u - u_len), value=float("-inf"))
        else:
            padded = sub4_scores_bgtu[..., :target_u]
        return padded.view(bsz, h_kv, t_len, n_pages, 4).amax(dim=-1)

    def score_decode_pages16(
        self,
        hidden_states_q: torch.Tensor,
        k_sub4_bgud: torch.Tensor,
        *,
        num_pages16: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-token exact decode page scoring (`B_Q = 1`).

        Returns:
            ``(page_scores [B, H_k, P], sub4_scores [B, H_k, U])`` in ``float32``.
        """
        h_q = hidden_states_q.unsqueeze(1) if hidden_states_q.ndim == 2 else hidden_states_q
        q_idx, head_w = self.project_queries(h_q)  # [B, H_k, H_r, 1, d_idx]
        s_sub4 = self.score_subblocks4(
            q_idx, k_sub4_bgud, head_w_bgrt=head_w, q_token_chunk=1
        )  # [B, H_k, 1, U]
        s_page = self.aggregate_subblocks4_to_pages16(s_sub4, num_pages16=num_pages16)
        return s_page.squeeze(2), s_sub4.squeeze(2)

    def score_prefill_tiles_p16(
        self,
        hidden_states_q: torch.Tensor,
        k_sub4_bgud: torch.Tensor,
        *,
        seq_len: int,
        q_offset: int = 0,
        q_tile_size: int = 16,
        q_token_chunk: int = 512,
    ) -> tuple[torch.Tensor, int]:
        """Exact single-token query scoring + tile-max ``max_{t in Tile} S_{t,p}^{(g)}`` coalescing.

        **NEVER averages ``q_t`` before the dot product!**
        Enforces strict per-token causal completion ``(p + 1) * 16 <= t_global`` BEFORE taking
        ``max_{t in Tile}``, so no future token ever leaks into any sub-block mean or page score.

        Returns:
            ``(tile_page_scores [B, H_k, num_tiles, num_pages16], qt_start)``
        """
        h_q = hidden_states_q.unsqueeze(0) if hidden_states_q.ndim == 2 else hidden_states_q
        bsz, q_len, _ = h_q.shape
        device = h_q.device
        tile_sz = int(q_tile_size)
        q_off = int(q_offset)
        num_pages = (int(seq_len) + 15) // 16

        qt_start = q_off // tile_sz
        qt_end = (q_off + q_len + tile_sz - 1) // tile_sz
        num_tiles = max(1, qt_end - qt_start)

        tile_scores = torch.full(
            (bsz, self.num_kv_heads, num_tiles, num_pages),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        if q_len == 0 or num_pages == 0:
            return tile_scores, qt_start

        if (
            triton is not None
            and device.type == "cuda"
            and not torch.is_grad_enabled()
            and self.head_dim == 128
            and (tile_sz % 16 == 0)
            and self.num_q_heads_per_kv in (2, 4)
        ):
            q_idx, head_w = self.project_queries(h_q)
            return _run_triton_score_prefill_tiles_p16(
                q_idx_bgrtd=q_idx,
                k_sub4_bgud=k_sub4_bgud,
                head_w_bgrt=head_w,
                seq_len=seq_len,
                q_offset=q_off,
                q_tile_size=tile_sz,
            )

        page_end_tok = (
            torch.arange(1, num_pages + 1, device=device, dtype=torch.long) * 16
        ).view(1, 1, 1, num_pages)

        # Stream in tile-aligned chunks to keep [B, H_k, chunk, num_pages] tiny even up to 1M tokens!
        tiles_per_chunk = max(1, int(q_token_chunk) // tile_sz)
        for tile_i0 in range(0, num_tiles, tiles_per_chunk):
            tile_i1 = min(tile_i0 + tiles_per_chunk, num_tiles)
            g_t0 = max(q_off, (qt_start + tile_i0) * tile_sz)
            g_t1 = min(q_off + q_len, (qt_start + tile_i1) * tile_sz)
            if g_t0 >= g_t1:
                continue
            loc0 = g_t0 - q_off
            loc1 = g_t1 - q_off
            h_chunk = h_q[:, loc0:loc1, :]
            q_idx, head_w = self.project_queries(h_chunk)
            s_sub4 = self.score_subblocks4(
                q_idx,
                k_sub4_bgud,
                head_w_bgrt=head_w,
                q_token_chunk=loc1 - loc0,
            )  # [B, H_k, tc, U]
            s_page = self.aggregate_subblocks4_to_pages16(
                s_sub4, num_pages16=num_pages
            )  # [B, H_k, tc, P]

            # Strict per-token causal completion guard: page p completed iff (p + 1) * 16 <= t_global!
            t_glob = torch.arange(g_t0, g_t1, device=device, dtype=torch.long).view(
                1, 1, g_t1 - g_t0, 1
            )
            completed_causal = page_end_tok <= t_glob
            s_page = s_page.masked_fill(~completed_causal, float("-inf"))

            # Vectorized tile-max coalescing (zero averaging of Q!):
            n_ct = tile_i1 - tile_i0
            pad_left = g_t0 - (qt_start + tile_i0) * tile_sz
            pad_right = (qt_start + tile_i1) * tile_sz - g_t1
            if pad_left > 0 or pad_right > 0:
                s_padded = F.pad(
                    s_page, (0, 0, pad_left, pad_right), value=float("-inf")
                )
            else:
                s_padded = s_page
            tile_max = s_padded.view(
                bsz, self.num_kv_heads, n_ct, tile_sz, num_pages
            ).amax(dim=3)
            tile_scores[:, :, tile_i0:tile_i1, :] = tile_max

        return tile_scores, qt_start


def build_prefill_tile_page16_mask(
    tile_page_scores: torch.Tensor,
    *,
    seq_len: int,
    q_offset: int,
    q_len: int,
    q_tile_size: int,
    qt_start: int,
    config: HNSARv3Config,
    budget_cap: int | None = None,
    budget_ratio: float | None = None,
    enable_cmp: bool | None = None,
    bg_version: BGVersion | None = None,
    bg_budget_ratio: float | None = None,
) -> torch.Tensor:
    """Build causal ``[B, H_k, num_tiles, num_pages16]`` boolean `P=16` page mask for tile-max prefill."""
    bsz, h_kv, num_tiles, num_pages = tile_page_scores.shape
    device = tile_page_scores.device
    b_cap = config.budget_cap if (budget_cap is None and budget_ratio is None) else budget_cap
    b_rat = config.budget_ratio if budget_ratio is None else budget_ratio
    cmp_on = config.enable_cmp if enable_cmp is None else bool(enable_cmp)
    eff_bg_ver = normalize_bg_version(
        config.bg_version if bg_version is None else bg_version
    )
    eff_bg_rat = float(
        config.bg_budget_ratio if bg_budget_ratio is None else bg_budget_ratio
    )

    seq_plan = compute_hnsar_v3_budget_plan(
        seq_len=seq_len,
        budget_cap=b_cap,
        budget_ratio=b_rat,
        enable_cmp=cmp_on,
        bg_version=eff_bg_ver,
        bg_budget_ratio=eff_bg_rat,
        fractional_min_budget=config.fractional_min_budget,
        fractional_hard_cap=config.fractional_hard_cap,
    )

    # Last global query token inside each tile determines its causal upper bound:
    tile_ids = torch.arange(qt_start, qt_start + num_tiles, device=device, dtype=torch.long)
    tile_last_tok = torch.clamp((tile_ids + 1) * int(q_tile_size) - 1, max=q_offset + q_len - 1)
    tile_last_page = (tile_last_tok // 16).view(num_tiles, 1)
    p_idx = torch.arange(num_pages, device=device, dtype=torch.long).view(1, num_pages)
    causal_2d = p_idx <= tile_last_page

    if seq_plan.is_dense_passthrough:
        return causal_2d.view(1, 1, num_tiles, num_pages).expand(
            bsz, h_kv, num_tiles, num_pages
        ).contiguous()

    # Tile anchors: initial sink_pages16 + trailing causal tail_pages16 (covers all local tile pages!):
    tile_first_tok = torch.clamp(tile_ids * int(q_tile_size), min=q_offset)
    tile_first_page = (tile_first_tok // 16).view(num_tiles, 1)
    sink_p = seq_plan.sink_pages16
    tail_p = max(1, seq_plan.tail_pages16)
    tail_start_2d = torch.minimum(
        tile_first_page,
        torch.clamp(tile_last_page + 1 - tail_p, min=0),
    )
    anchor_2d = causal_2d & ((p_idx < sink_p) | (p_idx >= tail_start_2d))
    mask_out = anchor_2d.view(1, 1, num_tiles, num_pages).expand(
        bsz, h_kv, num_tiles, num_pages
    ).clone()

    # Strictly completed causal candidate pages outside anchors:
    # A page p is eligible for dynamic selection iff p >= sink_p, p < tail_start, AND finite score.
    cand_2d = causal_2d & (~anchor_2d) & (
        ((p_idx + 1) * 16) <= tile_last_tok.view(num_tiles, 1)
    )
    masked_scores = tile_page_scores.detach().masked_fill(
        ~cand_2d.view(1, 1, num_tiles, num_pages), float("-inf")
    )

    dense_rows: list[int] = []
    take_all_rows: list[int] = []
    rows_by_k: dict[int, list[int]] = {}
    q_end_tok = int(q_offset) + int(q_len) - 1
    tile_sz_i = int(q_tile_size)

    # Pure CPU integer loop — ZERO GPU-CPU `.item()` synchronizations!
    for r in range(num_tiles):
        qt_g = int(qt_start) + r
        t_first = max(int(q_offset), qt_g * tile_sz_i)
        t_last = min(int(seq_len) - 1, q_end_tok, (qt_g + 1) * tile_sz_i - 1)
        prefix_len = t_last + 1
        row_plan = compute_hnsar_v3_budget_plan(
            seq_len=prefix_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            enable_cmp=cmp_on,
            bg_version=eff_bg_ver,
            bg_budget_ratio=eff_bg_rat,
            fractional_min_budget=config.fractional_min_budget,
            fractional_hard_cap=config.fractional_hard_cap,
        )
        if row_plan.is_dense_passthrough:
            dense_rows.append(r)
            continue
        t_first_p = t_first // 16
        t_last_p = t_last // 16
        t_tail_start = min(t_first_p, max(0, t_last_p + 1 - tail_p))
        max_completed_p = t_last // 16  # page p completed iff (p+1)*16 <= t_last -> p < t_last // 16
        avail_upper = min(num_pages, t_tail_start, max_completed_p)
        avail_cand = max(0, avail_upper - sink_p)
        if avail_cand <= 0:
            continue
        k_take = min(avail_cand, row_plan.slc_dyn_pages16)
        if k_take <= 0:
            continue
        if k_take >= avail_cand:
            take_all_rows.append(r)
        else:
            rows_by_k.setdefault(k_take, []).append(r)

    if dense_rows:
        if dense_rows[-1] - dense_rows[0] + 1 == len(dense_rows):
            r0, r1 = dense_rows[0], dense_rows[-1] + 1
            mask_out[:, :, r0:r1, :] = causal_2d[r0:r1].view(1, 1, -1, num_pages)
        else:
            d_t = torch.tensor(dense_rows, device=device, dtype=torch.long)
            mask_out[:, :, d_t, :] = causal_2d[d_t].view(1, 1, -1, num_pages)
    if take_all_rows:
        if take_all_rows[-1] - take_all_rows[0] + 1 == len(take_all_rows):
            r0, r1 = take_all_rows[0], take_all_rows[-1] + 1
            mask_out[:, :, r0:r1, :] |= cand_2d[r0:r1].view(1, 1, -1, num_pages)
        else:
            ta_t = torch.tensor(take_all_rows, device=device, dtype=torch.long)
            mask_out[:, :, ta_t, :] = mask_out[:, :, ta_t, :] | cand_2d[ta_t].view(
                1, 1, -1, num_pages
            )
    for k_take, r_list in rows_by_k.items():
        if r_list[-1] - r_list[0] + 1 == len(r_list):
            r0, r1 = r_list[0], r_list[-1] + 1
            topk_idx = torch.topk(masked_scores[:, :, r0:r1, :], k=k_take, dim=-1).indices
            mask_out[:, :, r0:r1, :].scatter_(-1, topk_idx, True)
        else:
            r_t = torch.tensor(r_list, device=device, dtype=torch.long)
            topk_idx = torch.topk(masked_scores[:, :, r_t, :], k=k_take, dim=-1).indices
            sub = mask_out[:, :, r_t, :]
            sub.scatter_(-1, topk_idx, True)
            mask_out[:, :, r_t, :] = sub

    return mask_out


class HNSARv3KVSession:
    """Unified `P=16` KV cache + Quantized (`BF16 | FP8_E4M3 | NVFP4`) 4-token Indexer & `cmp` Cache."""

    def __init__(
        self,
        *,
        batch_size: int = 1,
        max_seq_len: int = 131072,
        kv_mode: str = "bfloat16",
        summary_kv_mode: SummaryKVMode = "q4_0",
        enable_cmp: bool = False,
        bg_version: BGVersion = "v1",
        store_kv: bool = True,
        num_qo_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        indexer_head_dim: int = 128,
        subblock_size: int = 4,
        base_cmp_block_size: int = 64,
        device: str | torch.device = "cpu",
        workspace_buffer: torch.Tensor | None = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.indexer_head_dim = int(indexer_head_dim)
        self.subblock_size = int(subblock_size)
        self.base_cmp_block_size = int(base_cmp_block_size)
        self.summary_kv_mode: SummaryKVMode = normalize_summary_kv_mode(summary_kv_mode)
        self.enable_cmp = bool(enable_cmp)
        self.bg_version: BGVersion = normalize_bg_version(bg_version)
        self.store_kv = bool(store_kv)
        self.device = torch.device(device)

        self.max_pages_per_seq = (int(max_seq_len) + 15) // 16
        self.max_seq_len = self.max_pages_per_seq * 16
        self.max_subblocks4 = self.max_pages_per_seq * 4
        self.max_blocks64 = (self.max_seq_len + self.base_cmp_block_size - 1) // self.base_cmp_block_size

        # Main P=16 KV store (skipped when `store_kv=False`, e.g., when HuggingFace DynamicCache owns K/V):
        self._use_hierarchical_kv = (
            self.store_kv and self.device.type == "cuda" and self.head_dim == 128
        )
        if not self.store_kv:
            self.kv_cache = None
            self._k_pages_ref = None
            self._v_pages_ref = None
        elif self._use_hierarchical_kv:
            self.kv_cache: HierarchicalPagedKVCache | None = HierarchicalPagedKVCache(
                batch_size=self.batch_size,
                max_seq_len=self.max_seq_len,
                page_size=16,
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                kv_mode=kv_mode,
                device=self.device,
                workspace_buffer=workspace_buffer,
            )
            self._k_pages_ref: torch.Tensor | None = None
            self._v_pages_ref: torch.Tensor | None = None
        else:
            self.kv_cache = None
            self._k_pages_ref = torch.zeros(
                (self.batch_size, self.num_kv_heads, self.max_pages_per_seq, 16, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._v_pages_ref = torch.zeros(
                (self.batch_size, self.num_kv_heads, self.max_pages_per_seq, 16, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # Quantized 4-token sub-block indexer key cache (`BF16 | FP8_E4M3 | NVFP4`):
        self.idx_k_sub4_cache = QuantizedSummaryTensor(
            (self.batch_size, self.num_kv_heads, self.max_subblocks4, self.indexer_head_dim),
            mode=self.summary_kv_mode,
            device=self.device,
        )
        self.tail_idx_k_raw = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.subblock_size, self.indexer_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.num_committed_sub4: int = 0
        self.tail_sub4_len: int = 0
        self._tail_snapshots: dict[int, dict[str, Any]] = {}

        # Optional quantized `cmp` 64-token summary caches (ONLY allocated when enable_cmp=True):
        if self.enable_cmp:
            self.k_cmp64_cache: QuantizedSummaryTensor | None = QuantizedSummaryTensor(
                (self.batch_size, self.num_kv_heads, self.max_blocks64, self.head_dim),
                mode=self.summary_kv_mode,
                device=self.device,
            )
            self.v_cmp64_cache: QuantizedSummaryTensor | None = QuantizedSummaryTensor(
                (self.batch_size, self.num_kv_heads, self.max_blocks64, self.head_dim),
                mode=self.summary_kv_mode,
                device=self.device,
            )
            self.tail_k_cmp_buf: torch.Tensor | None = torch.zeros(
                (self.batch_size, self.num_kv_heads, self.base_cmp_block_size, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.tail_v_cmp_buf: torch.Tensor | None = torch.zeros(
                (self.batch_size, self.num_kv_heads, self.base_cmp_block_size, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.e_k64_cache: torch.Tensor | None = torch.zeros(
                (self.batch_size, self.num_kv_heads, self.max_blocks64),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.k_cmp64_cache = None
            self.v_cmp64_cache = None
            self.tail_k_cmp_buf = None
            self.tail_v_cmp_buf = None
            self.e_k64_cache = None

        self.num_committed_blocks64: int = 0
        self.tail_cmp64_len: int = 0
        self._seq_len: int = 0

    def reset(self) -> None:
        if self.kv_cache is not None:
            self.kv_cache.reset()
        self.idx_k_sub4_cache.zero_()
        self.num_committed_sub4 = 0
        self.tail_sub4_len = 0
        if self.k_cmp64_cache is not None and self.v_cmp64_cache is not None:
            self.k_cmp64_cache.zero_()
            self.v_cmp64_cache.zero_()
        if self.e_k64_cache is not None:
            self.e_k64_cache.zero_()
        self.num_committed_blocks64 = 0
        self.tail_cmp64_len = 0
        self._seq_len = 0
        self._tail_snapshots.clear()

    def snapshot_tail_state(self) -> dict[str, Any]:
        """Snapshot tiny partial-tail buffers at ``self._seq_len`` for O(1) exact prefix rollback."""
        snap: dict[str, Any] = {
            "seq_len": int(self._seq_len),
            "num_committed_sub4": int(self.num_committed_sub4),
            "tail_sub4_len": int(self.tail_sub4_len),
            "tail_idx_k_raw": self.tail_idx_k_raw.detach().cpu().clone(),
            "num_committed_blocks64": int(self.num_committed_blocks64),
            "tail_cmp64_len": int(self.tail_cmp64_len),
            "tail_k_cmp_buf": (
                self.tail_k_cmp_buf.detach().cpu().clone()
                if self.tail_k_cmp_buf is not None
                else None
            ),
            "tail_v_cmp_buf": (
                self.tail_v_cmp_buf.detach().cpu().clone()
                if self.tail_v_cmp_buf is not None
                else None
            ),
        }
        self._tail_snapshots[int(self._seq_len)] = snap
        return snap

    @torch.no_grad()
    def truncate_to(
        self,
        target_len: int,
        *,
        k_prefix_bhsd: torch.Tensor | None = None,
        v_prefix_bhsd: torch.Tensor | None = None,
    ) -> None:
        """O(1) exact rollback of quantized indexer & cmp caches to ``target_len <= seq_len``."""
        tgt = int(target_len)
        if tgt <= 0:
            self.reset()
            return
        if tgt >= self._seq_len:
            return
        snap = self._tail_snapshots.get(tgt, None)
        if snap is not None:
            self.num_committed_sub4 = int(snap["num_committed_sub4"])
            self.tail_sub4_len = int(snap["tail_sub4_len"])
            self.tail_idx_k_raw.copy_(snap["tail_idx_k_raw"].to(device=self.device))
            self.num_committed_blocks64 = int(snap["num_committed_blocks64"])
            self.tail_cmp64_len = int(snap["tail_cmp64_len"])
            if self.tail_k_cmp_buf is not None and snap["tail_k_cmp_buf"] is not None:
                self.tail_k_cmp_buf.copy_(snap["tail_k_cmp_buf"].to(device=self.device))
            if self.tail_v_cmp_buf is not None and snap["tail_v_cmp_buf"] is not None:
                self.tail_v_cmp_buf.copy_(snap["tail_v_cmp_buf"].to(device=self.device))
        else:
            self.num_committed_sub4 = tgt // self.subblock_size
            self.tail_sub4_len = 0
            self.tail_idx_k_raw.zero_()
            self.num_committed_blocks64 = tgt // self.base_cmp_block_size
            rem64 = tgt % self.base_cmp_block_size
            if (
                self.enable_cmp
                and rem64 > 0
                and k_prefix_bhsd is not None
                and v_prefix_bhsd is not None
                and self.tail_k_cmp_buf is not None
                and self.tail_v_cmp_buf is not None
            ):
                base64 = self.num_committed_blocks64 * self.base_cmp_block_size
                self.tail_k_cmp_buf[:, :, :rem64, :] = k_prefix_bhsd[
                    :, :, base64:tgt, :
                ].to(torch.bfloat16)
                self.tail_v_cmp_buf[:, :, :rem64, :] = v_prefix_bhsd[
                    :, :, base64:tgt, :
                ].to(torch.bfloat16)
                self.tail_cmp64_len = rem64
            else:
                self.tail_cmp64_len = 0

        if self.kv_cache is not None:
            self.kv_cache.seq_lens.fill_(tgt)
        self._seq_len = tgt

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @torch.no_grad()
    def grow_to(self, new_max_seq_len: int) -> None:
        """Grow summary/indexer cache capacity in-place while preserving all committed history bit-exact."""
        new_max_pages = (int(new_max_seq_len) + 15) // 16
        new_max_seq = new_max_pages * 16
        if new_max_seq <= self.max_seq_len:
            return
        if self.store_kv and self.kv_cache is not None:
            raise NotImplementedError(
                "In-place grow_to is supported for DynamicCache (store_kv=False) and CPU reference sessions."
            )

        new_max_sub4 = new_max_pages * 4
        new_max_blk64 = (
            new_max_seq + self.base_cmp_block_size - 1
        ) // self.base_cmp_block_size

        new_idx = QuantizedSummaryTensor(
            (self.batch_size, self.num_kv_heads, new_max_sub4, self.indexer_head_dim),
            mode=self.summary_kv_mode,
            device=self.device,
        )
        new_idx.copy_prefix_from(self.idx_k_sub4_cache, dim=2, count=self.num_committed_sub4)
        self.idx_k_sub4_cache = new_idx

        if (
            self.enable_cmp
            and self.k_cmp64_cache is not None
            and self.v_cmp64_cache is not None
        ):
            new_kc = QuantizedSummaryTensor(
                (self.batch_size, self.num_kv_heads, new_max_blk64, self.head_dim),
                mode=self.summary_kv_mode,
                device=self.device,
            )
            new_vc = QuantizedSummaryTensor(
                (self.batch_size, self.num_kv_heads, new_max_blk64, self.head_dim),
                mode=self.summary_kv_mode,
                device=self.device,
            )
            new_kc.copy_prefix_from(self.k_cmp64_cache, dim=2, count=self.num_committed_blocks64)
            new_vc.copy_prefix_from(self.v_cmp64_cache, dim=2, count=self.num_committed_blocks64)
            self.k_cmp64_cache = new_kc
            self.v_cmp64_cache = new_vc
            if self.e_k64_cache is not None:
                new_ek = torch.zeros(
                    (self.batch_size, self.num_kv_heads, new_max_blk64),
                    dtype=torch.float32,
                    device=self.device,
                )
                if self.num_committed_blocks64 > 0:
                    new_ek[:, :, : self.num_committed_blocks64].copy_(
                        self.e_k64_cache[:, :, : self.num_committed_blocks64]
                    )
                self.e_k64_cache = new_ek

        if self._k_pages_ref is not None and self._v_pages_ref is not None:
            old_p = self.max_pages_per_seq
            new_kp = torch.zeros(
                (self.batch_size, self.num_kv_heads, new_max_pages, 16, self.head_dim),
                dtype=self._k_pages_ref.dtype,
                device=self.device,
            )
            new_vp = torch.zeros(
                (self.batch_size, self.num_kv_heads, new_max_pages, 16, self.head_dim),
                dtype=self._v_pages_ref.dtype,
                device=self.device,
            )
            new_kp[:, :, :old_p].copy_(self._k_pages_ref)
            new_vp[:, :, :old_p].copy_(self._v_pages_ref)
            self._k_pages_ref = new_kp
            self._v_pages_ref = new_vp

        self.max_pages_per_seq = new_max_pages
        self.max_seq_len = new_max_seq
        self.max_subblocks4 = new_max_sub4
        self.max_blocks64 = new_max_blk64

    def summary_cache_memory_bytes(self) -> dict[str, int]:
        """Return exact allocated storage bytes of quantized indexer & cmp caches."""
        idx_b = self.idx_k_sub4_cache.nbytes
        cmp_b = (
            (self.k_cmp64_cache.nbytes + self.v_cmp64_cache.nbytes)
            if (self.k_cmp64_cache is not None and self.v_cmp64_cache is not None)
            else 0
        )
        return {
            "indexer_sub4_bytes": idx_b,
            "cmp64_bytes": cmp_b,
            "total_summary_bytes": idx_b + cmp_b,
        }

    @torch.no_grad()
    def append(
        self,
        hidden_states_btd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        core: "HNSARv3Core",
    ) -> None:
        """Append new tokens into main `P=16` KV cache + quantized 4-token indexer & optional `cmp` caches."""
        seq_add = int(k_tilde_bhsd.shape[2])
        if seq_add == 0:
            return
        if self._seq_len + seq_add > self.max_seq_len:
            raise OverflowError(
                f"HNSARv3KVSession overflow: {self._seq_len + seq_add} > {self.max_seq_len}"
            )

        # 1. Main P=16 KV append (only when session owns KV storage):
        if self.store_kv:
            if self.kv_cache is not None:
                self.kv_cache.append(k_tilde_bhsd, v_bhsd, kv_input_layout="BHSD")
            else:
                assert self._k_pages_ref is not None and self._v_pages_ref is not None
                pos = torch.arange(
                    self._seq_len, self._seq_len + seq_add, device=self.device, dtype=torch.long
                )
                p_ids = pos // 16
                s_ids = pos % 16
                self._k_pages_ref[:, :, p_ids, s_ids, :] = k_tilde_bhsd.to(torch.bfloat16)
                self._v_pages_ref[:, :, p_ids, s_ids, :] = v_bhsd.to(torch.bfloat16)

        # 2. Incremental 4-token sub-block indexer key append (Pure NoPE linear mean + k_norm -> Quantized!):
        if (
            triton is not None
            and self.device.type == "cuda"
            and self.subblock_size == 4
            and self.num_kv_heads == 2
            and self.indexer_head_dim == 128
        ):
            from ..serving.triton_nope_decode import append_contiguous_subblock4_triton

            h_in = hidden_states_btd.unsqueeze(0) if hidden_states_btd.ndim == 2 else hidden_states_btd
            k_raw_tok = core.indexer.project_raw_keys_tokens(h_in)  # [B*seq_add, 2, 128] BF16
            k_raw_bgsd = k_raw_tok.view(self.batch_size, seq_add, 2, 128).transpose(1, 2)
            self.num_committed_sub4, self.tail_sub4_len = append_contiguous_subblock4_triton(
                k_raw_bgsd=k_raw_bgsd,
                tail_idx_k_raw=self.tail_idx_k_raw,
                k_norm_weight=core.indexer.k_norm.weight,
                idx_k_sub4_cache=self.idx_k_sub4_cache,
                num_committed_sub4=self.num_committed_sub4,
                tail_sub4_len=self.tail_sub4_len,
                norm_eps=float(core.indexer.k_norm.eps),
            )
        else:
            k_raw = core.indexer.project_raw_keys(hidden_states_btd).float()  # [B, H_k, seq_add, d_idx]
            sb = self.subblock_size
            cur = 0
            if self.tail_sub4_len > 0:
                take = min(sb - self.tail_sub4_len, seq_add)
                self.tail_idx_k_raw[:, :, self.tail_sub4_len : self.tail_sub4_len + take, :] = k_raw[
                    :, :, :take, :
                ]
                self.tail_sub4_len += take
                cur += take
                if self.tail_sub4_len == sb:
                    k_bar = core.indexer.k_norm(self.tail_idx_k_raw.mean(dim=2, keepdim=True))
                    u_idx = self.num_committed_sub4
                    self.idx_k_sub4_cache.write_index(
                        (slice(None), slice(None), slice(u_idx, u_idx + 1)), k_bar
                    )
                    self.num_committed_sub4 += 1
                    self.tail_sub4_len = 0

            rem_add = seq_add - cur
            n_full_sub = rem_add // sb
            if n_full_sub > 0:
                end_full = cur + n_full_sub * sb
                k_bar_full = core.indexer.pool_subblocks4_from_raw_keys(
                    k_raw[:, :, cur:end_full, :], summary_kv_mode=None
                )
                u0 = self.num_committed_sub4
                u1 = u0 + n_full_sub
                self.idx_k_sub4_cache.write_index(
                    (slice(None), slice(None), slice(u0, u1)), k_bar_full
                )
                self.num_committed_sub4 = u1
                cur = end_full

            if cur < seq_add:
                left = seq_add - cur
                self.tail_idx_k_raw[:, :, :left, :] = k_raw[:, :, cur:seq_add, :]
                self.tail_sub4_len = left

        # 3. Optional quantized `cmp_64` / `bg_v2` coarse summary append (skipped completely when enable_cmp=False!):
        if (
            self.enable_cmp
            and (self.bg_version == "v2" or core.cmp_branch is not None)
            and self.k_cmp64_cache is not None
            and self.v_cmp64_cache is not None
            and self.tail_k_cmp_buf is not None
            and self.tail_v_cmp_buf is not None
        ):
            kb = k_tilde_bhsd.to(torch.bfloat16)
            vb = v_bhsd.to(torch.bfloat16)
            blk = self.base_cmp_block_size
            is_v2 = self.bg_version == "v2"
            c_cur = 0
            if self.tail_cmp64_len > 0:
                take = min(blk - self.tail_cmp64_len, seq_add)
                self.tail_k_cmp_buf[:, :, self.tail_cmp64_len : self.tail_cmp64_len + take, :] = kb[
                    :, :, :take, :
                ]
                self.tail_v_cmp_buf[:, :, self.tail_cmp64_len : self.tail_cmp64_len + take, :] = vb[
                    :, :, :take, :
                ]
                self.tail_cmp64_len += take
                c_cur += take
                if self.tail_cmp64_len == blk:
                    b_idx = self.num_committed_blocks64
                    if is_v2:
                        v2_c = build_block64_mean_and_energy(
                            self.tail_k_cmp_buf,
                            self.tail_v_cmp_buf,
                            base_block_size=blk,
                            out_dtype=torch.float32,
                        )
                        kc, vc = v2_c.k_bar, v2_c.v_bar
                        if self.e_k64_cache is not None:
                            self.e_k64_cache[:, :, b_idx : b_idx + 1].copy_(v2_c.e_k)
                    else:
                        assert core.cmp_branch is not None
                        kc, vc, _ = core.cmp_branch.compress_base_blocks64(
                            self.tail_k_cmp_buf, self.tail_v_cmp_buf
                        )
                    self.k_cmp64_cache.write_index(
                        (slice(None), slice(None), slice(b_idx, b_idx + 1)), kc
                    )
                    self.v_cmp64_cache.write_index(
                        (slice(None), slice(None), slice(b_idx, b_idx + 1)), vc
                    )
                    self.num_committed_blocks64 += 1
                    self.tail_cmp64_len = 0

            rem_c = seq_add - c_cur
            n_full_b = rem_c // blk
            if n_full_b > 0:
                end_c = c_cur + n_full_b * blk
                b0 = self.num_committed_blocks64
                b1 = b0 + n_full_b
                if is_v2:
                    v2_f = build_block64_mean_and_energy(
                        kb[:, :, c_cur:end_c, :],
                        vb[:, :, c_cur:end_c, :],
                        base_block_size=blk,
                        out_dtype=torch.float32,
                    )
                    kc_f, vc_f = v2_f.k_bar, v2_f.v_bar
                    if self.e_k64_cache is not None:
                        self.e_k64_cache[:, :, b0:b1].copy_(v2_f.e_k)
                else:
                    assert core.cmp_branch is not None
                    kc_f, vc_f, _ = core.cmp_branch.compress_base_blocks64(
                        kb[:, :, c_cur:end_c, :], vb[:, :, c_cur:end_c, :]
                    )
                self.k_cmp64_cache.write_index(
                    (slice(None), slice(None), slice(b0, b1)), kc_f
                )
                self.v_cmp64_cache.write_index(
                    (slice(None), slice(None), slice(b0, b1)), vc_f
                )
                self.num_committed_blocks64 = b1
                c_cur = end_c

            if c_cur < seq_add:
                left = seq_add - c_cur
                self.tail_k_cmp_buf[:, :, :left, :] = kb[:, :, c_cur:seq_add, :]
                self.tail_v_cmp_buf[:, :, :left, :] = vb[:, :, c_cur:seq_add, :]
                self.tail_cmp64_len = left

        self._seq_len += seq_add

    @torch.no_grad()
    def active_subblock4_keys(self, core: "HNSARv3Core") -> torch.Tensor:
        """Dequantize and return all ``ceil(seq_len / 4)`` cached 4-token sub-block indexer keys."""
        n_full = self.num_committed_sub4
        parts: list[torch.Tensor] = []
        if n_full > 0:
            parts.append(
                self.idx_k_sub4_cache.read_index(
                    (slice(None), slice(None), slice(0, n_full)), out_dtype=torch.float32
                )
            )
        if self.tail_sub4_len > 0:
            k_tail = core.indexer.k_norm(
                self.tail_idx_k_raw[:, :, : self.tail_sub4_len, :].mean(dim=2, keepdim=True)
            ).float()
            parts.append(k_tail)
        if not parts:
            return torch.empty(
                (self.batch_size, self.num_kv_heads, 0, self.indexer_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
        return torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]

    @torch.no_grad()
    def active_cmp64_summaries(
        self, core: "HNSARv3Core"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dequantize and return ``(k_cmp64, v_cmp64, valid_counts64)`` across ``ceil(N / 64)`` blocks."""
        assert (
            self.enable_cmp
            and core.cmp_branch is not None
            and self.k_cmp64_cache is not None
            and self.v_cmp64_cache is not None
            and self.tail_k_cmp_buf is not None
            and self.tail_v_cmp_buf is not None
        )
        n_full = self.num_committed_blocks64
        kc_parts: list[torch.Tensor] = []
        vc_parts: list[torch.Tensor] = []
        if n_full > 0:
            kc_parts.append(
                self.k_cmp64_cache.read_index(
                    (slice(None), slice(None), slice(0, n_full)), out_dtype=torch.float32
                )
            )
            vc_parts.append(
                self.v_cmp64_cache.read_index(
                    (slice(None), slice(None), slice(0, n_full)), out_dtype=torch.float32
                )
            )
        if self.tail_cmp64_len > 0:
            kc_t, vc_t, _ = core.cmp_branch.compress_base_blocks64(
                self.tail_k_cmp_buf[:, :, : self.tail_cmp64_len, :],
                self.tail_v_cmp_buf[:, :, : self.tail_cmp64_len, :],
            )
            kc_parts.append(kc_t.float())
            vc_parts.append(vc_t.float())

        counts = torch.full(
            (n_full + (1 if self.tail_cmp64_len > 0 else 0),),
            self.base_cmp_block_size,
            dtype=torch.int32,
            device=self.device,
        )
        if self.tail_cmp64_len > 0:
            counts[-1:].fill_(int(self.tail_cmp64_len))
        kc = torch.cat(kc_parts, dim=2) if len(kc_parts) > 1 else kc_parts[0]
        vc = torch.cat(vc_parts, dim=2) if len(vc_parts) > 1 else vc_parts[0]
        return kc, vc, counts

    @torch.no_grad()
    def active_bg_v2_summaries(self) -> BlockSummaryV2Cache:
        """Dequantize and return parameter-free `(k_bar64, v_bar64, e_k64, valid_counts64)` cache."""
        assert (
            self.enable_cmp
            and self.k_cmp64_cache is not None
            and self.v_cmp64_cache is not None
            and self.e_k64_cache is not None
            and self.tail_k_cmp_buf is not None
            and self.tail_v_cmp_buf is not None
        )
        n_full = self.num_committed_blocks64
        kc_parts: list[torch.Tensor] = []
        vc_parts: list[torch.Tensor] = []
        ek_parts: list[torch.Tensor] = []
        if n_full > 0:
            kc_parts.append(
                self.k_cmp64_cache.read_index(
                    (slice(None), slice(None), slice(0, n_full)), out_dtype=torch.float32
                )
            )
            vc_parts.append(
                self.v_cmp64_cache.read_index(
                    (slice(None), slice(None), slice(0, n_full)), out_dtype=torch.float32
                )
            )
            ek_parts.append(self.e_k64_cache[:, :, :n_full].float())

        if self.tail_cmp64_len > 0:
            v2_t = build_block64_mean_and_energy(
                self.tail_k_cmp_buf[:, :, : self.tail_cmp64_len, :],
                self.tail_v_cmp_buf[:, :, : self.tail_cmp64_len, :],
                base_block_size=self.base_cmp_block_size,
                out_dtype=torch.float32,
            )
            kc_parts.append(v2_t.k_bar.float())
            vc_parts.append(v2_t.v_bar.float())
            ek_parts.append(v2_t.e_k.float())

        total_b = n_full + (1 if self.tail_cmp64_len > 0 else 0)
        if total_b == 0:
            empty_kv = torch.empty(
                (self.batch_size, self.num_kv_heads, 0, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            empty_ek = torch.empty(
                (self.batch_size, self.num_kv_heads, 0),
                dtype=torch.float32,
                device=self.device,
            )
            empty_cnt = torch.empty((0,), dtype=torch.int32, device=self.device)
            return BlockSummaryV2Cache(
                k_bar=empty_kv,
                v_bar=empty_kv,
                e_k=empty_ek,
                valid_counts=empty_cnt,
                block_size=self.base_cmp_block_size,
            )

        counts = torch.full(
            (total_b,),
            self.base_cmp_block_size,
            dtype=torch.int32,
            device=self.device,
        )
        if self.tail_cmp64_len > 0:
            counts[-1:].fill_(int(self.tail_cmp64_len))
        kc = torch.cat(kc_parts, dim=2) if len(kc_parts) > 1 else kc_parts[0]
        vc = torch.cat(vc_parts, dim=2) if len(vc_parts) > 1 else vc_parts[0]
        ek = torch.cat(ek_parts, dim=2) if len(ek_parts) > 1 else ek_parts[0]
        return BlockSummaryV2Cache(
            k_bar=kc,
            v_bar=vc,
            e_k=ek,
            valid_counts=counts,
            block_size=self.base_cmp_block_size,
        )

    @staticmethod
    def gather_selected_pages_from_contiguous_kv(
        k_full_bhsd: torch.Tensor,
        v_full_bhsd: torch.Tensor,
        sel_logical_bgk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ``[B, H_k, K*16, D]`` BF16 KV directly from contiguous ``DynamicCache`` tensors."""
        bsz, h_kv, seq_len, dim = k_full_bhsd.shape
        k_cnt = int(sel_logical_bgk.shape[-1])
        device = k_full_bhsd.device
        intra16 = torch.arange(16, device=device, dtype=torch.long).view(1, 1, 1, 16)
        tok_idx = (sel_logical_bgk.long().unsqueeze(-1) * 16 + intra16).reshape(
            bsz, h_kv, k_cnt * 16
        )
        safe_idx = tok_idx.clamp(min=0, max=max(0, seq_len - 1)).unsqueeze(-1).expand(
            bsz, h_kv, k_cnt * 16, dim
        )
        k_sel = torch.gather(k_full_bhsd, 2, safe_idx)
        v_sel = torch.gather(v_full_bhsd, 2, safe_idx)
        return k_sel, v_sel

    def gather_selected_pages_kv(
        self,
        sel_logical_bgk: torch.Tensor,
        *,
        k_full_bhsd: torch.Tensor | None = None,
        v_full_bhsd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ``[B, H_k, K_pages * 16, D]`` BF16 KV tensors for selected logical ``P=16`` pages."""
        if k_full_bhsd is not None and v_full_bhsd is not None:
            return self.gather_selected_pages_from_contiguous_kv(
                k_full_bhsd, v_full_bhsd, sel_logical_bgk
            )
        bsz, h_kv, k_cnt = sel_logical_bgk.shape
        if self.kv_cache is not None:
            # Dequantize/gather from HierarchicalPagedKVCache
            k_list: list[torch.Tensor] = []
            v_list: list[torch.Tensor] = []
            for b in range(bsz):
                k_all, v_all = self.kv_cache.dequantize_logical_kv(b)
                n_p = (self._seq_len + 15) // 16
                pad_t = n_p * 16 - k_all.shape[0]
                if pad_t > 0:
                    k_all = F.pad(k_all, (0, 0, 0, 0, 0, pad_t))
                    v_all = F.pad(v_all, (0, 0, 0, 0, 0, pad_t))
                k_p = k_all.view(n_p, 16, h_kv, self.head_dim).permute(2, 0, 1, 3)  # [H_k, P, 16, D]
                v_p = v_all.view(n_p, 16, h_kv, self.head_dim).permute(2, 0, 1, 3)
                g_idx = torch.arange(h_kv, device=self.device).unsqueeze(1)
                k_list.append(k_p[g_idx, sel_logical_bgk[b].long()].reshape(h_kv, k_cnt * 16, self.head_dim))
                v_list.append(v_p[g_idx, sel_logical_bgk[b].long()].reshape(h_kv, k_cnt * 16, self.head_dim))
            return torch.stack(k_list, dim=0), torch.stack(v_list, dim=0)

        assert self._k_pages_ref is not None and self._v_pages_ref is not None
        b_idx = torch.arange(bsz, device=self.device).view(bsz, 1, 1)
        g_idx = torch.arange(h_kv, device=self.device).view(1, h_kv, 1)
        k_sel = self._k_pages_ref[b_idx, g_idx, sel_logical_bgk.long()].reshape(
            bsz, h_kv, k_cnt * 16, self.head_dim
        )
        v_sel = self._v_pages_ref[b_idx, g_idx, sel_logical_bgk.long()].reshape(
            bsz, h_kv, k_cnt * 16, self.head_dim
        )
        return k_sel, v_sel


@dataclass
class HNSARv3ForwardResult:
    """Rich output bundle from ``HNSARv3Core``."""

    u_fused: torch.Tensor
    u_slc: torch.Tensor
    u_cmp: torch.Tensor
    lse_slc: torch.Tensor
    lse_cmp: torch.Tensor
    lambda_cmp: torch.Tensor
    lambda_slc: torch.Tensor
    n_rem: torch.Tensor
    budget_plan: HNSARv3BudgetPlan
    selected_pages_mask: torch.Tensor  # [B, H_k, num_tiles, num_pages16] or [B, H_k, num_pages16]
    slc_active_tokens_per_kv: torch.Tensor
    cmp_active_blocks_per_kv: torch.Tensor
    total_active_tokens_per_kv: torch.Tensor


class HNSARv3Core(nn.Module):
    """Per-layer Phase-3 (`H-NSAR v3`) engine: Pure-NoPE `4x4 -> P=16` Indexer + Optional Adaptive `cmp`."""

    def __init__(
        self,
        config: HNSARv3Config | None = None,
        layer_idx: int = 3,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = HNSARv3Config() if config is None else config
        self.layer_idx = int(layer_idx)

        self.indexer = DecoupledNoPEPageIndexer(
            hidden_size=self.config.hidden_size,
            num_kv_heads=self.config.num_kv_heads,
            num_q_heads_per_kv=self.config.num_indexer_q_heads_per_kv,
            head_dim=self.config.indexer_head_dim,
            subblock_size=self.config.subblock_size,
            page_size=self.config.page_size,
            norm_eps=self.config.rms_norm_eps,
            use_head_proj=self.config.use_head_proj,
            param_dtype=self.config.param_dtype,
            device=device,
        )

        if self.config.include_cmp_modules:
            self.cmp_branch: HNSARCoarseCompressionBranch | None = HNSARCoarseCompressionBranch(
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.head_dim,
                base_block_size=self.config.base_cmp_block_size,
                param_dtype=self.config.param_dtype,
                device=device,
            )
            self.fusion: HNSARBranchFusion | None = HNSARBranchFusion(
                num_qo_heads=self.config.num_qo_heads,
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.head_dim,
                fusion_mode=self.config.fusion_mode,
                param_dtype=self.config.param_dtype,
                device=device,
            )
        else:
            self.cmp_branch = None
            self.fusion = None
        self.bg_v2 = ExperimentalBackgroundSummaryV2(self._build_bg_v2_config())
        if device is not None:
            self.bg_v2.to(device)
        self._cached_cmp_pack: dict[str, Any] | None = None
        self._cached_cmp_pack_device: torch.device | None = None

    def _build_bg_v2_config(self) -> ExperimentalBGv2Config:
        return ExperimentalBGv2Config(
            num_qo_heads=self.config.num_qo_heads,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            base_block_size=self.config.base_cmp_block_size,
            page_size=self.config.page_size,
            bg_budget_ratio=self.config.bg_budget_ratio,
            gate_mode=self.config.bg_gate_mode,
            tau_sharp=self.config.bg_tau_sharp,
            margin_sharp=self.config.bg_margin_sharp,
            variance_scale=self.config.bg_variance_scale,
            use_rem_cap=self.config.bg_use_rem_cap,
            use_horizon_rem_cap=self.config.bg_use_horizon_rem_cap,
            merge_logit_bias=self.config.bg_merge_logit_bias,
        )

    def sync_bg_v2_config(self) -> None:
        """Synchronize `self.bg_v2` parameters with `self.config.bg_*` fields in-place."""
        new_cfg = self._build_bg_v2_config()
        self.bg_v2.config = new_cfg
        with torch.no_grad():
            self.bg_v2.merge_bias_h.fill_(float(new_cfg.merge_logit_bias))

    def _get_cmp_pack(self, device: torch.device) -> dict[str, Any] | None:
        if self.cmp_branch is None or self.fusion is None:
            return None
        if self._cached_cmp_pack is not None and self._cached_cmp_pack_device == device:
            return self._cached_cmp_pack
        from ..serving.triton_nope_decode import pack_cmp_fusion_weights

        self._cached_cmp_pack = pack_cmp_fusion_weights(self)
        self._cached_cmp_pack_device = device
        return self._cached_cmp_pack

    def set_enable_cmp(self, enabled: bool) -> None:
        """Toggle ``cmp=ON`` vs ``cmp=OFF`` in-place on the same checkpoint."""
        flag = bool(enabled)
        if (
            flag
            and normalize_bg_version(self.config.bg_version) == "v1"
            and (self.cmp_branch is None or self.fusion is None)
        ):
            raise RuntimeError(
                "Cannot enable v1 cmp=True when include_cmp_modules=False (use bg_version='v2')."
            )
        self.config.enable_cmp = flag

    def set_bg_version(self, bg_version: BGVersion) -> None:
        """Toggle Background Summary version (`'v1' | 'v2'`) in-place."""
        ver = normalize_bg_version(bg_version)
        if ver == "v1" and self.config.enable_cmp and (self.cmp_branch is None or self.fusion is None):
            raise RuntimeError("bg_version='v1' with enable_cmp=True requires include_cmp_modules=True.")
        self.config.bg_version = ver
        self.sync_bg_v2_config()

    def set_bg_budget_ratio(self, bg_budget_ratio: float) -> None:
        """Set additive Background Summary v2 budget ratio (`>= 0.0`, e.g. `0.125` for `+12.5%`)."""
        r = float(bg_budget_ratio)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"bg_budget_ratio must be finite and >= 0.0, got {bg_budget_ratio}")
        self.config.bg_budget_ratio = r
        self.sync_bg_v2_config()

    def set_summary_kv_mode(self, mode: SummaryKVMode) -> None:
        """Toggle ``summary_kv_mode`` (`bfloat16 | fp8_e4m3 | nvfp4 | q4_0`, or `bf16 | fp8 | fp4 | int4`)."""
        self.config.summary_kv_mode = normalize_summary_kv_mode(mode)

    set_background_summary = set_enable_cmp
    set_index_cache_mode = set_summary_kv_mode

    def _execute_prefill_slc_p16(
        self,
        q_tilde_bhsd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        tile_page_mask_2kv: torch.Tensor,
        *,
        q_tile_size: int,
        qt_start: int,
        q_offset: int,
        backend: HNSARv3PrefillBackend,
        max_sel_pages: int | None = None,
        max_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute causal tile-coalesced ``P=16`` block-sparse ``slc`` attention."""
        bsz, h_q, q_len, dim = q_tilde_bhsd.shape
        _, h_kv, k_len, _ = k_tilde_bhsd.shape
        grp = self.config.gqa_group_size
        device = q_tilde_bhsd.device
        num_tiles = int(tile_page_mask_2kv.shape[2])
        num_pages = int(tile_page_mask_2kv.shape[3])

        use_triton = (
            backend in ("triton", "auto")
            and triton is not None
            and device.type == "cuda"
            and not torch.is_grad_enabled()
            and dim == 128
            and grp == 16
        )
        if use_triton:
            return _run_triton_p16_block_sparse_prefill(
                q_tilde_bhsd=q_tilde_bhsd,
                k_tilde_bhsd=k_tilde_bhsd,
                v_bhsd=v_bhsd,
                tile_page_mask_2kv=tile_page_mask_2kv,
                q_tile_size=int(q_tile_size),
                qt_start=int(qt_start),
                q_offset=int(q_offset),
                sm_scale=self.config.sm_scale,
                max_sel_pages=max_sel_pages,
                max_out=max_out,
            )

        use_flex = (
            backend in ("flex", "auto")
            and max_out is None
            and device.type == "cuda"
            and q_offset == 0
            and q_len == k_len
            and int(q_tile_size) == 16
        )
        if use_flex:
            bm = build_flex_block_mask_from_2kv(
                blk_mask_2kv=tile_page_mask_2kv,
                seq_len=k_len,
                num_qo_heads=h_q,
                block_size=16,
            )
            compiled_flex = _get_compiled_flex_attention()
            u_slc, lse_slc = compiled_flex(
                q_tilde_bhsd.to(torch.bfloat16),
                k_tilde_bhsd.to(torch.bfloat16),
                v_bhsd.to(torch.bfloat16),
                block_mask=bm,
                scale=self.config.sm_scale,
                enable_gqa=True,
                return_lse=True,
                kernel_options={"BLOCK_M": 16, "BLOCK_N": 16},
            )
            return u_slc.to(q_tilde_bhsd.dtype), lse_slc.float()

        # Exact vectorized per-tile gathered P=16 causal reference (supports arbitrary Q_TILE=16|64 & CPU/CUDA):
        u_out = torch.zeros((bsz, h_q, q_len, dim), dtype=torch.float32, device=device)
        lse_out = torch.zeros((bsz, h_q, q_len), dtype=torch.float32, device=device)
        if max_out is not None:
            max_out.fill_(float("-inf"))
        kf = k_tilde_bhsd.float()
        vf = v_bhsd.float()
        qf = q_tilde_bhsd.float().view(bsz, h_kv, grp, q_len, dim)
        intra16 = torch.arange(16, device=device, dtype=torch.long).unsqueeze(0)

        for r in range(num_tiles):
            qt_g = qt_start + r
            t_glob0 = max(q_offset, qt_g * int(q_tile_size))
            t_glob1 = min(q_offset + q_len, (qt_g + 1) * int(q_tile_size))
            if t_glob0 >= t_glob1:
                continue
            loc0 = t_glob0 - q_offset
            loc1 = t_glob1 - q_offset
            q_pos_r = torch.arange(t_glob0, t_glob1, device=device, dtype=torch.long).unsqueeze(1)

            for b in range(bsz):
                for g in range(h_kv):
                    sel_p = torch.nonzero(tile_page_mask_2kv[b, g, r], as_tuple=True)[0]
                    if sel_p.numel() == 0:
                        continue
                    cand_tok = (sel_p.unsqueeze(1) * 16 + intra16).reshape(-1)
                    valid_tok = cand_tok[cand_tok < k_len]
                    k_cat = kf[b, g].index_select(0, valid_tok)
                    v_cat = vf[b, g].index_select(0, valid_tok)
                    k_pos_r = valid_tok.unsqueeze(0)
                    logits = (
                        torch.matmul(qf[b, g, :, loc0:loc1, :], k_cat.T) * self.config.sm_scale
                    )
                    logits = logits.masked_fill(
                        (k_pos_r > q_pos_r).unsqueeze(0), float("-inf")
                    )
                    row_lse = torch.logsumexp(logits, dim=-1)
                    probs = torch.exp(logits - row_lse.unsqueeze(-1))
                    u_out[b, g * grp : (g + 1) * grp, loc0:loc1, :] = torch.matmul(probs, v_cat)
                    lse_out[b, g * grp : (g + 1) * grp, loc0:loc1] = row_lse
                    if max_out is not None:
                        max_out[b, g * grp : (g + 1) * grp, loc0:loc1] = logits.amax(dim=-1)

        return u_out.to(q_tilde_bhsd.dtype), lse_out

    @staticmethod
    def _compute_prefill_n_rem_from_tile_p16_mask(
        tile_page_mask_2kv: torch.Tensor,
        *,
        seq_len: int,
        q_tile_size: int,
        qt_start: int,
        q_offset: int,
        q_len: int,
        dyadic_level_m: int,
        base_cmp_block_size: int = 64,
    ) -> torch.Tensor:
        """Compute exact unselected past tokens ``n_rem [B, H_k, num_tiles, N_cmp]`` (`int32`).

        Guarantees strict zero double-counting AND strict causal safety: a dyadic coarse block
        ``b`` of span ``B_cmp = 64 * 2^m`` contributes ``n_rem > 0`` ONLY when its entire span
        lies strictly before the earliest query token in tile ``r`` (`(b + 1) * B_cmp <= tile_first_tok`),
        preventing any future-token leakage into coarse summaries!
        """
        bsz, h_kv, num_tiles, num_pages = tile_page_mask_2kv.shape
        device = tile_page_mask_2kv.device
        cmp_blk = int(base_cmp_block_size) * (1 << int(dyadic_level_m))
        pages_per_cmp = cmp_blk // 16
        n_cmp = (seq_len + cmp_blk - 1) // cmp_blk

        p_start = torch.arange(num_pages, device=device, dtype=torch.int32) * 16
        page_valid_tok = torch.clamp(int(seq_len) - p_start, min=0, max=16)  # [P]
        unselected_tok = (~tile_page_mask_2kv).to(torch.int32) * page_valid_tok.view(
            1, 1, 1, num_pages
        )  # [B, H_k, num_tiles, P]

        pad_p = n_cmp * pages_per_cmp - num_pages
        if pad_p > 0:
            unselected_tok = F.pad(unselected_tok, (0, pad_p), value=0)
        rem_cmp = (
            unselected_tok.view(bsz, h_kv, num_tiles, n_cmp, pages_per_cmp)
            .sum(dim=-1)
            .to(torch.int32)
        )

        # Strict causal completion guard on dyadic coarse blocks:
        tile_ids = torch.arange(qt_start, qt_start + num_tiles, device=device, dtype=torch.long)
        tile_first_tok = torch.clamp(tile_ids * int(q_tile_size), min=int(q_offset)).view(
            1, 1, num_tiles, 1
        )
        cmp_end_tok = (
            torch.arange(1, n_cmp + 1, device=device, dtype=torch.long).view(1, 1, 1, n_cmp)
            * cmp_blk
        )
        completed_cmp = cmp_end_tok <= tile_first_tok
        return torch.where(completed_cmp, rem_cmp, torch.zeros_like(rem_cmp))

    def forward_prefill(
        self,
        hidden_states_q: torch.Tensor,
        hidden_states_k: torch.Tensor,
        q_tilde_bhsd: torch.Tensor,
        k_tilde_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        gate_bhsd: torch.Tensor,
        *,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        enable_cmp: bool | None = None,
        bg_version: BGVersion | None = None,
        bg_budget_ratio: float | None = None,
        summary_kv_mode: SummaryKVMode | None = None,
        q_tile_size: int | None = None,
        backend: HNSARv3PrefillBackend | None = None,
        kv_session: HNSARv3KVSession | None = None,
        q_offset: int | None = None,
        session_already_updated: bool = False,
    ) -> HNSARv3ForwardResult:
        """Execute Phase-3 Exact-`Q` Tile-Max `P=16` Prefill + Optional Adaptive `cmp` / `bg_v2` Merge."""
        bsz, h_q, q_len, _ = q_tilde_bhsd.shape
        _, h_kv, k_len, _ = k_tilde_bhsd.shape
        device = q_tilde_bhsd.device
        q_off = (k_len - q_len) if q_offset is None else int(q_offset)
        if q_off < 0 or q_off + q_len != k_len:
            raise ValueError(
                f"Invalid prefill geometry: q_len={q_len}, k_len={k_len}, q_offset={q_off}"
            )

        b_cap = (
            self.config.budget_cap
            if (budget_cap is None and budget_ratio is None)
            else budget_cap
        )
        b_rat = self.config.budget_ratio if budget_ratio is None else budget_ratio
        cmp_on = self.config.enable_cmp if enable_cmp is None else bool(enable_cmp)
        eff_bg_ver = normalize_bg_version(
            self.config.bg_version if bg_version is None else bg_version
        )
        eff_bg_rat = float(
            self.config.bg_budget_ratio if bg_budget_ratio is None else bg_budget_ratio
        )
        is_bg_v2 = eff_bg_ver == "v2"
        if cmp_on and (not is_bg_v2) and (self.cmp_branch is None or self.fusion is None):
            raise RuntimeError("enable_cmp=True with bg_version='v1' requires include_cmp_modules=True.")
        s_mode = (
            self.config.summary_kv_mode
            if summary_kv_mode is None
            else normalize_summary_kv_mode(summary_kv_mode)
        )
        tile_sz = self.config.q_tile_size if q_tile_size is None else int(q_tile_size)
        active_backend: HNSARv3PrefillBackend = (
            self.config.prefill_backend if backend is None else backend
        )

        if kv_session is not None and not session_already_updated:
            kv_session.append(
                hidden_states_q.detach(),
                k_tilde_bhsd[:, :, q_off:k_len, :].detach(),
                v_bhsd[:, :, q_off:k_len, :].detach(),
                self,
            )

        plan = compute_hnsar_v3_budget_plan(
            seq_len=k_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            enable_cmp=cmp_on,
            bg_version=eff_bg_ver,
            bg_budget_ratio=eff_bg_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )

        # Fast exact causal FlashAttention/SDPA passthrough whenever B_eff >= k_len on inference chunks:
        if (
            not torch.is_grad_enabled()
            and plan.is_dense_passthrough
            and active_backend != "reference"
            and device.type == "cuda"
        ):
            u_bshd = compat_flash_attn_func(
                q_tilde_bhsd.transpose(1, 2).to(torch.bfloat16),
                k_tilde_bhsd.transpose(1, 2).to(torch.bfloat16),
                v_bhsd.transpose(1, 2).to(torch.bfloat16),
                causal=True,
                softmax_scale=self.config.sm_scale,
            )
            u_fast = u_bshd.transpose(1, 2).to(q_tilde_bhsd.dtype)
            qt0 = q_off // tile_sz
            qt1 = (q_off + q_len + tile_sz - 1) // tile_sz
            n_t = max(1, qt1 - qt0)
            n_p = (k_len + 15) // 16
            slc_tok_fast = torch.full((bsz, h_kv), k_len, dtype=torch.int32, device=device)
            cmp_zero = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
            return HNSARv3ForwardResult(
                u_fused=u_fast,
                u_slc=u_fast,
                u_cmp=torch.zeros_like(u_fast),
                lse_slc=torch.zeros((bsz, h_q, q_len), dtype=torch.float32, device=device),
                lse_cmp=torch.full((bsz, h_q, q_len), float("-inf"), dtype=torch.float32, device=device),
                lambda_cmp=torch.zeros((bsz, h_q, q_len), dtype=torch.float32, device=device),
                lambda_slc=torch.ones((bsz, h_q, q_len), dtype=torch.float32, device=device),
                n_rem=torch.zeros((bsz, h_kv, n_t, 0), dtype=torch.int32, device=device),
                budget_plan=plan,
                selected_pages_mask=torch.ones((bsz, h_kv, n_t, n_p), dtype=torch.bool, device=device),
                slc_active_tokens_per_kv=slc_tok_fast,
                cmp_active_blocks_per_kv=cmp_zero,
                total_active_tokens_per_kv=slc_tok_fast,
            )

        # 1. Build 4-token linear-mean + k_norm sub-block keys & score prefill tiles:
        can_reuse_session = (
            not torch.is_grad_enabled()
            and kv_session is not None
            and kv_session.seq_len == k_len
            and kv_session.batch_size == bsz
        )
        use_fused_quant_prefill_score = (
            can_reuse_session
            and kv_session is not None
            and active_backend in ("triton", "auto")
            and triton is not None
            and device.type == "cuda"
            and self.config.indexer_head_dim == 128
            and (tile_sz % 16 == 0)
            and self.config.num_indexer_q_heads_per_kv in (2, 4)
            and kv_session.tail_sub4_len == 0
        )
        if use_fused_quant_prefill_score:
            assert kv_session is not None
            from ..serving.triton_nope_decode import run_triton_score_prefill_tiles_p16_quant

            h_q_3d = hidden_states_q.unsqueeze(0) if hidden_states_q.ndim == 2 else hidden_states_q
            q_idx_5d, hw_4d = self.indexer.project_queries(h_q_3d)
            tile_page_scores, qt_start = run_triton_score_prefill_tiles_p16_quant(
                q_idx_bgrtd=q_idx_5d,
                idx_k_sub4=kv_session.idx_k_sub4_cache,
                head_w_bgrt=hw_4d,
                seq_len=k_len,
                q_offset=q_off,
                q_tile_size=tile_sz,
                req_blocks=None,
            )
        else:
            if can_reuse_session:
                assert kv_session is not None
                k_sub4 = kv_session.active_subblock4_keys(self)
            else:
                k_sub4 = self.indexer.build_subblock4_keys(
                    hidden_states_k,
                    summary_kv_mode=s_mode,
                    ste=torch.is_grad_enabled(),
                )

            # 2. Exact single-token query scoring + tile-max `P=16` coalescing (ZERO AvgPool64(Q)!):
            tile_page_scores, qt_start = self.indexer.score_prefill_tiles_p16(
                hidden_states_q=hidden_states_q,
                k_sub4_bgud=k_sub4,
                seq_len=k_len,
                q_offset=q_off,
                q_tile_size=tile_sz,
                q_token_chunk=self.config.indexer_q_token_chunk,
            )
        use_mask_free_triton_prefill = (
            not torch.is_grad_enabled()
            and not plan.is_dense_passthrough
            and active_backend in ("triton", "auto")
            and triton is not None
            and device.type == "cuda"
            and self.config.head_dim == 128
            and self.config.gqa_group_size == 16
        )
        need_bg_v2_max = bool(
            cmp_on
            and is_bg_v2
            and eff_bg_rat > 0.0
            and (not plan.is_dense_passthrough)
            and plan.cmp_total_blocks > 0
        )
        max_slc: torch.Tensor | None = (
            torch.empty((bsz, h_q, q_len), dtype=torch.float32, device=device)
            if need_bg_v2_max
            else None
        )
        if use_mask_free_triton_prefill:
            need_n_rem = bool(cmp_on and plan.cmp_total_blocks > 0)
            sel_p, sel_cnt, n_rem_direct = run_triton_build_prefill_sorted_sel_pages(
                tile_page_scores=tile_page_scores,
                seq_len=k_len,
                q_offset=q_off,
                q_len=q_len,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                config=self.config,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                enable_cmp=cmp_on,
                bg_version=eff_bg_ver,
                bg_budget_ratio=eff_bg_rat,
                compute_n_rem=need_n_rem,
            )
            u_slc, lse_slc = _run_triton_p16_block_sparse_prefill_from_sel_pages(
                q_tilde_bhsd=q_tilde_bhsd,
                k_tilde_bhsd=k_tilde_bhsd,
                v_bhsd=v_bhsd,
                sel_p_bgrm=sel_p,
                sel_cnt_bgr=sel_cnt,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_off,
                sm_scale=self.config.sm_scale,
                max_out=max_slc,
            )
            num_tiles_f = int(tile_page_scores.shape[2])
            num_pages = int(tile_page_scores.shape[-1])
            qt_last = qt_start + num_tiles_f - 1
            t_first_last = max(q_off, qt_last * tile_sz)
            t_last_p = (k_len - 1) // 16
            tail_p_eff = max(1, plan.tail_pages16)
            t_tail_start_last = min(t_first_last // 16, max(0, t_last_p + 1 - tail_p_eff))
            sink_p_eff = min(num_pages, plan.sink_pages16)
            anc_p_last = sink_p_eff + max(0, num_pages - max(sink_p_eff, t_tail_start_last))
            avail_cand_last = max(0, t_tail_start_last - sink_p_eff)
            k_take_last = min(avail_cand_last, plan.slc_dyn_pages16)
            sel_pages_last = anc_p_last + k_take_last
            slc_act_est = min(k_len, max(0, sel_pages_last * 16 - (num_pages * 16 - k_len)))
            slc_tok_last = torch.full((bsz, h_kv), slc_act_est, dtype=torch.int32, device=device)
            tile_page_mask = torch.empty((0,), dtype=torch.bool, device=device)
        else:
            n_rem_direct = None
            tile_page_mask = build_prefill_tile_page16_mask(
                tile_page_scores=tile_page_scores,
                seq_len=k_len,
                q_offset=q_off,
                q_len=q_len,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                config=self.config,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                enable_cmp=cmp_on,
                bg_version=eff_bg_ver,
                bg_budget_ratio=eff_bg_rat,
            )

            # 3. Execute causal tile-coalesced P=16 block-sparse `slc` attention:
            max_sel_bound = (
                None
                if plan.is_dense_passthrough
                else min(
                    int(tile_page_mask.shape[-1]),
                    max(plan.total_slc_pages16, (plan.effective_budget + 15) // 16)
                    + ((tile_sz + 15) // 16)
                    + 2,
                )
            )
            u_slc, lse_slc = self._execute_prefill_slc_p16(
                q_tilde_bhsd=q_tilde_bhsd,
                k_tilde_bhsd=k_tilde_bhsd,
                v_bhsd=v_bhsd,
                tile_page_mask_2kv=tile_page_mask,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_off,
                backend=active_backend,
                max_sel_pages=max_sel_bound,
                max_out=max_slc,
            )

            num_pages = int(tile_page_mask.shape[-1])
            p_valid_tok = torch.clamp(
                k_len - torch.arange(num_pages, device=device, dtype=torch.int32) * 16,
                min=0,
                max=16,
            )
            slc_tok_last = (
                tile_page_mask[:, :, -1, :].to(torch.int32) * p_valid_tok.view(1, 1, -1)
            ).sum(dim=-1)

        # 4. Branch Fusion: Pure `slc` when `enable_cmp=False`, `bg_budget_ratio==0`, OR dense passthrough!
        if (
            (not cmp_on)
            or (is_bg_v2 and eff_bg_rat <= 0.0)
            or plan.is_dense_passthrough
            or plan.cmp_total_blocks <= 0
        ):
            n_rem_zero = torch.zeros(
                (bsz, h_kv, int(tile_page_scores.shape[2]), 0),
                dtype=torch.int32,
                device=device,
            )
            cmp_zero = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
            return HNSARv3ForwardResult(
                u_fused=u_slc,
                u_slc=u_slc,
                u_cmp=torch.zeros_like(u_slc),
                lse_slc=lse_slc,
                lse_cmp=torch.full_like(lse_slc, float("-inf")),
                lambda_cmp=torch.zeros_like(lse_slc),
                lambda_slc=torch.ones_like(lse_slc),
                n_rem=n_rem_zero,
                budget_plan=plan,
                selected_pages_mask=tile_page_mask,
                slc_active_tokens_per_kv=slc_tok_last,
                cmp_active_blocks_per_kv=cmp_zero,
                total_active_tokens_per_kv=slc_tok_last,
            )

        # 5a. [Experimental] Additive-Percentage Entropy-Gated Background Summary v2 (zero MLPs):
        if is_bg_v2:
            self.sync_bg_v2_config()
            if (
                can_reuse_session
                and kv_session is not None
                and kv_session.enable_cmp
                and kv_session.bg_version == "v2"
            ):
                base_v2 = kv_session.active_bg_v2_summaries()
            else:
                base_v2 = build_block64_mean_and_energy(
                    k_tilde_bhsd,
                    v_bhsd,
                    base_block_size=self.config.base_cmp_block_size,
                    out_dtype=torch.float32,
                    use_triton=(active_backend != "reference"),
                )
                if s_mode != "bfloat16":
                    base_v2 = BlockSummaryV2Cache(
                        k_bar=quantize_dequantize_summary(
                            base_v2.k_bar, mode=s_mode, ste=torch.is_grad_enabled()
                        ),
                        v_bar=quantize_dequantize_summary(
                            base_v2.v_bar, mode=s_mode, ste=torch.is_grad_enabled()
                        ),
                        e_k=base_v2.e_k,
                        valid_counts=base_v2.valid_counts,
                        block_size=base_v2.block_size,
                    )
            pooled_v2 = pool_dyadic_pyramid_with_energy(
                base_v2, dyadic_level_m=plan.dyadic_level_m, out_dtype=torch.float32
            )
            if n_rem_direct is not None:
                n_rem_tile = n_rem_direct
            else:
                n_rem_tile = self._compute_prefill_n_rem_from_tile_p16_mask(
                    tile_page_mask_2kv=tile_page_mask,
                    seq_len=k_len,
                    q_tile_size=tile_sz,
                    qt_start=qt_start,
                    q_offset=q_off,
                    q_len=q_len,
                    dyadic_level_m=plan.dyadic_level_m,
                    base_cmp_block_size=self.config.base_cmp_block_size,
                )
            exact_tok_cap = max(16, plan.anchor_tokens + plan.slc_dyn_tokens)
            v2_backend: Literal["auto", "triton", "reference"] = (
                "reference" if (active_backend == "reference" or torch.is_grad_enabled()) else "auto"
            )
            v2_res = self.bg_v2.forward_prefill(
                q_tilde_bhsd=q_tilde_bhsd,
                u_slc_bhsd=u_slc,
                lse_slc_bhs=lse_slc,
                max_logit_slc_bhs=max_slc,
                k_bg_bgnd=pooled_v2.k_bar,
                v_bg_bgnd=pooled_v2.v_bar,
                e_k_bg_bgn=pooled_v2.e_k,
                n_rem_tile_bgmn=n_rem_tile,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_off,
                exact_budget_tokens=exact_tok_cap,
                bg_budget_ratio=eff_bg_rat,
                q_token_chunk=self.config.cmp_q_token_chunk,
                out_dtype=q_tilde_bhsd.dtype,
                backend=v2_backend,
            )
            cmp_active_last = (n_rem_tile[:, :, -1, :] > 0).sum(dim=-1, dtype=torch.int32)
            return HNSARv3ForwardResult(
                u_fused=v2_res.u_fused,
                u_slc=u_slc,
                u_cmp=v2_res.u_bg,
                lse_slc=lse_slc,
                lse_cmp=v2_res.lse_bg,
                lambda_cmp=v2_res.lambda_bg,
                lambda_slc=v2_res.lambda_slc,
                n_rem=n_rem_tile,
                budget_plan=plan,
                selected_pages_mask=tile_page_mask,
                slc_active_tokens_per_kv=slc_tok_last,
                cmp_active_blocks_per_kv=cmp_active_last,
                total_active_tokens_per_kv=slc_tok_last + cmp_active_last,
            )

        # 5b. Legacy v1 Adaptive `cmp` branch (with quantized summary cache parity & dyadic 2^m pyramid):
        assert self.cmp_branch is not None and self.fusion is not None
        if can_reuse_session and kv_session is not None and kv_session.enable_cmp:
            k_cmp64, v_cmp64, valid_counts64 = kv_session.active_cmp64_summaries(self)
        else:
            k_cmp64, v_cmp64, valid_counts64 = self.cmp_branch.compress_base_blocks64(
                k_tilde_bhsd, v_bhsd
            )
            if s_mode != "bfloat16":
                k_cmp64 = quantize_dequantize_summary(
                    k_cmp64, mode=s_mode, ste=torch.is_grad_enabled()
                )
                v_cmp64 = quantize_dequantize_summary(
                    v_cmp64, mode=s_mode, ste=torch.is_grad_enabled()
                )

        k_cmp, v_cmp = self.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        if n_rem_direct is not None:
            n_rem_tile = n_rem_direct
        else:
            n_rem_tile = self._compute_prefill_n_rem_from_tile_p16_mask(
                tile_page_mask_2kv=tile_page_mask,
                seq_len=k_len,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_off,
                q_len=q_len,
                dyadic_level_m=plan.dyadic_level_m,
                base_cmp_block_size=self.config.base_cmp_block_size,
            )
        slc_cap_prefill = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        use_triton_cmp = (
            active_backend in ("triton", "auto")
            and triton is not None
            and device.type == "cuda"
            and not torch.is_grad_enabled()
            and self.config.head_dim == 128
            and self.config.gqa_group_size == 16
            and self.fusion.fusion_mode == "online_lse"
        )
        cmp_active_last = (n_rem_tile[:, :, -1, :] > 0).sum(dim=-1, dtype=torch.int32)
        total_active_last = slc_tok_last + cmp_active_last
        if use_triton_cmp:
            u_fused, lse_cmp, lam_cmp, lam_slc = _run_triton_v3_prefill_cmp_fuse(
                q_tilde_bhsd=q_tilde_bhsd,
                gate_bhsd=gate_bhsd,
                u_slc_bhsd=u_slc,
                lse_slc_bhs=lse_slc,
                k_cmp_bgnd=k_cmp,
                v_cmp_bgnd=v_cmp,
                n_rem_tile_bgmn=n_rem_tile,
                fusion=self.fusion,
                q_tile_size=tile_sz,
                qt_start=qt_start,
                q_offset=q_off,
                slc_budget_tokens=slc_cap_prefill,
            )
            return HNSARv3ForwardResult(
                u_fused=u_fused,
                u_slc=u_slc,
                u_cmp=torch.empty((0,), dtype=u_fused.dtype, device=device),
                lse_slc=lse_slc,
                lse_cmp=lse_cmp,
                lambda_cmp=lam_cmp,
                lambda_slc=lam_slc,
                n_rem=n_rem_tile,
                budget_plan=plan,
                selected_pages_mask=tile_page_mask,
                slc_active_tokens_per_kv=slc_tok_last,
                cmp_active_blocks_per_kv=cmp_active_last,
                total_active_tokens_per_kv=total_active_last,
            )

        fusion_res = self.fusion.forward_prefill(
            q_tilde_bhsd=q_tilde_bhsd,
            gate_bhsd=gate_bhsd,
            u_slc_bhsd=u_slc,
            lse_slc_bhs=lse_slc,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_per_qblk_bgmn=n_rem_tile,
            base_block_size=tile_sz,
            q_token_chunk=self.config.cmp_q_token_chunk,
            router_ste_per_qblk_bhm=None,
            out_dtype=q_tilde_bhsd.dtype,
            q_offset=q_off,
            qb_start=qt_start,
            slc_budget_tokens=slc_cap_prefill,
        )
        return HNSARv3ForwardResult(
            u_fused=fusion_res.u_fused,
            u_slc=u_slc,
            u_cmp=fusion_res.u_cmp,
            lse_slc=lse_slc,
            lse_cmp=fusion_res.lse_cmp,
            lambda_cmp=fusion_res.lambda_cmp,
            lambda_slc=fusion_res.lambda_slc,
            n_rem=n_rem_tile,
            budget_plan=plan,
            selected_pages_mask=tile_page_mask,
            slc_active_tokens_per_kv=slc_tok_last,
            cmp_active_blocks_per_kv=cmp_active_last,
            total_active_tokens_per_kv=total_active_last,
        )

    @torch.no_grad()
    def forward_decode_paged(
        self,
        hidden_states_q: torch.Tensor,
        q_tilde_bhd: torch.Tensor,
        gate_bhd: torch.Tensor,
        kv_session: HNSARv3KVSession,
        *,
        k_new_bhsd: torch.Tensor | None = None,
        v_new_bhsd: torch.Tensor | None = None,
        k_full_bhsd: torch.Tensor | None = None,
        v_full_bhsd: torch.Tensor | None = None,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        enable_cmp: bool | None = None,
        bg_version: BGVersion | None = None,
        bg_budget_ratio: float | None = None,
    ) -> HNSARv3ForwardResult:
        """Exact single-token (`B_Q = 1`) paged decode using quantized 4-token sub-block indexer keys."""
        if k_new_bhsd is not None and v_new_bhsd is not None:
            h_in = hidden_states_q.unsqueeze(1) if hidden_states_q.ndim == 2 else hidden_states_q
            kv_session.append(h_in, k_new_bhsd, v_new_bhsd, self)

        if q_tilde_bhd.ndim == 4:
            q_tilde_bhd = (
                q_tilde_bhd.squeeze(2) if q_tilde_bhd.shape[2] == 1 else q_tilde_bhd.squeeze(1)
            )
        if gate_bhd.ndim == 4:
            gate_bhd = gate_bhd.squeeze(2) if gate_bhd.shape[2] == 1 else gate_bhd.squeeze(1)

        seq_len = kv_session.seq_len
        if seq_len <= 0:
            raise RuntimeError("kv_session is empty; append tokens before forward_decode_paged.")

        bsz = kv_session.batch_size
        h_kv = self.config.num_kv_heads
        grp = self.config.gqa_group_size
        device = q_tilde_bhd.device

        b_cap = (
            self.config.budget_cap
            if (budget_cap is None and budget_ratio is None)
            else budget_cap
        )
        b_rat = self.config.budget_ratio if budget_ratio is None else budget_ratio
        cmp_on = self.config.enable_cmp if enable_cmp is None else bool(enable_cmp)
        eff_bg_ver = normalize_bg_version(
            self.config.bg_version if bg_version is None else bg_version
        )
        eff_bg_rat = float(
            self.config.bg_budget_ratio if bg_budget_ratio is None else bg_budget_ratio
        )
        is_bg_v2 = eff_bg_ver == "v2"
        if cmp_on:
            if is_bg_v2:
                if eff_bg_rat > 0.0 and not kv_session.enable_cmp:
                    raise RuntimeError(
                        "enable_cmp=True (bg_version='v2') decode requires kv_session.enable_cmp=True."
                    )
            elif not kv_session.enable_cmp or self.cmp_branch is None or self.fusion is None:
                raise RuntimeError(
                    "enable_cmp=True (bg_version='v1') decode requires kv_session.enable_cmp=True and include_cmp_modules=True."
                )

        plan = compute_hnsar_v3_budget_plan(
            seq_len=seq_len,
            budget_cap=b_cap,
            budget_ratio=b_rat,
            enable_cmp=cmp_on,
            bg_version=eff_bg_ver,
            bg_budget_ratio=eff_bg_rat,
            fractional_min_budget=self.config.fractional_min_budget,
            fractional_hard_cap=self.config.fractional_hard_cap,
        )

        # Fast fused in-register 4-bit/FP8/BF16 Triton streaming decode path (zero FP32 cache dequant!):
        use_fused_triton_decode = (
            (not plan.is_dense_passthrough)
            and k_full_bhsd is not None
            and v_full_bhsd is not None
            and triton is not None
            and device.type == "cuda"
            and self.config.prefill_backend in ("triton", "auto")
            and self.config.head_dim == 128
            and self.config.indexer_head_dim == 128
            and h_kv == 2
            and grp == 16
        )
        if use_fused_triton_decode:
            assert k_full_bhsd is not None and v_full_bhsd is not None
            from ..serving.triton_nope_decode import run_triton_cudagraph_sparse_decode_v3

            if is_bg_v2 and cmp_on:
                self.sync_bg_v2_config()

            h_q_3d = hidden_states_q.unsqueeze(1) if hidden_states_q.ndim == 2 else hidden_states_q
            q_idx_5d, hw_4d = self.indexer.project_queries(h_q_3d)
            q_idx_4d = q_idx_5d.squeeze(3).contiguous()  # [B, H_k, H_r, 128]
            hw_3d = hw_4d.squeeze(3).contiguous() if hw_4d is not None else None

            seq_lens_gpu = torch.full((bsz,), seq_len, dtype=torch.int32, device=device)
            u_fused = torch.empty_like(q_tilde_bhd)
            lse_slc = torch.empty((bsz, self.config.num_qo_heads), dtype=torch.float32, device=device)
            cmp_pack = self._get_cmp_pack(device) if (cmp_on and not is_bg_v2) else None
            eff_cmp_decode = bool(cmp_on and ((not is_bg_v2) or eff_bg_rat > 0.0))
            run_triton_cudagraph_sparse_decode_v3(
                query=q_tilde_bhd,
                gate_sig=gate_bhd,
                q_idx=q_idx_4d,
                k_idx_raw=None,
                head_w=hw_3d,
                k_pages=k_full_bhsd,
                v_pages=v_full_bhsd,
                seq_lens=seq_lens_gpu,
                block_table=None,
                slot_mapping=None,
                output=u_fused,
                idx_partial_sum=None,
                idx_k_sub4=kv_session.idx_k_sub4_cache,
                k_norm_weight=None,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                frac_min_budget=self.config.fractional_min_budget,
                frac_hard_cap=self.config.fractional_hard_cap,
                enable_cmp=eff_cmp_decode,
                bg_version=eff_bg_ver,
                bg_budget_ratio=eff_bg_rat,
                blk64_ek=kv_session.e_k64_cache if (eff_cmp_decode and is_bg_v2) else None,
                bg_v2_config=self.bg_v2.config if (eff_cmp_decode and is_bg_v2) else None,
                blk64_k_cmp=kv_session.k_cmp64_cache if eff_cmp_decode else None,
                blk64_v_cmp=kv_session.v_cmp64_cache if eff_cmp_decode else None,
                blk64_tag=None,
                cmp_pack=cmp_pack,
                is_paged=False,
                output_lse=lse_slc,
            )
            pad_tail = (16 - (seq_len % 16)) % 16 if plan.tail_pages16 > 0 else 0
            slc_est = min(seq_len, plan.total_slc_pages16 * 16 - pad_tail)
            cmp_est = plan.cmp_total_blocks if eff_cmp_decode else 0
            slc_tok_t = torch.full((bsz, h_kv), slc_est, dtype=torch.int32, device=device)
            cmp_blk_t = torch.full((bsz, h_kv), cmp_est, dtype=torch.int32, device=device)
            return HNSARv3ForwardResult(
                u_fused=u_fused,
                u_slc=u_fused if not eff_cmp_decode else torch.empty((0,), dtype=u_fused.dtype, device=device),
                u_cmp=torch.empty((0,), dtype=u_fused.dtype, device=device),
                lse_slc=lse_slc,
                lse_cmp=torch.full_like(lse_slc, float("-inf")),
                lambda_cmp=torch.zeros_like(lse_slc),
                lambda_slc=torch.ones_like(lse_slc),
                n_rem=torch.zeros((bsz, h_kv, 0), dtype=torch.int32, device=device),
                budget_plan=plan,
                selected_pages_mask=torch.empty((0,), dtype=torch.bool, device=device),
                slc_active_tokens_per_kv=slc_tok_t,
                cmp_active_blocks_per_kv=cmp_blk_t,
                total_active_tokens_per_kv=slc_tok_t + cmp_blk_t,
            )

        num_pages = (seq_len + 15) // 16
        num_full_pages = seq_len // 16

        if plan.is_dense_passthrough:
            sel_pages = (
                torch.arange(num_pages, device=device, dtype=torch.long)
                .view(1, 1, num_pages)
                .expand(bsz, h_kv, num_pages)
            )
            sel_mask = torch.ones((bsz, h_kv, num_pages), dtype=torch.bool, device=device)
        else:
            sink_p = min(num_pages, plan.sink_pages16)
            tail_p = min(max(0, num_pages - sink_p), plan.tail_pages16)
            tail_start = num_pages - tail_p
            anc_parts: list[torch.Tensor] = []
            if sink_p > 0:
                anc_parts.append(torch.arange(sink_p, device=device, dtype=torch.long))
            if tail_start < num_pages:
                anc_parts.append(
                    torch.arange(tail_start, num_pages, device=device, dtype=torch.long)
                )
            anc_1d = torch.cat(anc_parts, dim=0) if len(anc_parts) > 1 else anc_parts[0]
            anc_bg = anc_1d.view(1, 1, -1).expand(bsz, h_kv, -1)

            # Strictly completed past pages strictly before current query token t_global = seq_len - 1:
            t_glob = seq_len - 1
            max_completed_p = t_glob // 16
            mid_end = min(tail_start, num_full_pages, max_completed_p)
            avail_mid = max(0, mid_end - sink_p)
            k_take = min(avail_mid, plan.slc_dyn_pages16)

            if k_take > 0:
                k_sub4 = kv_session.active_subblock4_keys(self)
                page_scores, _ = self.indexer.score_decode_pages16(
                    hidden_states_q=hidden_states_q,
                    k_sub4_bgud=k_sub4,
                    num_pages16=num_pages,
                )
                mid_scores = page_scores[:, :, sink_p:mid_end]
                dyn_bg = torch.topk(mid_scores, k=k_take, dim=-1).indices + sink_p
                sel_pages = torch.cat([anc_bg, dyn_bg], dim=-1)
            else:
                sel_pages = anc_bg

            sel_mask = torch.zeros((bsz, h_kv, num_pages), dtype=torch.bool, device=device)
            sel_mask.scatter_(-1, sel_pages, True)

        need_bg_v2_max_dec = bool(
            cmp_on
            and is_bg_v2
            and eff_bg_rat > 0.0
            and (not plan.is_dense_passthrough)
            and plan.cmp_total_blocks > 0
        )
        max_slc_dec: torch.Tensor | None = (
            torch.empty((bsz, self.config.num_qo_heads), dtype=torch.float32, device=device)
            if need_bg_v2_max_dec
            else None
        )

        # Attend strictly over selected P=16 pages (handling partial final page cleanly):
        if plan.is_dense_passthrough and k_full_bhsd is not None and v_full_bhsd is not None:
            if device.type == "cuda" and self.config.prefill_backend != "reference":
                u_bshd = compat_flash_attn_func(
                    q_tilde_bhd.unsqueeze(1).to(torch.bfloat16),
                    k_full_bhsd.transpose(1, 2).to(torch.bfloat16),
                    v_full_bhsd.transpose(1, 2).to(torch.bfloat16),
                    causal=False,
                    softmax_scale=self.config.sm_scale,
                )
                u_slc = u_bshd.squeeze(1).to(q_tilde_bhd.dtype)
                lse_slc = torch.zeros((bsz, self.config.num_qo_heads), dtype=torch.float32, device=device)
            else:
                q_grp = q_tilde_bhd.float().view(bsz, h_kv, grp, self.config.head_dim)
                logits = (
                    torch.einsum("bghd,bgkd->bghk", q_grp, k_full_bhsd.float())
                    * self.config.sm_scale
                )
                lse_grp = torch.logsumexp(logits, dim=-1)
                probs = torch.exp(logits - lse_grp.unsqueeze(-1))
                u_slc = (
                    torch.einsum("bghk,bgkd->bghd", probs, v_full_bhsd.float())
                    .reshape(bsz, self.config.num_qo_heads, self.config.head_dim)
                    .to(q_tilde_bhd.dtype)
                )
                lse_slc = lse_grp.reshape(bsz, self.config.num_qo_heads)
        elif (
            k_full_bhsd is not None
            and v_full_bhsd is not None
            and triton is not None
            and device.type == "cuda"
            and self.config.prefill_backend in ("triton", "auto")
            and self.config.head_dim == 128
            and grp == 16
        ):
            u_slc, lse_slc = _run_triton_p16_sparse_decode(
                q_tilde_bhd=q_tilde_bhd,
                k_full_bhsd=k_full_bhsd,
                v_full_bhsd=v_full_bhsd,
                sel_pages_bgk=sel_pages,
                seq_len=seq_len,
                sm_scale=self.config.sm_scale,
                max_out=max_slc_dec,
            )
        else:
            k_sel, v_sel = kv_session.gather_selected_pages_kv(
                sel_pages,
                k_full_bhsd=k_full_bhsd,
                v_full_bhsd=v_full_bhsd,
            )  # [B, H_k, K*16, D]
            k_cnt = int(sel_pages.shape[-1])
            rem = seq_len % 16
            invalid_tok: torch.Tensor | None = None
            if rem != 0:
                last_p = seq_len // 16
                intra16 = torch.arange(16, device=device, dtype=torch.long).view(1, 1, 1, 16)
                invalid_tok = (
                    (sel_pages.unsqueeze(-1) == last_p) & (intra16 >= rem)
                ).reshape(bsz, h_kv, k_cnt * 16)
                k_sel = k_sel.masked_fill(invalid_tok.unsqueeze(-1), 0.0)
                v_sel = v_sel.masked_fill(invalid_tok.unsqueeze(-1), 0.0)

            q_grp = q_tilde_bhd.float().view(bsz, h_kv, grp, self.config.head_dim)
            logits = (
                torch.einsum("bghd,bgkd->bghk", q_grp, k_sel.float()) * self.config.sm_scale
            )
            if invalid_tok is not None:
                logits = logits.masked_fill(invalid_tok.unsqueeze(2), float("-inf"))
            lse_grp = torch.logsumexp(logits, dim=-1)  # [B, H_k, grp]
            if max_slc_dec is not None:
                max_slc_dec.copy_(logits.amax(dim=-1).reshape(bsz, self.config.num_qo_heads))
            probs = torch.exp(logits - lse_grp.unsqueeze(-1))
            u_slc = (
                torch.einsum("bghk,bgkd->bghd", probs, v_sel.float())
                .reshape(bsz, self.config.num_qo_heads, self.config.head_dim)
                .to(q_tilde_bhd.dtype)
            )
            lse_slc = lse_grp.reshape(bsz, self.config.num_qo_heads)

        p_valid_tok = torch.clamp(
            seq_len - torch.arange(num_pages, device=device, dtype=torch.int32) * 16,
            min=0,
            max=16,
        )
        slc_active_tok = (
            sel_mask.to(torch.int32) * p_valid_tok.view(1, 1, num_pages)
        ).sum(dim=-1)

        if (
            (not cmp_on)
            or (is_bg_v2 and eff_bg_rat <= 0.0)
            or plan.is_dense_passthrough
            or plan.cmp_total_blocks <= 0
        ):
            n_rem_zero = torch.zeros((bsz, h_kv, 0), dtype=torch.int32, device=device)
            cmp_zero = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
            return HNSARv3ForwardResult(
                u_fused=u_slc,
                u_slc=u_slc,
                u_cmp=torch.zeros_like(u_slc),
                lse_slc=lse_slc,
                lse_cmp=torch.full_like(lse_slc, float("-inf")),
                lambda_cmp=torch.zeros_like(lse_slc),
                lambda_slc=torch.ones_like(lse_slc),
                n_rem=n_rem_zero,
                budget_plan=plan,
                selected_pages_mask=sel_mask,
                slc_active_tokens_per_kv=slc_active_tok,
                cmp_active_blocks_per_kv=cmp_zero,
                total_active_tokens_per_kv=slc_active_tok,
            )

        if is_bg_v2:
            self.sync_bg_v2_config()
            base_v2 = kv_session.active_bg_v2_summaries()
            pooled_v2 = pool_dyadic_pyramid_with_energy(
                base_v2, dyadic_level_m=plan.dyadic_level_m, out_dtype=torch.float32
            )
            n_bg_blocks = int(pooled_v2.k_bar.shape[2])
            if n_bg_blocks == 0:
                n_rem_zero = torch.zeros((bsz, h_kv, 0), dtype=torch.int32, device=device)
                cmp_zero = torch.zeros((bsz, h_kv), dtype=torch.int32, device=device)
                return HNSARv3ForwardResult(
                    u_fused=u_slc,
                    u_slc=u_slc,
                    u_cmp=torch.zeros_like(u_slc),
                    lse_slc=lse_slc,
                    lse_cmp=torch.full_like(lse_slc, float("-inf")),
                    lambda_cmp=torch.zeros_like(lse_slc),
                    lambda_slc=torch.ones_like(lse_slc),
                    n_rem=n_rem_zero,
                    budget_plan=plan,
                    selected_pages_mask=sel_mask,
                    slc_active_tokens_per_kv=slc_active_tok,
                    cmp_active_blocks_per_kv=cmp_zero,
                    total_active_tokens_per_kv=slc_active_tok,
                )
            n_rem = compute_decode_n_rem_from_selected_pages(
                sel_pages16_bgk=sel_pages.to(torch.int32),
                seq_len=seq_len,
                bg_block_size=plan.cmp_block_size,
                page_size=16,
            )[:, :, :n_bg_blocks]
            exact_tok_cap = max(16, plan.anchor_tokens + plan.slc_dyn_tokens)
            v2_dec_backend: Literal["auto", "triton", "reference"] = (
                "reference" if self.config.prefill_backend == "reference" else "auto"
            )
            v2_res = self.bg_v2.forward_decode(
                q_tilde_bhd=q_tilde_bhd,
                u_slc_bhd=u_slc,
                lse_slc_bh=lse_slc,
                max_logit_slc_bh=max_slc_dec,
                k_bg_bgnd=pooled_v2.k_bar,
                v_bg_bgnd=pooled_v2.v_bar,
                e_k_bg_bgn=pooled_v2.e_k,
                n_rem_bgn=n_rem,
                exact_budget_tokens=exact_tok_cap,
                bg_budget_ratio=eff_bg_rat,
                out_dtype=q_tilde_bhd.dtype,
                backend=v2_dec_backend,
            )
            cmp_active = (n_rem > 0).sum(dim=-1, dtype=torch.int32)
            return HNSARv3ForwardResult(
                u_fused=v2_res.u_fused,
                u_slc=u_slc,
                u_cmp=v2_res.u_bg,
                lse_slc=lse_slc,
                lse_cmp=v2_res.lse_bg,
                lambda_cmp=v2_res.lambda_bg,
                lambda_slc=v2_res.lambda_slc,
                n_rem=n_rem,
                budget_plan=plan,
                selected_pages_mask=sel_mask,
                slc_active_tokens_per_kv=slc_active_tok,
                cmp_active_blocks_per_kv=cmp_active,
                total_active_tokens_per_kv=slc_active_tok + cmp_active,
            )

        assert self.cmp_branch is not None and self.fusion is not None
        k_cmp64, v_cmp64, valid_counts64 = kv_session.active_cmp64_summaries(self)
        k_cmp, v_cmp = self.cmp_branch.pool_dyadic_pyramid(
            k_cmp64,
            v_cmp64,
            dyadic_level_m=plan.dyadic_level_m,
            valid_counts64=valid_counts64,
        )
        n_cmp = int(k_cmp.shape[2])
        pages_per_cmp = plan.cmp_block_size // 16
        unselected_tok = (~sel_mask).to(torch.int32) * p_valid_tok.view(1, 1, num_pages)
        pad_p = n_cmp * pages_per_cmp - num_pages
        if pad_p > 0:
            unselected_tok = F.pad(unselected_tok, (0, pad_p), value=0)
        n_rem = (
            unselected_tok.view(bsz, h_kv, n_cmp, pages_per_cmp)
            .sum(dim=-1)
            .to(torch.int32)
        )
        slc_cap = float(max(1, plan.anchor_tokens + plan.slc_dyn_tokens))
        fusion_res = self.fusion.forward_decode(
            q_tilde_bhd=q_tilde_bhd,
            gate_bhd=gate_bhd,
            u_slc_bhd=u_slc,
            lse_slc_bh=lse_slc,
            k_cmp_bgnd=k_cmp,
            v_cmp_bgnd=v_cmp,
            n_rem_bgn=n_rem,
            out_dtype=q_tilde_bhd.dtype,
            slc_budget_tokens=slc_cap,
        )
        cmp_active = (n_rem > 0).sum(dim=-1, dtype=torch.int32)
        return HNSARv3ForwardResult(
            u_fused=fusion_res.u_fused,
            u_slc=u_slc,
            u_cmp=fusion_res.u_cmp,
            lse_slc=lse_slc,
            lse_cmp=fusion_res.lse_cmp,
            lambda_cmp=fusion_res.lambda_cmp,
            lambda_slc=fusion_res.lambda_slc,
            n_rem=n_rem,
            budget_plan=plan,
            selected_pages_mask=sel_mask,
            slc_active_tokens_per_kv=slc_active_tok,
            cmp_active_blocks_per_kv=cmp_active,
            total_active_tokens_per_kv=slc_active_tok + cmp_active,
        )


class HNSARv3GlobalAttention(nn.Module):
    """Drop-in Global NoPE ``self_attn`` wrapper for Phase-3 (`H-NSAR v3`).

    * Projects decoupled Pure-NoPE `4x4 -> P=16` indexer directly from post-`input_layernorm`
      `hidden_states` while leaving base `q_proj, k_proj, v_proj, gate_proj, o_proj` 100% frozen
      (or optionally composable with `GlobalNoPELoRA`!).
    * Enforces the Pure-NoPE invariant (`position_embeddings is None`).
    """

    def __init__(
        self,
        base_attn: nn.Module,
        layer_idx: int,
        config: HNSARv3Config | None = None,
        core: HNSARv3Core | None = None,
        freeze_base_attn: bool = True,
    ) -> None:
        super().__init__()
        if getattr(base_attn, "is_local_attention", False):
            raise ValueError(
                f"HNSARv3GlobalAttention targets only Global NoPE layers, got sliding layer {layer_idx}."
            )
        self.layer_idx = int(layer_idx)
        self.base_attn = base_attn
        if freeze_base_attn:
            for p in self.base_attn.parameters():
                p.requires_grad_(False)

        ref_param = next(self.base_attn.parameters(), None)
        dev = ref_param.device if ref_param is not None else None
        self.config = HNSARv3Config() if config is None else config
        self.hnsar_v3 = (
            HNSARv3Core(config=self.config, layer_idx=self.layer_idx, device=dev)
            if core is None
            else core
        )
        self._kv_session: HNSARv3KVSession | None = None
        self._active_session_token: int = -1
        self.last_result: HNSARv3ForwardResult | None = None

    def release_dynamic_cache_session(self) -> None:
        """Release any lazy ``HNSARv3KVSession`` attached to a HuggingFace ``DynamicCache``."""
        self._kv_session = None
        self._active_session_token = -1

    def snapshot_dynamic_cache_tail(self) -> dict[str, Any] | None:
        """Snapshot partial sub4/cmp64 tail state for exact O(1) shared-prefix rollback."""
        if self._kv_session is None:
            return None
        return self._kv_session.snapshot_tail_state()

    def _ensure_dynamic_session(
        self,
        batch_size: int,
        required_seq_len: int,
        device: torch.device,
        *,
        enable_cmp: bool,
        bg_version: BGVersion,
        summary_kv_mode: SummaryKVMode,
    ) -> HNSARv3KVSession:
        target_max = max(
            int(self.config.default_max_seq_len), int(required_seq_len) + 4096
        )
        target_max = ((target_max + 63) // 64) * 64
        if (
            self._kv_session is not None
            and self._kv_session.batch_size == batch_size
            and self._kv_session.device == device
            and self._kv_session.summary_kv_mode == summary_kv_mode
            and self._kv_session.enable_cmp == bool(enable_cmp)
            and self._kv_session.bg_version == bg_version
        ):
            if self._kv_session.max_seq_len < required_seq_len:
                self._kv_session.grow_to(target_max)
            return self._kv_session

        self._active_session_token = -1
        self._kv_session = HNSARv3KVSession(
            batch_size=batch_size,
            max_seq_len=target_max,
            kv_mode=self.config.kv_mode,
            summary_kv_mode=summary_kv_mode,
            enable_cmp=bool(enable_cmp),
            bg_version=bg_version,
            store_kv=False,  # DynamicCache owns contiguous K/V — zero duplicate KV HBM!
            num_qo_heads=self.config.num_qo_heads,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            indexer_head_dim=self.config.indexer_head_dim,
            subblock_size=self.config.subblock_size,
            base_cmp_block_size=self.config.base_cmp_block_size,
            device=device,
        )
        return self._kv_session

    @torch.no_grad()
    def _sync_dynamic_cache_to_session(
        self,
        past_key_values: Any,
        hidden_states: torch.Tensor,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
        k_full_bhsd: torch.Tensor,
        v_full_bhsd: torch.Tensor,
        *,
        enable_cmp: bool,
        bg_version: BGVersion,
        summary_kv_mode: SummaryKVMode,
    ) -> HNSARv3KVSession:
        bsz, _, k_len, _ = k_full_bhsd.shape
        seq_add = int(k_new_bhsd.shape[2])
        q_offset = k_len - seq_add
        session = self._ensure_dynamic_session(
            bsz,
            k_len,
            k_full_bhsd.device,
            enable_cmp=enable_cmp,
            bg_version=bg_version,
            summary_kv_mode=summary_kv_mode,
        )

        token_map = getattr(past_key_values, "_hnsar_v3_layer_tokens", None)
        if token_map is None:
            token_map = {}
            setattr(past_key_values, "_hnsar_v3_layer_tokens", token_map)

        cached_tok = token_map.get(self.layer_idx, None)
        if cached_tok is not None and cached_tok == self._active_session_token:
            cur_len = session.seq_len
            if cur_len == q_offset:
                session.append(
                    hidden_states.detach(),
                    k_new_bhsd.detach(),
                    v_new_bhsd.detach(),
                    self.hnsar_v3,
                )
                return session
            if 0 <= q_offset < cur_len:
                session.truncate_to(
                    target_len=q_offset,
                    k_prefix_bhsd=k_full_bhsd[:, :, :q_offset, :],
                    v_prefix_bhsd=v_full_bhsd[:, :, :q_offset, :],
                )
                session.append(
                    hidden_states.detach(),
                    k_new_bhsd.detach(),
                    v_new_bhsd.detach(),
                    self.hnsar_v3,
                )
                return session

        new_tok = _SharedHNSARKernelWorkspaces.mint_session_token()
        token_map[self.layer_idx] = new_tok
        self._active_session_token = new_tok
        session.reset()
        session.append(
            hidden_states.detach(),
            k_new_bhsd.detach(),
            v_new_bhsd.detach(),
            self.hnsar_v3,
        )
        return session

    def project_qkv_and_gate(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, HNSARv3ForwardResult | None]:
        if position_embeddings is not None:
            raise ValueError(
                f"Global NoPE layer {self.layer_idx} must receive position_embeddings=None."
            )
        del attention_mask
        if past_key_values is None:
            past_key_values = kwargs.get("cache", None)

        bsz, seq_len, _ = hidden_states.shape
        q_tilde, k_tilde, v, gate_bhsd, gate_flat = self.project_qkv_and_gate(hidden_states)

        b_cap = kwargs.get("budget_cap", None)
        b_rat = kwargs.get("budget_ratio", None)
        enable_cmp = kwargs.get("enable_cmp", None)
        bg_version = kwargs.get("bg_version", None)
        bg_budget_ratio = kwargs.get("bg_budget_ratio", None)
        summary_kv_mode = kwargs.get("summary_kv_mode", None)
        return_result = bool(kwargs.get("return_hnsar_result", False))

        # Branch A: HuggingFace `DynamicCache` (chunked prefill + greedy decode + shared-prefix rollback):
        if past_key_values is not None and hasattr(past_key_values, "update"):
            cache_kwargs = {"cache_position": kwargs.get("cache_position", None)}
            k_full, v_full = past_key_values.update(
                k_tilde, v, self.layer_idx, cache_kwargs
            )
            eff_cmp = self.config.enable_cmp if enable_cmp is None else bool(enable_cmp)
            eff_bg_ver = normalize_bg_version(
                self.config.bg_version if bg_version is None else bg_version
            )
            eff_sm = (
                self.config.summary_kv_mode
                if summary_kv_mode is None
                else normalize_summary_kv_mode(summary_kv_mode)
            )
            dyn_session = self._sync_dynamic_cache_to_session(
                past_key_values=past_key_values,
                hidden_states=hidden_states,
                k_new_bhsd=k_tilde,
                v_new_bhsd=v,
                k_full_bhsd=k_full,
                v_full_bhsd=v_full,
                enable_cmp=eff_cmp,
                bg_version=eff_bg_ver,
                summary_kv_mode=eff_sm,
            )
            k_len = int(k_full.shape[2])
            if seq_len == 1 and k_len > 1:
                res = self.hnsar_v3.forward_decode_paged(
                    hidden_states_q=hidden_states,
                    q_tilde_bhd=q_tilde.squeeze(2),
                    gate_bhd=gate_bhsd.squeeze(2),
                    kv_session=dyn_session,
                    k_full_bhsd=k_full,
                    v_full_bhsd=v_full,
                    budget_cap=b_cap,
                    budget_ratio=b_rat,
                    enable_cmp=eff_cmp,
                    bg_version=eff_bg_ver,
                    bg_budget_ratio=bg_budget_ratio,
                )
                u_flat = res.u_fused.reshape(bsz, 1, -1)
            else:
                res = self.hnsar_v3.forward_prefill(
                    hidden_states_q=hidden_states,
                    hidden_states_k=hidden_states,
                    q_tilde_bhsd=q_tilde,
                    k_tilde_bhsd=k_full,
                    v_bhsd=v_full,
                    gate_bhsd=gate_bhsd,
                    budget_cap=b_cap,
                    budget_ratio=b_rat,
                    enable_cmp=eff_cmp,
                    bg_version=eff_bg_ver,
                    bg_budget_ratio=bg_budget_ratio,
                    summary_kv_mode=eff_sm,
                    q_tile_size=kwargs.get("q_tile_size", None),
                    backend=kwargs.get("prefill_backend", None),
                    kv_session=dyn_session,
                    q_offset=k_len - seq_len,
                    session_already_updated=True,
                )
                u_flat = res.u_fused.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()

            self.last_result = res if (return_result or not torch.is_grad_enabled()) else None
            attn_out = self.base_attn.o_proj(u_flat * gate_flat)
            return attn_out, (res if return_result else None)

        session = kwargs.get("hnsar_v3_session", None)
        if session is None and isinstance(past_key_values, HNSARv3KVSession):
            session = past_key_values
        elif session is None and isinstance(past_key_values, Mapping):
            maybe = past_key_values.get(self.layer_idx, None)
            if isinstance(maybe, HNSARv3KVSession):
                session = maybe

        if session is not None and seq_len == 1 and session.seq_len > 0:
            res = self.hnsar_v3.forward_decode_paged(
                hidden_states_q=hidden_states,
                q_tilde_bhd=q_tilde.squeeze(2),
                gate_bhd=gate_bhsd.squeeze(2),
                kv_session=session,
                k_new_bhsd=k_tilde,
                v_new_bhsd=v,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                enable_cmp=enable_cmp,
                bg_version=bg_version,
                bg_budget_ratio=bg_budget_ratio,
            )
            u_flat = res.u_fused.reshape(bsz, 1, -1)
        else:
            res = self.hnsar_v3.forward_prefill(
                hidden_states_q=hidden_states,
                hidden_states_k=hidden_states,
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_tilde,
                v_bhsd=v,
                gate_bhsd=gate_bhsd,
                budget_cap=b_cap,
                budget_ratio=b_rat,
                enable_cmp=enable_cmp,
                bg_version=bg_version,
                bg_budget_ratio=bg_budget_ratio,
                summary_kv_mode=summary_kv_mode,
                q_tile_size=kwargs.get("q_tile_size", None),
                backend=kwargs.get("prefill_backend", None),
                kv_session=session,
            )
            u_flat = res.u_fused.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()

        self.last_result = res if (return_result or not torch.is_grad_enabled()) else None
        attn_out = self.base_attn.o_proj(u_flat * gate_flat)
        return attn_out, (res if return_result else None)


def build_13_layer_hnsar_v3_cores(
    config: HNSARv3Config | None = None,
    layer_indices: Sequence[int] = GLOBAL_NOPE_LAYER_INDICES,
    device: str | torch.device | None = None,
) -> nn.ModuleDict:
    """Instantiate ``HNSARv3Core`` across all Global NoPE layers."""
    cfg = HNSARv3Config() if config is None else config
    return nn.ModuleDict(
        {
            str(int(idx)): HNSARv3Core(config=cfg, layer_idx=int(idx), device=device)
            for idx in layer_indices
        }
    )


def save_hnsar_v3_checkpoint(
    cores: nn.ModuleDict,
    output_path: str | Path,
    *,
    storage_dtype: torch.dtype = torch.bfloat16,
    include_cmp: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save 13-layer Phase-3 (`H-NSAR v3`) indexer (+ optional `cmp`/`fusion`) as portable safetensors."""
    out_path = assert_not_inside_readonly_models(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_keys = sorted(cores.keys(), key=lambda x: int(x))
    first_core: HNSARv3Core = cores[sorted_keys[0]]  # type: ignore[assignment]
    cfg = first_core.config

    tensors: dict[str, torch.Tensor] = {}
    has_cmp_written = False
    use_fp8_store = storage_dtype == torch.float8_e4m3fn

    def _pack_proj(key: str, w: torch.Tensor) -> None:
        if use_fp8_store:
            q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(w.detach().cpu())
            tensors[key] = q_fp8.contiguous()
            tensors[f"{key}_scale"] = s_f32.contiguous()
        else:
            tensors[key] = w.detach().to(device="cpu", dtype=storage_dtype).contiguous()

    for k_str in sorted_keys:
        l_idx = int(k_str)
        core: HNSARv3Core = cores[k_str]  # type: ignore[assignment]
        idx_prefix = f"layers.{l_idx}.self_attn.indexer"
        _pack_proj(f"{idx_prefix}.attn_q_proj.weight", core.indexer.attn_q_proj.weight)
        _pack_proj(f"{idx_prefix}.attn_k_proj.weight", core.indexer.attn_k_proj.weight)
        # Keep tiny 128-element RMSNorm weights in FP32 for lossless precision:
        tensors[f"{idx_prefix}.q_norm.weight"] = (
            core.indexer.q_norm.weight.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )
        tensors[f"{idx_prefix}.k_norm.weight"] = (
            core.indexer.k_norm.weight.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )
        if core.indexer.head_proj is not None:
            tensors[f"{idx_prefix}.head_proj.weight"] = (
                core.indexer.head_proj.weight.detach()
                .to(device="cpu", dtype=torch.bfloat16 if use_fp8_store else storage_dtype)
                .contiguous()
            )

        if include_cmp and core.cmp_branch is not None and core.fusion is not None:
            has_cmp_written = True
            cmp_dt = torch.bfloat16 if use_fp8_store else storage_dtype
            for pname, p in core.cmp_branch.named_parameters():
                tensors[f"layers.{l_idx}.self_attn.cmp_branch.{pname}"] = (
                    p.detach().to(device="cpu", dtype=cmp_dt).contiguous()
                )
            for pname, p in core.fusion.named_parameters():
                tensors[f"layers.{l_idx}.self_attn.fusion.{pname}"] = (
                    p.detach().to(device="cpu", dtype=cmp_dt).contiguous()
                )

    num_params = sum(int(t.numel()) for t in tensors.values())
    header_meta: dict[str, str] = {
        "schema_version": HNSAR_V3_SCHEMA_VERSION,
        "format": "muse_sparse_hnsar_v3",
        "storage_dtype": str(storage_dtype).replace("torch.", ""),
        "hidden_size": str(cfg.hidden_size),
        "num_qo_heads": str(cfg.num_qo_heads),
        "num_kv_heads": str(cfg.num_kv_heads),
        "head_dim": str(cfg.head_dim),
        "num_indexer_q_heads_per_kv": str(cfg.num_indexer_q_heads_per_kv),
        "indexer_head_dim": str(cfg.indexer_head_dim),
        "subblock_size": str(cfg.subblock_size),
        "page_size": str(cfg.page_size),
        "q_tile_size": str(cfg.q_tile_size),
        "use_head_proj": "1" if cfg.use_head_proj else "0",
        "use_rope": "0",
        "enable_cmp": "1" if (cfg.enable_cmp and has_cmp_written) else "0",
        "has_cmp_weights": "1" if has_cmp_written else "0",
        "fusion_mode": str(cfg.fusion_mode),
        "summary_kv_mode": str(cfg.summary_kv_mode),
        "global_layer_indices": json.dumps([int(k) for k in sorted_keys]),
        "num_parameters": str(num_params),
    }
    if extra_metadata is not None:
        for mk, mv in extra_metadata.items():
            header_meta[str(mk)] = (
                mv if isinstance(mv, str) else json.dumps(mv, sort_keys=True)
            )

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_safetensors_file(tensors, str(tmp_path), metadata=header_meta)
    with open(tmp_path, "rb") as f_sync:
        os.fsync(f_sync.fileno())
    os.replace(tmp_path, out_path)

    sha = _compute_file_sha256(out_path)
    size_bytes = int(out_path.stat().st_size)
    return {
        "file": out_path.name,
        "sha256": sha,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "num_tensors": len(tensors),
        "num_parameters": num_params,
        "global_layer_indices": [int(k) for k in sorted_keys],
        "has_cmp_weights": has_cmp_written,
        "use_head_proj": bool(cfg.use_head_proj),
        "summary_kv_mode": cfg.summary_kv_mode,
        "storage_dtype": header_meta["storage_dtype"],
    }


def load_hnsar_v3_checkpoint(
    checkpoint_path: str | Path,
    *,
    config_overrides: Mapping[str, Any] | None = None,
    device: str | torch.device = "cpu",
    param_dtype: torch.dtype = torch.float32,
) -> tuple[nn.ModuleDict, dict[str, Any]]:
    """Load a Phase-3 (`H-NSAR v3`) safetensors checkpoint into ``nn.ModuleDict`` of ``HNSARv3Core``."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"H-NSAR v3 checkpoint not found: {path}")

    raw_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        if sf.metadata() is not None:
            meta = dict(sf.metadata())
        for k in sf.keys():
            canon_k = (
                k[len("model.language_model.") :]
                if k.startswith("model.language_model.")
                else (k[len("model.") :] if k.startswith("model.") else k)
            )
            raw_tensors[canon_k] = sf.get_tensor(k)

    layer_indices = tuple(
        int(x)
        for x in json.loads(
            meta.get("global_layer_indices", json.dumps(list(GLOBAL_NOPE_LAYER_INDICES)))
        )
    )
    has_cmp = meta.get("has_cmp_weights", "0") == "1" or any(
        ".cmp_branch." in k for k in raw_tensors
    )
    use_head_proj = meta.get("use_head_proj", "1") == "1" or any(
        k.endswith(".indexer.head_proj.weight") for k in raw_tensors
    )

    idx_h_dim = int(meta.get("indexer_head_dim", 128))
    default_sm = (
        "q4_0"
        if (idx_h_dim % 32 == 0 and int(meta.get("head_dim", 128)) % 32 == 0)
        else normalize_summary_kv_mode(meta.get("summary_kv_mode", "nvfp4"))
    )
    cfg_kwargs: dict[str, Any] = {
        "hidden_size": int(meta.get("hidden_size", 6656)),
        "num_qo_heads": int(meta.get("num_qo_heads", 32)),
        "num_kv_heads": int(meta.get("num_kv_heads", 2)),
        "head_dim": int(meta.get("head_dim", 128)),
        "num_indexer_q_heads_per_kv": int(meta.get("num_indexer_q_heads_per_kv", 4)),
        "indexer_head_dim": idx_h_dim,
        "q_tile_size": int(meta.get("q_tile_size", 16)),
        "use_head_proj": use_head_proj,
        "enable_cmp": False,
        "include_cmp_modules": has_cmp,
        "fusion_mode": str(meta.get("fusion_mode", "online_lse")),
        "summary_kv_mode": default_sm,
        "param_dtype": param_dtype,
    }
    if config_overrides is not None:
        cfg_kwargs.update(dict(config_overrides))
        eff_ver = normalize_bg_version(str(cfg_kwargs.get("bg_version", "v1")))
        if cfg_kwargs.get("enable_cmp", False) and eff_ver == "v1" and not has_cmp:
            raise ValueError(
                "Requested enable_cmp=True (bg_version='v1') on a pure-indexer checkpoint that has no cmp weights."
            )

    cfg = HNSARv3Config(**cfg_kwargs)
    cores = build_13_layer_hnsar_v3_cores(
        config=cfg, layer_indices=layer_indices, device=device
    )

    dev = torch.device(device)

    def _unpack_proj(key: str) -> torch.Tensor:
        t = raw_tensors[key]
        scale_key = f"{key}_scale"
        if t.dtype == torch.float8_e4m3fn and scale_key in raw_tensors:
            return dequantize_fp8_e4m3_per_vector(
                t, raw_tensors[scale_key], out_dtype=param_dtype
            ).to(device=dev)
        return t.to(device=dev, dtype=param_dtype)

    with torch.no_grad():
        for l_idx in layer_indices:
            core: HNSARv3Core = cores[str(l_idx)]  # type: ignore[assignment]
            idx_prefix = f"layers.{l_idx}.self_attn.indexer"
            core.indexer.attn_q_proj.weight.copy_(
                _unpack_proj(f"{idx_prefix}.attn_q_proj.weight")
            )
            core.indexer.attn_k_proj.weight.copy_(
                _unpack_proj(f"{idx_prefix}.attn_k_proj.weight")
            )
            core.indexer.q_norm.weight.copy_(
                raw_tensors[f"{idx_prefix}.q_norm.weight"].to(device=dev, dtype=param_dtype)
            )
            core.indexer.k_norm.weight.copy_(
                raw_tensors[f"{idx_prefix}.k_norm.weight"].to(device=dev, dtype=param_dtype)
            )
            if core.indexer.head_proj is not None:
                hp_key = f"{idx_prefix}.head_proj.weight"
                if hp_key in raw_tensors:
                    core.indexer.head_proj.weight.copy_(
                        raw_tensors[hp_key].to(device=dev, dtype=param_dtype)
                    )

            if core.cmp_branch is not None and core.fusion is not None:
                for pname, p in core.cmp_branch.named_parameters():
                    ck = f"layers.{l_idx}.self_attn.cmp_branch.{pname}"
                    if ck in raw_tensors:
                        p.copy_(raw_tensors[ck].to(device=dev, dtype=param_dtype))
                for pname, p in core.fusion.named_parameters():
                    fk = f"layers.{l_idx}.self_attn.fusion.{pname}"
                    if fk in raw_tensors:
                        p.copy_(raw_tensors[fk].to(device=dev, dtype=param_dtype))
            core.indexer.invalidate_fused_weights()

    payload = {
        "metadata": meta,
        "global_layer_indices": list(layer_indices),
        "has_cmp_weights": has_cmp,
        "use_head_proj": use_head_proj,
        "num_tensors": len(raw_tensors),
        "num_parameters": sum(int(t.numel()) for t in raw_tensors.values()),
    }
    return cores, payload


# ==============================================================================
# Clean Public `NoPE-Indexer` Aliases (100% Backward-Compatible with HNSARv3*)
# ==============================================================================

NoPEIndexerPrefillBackend = HNSARv3PrefillBackend
NoPEIndexerConfig = HNSARv3Config
NoPEIndexerBudgetPlan = HNSARv3BudgetPlan
NoPEIndexerCore = HNSARv3Core
NoPEIndexerForwardResult = HNSARv3ForwardResult
NoPEIndexerGlobalAttention = HNSARv3GlobalAttention
NoPEIndexerKVSession = HNSARv3KVSession
NoPEPageIndexer = DecoupledNoPEPageIndexer
build_13_layer_nope_indexer_cores = build_13_layer_hnsar_v3_cores
compute_nope_indexer_budget_plan = compute_hnsar_v3_budget_plan
load_nope_indexer_checkpoint = load_hnsar_v3_checkpoint
save_nope_indexer_checkpoint = save_hnsar_v3_checkpoint
