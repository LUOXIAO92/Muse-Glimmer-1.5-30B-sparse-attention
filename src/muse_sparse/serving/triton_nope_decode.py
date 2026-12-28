"""Fused Triton 4-Bit (`FP4`/`INT4`/`FP8`/`BF16`) Streaming Decode & Prefill Scoring for `NoPE-Indexer`.

Provides zero-host-sync, static-shape `FULL CUDAGraph`-compatible Triton kernels for the 13
Global NoPE (`32Q:2KV`, `16:1` GQA, `head_dim=128`, `page_size=16`) layers of
``Muse-Glimmer-1.5-30B``:

1. **In-Register 4-Bit (`nvfp4` FP4 E2M1 + FP8 group-16 scales, `q4_0` INT4 `[0..15]-8` + FP16
   group-32 scales), `fp8_e4m3`, & `bfloat16` Streaming Decode Scorer**:
   - Eliminates `idx_k_sub4.index_select(..., out_dtype=float32)` (`873 MiB/step` at `256k`)!
   - Early-exits CTAs whenever `is_sparse == 0` (dense passthrough) or outside `[sink_p, mid_end)`.
   - Supports BOTH vLLM paged block-table (`IS_PAGED=True`) and contiguous (`IS_PAGED=False`) layouts.
2. **Active-Range 4-Pass IEEE-754 Radix Top-K + `sel_blk64_cnt` Counter**:
   - Replaces `torch.topk(max_bt_pages)` across padded `block_table` columns; scans strictly
     `[sink_p, mid_end)` in L2 cache and returns immediately when `is_sparse == 0`.
3. **Zero-Gather Paged/Contiguous Split-K `P=16` Decode + Parallel `cmp64` Background Summary**:
   - Eliminates dense `[B, 2, K*16, 128]` gather allocations (`k_pages[sel_phys]`), reading
     directly from vLLM's non-contiguous paged KV cache (`IS_PAGED=True`) or contiguous KV
     (`IS_PAGED=False`) at 4 pages (`64` KV tokens) per TensorCore `tl.dot`.
   - When `enable_cmp=True` (`MUSE_SPARSE_BACKGROUND_SUMMARY=1`), runs static-shape GPU-only
     in-register quantized dyadic `2^m` pooling over incremental `blk64` summaries in parallel
     with `slc` Split-K and fuses via exact pre-gate `Online-LSE` inside the same `FULL CUDAGraph`
     with **zero `.cpu()` / `.item()` / `.tolist()` host syncs**.
4. **Fused Triton 4-Bit/FP8/BF16 Paged/Contiguous Prefill Tile-Max Scorer**:
   - Scores `Q_TILE=16` query tiles directly against compressed `idx_k_sub4` without allocating
     multi-GB `[B, 2, q_len, num_sub4]` intermediates or copying `idx_k_sub4` to FP32.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from ..kv_cache.summary_quantization import (
    QuantizedSummaryTensor,
    normalize_summary_kv_mode,
    quantize_fp8_e4m3_per_vector,
    quantize_ggml_q4_0_summary,
    quantize_nvfp4_unit_scale,
)

_SM_SCALE: float = 128.0**-0.5
_LOG2E: float = 1.4426950408889634
_LN2: float = math.log(2.0)
_SM_SCALE_LOG2: float = _SM_SCALE * _LOG2E

_CACHE_MODE_TO_ID: dict[str, int] = {
    "bfloat16": 0,
    "fp8_e4m3": 1,
    "nvfp4": 2,
    "q4_0": 3,
}


def pack_cmp_fusion_weights(core: Any) -> dict[str, Any] | None:
    """Pre-pack contiguous FP32 `cmp_branch` & `fusion` tensors once per layer for CUDAGraph capture."""
    if getattr(core, "cmp_branch", None) is None or getattr(core, "fusion", None) is None:
        return None
    cb = core.cmp_branch
    fu = core.fusion
    dim = int(fu.head_dim)
    pack: dict[str, Any] = {
        "e_intra_k": cb.e_intra_k.detach().float().contiguous(),
        "e_intra_v": cb.e_intra_v.detach().float().contiguous(),
        "w_dma": cb.w_dma.detach().float().contiguous(),
        "wk1_t": cb.w_cmp_k1.detach().float().transpose(-1, -2).contiguous(),
        "wk2_t": cb.w_cmp_k2.detach().float().transpose(-1, -2).contiguous(),
        "wv1_t": cb.w_cmp_v1.detach().float().transpose(-1, -2).contiguous(),
        "wv2_t": cb.w_cmp_v2.detach().float().transpose(-1, -2).contiguous(),
        "fusion_mode": str(fu.fusion_mode),
    }
    if fu.fusion_mode == "online_lse":
        w_psi = fu.w_psi.detach().float()
        pack["alpha_cmp"] = fu.alpha_cmp.detach().float().contiguous()
        pack["delta_lh"] = fu.delta_lh.detach().float().contiguous()
        pack["w_psi_q"] = w_psi[:, :dim].contiguous()
        pack["w_psi_g"] = w_psi[:, dim:].contiguous()
    else:
        w_slc = fu.nsa_w_slc.detach().float()
        w_cmp = fu.nsa_w_cmp.detach().float()
        pack["nsa_b_slc"] = fu.nsa_b_slc.detach().float().contiguous()
        pack["nsa_w_slc_q"] = w_slc[:, :dim].contiguous()
        pack["nsa_w_slc_g"] = w_slc[:, dim:].contiguous()
        pack["nsa_b_cmp"] = fu.nsa_b_cmp.detach().float().contiguous()
        pack["nsa_w_cmp_q"] = w_cmp[:, :dim].contiguous()
        pack["nsa_w_cmp_g"] = w_cmp[:, dim:].contiguous()
    return pack


class StaticNoPEDecodeScratch:
    """Reusable static GPU scratch buffers shared sequentially across all 13 Global NoPE layers."""

    def __init__(
        self,
        max_batch: int,
        max_blocks: int,
        max_k_topk: int,
        *,
        num_splits: int = 32,
        cmp_splits: int = 16,
        enable_cmp: bool = True,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_batch = max(1, int(max_batch))
        self.max_blocks = max(1, int(max_blocks))
        self.max_blk64 = max(1, (self.max_blocks + 3) // 4)
        self.max_k_topk = max(1, min(int(max_k_topk), self.max_blocks))
        self.num_splits = int(num_splits)
        self.cmp_splits = int(cmp_splits)
        self.enable_cmp = bool(enable_cmp)
        self.device = torch.device(device)

        self.plan_buf = torch.zeros((self.max_batch, 8), dtype=torch.int32, device=self.device)
        self.page_scores = torch.zeros(
            (self.max_batch, 2, self.max_blocks), dtype=torch.float32, device=self.device
        )
        self.sel_logical = torch.zeros(
            (self.max_batch, 2, self.max_k_topk), dtype=torch.int32, device=self.device
        )
        self.part_o = torch.zeros(
            (self.max_batch, 2, self.num_splits, 16, 128),
            dtype=torch.float16,
            device=self.device,
        )
        self.part_lse = torch.full(
            (self.max_batch, 2, self.num_splits, 16),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )

        # Dummy 1-element buffers so Triton never receives None pointers:
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self.dummy_f16 = torch.zeros((1,), dtype=torch.float16, device=self.device)
        self.dummy_bf16 = torch.zeros((1,), dtype=torch.bfloat16, device=self.device)
        self.dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=self.device)
        self.dummy_fp8 = torch.zeros((1,), dtype=torch.float8_e4m3fn, device=self.device)
        self.dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=self.device)

        if self.enable_cmp:
            self.part_max: torch.Tensor | None = torch.full(
                (self.max_batch, 2, self.num_splits, 16),
                float("-inf"),
                dtype=torch.float32,
                device=self.device,
            )
            self.sel_blk64_cnt = torch.zeros(
                (self.max_batch, 2, self.max_blk64), dtype=torch.int32, device=self.device
            )
            self.cmp_part_o = torch.zeros(
                (self.max_batch, 2, self.cmp_splits, 16, 128),
                dtype=torch.float16,
                device=self.device,
            )
            self.cmp_part_lse = torch.full(
                (self.max_batch, 2, self.cmp_splits, 16),
                float("-inf"),
                dtype=torch.float32,
                device=self.device,
            )
            self.cmp_part_nrem = torch.zeros(
                (self.max_batch, 2, self.cmp_splits),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.part_max = None
            self.sel_blk64_cnt = None
            self.cmp_part_o = None
            self.cmp_part_lse = None
            self.cmp_part_nrem = None

    def fits(self, bsz: int, max_blocks: int, k_topk: int, need_cmp: bool) -> bool:
        if bsz > self.max_batch or max_blocks > self.max_blocks or k_topk > self.max_k_topk:
            return False
        if need_cmp and not self.enable_cmp:
            return False
        return True


_SCRATCH_BY_DEVICE: dict[torch.device, StaticNoPEDecodeScratch] = {}


def get_or_create_decode_scratch(
    device: torch.device,
    bsz: int,
    max_blocks: int,
    k_topk: int,
    enable_cmp: bool,
) -> StaticNoPEDecodeScratch:
    cur = _SCRATCH_BY_DEVICE.get(device)
    if cur is not None and cur.fits(bsz, max_blocks, k_topk, enable_cmp):
        return cur
    new_b = max(int(bsz), 16, cur.max_batch if cur is not None else 16)
    new_p = max(int(max_blocks), cur.max_blocks if cur is not None else 1)
    new_k = max(int(k_topk), cur.max_k_topk if cur is not None else 1)
    new_cmp = bool(enable_cmp or (cur is not None and cur.enable_cmp))
    scratch = StaticNoPEDecodeScratch(
        max_batch=new_b,
        max_blocks=new_p,
        max_k_topk=min(new_k, new_p),
        num_splits=32,
        cmp_splits=16,
        enable_cmp=new_cmp,
        device=device,
    )
    _SCRATCH_BY_DEVICE[device] = scratch
    return scratch


if triton is not None:

    @triton.jit
    def _fp4_e2m1_nibble_to_fp32(code_u32):
        """Bit-exact IEEE FP4 E2M1 nibble (`0..15`) -> IEEE FP32 in 5 ALU ops."""
        m = code_u32 & 0x7
        sign32 = (code_u32 & 0x8) << 28
        exp_part = (126 + (m >> 1)) << 23
        man_part = (m & 0x1) << 22
        mag_bits = tl.where(
            m >= 2,
            exp_part | man_part,
            tl.where(m == 1, 0x3F000000, 0x00000000),
        )
        return (sign32 | mag_bits).to(tl.float32, bitcast=True)

    @triton.jit
    def _store_quant_vec128(
        vec_128,
        data_row_ptr,
        sd_d,
        scale_row_ptr,
        ss_d,
        CACHE_MODE: tl.constexpr,
    ):
        """Quantize a 128-dim FP32 vector in registers and store to `bf16 | fp8 | nvfp4 | q4_0`."""
        if CACHE_MODE == 0:
            d128 = tl.arange(0, 128)
            tl.store(data_row_ptr + d128 * sd_d, vec_128.to(tl.bfloat16))
        elif CACHE_MODE == 1:
            d128 = tl.arange(0, 128)
            amax = tl.max(tl.abs(vec_128), axis=0)
            scale = tl.maximum(amax / 448.0, 1.0e-12)
            q_fp8 = tl.minimum(tl.maximum(vec_128 / scale, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(data_row_ptr + d128 * sd_d, q_fp8)
            tl.store(scale_row_ptr, scale)
        elif CACHE_MODE == 2:
            # Unit-scale NVFP4: 8 groups of 16 elements, FP8_E4M3FN scales, even/odd nibble pack
            x_g = tl.reshape(vec_128, (8, 16))
            amax = tl.max(tl.abs(x_g), axis=1)
            raw_s = tl.minimum(tl.maximum(amax / 6.0, 0.0), 448.0)
            raw_s = tl.where((amax > 0.0) & (raw_s < 0.001953125), 0.001953125, raw_s)
            s_fp8 = raw_s.to(tl.float8e4nv)
            s_eff = s_fp8.to(tl.float32)[:, None]
            scaled = tl.where(s_eff > 0.0, x_g / s_eff, 0.0)
            a = tl.abs(scaled)
            mag = (
                (a > 0.25).to(tl.uint8)
                + (a >= 0.75).to(tl.uint8)
                + (a > 1.25).to(tl.uint8)
                + (a >= 1.75).to(tl.uint8)
                + (a > 2.50).to(tl.uint8)
                + (a >= 3.50).to(tl.uint8)
                + (a > 5.00).to(tl.uint8)
            )
            sign = ((scaled < 0.0) & (mag > 0)).to(tl.uint8) << 3
            codes = tl.reshape(sign | mag, (64, 2))
            c_even, c_odd = tl.split(codes)
            packed = c_even | (c_odd << 4)
            j64 = tl.arange(0, 64)
            g8 = tl.arange(0, 8)
            tl.store(data_row_ptr + j64 * sd_d, packed)
            tl.store(scale_row_ptr + g8 * ss_d, s_fp8)
        else:
            # GGML Q4_0: 4 blocks of 32 elements, signed FP16 delta, split-half nibble pack
            x_b = tl.reshape(vec_128, (4, 32))
            abs_x = tl.abs(x_b)
            max_abs = tl.max(abs_x, axis=1, keep_dims=True)
            idx32 = tl.arange(0, 32)[None, :]
            first_idx = tl.min(tl.where(abs_x == max_abs, idx32, 32), axis=1, keep_dims=True)
            signed_max = tl.sum(tl.where(idx32 == first_idx, x_b, 0.0), axis=1)
            d_f16 = (signed_max / -8.0).to(tl.float16)
            d_f32 = d_f16.to(tl.float32)[:, None]
            inv_d = tl.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
            q = tl.minimum(tl.maximum(tl.floor(x_b * inv_d + 8.5), 0.0), 15.0).to(tl.uint8)
            q_pairs = tl.trans(tl.reshape(q, (4, 2, 16)), (0, 2, 1))
            q_lo, q_hi = tl.split(q_pairs)
            packed = tl.reshape(q_lo | (q_hi << 4), (64,))
            j64 = tl.arange(0, 64)
            b4 = tl.arange(0, 4)
            tl.store(data_row_ptr + j64 * sd_d, packed)
            tl.store(scale_row_ptr + b4 * ss_d, d_f16)

    # ==========================================================================
    # Kernel 1: Fused O(1) Sub4 + Block64 Cache Update & Exact On-GPU Budget Plan
    # ==========================================================================

    @triton.jit
    def _triton_nope_decode_update_and_plan_kernel(
        k_idx_raw_ptr,
        ski_b,
        ski_g,
        ski_d,
        k_norm_w_ptr,
        idx_partial_ptr,
        sip_p,
        sip_g,
        sip_d,
        idx_data_ptr,
        sid_p,
        sid_g,
        sid_u,
        sid_d,
        idx_scale_ptr,
        sis_p,
        sis_g,
        sis_u,
        sis_d,
        k_pages_ptr,
        v_pages_ptr,
        sk_b,
        sk_g,
        sk_p,
        sk_d,
        sv_b,
        sv_g,
        sv_p,
        sv_d,
        blk64_k_data_ptr,
        sbkd_p,
        sbkd_g,
        sbkd_u,
        sbkd_d,
        blk64_k_scale_ptr,
        sbks_p,
        sbks_g,
        sbks_u,
        sbks_d,
        blk64_v_data_ptr,
        sbvd_p,
        sbvd_g,
        sbvd_u,
        sbvd_d,
        blk64_v_scale_ptr,
        sbvs_p,
        sbvs_g,
        sbvs_u,
        sbvs_d,
        blk64_ek_ptr,
        sbek_p,
        sbek_g,
        sbek_u,
        blk64_tag_ptr,
        e_intra_k_ptr,
        e_intra_v_ptr,
        w_dma_ptr,
        wk1_t_ptr,
        wk2_t_ptr,
        wv1_t_ptr,
        wv2_t_ptr,
        bt_ptr,
        bt_stride,
        slot_mapping_ptr,
        seq_lens_ptr,
        plan_buf_ptr,
        HAS_SLOT_MAP: tl.constexpr,
        IS_PAGED: tl.constexpr,
        ENABLE_CMP: tl.constexpr,
        BG_V2: tl.constexpr,
        BG_MIN_BLOCKS: tl.constexpr,
        BG_BUDGET_RATIO: tl.constexpr,
        CACHE_MODE: tl.constexpr,
        K_TOPK_MAX: tl.constexpr,
        BUDGET_CAP: tl.constexpr,
        USE_RATIO: tl.constexpr,
        BUDGET_RATIO: tl.constexpr,
        FRAC_MIN_BUDGET: tl.constexpr,
        FRAC_HARD_CAP: tl.constexpr,
        NORM_EPS: tl.constexpr,
    ):
        """Zero-host-sync O(1) sub-block4 + block64 cmp cache update and exact GPU budget plan."""
        b = tl.program_id(0)
        g = tl.program_id(1)

        s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        p_base = b * 8
        d128 = tl.arange(0, 128)

        # ----------------------------------------------------------------------
        # 1. O(1) In-Place 4-Token Sub-Block Indexer Key Update (+ 1/64 cmp64)
        # ----------------------------------------------------------------------
        if HAS_SLOT_MAP:
            if IS_PAGED:
                slot = tl.load(slot_mapping_ptr + b).to(tl.int64)
                if slot >= 0:
                    phys = slot // 16
                    tok_off = (slot % 16).to(tl.int32)
                    sub_i = tok_off >> 2
                    intra = tok_off & 3

                    k_raw = tl.load(
                        k_idx_raw_ptr + b * ski_b + g * ski_g + d128 * ski_d
                    ).to(tl.float32)
                    part_ptrs = idx_partial_ptr + phys * sip_p + g * sip_g + d128 * sip_d
                    if intra == 0:
                        new_sum = k_raw
                    else:
                        new_sum = tl.load(part_ptrs).to(tl.float32) + k_raw
                    tl.store(part_ptrs, new_sum.to(idx_partial_ptr.dtype.element_ty))

                    if intra == 3:
                        k_mean = new_sum * 0.25
                        rms_inv = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + NORM_EPS)
                        kw = tl.load(k_norm_w_ptr + d128).to(tl.float32)
                        k_bar = k_mean * rms_inv * (1.0 + kw)
                        d_row_ptr = idx_data_ptr + phys * sid_p + g * sid_g + sub_i * sid_u
                        s_row_ptr = idx_scale_ptr + phys * sis_p + g * sis_g + sub_i * sis_u
                        _store_quant_vec128(k_bar, d_row_ptr, sid_d, s_row_ptr, sis_d, CACHE_MODE)

                    # Incremental O(1) 64-token `cmp` summary update on block64 boundary (1/64 steps):
                    if ENABLE_CMP:
                        if (tok_off == 0) and (g == 0):
                            tl.store(blk64_tag_ptr + phys * 3 + 0, -1)
                        if (tok_off == 15) and (s_len >= 64):
                            log_page = (s_len - 1) // 16
                            if (log_page & 3) == 3:
                                phys0 = tl.load(bt_ptr + b * bt_stride + log_page - 3).to(tl.int64)
                                phys1 = tl.load(bt_ptr + b * bt_stride + log_page - 2).to(tl.int64)
                                phys2 = tl.load(bt_ptr + b * bt_stride + log_page - 1).to(tl.int64)
                                phys3 = phys

                                p16 = tl.arange(0, 16)
                                if BG_V2:
                                    acc_k = tl.zeros((128,), dtype=tl.float32)
                                    acc_v = tl.zeros((128,), dtype=tl.float32)
                                    acc_ek = 0.0
                                    for q_i in range(0, 4):
                                        pq = tl.where(
                                            q_i == 0,
                                            phys0,
                                            tl.where(q_i == 1, phys1, tl.where(q_i == 2, phys2, phys3)),
                                        )
                                        k_t = tl.load(
                                            k_pages_ptr + pq * sk_b + g * sk_g + p16[:, None] * sk_p + d128[None, :] * sk_d
                                        ).to(tl.float32)
                                        v_t = tl.load(
                                            v_pages_ptr + pq * sv_b + g * sv_g + p16[:, None] * sv_p + d128[None, :] * sv_d
                                        ).to(tl.float32)
                                        acc_k += tl.sum(k_t, axis=0)
                                        acc_v += tl.sum(v_t, axis=0)
                                        acc_ek += tl.sum(k_t * k_t)
                                    kc64 = acc_k * (1.0 / 64.0)
                                    vc64 = acc_v * (1.0 / 64.0)
                                    ek64 = acc_ek * (1.0 / 64.0)
                                    tl.store(blk64_ek_ptr + phys3 * sbek_p + g * sbek_g, ek64)
                                else:
                                    h32 = tl.arange(0, 32)
                                    w_base = g * 128 * 128
                                    w_dma = tl.load(w_dma_ptr + g * 128 + d128)

                                    m_dma = -1.0e38
                                    sum_dma = 0.0
                                    acc_k = tl.zeros((128,), dtype=tl.float32)
                                    acc_v = tl.zeros((128,), dtype=tl.float32)

                                    for q_i in range(0, 4):
                                        pq = tl.where(
                                            q_i == 0,
                                            phys0,
                                            tl.where(q_i == 1, phys1, tl.where(q_i == 2, phys2, phys3)),
                                        )
                                        k_t = tl.load(
                                            k_pages_ptr + pq * sk_b + g * sk_g + p16[:, None] * sk_p + d128[None, :] * sk_d
                                        ).to(tl.float32)
                                        v_t = tl.load(
                                            v_pages_ptr + pq * sv_b + g * sv_g + p16[:, None] * sv_p + d128[None, :] * sv_d
                                        ).to(tl.float32)

                                        dma_lg = tl.sum(v_t * w_dma[None, :], axis=1)
                                        qp = q_i * 16 + p16
                                        ek = tl.load(e_intra_k_ptr + g * 64 * 128 + qp[:, None] * 128 + d128[None, :])
                                        ev = tl.load(e_intra_v_ptr + g * 64 * 128 + qp[:, None] * 128 + d128[None, :])

                                        k_in = k_t + ek
                                        kr = tl.zeros((16, 128), dtype=tl.float32)
                                        for c_i in range(0, 4):
                                            hc = c_i * 32 + h32
                                            wk1_c = tl.load(wk1_t_ptr + w_base + d128[:, None] * 128 + hc[None, :])
                                            kh_c = tl.dot(k_in, wk1_c, input_precision="ieee")
                                            kh_c = kh_c * tl.sigmoid(kh_c)
                                            wk2_c = tl.load(wk2_t_ptr + w_base + hc[:, None] * 128 + d128[None, :])
                                            kr += tl.dot(kh_c, wk2_c, input_precision="ieee")

                                        v_in = v_t + ev
                                        vr = tl.zeros((16, 128), dtype=tl.float32)
                                        for c_i in range(0, 4):
                                            hc = c_i * 32 + h32
                                            wv1_c = tl.load(wv1_t_ptr + w_base + d128[:, None] * 128 + hc[None, :])
                                            vh_c = tl.dot(v_in, wv1_c, input_precision="ieee")
                                            vh_c = vh_c * tl.sigmoid(vh_c)
                                            wv2_c = tl.load(wv2_t_ptr + w_base + hc[:, None] * 128 + d128[None, :])
                                            vr += tl.dot(vh_c, wv2_c, input_precision="ieee")

                                        m_q = tl.max(dma_lg, axis=0)
                                        m_new = tl.maximum(m_dma, m_q)
                                        alpha = tl.where(m_dma > -1.0e30, tl.exp(m_dma - m_new), 0.0)
                                        e_q = tl.exp(dma_lg - m_new)
                                        sum_dma = sum_dma * alpha + tl.sum(e_q, axis=0)
                                        acc_k = acc_k * alpha + tl.sum(e_q[:, None] * (k_t + kr), axis=0)
                                        acc_v = acc_v * alpha + tl.sum(e_q[:, None] * (v_t + vr), axis=0)
                                        m_dma = m_new

                                    inv_s = 1.0 / tl.maximum(sum_dma, 1.0e-12)
                                    kc64 = acc_k * inv_s
                                    vc64 = acc_v * inv_s

                                _store_quant_vec128(
                                    kc64,
                                    blk64_k_data_ptr + phys3 * sbkd_p + g * sbkd_g,
                                    sbkd_d,
                                    blk64_k_scale_ptr + phys3 * sbks_p + g * sbks_g,
                                    sbks_d,
                                    CACHE_MODE,
                                )
                                _store_quant_vec128(
                                    vc64,
                                    blk64_v_data_ptr + phys3 * sbvd_p + g * sbvd_g,
                                    sbvd_d,
                                    blk64_v_scale_ptr + phys3 * sbvs_p + g * sbvs_g,
                                    sbvs_d,
                                    CACHE_MODE,
                                )
                                if g == 0:
                                    tl.store(blk64_tag_ptr + phys3 * 3 + 0, phys0.to(tl.int32))
                                    tl.store(blk64_tag_ptr + phys3 * 3 + 1, phys1.to(tl.int32))
                                    tl.store(blk64_tag_ptr + phys3 * 3 + 2, phys2.to(tl.int32))
            else:
                # Contiguous static-KV O(1) sub-block4 + block64 cmp update (CUDAGraph-safe!):
                pos = s_len - 1
                if pos >= 0:
                    sub_u = (pos >> 2).to(tl.int64)
                    intra = pos & 3
                    k_raw = tl.load(
                        k_idx_raw_ptr + b * ski_b + g * ski_g + d128 * ski_d
                    ).to(tl.float32)
                    part_ptrs = idx_partial_ptr + b * sip_p + g * sip_g + d128 * sip_d
                    if intra == 0:
                        new_sum = k_raw
                    else:
                        new_sum = tl.load(part_ptrs).to(tl.float32) + k_raw
                    tl.store(part_ptrs, new_sum.to(idx_partial_ptr.dtype.element_ty))

                    if intra == 3:
                        k_mean = new_sum * 0.25
                        rms_inv = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + NORM_EPS)
                        kw = tl.load(k_norm_w_ptr + d128).to(tl.float32)
                        k_bar = k_mean * rms_inv * (1.0 + kw)
                        d_row_ptr = idx_data_ptr + b * sid_p + g * sid_g + sub_u * sid_u
                        s_row_ptr = idx_scale_ptr + b * sis_p + g * sis_g + sub_u * sis_u
                        _store_quant_vec128(k_bar, d_row_ptr, sid_d, s_row_ptr, sis_d, CACHE_MODE)

                    if ENABLE_CMP and ((pos & 63) == 63):
                        blk64 = (pos >> 6).to(tl.int64)
                        t_base64 = blk64 * 64
                        p16 = tl.arange(0, 16)
                        if BG_V2:
                            acc_k = tl.zeros((128,), dtype=tl.float32)
                            acc_v = tl.zeros((128,), dtype=tl.float32)
                            acc_ek = 0.0
                            for q_i in range(0, 4):
                                t_offs = t_base64 + q_i * 16 + p16.to(tl.int64)
                                k_t = tl.load(
                                    k_pages_ptr + b * sk_b + g * sk_g + t_offs[:, None] * sk_p + d128[None, :] * sk_d
                                ).to(tl.float32)
                                v_t = tl.load(
                                    v_pages_ptr + b * sv_b + g * sv_g + t_offs[:, None] * sv_p + d128[None, :] * sv_d
                                ).to(tl.float32)
                                acc_k += tl.sum(k_t, axis=0)
                                acc_v += tl.sum(v_t, axis=0)
                                acc_ek += tl.sum(k_t * k_t)
                            kc64 = acc_k * (1.0 / 64.0)
                            vc64 = acc_v * (1.0 / 64.0)
                            ek64 = acc_ek * (1.0 / 64.0)
                            tl.store(
                                blk64_ek_ptr + b * sbek_p + g * sbek_g + blk64 * sbek_u,
                                ek64,
                            )
                        else:
                            h32 = tl.arange(0, 32)
                            w_base = g * 128 * 128
                            w_dma = tl.load(w_dma_ptr + g * 128 + d128)

                            m_dma = -1.0e38
                            sum_dma = 0.0
                            acc_k = tl.zeros((128,), dtype=tl.float32)
                            acc_v = tl.zeros((128,), dtype=tl.float32)

                            for q_i in range(0, 4):
                                t_offs = t_base64 + q_i * 16 + p16.to(tl.int64)
                                k_t = tl.load(
                                    k_pages_ptr + b * sk_b + g * sk_g + t_offs[:, None] * sk_p + d128[None, :] * sk_d
                                ).to(tl.float32)
                                v_t = tl.load(
                                    v_pages_ptr + b * sv_b + g * sv_g + t_offs[:, None] * sv_p + d128[None, :] * sv_d
                                ).to(tl.float32)

                                dma_lg = tl.sum(v_t * w_dma[None, :], axis=1)
                                qp = q_i * 16 + p16
                                ek = tl.load(e_intra_k_ptr + g * 64 * 128 + qp[:, None] * 128 + d128[None, :])
                                ev = tl.load(e_intra_v_ptr + g * 64 * 128 + qp[:, None] * 128 + d128[None, :])

                                k_in = k_t + ek
                                kr = tl.zeros((16, 128), dtype=tl.float32)
                                for c_i in range(0, 4):
                                    hc = c_i * 32 + h32
                                    wk1_c = tl.load(wk1_t_ptr + w_base + d128[:, None] * 128 + hc[None, :])
                                    kh_c = tl.dot(k_in, wk1_c, input_precision="ieee")
                                    kh_c = kh_c * tl.sigmoid(kh_c)
                                    wk2_c = tl.load(wk2_t_ptr + w_base + hc[:, None] * 128 + d128[None, :])
                                    kr += tl.dot(kh_c, wk2_c, input_precision="ieee")

                                v_in = v_t + ev
                                vr = tl.zeros((16, 128), dtype=tl.float32)
                                for c_i in range(0, 4):
                                    hc = c_i * 32 + h32
                                    wv1_c = tl.load(wv1_t_ptr + w_base + d128[:, None] * 128 + hc[None, :])
                                    vh_c = tl.dot(v_in, wv1_c, input_precision="ieee")
                                    vh_c = vh_c * tl.sigmoid(vh_c)
                                    wv2_c = tl.load(wv2_t_ptr + w_base + hc[:, None] * 128 + d128[None, :])
                                    vr += tl.dot(vh_c, wv2_c, input_precision="ieee")

                                m_q = tl.max(dma_lg, axis=0)
                                m_new = tl.maximum(m_dma, m_q)
                                alpha = tl.where(m_dma > -1.0e30, tl.exp(m_dma - m_new), 0.0)
                                e_q = tl.exp(dma_lg - m_new)
                                sum_dma = sum_dma * alpha + tl.sum(e_q, axis=0)
                                acc_k = acc_k * alpha + tl.sum(e_q[:, None] * (k_t + kr), axis=0)
                                acc_v = acc_v * alpha + tl.sum(e_q[:, None] * (v_t + vr), axis=0)
                                m_dma = m_new

                            inv_s = 1.0 / tl.maximum(sum_dma, 1.0e-12)
                            kc64 = acc_k * inv_s
                            vc64 = acc_v * inv_s

                        _store_quant_vec128(
                            kc64,
                            blk64_k_data_ptr + b * sbkd_p + g * sbkd_g + blk64 * sbkd_u,
                            sbkd_d,
                            blk64_k_scale_ptr + b * sbks_p + g * sbks_g + blk64 * sbks_u,
                            sbks_d,
                            CACHE_MODE,
                        )
                        _store_quant_vec128(
                            vc64,
                            blk64_v_data_ptr + b * sbvd_p + g * sbvd_g + blk64 * sbvd_u,
                            sbvd_d,
                            blk64_v_scale_ptr + b * sbvs_p + g * sbvs_g + blk64 * sbvs_u,
                            sbvs_d,
                            CACHE_MODE,
                        )

        # ----------------------------------------------------------------------
        # 2. Exact On-GPU `NoPE-Indexer` Budget Plan (g == 0 writes plan_buf[b])
        # ----------------------------------------------------------------------
        if g != 0:
            return

        if s_len <= 0:
            tl.store(plan_buf_ptr + p_base + 0, 0)
            tl.store(plan_buf_ptr + p_base + 1, 0)
            tl.store(plan_buf_ptr + p_base + 2, 0)
            tl.store(plan_buf_ptr + p_base + 3, 0)
            tl.store(plan_buf_ptr + p_base + 4, 0)
            tl.store(plan_buf_ptr + p_base + 5, 0)
            tl.store(plan_buf_ptr + p_base + 6, 1)
            tl.store(plan_buf_ptr + p_base + 7, 0)
            return

        if USE_RATIO:
            scaled_16 = 16 * tl.floor((BUDGET_RATIO * s_len.to(tl.float32)) / 16.0).to(tl.int32)
            b_eff = tl.maximum(16, scaled_16)
            b_eff = tl.maximum(FRAC_MIN_BUDGET, b_eff)
            b_eff = tl.minimum(FRAC_HARD_CAP, b_eff)
            b_eff = tl.minimum(s_len, b_eff)
            if BUDGET_CAP > 0:
                b_eff = tl.minimum(b_eff, BUDGET_CAP)
        elif BUDGET_CAP > 0:
            b_eff = tl.minimum(s_len, BUDGET_CAP)
        else:
            b_eff = s_len

        num_pages = (s_len + 15) // 16
        is_sparse = 1 if (b_eff < s_len) else 0

        sink_p = 0
        tail_p = 0
        k_active = num_pages
        dyadic_m = 0
        cmp_total_blocks = 0
        slc_cap_tok = s_len
        mid_end = 0

        if is_sparse == 1:
            if b_eff >= 4096:
                sink_tok = 64
                tail_tok = 448
            elif b_eff >= 1024:
                sink_tok = 64
                tail_tok = 192
            elif b_eff >= 512:
                sink_tok = 64
                tail_tok = 128
            elif b_eff >= 256:
                sink_tok = 64
                tail_tok = 64
            elif b_eff >= 128:
                sink_tok = 16
                tail_tok = 48
            else:
                anc_ps = tl.maximum(1, (b_eff // 16) // 2)
                sp_s = 1 if (anc_ps >= 3) else 0
                tp_s = tl.maximum(1, anc_ps - sp_s)
                sink_tok = sp_s * 16
                tail_tok = tp_s * 16

            anc_tok = sink_tok + tail_tok
            sink_p = tl.minimum(num_pages, sink_tok // 16)
            tail_p = tl.minimum(tl.maximum(0, num_pages - sink_p), tail_tok // 16)

            if ENABLE_CMP:
                if BG_V2:
                    # BG v2: zero exact-page cannibalization + additive +r_bg extra summary slots!
                    bg_max = tl.maximum(
                        BG_MIN_BLOCKS,
                        tl.floor(b_eff.to(tl.float32) * BG_BUDGET_RATIO + 0.5).to(tl.int32),
                    )
                    dyadic_m = 0
                    for _ in tl.static_range(12):
                        if ((64 << dyadic_m) * bg_max) < s_len:
                            dyadic_m += 1
                    cmp_blk_sz = 64 << dyadic_m
                    cmp_total_blocks = (s_len + cmp_blk_sz - 1) // cmp_blk_sz
                    slc_dyn_p = tl.maximum(0, b_eff - anc_tok) // 16
                else:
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

                    base_blk64 = (s_len + 63) // 64
                    cmp_max = tl.minimum(base_blk64, cmp_cap)
                    if cmp_max <= 0:
                        dyadic_m = 0
                        cmp_total_blocks = 0
                    else:
                        dyadic_m = 0
                        for _ in tl.static_range(12):
                            if ((64 << dyadic_m) * cmp_max) < s_len:
                                dyadic_m += 1
                        cmp_blk_sz = 64 << dyadic_m
                        cmp_total_blocks = (s_len + cmp_blk_sz - 1) // cmp_blk_sz
                    slc_dyn_p = tl.maximum(0, b_eff - anc_tok - cmp_total_blocks) // 16
            else:
                dyadic_m = 0
                cmp_total_blocks = 0
                slc_dyn_p = tl.maximum(0, b_eff - anc_tok) // 16

            tail_start = num_pages - tail_p
            max_completed_p = (s_len - 1) // 16
            mid_end = tl.minimum(tail_start, tl.minimum(s_len // 16, max_completed_p))
            avail_mid = tl.maximum(0, mid_end - sink_p)
            k_take = tl.minimum(avail_mid, slc_dyn_p)
            k_active = tl.minimum(K_TOPK_MAX, sink_p + tail_p + k_take)
            slc_cap_tok = tl.maximum(1, anc_tok + slc_dyn_p * 16)

        tl.store(plan_buf_ptr + p_base + 0, is_sparse)
        tl.store(plan_buf_ptr + p_base + 1, sink_p)
        tl.store(plan_buf_ptr + p_base + 2, tail_p)
        tl.store(plan_buf_ptr + p_base + 3, k_active)
        tl.store(plan_buf_ptr + p_base + 4, dyadic_m)
        tl.store(plan_buf_ptr + p_base + 5, cmp_total_blocks)
        tl.store(plan_buf_ptr + p_base + 6, slc_cap_tok)
        tl.store(plan_buf_ptr + p_base + 7, mid_end)

    # ==========================================================================
    # Kernel 2: Fused In-Register 4-Bit/FP8/BF16 Decode Page Scorer (`4x4 -> P=16`)
    # ==========================================================================

    @triton.jit
    def _triton_nope_decode_score_kernel(
        q_idx_ptr,
        sq_b,
        sq_g,
        sq_r,
        sq_d,
        head_w_ptr,
        sw_b,
        sw_g,
        sw_r,
        idx_data_ptr,
        sd_0,
        sd_1,
        sd_2,
        sd_d,
        idx_scale_ptr,
        ss_0,
        ss_1,
        ss_2,
        ss_d,
        bt_ptr,
        bt_stride,
        seq_lens_ptr,
        plan_buf_ptr,
        out_scores_ptr,
        scores_stride_g,
        H_R: tl.constexpr,
        HAS_HEAD_W: tl.constexpr,
        CACHE_MODE: tl.constexpr,
        IS_PAGED: tl.constexpr,
        WRITE_ANCHORS: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
        IDX_SM_SCALE: tl.constexpr,
    ):
        """In-register 4-bit (`nvfp4`/`q4_0`), `fp8_e4m3`, or `bf16` decode page scorer (`16 * TILES_PER_CTA` pages/CTA).

        Zero intermediate FP32 key materialization; inactive CTAs exit immediately!
        """
        b = tl.program_id(0)
        g = tl.program_id(1)
        cta_tile_id = tl.program_id(2)

        p_base = b * 8
        is_sparse = tl.load(plan_buf_ptr + p_base + 0)
        if (not WRITE_ANCHORS) and (is_sparse == 0):
            return

        s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        if s_len <= 0:
            return

        num_pages = (s_len + 15) // 16
        sink_p = tl.load(plan_buf_ptr + p_base + 1)
        tail_p = tl.load(plan_buf_ptr + p_base + 2)
        mid_end = tl.load(plan_buf_ptr + p_base + 7)
        tail_start = num_pages - tail_p

        cta_p0 = cta_tile_id * (16 * TILES_PER_CTA)
        cta_p1 = cta_p0 + (16 * TILES_PER_CTA)
        if WRITE_ANCHORS:
            if cta_p0 >= num_pages:
                return
        else:
            if (cta_p0 >= mid_end) or (cta_p1 <= sink_p):
                return

        # Fast-path when WRITE_ANCHORS=True and entire CTA span is anchor-only (zero indexer key loads!):
        if WRITE_ANCHORS and ((cta_p0 >= mid_end) or (cta_p1 <= sink_p)):
            for sub_t in tl.static_range(0, TILES_PER_CTA):
                p0 = cta_p0 + sub_t * 16
                if p0 < num_pages:
                    p_offs = p0 + tl.arange(0, 16)
                    p_valid = p_offs < num_pages
                    is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                    anc_vals = tl.where(is_anc, 1.0e6, float("-inf"))
                    tl.store(
                        out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs,
                        anc_vals,
                        mask=p_valid,
                    )
            return

        h16 = tl.arange(0, 16)
        h_mask = h16 < H_R
        if HAS_HEAD_W:
            w_16 = tl.load(
                head_w_ptr + b * sw_b + g * sw_g + h16 * sw_r, mask=h_mask, other=0.0
            ).to(tl.float32)
        else:
            w_16 = tl.where(h_mask, 1.0, 0.0)

        q_bg = q_idx_ptr + b * sq_b + g * sq_g
        u_offs = tl.arange(0, 64)

        if (CACHE_MODE == 0) or (CACHE_MODE == 1):
            d128 = tl.arange(0, 128)
            q_16 = tl.load(
                q_bg + h16[:, None] * sq_r + d128[None, :] * sq_d,
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            for sub_t in tl.static_range(0, TILES_PER_CTA):
                p0 = cta_p0 + sub_t * 16
                if WRITE_ANCHORS or ((p0 < mid_end) and (p0 + 16 > sink_p)):
                    p_offs = p0 + tl.arange(0, 16)
                    p_valid = p_offs < num_pages
                    p_cand = (p_offs >= sink_p) & (p_offs < mid_end)
                    if WRITE_ANCHORS and ((p0 >= mid_end) or (p0 + 16 <= sink_p)):
                        is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                        tl.store(
                            out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs,
                            tl.where(is_anc, 1.0e6, float("-inf")),
                            mask=p_valid,
                        )
                    else:
                        u_p_glob = p0 + (u_offs >> 2)
                        u_sub = u_offs & 3
                        u_cand = (u_p_glob >= sink_p) & (u_p_glob < mid_end)
                        if IS_PAGED:
                            phys_u = tl.load(
                                bt_ptr + b * bt_stride + u_p_glob, mask=u_cand, other=0
                            ).to(tl.int64)
                            row_base_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                            row_base_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                        else:
                            u_glob = (u_p_glob * 4 + u_sub).to(tl.int64)
                            row_base_d = b * sd_0 + g * sd_1 + u_glob * sd_2
                            row_base_s = b * ss_0 + g * ss_1 + u_glob * ss_2
                        k_64 = tl.load(
                            idx_data_ptr + row_base_d[:, None] + d128[None, :] * sd_d,
                            mask=u_cand[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        if CACHE_MODE == 1:
                            s_64 = tl.load(idx_scale_ptr + row_base_s, mask=u_cand, other=0.0).to(
                                tl.float32
                            )
                            k_64 = k_64 * s_64[:, None]
                        dots = tl.dot(k_64, tl.trans(q_16), input_precision="tf32") * IDX_SM_SCALE
                        act = tl.maximum(dots, 0.0) * w_16[None, :]
                        page_sc = tl.max(tl.reshape(tl.sum(act, axis=1), (16, 4)), axis=1)
                        out_base = out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs
                        if WRITE_ANCHORS:
                            is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                            eff_sc = tl.where(
                                is_anc,
                                1.0e6,
                                tl.where(p_cand, tl.minimum(page_sc, 1.0e5), float("-inf")),
                            )
                            tl.store(out_base, eff_sc, mask=p_valid)
                        else:
                            tl.store(out_base, page_sc, mask=p_cand)
        elif CACHE_MODE == 2:
            # NVFP4 keys: packed [64] uint8 (even=lo, odd=hi) + [8] FP8 group-16 scales
            j64 = tl.arange(0, 64)
            g8 = tl.arange(0, 8)
            d_lo = j64 * 2
            d_hi = j64 * 2 + 1
            q_lo = tl.load(
                q_bg + h16[:, None] * sq_r + d_lo[None, :] * sq_d,
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q_hi = tl.load(
                q_bg + h16[:, None] * sq_r + d_hi[None, :] * sq_d,
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            for sub_t in tl.static_range(0, TILES_PER_CTA):
                p0 = cta_p0 + sub_t * 16
                if WRITE_ANCHORS or ((p0 < mid_end) and (p0 + 16 > sink_p)):
                    p_offs = p0 + tl.arange(0, 16)
                    p_valid = p_offs < num_pages
                    p_cand = (p_offs >= sink_p) & (p_offs < mid_end)
                    if WRITE_ANCHORS and ((p0 >= mid_end) or (p0 + 16 <= sink_p)):
                        is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                        tl.store(
                            out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs,
                            tl.where(is_anc, 1.0e6, float("-inf")),
                            mask=p_valid,
                        )
                    else:
                        u_p_glob = p0 + (u_offs >> 2)
                        u_sub = u_offs & 3
                        u_cand = (u_p_glob >= sink_p) & (u_p_glob < mid_end)
                        if IS_PAGED:
                            phys_u = tl.load(
                                bt_ptr + b * bt_stride + u_p_glob, mask=u_cand, other=0
                            ).to(tl.int64)
                            row_base_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                            row_base_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                        else:
                            u_glob = (u_p_glob * 4 + u_sub).to(tl.int64)
                            row_base_d = b * sd_0 + g * sd_1 + u_glob * sd_2
                            row_base_s = b * ss_0 + g * ss_1 + u_glob * ss_2
                        packed = tl.load(
                            idx_data_ptr + row_base_d[:, None] + j64[None, :] * sd_d,
                            mask=u_cand[:, None],
                            other=0,
                        ).to(tl.uint32)
                        s_8 = tl.load(
                            idx_scale_ptr + row_base_s[:, None] + g8[None, :] * ss_d,
                            mask=u_cand[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        s_val = tl.reshape(tl.broadcast_to(s_8[:, :, None], (64, 8, 8)), (64, 64))
                        k_lo = _fp4_e2m1_nibble_to_fp32(packed & 0x0F) * s_val
                        dots = tl.dot(k_lo, tl.trans(q_lo), input_precision="tf32")
                        k_hi = _fp4_e2m1_nibble_to_fp32((packed >> 4) & 0x0F) * s_val
                        dots = (dots + tl.dot(k_hi, tl.trans(q_hi), input_precision="tf32")) * IDX_SM_SCALE
                        act = tl.maximum(dots, 0.0) * w_16[None, :]
                        page_sc = tl.max(tl.reshape(tl.sum(act, axis=1), (16, 4)), axis=1)
                        out_base = out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs
                        if WRITE_ANCHORS:
                            is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                            eff_sc = tl.where(
                                is_anc,
                                1.0e6,
                                tl.where(p_cand, tl.minimum(page_sc, 1.0e5), float("-inf")),
                            )
                            tl.store(out_base, eff_sc, mask=p_valid)
                        else:
                            tl.store(out_base, page_sc, mask=p_cand)
        else:
            # Optimized GGML Q4_0 (INT4) keys: coalesced [64, 4] FP16 scale load + vectorized uint8
            # nibble shifts + native FP16 TensorCore `tl.dot` (FP32 accumulate, 2x-4x faster than TF32!)
            j64 = tl.arange(0, 64)
            b4 = tl.arange(0, 4)
            blk = j64 >> 4
            in_blk = j64 & 15
            d_lo = (blk << 5) + in_blk
            d_hi = d_lo + 16
            q_lo_f16 = tl.trans(
                tl.load(
                    q_bg + h16[:, None] * sq_r + d_lo[None, :] * sq_d,
                    mask=h_mask[:, None],
                    other=0.0,
                ).to(tl.float16)
            )
            q_hi_f16 = tl.trans(
                tl.load(
                    q_bg + h16[:, None] * sq_r + d_hi[None, :] * sq_d,
                    mask=h_mask[:, None],
                    other=0.0,
                ).to(tl.float16)
            )
            for sub_t in tl.static_range(0, TILES_PER_CTA):
                p0 = cta_p0 + sub_t * 16
                if WRITE_ANCHORS or ((p0 < mid_end) and (p0 + 16 > sink_p)):
                    p_offs = p0 + tl.arange(0, 16)
                    p_valid = p_offs < num_pages
                    p_cand = (p_offs >= sink_p) & (p_offs < mid_end)
                    if WRITE_ANCHORS and ((p0 >= mid_end) or (p0 + 16 <= sink_p)):
                        is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                        tl.store(
                            out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs,
                            tl.where(is_anc, 1.0e6, float("-inf")),
                            mask=p_valid,
                        )
                    else:
                        u_p_glob = p0 + (u_offs >> 2)
                        u_sub = u_offs & 3
                        u_cand = (u_p_glob >= sink_p) & (u_p_glob < mid_end)
                        if IS_PAGED:
                            phys_u = tl.load(
                                bt_ptr + b * bt_stride + u_p_glob, mask=u_cand, other=0
                            ).to(tl.int64)
                            row_base_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                            row_base_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                        else:
                            u_glob = (u_p_glob * 4 + u_sub).to(tl.int64)
                            row_base_d = b * sd_0 + g * sd_1 + u_glob * sd_2
                            row_base_s = b * ss_0 + g * ss_1 + u_glob * ss_2
                        packed = tl.load(
                            idx_data_ptr + row_base_d[:, None] + j64[None, :] * sd_d,
                            mask=u_cand[:, None],
                            other=0,
                        )
                        s_4 = tl.load(
                            idx_scale_ptr + row_base_s[:, None] + b4[None, :] * ss_d,
                            mask=u_cand[:, None],
                            other=0.0,
                        ).to(tl.float16)
                        s_64 = tl.reshape(tl.broadcast_to(s_4[:, :, None], (64, 4, 16)), (64, 64))
                        k_lo = (((packed & 0x0F).to(tl.int8) - 8).to(tl.float16)) * s_64
                        dots = tl.dot(k_lo, q_lo_f16)
                        k_hi = (((packed >> 4).to(tl.int8) - 8).to(tl.float16)) * s_64
                        dots = (dots + tl.dot(k_hi, q_hi_f16)) * IDX_SM_SCALE
                        act = tl.maximum(dots, 0.0) * w_16[None, :]
                        page_sc = tl.max(tl.reshape(tl.sum(act, axis=1), (16, 4)), axis=1)
                        out_base = out_scores_ptr + (b * 2 + g) * scores_stride_g + p_offs
                        if WRITE_ANCHORS:
                            is_anc = p_valid & ((p_offs < sink_p) | (p_offs >= tail_start))
                            eff_sc = tl.where(
                                is_anc,
                                1.0e6,
                                tl.where(p_cand, tl.minimum(page_sc, 1.0e5), float("-inf")),
                            )
                            tl.store(out_base, eff_sc, mask=p_valid)
                        else:
                            tl.store(out_base, page_sc, mask=p_cand)

    # ==========================================================================
    # Kernel 3: Active-Range 4-Pass IEEE-754 Radix Top-K + `sel_blk64_cnt`
    # ==========================================================================

    @triton.jit
    def _triton_nope_decode_radix_topk_kernel(
        seq_lens_ptr,
        plan_buf_ptr,
        page_scores_ptr,
        sel_logical_ptr,
        sel_blk64_cnt_ptr,
        scores_stride_g,
        sel_stride_b,
        sel_stride_g,
        max_blk64,
        ENABLE_CMP: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Single-CTA bit-exact 32-bit IEEE-754 radix top-k over `[sink_p, mid_end)` + rem64 count."""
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
        mid_end = tl.load(plan_buf_ptr + p_base + 7)
        tail_start = num_pages - tail_p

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
        k_dyn = tl.maximum(0, k_active - out_base_dyn)
        cand_start = sink_p
        cand_end = mid_end
        cand_cnt = tl.maximum(0, cand_end - cand_start)

        sc_base = (b * 2 + g) * scores_stride_g
        offs = tl.arange(0, BLOCK_R)
        bins = tl.arange(0, 256)

        if (k_dyn > 0) and (cand_cnt > 0):
            if k_dyn >= cand_cnt:
                for start in range(cand_start, cand_end, BLOCK_R):
                    c = start + offs
                    m = c < cand_end
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + (c - cand_start),
                        c,
                        mask=m,
                    )
            else:
                # 3-pass 24-bit IEEE-754 radix threshold (15-bit mantissa = 3e-5 rel. prec.) over active range:
                rem_k = k_dyn
                prefix = tl.zeros((), dtype=tl.uint32)

                for pass_i in tl.static_range(0, 3):
                    shift = 24 - pass_i * 8
                    hist = tl.zeros((256,), dtype=tl.int32)
                    for start in range(cand_start, cand_end, BLOCK_R):
                        p = start + offs
                        m = p < cand_end
                        val = tl.load(page_scores_ptr + sc_base + p, mask=m, other=0.0)
                        bits = val.to(tl.uint32, bitcast=True)
                        ord_u = bits ^ tl.where(
                            (bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000
                        )
                        if pass_i == 0:
                            match = m
                        elif pass_i == 1:
                            match = m & ((ord_u & 0xFF000000) == prefix)
                        else:
                            match = m & ((ord_u & 0xFFFF0000) == prefix)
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

                thresh24 = prefix >> 8
                eq_rem = rem_k
                emitted = 0

                for start in range(cand_start, cand_end, BLOCK_R):
                    p = start + offs
                    m = p < cand_end
                    val = tl.load(page_scores_ptr + sc_base + p, mask=m, other=0.0)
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
                    tl.store(
                        sel_logical_ptr + sel_base + out_base_dyn + pos,
                        p,
                        mask=valid_w,
                    )
                    emitted += tl.sum(t_i, axis=0)
                    eq_rem = tl.maximum(0, eq_rem - tl.sum(take_eq.to(tl.int32), axis=0))

        # 2. Fused `sel_blk64_cnt` counting for parallel `cmp` branch (zero extra launch!):
        if ENABLE_CMP:
            n_full_blk64 = s_len // 64
            if n_full_blk64 > 0:
                cnt_base = (b * 2 + g) * max_blk64
                for start in range(0, n_full_blk64, BLOCK_R):
                    idx = start + offs
                    tl.store(sel_blk64_cnt_ptr + cnt_base + idx, 0, mask=idx < n_full_blk64)
                tl.debug_barrier()

                r_offs = tl.arange(0, 64)
                for r0 in range(0, k_active, 64):
                    r = r0 + r_offs
                    m_r = r < k_active
                    log_p = tl.load(sel_logical_ptr + sel_base + r, mask=m_r, other=-1).to(tl.int32)
                    blk64 = log_p >> 2
                    m_v = m_r & (log_p >= 0) & (blk64 < n_full_blk64)
                    safe_blk64 = tl.where(m_v, blk64, 0)
                    tl.atomic_add(sel_blk64_cnt_ptr + cnt_base + safe_blk64, 1, mask=m_v)

    # ==========================================================================
    # Kernel 4: Zero-Gather Split-K Paged/Contiguous `slc` || Quantized `cmp`
    # ==========================================================================

    @triton.jit
    def _triton_nope_decode_splitk_kernel(
        q_ptr,
        sq_b,
        sq_h,
        sq_d,
        k_ptr,
        v_ptr,
        sk_0,
        sk_1,
        sk_2,
        sk_3,
        sv_0,
        sv_1,
        sv_2,
        sv_3,
        bt_ptr,
        bt_stride,
        seq_lens_ptr,
        plan_buf_ptr,
        sel_logical_ptr,
        sel_stride_b,
        sel_stride_g,
        part_o_ptr,
        part_lse_ptr,
        part_max_ptr,
        sel_blk64_cnt_ptr,
        blk64_k_data_ptr,
        sbkd_0,
        sbkd_1,
        sbkd_2,
        sbkd_d,
        blk64_k_scale_ptr,
        sbks_0,
        sbks_1,
        sbks_2,
        sbks_d,
        blk64_v_data_ptr,
        sbvd_0,
        sbvd_1,
        sbvd_2,
        sbvd_d,
        blk64_v_scale_ptr,
        sbvs_0,
        sbvs_1,
        sbvs_2,
        sbvs_d,
        blk64_ek_ptr,
        sbek_0,
        sbek_1,
        sbek_2,
        alpha_cmp_ptr,
        cmp_part_o_ptr,
        cmp_part_lse_ptr,
        cmp_part_nrem_ptr,
        max_blk64,
        NUM_SPLITS: tl.constexpr,
        CMP_SPLITS: tl.constexpr,
        IS_PAGED: tl.constexpr,
        ENABLE_CMP: tl.constexpr,
        BG_V2: tl.constexpr,
        WRITE_PART_MAX: tl.constexpr,
        IS_ONLINE_LSE: tl.constexpr,
        CACHE_MODE: tl.constexpr,
        SM_SCALE: tl.constexpr,
        SM_SCALE_LOG2: tl.constexpr,
        LN2: tl.constexpr,
        INV_D2: tl.constexpr,
        VAR_SCALE: tl.constexpr,
        USE_REM_CAP: tl.constexpr,
    ):
        """Super-grid Split-K running zero-gather 4-page-packed `slc` & quantized dyadic `cmp` in parallel."""
        b = tl.program_id(0)
        g = tl.program_id(1)
        raw_sid = tl.program_id(2)

        s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        p_base = b * 8
        is_sparse = tl.load(plan_buf_ptr + p_base + 0)

        h_offs = tl.arange(0, 16)
        d128 = tl.arange(0, 128)
        hq_offs = g * 16 + h_offs

        # ----------------------------------------------------------------------
        # Branch A: Zero-Gather 4-Page-Packed (`64` KV tok/step) Split-K `slc`
        # ----------------------------------------------------------------------
        if raw_sid < NUM_SPLITS:
            split_id = raw_sid
            k_active = tl.load(plan_buf_ptr + p_base + 3)
            lse_out_base = ((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs
            o_out_base = (
                (((b * 2 + g) * NUM_SPLITS + split_id) * 16 + h_offs[:, None]) * 128
                + d128[None, :]
            )

            if (s_len <= 0) or (k_active <= 0):
                tl.store(part_lse_ptr + lse_out_base, float("-inf"))
                if WRITE_PART_MAX:
                    tl.store(part_max_ptr + lse_out_base, float("-inf"))
                return

            pages_per_split = (k_active + NUM_SPLITS - 1) // NUM_SPLITS
            r0 = split_id * pages_per_split
            r1 = tl.minimum(r0 + pages_per_split, k_active)
            if r0 >= r1:
                tl.store(part_lse_ptr + lse_out_base, float("-inf"))
                if WRITE_PART_MAX:
                    tl.store(part_max_ptr + lse_out_base, float("-inf"))
                return

            q_bf16 = tl.load(
                q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d128[None, :] * sq_d
            ).to(tl.bfloat16)

            num_pages = (s_len + 15) // 16
            k_offs = tl.arange(0, 64)
            slot_p = k_offs >> 4
            intra = k_offs & 15
            sel_base = b * sel_stride_b + g * sel_stride_g

            m_i = tl.full((16,), float("-inf"), dtype=tl.float32)
            l_i = tl.zeros((16,), dtype=tl.float32)
            acc = tl.zeros((16, 128), dtype=tl.float32)

            for r in range(r0, r1, 4):
                p_pos = r + slot_p
                in_r = p_pos < r1
                if is_sparse == 0:
                    log_p = p_pos
                else:
                    log_p = tl.load(sel_logical_ptr + sel_base + p_pos, mask=in_r, other=-1).to(
                        tl.int32
                    )
                p_ok = in_r & (log_p >= 0) & (log_p < num_pages)
                k_glob = log_p * 16 + intra
                k_valid = p_ok & (k_glob < s_len)

                if IS_PAGED:
                    phys = tl.load(bt_ptr + b * bt_stride + log_p, mask=p_ok, other=0).to(tl.int64)
                    k_tile = tl.load(
                        k_ptr
                        + phys[:, None] * sk_0
                        + g * sk_1
                        + intra[:, None] * sk_2
                        + d128[None, :] * sk_3,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    v_tile = tl.load(
                        v_ptr
                        + phys[:, None] * sv_0
                        + g * sv_1
                        + intra[:, None] * sv_2
                        + d128[None, :] * sv_3,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                else:
                    k_tile = tl.load(
                        k_ptr
                        + b * sk_0
                        + g * sk_1
                        + k_glob[:, None].to(tl.int64) * sk_2
                        + d128[None, :] * sk_3,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    v_tile = tl.load(
                        v_ptr
                        + b * sv_0
                        + g * sv_1
                        + k_glob[:, None].to(tl.int64) * sv_2
                        + d128[None, :] * sv_3,
                        mask=k_valid[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)

                qk = tl.dot(q_bf16, tl.trans(k_tile)).to(tl.float32) * SM_SCALE_LOG2
                qk = tl.where(k_valid[None, :], qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
                alpha = tl.where(m_i > -1.0e30, tl.math.exp2(m_i - m_safe), 0.0)
                p_exp = tl.where(qk > -1.0e30, tl.math.exp2(qk - m_safe[:, None]), 0.0)

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_tile).to(tl.float32)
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
            if WRITE_PART_MAX:
                max_part = tl.where(has_val, m_i * LN2, float("-inf"))
                tl.store(part_max_ptr + lse_out_base, max_part)
            return

        # ----------------------------------------------------------------------
        # Branch B: Parallel Quantized Dyadic `2^m` Background Summary (`cmp`)
        # ----------------------------------------------------------------------
        if (not ENABLE_CMP) or (is_sparse == 0) or (s_len <= 0):
            return

        cmp_sid = raw_sid - NUM_SPLITS
        lse_out_base = ((b * 2 + g) * CMP_SPLITS + cmp_sid) * 16 + h_offs
        o_out_row_base = ((b * 2 + g) * CMP_SPLITS + cmp_sid) * 16 + h_offs[:, None]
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

        if IS_ONLINE_LSE and (not BG_V2):
            alpha_h = tl.load(alpha_cmp_ptr + hq_offs).to(tl.float32)
        else:
            alpha_h = tl.full((16,), 1.0, dtype=tl.float32)

        cnt_base = (b * 2 + g) * max_blk64
        t_offs = tl.arange(0, 16)

        m_c = tl.full((16,), float("-inf"), dtype=tl.float32)
        l_c = tl.zeros((16,), dtype=tl.float32)
        n_rem_sum = 0.0

        if (CACHE_MODE == 0) or (CACHE_MODE == 1):
            q_bf16 = tl.load(
                q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d128[None, :] * sq_d
            ).to(tl.bfloat16)
            if BG_V2:
                q_f32_row = q_bf16.to(tl.float32)
                q_norm_sq_d2 = tl.sum(q_f32_row * q_f32_row, axis=1) * INV_D2
            else:
                q_norm_sq_d2 = tl.zeros((16,), dtype=tl.float32)
            acc_c = tl.zeros((16, 128), dtype=tl.float32)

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
                    ek_sum = tl.zeros((16,), dtype=tl.float32)
                    for c in range(0, grp_m):
                        b64 = sup_ids * grp_m + c
                        m_b = has_any_rem & (b64 < n_full_blk64)
                        m2d = m_b[:, None]
                        if IS_PAGED:
                            idx0 = tl.load(
                                bt_ptr + b * bt_stride + b64 * 4 + 3, mask=m_b, other=0
                            ).to(tl.int64)
                            kb_d = idx0 * sbkd_0 + g * sbkd_1
                            kb_s = idx0 * sbks_0 + g * sbks_1
                            vb_d = idx0 * sbvd_0 + g * sbvd_1
                            vb_s = idx0 * sbvs_0 + g * sbvs_1
                            ek_b = idx0 * sbek_0 + g * sbek_1
                        else:
                            b64_i64 = b64.to(tl.int64)
                            kb_d = b * sbkd_0 + g * sbkd_1 + b64_i64 * sbkd_2
                            kb_s = b * sbks_0 + g * sbks_1 + b64_i64 * sbks_2
                            vb_d = b * sbvd_0 + g * sbvd_1 + b64_i64 * sbvd_2
                            vb_s = b * sbvs_0 + g * sbvs_1 + b64_i64 * sbvs_2
                            ek_b = b * sbek_0 + g * sbek_1 + b64_i64 * sbek_2

                        kv_raw = tl.load(
                            blk64_k_data_ptr + kb_d[:, None] + d128[None, :] * sbkd_d,
                            mask=m2d,
                            other=0.0,
                        ).to(tl.float32)
                        vv_raw = tl.load(
                            blk64_v_data_ptr + vb_d[:, None] + d128[None, :] * sbvd_d,
                            mask=m2d,
                            other=0.0,
                        ).to(tl.float32)
                        if CACHE_MODE == 1:
                            ks = tl.load(blk64_k_scale_ptr + kb_s, mask=m_b, other=0.0).to(tl.float32)
                            vs = tl.load(blk64_v_scale_ptr + vb_s, mask=m_b, other=0.0).to(tl.float32)
                            kv_raw = kv_raw * ks[:, None]
                            vv_raw = vv_raw * vs[:, None]
                        if BG_V2:
                            ek_sum += tl.load(blk64_ek_ptr + ek_b, mask=m_b, other=0.0).to(tl.float32)
                        k_sup += kv_raw
                        v_sup += vv_raw

                    inv_nb = tl.where(has_any_rem, 1.0 / tl.maximum(valid_sub_cnt, 1.0), 0.0)
                    k_mean_f = k_sup * inv_nb[:, None]
                    k_sup_bf16 = k_mean_f.to(tl.bfloat16)
                    v_sup_bf16 = (v_sup * inv_nb[:, None]).to(tl.bfloat16)

                    raw_dots = tl.dot(q_bf16, tl.trans(k_sup_bf16)).to(tl.float32) * SM_SCALE
                    log_nrem = tl.log(tl.maximum(n_rem_f, 1.0))
                    if BG_V2:
                        ek_sup = ek_sum * inv_nb
                        k_norm_sq = tl.sum(k_mean_f * k_mean_f, axis=1)
                        k_var_tr = tl.maximum(0.0, ek_sup - k_norm_sq)
                        var_term = VAR_SCALE * q_norm_sq_d2[:, None] * k_var_tr[None, :]
                        log_n_row = log_nrem[None, :]
                        if USE_REM_CAP:
                            two_log_n = 2.0 * log_n_row
                            log_part = tl.where(
                                var_term <= two_log_n,
                                log_n_row + 0.5 * var_term,
                                tl.sqrt(tl.maximum(0.0, two_log_n * var_term)),
                            )
                        else:
                            log_part = log_n_row + 0.5 * var_term
                        sc = tl.where(has_any_rem[None, :], raw_dots + log_part, float("-inf"))
                    else:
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
            tl.store(cmp_part_o_ptr + o_out_row_base * 128 + d128[None, :], o_part)
            tl.store(cmp_part_nrem_ptr + nrem_out_idx, n_rem_sum)
        else:
            # Split-half (`lo` / `hi`) in-register 4-bit (`nvfp4` or `q4_0`) dyadic pooling!
            j64 = tl.arange(0, 64)
            if CACHE_MODE == 2:
                d_lo = j64 * 2
                d_hi = j64 * 2 + 1
                s_idx = j64 >> 3
            else:
                blk = j64 >> 4
                in_blk = j64 & 15
                d_lo = (blk << 5) + in_blk
                d_hi = d_lo + 16
                s_idx = blk

            q_lo = tl.load(
                q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_lo[None, :] * sq_d
            ).to(tl.bfloat16)
            q_hi = tl.load(
                q_ptr + b * sq_b + hq_offs[:, None] * sq_h + d_hi[None, :] * sq_d
            ).to(tl.bfloat16)
            if BG_V2:
                q_lo_f = q_lo.to(tl.float32)
                q_hi_f = q_hi.to(tl.float32)
                q_norm_sq_d2 = (tl.sum(q_lo_f * q_lo_f, axis=1) + tl.sum(q_hi_f * q_hi_f, axis=1)) * INV_D2
            else:
                q_norm_sq_d2 = tl.zeros((16,), dtype=tl.float32)
            acc_lo = tl.zeros((16, 64), dtype=tl.float32)
            acc_hi = tl.zeros((16, 64), dtype=tl.float32)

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

                    k_lo_s = tl.zeros((16, 64), dtype=tl.float32)
                    k_hi_s = tl.zeros((16, 64), dtype=tl.float32)
                    v_lo_s = tl.zeros((16, 64), dtype=tl.float32)
                    v_hi_s = tl.zeros((16, 64), dtype=tl.float32)
                    ek_sum = tl.zeros((16,), dtype=tl.float32)

                    for c in range(0, grp_m):
                        b64 = sup_ids * grp_m + c
                        m_b = has_any_rem & (b64 < n_full_blk64)
                        m2d = m_b[:, None]
                        if IS_PAGED:
                            idx0 = tl.load(
                                bt_ptr + b * bt_stride + b64 * 4 + 3, mask=m_b, other=0
                            ).to(tl.int64)
                            kb_d = idx0 * sbkd_0 + g * sbkd_1
                            kb_s = idx0 * sbks_0 + g * sbks_1
                            vb_d = idx0 * sbvd_0 + g * sbvd_1
                            vb_s = idx0 * sbvs_0 + g * sbvs_1
                            ek_b = idx0 * sbek_0 + g * sbek_1
                        else:
                            b64_i64 = b64.to(tl.int64)
                            kb_d = b * sbkd_0 + g * sbkd_1 + b64_i64 * sbkd_2
                            kb_s = b * sbks_0 + g * sbks_1 + b64_i64 * sbks_2
                            vb_d = b * sbvd_0 + g * sbvd_1 + b64_i64 * sbvd_2
                            vb_s = b * sbvs_0 + g * sbvs_1 + b64_i64 * sbvs_2
                            ek_b = b * sbek_0 + g * sbek_1 + b64_i64 * sbek_2

                        kp = tl.load(
                            blk64_k_data_ptr + kb_d[:, None] + j64[None, :] * sbkd_d,
                            mask=m2d,
                            other=0,
                        )
                        ks = tl.load(
                            blk64_k_scale_ptr + kb_s[:, None] + s_idx[None, :] * sbks_d,
                            mask=m2d,
                            other=0.0,
                        ).to(tl.float32)
                        vp = tl.load(
                            blk64_v_data_ptr + vb_d[:, None] + j64[None, :] * sbvd_d,
                            mask=m2d,
                            other=0,
                        )
                        vs = tl.load(
                            blk64_v_scale_ptr + vb_s[:, None] + s_idx[None, :] * sbvs_d,
                            mask=m2d,
                            other=0.0,
                        ).to(tl.float32)
                        if BG_V2:
                            ek_sum += tl.load(blk64_ek_ptr + ek_b, mask=m_b, other=0.0).to(tl.float32)

                        if CACHE_MODE == 2:
                            kp_u = kp.to(tl.uint32)
                            vp_u = vp.to(tl.uint32)
                            k_lo_s += _fp4_e2m1_nibble_to_fp32(kp_u & 0x0F) * ks
                            k_hi_s += _fp4_e2m1_nibble_to_fp32((kp_u >> 4) & 0x0F) * ks
                            v_lo_s += _fp4_e2m1_nibble_to_fp32(vp_u & 0x0F) * vs
                            v_hi_s += _fp4_e2m1_nibble_to_fp32((vp_u >> 4) & 0x0F) * vs
                        else:
                            k_lo_s += ((kp & 0x0F).to(tl.float32) - 8.0) * ks
                            k_hi_s += ((kp >> 4).to(tl.float32) - 8.0) * ks
                            v_lo_s += ((vp & 0x0F).to(tl.float32) - 8.0) * vs
                            v_hi_s += ((vp >> 4).to(tl.float32) - 8.0) * vs

                    inv_nb = tl.where(has_any_rem, 1.0 / tl.maximum(valid_sub_cnt, 1.0), 0.0)
                    k_lo_m = k_lo_s * inv_nb[:, None]
                    k_hi_m = k_hi_s * inv_nb[:, None]
                    k_lo_b = k_lo_m.to(tl.bfloat16)
                    k_hi_b = k_hi_m.to(tl.bfloat16)
                    v_lo_b = (v_lo_s * inv_nb[:, None]).to(tl.bfloat16)
                    v_hi_b = (v_hi_s * inv_nb[:, None]).to(tl.bfloat16)

                    raw_dots = (
                        tl.dot(q_lo, tl.trans(k_lo_b)).to(tl.float32)
                        + tl.dot(q_hi, tl.trans(k_hi_b)).to(tl.float32)
                    ) * SM_SCALE
                    log_nrem = tl.log(tl.maximum(n_rem_f, 1.0))
                    if BG_V2:
                        ek_sup = ek_sum * inv_nb
                        k_norm_sq = tl.sum(k_lo_m * k_lo_m, axis=1) + tl.sum(k_hi_m * k_hi_m, axis=1)
                        k_var_tr = tl.maximum(0.0, ek_sup - k_norm_sq)
                        var_term = VAR_SCALE * q_norm_sq_d2[:, None] * k_var_tr[None, :]
                        log_n_row = log_nrem[None, :]
                        if USE_REM_CAP:
                            two_log_n = 2.0 * log_n_row
                            log_part = tl.where(
                                var_term <= two_log_n,
                                log_n_row + 0.5 * var_term,
                                tl.sqrt(tl.maximum(0.0, two_log_n * var_term)),
                            )
                        else:
                            log_part = log_n_row + 0.5 * var_term
                        sc = tl.where(has_any_rem[None, :], raw_dots + log_part, float("-inf"))
                    else:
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
                    p_bf16 = p_exp.to(tl.bfloat16)
                    l_c = l_c * a_old + tl.sum(p_exp, axis=1)
                    acc_lo = acc_lo * a_old[:, None] + tl.dot(p_bf16, v_lo_b).to(tl.float32)
                    acc_hi = acc_hi * a_old[:, None] + tl.dot(p_bf16, v_hi_b).to(tl.float32)
                    m_c = m_new

            has_c = l_c > 0.0
            lse_part = tl.where(has_c, m_c + tl.log(tl.where(has_c, l_c, 1.0)), float("-inf"))
            inv_lc = tl.where(has_c, 1.0 / tl.where(has_c, l_c, 1.0), 0.0)
            tl.store(cmp_part_lse_ptr + lse_out_base, lse_part)
            tl.store(
                cmp_part_o_ptr + o_out_row_base * 128 + d_lo[None, :],
                (acc_lo * inv_lc[:, None]).to(tl.float16),
            )
            tl.store(
                cmp_part_o_ptr + o_out_row_base * 128 + d_hi[None, :],
                (acc_hi * inv_lc[:, None]).to(tl.float16),
            )
            tl.store(cmp_part_nrem_ptr + nrem_out_idx, n_rem_sum)

    # ==========================================================================
    # Kernel 5: Split-K `slc` Combine + Online-LSE / NSA-Sigmoid Final Merge
    # ==========================================================================

    @triton.jit
    def _triton_nope_decode_combine_and_fuse_kernel(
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
        part_max_ptr,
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
        lse_out_ptr,
        sl_b,
        sl_h,
        NUM_SPLITS: tl.constexpr,
        CMP_SPLITS: tl.constexpr,
        ENABLE_CMP: tl.constexpr,
        BG_V2: tl.constexpr,
        IS_ONLINE_LSE: tl.constexpr,
        WRITE_LSE: tl.constexpr,
        TAU_SHARP: tl.constexpr,
        INV_MARGIN_SHARP: tl.constexpr,
        USE_HORIZON_CAP: tl.constexpr,
        MERGE_BIAS: tl.constexpr,
    ):
        """Per-Q-head `(B, 32)` Split-K `slc` combine + optional Online-LSE (`v1` or `v2`) merge."""
        b = tl.program_id(0)
        hq = tl.program_id(1)
        g = hq >> 4
        h = hq & 15

        d128 = tl.arange(0, 128)
        out_ptrs = out_ptr + b * so_b + hq * so_h + d128 * so_d

        s_len = tl.load(seq_lens_ptr + b).to(tl.int32)
        if s_len <= 0:
            tl.store(out_ptrs, tl.zeros((128,), dtype=tl.bfloat16))
            if WRITE_LSE:
                tl.store(lse_out_ptr + b * sl_b + hq * sl_h, float("-inf"))
            return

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
        if WRITE_LSE:
            tl.store(lse_out_ptr + b * sl_b + hq * sl_h, lse_slc)

        o_ptrs = (
            (((b * 2 + g) * NUM_SPLITS + s_offs[:, None]) * 16 + h) * 128 + d128[None, :]
        )
        o_mat = tl.load(part_o_ptr + o_ptrs, mask=(lse_s > -1.0e30)[:, None], other=0.0).to(
            tl.float32
        )
        inv_l = tl.where(has_val, 1.0 / tl.where(has_val, l_tot, 1.0), 0.0)
        u_slc = tl.sum(w_s[:, None] * o_mat, axis=0) * inv_l

        p_base = b * 8
        is_sparse = tl.load(plan_buf_ptr + p_base + 0)
        if (not ENABLE_CMP) or (is_sparse == 0):
            tl.store(out_ptrs, u_slc.to(tl.bfloat16))
            return

        if BG_V2:
            max_s = tl.load(part_max_ptr + lse_base + s_offs * 16)
            max_slc = tl.max(max_s, axis=0)
            p_max = tl.exp(tl.minimum(max_slc - lse_slc, 0.0))
            g_ent = tl.minimum(tl.maximum((TAU_SHARP - p_max) * INV_MARGIN_SHARP, 0.0), 1.0)
            if g_ent <= 0.0:
                tl.store(out_ptrs, u_slc.to(tl.bfloat16))
                return
        else:
            g_ent = 1.0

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
            (((b * 2 + g) * CMP_SPLITS + c_offs[:, None]) * 16 + h) * 128 + d128[None, :]
        )
        co_mat = tl.load(
            cmp_part_o_ptr + co_ptrs, mask=(clse_s > -1.0e30)[:, None], other=0.0
        ).to(tl.float32)
        inv_cl = tl.where(has_rem, 1.0 / tl.where(has_rem, cl_tot, 1.0), 0.0)
        u_cmp = tl.sum(cw_s[:, None] * co_mat, axis=0) * inv_cl

        if BG_V2:
            if USE_HORIZON_CAP:
                slc_cap = tl.load(plan_buf_ptr + p_base + 6).to(tl.float32)
                scale_rem = tl.minimum(1.0, slc_cap / tl.maximum(1.0, total_n_rem))
                log_scale_rem = tl.log(tl.maximum(scale_rem, 1.0e-12))
            else:
                log_scale_rem = 0.0
            merge_logit = lse_cmp + log_scale_rem + MERGE_BIAS - lse_slc
            lam_bg = tl.where(has_rem, g_ent * tl.sigmoid(merge_logit), 0.0)
            u_fused = tl.where(lam_bg > 0.0, (1.0 - lam_bg) * u_slc + lam_bg * u_cmp, u_slc)
            tl.store(out_ptrs, u_fused.to(tl.bfloat16))
            return

        q_f = tl.load(q_ptr + b * sq_b + hq * sq_h + d128 * sq_d).to(tl.float32)
        g_f = tl.load(g_ptr + b * sg_b + hq * sg_h + d128 * sg_d).to(tl.float32)
        w_ptrs = hq * 128 + d128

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

    # ==========================================================================
    # Kernel 6: Fused 4-Bit/FP8/BF16 Paged/Contiguous Prefill Tile-Max Scorer
    # ==========================================================================

    @triton.jit
    def _triton_score_prefill_tiles_p16_quant_kernel(
        q_ptr,
        sq_bg,
        sq_hr,
        sq_t,
        sq_d,
        idx_data_ptr,
        sd_0,
        sd_1,
        sd_2,
        sd_d,
        idx_scale_ptr,
        ss_0,
        ss_1,
        ss_2,
        ss_d,
        bt_ptr,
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
        H_KV: tl.constexpr,
        H_R: tl.constexpr,
        HAS_HEAD_W: tl.constexpr,
        CACHE_MODE: tl.constexpr,
        IS_PAGED: tl.constexpr,
        SM_SCALE: tl.constexpr,
    ):
        """Fused Triton in-register 4-bit/FP8/BF16 `4x4 -> P=16` prefill tile-max scorer."""
        bg = tl.program_id(0)
        r = tl.program_id(1)
        p_chunk = tl.program_id(2)

        b = bg // H_KV
        g = bg % H_KV

        t_tile_start = (qt_start + r) * 16
        t_tile_last = tl.minimum(q_offset + q_len - 1, t_tile_start + 15)
        max_completed_p = t_tile_last // 16
        p_cta_start = p_chunk * p_per_cta
        if (t_tile_last < q_offset) or (p_cta_start >= max_completed_p) or (p_cta_start >= num_pages):
            return
        p_cta_end = tl.minimum(tl.minimum(p_cta_start + p_per_cta, max_completed_p), num_pages)

        BLOCK_M: tl.constexpr = 16 * H_R
        m_offs = tl.arange(0, BLOCK_M)
        tok_in_m = m_offs // H_R
        hr_in_m = m_offs % H_R
        t_glob_m = t_tile_start + tok_in_m
        t_loc_m = t_glob_m - q_offset
        m_valid = (t_loc_m >= 0) & (t_loc_m < q_len)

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

        q_row_base = q_ptr + bg * sq_bg + hr_in_m[:, None] * sq_hr + t_loc_m[:, None] * sq_t

        if (CACHE_MODE == 0) or (CACHE_MODE == 1):
            d128 = tl.arange(0, 128)
            q_tile = tl.load(
                q_row_base + d128[None, :] * sq_d, mask=m_valid[:, None], other=0.0
            ).to(tl.float32)
            for p0 in range(p_cta_start, p_cta_end, 16):
                u_p_glob = p0 + (u_local >> 2)
                u_sub = u_local & 3
                u_idx = p0 * 4 + u_local
                u_valid = (u_idx < u_len) & (u_p_glob < p_cta_end)
                if IS_PAGED:
                    phys_u = tl.load(bt_ptr + u_p_glob, mask=u_valid, other=0).to(tl.int64)
                    rb_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                    rb_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                else:
                    u64 = u_idx.to(tl.int64)
                    rb_d = b * sd_0 + g * sd_1 + u64 * sd_2
                    rb_s = b * ss_0 + g * ss_1 + u64 * ss_2

                k_tile = tl.load(
                    idx_data_ptr + rb_d[:, None] + d128[None, :] * sd_d,
                    mask=u_valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                if CACHE_MODE == 1:
                    s_u = tl.load(idx_scale_ptr + rb_s, mask=u_valid, other=0.0).to(tl.float32)
                    k_tile = k_tile * s_u[:, None]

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
                tl.store(out_row_base + p_idx * so_p, tl.max(s_page, axis=0), mask=p_idx < p_cta_end)
        elif CACHE_MODE == 2:
            j64 = tl.arange(0, 64)
            g8 = tl.arange(0, 8)
            d_lo = j64 * 2
            d_hi = j64 * 2 + 1

            q_lo = tl.load(
                q_row_base + d_lo[None, :] * sq_d, mask=m_valid[:, None], other=0.0
            ).to(tl.float32)
            q_hi = tl.load(
                q_row_base + d_hi[None, :] * sq_d, mask=m_valid[:, None], other=0.0
            ).to(tl.float32)

            for p0 in range(p_cta_start, p_cta_end, 16):
                u_p_glob = p0 + (u_local >> 2)
                u_sub = u_local & 3
                u_idx = p0 * 4 + u_local
                u_valid = (u_idx < u_len) & (u_p_glob < p_cta_end)
                if IS_PAGED:
                    phys_u = tl.load(bt_ptr + u_p_glob, mask=u_valid, other=0).to(tl.int64)
                    rb_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                    rb_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                else:
                    u64 = u_idx.to(tl.int64)
                    rb_d = b * sd_0 + g * sd_1 + u64 * sd_2
                    rb_s = b * ss_0 + g * ss_1 + u64 * ss_2

                packed = tl.load(
                    idx_data_ptr + rb_d[:, None] + j64[None, :] * sd_d,
                    mask=u_valid[:, None],
                    other=0,
                ).to(tl.uint32)
                s_8 = tl.load(
                    idx_scale_ptr + rb_s[:, None] + g8[None, :] * ss_d,
                    mask=u_valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                s_val = tl.reshape(tl.broadcast_to(s_8[:, :, None], (64, 8, 8)), (64, 64))
                k_lo = _fp4_e2m1_nibble_to_fp32(packed & 0x0F) * s_val
                dots = tl.dot(q_lo, tl.trans(k_lo), input_precision="tf32")
                k_hi = _fp4_e2m1_nibble_to_fp32((packed >> 4) & 0x0F) * s_val
                dots = (dots + tl.dot(q_hi, tl.trans(k_hi), input_precision="tf32")) * SM_SCALE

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
                tl.store(out_row_base + p_idx * so_p, tl.max(s_page, axis=0), mask=p_idx < p_cta_end)
        else:
            # Optimized CACHE_MODE == 3 (GGML Q4_0 INT4): coalesced [64, 4] FP16 scale load +
            # vectorized uint8 nibble shifts + native FP16 TensorCore `tl.dot` (FP32 accumulate!)
            j64 = tl.arange(0, 64)
            b4 = tl.arange(0, 4)
            blk = j64 >> 4
            in_blk = j64 & 15
            d_lo = (blk << 5) + in_blk
            d_hi = d_lo + 16

            q_lo_f16 = tl.load(
                q_row_base + d_lo[None, :] * sq_d, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)
            q_hi_f16 = tl.load(
                q_row_base + d_hi[None, :] * sq_d, mask=m_valid[:, None], other=0.0
            ).to(tl.float16)

            for p0 in range(p_cta_start, p_cta_end, 16):
                u_p_glob = p0 + (u_local >> 2)
                u_sub = u_local & 3
                u_idx = p0 * 4 + u_local
                u_valid = (u_idx < u_len) & (u_p_glob < p_cta_end)
                if IS_PAGED:
                    phys_u = tl.load(bt_ptr + u_p_glob, mask=u_valid, other=0).to(tl.int64)
                    rb_d = phys_u * sd_0 + g * sd_1 + u_sub * sd_2
                    rb_s = phys_u * ss_0 + g * ss_1 + u_sub * ss_2
                else:
                    u64 = u_idx.to(tl.int64)
                    rb_d = b * sd_0 + g * sd_1 + u64 * sd_2
                    rb_s = b * ss_0 + g * ss_1 + u64 * ss_2

                packed = tl.load(
                    idx_data_ptr + rb_d[:, None] + j64[None, :] * sd_d,
                    mask=u_valid[:, None],
                    other=0,
                )
                s_4 = tl.load(
                    idx_scale_ptr + rb_s[:, None] + b4[None, :] * ss_d,
                    mask=u_valid[:, None],
                    other=0.0,
                ).to(tl.float16)
                s_64 = tl.reshape(tl.broadcast_to(s_4[:, :, None], (64, 4, 16)), (64, 64))
                k_lo = (((packed & 0x0F).to(tl.int8) - 8).to(tl.float16)) * s_64
                dots = tl.dot(q_lo_f16, tl.trans(k_lo))
                k_hi = (((packed >> 4).to(tl.int8) - 8).to(tl.float16)) * s_64
                dots = (dots + tl.dot(q_hi_f16, tl.trans(k_hi))) * SM_SCALE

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
                tl.store(out_row_base + p_idx * so_p, tl.max(s_page, axis=0), mask=p_idx < p_cta_end)

    # ==========================================================================
    # Kernel 7: Zero-Host-Sync Fused `slot_mapping` & Contiguous Sub4 Builders
    # ==========================================================================

    @triton.jit
    def _triton_update_subblock4_from_slot_mapping_kernel(
        k_idx_raw_ptr,
        ski_t,
        ski_g,
        ski_d,
        slot_mapping_ptr,
        k_norm_w_ptr,
        idx_partial_ptr,
        sip_p,
        sip_g,
        sip_d,
        idx_data_ptr,
        sid_p,
        sid_g,
        sid_u,
        sid_d,
        idx_scale_ptr,
        sis_p,
        sis_g,
        sis_u,
        sis_d,
        blk64_tag_ptr,
        n_tok,
        HAS_BLK64_TAG: tl.constexpr,
        CACHE_MODE: tl.constexpr,
        BLOCK_TOK: tl.constexpr,
        NORM_EPS: tl.constexpr,
    ):
        """Zero-host-sync fused 4-token linear-mean + (1+w) k_norm + 4-bit/FP8/BF16 cache builder.

        Replaces `torch.unique(..., return_inverse=True)` + `scatter_reduce_` + `5x .item()`
        across all prefill, chunked-prefill, mixed-batch, and decode `slot_mapping` lengths.
        """
        pid_t = tl.program_id(0)
        g = tl.program_id(1)

        t_start = pid_t * BLOCK_TOK
        if t_start >= n_tok:
            return
        t_end = tl.minimum(t_start + BLOCK_TOK, n_tok)

        d128 = tl.arange(0, 128)
        kw = tl.load(k_norm_w_ptr + d128).to(tl.float32)
        zero64 = tl.zeros((), dtype=tl.int64)

        for i in range(t_start, t_end):
            i64 = i + zero64
            slot_i = tl.load(slot_mapping_ptr + i64).to(tl.int64)
            is_page_leader = slot_i >= 0
            if i > 0:
                prev_slot = tl.load(slot_mapping_ptr + (i64 - 1)).to(tl.int64)
                is_page_leader = is_page_leader & (~((prev_slot >= 0) & ((prev_slot >> 4) == (slot_i >> 4))))

            if is_page_leader:
                phys = slot_i >> 4
                cur_j = i
                has_more_in_page = cur_j < n_tok
                while has_more_in_page:
                    cj64 = cur_j + zero64
                    s_cur = tl.load(slot_mapping_ptr + cj64).to(tl.int64)
                    flat_key = s_cur >> 2
                    toff0 = (s_cur & 15).to(tl.int32)
                    sub = toff0 >> 2
                    intra0 = toff0 & 3
                    if HAS_BLK64_TAG:
                        if (g == 0) & (toff0 == 0):
                            tl.store(blk64_tag_ptr + phys * 3 + 0, -1)

                    sum_k = tl.load(
                        k_idx_raw_ptr + cj64 * ski_t + g * ski_g + d128 * ski_d
                    ).to(tl.float32)
                    cnt = 1
                    min_intra = intra0
                    max_intra = intra0

                    nxt_j = cur_j + 1
                    scan_sub = nxt_j < n_tok
                    while scan_sub:
                        nj64 = nxt_j + zero64
                        s_next = tl.load(slot_mapping_ptr + nj64).to(tl.int64)
                        same_sub = (s_next >= 0) & ((s_next >> 2) == flat_key)
                        if same_sub:
                            toff_n = (s_next & 15).to(tl.int32)
                            if HAS_BLK64_TAG:
                                if (g == 0) & (toff_n == 0):
                                    tl.store(blk64_tag_ptr + phys * 3 + 0, -1)
                            intra_n = toff_n & 3
                            min_intra = tl.minimum(min_intra, intra_n)
                            max_intra = tl.maximum(max_intra, intra_n)
                            sum_k += tl.load(
                                k_idx_raw_ptr + nj64 * ski_t + g * ski_g + d128 * ski_d
                            ).to(tl.float32)
                            cnt += 1
                            nxt_j += 1
                            scan_sub = nxt_j < n_tok
                        else:
                            scan_sub = False

                    part_ptrs = idx_partial_ptr + phys * sip_p + g * sip_g + d128 * sip_d
                    if min_intra > 0:
                        sum_k += tl.load(part_ptrs).to(tl.float32)
                        cnt += min_intra

                    if max_intra < 3:
                        tl.store(part_ptrs, sum_k.to(idx_partial_ptr.dtype.element_ty))

                    k_mean = sum_k / cnt.to(tl.float32)
                    rms_inv = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + NORM_EPS)
                    k_bar = k_mean * rms_inv * (1.0 + kw)
                    d_row_ptr = idx_data_ptr + phys * sid_p + g * sid_g + sub * sid_u
                    s_row_ptr = idx_scale_ptr + phys * sis_p + g * sis_g + sub * sis_u
                    _store_quant_vec128(k_bar, d_row_ptr, sid_d, s_row_ptr, sis_d, CACHE_MODE)

                    cur_j = nxt_j
                    if cur_j < n_tok:
                        s_peek = tl.load(slot_mapping_ptr + (cur_j + zero64)).to(tl.int64)
                        has_more_in_page = (s_peek >= 0) & ((s_peek >> 4) == phys)
                    else:
                        has_more_in_page = False

    @triton.jit
    def _triton_append_contiguous_subblock4_kernel(
        k_raw_ptr,
        skr_b,
        skr_g,
        skr_t,
        skr_d,
        tail_buf_ptr,
        stb_b,
        stb_g,
        stb_u,
        stb_d,
        k_norm_w_ptr,
        idx_data_ptr,
        sid_b,
        sid_g,
        sid_u,
        sid_d,
        idx_scale_ptr,
        sis_b,
        sis_g,
        sis_u,
        sis_d,
        tail_len,
        seq_add,
        u_base,
        n_commit,
        new_tail_len,
        CACHE_MODE: tl.constexpr,
        NORM_EPS: tl.constexpr,
    ):
        """Fused contiguous 4-token linear-mean + (1+w) k_norm + 4-bit/FP8/BF16 cache append."""
        pid_c = tl.program_id(0)
        bg = tl.program_id(1)
        b = bg >> 1
        g = bg & 1

        d128 = tl.arange(0, 128)
        k_bg_ptr = k_raw_ptr + b * skr_b + g * skr_g
        tb_bg_ptr = tail_buf_ptr + b * stb_b + g * stb_g
        zero64 = tl.zeros((), dtype=tl.int64)

        if pid_c < n_commit:
            sum_k = tl.zeros((128,), dtype=tl.float32)
            for s in tl.static_range(0, 4):
                v = pid_c * 4 + s
                if v < tail_len:
                    vec = tl.load(tb_bg_ptr + (v + zero64) * stb_u + d128 * stb_d).to(tl.float32)
                else:
                    t_idx = (v - tail_len) + zero64
                    vec = tl.load(k_bg_ptr + t_idx * skr_t + d128 * skr_d).to(tl.float32)
                sum_k += vec

            k_mean = sum_k * 0.25
            rms_inv = tl.rsqrt(tl.sum(k_mean * k_mean, axis=0) * (1.0 / 128.0) + NORM_EPS)
            kw = tl.load(k_norm_w_ptr + d128).to(tl.float32)
            k_bar = k_mean * rms_inv * (1.0 + kw)

            u_out = (u_base + pid_c) + zero64
            d_row_ptr = idx_data_ptr + b * sid_b + g * sid_g + u_out * sid_u
            s_row_ptr = idx_scale_ptr + b * sis_b + g * sis_g + u_out * sis_u
            _store_quant_vec128(k_bar, d_row_ptr, sid_d, s_row_ptr, sis_d, CACHE_MODE)

        # Only pid_c == 0 touches tail_buf_ptr (strictly after reading tail_buf_ptr for pid_c == 0):
        if (pid_c == 0) and (new_tail_len > 0):
            if n_commit == 0:
                for r_i in range(0, seq_add):
                    dst_u = (tail_len + r_i) + zero64
                    vec = tl.load(k_bg_ptr + (r_i + zero64) * skr_t + d128 * skr_d).to(tl.float32)
                    tl.store(tb_bg_ptr + dst_u * stb_u + d128 * stb_d, vec)
            else:
                src_start = seq_add - new_tail_len
                for r_i in range(0, new_tail_len):
                    src_t = (src_start + r_i) + zero64
                    vec = tl.load(k_bg_ptr + src_t * skr_t + d128 * skr_d).to(tl.float32)
                    tl.store(tb_bg_ptr + (r_i + zero64) * stb_u + d128 * stb_d, vec)

    @triton.jit
    def _triton_update_paged_bg_v2_blk64_kernel(
        k_pages_ptr,
        v_pages_ptr,
        sk_b,
        sk_g,
        sk_p,
        sk_d,
        sv_b,
        sv_g,
        sv_p,
        sv_d,
        bt_ptr,
        bt_stride,
        seq_lens_ptr,
        blk64_k_data_ptr,
        sbkd_p,
        sbkd_g,
        sbkd_d,
        blk64_k_scale_ptr,
        sbks_p,
        sbks_g,
        sbks_d,
        blk64_v_data_ptr,
        sbvd_p,
        sbvd_g,
        sbvd_d,
        blk64_v_scale_ptr,
        sbvs_p,
        sbvs_g,
        sbvs_d,
        blk64_ek_ptr,
        sbek_p,
        sbek_g,
        blk64_tag_ptr,
        CACHE_MODE: tl.constexpr,
    ):
        """Zero-host-sync incremental paged 64-token `(k_bar64, v_bar64, e_k64)` updater."""
        req_i = tl.program_id(0)
        b64 = tl.program_id(1)

        s_len = tl.load(seq_lens_ptr + req_i).to(tl.int32)
        if (b64 + 1) * 64 > s_len:
            return

        bt_row = bt_ptr + req_i * bt_stride + b64 * 4
        p0 = tl.load(bt_row + 0).to(tl.int32)
        p1 = tl.load(bt_row + 1).to(tl.int32)
        p2 = tl.load(bt_row + 2).to(tl.int32)
        p3 = tl.load(bt_row + 3).to(tl.int32)
        phys3 = p3.to(tl.int64)

        t0 = tl.load(blk64_tag_ptr + phys3 * 3 + 0).to(tl.int32)
        t1 = tl.load(blk64_tag_ptr + phys3 * 3 + 1).to(tl.int32)
        t2 = tl.load(blk64_tag_ptr + phys3 * 3 + 2).to(tl.int32)
        if (t0 == p0) & (t1 == p1) & (t2 == p2):
            return

        phys0 = p0.to(tl.int64)
        phys1 = p1.to(tl.int64)
        phys2 = p2.to(tl.int64)
        p16 = tl.arange(0, 16)
        d128 = tl.arange(0, 128)

        for g in tl.static_range(0, 2):
            acc_k = tl.zeros((128,), dtype=tl.float32)
            acc_v = tl.zeros((128,), dtype=tl.float32)
            acc_ek = 0.0
            for q_i in range(0, 4):
                pq = tl.where(
                    q_i == 0,
                    phys0,
                    tl.where(q_i == 1, phys1, tl.where(q_i == 2, phys2, phys3)),
                )
                k_t = tl.load(
                    k_pages_ptr + pq * sk_b + g * sk_g + p16[:, None] * sk_p + d128[None, :] * sk_d
                ).to(tl.float32)
                v_t = tl.load(
                    v_pages_ptr + pq * sv_b + g * sv_g + p16[:, None] * sv_p + d128[None, :] * sv_d
                ).to(tl.float32)
                acc_k += tl.sum(k_t, axis=0)
                acc_v += tl.sum(v_t, axis=0)
                acc_ek += tl.sum(k_t * k_t)

            kc64 = acc_k * (1.0 / 64.0)
            vc64 = acc_v * (1.0 / 64.0)
            ek64 = acc_ek * (1.0 / 64.0)
            _store_quant_vec128(
                kc64,
                blk64_k_data_ptr + phys3 * sbkd_p + g * sbkd_g,
                sbkd_d,
                blk64_k_scale_ptr + phys3 * sbks_p + g * sbks_g,
                sbks_d,
                CACHE_MODE,
            )
            _store_quant_vec128(
                vc64,
                blk64_v_data_ptr + phys3 * sbvd_p + g * sbvd_g,
                sbvd_d,
                blk64_v_scale_ptr + phys3 * sbvs_p + g * sbvs_g,
                sbvs_d,
                CACHE_MODE,
            )
            tl.store(blk64_ek_ptr + phys3 * sbek_p + g * sbek_g, ek64)

        tl.store(blk64_tag_ptr + phys3 * 3 + 0, p0)
        tl.store(blk64_tag_ptr + phys3 * 3 + 1, p1)
        tl.store(blk64_tag_ptr + phys3 * 3 + 2, p2)


# ==============================================================================
# Helper Wrappers for PyTorch & vLLM Serving Integration
# ==============================================================================


def _quant_tensor_ptrs_and_strides(
    qst: QuantizedSummaryTensor | None,
    dummy_data: torch.Tensor,
    dummy_scale: torch.Tensor,
    *,
    is_paged: bool,
) -> tuple[torch.Tensor, int, int, int, int, torch.Tensor, int, int, int, int]:
    """Extract uniform `(data, sd0, sd1, sd2, sdd, scale, ss0, ss1, ss2, ssd)` for Triton."""
    if qst is None:
        return dummy_data, 0, 0, 0, 0, dummy_scale, 0, 0, 0, 0
    d = qst.data
    s = qst.scales
    if d.ndim == 4:
        sd0, sd1, sd2, sdd = d.stride(0), d.stride(1), d.stride(2), d.stride(3)
    elif d.ndim == 3:
        # [num_blocks, H_k, D_pack] (paged blk64)
        sd0, sd1, sd2, sdd = d.stride(0), d.stride(1), 0, d.stride(2)
    else:
        raise ValueError(f"Unexpected QuantizedSummaryTensor.data shape {tuple(d.shape)}")

    if s is None:
        return d, sd0, sd1, sd2, sdd, dummy_scale, 0, 0, 0, 0
    if s.ndim == 4:
        ss0, ss1, ss2, ssd = s.stride(0), s.stride(1), s.stride(2), s.stride(3)
    elif s.ndim == 3:
        if qst.mode == "fp8_e4m3" and d.ndim == 4:
            # fp8 scales have shape [num_blocks, H_k, 4] or [B, H_k, U]
            ss0, ss1, ss2, ssd = s.stride(0), s.stride(1), s.stride(2), 0
        else:
            # [num_blocks, H_k, n_groups] (paged blk64 nvfp4/q4_0)
            ss0, ss1, ss2, ssd = s.stride(0), s.stride(1), 0, s.stride(2)
    elif s.ndim == 2:
        # [num_blocks, H_k] (paged blk64 fp8)
        ss0, ss1, ss2, ssd = s.stride(0), s.stride(1), 0, 0
    else:
        raise ValueError(f"Unexpected QuantizedSummaryTensor.scales shape {tuple(s.shape)}")
    del is_paged
    return d, sd0, sd1, sd2, sdd, s, ss0, ss1, ss2, ssd


@torch.no_grad()
def update_paged_bg_v2_blk64_triton(
    *,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    blk64_k_cmp: QuantizedSummaryTensor,
    blk64_v_cmp: QuantizedSummaryTensor,
    blk64_ek: torch.Tensor,
    blk64_tag: torch.Tensor,
    max_seq_len: int | None = None,
) -> None:
    """Zero-host-sync incremental paged 64-token `(k_bar64, v_bar64, e_k64)` updater for `vLLM`."""
    num_reqs = min(int(block_table.shape[0]), int(seq_lens.shape[0]))
    max_bt_pages = int(block_table.shape[1])
    max_blk64_grid = max_bt_pages // 4
    if max_seq_len is not None:
        max_blk64_grid = min(max_blk64_grid, int(max_seq_len) // 64)
    if num_reqs <= 0 or max_blk64_grid <= 0:
        return

    assert triton is not None and k_pages.is_cuda
    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(blk64_k_cmp.mode)]
    dummy_s = blk64_ek.view(-1)[:1]
    bk_d, sbkd0, sbkd1, _sbkd2, sbkdd, bk_s, sbks0, sbks1, _sbks2, sbksd = (
        _quant_tensor_ptrs_and_strides(blk64_k_cmp, blk64_k_cmp.data, dummy_s, is_paged=True)
    )
    bv_d, sbvd0, sbvd1, _sbvd2, sbvdd, bv_s, sbvs0, sbvs1, _sbvs2, sbvsd = (
        _quant_tensor_ptrs_and_strides(blk64_v_cmp, blk64_v_cmp.data, dummy_s, is_paged=True)
    )

    _triton_update_paged_bg_v2_blk64_kernel[(num_reqs, max_blk64_grid)](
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
        bk_d,
        sbkd0,
        sbkd1,
        sbkdd,
        bk_s,
        sbks0,
        sbks1,
        sbksd,
        bv_d,
        sbvd0,
        sbvd1,
        sbvdd,
        bv_s,
        sbvs0,
        sbvs1,
        sbvsd,
        blk64_ek,
        blk64_ek.stride(0),
        blk64_ek.stride(1),
        blk64_tag,
        CACHE_MODE=cache_mode_id,
        num_warps=4,
        num_stages=1,
    )


@torch.no_grad()
def update_v3_subblock4_cache_from_slot_mapping(
    k_idx_raw: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    k_norm_weight: torch.Tensor,
    idx_partial_sum: torch.Tensor,
    idx_k_sub4: QuantizedSummaryTensor,
    *,
    num_actual_tokens: int | None = None,
    blk64_tag: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> None:
    """Zero-host-sync fused Triton `slot_mapping` 4-token sub-block cache updater (`1..262,144+` tokens)."""
    if slot_mapping is None or slot_mapping.numel() == 0:
        return
    slots = slot_mapping.reshape(-1)
    n_tok = min(int(slots.numel()), int(k_idx_raw.shape[0]))
    if num_actual_tokens is not None and int(num_actual_tokens) < n_tok:
        n_tok = int(num_actual_tokens)
    if n_tok <= 0:
        return

    assert triton is not None and k_idx_raw.is_cuda, "Triton slot_mapping updater requires CUDA + Triton."
    assert int(k_idx_raw.shape[1]) == 2 and int(k_idx_raw.shape[2]) == 128

    slots_c = slots[:n_tok] if slots.stride(0) == 1 else slots[:n_tok].contiguous()
    kw_c = k_norm_weight if k_norm_weight.stride(0) == 1 else k_norm_weight.contiguous()
    dummy_s = idx_partial_sum.view(-1)[:1]
    idx_d, sid0, sid1, sid2, sidd, idx_s, sis0, sis1, sis2, sisd = _quant_tensor_ptrs_and_strides(
        idx_k_sub4, idx_k_sub4.data, dummy_s, is_paged=True
    )
    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(idx_k_sub4.mode)]
    has_tag = blk64_tag is not None
    tag_arg = blk64_tag if blk64_tag is not None else slots_c
    block_tok = 1 if n_tok <= 64 else 16

    _triton_update_subblock4_from_slot_mapping_kernel[(triton.cdiv(n_tok, block_tok), 2)](
        k_idx_raw,
        k_idx_raw.stride(0),
        k_idx_raw.stride(1),
        k_idx_raw.stride(2),
        slots_c,
        kw_c,
        idx_partial_sum,
        idx_partial_sum.stride(0),
        idx_partial_sum.stride(1),
        idx_partial_sum.stride(2),
        idx_d,
        sid0,
        sid1,
        sid2,
        sidd,
        idx_s,
        sis0,
        sis1,
        sis2,
        sisd,
        tag_arg,
        n_tok,
        HAS_BLK64_TAG=has_tag,
        CACHE_MODE=cache_mode_id,
        BLOCK_TOK=block_tok,
        NORM_EPS=float(norm_eps),
        num_warps=2 if block_tok == 1 else 4,
        num_stages=1,
    )


@torch.no_grad()
def append_contiguous_subblock4_triton(
    k_raw_bgsd: torch.Tensor,
    tail_idx_k_raw: torch.Tensor,
    k_norm_weight: torch.Tensor,
    idx_k_sub4_cache: QuantizedSummaryTensor,
    *,
    num_committed_sub4: int,
    tail_sub4_len: int,
    norm_eps: float = 1e-5,
) -> tuple[int, int]:
    """Fused zero-sync Triton contiguous 4-token sub-block append for `HNSARv3KVSession.append`."""
    bsz, h_kv, seq_add, dim = k_raw_bgsd.shape
    if seq_add <= 0:
        return int(num_committed_sub4), int(tail_sub4_len)
    assert triton is not None and k_raw_bgsd.is_cuda and h_kv == 2 and dim == 128

    total_new = int(tail_sub4_len) + int(seq_add)
    n_commit = total_new // 4
    new_tail_len = total_new % 4

    kw_c = k_norm_weight if k_norm_weight.stride(0) == 1 else k_norm_weight.contiguous()
    dummy_s = tail_idx_k_raw.view(-1)[:1]
    idx_d, sid0, sid1, sid2, sidd, idx_s, sis0, sis1, sis2, sisd = _quant_tensor_ptrs_and_strides(
        idx_k_sub4_cache, idx_k_sub4_cache.data, dummy_s, is_paged=False
    )
    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(idx_k_sub4_cache.mode)]
    grid_c = max(1, n_commit)

    _triton_append_contiguous_subblock4_kernel[(grid_c, bsz * 2)](
        k_raw_bgsd,
        k_raw_bgsd.stride(0),
        k_raw_bgsd.stride(1),
        k_raw_bgsd.stride(2),
        k_raw_bgsd.stride(3),
        tail_idx_k_raw,
        tail_idx_k_raw.stride(0),
        tail_idx_k_raw.stride(1),
        tail_idx_k_raw.stride(2),
        tail_idx_k_raw.stride(3),
        kw_c,
        idx_d,
        sid0,
        sid1,
        sid2,
        sidd,
        idx_s,
        sis0,
        sis1,
        sis2,
        sisd,
        int(tail_sub4_len),
        int(seq_add),
        int(num_committed_sub4),
        n_commit,
        new_tail_len,
        CACHE_MODE=cache_mode_id,
        NORM_EPS=float(norm_eps),
        num_warps=2,
        num_stages=1,
    )
    return int(num_committed_sub4) + n_commit, new_tail_len


@torch.no_grad()
def update_v3_subblock4_cache_static_decode(
    k_idx_raw: torch.Tensor,
    slot_mapping: torch.Tensor | None,
    k_norm_weight: torch.Tensor,
    idx_partial_sum: torch.Tensor,
    idx_k_sub4: QuantizedSummaryTensor,
    norm_eps: float = 1e-5,
) -> None:
    """Zero-host-sync static-shape O(1) 4-token sub-block indexer cache update for pure decode."""
    if slot_mapping is None or slot_mapping.numel() == 0:
        return
    if triton is not None and k_idx_raw.is_cuda and int(k_idx_raw.shape[-1]) == 128 and int(k_idx_raw.shape[1]) == 2:
        update_v3_subblock4_cache_from_slot_mapping(
            k_idx_raw=k_idx_raw,
            slot_mapping=slot_mapping,
            k_norm_weight=k_norm_weight,
            idx_partial_sum=idx_partial_sum,
            idx_k_sub4=idx_k_sub4,
            num_actual_tokens=int(k_idx_raw.shape[0]),
            norm_eps=norm_eps,
        )
        return
    bsz = int(k_idx_raw.shape[0])
    slots = slot_mapping.reshape(-1)[:bsz]
    valid = slots >= 0
    safe_slots = slots.clamp_min(0).long()
    phys = torch.div(safe_slots, 16, rounding_mode="floor")
    tok_off = safe_slots % 16
    sub_i = torch.div(tok_off, 4, rounding_mode="floor")
    intra = tok_off % 4

    prev_sum = idx_partial_sum.index_select(0, phys).float()
    k_f = k_idx_raw.float()
    is_start = (intra == 0).view(bsz, 1, 1)
    new_sum = torch.where(is_start, k_f, prev_sum + k_f)
    updated_sum = torch.where(valid.view(bsz, 1, 1), new_sum, prev_sum)
    idx_partial_sum.index_copy_(0, phys, updated_sum.to(idx_partial_sum.dtype))

    is_complete = (valid & (intra == 3)).view(bsz, 1, 1)
    k_mean = updated_sum * 0.25
    rms_inv = torch.rsqrt(k_mean.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
    k_bar = k_mean * rms_inv * (1.0 + k_norm_weight.float().view(1, 1, -1))

    if idx_k_sub4.mode == "bfloat16":
        cur_val = idx_k_sub4.data[phys, :, sub_i, :]
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(is_complete, k_bar.to(torch.bfloat16), cur_val)
    elif idx_k_sub4.mode == "fp8_e4m3":
        assert idx_k_sub4.scales is not None
        q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(k_bar)
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(
            is_complete, q_fp8, idx_k_sub4.data[phys, :, sub_i, :]
        )
        idx_k_sub4.scales[phys, :, sub_i] = torch.where(
            is_complete.squeeze(-1), s_f32, idx_k_sub4.scales[phys, :, sub_i]
        )
    elif idx_k_sub4.mode == "q4_0":
        assert idx_k_sub4.scales is not None
        p_u8, s_f16 = quantize_ggml_q4_0_summary(k_bar)
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(
            is_complete, p_u8, idx_k_sub4.data[phys, :, sub_i, :]
        )
        idx_k_sub4.scales[phys, :, sub_i, :] = torch.where(
            is_complete, s_f16, idx_k_sub4.scales[phys, :, sub_i, :]
        )
    else:
        assert idx_k_sub4.scales is not None
        p_u8, s_fp8 = quantize_nvfp4_unit_scale(k_bar, use_flashinfer=False)
        idx_k_sub4.data[phys, :, sub_i, :] = torch.where(
            is_complete, p_u8, idx_k_sub4.data[phys, :, sub_i, :]
        )
        idx_k_sub4.scales[phys, :, sub_i, :] = torch.where(
            is_complete, s_fp8, idx_k_sub4.scales[phys, :, sub_i, :]
        )


@torch.no_grad()
def run_triton_score_prefill_tiles_p16_quant(
    q_idx_bgrtd: torch.Tensor,
    idx_k_sub4: QuantizedSummaryTensor,
    head_w_bgrt: torch.Tensor | None,
    *,
    seq_len: int,
    q_offset: int,
    q_tile_size: int,
    req_blocks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Launch fused Triton 4-bit/FP8/BF16 `4x4 -> P=16` prefill tile-max scorer (paged or contiguous)."""
    assert triton is not None
    bsz, h_kv, h_r, q_len, dim = q_idx_bgrtd.shape
    device = q_idx_bgrtd.device
    tile_sz = int(q_tile_size)
    q_off = int(q_offset)
    num_pages = (int(seq_len) + 15) // 16
    u_len = (int(seq_len) + 3) // 4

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
    has_hw = head_w_bgrt is not None
    if has_hw:
        assert head_w_bgrt is not None
        w_3d = head_w_bgrt.float().contiguous().view(bsz * h_kv, h_r, q_len)
    else:
        w_3d = q_4d[:, :, :, 0]

    is_paged = req_blocks is not None
    bt_arg = (
        req_blocks.contiguous()
        if req_blocks is not None
        else torch.empty((1,), dtype=torch.int32, device=device)
    )
    dummy_s = torch.empty((1,), dtype=torch.float32, device=device)
    idx_d, sd0, sd1, sd2, sdd, idx_s, ss0, ss1, ss2, ssd = _quant_tensor_ptrs_and_strides(
        idx_k_sub4, idx_k_sub4.data, dummy_s, is_paged=is_paged
    )
    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(idx_k_sub4.mode)]

    tile_scores16 = torch.full(
        (bsz * h_kv, num_tiles16, num_pages),
        float("-inf"),
        dtype=torch.float32,
        device=device,
    )
    p_per_cta = 256 if num_tiles16 < 64 else 1024
    n_p_chunks = triton.cdiv(num_pages, p_per_cta)

    _triton_score_prefill_tiles_p16_quant_kernel[(bsz * h_kv, num_tiles16, n_p_chunks)](
        q_4d,
        q_4d.stride(0),
        q_4d.stride(1),
        q_4d.stride(2),
        q_4d.stride(3),
        idx_d,
        sd0,
        sd1,
        sd2,
        sdd,
        idx_s,
        ss0,
        ss1,
        ss2,
        ssd,
        bt_arg,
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
        H_KV=h_kv,
        H_R=h_r,
        HAS_HEAD_W=has_hw,
        CACHE_MODE=cache_mode_id,
        IS_PAGED=is_paged,
        SM_SCALE=float(dim**-0.5),
        num_warps=4,
        num_stages=3 if cache_mode_id == 3 else 2,
    )
    if sub_ratio == 1:
        return tile_scores16.view(bsz, h_kv, num_tiles, num_pages), qt_start
    return (
        tile_scores16.view(bsz, h_kv, num_tiles, sub_ratio, num_pages).amax(dim=3),
        qt_start,
    )


@torch.no_grad()
def run_triton_decode_score_4bit(
    *,
    q_idx: torch.Tensor,
    head_w: torch.Tensor | None,
    idx_k_sub4: QuantizedSummaryTensor,
    seq_lens: torch.Tensor,
    plan_buf: torch.Tensor,
    out_scores: torch.Tensor,
    block_table: torch.Tensor | None = None,
    write_anchors: bool = True,
) -> torch.Tensor:
    """Score active logical pages directly from `QuantizedSummaryTensor` (`nvfp4 | q4_0 | fp8 | bf16`).

    Args:
        q_idx: ``[B, H_k, H_r, 128]`` single-token indexer queries.
        head_w: Optional ``[B, H_k, H_r]`` head weights.
        idx_k_sub4: Compressed sub-block4 key cache (`[num_blocks, 2, 4, 128]` paged or `[B, 2, U, 128]` contiguous).
        seq_lens: ``[B]`` int32 sequence lengths.
        plan_buf: ``[B, 8]`` int32 GPU budget plan buffer.
        out_scores: ``[B, 2, max_pages]`` float32 output score buffer.
        block_table: Optional ``[B, max_pages]`` block table (`IS_PAGED=True` when provided).
        write_anchors: When ``True``, writes `+1e6` anchors, `min(score, 1e5)` candidates, `-inf` invalid.
    """
    assert triton is not None
    bsz, h_kv, h_r, dim = q_idx.shape
    assert h_kv == 2 and dim == 128
    max_pages = int(out_scores.shape[-1])
    device = q_idx.device
    is_paged = block_table is not None
    bt_arg = block_table if block_table is not None else torch.empty((1, 1), dtype=torch.int32, device=device)
    bt_stride = int(bt_arg.stride(0)) if is_paged else 0
    has_hw = head_w is not None
    hw_arg = head_w if head_w is not None else q_idx[..., 0]

    dummy_s = torch.empty((1,), dtype=torch.float32, device=device)
    idx_d, sd0, sd1, sd2, sdd, idx_s, ss0, ss1, ss2, ssd = _quant_tensor_ptrs_and_strides(
        idx_k_sub4, idx_k_sub4.data, dummy_s, is_paged=is_paged
    )
    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(idx_k_sub4.mode)]
    tiles_per_cta = 4 if max_pages >= 256 else 1
    n_tiles = triton.cdiv(max_pages, 16 * tiles_per_cta)

    _triton_nope_decode_score_kernel[(bsz, 2, n_tiles)](
        q_idx,
        q_idx.stride(0),
        q_idx.stride(1),
        q_idx.stride(2),
        q_idx.stride(3),
        hw_arg,
        hw_arg.stride(0),
        hw_arg.stride(1),
        hw_arg.stride(2),
        idx_d,
        sd0,
        sd1,
        sd2,
        sdd,
        idx_s,
        ss0,
        ss1,
        ss2,
        ssd,
        bt_arg,
        bt_stride,
        seq_lens,
        plan_buf,
        out_scores,
        out_scores.stride(1),
        H_R=h_r,
        HAS_HEAD_W=has_hw,
        CACHE_MODE=cache_mode_id,
        IS_PAGED=is_paged,
        WRITE_ANCHORS=write_anchors,
        TILES_PER_CTA=tiles_per_cta,
        IDX_SM_SCALE=float(dim**-0.5),
        num_warps=4,
        num_stages=2 if tiles_per_cta > 1 else 1,
    )
    return out_scores


@torch.no_grad()
def run_triton_p16_splitk_decode(
    *,
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sel_logical: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor | None = None,
    is_sparse: bool = True,
    k_active: int | None = None,
    scratch: StaticNoPEDecodeScratch | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-gather Triton Split-K `P=16` decode returning ``(u_slc [B, 32, 128], lse_slc [B, 32])``.

    Supports BOTH vLLM paged KV (`block_table` provided, `k_cache` `[num_blocks, 2, 16, 128]`)
    and contiguous KV (`block_table=None`, `k_cache` `[B, 2, S, 128]`).
    """
    assert triton is not None
    bsz, h_q, dim = query.shape
    assert h_q == 32 and dim == 128
    device = query.device
    is_paged = block_table is not None
    k_cnt = int(sel_logical.shape[-1]) if k_active is None else int(k_active)
    max_p = int(block_table.shape[1]) if is_paged and block_table is not None else max(k_cnt, (int(k_cache.shape[2]) + 15) // 16)
    sc = (
        scratch
        if (scratch is not None and scratch.fits(bsz, max_p, max(1, k_cnt), False))
        else get_or_create_decode_scratch(device, bsz, max_p, max(1, k_cnt), False)
    )

    # Populate minimal plan_buf (is_sparse, k_active):
    sc.plan_buf[:bsz, 0] = 1 if is_sparse else 0
    sc.plan_buf[:bsz, 3] = k_cnt

    k_in = k_cache if (k_cache.dtype == torch.bfloat16 and k_cache.stride(-1) == 1) else k_cache.to(torch.bfloat16).contiguous()
    v_in = v_cache if (v_cache.dtype == torch.bfloat16 and v_cache.stride(-1) == 1) else v_cache.to(torch.bfloat16).contiguous()
    sel_i32 = sel_logical.to(torch.int32)
    bt_arg = block_table if is_paged and block_table is not None else sc.dummy_i32
    bt_stride = int(bt_arg.stride(0)) if is_paged else 0
    s_i32 = seq_lens.to(torch.int32)

    u_out = torch.empty((bsz, 32, 128), dtype=torch.bfloat16, device=device)
    lse_out = torch.empty((bsz, 32), dtype=torch.float32, device=device)

    _triton_nope_decode_splitk_kernel[(bsz, 2, sc.num_splits)](
        query,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_in,
        v_in,
        k_in.stride(0),
        k_in.stride(1),
        k_in.stride(2),
        k_in.stride(3),
        v_in.stride(0),
        v_in.stride(1),
        v_in.stride(2),
        v_in.stride(3),
        bt_arg,
        bt_stride,
        s_i32,
        sc.plan_buf,
        sel_i32,
        sel_i32.stride(0),
        sel_i32.stride(1),
        sc.part_o,
        sc.part_lse,
        sc.dummy_f32,
        sc.dummy_i32,
        sc.dummy_u8,
        0,
        0,
        0,
        0,
        sc.dummy_f32,
        0,
        0,
        0,
        0,
        sc.dummy_u8,
        0,
        0,
        0,
        0,
        sc.dummy_f32,
        0,
        0,
        0,
        0,
        sc.dummy_f32,
        0,
        0,
        0,
        sc.dummy_f32,
        sc.dummy_f16,
        sc.dummy_f32,
        sc.dummy_f32,
        sc.max_blk64,
        NUM_SPLITS=sc.num_splits,
        CMP_SPLITS=sc.cmp_splits,
        IS_PAGED=is_paged,
        ENABLE_CMP=False,
        BG_V2=False,
        WRITE_PART_MAX=False,
        IS_ONLINE_LSE=True,
        CACHE_MODE=0,
        SM_SCALE=_SM_SCALE,
        SM_SCALE_LOG2=_SM_SCALE_LOG2,
        LN2=_LN2,
        INV_D2=1.0 / (128.0 * 128.0),
        VAR_SCALE=1.0,
        USE_REM_CAP=True,
        num_warps=4,
        num_stages=2,
    )

    _triton_nope_decode_combine_and_fuse_kernel[(bsz, 32)](
        query,
        query,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(0),
        query.stride(1),
        query.stride(2),
        sc.part_o,
        sc.part_lse,
        sc.dummy_f32,
        sc.dummy_f16,
        sc.dummy_f32,
        sc.dummy_f32,
        s_i32,
        sc.plan_buf,
        sc.dummy_f32,
        sc.dummy_f32,
        sc.dummy_f32,
        sc.dummy_f32,
        sc.dummy_f32,
        sc.dummy_f32,
        u_out,
        u_out.stride(0),
        u_out.stride(1),
        u_out.stride(2),
        lse_out,
        lse_out.stride(0),
        lse_out.stride(1),
        NUM_SPLITS=sc.num_splits,
        CMP_SPLITS=sc.cmp_splits,
        ENABLE_CMP=False,
        BG_V2=False,
        IS_ONLINE_LSE=True,
        WRITE_LSE=True,
        TAU_SHARP=0.25,
        INV_MARGIN_SHARP=1.0 / 0.15,
        USE_HORIZON_CAP=True,
        MERGE_BIAS=0.0,
        num_warps=4,
    )
    return u_out.to(query.dtype), lse_out


@torch.no_grad()
def run_triton_cudagraph_sparse_decode_v3(
    *,
    query: torch.Tensor,
    gate_sig: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx_raw: torch.Tensor | None,
    head_w: torch.Tensor | None,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    output: torch.Tensor,
    idx_partial_sum: torch.Tensor | None,
    idx_k_sub4: QuantizedSummaryTensor,
    k_norm_weight: torch.Tensor | None,
    budget_cap: int | None,
    budget_ratio: float | None,
    frac_min_budget: int,
    frac_hard_cap: int,
    enable_cmp: bool = False,
    bg_version: str = "v1",
    bg_budget_ratio: float = 0.125,
    norm_eps: float = 1e-5,
    blk64_k_cmp: QuantizedSummaryTensor | None = None,
    blk64_v_cmp: QuantizedSummaryTensor | None = None,
    blk64_ek: torch.Tensor | None = None,
    blk64_tag: torch.Tensor | None = None,
    cmp_pack: dict[str, Any] | None = None,
    bg_v2_config: Any = None,
    scratch: StaticNoPEDecodeScratch | None = None,
    is_paged: bool = True,
    output_lse: torch.Tensor | None = None,
) -> None:
    """Zero-host-sync static-shape 5-kernel Triton `NoPE-Indexer` decode for `vLLM FULL CUDAGraphs`.

    Supports BOTH ``enable_cmp=True`` (`BG ON`, `bg_version='v2'` additive `+r_bg` entropy-gated
    fusion OR legacy `bg_version='v1'` Online-LSE fusion) and ``enable_cmp=False`` (`BG OFF`,
    pure `slc`) across ALL 4 cache formats (`nvfp4 | q4_0 | fp8_e4m3 | bfloat16`), and BOTH
    vLLM paged (`is_paged=True`) and contiguous (`is_paged=False`) KV caches with ZERO
    `.item()` / `.cpu()` / `.tolist()` syncs!
    """
    bsz, num_qo_heads, head_dim = query.shape
    if bsz <= 0:
        return
    assert triton is not None and query.is_cuda, "Fused Triton decode requires CUDA + Triton."
    assert num_qo_heads == 32 and head_dim == 128

    device = query.device
    h_r = int(q_idx.shape[2])
    max_bt_pages = (
        int(block_table.shape[1])
        if (is_paged and block_table is not None)
        else max(1, (int(k_pages.shape[2]) + 15) // 16)
    )

    if budget_ratio is not None:
        max_b_static = int(frac_hard_cap)
        if budget_cap is not None:
            max_b_static = min(max_b_static, int(budget_cap))
    elif budget_cap is not None:
        max_b_static = int(budget_cap)
    else:
        max_b_static = max_bt_pages * 16
    k_topk_max = max(1, min((max_b_static + 15) // 16, max_bt_pages))

    is_bg_v2 = str(bg_version).strip().lower() in ("v2", "2", "additive", "experimental_v2")
    eff_bg_ratio = float(bg_budget_ratio)
    if is_bg_v2:
        use_cmp = bool(
            enable_cmp
            and eff_bg_ratio > 0.0
            and blk64_k_cmp is not None
            and blk64_v_cmp is not None
            and blk64_ek is not None
        )
    else:
        use_cmp = bool(
            enable_cmp
            and blk64_k_cmp is not None
            and blk64_v_cmp is not None
            and cmp_pack is not None
        )
    use_bg_v2 = bool(use_cmp and is_bg_v2)

    sc = (
        scratch
        if (scratch is not None and scratch.fits(bsz, max_bt_pages, k_topk_max, use_cmp))
        else get_or_create_decode_scratch(device, bsz, max_bt_pages, k_topk_max, use_cmp)
    )

    cache_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(idx_k_sub4.mode)]
    if use_cmp:
        assert blk64_k_cmp is not None and blk64_v_cmp is not None
        cmp_mode_id = _CACHE_MODE_TO_ID[normalize_summary_kv_mode(blk64_k_cmp.mode)]
        assert cmp_mode_id == cache_mode_id, (
            f"Expected matching cache mode for idx_k_sub4 ({idx_k_sub4.mode}) and blk64_cmp ({blk64_k_cmp.mode})"
        )

    has_slot_map = bool(
        k_idx_raw is not None
        and idx_partial_sum is not None
        and k_norm_weight is not None
        and ((not is_paged) or (slot_mapping is not None))
    )
    slots_1d = slot_mapping.reshape(-1) if (is_paged and has_slot_map and slot_mapping is not None) else sc.dummy_i64
    bt_arg = block_table if (is_paged and block_table is not None) else sc.dummy_i32
    bt_stride = int(bt_arg.stride(0)) if is_paged else 0

    k_in = (
        k_pages
        if (k_pages.dtype == torch.bfloat16 and k_pages.stride(-1) == 1)
        else k_pages.to(torch.bfloat16).contiguous()
    )
    v_in = (
        v_pages
        if (v_pages.dtype == torch.bfloat16 and v_pages.stride(-1) == 1)
        else v_pages.to(torch.bfloat16).contiguous()
    )

    dummy_scale = sc.dummy_fp8 if cache_mode_id == 2 else (sc.dummy_f16 if cache_mode_id == 3 else sc.dummy_f32)
    dummy_data = sc.dummy_u8 if cache_mode_id in (2, 3) else (sc.dummy_fp8 if cache_mode_id == 1 else sc.dummy_bf16)

    idx_d, sid0, sid1, sid2, sidd, idx_s, sis0, sis1, sis2, sisd = _quant_tensor_ptrs_and_strides(
        idx_k_sub4, dummy_data, dummy_scale, is_paged=is_paged
    )
    bk_d, sbkd0, sbkd1, sbkd2, sbkdd, bk_s, sbks0, sbks1, sbks2, sbksd = _quant_tensor_ptrs_and_strides(
        blk64_k_cmp if use_cmp else None, dummy_data, dummy_scale, is_paged=is_paged
    )
    bv_d, sbvd0, sbvd1, sbvd2, sbvdd, bv_s, sbvs0, sbvs1, sbvs2, sbvsd = _quant_tensor_ptrs_and_strides(
        blk64_v_cmp if use_cmp else None, dummy_data, dummy_scale, is_paged=is_paged
    )

    if use_bg_v2 and blk64_ek is not None:
        ek_buf_arg = blk64_ek
        if blk64_ek.ndim == 2:
            sbek0, sbek1, sbek2 = blk64_ek.stride(0), blk64_ek.stride(1), 0
        else:
            sbek0, sbek1, sbek2 = blk64_ek.stride(0), blk64_ek.stride(1), blk64_ek.stride(2)
    else:
        ek_buf_arg = sc.dummy_f32
        sbek0, sbek1, sbek2 = 0, 0, 0

    k_raw_arg = k_idx_raw if (has_slot_map and k_idx_raw is not None) else sc.dummy_bf16
    ski_b, ski_g, ski_d = (
        (k_raw_arg.stride(0), k_raw_arg.stride(1), k_raw_arg.stride(2)) if has_slot_map else (0, 0, 0)
    )
    part_arg = idx_partial_sum if (has_slot_map and idx_partial_sum is not None) else sc.dummy_f32
    sip_p, sip_g, sip_d = (
        (part_arg.stride(0), part_arg.stride(1), part_arg.stride(2)) if has_slot_map else (0, 0, 0)
    )
    kn_arg = k_norm_weight if (has_slot_map and k_norm_weight is not None) else sc.dummy_f32
    tag_arg = blk64_tag if (use_cmp and blk64_tag is not None) else sc.dummy_i32

    if use_cmp and (not use_bg_v2):
        assert cmp_pack is not None
        ek_ptr = cmp_pack["e_intra_k"]
        ev_ptr = cmp_pack["e_intra_v"]
        wd_ptr = cmp_pack["w_dma"]
        wk1_ptr = cmp_pack["wk1_t"]
        wk2_ptr = cmp_pack["wk2_t"]
        wv1_ptr = cmp_pack["wv1_t"]
        wv2_ptr = cmp_pack["wv2_t"]
    else:
        ek_ptr = ev_ptr = wd_ptr = wk1_ptr = wk2_ptr = wv1_ptr = wv2_ptr = sc.dummy_f32

    bg_min_blocks = int(getattr(bg_v2_config, "min_bg_blocks", 16)) if bg_v2_config is not None else 16
    tau_sharp = float(getattr(bg_v2_config, "tau_sharp", 0.25)) if bg_v2_config is not None else 0.25
    margin_sharp = float(getattr(bg_v2_config, "margin_sharp", 0.15)) if bg_v2_config is not None else 0.15
    var_scale = float(getattr(bg_v2_config, "variance_scale", 1.0)) if bg_v2_config is not None else 1.0
    use_rem_cap = bool(getattr(bg_v2_config, "use_rem_cap", True)) if bg_v2_config is not None else True
    use_hor_cap = (
        bool(getattr(bg_v2_config, "use_horizon_rem_cap", True)) if bg_v2_config is not None else True
    )
    merge_bias = float(getattr(bg_v2_config, "merge_logit_bias", 0.0)) if bg_v2_config is not None else 0.0

    # 1. Fused O(1) sub-block4 + block64 cmp update & exact GPU budget plan:
    _triton_nope_decode_update_and_plan_kernel[(bsz, 2)](
        k_raw_arg,
        ski_b,
        ski_g,
        ski_d,
        kn_arg,
        part_arg,
        sip_p,
        sip_g,
        sip_d,
        idx_d,
        sid0,
        sid1,
        sid2,
        sidd,
        idx_s,
        sis0,
        sis1,
        sis2,
        sisd,
        k_in,
        v_in,
        k_in.stride(0),
        k_in.stride(1),
        k_in.stride(2),
        k_in.stride(3),
        v_in.stride(0),
        v_in.stride(1),
        v_in.stride(2),
        v_in.stride(3),
        bk_d,
        sbkd0,
        sbkd1,
        sbkd2,
        sbkdd,
        bk_s,
        sbks0,
        sbks1,
        sbks2,
        sbksd,
        bv_d,
        sbvd0,
        sbvd1,
        sbvd2,
        sbvdd,
        bv_s,
        sbvs0,
        sbvs1,
        sbvs2,
        sbvsd,
        ek_buf_arg,
        sbek0,
        sbek1,
        sbek2,
        tag_arg,
        ek_ptr,
        ev_ptr,
        wd_ptr,
        wk1_ptr,
        wk2_ptr,
        wv1_ptr,
        wv2_ptr,
        bt_arg,
        bt_stride,
        slots_1d,
        seq_lens,
        sc.plan_buf,
        HAS_SLOT_MAP=has_slot_map,
        IS_PAGED=is_paged,
        ENABLE_CMP=use_cmp,
        BG_V2=use_bg_v2,
        BG_MIN_BLOCKS=bg_min_blocks,
        BG_BUDGET_RATIO=eff_bg_ratio,
        CACHE_MODE=cache_mode_id,
        K_TOPK_MAX=k_topk_max,
        BUDGET_CAP=int(budget_cap) if budget_cap is not None else 0,
        USE_RATIO=(budget_ratio is not None),
        BUDGET_RATIO=float(budget_ratio) if budget_ratio is not None else 0.0,
        FRAC_MIN_BUDGET=int(frac_min_budget),
        FRAC_HARD_CAP=int(frac_hard_cap),
        NORM_EPS=float(norm_eps),
        num_warps=4,
        num_stages=1,
    )

    # 2. Fused in-register 4-bit/FP8/BF16 decode page scoring (exits immediately if dense or out-of-range!):
    has_hw = head_w is not None
    hw_arg = head_w if head_w is not None else q_idx[..., 0]
    tiles_per_cta = 4 if max_bt_pages >= 256 else 1
    n_score_tiles = triton.cdiv(max_bt_pages, 16 * tiles_per_cta)
    _triton_nope_decode_score_kernel[(bsz, 2, n_score_tiles)](
        q_idx,
        q_idx.stride(0),
        q_idx.stride(1),
        q_idx.stride(2),
        q_idx.stride(3),
        hw_arg,
        hw_arg.stride(0),
        hw_arg.stride(1),
        hw_arg.stride(2),
        idx_d,
        sid0,
        sid1,
        sid2,
        sidd,
        idx_s,
        sis0,
        sis1,
        sis2,
        sisd,
        bt_arg,
        bt_stride,
        seq_lens,
        sc.plan_buf,
        sc.page_scores,
        sc.max_blocks,
        H_R=h_r,
        HAS_HEAD_W=has_hw,
        CACHE_MODE=cache_mode_id,
        IS_PAGED=is_paged,
        WRITE_ANCHORS=False,
        TILES_PER_CTA=tiles_per_cta,
        IDX_SM_SCALE=float(int(q_idx.shape[-1]) ** -0.5),
        num_warps=4,
        num_stages=2 if tiles_per_cta > 1 else 1,
    )

    # 3. Active-range bit-exact 32-bit IEEE-754 radix top-k + `sel_blk64_cnt` (exits immediately if dense!):
    cnt_ptr = sc.sel_blk64_cnt if (use_cmp and sc.sel_blk64_cnt is not None) else sc.dummy_i32
    _triton_nope_decode_radix_topk_kernel[(bsz, 2)](
        seq_lens,
        sc.plan_buf,
        sc.page_scores,
        sc.sel_logical,
        cnt_ptr,
        sc.max_blocks,
        sc.sel_logical.stride(0),
        sc.sel_logical.stride(1),
        sc.max_blk64,
        ENABLE_CMP=use_cmp,
        BLOCK_R=2048,
        num_warps=8,
    )

    # 4. Super-grid Split-K executing zero-gather 4-page-packed `slc` || quantized dyadic `cmp` in parallel:
    is_online_lse = bool(
        (not use_cmp) or use_bg_v2 or (cmp_pack is not None and cmp_pack["fusion_mode"] == "online_lse")
    )
    total_splits = sc.num_splits + sc.cmp_splits if use_cmp else sc.num_splits
    part_max_arg = sc.part_max if (use_bg_v2 and sc.part_max is not None) else sc.dummy_f32
    if use_cmp:
        assert (
            sc.cmp_part_o is not None
            and sc.cmp_part_lse is not None
            and sc.cmp_part_nrem is not None
        )
        if use_bg_v2:
            alpha_ptr = sc.dummy_f32
        else:
            assert cmp_pack is not None
            alpha_ptr = cmp_pack["alpha_cmp"] if is_online_lse else sc.dummy_f32
        cmp_o_ptr = sc.cmp_part_o
        cmp_lse_ptr = sc.cmp_part_lse
        cmp_nrem_ptr = sc.cmp_part_nrem
    else:
        alpha_ptr = sc.dummy_f32
        cmp_o_ptr = sc.dummy_f16
        cmp_lse_ptr = sc.dummy_f32
        cmp_nrem_ptr = sc.dummy_f32

    _triton_nope_decode_splitk_kernel[(bsz, 2, total_splits)](
        query,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_in,
        v_in,
        k_in.stride(0),
        k_in.stride(1),
        k_in.stride(2),
        k_in.stride(3),
        v_in.stride(0),
        v_in.stride(1),
        v_in.stride(2),
        v_in.stride(3),
        bt_arg,
        bt_stride,
        seq_lens,
        sc.plan_buf,
        sc.sel_logical,
        sc.sel_logical.stride(0),
        sc.sel_logical.stride(1),
        sc.part_o,
        sc.part_lse,
        part_max_arg,
        cnt_ptr,
        bk_d,
        sbkd0,
        sbkd1,
        sbkd2,
        sbkdd,
        bk_s,
        sbks0,
        sbks1,
        sbks2,
        sbksd,
        bv_d,
        sbvd0,
        sbvd1,
        sbvd2,
        sbvdd,
        bv_s,
        sbvs0,
        sbvs1,
        sbvs2,
        sbvsd,
        ek_buf_arg,
        sbek0,
        sbek1,
        sbek2,
        alpha_ptr,
        cmp_o_ptr,
        cmp_lse_ptr,
        cmp_nrem_ptr,
        sc.max_blk64,
        NUM_SPLITS=sc.num_splits,
        CMP_SPLITS=sc.cmp_splits,
        IS_PAGED=is_paged,
        ENABLE_CMP=use_cmp,
        BG_V2=use_bg_v2,
        WRITE_PART_MAX=use_bg_v2,
        IS_ONLINE_LSE=is_online_lse,
        CACHE_MODE=cache_mode_id,
        SM_SCALE=_SM_SCALE,
        SM_SCALE_LOG2=_SM_SCALE_LOG2,
        LN2=_LN2,
        INV_D2=1.0 / (128.0 * 128.0),
        VAR_SCALE=var_scale,
        USE_REM_CAP=use_rem_cap,
        num_warps=4,
        num_stages=2,
    )

    # 5. Per-Q-head `(B, 32)` Split-K `slc` combine + Online-LSE Background Summary (`v1` or `v2`) fusion:
    if use_cmp and (not use_bg_v2):
        assert cmp_pack is not None
        if is_online_lse:
            d_or_b = cmp_pack["delta_lh"]
            wq_or_sq = cmp_pack["w_psi_q"]
            wg_or_sg = cmp_pack["w_psi_g"]
            nbc = wcq = wcg = sc.dummy_f32
        else:
            d_or_b = cmp_pack["nsa_b_slc"]
            wq_or_sq = cmp_pack["nsa_w_slc_q"]
            wg_or_sg = cmp_pack["nsa_w_slc_g"]
            nbc = cmp_pack["nsa_b_cmp"]
            wcq = cmp_pack["nsa_w_cmp_q"]
            wcg = cmp_pack["nsa_w_cmp_g"]
    else:
        d_or_b = wq_or_sq = wg_or_sg = nbc = wcq = wcg = sc.dummy_f32

    write_lse = output_lse is not None
    lse_arg = output_lse if output_lse is not None else sc.dummy_f32
    sl_b, sl_h = (lse_arg.stride(0), lse_arg.stride(1)) if write_lse else (0, 0)

    _triton_nope_decode_combine_and_fuse_kernel[(bsz, 32)](
        query,
        gate_sig,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        gate_sig.stride(0),
        gate_sig.stride(1),
        gate_sig.stride(2),
        sc.part_o,
        sc.part_lse,
        part_max_arg,
        cmp_o_ptr,
        cmp_lse_ptr,
        cmp_nrem_ptr,
        seq_lens,
        sc.plan_buf,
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
        lse_arg,
        sl_b,
        sl_h,
        NUM_SPLITS=sc.num_splits,
        CMP_SPLITS=sc.cmp_splits,
        ENABLE_CMP=use_cmp,
        BG_V2=use_bg_v2,
        IS_ONLINE_LSE=is_online_lse,
        WRITE_LSE=write_lse,
        TAU_SHARP=tau_sharp,
        INV_MARGIN_SHARP=1.0 / max(1e-6, margin_sharp),
        USE_HORIZON_CAP=use_hor_cap,
        MERGE_BIAS=merge_bias,
        num_warps=4,
    )
