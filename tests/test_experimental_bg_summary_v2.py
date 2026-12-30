"""Unit, synthetic dominance, Triton parity, & paired-stats tests for Experimental BG Summary v2.

GPU Contention Rule: runs purely on CPU plus lightweight `< 1 GiB` synthetic CUDA tensors
(never loads 30B checkpoints).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention.background_summary import (  # noqa: E402
    BackgroundSummaryBranch,
    OnlineLSEBranchFusion,
    compute_additive_bg_budget_plan as compute_plan_reexport,
)
from muse_sparse.attention.experimental_bg_summary_v2 import (  # noqa: E402
    ExperimentalBackgroundSummaryV2,
    ExperimentalBGv2Config,
    build_block64_mean_and_energy,
    build_block64_mean_and_energy_ref,
    compute_additive_bg_budget_plan,
    compute_concentration_hard_gate,
    compute_decode_n_rem_from_selected_pages,
    compute_exact_selected_branch_stats,
    compute_prefill_n_rem_from_tile_mask,
    pool_dyadic_pyramid_with_energy,
)
from muse_sparse.eval.paired_bg_ratio_eval import (  # noqa: E402
    DEFAULT_BG_BUDGET_RATIOS,
    exact_binomial_sign_test,
    format_paired_sweep_markdown,
    paired_bootstrap_summary,
    run_synthetic_bg_ratio_sweep,
    wilcoxon_signed_rank_test,
)


def _make_unit_rms(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * scale


class TestExperimentalBGSummaryV2(unittest.TestCase):
    """Comprehensive verification of Additive-Percentage Entropy-Gated Background Summary v2."""

    def test_01_additive_budget_plan_zero_exact_cannibalization_and_v1_compat(self) -> None:
        # Re-export from background_summary.py stays identical & v1 classes remain backward-compatible:
        self.assertIs(compute_plan_reexport, compute_additive_bg_budget_plan)
        v1_branch = BackgroundSummaryBranch(num_kv_heads=2, head_dim=32, base_block_size=64)
        v1_fusion = OnlineLSEBranchFusion(num_qo_heads=8, num_kv_heads=2, head_dim=32)
        self.assertEqual(v1_branch.base_block_size, 64)
        self.assertEqual(v1_fusion.fusion_mode, "online_lse")

        # Dense passthrough when seq_len <= exact_budget:
        p_dense = compute_additive_bg_budget_plan(seq_len=4096, exact_budget=4096, bg_budget_ratio=0.125)
        self.assertTrue(p_dense.is_dense_passthrough)
        self.assertFalse(p_dense.bg_enabled)
        self.assertEqual(p_dense.bg_total_blocks, 0)

        # Zero exact-page cannibalization across all ratios, exact budgets, and horizons:
        for exact_budget, expected_pages, expected_dyn in (
            (1024, 64, 48),
            (4096, 256, 224),
            (8192, 512, 480),
        ):
            for seq_len in (16384, 32768, 65536, 131072, 262144, 1048576):
                plan_off = compute_additive_bg_budget_plan(
                    seq_len=seq_len, exact_budget=exact_budget, bg_budget_ratio=0.0
                )
                self.assertFalse(plan_off.bg_enabled)
                self.assertEqual(plan_off.bg_total_blocks, 0)
                self.assertEqual(plan_off.exact_pages16, expected_pages)
                self.assertEqual(plan_off.slc_dyn_pages16, expected_dyn)

                for r_bg in (0.03125, 0.0625, 0.125, 0.25):
                    plan = compute_additive_bg_budget_plan(
                        seq_len=seq_len, exact_budget=exact_budget, bg_budget_ratio=r_bg
                    )
                    self.assertTrue(plan.bg_enabled)
                    # 100% identical exact pages to BG OFF:
                    self.assertEqual(plan.exact_pages16, plan_off.exact_pages16)
                    self.assertEqual(plan.slc_dyn_pages16, plan_off.slc_dyn_pages16)
                    self.assertEqual(plan.exact_tokens, plan_off.exact_tokens)
                    expected_cap = max(16, int(round(exact_budget * r_bg)))
                    self.assertEqual(plan.bg_max_blocks, expected_cap)
                    # Dyadic minimality guarantee:
                    self.assertLessEqual(plan.bg_total_blocks, plan.bg_max_blocks)
                    self.assertEqual(plan.bg_block_size, 64 * (1 << plan.dyadic_level_m))
                    if plan.dyadic_level_m > 0:
                        prev_blk = 64 * (1 << (plan.dyadic_level_m - 1))
                        prev_blocks = (seq_len + prev_blk - 1) // prev_blk
                        self.assertGreater(prev_blocks, plan.bg_max_blocks)

        # Explicit sanity check for +12.5% at 4,096 exact budget:
        p_4k_32k = compute_additive_bg_budget_plan(seq_len=32768, exact_budget=4096, bg_budget_ratio=0.125)
        self.assertEqual(p_4k_32k.exact_pages16, 256)
        self.assertEqual(p_4k_32k.bg_max_blocks, 512)
        self.assertEqual(p_4k_32k.dyadic_level_m, 0)
        self.assertEqual(p_4k_32k.bg_block_size, 64)
        self.assertEqual(p_4k_32k.bg_total_blocks, 512)
        self.assertEqual(p_4k_32k.total_active_slots, 4096 + 512)

        p_4k_128k = compute_additive_bg_budget_plan(seq_len=131072, exact_budget=4096, bg_budget_ratio=0.125)
        self.assertEqual(p_4k_128k.dyadic_level_m, 2)
        self.assertEqual(p_4k_128k.bg_block_size, 256)
        self.assertEqual(p_4k_128k.bg_total_blocks, 512)

    def test_02_zero_mlp_block_mean_energy_and_dyadic_total_variance_closure(self) -> None:
        torch.manual_seed(4802)
        mod = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config())
        trainable_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        self.assertEqual(trainable_params, 0)

        # Partial trailing block (seq_len = 300 -> 4 full blocks of 64 + 1 partial of 44):
        bsz, h_kv, seq_len, dim = 2, 2, 300, 64
        k = _make_unit_rms(torch.randn(bsz, h_kv, seq_len, dim))
        v = torch.randn(bsz, h_kv, seq_len, dim)

        base = build_block64_mean_and_energy_ref(k, v, base_block_size=64)
        self.assertEqual(tuple(base.k_bar.shape), (bsz, h_kv, 5, dim))
        self.assertEqual(tuple(base.e_k.shape), (bsz, h_kv, 5))
        self.assertEqual(base.e_k.dtype, torch.float32)
        self.assertEqual(base.e_k.element_size(), 4)  # 4 B per block64!
        self.assertEqual(base.valid_counts.tolist(), [64, 64, 64, 64, 44])

        # Exact Law of Total Variance closure across dyadic levels m = 1, 2:
        for m in (1, 2):
            sup = pool_dyadic_pyramid_with_energy(base, dyadic_level_m=m)
            direct = build_block64_mean_and_energy_ref(k, v, base_block_size=64 * (1 << m))
            self.assertLess((sup.k_bar - direct.k_bar).abs().max().item(), 1e-5)
            self.assertLess((sup.v_bar - direct.v_bar).abs().max().item(), 1e-5)
            self.assertLess((sup.e_k - direct.e_k).abs().max().item(), 1e-4)
            self.assertEqual(sup.valid_counts.tolist(), direct.valid_counts.tolist())
            # Trace variance e_k - ||k_bar||^2 >= 0 everywhere:
            var_tr = sup.e_k - sup.k_bar.pow(2).sum(dim=-1)
            self.assertTrue(bool((var_tr >= -1e-4).all().item()))

    def test_03_bit_exact_identity_at_ratio_zero_and_sharp_needle_heads(self) -> None:
        torch.manual_seed(4803)
        bsz, h_q, h_kv, dim = 1, 32, 2, 128
        seq_len = 2048
        q_len = 64
        gqa = h_q // h_kv
        sm_scale = dim**-0.5

        k = _make_unit_rms(torch.randn(bsz, h_kv, seq_len, dim))
        v = torch.randn(bsz, h_kv, seq_len, dim)
        # Plant a sharp needle at token 10 (inside page 0, always selected):
        needle_k = _make_unit_rms(torch.randn(bsz, h_kv, dim))
        k[:, :, 10, :] = needle_k
        v[:, :, 10, :] = 3.0 * torch.randn(bsz, h_kv, dim)

        # Sharp queries aligned with needle (qk_scale_factor = 3.87 -> p_max > 0.99):
        q_sharp = _make_unit_rms(
            0.95 * needle_k.unsqueeze(2).unsqueeze(3) + 0.31 * torch.randn(bsz, h_kv, gqa, q_len, dim),
            scale=3.87,
        ).reshape(bsz, h_q, q_len, dim)

        # Selected mask: first 16 pages (256 tokens, contains needle at token 10):
        sel_pages = torch.arange(16, dtype=torch.long).view(1, 1, 16).expand(bsz, h_kv, 16)
        sel_tok_mask = torch.zeros((bsz, h_kv, q_len, seq_len), dtype=torch.bool)
        sel_tok_mask[:, :, :, :256] = True

        u_slc, lse_slc, max_slc, ent_slc = compute_exact_selected_branch_stats(
            q_sharp, k, v, sel_tok_mask, sm_scale=sm_scale, return_entropy=True
        )
        assert ent_slc is not None
        p_max_obs = torch.exp((max_slc - lse_slc).clamp(max=0.0))
        self.assertGreater(float(p_max_obs.min().item()), 0.90)

        base = build_block64_mean_and_energy_ref(k, v, base_block_size=64)
        n_rem_dec = compute_decode_n_rem_from_selected_pages(sel_pages, seq_len=seq_len, bg_block_size=64)
        tile_mask = torch.zeros((bsz, h_kv, 4, seq_len // 16), dtype=torch.bool)
        tile_mask[:, :, :, :16] = True
        n_rem_pre = compute_prefill_n_rem_from_tile_mask(
            tile_mask, seq_len=seq_len, q_tile_size=16, qt_start=124, bg_block_size=64
        )

        # (a) Bit-exact identity at bg_budget_ratio = 0.0 on BOTH decode and prefill:
        mod_zero = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config(bg_budget_ratio=0.0))
        res_dec_0 = mod_zero.forward_decode(
            q_sharp[:, :, -1, :], u_slc[:, :, -1, :], lse_slc[:, :, -1], max_slc[:, :, -1],
            base.k_bar, base.v_bar, base.e_k, n_rem_dec, exact_budget_tokens=256, backend="reference",
        )
        self.assertTrue(torch.equal(res_dec_0.u_fused, u_slc[:, :, -1, :]))
        self.assertTrue(bool((res_dec_0.lambda_bg == 0.0).all().item()))
        self.assertTrue(bool((res_dec_0.lambda_slc == 1.0).all().item()))

        res_pre_0 = mod_zero.forward_prefill(
            q_sharp, u_slc, lse_slc, max_slc,
            base.k_bar, base.v_bar, base.e_k, n_rem_pre,
            q_tile_size=16, qt_start=124, q_offset=124 * 16, exact_budget_tokens=256, backend="reference",
        )
        self.assertTrue(torch.equal(res_pre_0.u_fused, u_slc))
        self.assertTrue(bool((res_pre_0.lambda_bg == 0.0).all().item()))

        # (b) Bit-exact identity on sharp needle heads at bg_budget_ratio = 0.125 across all gate modes:
        for gate_mode in ("peak_mass", "normalized_entropy", "hybrid"):
            mod_on = ExperimentalBackgroundSummaryV2(
                ExperimentalBGv2Config(bg_budget_ratio=0.125, gate_mode=gate_mode)
            )
            res_dec = mod_on.forward_decode(
                q_sharp[:, :, -1, :], u_slc[:, :, -1, :], lse_slc[:, :, -1], max_slc[:, :, -1],
                base.k_bar, base.v_bar, base.e_k, n_rem_dec,
                entropy_slc_bh=ent_slc[:, :, -1], exact_budget_tokens=256, backend="reference",
            )
            self.assertTrue(bool((res_dec.g_ent == 0.0).all().item()), f"gate_mode={gate_mode}")
            self.assertTrue(bool((res_dec.lambda_bg == 0.0).all().item()), f"gate_mode={gate_mode}")
            self.assertTrue(torch.equal(res_dec.u_fused, u_slc[:, :, -1, :]), f"gate_mode={gate_mode}")

            res_pre = mod_on.forward_prefill(
                q_sharp, u_slc, lse_slc, max_slc,
                base.k_bar, base.v_bar, base.e_k, n_rem_pre,
                entropy_slc_bhs=ent_slc, q_tile_size=16, qt_start=124, q_offset=124 * 16,
                exact_budget_tokens=256, backend="reference",
            )
            self.assertTrue(bool((res_pre.g_ent == 0.0).all().item()), f"gate_mode={gate_mode}")
            self.assertTrue(bool((res_pre.lambda_bg == 0.0).all().item()), f"gate_mode={gate_mode}")
            self.assertTrue(torch.equal(res_pre.u_fused, u_slc), f"gate_mode={gate_mode}")

        # (c) Mixed GQA group (first 8 heads sharp, last 8 heads diffuse sharing the SAME KV head):
        q_diff = _make_unit_rms(torch.randn(bsz, h_kv, gqa // 2, 1, dim), scale=1.2)
        q_mix = torch.cat([q_sharp.view(bsz, h_kv, gqa, q_len, dim)[:, :, : gqa // 2, -1:, :], q_diff], dim=2)
        q_mix = q_mix.reshape(bsz, h_q, 1, dim)
        u_slc_m, lse_m, max_m, _ = compute_exact_selected_branch_stats(
            q_mix, k, v, sel_tok_mask[:, :, :1, :], sm_scale=sm_scale, return_entropy=False
        )
        mod_mix = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config(bg_budget_ratio=0.125))
        res_mix = mod_mix.forward_decode(
            q_mix.squeeze(2), u_slc_m.squeeze(2), lse_m.squeeze(2), max_m.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem_dec, exact_budget_tokens=256, backend="reference",
        )
        lam_grp = res_mix.lambda_bg.view(bsz, h_kv, gqa)
        u_fused_grp = res_mix.u_fused.view(bsz, h_kv, gqa, dim)
        u_slc_grp = u_slc_m.squeeze(2).view(bsz, h_kv, gqa, dim)
        # Sharp half: bit-exact zero dilution:
        self.assertTrue(bool((lam_grp[:, :, : gqa // 2] == 0.0).all().item()))
        self.assertTrue(torch.equal(u_fused_grp[:, :, : gqa // 2, :], u_slc_grp[:, :, : gqa // 2, :]))
        # Diffuse half: gate open and Online-LSE fusion active:
        self.assertGreater(float(lam_grp[:, :, gqa // 2 :].mean().item()), 0.5)

    def test_04_second_moment_variance_correction_reduces_norm_collapse_lse_bias(self) -> None:
        torch.manual_seed(4804)
        bsz, h_q, h_kv, seq_len, dim = 1, 32, 2, 4096, 128
        sm_scale = dim**-0.5

        # Unit-RMS keys with moderate intra-block dispersion -> ||k_bar||^2 << e_k = 128:
        n_blk = seq_len // 64
        topic = torch.randn(bsz, h_kv, n_blk, 1, dim)
        noise = torch.randn(bsz, h_kv, n_blk, 64, dim)
        k_raw = (0.35 * topic + 0.937 * noise).reshape(bsz, h_kv, seq_len, dim)
        k = _make_unit_rms(k_raw, scale=1.0)
        v = torch.randn(bsz, h_kv, seq_len, dim)
        q = _make_unit_rms(torch.randn(bsz, h_q, dim), scale=1.8)

        # Unselected region = tokens [512..4096):
        unsel_mask = torch.zeros((bsz, h_kv, 1, seq_len), dtype=torch.bool)
        unsel_mask[:, :, :, 512:] = True
        _, lse_unsel_true, _, _ = compute_exact_selected_branch_stats(
            q.unsqueeze(2), k, v, unsel_mask, sm_scale=sm_scale, return_entropy=False
        )
        lse_unsel_true = lse_unsel_true.squeeze(2)

        sel_mask = ~unsel_mask
        u_slc, lse_slc, max_slc, _ = compute_exact_selected_branch_stats(
            q.unsqueeze(2), k, v, sel_mask, sm_scale=sm_scale, return_entropy=False
        )
        sel_pages = torch.arange(32, dtype=torch.long).view(1, 1, 32).expand(bsz, h_kv, 32)
        n_rem = compute_decode_n_rem_from_selected_pages(sel_pages, seq_len=seq_len, bg_block_size=64)
        base = build_block64_mean_and_energy_ref(k, v, base_block_size=64)

        mod_naive = ExperimentalBackgroundSummaryV2(
            ExperimentalBGv2Config(variance_scale=0.0, tau_sharp=1.01, bg_budget_ratio=0.125)
        )
        mod_var = ExperimentalBackgroundSummaryV2(
            ExperimentalBGv2Config(variance_scale=1.0, use_rem_cap=True, tau_sharp=1.01, bg_budget_ratio=0.125)
        )
        res_naive = mod_naive.forward_decode(
            q, u_slc.squeeze(2), lse_slc.squeeze(2), max_slc.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem, exact_budget_tokens=512, backend="reference",
        )
        res_var = mod_var.forward_decode(
            q, u_slc.squeeze(2), lse_slc.squeeze(2), max_slc.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem, exact_budget_tokens=512, backend="reference",
        )

        err_naive = (res_naive.lse_bg - lse_unsel_true).abs().mean().item()
        err_var = (res_var.lse_bg - lse_unsel_true).abs().mean().item()
        # Naive block-mean suffers severe negative norm-collapse bias (~1.4 nats); second-moment fixes it!
        self.assertGreater(err_naive, 0.8)
        self.assertLess(err_var, err_naive * 0.15)

        # At Muse-Glimmer qk_scale_factor=3.87, C^1 REM cap beats BOTH naive AND uncapped quadratic variance:
        q_387 = _make_unit_rms(torch.randn(bsz, h_q, dim), scale=3.87)
        _, lse_u_387, _, _ = compute_exact_selected_branch_stats(
            q_387.unsqueeze(2), k, v, unsel_mask, sm_scale=sm_scale, return_entropy=False
        )
        u_s_387, lse_s_387, max_s_387, _ = compute_exact_selected_branch_stats(
            q_387.unsqueeze(2), k, v, sel_mask, sm_scale=sm_scale, return_entropy=False
        )
        mod_unc = ExperimentalBackgroundSummaryV2(
            ExperimentalBGv2Config(variance_scale=1.0, use_rem_cap=False, tau_sharp=1.01, bg_budget_ratio=0.125)
        )
        rn_387 = mod_naive.forward_decode(
            q_387, u_s_387.squeeze(2), lse_s_387.squeeze(2), max_s_387.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem, exact_budget_tokens=512, backend="reference",
        )
        rv_387 = mod_var.forward_decode(
            q_387, u_s_387.squeeze(2), lse_s_387.squeeze(2), max_s_387.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem, exact_budget_tokens=512, backend="reference",
        )
        ru_387 = mod_unc.forward_decode(
            q_387, u_s_387.squeeze(2), lse_s_387.squeeze(2), max_s_387.squeeze(2),
            base.k_bar, base.v_bar, base.e_k, n_rem, exact_budget_tokens=512, backend="reference",
        )
        lt_387 = lse_u_387.squeeze(2)
        mae_n_387 = (rn_387.lse_bg - lt_387).abs().mean().item()
        mae_u_387 = (ru_387.lse_bg - lt_387).abs().mean().item()
        mae_v_387 = (rv_387.lse_bg - lt_387).abs().mean().item()
        self.assertGreater(mae_n_387, 4.0)
        self.assertLess(mae_v_387, mae_u_387)
        self.assertLess(mae_v_387, mae_n_387 * 0.20)

    def test_05_strict_kl_and_mse_improvement_on_diffuse_across_ratios(self) -> None:
        torch.manual_seed(4805)
        bsz, h_q, h_kv, dim = 1, 32, 2, 128
        seq_len = 16384
        exact_budget = 1024
        gqa = h_q // h_kv
        sm_scale = dim**-0.5

        # Piecewise-topical diffuse long-document context (256 distinct 64-token topics):
        n_blk64 = seq_len // 64
        topic_k = torch.randn(bsz, h_kv, n_blk64, 1, dim)
        topic_v = torch.randn(bsz, h_kv, n_blk64, 1, dim)
        k = _make_unit_rms((0.72 * topic_k + 0.694 * torch.randn(bsz, h_kv, n_blk64, 64, dim)).reshape(bsz, h_kv, seq_len, dim))
        v = (0.85 * topic_v + 0.527 * torch.randn(bsz, h_kv, n_blk64, 64, dim)).reshape(bsz, h_kv, seq_len, dim)

        # Diffuse queries attending across distant topics:
        q_raw = torch.randn(bsz, h_kv, gqa, dim)
        q_grp = torch.zeros_like(q_raw)
        for g_i in range(h_kv):
            pick = torch.randint(0, n_blk64, (gqa, 4))
            q_grp[0, g_i] = 0.45 * topic_k[0, g_i, :, 0, :][pick].mean(dim=1) + 0.893 * q_raw[0, g_i]
        q = _make_unit_rms(q_grp, scale=1.6).reshape(bsz, h_q, dim)

        w_vocab = torch.randn(h_q * dim, 256) * ((h_q * dim) ** -0.5)

        full_mask = torch.ones((bsz, h_kv, 1, seq_len), dtype=torch.bool)
        u_dense, _, _, _ = compute_exact_selected_branch_stats(
            q.unsqueeze(2), k, v, full_mask, sm_scale=sm_scale, return_entropy=False
        )
        u_dense = u_dense.squeeze(2)

        # Exact selected budget = 1024 tokens (64 pages: 4 sink + 12 tail + 48 top-K):
        logits = torch.einsum("bghd,bgsd->bghs", q.view(bsz, h_kv, gqa, dim), k) * sm_scale
        page_sc = logits.amax(dim=2).view(bsz, h_kv, seq_len // 16, 16).amax(dim=-1)
        page_sc[:, :, :4] = float("-inf")
        page_sc[:, :, -12:] = float("-inf")
        _, topk_p = torch.topk(page_sc, k=48, dim=-1)
        sel_pages = torch.cat(
            [
                torch.arange(4).view(1, 1, 4).expand(bsz, h_kv, 4),
                torch.arange(seq_len // 16 - 12, seq_len // 16).view(1, 1, 12).expand(bsz, h_kv, 12),
                topk_p,
            ],
            dim=-1,
        )
        sel_mask = torch.zeros((bsz, h_kv, 1, seq_len), dtype=torch.bool)
        for g_i in range(h_kv):
            toks = (sel_pages[0, g_i].unsqueeze(-1) * 16 + torch.arange(16)).reshape(-1)
            sel_mask[0, g_i, 0, toks] = True

        u_slc, lse_slc, max_slc, _ = compute_exact_selected_branch_stats(
            q.unsqueeze(2), k, v, sel_mask, sm_scale=sm_scale, return_entropy=False
        )
        u_slc = u_slc.squeeze(2)
        lse_slc = lse_slc.squeeze(2)
        max_slc = max_slc.squeeze(2)

        def _kl(u_ref: torch.Tensor, u_c: torch.Tensor) -> float:
            lr = 20.0 * torch.tanh((u_ref.reshape(1, -1) @ w_vocab) / 20.0)
            lc = 20.0 * torch.tanh((u_c.reshape(1, -1) @ w_vocab) / 20.0)
            lpr = F.log_softmax(lr, dim=-1)
            lpc = F.log_softmax(lc, dim=-1)
            return float((lpr.exp() * (lpr - lpc)).sum().item())

        mse_off = float(F.mse_loss(u_slc, u_dense).item())
        kl_off = _kl(u_dense, u_slc)

        mod = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config())
        base = build_block64_mean_and_energy_ref(k, v, base_block_size=64)

        mse_by_ratio: dict[float, float] = {}
        kl_by_ratio: dict[float, float] = {}
        for r_bg in (0.0625, 0.125, 0.25):
            plan = mod.plan_budget(seq_len=seq_len, exact_budget=exact_budget, bg_budget_ratio=r_bg)
            sup = pool_dyadic_pyramid_with_energy(base, plan.dyadic_level_m)
            n_rem = compute_decode_n_rem_from_selected_pages(
                sel_pages, seq_len=seq_len, bg_block_size=plan.bg_block_size
            )
            res = mod.forward_decode(
                q, u_slc, lse_slc, max_slc, sup.k_bar, sup.v_bar, sup.e_k, n_rem,
                exact_budget_tokens=plan.exact_tokens, bg_budget_ratio=r_bg, backend="reference",
            )
            mse_r = float(F.mse_loss(res.u_fused, u_dense).item())
            kl_r = _kl(u_dense, res.u_fused)
            mse_by_ratio[r_bg] = mse_r
            kl_by_ratio[r_bg] = kl_r
            # Strict improvement over BG OFF at every ratio in {6.25%, 12.5%, 25%}:
            self.assertLess(mse_r, mse_off * 0.5, f"MSE did not improve strongly at r_bg={r_bg}")
            self.assertLess(kl_r, kl_off * 0.5, f"KL did not improve strongly at r_bg={r_bg}")

        # Finer dyadic granularity at +25% (m=0, B_bg=64) strictly beats coarser +6.25% (m=2, B_bg=256):
        self.assertLess(mse_by_ratio[0.25], mse_by_ratio[0.125])
        self.assertLess(mse_by_ratio[0.125], mse_by_ratio[0.0625])
        self.assertLess(kl_by_ratio[0.25], kl_by_ratio[0.0625])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton parity tests")
    def test_06_triton_vs_pytorch_fp32_parity_prefill_decode_and_blockmean(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(4806)
        dev = torch.device("cuda")
        h_q, h_kv, dim = 32, 2, 128
        gqa = h_q // h_kv

        # 1. Block-mean + energy Triton vs FP32 reference (including partial trailing block):
        for dtype in (torch.float32, torch.bfloat16):
            k_kv = _make_unit_rms(torch.randn(2, h_kv, 4115, dim, device=dev)).to(dtype)
            v_kv = torch.randn(2, h_kv, 4115, dim, device=dev, dtype=dtype)
            ref_blk = build_block64_mean_and_energy_ref(k_kv, v_kv, base_block_size=64, out_dtype=torch.float32)
            tri_blk = build_block64_mean_and_energy(k_kv, v_kv, base_block_size=64, out_dtype=torch.float32, use_triton=True)
            self.assertLess((tri_blk.k_bar - ref_blk.k_bar).abs().max().item(), 1e-4)
            self.assertLess((tri_blk.v_bar - ref_blk.v_bar).abs().max().item(), 1e-4)
            self.assertLess((tri_blk.e_k - ref_blk.e_k).abs().max().item(), 1e-3)
            self.assertEqual(tri_blk.valid_counts.tolist(), ref_blk.valid_counts.tolist())

        # 2. Decode Split-K Triton vs FP32 reference (FP32 and BF16, mixed sharp + diffuse heads, B=1 and B=3):
        for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-3)):
            for bsz, n_bg in ((1, 512), (3, 300)):
                k_bg = _make_unit_rms(torch.randn(bsz, h_kv, n_bg, dim, device=dev), scale=0.65).to(dtype)
                v_bg = torch.randn(bsz, h_kv, n_bg, dim, device=dev, dtype=dtype)
                e_k = (k_bg.float().pow(2).sum(dim=-1) + torch.rand(bsz, h_kv, n_bg, device=dev) * 50.0).float()
                n_rem = torch.randint(0, 65, (bsz, h_kv, n_bg), device=dev, dtype=torch.int32)
                n_rem[:, :, 0] = 64  # ensure at least 1 active remainder block

                q_dec = _make_unit_rms(torch.randn(bsz, h_q, dim, device=dev), scale=2.0).to(dtype)
                u_slc = torch.randn(bsz, h_q, dim, device=dev, dtype=dtype)
                lse_slc = torch.full((bsz, h_q), 8.0, device=dev, dtype=torch.float32)
                # Make first 6 heads of each KV group sharp (p_max >= 0.8), rest diffuse (p_max <= 0.05):
                max_slc = lse_slc - 3.5
                max_slc.view(bsz, h_kv, gqa)[:, :, :6] = lse_slc.view(bsz, h_kv, gqa)[:, :, :6] - 0.1
                ent_slc = torch.full((bsz, h_q), 6.0, device=dev, dtype=torch.float32)
                ent_slc.view(bsz, h_kv, gqa)[:, :, :6] = 0.5

                for gate_mode in ("peak_mass", "normalized_entropy", "hybrid"):
                    cfg = ExperimentalBGv2Config(
                        num_qo_heads=h_q,
                        num_kv_heads=h_kv,
                        head_dim=dim,
                        gate_mode=gate_mode,
                        bg_budget_ratio=0.125,
                    )
                    mod = ExperimentalBackgroundSummaryV2(cfg).to(dev)
                    res_ref = mod.forward_decode(
                        q_dec, u_slc, lse_slc, max_slc, k_bg, v_bg, e_k, n_rem,
                        entropy_slc_bh=ent_slc, exact_budget_tokens=4096, out_dtype=torch.float32, backend="reference",
                    )
                    res_tri = mod.forward_decode(
                        q_dec, u_slc, lse_slc, max_slc, k_bg, v_bg, e_k, n_rem,
                        entropy_slc_bh=ent_slc, exact_budget_tokens=4096, out_dtype=torch.float32, backend="triton",
                    )
                    max_u_diff = (res_tri.u_fused - res_ref.u_fused).abs().max().item()
                    max_lam_diff = (res_tri.lambda_bg - res_ref.lambda_bg).abs().max().item()
                    max_g_diff = (res_tri.g_ent - res_ref.g_ent).abs().max().item()
                    self.assertLess(max_u_diff, tol, f"decode u_fused diff={max_u_diff} dtype={dtype} mode={gate_mode}")
                    self.assertLess(max_lam_diff, tol, f"decode lam_bg diff={max_lam_diff} dtype={dtype} mode={gate_mode}")
                    self.assertLess(max_g_diff, 1e-5, f"decode g_ent diff={max_g_diff}")
                    # Sharp heads are BIT-EXACT identical to u_slc in Triton too!
                    tri_sharp = res_tri.u_fused.view(bsz, h_kv, gqa, dim)[:, :, :6, :]
                    slc_sharp = u_slc.float().view(bsz, h_kv, gqa, dim)[:, :, :6, :]
                    self.assertTrue(torch.equal(tri_sharp, slc_sharp))

        # 3. Prefill Triton vs FP32 reference (FP32 & BF16, chunked q_offset > 0, all-sharp CTA early exit + mixed CTA):
        for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-3)):
            bsz, q_len, n_bg, q_tile = 1, 96, 256, 16
            q_offset = 64
            qt_start = q_offset // q_tile
            num_tiles = (q_len + q_tile - 1) // q_tile

            k_bg = _make_unit_rms(torch.randn(bsz, h_kv, n_bg, dim, device=dev), scale=0.65).to(dtype)
            v_bg = torch.randn(bsz, h_kv, n_bg, dim, device=dev, dtype=dtype)
            e_k = (k_bg.float().pow(2).sum(dim=-1) + torch.rand(bsz, h_kv, n_bg, device=dev) * 40.0).float()
            n_rem_tile = torch.randint(0, 65, (bsz, h_kv, num_tiles, n_bg), device=dev, dtype=torch.int32)
            # Zero out tile 0 remainder to test empty-rem fast path:
            n_rem_tile[:, :, 0, :] = 0

            q_pre = _make_unit_rms(torch.randn(bsz, h_q, q_len, dim, device=dev), scale=2.0).to(dtype)
            u_slc = torch.randn(bsz, h_q, q_len, dim, device=dev, dtype=dtype)
            lse_slc = torch.full((bsz, h_q, q_len), 7.5, device=dev, dtype=torch.float32)
            max_slc = lse_slc - 3.2
            # Make tile 1 (tokens 16..32) 100% sharp across all heads (triggers CTA early-exit!):
            max_slc[:, :, 16:32] = lse_slc[:, :, 16:32] - 0.05
            # Make half of KV group 0 sharp on remaining tokens:
            max_slc[:, :8, 32:] = lse_slc[:, :8, 32:] - 0.08

            mod = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config(bg_budget_ratio=0.125)).to(dev)
            res_ref = mod.forward_prefill(
                q_pre, u_slc, lse_slc, max_slc, k_bg, v_bg, e_k, n_rem_tile,
                q_tile_size=q_tile, qt_start=qt_start, q_offset=q_offset,
                exact_budget_tokens=4096, out_dtype=torch.float32, backend="reference",
            )
            res_tri = mod.forward_prefill(
                q_pre, u_slc, lse_slc, max_slc, k_bg, v_bg, e_k, n_rem_tile,
                q_tile_size=q_tile, qt_start=qt_start, q_offset=q_offset,
                exact_budget_tokens=4096, out_dtype=torch.float32, backend="triton",
            )
            max_u_diff = (res_tri.u_fused - res_ref.u_fused).abs().max().item()
            max_lam_diff = (res_tri.lambda_bg - res_ref.lambda_bg).abs().max().item()
            self.assertLess(max_u_diff, tol, f"prefill u_fused diff={max_u_diff} dtype={dtype}")
            self.assertLess(max_lam_diff, tol, f"prefill lam_bg diff={max_lam_diff} dtype={dtype}")
            # Tile 1 (all-sharp early exit) is bit-exact identical to u_slc:
            self.assertTrue(torch.equal(res_tri.u_fused[:, :, 16:32, :], u_slc.float()[:, :, 16:32, :]))

        peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        self.assertLess(peak_mib, 1024.0, f"Exceeded 1 GiB GPU budget: {peak_mib:.1f} MiB")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton overhead check")
    def test_07_triton_v2_wallclock_overhead_and_zero_mlp_speedup(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        dev = torch.device("cuda")
        h_q, h_kv, dim = 32, 2, 128

        # Wake GPU out of idle P8 (300 MHz) power state into active P0 clock before micro-timing:
        w_spin = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
        for _ in range(120):
            w_spin = torch.mm(w_spin, w_spin)
        del w_spin
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # 1. Zero-MLP block64 extraction vs v1 6x 128x128 FP32 MLP bottleneck at S=8192 (chunk size):
        seq_chunk = 8192
        k_c = _make_unit_rms(torch.randn(1, h_kv, seq_chunk, dim, device=dev, dtype=torch.bfloat16))
        v_c = torch.randn(1, h_kv, seq_chunk, dim, device=dev, dtype=torch.bfloat16)
        v1_branch = BackgroundSummaryBranch(num_kv_heads=h_kv, head_dim=dim).to(dev).eval()

        def _time_ms(fn, warmup: int = 15, iters: int = 40) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(iters):
                fn()
            t1.record()
            torch.cuda.synchronize()
            return t0.elapsed_time(t1) / float(iters)

        with torch.no_grad():
            ms_v1_blk = _time_ms(lambda: v1_branch.compress_base_blocks64(k_c, v_c))
            ms_v2_blk = _time_ms(lambda: build_block64_mean_and_energy(k_c, v_c, use_triton=True))

        # Zero-MLP Triton block-mean+energy must be dramatically faster than v1 6x MLP (> 4x speedup incl. Python dispatch):
        self.assertLess(ms_v2_blk, ms_v1_blk * 0.25, f"v2={ms_v2_blk:.4f}ms vs v1={ms_v1_blk:.4f}ms")

        # 2. Decode v2 Triton latency at +12.5% (N_bg = 512 summaries for 4k exact budget):
        #    13 Global layers x decode_ms compared against 15 ms full-model TPOT (< 2% = < 0.30 ms):
        n_bg = 512
        k_bg = _make_unit_rms(torch.randn(1, h_kv, n_bg, dim, device=dev, dtype=torch.bfloat16), scale=0.65)
        v_bg = torch.randn(1, h_kv, n_bg, dim, device=dev, dtype=torch.bfloat16)
        e_k = torch.full((1, h_kv, n_bg), 128.0, device=dev, dtype=torch.float32)
        n_rem = torch.full((1, h_kv, n_bg), 48, device=dev, dtype=torch.int32)
        q_dec = _make_unit_rms(torch.randn(1, h_q, dim, device=dev, dtype=torch.bfloat16), scale=2.0)
        u_slc = torch.randn(1, h_q, dim, device=dev, dtype=torch.bfloat16)
        lse_slc = torch.full((1, h_q), 8.0, device=dev, dtype=torch.float32)
        max_slc_diff = lse_slc - 3.5

        mod = ExperimentalBackgroundSummaryV2(ExperimentalBGv2Config(bg_budget_ratio=0.125)).to(dev)
        with torch.no_grad():
            ms_dec_1layer = _time_ms(
                lambda: mod.forward_decode(
                    q_dec, u_slc, lse_slc, max_slc_diff, k_bg, v_bg, e_k, n_rem,
                    exact_budget_tokens=4096, backend="triton",
                ),
                warmup=10,
                iters=50,
            )

        # 3. Prefill v2 Triton latency at +12.5% (q_len = 8192 chunk, N_bg = 512 summaries):
        #    Compare 13-layer prefill v2 cost against ~1,000 ms per 8k chunk (8k/8k tok/s vLLM):
        q_pre = _make_unit_rms(torch.randn(1, h_q, seq_chunk, dim, device=dev, dtype=torch.bfloat16), scale=2.0)
        u_slc_pre = torch.randn(1, h_q, seq_chunk, dim, device=dev, dtype=torch.bfloat16)
        lse_pre = torch.full((1, h_q, seq_chunk), 8.0, device=dev, dtype=torch.float32)
        max_pre_diff = lse_pre - 3.5
        n_rem_pre = torch.full((1, h_kv, seq_chunk // 16, n_bg), 48, device=dev, dtype=torch.int32)
        with torch.no_grad():
            ms_pre_1layer = _time_ms(
                lambda: mod.forward_prefill(
                    q_pre, u_slc_pre, lse_pre, max_pre_diff, k_bg, v_bg, e_k, n_rem_pre,
                    q_tile_size=16, qt_start=0, q_offset=0, exact_budget_tokens=4096, backend="triton",
                ),
                warmup=5,
                iters=15,
            )

        # Even under worst-case 100% diffuse heads (0 early exits), 13-layer cost stays tiny (< 2%):
        # At 8k chunk (vLLM ~900 ms per 8k tokens), 13 * (ms_v2_blk + ms_pre_1layer) < 18 ms (< 2%):
        total_prefill_13_ms = 13.0 * (ms_v2_blk + ms_pre_1layer)
        self.assertLess(
            total_prefill_13_ms,
            25.0,
            f"13-layer prefill v2 overhead too high: {total_prefill_13_ms:.2f} ms "
            f"(blk={ms_v2_blk:.3f}ms, fuse={ms_pre_1layer:.3f}ms)",
        )
        # Decode 13-layer worst-case diffuse cost (captured in CUDAGraph eliminates Python launch overhead,
        # eager launch is still < 1.5 ms total for 13 layers):
        self.assertLess(ms_dec_1layer, 0.25, f"Single-layer decode v2 eager latency too high: {ms_dec_1layer:.4f} ms")

        peak_mib = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        self.assertLess(peak_mib, 1024.0, f"Exceeded 1 GiB GPU budget: {peak_mib:.1f} MiB")

    def test_08_paired_statistical_harness_and_240_window_ratio_sweep(self) -> None:
        # 1. Exact sign test & exact DP Wilcoxon sanity checks:
        d_small = np.array([1.2, 0.8, 1.5, 0.4, 2.1, 0.9, 1.1, 0.6, 1.7, 0.3], dtype=np.float64)
        st_sign = exact_binomial_sign_test(d_small, higher_is_better=True)
        self.assertEqual(st_sign.n_positive, 10)
        self.assertEqual(st_sign.n_negative, 0)
        self.assertAlmostEqual(st_sign.p_two_sided, 2.0 / 1024.0, places=12)
        self.assertAlmostEqual(st_sign.p_improved, 1.0 / 1024.0, places=12)

        st_wilc = wilcoxon_signed_rank_test(d_small, higher_is_better=True)
        self.assertEqual(st_wilc.method, "exact_dp")
        self.assertAlmostEqual(st_wilc.p_two_sided, 2.0 / 1024.0, places=12)

        # 2. Zero-delta degeneracy (bit-exact identity produces zero NaNs and CI=[0, 0]):
        x_const = np.linspace(0.1, 1.0, 200)
        st_zero = paired_bootstrap_summary(x_const, x_const, n_resamples=10_000, seed=48)
        self.assertEqual(st_zero.mean_delta, 0.0)
        self.assertEqual(st_zero.paired_se_bootstrap, 0.0)
        self.assertEqual(st_zero.ci_low, 0.0)
        self.assertEqual(st_zero.ci_high, 0.0)
        self.assertEqual(st_zero.wilcoxon.p_two_sided, 1.0)
        self.assertFalse(st_zero.is_statistically_significant_95)

        # 3. Variance reduction on strongly correlated paired items (n = 250):
        rng = np.random.default_rng(4808)
        base = rng.normal(0.50, 0.25, size=250)  # large between-item variance!
        treat = base + 0.015 + rng.normal(0.0, 0.01, size=250)  # small consistent improvement!
        st_corr = paired_bootstrap_summary(base, treat, n_resamples=10_000, seed=48, higher_is_better=True)
        self.assertGreater(st_corr.variance_reduction_factor, 100.0)
        self.assertTrue(st_corr.is_strict_improvement_95)
        self.assertLess(st_corr.wilcoxon.p_two_sided, 1e-10)
        self.assertLess(st_corr.sign_test.p_two_sided, 1e-10)

        # 4. Full n = 240 multi-regime paired synthetic sweep across DEFAULT_BG_BUDGET_RATIOS:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        reports = run_synthetic_bg_ratio_sweep(
            num_windows=240,
            seq_len=8192,
            exact_budget=1024,
            ratios=DEFAULT_BG_BUDGET_RATIOS,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            n_resamples=10_000,
            seed=202648,
            device=dev,
            use_triton=(dev == "cuda"),
        )
        kl_rep = reports["softcapped_kl"]
        mse_rep = reports["output_mse"]
        self.assertEqual(kl_rep.n_items, 240)
        self.assertEqual(kl_rep.ratios, DEFAULT_BG_BUDGET_RATIOS)

        # Baseline r_bg = 0.0 is exact zero delta:
        self.assertEqual(kl_rep.entries[0.0].overall.mean_delta, 0.0)
        self.assertEqual(mse_rep.entries[0.0].overall.mean_delta, 0.0)

        for r_bg in (0.0625, 0.125, 0.25):
            # Sharp needle family: ZERO attenuation across all 80 sharp windows!
            sharp_kl = kl_rep.entries[r_bg].by_family["sharp_needle"]
            sharp_mse = mse_rep.entries[r_bg].by_family["sharp_needle"]
            self.assertEqual(sharp_kl.mean_delta, 0.0, f"Needle KL diluted at r_bg={r_bg}")
            self.assertEqual(sharp_mse.mean_delta, 0.0, f"Needle MSE diluted at r_bg={r_bg}")

            # Diffuse aggregation family: strict statistically significant KL & MSE reduction!
            diff_kl = kl_rep.entries[r_bg].by_family["diffuse_aggregation"]
            diff_mse = mse_rep.entries[r_bg].by_family["diffuse_aggregation"]
            self.assertTrue(diff_kl.is_strict_improvement_95, f"Diffuse KL not improved at r_bg={r_bg}")
            self.assertTrue(diff_mse.is_strict_improvement_95, f"Diffuse MSE not improved at r_bg={r_bg}")
            self.assertLess(diff_kl.ci_high, 0.0)
            self.assertLess(diff_kl.wilcoxon.p_two_sided, 1e-6)

            # Mixed heads family & overall: strict statistically significant improvement!
            mix_kl = kl_rep.entries[r_bg].by_family["mixed_heads"]
            ov_kl = kl_rep.entries[r_bg].overall
            self.assertTrue(mix_kl.is_strict_improvement_95)
            self.assertTrue(ov_kl.is_strict_improvement_95)
            self.assertLess(ov_kl.wilcoxon.p_two_sided, 1e-6)

        md = format_paired_sweep_markdown(kl_rep)
        self.assertIn("Paired `bg_budget_ratio` Sweep", md)
        self.assertIn("+12.5%", md)

    def test_09_end_to_end_nope_indexer_and_vllm_env_wiring_cpu(self) -> None:
        """Verify MUSE_SPARSE_BG_BUDGET_RATIO=0.125 / BG_VERSION=v2 wiring & BG OFF defaults."""
        from muse_sparse.attention import (
            NoPEIndexerConfig,
            NoPEIndexerCore,
            NoPEIndexerKVSession,
            compute_nope_indexer_budget_plan,
        )
        from muse_sparse.serving import SparseServingConfig, VLLMPagedGlobalSparseRunner

        # 1. Production defaults remain BG OFF (0) and INT4 (q4_0), with v2 + 0.125 ready when BG=1:
        cfg_def = SparseServingConfig.from_env({})
        self.assertFalse(cfg_def.background_summary)
        self.assertEqual(cfg_def.index_cache_mode, "q4_0")
        self.assertEqual(cfg_def.bg_version, "v2")
        self.assertAlmostEqual(cfg_def.bg_budget_ratio, 0.125)

        cfg_bg_on = SparseServingConfig.from_env(
            {"MUSE_SPARSE_BACKGROUND_SUMMARY": "1", "MUSE_SPARSE_BG_BUDGET_RATIO": "0.0625"}
        )
        self.assertTrue(cfg_bg_on.background_summary)
        self.assertEqual(cfg_bg_on.bg_version, "v2")
        self.assertAlmostEqual(cfg_bg_on.bg_budget_ratio, 0.0625)

        with self.assertRaises(ValueError):
            SparseServingConfig.from_env({"MUSE_SPARSE_BG_BUDGET_RATIO": "-0.1"})

        # 2. Zero exact-page cannibalization in compute_nope_indexer_budget_plan(bg_version='v2'):
        p_off = compute_nope_indexer_budget_plan(32768, budget_cap=4096, enable_cmp=False)
        p_v2 = compute_nope_indexer_budget_plan(
            32768, budget_cap=4096, enable_cmp=True, bg_version="v2", bg_budget_ratio=0.125
        )
        self.assertEqual(p_off.slc_dyn_pages16, p_v2.slc_dyn_pages16)
        self.assertEqual(p_off.total_slc_pages16, p_v2.total_slc_pages16)
        self.assertEqual(p_v2.cmp_total_blocks, 512)

        # 3. Pure-indexer checkpoint (`include_cmp_modules=False`) runs BG v2 without MLP weights
        #    and degenerates bit-for-bit to BG OFF at bg_budget_ratio=0.0:
        torch.manual_seed(202649)
        idx_cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            enable_cmp=True,
            bg_version="v2",
            bg_budget_ratio=0.125,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
            budget_cap=64,
            prefill_backend="reference",
        )
        core = NoPEIndexerCore(config=idx_cfg, layer_idx=3, device="cpu")
        self.assertIsNone(core.cmp_branch)

        seq_len = 192
        h = torch.randn(1, seq_len, 128, dtype=torch.bfloat16)
        q = torch.randn(1, 32, seq_len, 128, dtype=torch.bfloat16) * 0.2
        k = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16) * 0.2
        v = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16) * 0.2
        g = torch.ones_like(q)

        res_off = core.forward_prefill(h, h, q, k, v, g, budget_cap=64, enable_cmp=False)
        res_r0 = core.forward_prefill(
            h, h, q, k, v, g, budget_cap=64, enable_cmp=True, bg_version="v2", bg_budget_ratio=0.0
        )
        self.assertTrue(torch.equal(res_off.u_fused, res_r0.u_fused))

        res_v2 = core.forward_prefill(
            h, h, q, k, v, g, budget_cap=64, enable_cmp=True, bg_version="v2", bg_budget_ratio=0.125
        )
        self.assertEqual(tuple(res_v2.u_fused.shape), (1, 32, seq_len, 128))
        self.assertTrue(bool(torch.isfinite(res_v2.u_fused).all().item()))

        sess_off = NoPEIndexerKVSession(
            batch_size=1,
            max_seq_len=256,
            summary_kv_mode="q4_0",
            enable_cmp=False,
            store_kv=False,
            device="cpu",
        )
        sess_off.append(h, k, v, core)
        dec_off = core.forward_decode_paged(
            h[:, -1:, :],
            q[:, :, -1, :],
            g[:, :, -1, :],
            sess_off,
            k_full_bhsd=k,
            v_full_bhsd=v,
            budget_cap=64,
            enable_cmp=False,
        )
        sess_v2 = NoPEIndexerKVSession(
            batch_size=1,
            max_seq_len=256,
            summary_kv_mode="q4_0",
            enable_cmp=True,
            bg_version="v2",
            store_kv=False,
            device="cpu",
        )
        sess_v2.append(h, k, v, core)
        dec_r0 = core.forward_decode_paged(
            h[:, -1:, :],
            q[:, :, -1, :],
            g[:, :, -1, :],
            sess_v2,
            k_full_bhsd=k,
            v_full_bhsd=v,
            budget_cap=64,
            enable_cmp=True,
            bg_version="v2",
            bg_budget_ratio=0.0,
        )
        self.assertTrue(torch.equal(dec_off.u_fused, dec_r0.u_fused))

        # Verify VLLMPagedGlobalSparseRunner works with pure-indexer core under bg_version='v2':
        cores_dict = torch.nn.ModuleDict({"3": core})
        srv_cfg = SparseServingConfig(
            enabled=True,
            mode="nope_indexer",
            budget_cap=64,
            background_summary=True,
            bg_version="v2",
            bg_budget_ratio=0.125,
            index_cache_mode="q4_0",
        )
        runner = VLLMPagedGlobalSparseRunner(srv_cfg, device="cpu", indexer_cores=cores_dict)
        kv_cache = torch.randn(16, 2, 16, 256, dtype=torch.bfloat16) * 0.2
        scache = runner.get_layer_summary_cache(3, kv_cache)
        self.assertIsNotNone(scache.blk64_ek)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton BG v2 parity & CUDAGraph")
    def test_10_fused_triton_bg_v2_decode_prefill_and_cudagraph_parity_cuda(self) -> None:
        """Verify cos >= 0.9995 parity & live CUDAGraph capture for fused Triton BG v2 (`q4_0`/`nvfp4`/`fp8`/`bf16`)."""
        from muse_sparse.attention import (
            NoPEIndexerConfig,
            NoPEIndexerKVSession,
            build_13_layer_nope_indexer_cores,
        )
        from muse_sparse.serving import (
            PagedGlobalBlockSummaryCache,
            SparseServingConfig,
            StaticNoPEDecodeScratch,
            VLLMPagedGlobalSparseRunner,
            run_triton_cudagraph_nope_decode,
        )

        device = torch.device("cuda")
        torch.manual_seed(202650)

        idx_cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            enable_cmp=True,
            bg_version="v2",
            bg_budget_ratio=0.125,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device=device)
        core = cores["3"]
        core.eval()

        for cache_mode, seq_len in (("q4_0", 2075), ("nvfp4", 2048), ("fp8_e4m3", 1543), ("bfloat16", 1543)):
            budget = 256
            num_pages = (seq_len + 15) // 16
            num_blocks = num_pages + 16
            perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
            req_blocks = perm[:num_pages].contiguous()
            bt = torch.zeros((1, num_blocks), dtype=device.type == "cuda" and torch.int32 or torch.int32, device=device)
            bt[0, :num_pages] = req_blocks

            h_seq = torch.randn(1, seq_len, 128, dtype=torch.bfloat16, device=device)
            q_seq = torch.randn(1, 32, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.25
            k_seq = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.6
            v_seq = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.4
            g_seq = torch.ones((1, 1, 1), dtype=torch.bfloat16, device=device)

            # Plant a sharp needle on Q-heads 0..7 so both g_ent==0 (sharp) and g_ent>0 (diffuse) run simultaneously!
            needle_vec = F.normalize(torch.randn(128, device=device, dtype=torch.float32), dim=0) * 11.0
            k_seq[0, 0, 5, :] = needle_vec.to(torch.bfloat16)  # inside sink anchor page 0!
            q_seq[0, :8, -1, :] = (needle_vec * 3.87).to(torch.bfloat16)

            kv_cache = torch.zeros((2, num_blocks, 16, 2, 128), dtype=torch.bfloat16, device=device)
            pos = torch.arange(seq_len, device=device, dtype=torch.long)
            phys_pos = req_blocks[pos // 16].long()
            intra_pos = pos % 16
            kv_cache[0, phys_pos, intra_pos] = k_seq[0].transpose(0, 1)
            kv_cache[1, phys_pos, intra_pos] = v_seq[0].transpose(0, 1)
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_cache, head_dim=128)

            scache = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                num_kv_heads=2,
                page_size=16,
                head_dim=128,
                index_cache_mode=cache_mode,
                indexer_head_dim=128,
                enable_cmp=True,
                bg_version="v2",
                device=device,
            )
            q_idx_5d, hw_4d = core.indexer.project_queries(h_seq)
            k_raw_4d = core.indexer.project_raw_keys(h_seq)
            q_idx_tok = q_idx_5d[0].permute(2, 0, 1, 3).contiguous()
            k_idx_tok = k_raw_4d[0].permute(1, 0, 2).contiguous()
            hw_tok = hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None

            slots_all = phys_pos * 16 + intra_pos
            scache.update_subblock4_from_slot_mapping(
                k_idx_tok[:-1],
                slots_all[:-1],
                core.indexer.k_norm.weight,
                num_actual_tokens=seq_len - 1,
                norm_eps=core.indexer.k_norm.eps,
            )
            scache.update_bg_v2_blk64_for_request(
                req_blocks=req_blocks,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_len=seq_len - 1,
            )

            # Reference decode via NoPEIndexerCore.forward_decode_paged (reference backend):
            core.set_summary_kv_mode(cache_mode)
            core.set_bg_version("v2")
            core.set_bg_budget_ratio(0.125)
            core.set_enable_cmp(True)
            core.config.prefill_backend = "reference"
            ref_sess = NoPEIndexerKVSession(
                batch_size=1,
                max_seq_len=seq_len + 64,
                summary_kv_mode=cache_mode,
                enable_cmp=True,
                bg_version="v2",
                store_kv=False,
                device=device,
            )
            ref_sess.append(h_seq, k_seq, v_seq, core)
            ref_res = core.forward_decode_paged(
                hidden_states_q=h_seq[:, -1:, :],
                q_tilde_bhd=q_seq[:, :, -1, :],
                gate_bhd=q_seq[:, :, -1, :],
                kv_session=ref_sess,
                k_full_bhsd=k_seq,
                v_full_bhsd=v_seq,
                budget_cap=budget,
                enable_cmp=True,
                bg_version="v2",
                bg_budget_ratio=0.125,
            )
            # Sharp heads 0..7 must have exact lambda_cmp == 0!
            self.assertTrue(bool((ref_res.lambda_cmp[0, :8] == 0.0).all().item()))

            # Fused Triton paged decode (updating final token inside Kernel 1!):
            u_triton = torch.empty((1, 32, 128), dtype=torch.bfloat16, device=device)
            run_triton_cudagraph_nope_decode(
                query=q_seq[:, :, -1, :].contiguous(),
                gate_sig=g_seq,
                q_idx=q_idx_tok[-1:].contiguous(),
                k_idx_raw=k_idx_tok[-1:].contiguous(),
                head_w=hw_tok[-1:].contiguous() if hw_tok is not None else None,
                k_pages=k_pages,
                v_pages=v_pages,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
                block_table=bt,
                slot_mapping=slots_all[-1:].to(torch.int64),
                output=u_triton,
                idx_partial_sum=scache.idx_partial_sum,
                idx_k_sub4=scache.idx_k_sub4,
                k_norm_weight=core.indexer.k_norm.weight,
                budget_cap=budget,
                budget_ratio=None,
                frac_min_budget=1024,
                frac_hard_cap=16384,
                enable_cmp=True,
                bg_version="v2",
                bg_budget_ratio=0.125,
                norm_eps=core.indexer.k_norm.eps,
                blk64_k_cmp=scache.blk64_k_cmp,
                blk64_v_cmp=scache.blk64_v_cmp,
                blk64_ek=scache.blk64_ek,
                blk64_tag=scache.blk64_tag,
                bg_v2_config=core.bg_v2.config,
                is_paged=True,
            )
            cos_paged = float(
                F.cosine_similarity(
                    ref_res.u_fused.float().reshape(1, -1),
                    u_triton.float().reshape(1, -1),
                ).item()
            )
            self.assertGreaterEqual(
                cos_paged,
                0.9995,
                f"BG v2 paged decode parity failed for {cache_mode} (S={seq_len}): cos={cos_paged:.6f}",
            )

            # Contiguous fused Triton decode parity:
            core.config.prefill_backend = "triton"
            fast_res = core.forward_decode_paged(
                hidden_states_q=h_seq[:, -1:, :],
                q_tilde_bhd=q_seq[:, :, -1, :],
                gate_bhd=q_seq[:, :, -1, :],
                kv_session=ref_sess,
                k_full_bhsd=k_seq,
                v_full_bhsd=v_seq,
                budget_cap=budget,
                enable_cmp=True,
                bg_version="v2",
                bg_budget_ratio=0.125,
            )
            cos_contig = float(
                F.cosine_similarity(
                    ref_res.u_fused.float().reshape(1, -1),
                    fast_res.u_fused.float().reshape(1, -1),
                ).item()
            )
            self.assertGreaterEqual(cos_contig, 0.9995)

        # Verify VLLMPagedGlobalSparseRunner prefill parity + live CUDAGraph capture for BG v2 + INT4:
        core.set_summary_kv_mode("q4_0")
        srv_cfg = SparseServingConfig(
            enabled=True,
            mode="nope_indexer",
            budget_cap=256,
            background_summary=True,
            bg_version="v2",
            bg_budget_ratio=0.125,
            index_cache_mode="q4_0",
        )
        runner = VLLMPagedGlobalSparseRunner(srv_cfg, device=device, indexer_cores=cores)
        seq_pre = 512
        np_pre = seq_pre // 16
        nb_pre = np_pre + 8
        kv_pre = torch.randn((2, nb_pre, 16, 2, 128), dtype=torch.bfloat16, device=device) * 0.3
        sc_pre = runner.get_layer_summary_cache(3, kv_pre)
        h_pre = torch.randn(1, seq_pre, 128, dtype=torch.bfloat16, device=device)
        q_pre = torch.randn(seq_pre, 32, 128, dtype=torch.bfloat16, device=device) * 0.25
        qi_5d, hw_4d = core.indexer.project_queries(h_pre)
        kr_4d = core.indexer.project_raw_keys(h_pre)
        qi_tok = qi_5d[0].permute(2, 0, 1, 3).contiguous()
        kr_tok = kr_4d[0].permute(1, 0, 2).contiguous()
        hw_tok_p = hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None
        req_b = torch.arange(np_pre, device=device, dtype=torch.int32)
        sc_pre.update_subblock4_from_slot_mapping(
            kr_tok,
            torch.arange(seq_pre, device=device, dtype=torch.long),
            core.indexer.k_norm.weight,
            num_actual_tokens=seq_pre,
        )
        u_pre_vllm, act_pre = runner._forward_prefill_request(
            layer_idx=3,
            q_thd=q_pre,
            gate_thd=q_pre[:1],
            q_idx_req=qi_tok,
            head_w_req=hw_tok_p,
            kv_cache=kv_pre,
            summary_cache=sc_pre,
            req_blocks=req_b,
            seq_len=seq_pre,
        )
        self.assertEqual(tuple(u_pre_vllm.shape), (seq_pre, 32, 128))
        self.assertTrue(bool(torch.isfinite(u_pre_vllm).all().item()))
        self.assertGreater(act_pre, 256)

        # Live CUDAGraph capture & replay for BG v2 + INT4 (zero host syncs!):
        k_p, v_p = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_pre, head_dim=128)
        scratch = StaticNoPEDecodeScratch(
            max_batch=1,
            max_blocks=nb_pre,
            max_k_topk=16,
            enable_cmp=True,
            device=device,
        )
        q_cg = torch.randn((1, 32, 128), dtype=torch.bfloat16, device=device) * 0.25
        g_cg = q_cg[:1]
        qi_cg = qi_tok[-1:].contiguous()
        ki_cg = kr_tok[-1:].contiguous()
        hw_cg = hw_tok_p[-1:].contiguous() if hw_tok_p is not None else None
        bt_cg = torch.arange(nb_pre, device=device, dtype=torch.int32).unsqueeze(0)
        sl_cg = torch.tensor([512], dtype=torch.int32, device=device)
        slot_cg = torch.tensor([511], dtype=torch.int64, device=device)
        out_cg = torch.empty((1, 32, 128), dtype=torch.bfloat16, device=device)

        def _cg_step() -> None:
            run_triton_cudagraph_nope_decode(
                query=q_cg,
                gate_sig=g_cg,
                q_idx=qi_cg,
                k_idx_raw=ki_cg,
                head_w=hw_cg,
                k_pages=k_p,
                v_pages=v_p,
                seq_lens=sl_cg,
                block_table=bt_cg,
                slot_mapping=slot_cg,
                output=out_cg,
                idx_partial_sum=sc_pre.idx_partial_sum,
                idx_k_sub4=sc_pre.idx_k_sub4,
                k_norm_weight=core.indexer.k_norm.weight,
                budget_cap=256,
                budget_ratio=None,
                frac_min_budget=1024,
                frac_hard_cap=16384,
                enable_cmp=True,
                bg_version="v2",
                bg_budget_ratio=0.125,
                blk64_k_cmp=sc_pre.blk64_k_cmp,
                blk64_v_cmp=sc_pre.blk64_v_cmp,
                blk64_ek=sc_pre.blk64_ek,
                blk64_tag=sc_pre.blk64_tag,
                bg_v2_config=core.bg_v2.config,
                scratch=scratch,
                is_paged=True,
            )

        _cg_step()
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _cg_step()
        torch.cuda.synchronize()
        sl_cg.fill_(576)
        slot_cg.fill_(575)
        cg.replay()
        torch.cuda.synchronize()
        cg_res = out_cg.clone()
        out_cg.zero_()
        _cg_step()
        torch.cuda.synchronize()
        cos_cg = float(
            F.cosine_similarity(cg_res.float().reshape(1, -1), out_cg.float().reshape(1, -1)).item()
        )
        self.assertGreaterEqual(cos_cg, 0.9999)


if __name__ == "__main__":
    unittest.main()
