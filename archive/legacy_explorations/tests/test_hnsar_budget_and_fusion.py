"""Mathematical budget, zero-double-counting, warm-start, paged-decode & gradient unit tests for Tier-2 H-NSAR.

Operational invariants enforced by this suite:
1. Strict ``<= 2.0 GiB`` peak CUDA VRAM across the entire test process (never loads the 52-layer 30B checkpoint).
2. Strictly read-only execution: never writes or mutates any tracked or untracked file in the repository.
"""

from __future__ import annotations

import gc
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.attention import (  # noqa: E402
    EXPECTED_ATTNGATE_PARAMS_13_LAYERS,
    EXPECTED_CMP_PARAMS_13_LAYERS,
    EXPECTED_FUSION_PARAMS_13_LAYERS,
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    EXPECTED_TOTAL_PARAMS_PER_LAYER,
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    HNSARKVSession,
    build_13_layer_hnsar_cores,
    compute_hnsar_budget_plan,
    count_trainable_parameters,
    make_hnsar_adapter_factory,
)
from muse_sparse.runtime.env import (  # noqa: E402
    GLOBAL_NOPE_LAYER_INDICES,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.models.muse_glimmer.configuration_muse_glimmer import (  # noqa: E402
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (  # noqa: E402
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
)

MAX_ALLOWED_PEAK_VRAM_BYTES: int = int(2.0 * (1024**3))


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _make_synthetic_muse_text_config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=52,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-5,
        qk_scale_factor=3.87,
        sliding_window=2048,
        attention_bias=False,
        attention_dropout=0.0,
        layer_types=[
            "full_attention" if (i % 4 == 3) else "sliding_attention"
            for i in range(52)
        ],
    )


def _make_normed_qkv_and_gate(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    qk_scale_factor: float = 3.87,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize post-``qk_norm`` Global NoPE ``(q_tilde, k_tilde, v, gate)`` on ``S^127(sqrt(128))``."""
    raw_q = torch.randn(batch_size, 32, seq_len, 128, device=device, dtype=torch.float32)
    q_tilde = (
        raw_q
        * torch.rsqrt(raw_q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        * qk_scale_factor
    ).to(dtype)
    del raw_q

    raw_k = torch.randn(batch_size, 2, seq_len, 128, device=device, dtype=torch.float32)
    k_tilde = (
        raw_k * torch.rsqrt(raw_k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ).to(dtype)
    del raw_k

    v = (
        torch.randn(batch_size, 2, seq_len, 128, device=device, dtype=dtype) * 0.5
    )
    gate = torch.sigmoid(
        torch.randn(batch_size, 32, seq_len, 128, device=device, dtype=dtype)
    )
    return q_tilde, k_tilde, v, gate


class TestHNSARBudgetAndFusion(unittest.TestCase):
    """Comprehensive mathematical & CUDA kernel verification for Tier-2 H-NSAR (< 2.0 GiB VRAM)."""

    _max_observed_vram_bytes: int = 0

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Task 8 H-NSAR unit tests.")
        _cleanup_cuda()
        torch.cuda.reset_peak_memory_stats()
        cls._max_observed_vram_bytes = 0

    def tearDown(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            type(self)._max_observed_vram_bytes = max(
                type(self)._max_observed_vram_bytes, peak
            )
            self.assertLessEqual(
                peak,
                MAX_ALLOWED_PEAK_VRAM_BYTES,
                f"Test exceeded 2.0 GiB peak VRAM cap: {peak / (1024**3):.3f} GiB",
            )
        _cleanup_cuda()

    @classmethod
    def tearDownClass(cls) -> None:
        _cleanup_cuda()
        if cls._max_observed_vram_bytes > MAX_ALLOWED_PEAK_VRAM_BYTES:
            raise AssertionError(
                f"Global peak VRAM {cls._max_observed_vram_bytes / (1024**3):.3f} GiB > 2.0 GiB"
            )

    def test_01_trainable_parameter_counts_13_global_layers(self) -> None:
        cfg = HNSARConfig(fusion_mode="online_lse", param_dtype=torch.float32)
        cores = build_13_layer_hnsar_cores(cfg, device="cpu")
        self.assertEqual(len(cores), 13)
        self.assertEqual(
            tuple(int(k) for k in cores.keys()), GLOBAL_NOPE_LAYER_INDICES
        )

        one_core: HNSARCore = cores["3"]  # type: ignore[assignment]
        self.assertEqual(count_trainable_parameters(one_core.attn_gate), 311_328)
        self.assertEqual(count_trainable_parameters(one_core.cmp_branch), 164_096)
        self.assertEqual(count_trainable_parameters(one_core.fusion), 8_256)
        self.assertEqual(
            count_trainable_parameters(one_core), EXPECTED_TOTAL_PARAMS_PER_LAYER
        )

        total_attngate = sum(
            count_trainable_parameters(c.attn_gate) for c in cores.values()  # type: ignore[attr-defined]
        )
        total_cmp = sum(
            count_trainable_parameters(c.cmp_branch) for c in cores.values()  # type: ignore[attr-defined]
        )
        total_fusion = sum(
            count_trainable_parameters(c.fusion) for c in cores.values()  # type: ignore[attr-defined]
        )
        total_all = count_trainable_parameters(cores)

        self.assertEqual(total_attngate, EXPECTED_ATTNGATE_PARAMS_13_LAYERS)  # 4,047,264
        self.assertEqual(total_cmp, EXPECTED_CMP_PARAMS_13_LAYERS)  # 2,133,248
        self.assertEqual(total_fusion, EXPECTED_FUSION_PARAMS_13_LAYERS)  # 107,328
        self.assertEqual(total_all, EXPECTED_TOTAL_PARAMS_13_LAYERS)  # 6,287,840

        # Also check NSA independent sigmoid gate ablation initialization (g_slc ~ 0.98, g_cmp ~ 0.02):
        nsa_core = HNSARCore(
            HNSARConfig(fusion_mode="nsa_sigmoid"), layer_idx=3, device="cpu"
        )
        g_slc_init = torch.sigmoid(nsa_core.fusion.nsa_b_slc)
        g_cmp_init = torch.sigmoid(nsa_core.fusion.nsa_b_cmp)
        self.assertTrue(torch.allclose(g_slc_init, torch.full_like(g_slc_init, 0.98), atol=1e-5))
        self.assertTrue(torch.allclose(g_cmp_init, torch.full_like(g_cmp_init, 0.02), atol=1e-5))

    def test_02_strict_budget_invariant_fixed_and_fractional_up_to_1m(self) -> None:
        context_lengths = [16_384, 65_536, 131_072, 1_048_576, 523, 8_205, 65_555]
        fixed_budgets = [16_384, 8_192, 4_096, 2_048]
        fractional_ratios = [0.01, 0.015, 0.02]

        for n_tok in context_lengths:
            for b_cap in fixed_budgets:
                plan = compute_hnsar_budget_plan(seq_len=n_tok, budget_cap=b_cap)
                b_eff_expected = min(n_tok, b_cap)
                self.assertEqual(plan.effective_budget, b_eff_expected)
                cmp_active_upper = 0 if plan.is_dense_passthrough else plan.cmp_total_blocks
                self.assertLessEqual(
                    plan.anchor_tokens + plan.slc_dyn_tokens + cmp_active_upper,
                    plan.effective_budget,
                    f"Budget cap violated at N={n_tok}, B={b_cap}: {plan}",
                )
                if not plan.is_dense_passthrough:
                    self.assertLessEqual(plan.cmp_total_blocks, plan.cmp_max_tokens)
                    if b_cap >= 4096:
                        self.assertEqual((plan.sink_tokens, plan.tail_tokens), (64, 448))
                    else:
                        self.assertEqual((plan.sink_tokens, plan.tail_tokens), (64, 192))

            for rho in fractional_ratios:
                for b_min in (2048, 256):
                    plan_r = compute_hnsar_budget_plan(
                        seq_len=n_tok,
                        budget_cap=None,
                        budget_ratio=rho,
                        fractional_min_budget=b_min,
                        fractional_hard_cap=16384,
                    )
                    expected_eff = min(
                        n_tok,
                        16384,
                        max(b_min, max(16, 16 * int(math.floor(rho * n_tok / 16.0)))),
                    )
                    self.assertEqual(plan_r.effective_budget, expected_eff)
                    cmp_upper = (
                        0 if plan_r.is_dense_passthrough else plan_r.cmp_total_blocks
                    )
                    self.assertLessEqual(
                        plan_r.anchor_tokens + plan_r.slc_dyn_tokens + cmp_upper,
                        plan_r.effective_budget,
                    )

        # Exact table check against configs/selected_architecture_spec.json at 128k and 1M:
        expected_128k = {
            16384: (64, 2048, 512, 13824, 216, 864, "block64_as_4x16", 0),
            8192: (64, 2048, 512, 5632, 88, 352, "block64_as_4x16", 0),
            4096: (128, 1024, 512, 2560, 40, 160, "fine16", 80),
            2048: (256, 512, 256, 1280, 20, 80, "fine16", 40),
        }
        for b_cap, exp in expected_128k.items():
            p = compute_hnsar_budget_plan(seq_len=131_072, budget_cap=b_cap)
            got = (
                p.cmp_block_size,
                p.cmp_max_tokens,
                p.anchor_tokens,
                p.slc_dyn_tokens,
                p.slc_dyn_blocks64,
                p.slc_dyn_pages16,
                p.decode_granularity,
                p.fine16_candidate_blocks64,
            )
            self.assertEqual(got, exp, f"128k spec table mismatch at B={b_cap}: {got} != {exp}")
            self.assertEqual(p.max_total_active_tokens, b_cap)

        expected_1m = {
            16384: (256, 4096, 512, 11776, 184, 736, "block64_as_4x16", 0),
            8192: (512, 2048, 512, 5632, 88, 352, "block64_as_4x16", 0),
            4096: (1024, 1024, 512, 2560, 40, 160, "fine16", 80),
            2048: (2048, 512, 256, 1280, 20, 80, "fine16", 40),
        }
        for b_cap, exp in expected_1m.items():
            p = compute_hnsar_budget_plan(seq_len=1_048_576, budget_cap=b_cap)
            got = (
                p.cmp_block_size,
                p.cmp_max_tokens,
                p.anchor_tokens,
                p.slc_dyn_tokens,
                p.slc_dyn_blocks64,
                p.slc_dyn_pages16,
                p.decode_granularity,
                p.fine16_candidate_blocks64,
            )
            self.assertEqual(got, exp, f"1M spec table mismatch at B={b_cap}: {got} != {exp}")
            self.assertEqual(p.max_total_active_tokens, b_cap)

    def test_03_warm_start_identity_jensen_inequality_and_dyadic_pyramid(self) -> None:
        torch.manual_seed(2026)
        device = torch.device("cuda")
        core = HNSARCore(HNSARConfig(), layer_idx=3, device=device)

        # Include a non-multiple-of-64 sequence length (S = 405 -> 6 full blocks + 1 partial 21-token block):
        seq_len = 405
        q_tilde, k_tilde, v, _ = _make_normed_qkv_and_gate(
            batch_size=1, seq_len=seq_len, device=device, dtype=torch.bfloat16
        )
        q_last = q_tilde[:, :, -1, :].float()  # [1, 32, 128]

        with torch.no_grad():
            k_cmp64, v_cmp64, counts64 = core.cmp_branch.compress_base_blocks64(
                k_tilde, v
            )
            self.assertEqual(counts64.tolist(), [64, 64, 64, 64, 64, 64, 21])

            # 1. Exact InfLLM-v2 unnormalized mean-pooling warm-start check & Jensen's cumulant inequality:
            for b_idx in range(k_cmp64.shape[2]):
                t0 = b_idx * 64
                t1 = min(seq_len, (b_idx + 1) * 64)
                n_tok_blk = t1 - t0
                k_mean = k_tilde[:, :, t0:t1, :].float().mean(dim=2)
                v_mean = v[:, :, t0:t1, :].float().mean(dim=2)
                self.assertLess(
                    float((k_cmp64[:, :, b_idx, :] - k_mean).abs().max().item()),
                    1e-5,
                )
                self.assertLess(
                    float((v_cmp64[:, :, b_idx, :] - v_mean).abs().max().item()),
                    1e-5,
                )

                # Confirm NO RMSNorm was re-applied to k_cmp64 (incoherent block norm < sqrt(128)):
                mean_key_norm = float(k_cmp64[0, 0, b_idx].norm().item())
                self.assertLess(mean_key_norm, math.sqrt(128.0) * 0.6)

                # Verify Jensen's exact cumulant inequality:
                # log sum_{j in I_b} exp(s_{t,j}^(h)) >= <q_tilde_t^(h), k_bar_b^(g)>/sqrt(128) + log(|I_b|)
                for g in range(2):
                    qh = q_last[0, g * 16 : (g + 1) * 16]  # [16, 128]
                    kj = k_tilde[0, g, t0:t1].float()  # [n_tok_blk, 128]
                    exact_lse = torch.logsumexp(
                        (qh @ kj.T) * (128.0**-0.5), dim=-1
                    )  # [16]
                    jensen_lb = (
                        (qh @ k_cmp64[0, g, b_idx]) * (128.0**-0.5)
                        + math.log(float(n_tok_blk))
                    )
                    min_slack = float((exact_lse - jensen_lb).min().item())
                    self.assertGreaterEqual(
                        min_slack,
                        -1e-4,
                        f"Jensen cumulant bound violated on block {b_idx}, g={g}: slack={min_slack}",
                    )

            # 2. Verify dyadic 2^m pooling preserves exact tokenwise arithmetic mean even on partial super-blocks:
            for m in (1, 2):
                span = 64 * (1 << m)
                k_pyr, v_pyr = core.cmp_branch.pool_dyadic_pyramid(
                    k_cmp64, v_cmp64, dyadic_level_m=m, valid_counts64=counts64
                )
                for sb in range(k_pyr.shape[2]):
                    t0 = sb * span
                    t1 = min(seq_len, (sb + 1) * span)
                    k_true_mean = k_tilde[:, :, t0:t1, :].float().mean(dim=2)
                    v_true_mean = v[:, :, t0:t1, :].float().mean(dim=2)
                    self.assertLess(
                        float((k_pyr[:, :, sb, :] - k_true_mean).abs().max().item()),
                        1e-5,
                    )
                    self.assertLess(
                        float((v_pyr[:, :, sb, :] - v_true_mean).abs().max().item()),
                        1e-5,
                    )

    def test_04_zero_double_counting_and_exact_dense_parity_prefill_and_decode(
        self,
    ) -> None:
        torch.manual_seed(77)
        device = torch.device("cuda")
        core = HNSARCore(
            HNSARConfig(fusion_mode="online_lse", prefill_backend="flex"),
            layer_idx=3,
            device=device,
        )

        # --- A. B_eff >= N Exact Dense Parity in Prefill (Flex & FlashInfer BSR, including N=16384 and unaligned N=523) ---
        for seq_len, b_cap, backends in (
            (523, 2048, ("flex", "flashinfer_bsr")),
            (2048, 2048, ("flex", "flashinfer_bsr")),
            (16384, 16384, ("flex",)),
        ):
            _cleanup_cuda()
            q_tilde, k_tilde, v, gate = _make_normed_qkv_and_gate(
                batch_size=1, seq_len=seq_len, device=device, dtype=torch.bfloat16
            )
            with torch.no_grad():
                dense_ref = F.scaled_dot_product_attention(
                    q_tilde, k_tilde, v, is_causal=True, enable_gqa=True
                )
                for backend in backends:
                    res = core.forward_prefill(
                        q_tilde,
                        k_tilde,
                        v,
                        gate,
                        budget_cap=b_cap,
                        backend=backend,  # type: ignore[arg-type]
                    )
                    self.assertTrue(res.budget_plan.is_dense_passthrough)
                    self.assertEqual(int(res.n_rem.abs().max().item()), 0)
                    self.assertEqual(
                        int(res.cmp_active_blocks_per_kv.max().item()), 0
                    )
                    self.assertEqual(float(res.lambda_cmp.abs().max().item()), 0.0)
                    self.assertEqual(
                        float((res.lambda_slc - 1.0).abs().max().item()), 0.0
                    )
                    max_abs_err = float(
                        (res.u_fused.float() - dense_ref.float()).abs().max().item()
                    )
                    self.assertLess(
                        max_abs_err,
                        1e-2,
                        f"Prefill B_eff>=N parity failed ({backend}, S={seq_len}): max_abs_err={max_abs_err}",
                    )
                    if backend == "flashinfer_bsr":
                        core.release_workspaces()
            del q_tilde, k_tilde, v, gate, dense_ref

        # --- B. B_eff >= N Exact Dense Parity in Paged Decode (N=16384 and unaligned N=523) ---
        for seq_len, b_cap in ((523, 2048), (16384, 16384)):
            _cleanup_cuda()
            _, k_tilde, v, _ = _make_normed_qkv_and_gate(
                batch_size=1, seq_len=seq_len, device=device, dtype=torch.bfloat16
            )
            q_dec, _, _, gate_dec = _make_normed_qkv_and_gate(
                batch_size=1, seq_len=1, device=device, dtype=torch.bfloat16
            )
            q_dec_3d = q_dec.squeeze(2)
            gate_dec_3d = gate_dec.squeeze(2)

            sess = HNSARKVSession(
                batch_size=1,
                max_seq_len=seq_len + 64,
                kv_mode="bfloat16",
                device=device,
            )
            sess.append(k_tilde, v, core)

            with torch.no_grad():
                dec_res = core.forward_decode_paged(
                    q_dec_3d, gate_dec_3d, sess, budget_cap=b_cap
                )
                self.assertTrue(dec_res.budget_plan.is_dense_passthrough)
                self.assertEqual(int(dec_res.n_rem.abs().max().item()), 0)
                self.assertEqual(float(dec_res.lambda_cmp.abs().max().item()), 0.0)

                # Exact float32 dense decode reference:
                ref_dec = torch.zeros_like(q_dec_3d, dtype=torch.float32)
                for g in range(2):
                    qh = q_dec_3d[0, g * 16 : (g + 1) * 16].float()
                    kh = k_tilde[0, g].float()
                    vh = v[0, g].float()
                    logits = (qh @ kh.T) * (128.0**-0.5)
                    ref_dec[0, g * 16 : (g + 1) * 16] = torch.softmax(logits, dim=-1) @ vh

                max_dec_err = float(
                    (dec_res.u_fused.float() - ref_dec).abs().max().item()
                )
                self.assertLess(
                    max_dec_err,
                    1e-2,
                    f"Decode B_eff>=N parity failed (S={seq_len}): max_abs_err={max_dec_err}",
                )
            del sess, k_tilde, v

        # --- C. Strict Disjointness, Partition Conservation & Needle Noise Immunity ---
        _cleanup_cuda()
        seq_unaligned = 8205  # Non-multiple of 16 and 64!
        _, k_u, v_u, _ = _make_normed_qkv_and_gate(
            batch_size=1, seq_len=seq_unaligned, device=device, dtype=torch.bfloat16
        )
        q_u, _, _, gate_u = _make_normed_qkv_and_gate(
            batch_size=1, seq_len=1, device=device, dtype=torch.bfloat16
        )
        q_u3 = q_u.squeeze(2)
        g_u3 = gate_u.squeeze(2)

        # Plant a sharp needle in selected page 1 (token 21) aligned with Q head 0 so L_slc ~ 43.78 >> L_cmp:
        needle_dir = F.normalize(q_u3[0, 0].float(), dim=-1) * math.sqrt(128.0)
        k_u[0, 0, 21] = needle_dir.to(torch.bfloat16)

        sess_u = HNSARKVSession(
            batch_size=1, max_seq_len=8320, kv_mode="bfloat16", device=device
        )
        sess_u.append(k_u, v_u, core)

        with torch.no_grad():
            res_2k = core.forward_decode_paged(
                q_u3, g_u3, sess_u, budget_cap=2048
            )
            self.assertEqual(res_2k.budget_plan.decode_granularity, "fine16")

            # Exact token partition conservation: |S_t^(g)| + sum_b n_b^{rem,(g)} == N!
            rem_sums = res_2k.n_rem.sum(dim=-1)  # [1, 2]
            partition_totals = res_2k.slc_active_tokens_per_kv + rem_sums
            self.assertEqual(partition_totals[0, 0].item(), seq_unaligned)
            self.assertEqual(partition_totals[0, 1].item(), seq_unaligned)

            # Strict runtime active budget invariant:
            self.assertLessEqual(
                int(res_2k.total_active_tokens_per_kv.max().item()), 2048
            )

            # Verify zero double-counting: corrupting k_cmp/v_cmp at every block with n_rem == 0
            # by +1e4 produces 0.0 bit-identical change in u_fused!
            _, kc64, vc64, cnt64 = sess_u.active_block64_summaries(core)
            kc_pyr, vc_pyr = core.cmp_branch.pool_dyadic_pyramid(
                kc64,
                vc64,
                dyadic_level_m=res_2k.budget_plan.dyadic_level_m,
                valid_counts64=cnt64,
            )
            zero_rem_mask = (res_2k.n_rem == 0).unsqueeze(-1)
            self.assertTrue(bool(zero_rem_mask.any().item()))
            kc_perturbed = torch.where(zero_rem_mask, kc_pyr + 1.0e4, kc_pyr)
            vc_perturbed = torch.where(zero_rem_mask, vc_pyr + 1.0e4, vc_pyr)

            f_orig = core.fusion.forward_decode(
                q_u3, g_u3, res_2k.u_slc, res_2k.lse_slc, kc_pyr, vc_pyr, res_2k.n_rem
            )
            f_pert = core.fusion.forward_decode(
                q_u3,
                g_u3,
                res_2k.u_slc,
                res_2k.lse_slc,
                kc_perturbed,
                vc_perturbed,
                res_2k.n_rem,
            )
            self.assertEqual(
                float((f_orig.u_fused.float() - f_pert.u_fused.float()).abs().max().item()),
                0.0,
            )

            # Sharp needle head 0 (`L_slc ~ 43.78 >> L_cmp`) suppresses background leakage (`lambda_cmp < 1e-6`):
            self.assertLess(float(res_2k.lambda_cmp[0, 0].item()), 1e-6)

    def test_05_live_paged_decode_bf16_and_nvfp4_fine16_and_1m_dyadic_stress(
        self,
    ) -> None:
        torch.manual_seed(314)
        device = torch.device("cuda")
        core = HNSARCore(HNSARConfig(fusion_mode="online_lse"), layer_idx=3, device=device)

        # 1. Verify BF16 and unit-scale NVFP4 paged decode across 8k (Block64) & 4k/2k (Fine16):
        seq_16k = 16_384
        _, k_16k, v_16k, _ = _make_normed_qkv_and_gate(
            batch_size=1, seq_len=seq_16k, device=device, dtype=torch.bfloat16
        )
        q_d, _, _, g_d = _make_normed_qkv_and_gate(
            batch_size=1, seq_len=1, device=device, dtype=torch.bfloat16
        )
        q_d3, g_d3 = q_d.squeeze(2), g_d.squeeze(2)

        # Plant disjoint needles for KV head 0 (block 40, page 161) vs KV head 1 (block 120, page 482):
        k_16k[0, 0, 161 * 16 + 3] = (
            F.normalize(q_d3[0, 2].float(), dim=-1) * math.sqrt(128.0)
        ).to(torch.bfloat16)
        k_16k[0, 1, 482 * 16 + 7] = (
            F.normalize(q_d3[0, 19].float(), dim=-1) * math.sqrt(128.0)
        ).to(torch.bfloat16)

        for kv_mode in ("bfloat16", "nvfp4"):
            sess = HNSARKVSession(
                batch_size=1,
                max_seq_len=seq_16k + 64,
                kv_mode=kv_mode,
                device=device,
            )
            sess.append(k_16k, v_16k, core)
            for b_cap in (8192, 4096, 2048):
                res = core.forward_decode_paged(
                    q_d3, g_d3, sess, budget_cap=b_cap
                )
                self.assertTrue(bool(torch.isfinite(res.u_fused).all().item()))
                self.assertLessEqual(
                    int(res.total_active_tokens_per_kv.max().item()), b_cap
                )
                self.assertEqual(
                    (res.slc_active_tokens_per_kv + res.n_rem.sum(dim=-1)).tolist(),
                    [[seq_16k, seq_16k]],
                )
            # Confirm independent 2*B routing selects distinct page partitions on KV head 0 vs KV head 1:
            res_fine = core.forward_decode_paged(q_d3, g_d3, sess, budget_cap=2048)
            self.assertFalse(
                bool(torch.equal(res_fine.n_rem[:, 0], res_fine.n_rem[:, 1])),
                f"Expected independent KV-head routing in mode={kv_mode}",
            )
            del sess
            _cleanup_cuda()

        # Also verify batch_size=2 (`2*B = 4` independent KV-head page tables) with unaligned length:
        b2_len = 2059
        _, k_b2, v_b2, _ = _make_normed_qkv_and_gate(
            batch_size=2, seq_len=b2_len, device=device, dtype=torch.bfloat16
        )
        q_b2, _, _, g_b2 = _make_normed_qkv_and_gate(
            batch_size=2, seq_len=1, device=device, dtype=torch.bfloat16
        )
        sess_b2 = HNSARKVSession(
            batch_size=2, max_seq_len=2176, kv_mode="bfloat16", device=device
        )
        sess_b2.append(k_b2, v_b2, core)
        res_b2 = core.forward_decode_paged(
            q_b2.squeeze(2), g_b2.squeeze(2), sess_b2, budget_cap=1024
        )
        self.assertEqual(tuple(res_b2.u_fused.shape), (2, 32, 128))
        self.assertLessEqual(int(res_b2.total_active_tokens_per_kv.max().item()), 1024)
        self.assertEqual(
            (res_b2.slc_active_tokens_per_kv + res_b2.n_rem.sum(dim=-1)).tolist(),
            [[b2_len, b2_len], [b2_len, b2_len]],
        )
        del sess_b2, k_b2, v_b2, q_b2, g_b2

        del k_16k, v_16k
        _cleanup_cuda()

        # 2. Live 1,048,576-token (`1M`) CUDA NVFP4 Paged Decode + Dyadic 2^m Stress Test (< 0.6 GiB VRAM!):
        n_1m = 1_048_576
        sess_1m = HNSARKVSession(
            batch_size=1,
            max_seq_len=n_1m,
            kv_mode="nvfp4",
            device=device,
        )
        chunk = 16_384
        for _ in range(n_1m // chunk):
            raw_kc = torch.randn(1, 2, chunk, 128, device=device, dtype=torch.float32)
            k_c = (
                raw_kc * torch.rsqrt(raw_kc.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            ).to(torch.bfloat16)
            del raw_kc
            v_c = (
                torch.randn(1, 2, chunk, 128, device=device, dtype=torch.bfloat16)
                * 0.5
            )
            sess_1m.append(k_c, v_c, core)
            del k_c, v_c
        self.assertEqual(sess_1m.seq_len, n_1m)

        for b_cap, expected_cmp_blk in (
            (16384, 256),
            (8192, 512),
            (4096, 1024),
            (2048, 2048),
        ):
            res_1m = core.forward_decode_paged(
                q_d3, g_d3, sess_1m, budget_cap=b_cap
            )
            self.assertEqual(res_1m.budget_plan.cmp_block_size, expected_cmp_blk)
            self.assertTrue(bool(torch.isfinite(res_1m.u_fused).all().item()))
            self.assertLessEqual(
                int(res_1m.total_active_tokens_per_kv.max().item()), b_cap
            )
            self.assertEqual(
                (res_1m.slc_active_tokens_per_kv + res_1m.n_rem.sum(dim=-1)).tolist(),
                [[n_1m, n_1m]],
            )

        # Fractional top 1% of 1M (`min(1M, 16384, 16*floor(0.01*1M/16)) = 10480` tokens):
        res_1pct = core.forward_decode_paged(
            q_d3, g_d3, sess_1m, budget_cap=None, budget_ratio=0.01
        )
        self.assertEqual(res_1pct.budget_plan.effective_budget, 10_480)
        self.assertLessEqual(
            int(res_1pct.total_active_tokens_per_kv.max().item()), 10_480
        )
        del sess_1m
        _cleanup_cuda()

    def test_06_clean_gradient_flow_and_global_nope_decoder_adapter(self) -> None:
        torch.manual_seed(99)
        device = torch.device("cuda")
        text_cfg = _make_synthetic_muse_text_config()

        # 1. Verify SWA-2048 protection on sliding_attention layer 0:
        swa_attn = MuseGlimmerTextAttention(text_cfg, layer_idx=0)
        with self.assertRaises(ValueError):
            _ = HNSARGlobalAttention(swa_attn, layer_idx=0)
        del swa_attn

        # 2. Build single Global NoPE Layer 3 (`hidden_size=6656, 32Q:2KV, head_dim=128, qk_scale=3.87`)
        #    + post_attention_layernorm (`MuseGlimmerTextCenteredRMSNorm`, eps=1e-8) in BF16 (~165 MiB):
        base_attn = MuseGlimmerTextAttention(text_cfg, layer_idx=3).to(
            device=device, dtype=torch.bfloat16
        )
        post_norm = MuseGlimmerTextCenteredRMSNorm(6656, eps=1e-8).to(
            device=device, dtype=torch.bfloat16
        )
        post_norm.requires_grad_(False)

        hnsar_cfg = HNSARConfig(
            budget_cap=256,
            fusion_mode="online_lse",
            prefill_backend="flex",
            enable_router_ste=True,
        )
        factory = make_hnsar_adapter_factory(hnsar_cfg)
        adapter = factory(3, base_attn)

        # Reject non-None position_embeddings on Global NoPE layers:
        x_dummy = torch.randn(1, 64, 6656, device=device, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _ = adapter(
                x_dummy,
                position_embeddings=(
                    torch.ones(1, 64, 128, device=device),
                    torch.zeros(1, 64, 128, device=device),
                ),
            )
        del x_dummy

        # Confirm backbone weights stay strictly frozen while H-NSAR owns exact 483,680 trainable params:
        self.assertEqual(count_trainable_parameters(base_attn), 0)
        self.assertEqual(
            count_trainable_parameters(adapter), EXPECTED_TOTAL_PARAMS_PER_LAYER
        )

        # 3. Verify Stage-1 Block-KL + Stage-2/3 Residual Alignment gradient flow across ALL parameters:
        #    Note: At exact step 0, `w_cmp_k2` and `w_cmp_v2` are zero-initialized (InfLLM-v2 exact mean-pool
        #    warm-start), so step 0 populates `w_cmp_k2.grad` & `w_cmp_v2.grad`; after 1 optimizer step
        #    (`w_cmp_k2, w_cmp_v2 != 0`), EVERY single trainable tensor in `AttnGate`, `cmp` MLP,
        #    `E_intra_K/V`, `w_dma`, and `Online-LSE` calibration simultaneously receives finite, non-zero gradients!
        seq_len = 512  # 8 blocks of 64 > budget_cap=128 -> active slc + active cmp!
        x_in = (
            torch.randn(1, seq_len, 6656, device=device, dtype=torch.bfloat16) * 0.2
        ).requires_grad_(True)
        target_delta = (
            torch.randn(1, seq_len, 6656, device=device, dtype=torch.bfloat16) * 0.1
        )
        target_y = (
            torch.randn(1, seq_len, 6656, device=device, dtype=torch.bfloat16) * 0.1
        )

        opt = torch.optim.AdamW(adapter.hnsar.parameters(), lr=1e-2)

        for step_idx in range(2):
            opt.zero_grad(set_to_none=True)
            if x_in.grad is not None:
                x_in.grad = None

            q_t, k_t, _, g_bhsd, _ = adapter.project_qkv_and_gate(x_in)
            loss_s1 = adapter.hnsar.attn_gate.compute_stage1_block_kl_loss(
                q_t, k_t, gate_bhsd=g_bhsd
            )
            y_t, delta_h, res = adapter.forward_residual_delta(x_in, post_norm)
            self.assertLessEqual(
                int(res.total_active_tokens_per_kv.max().item()), 256
            )
            self.assertGreater(int(res.cmp_active_blocks_per_kv.min().item()), 0)

            loss_s2 = (
                F.mse_loss(delta_h.float(), target_delta.float())
                + 0.25 * F.mse_loss(y_t.float(), target_y.float())
            )
            total_loss = loss_s1 + loss_s2
            self.assertTrue(bool(torch.isfinite(total_loss).item()))
            total_loss.backward()

            if step_idx == 0:
                # Step 0 check: W2_K, W2_V, w_dma, AttnGate, and Online-LSE calibration all have non-zero grads!
                for must_nonzero_step0 in (
                    "attn_gate.w_q",
                    "attn_gate.w_k",
                    "attn_gate.log_q_head_weights",
                    "cmp_branch.w_dma",
                    "cmp_branch.w_cmp_k2",
                    "cmp_branch.w_cmp_v2",
                    "fusion.alpha_cmp",
                    "fusion.delta_lh",
                    "fusion.w_psi",
                ):
                    p = dict(adapter.hnsar.named_parameters())[must_nonzero_step0]
                    self.assertIsNotNone(p.grad, f"Missing grad at step 0: {must_nonzero_step0}")
                    assert p.grad is not None
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                    self.assertGreater(
                        float(p.grad.abs().max().item()),
                        0.0,
                        f"Zero grad at step 0 on {must_nonzero_step0}",
                    )
                opt.step()
            else:
                # Step 1 check: EVERY single trainable parameter in H-NSAR has finite, strictly non-zero grad!
                for name, p in adapter.hnsar.named_parameters():
                    self.assertTrue(p.requires_grad)
                    self.assertIsNotNone(p.grad, f"Missing grad on {name}")
                    assert p.grad is not None
                    self.assertTrue(
                        bool(torch.isfinite(p.grad).all().item()),
                        f"Non-finite grad on {name}",
                    )
                    self.assertGreater(
                        float(p.grad.abs().max().item()),
                        0.0,
                        f"Expected non-zero grad on {name}",
                    )

        assert x_in.grad is not None
        self.assertTrue(bool(torch.isfinite(x_in.grad).all().item()))
        for bp_name, bp in base_attn.named_parameters():
            self.assertIsNone(bp.grad, f"Frozen base_attn param {bp_name} received grad")

        # 4. Also verify pure end-to-end output loss (WITHOUT Stage-1 loss) drives finite non-zero
        #    AttnGate gradients via the zero-forward-bias router STE, plus NSA sigmoid ablation grads:
        opt.zero_grad(set_to_none=True)
        _, delta_e2e, _ = adapter.forward_residual_delta(x_in.detach(), post_norm)
        F.mse_loss(delta_e2e.float(), target_delta.float()).backward()
        for name, p in adapter.hnsar.named_parameters():
            assert p.grad is not None
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            self.assertGreater(
                float(p.grad.abs().max().item()),
                0.0,
                f"Pure Stage-2/3 loss failed to reach {name}",
            )

        nsa_adapter = HNSARGlobalAttention(
            base_attn,
            layer_idx=3,
            config=HNSARConfig(
                budget_cap=128, fusion_mode="nsa_sigmoid", prefill_backend="flex"
            ),
        )
        _, delta_nsa, _ = nsa_adapter.forward_residual_delta(x_in.detach(), post_norm)
        F.mse_loss(delta_nsa.float(), target_delta.float()).backward()
        for f_name, fp in nsa_adapter.hnsar.fusion.named_parameters():
            assert fp.grad is not None
            self.assertTrue(bool(torch.isfinite(fp.grad).all().item()))
            self.assertGreater(
                float(fp.grad.abs().max().item()),
                0.0,
                f"NSA sigmoid param {f_name} had zero grad",
            )


if __name__ == "__main__":
    unittest.main()
