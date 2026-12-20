"""Read-only `unittest` suite for Tier-1 (`Quest/LServe P=16 + XAttention B=64 + Loki d=32`) & Global NoPE calibration.

Strictly read-only: never writes or modifies tracked files under `configs/`, `results/`, or `reports/`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS,
    EXPECTED_TIER1_CALIBRATED_W_SCALARS,
    EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS,
    CalibratedQHeadParameters,
    Tier1BaselineConfig,
    Tier1QuestXAttentionGlobalAttention,
    apply_remainder_offset_scaling,
    compute_tier1_budget_plan,
    fit_loki_pca_basis_from_covariance,
    score_xattention_blocks,
)
from muse_sparse.eval import select_stratified_query_positions  # noqa: E402
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_NVFP4_CHECKPOINT,
    GLOBAL_NOPE_LAYER_INDICES,
)
from muse_sparse.runtime.nvfp4_model import load_single_nvfp4_decoder_layer  # noqa: E402

CALIBRATED_JSON_PATH = REPO_ROOT / "configs" / "calibrated_qhead_weights.json"


class TestTier1BaselineAndProfile(unittest.TestCase):
    def test_tier1_fixed_and_fractional_budget_invariants(self) -> None:
        expected_128k = {
            16384: (512, 32, 15872, 992, 16),
            8192: (512, 32, 7680, 480, 8),
            4096: (512, 32, 3584, 224, 8),
            2048: (256, 16, 1792, 112, 8),
        }
        for b_cap, (anc_tok, anc_p, dyn_tok, dyn_p, stride) in expected_128k.items():
            plan = compute_tier1_budget_plan(seq_len=131072, budget_cap=b_cap)
            self.assertFalse(plan.is_dense_passthrough)
            self.assertEqual(plan.anchor_tokens, anc_tok)
            self.assertEqual(plan.anchor_pages16, anc_p)
            self.assertEqual(plan.dyn_pages16, dyn_p)
            self.assertEqual(plan.dyn_pages16 * 16, dyn_tok)
            self.assertEqual(plan.total_active_decode_tokens, b_cap)
            self.assertLessEqual(plan.total_active_prefill_tokens, b_cap)
            self.assertEqual(plan.xattention_stride, stride)

        dense_16k = compute_tier1_budget_plan(seq_len=16384, budget_cap=16384)
        self.assertTrue(dense_16k.is_dense_passthrough)
        self.assertEqual(dense_16k.total_active_decode_tokens, 16384)

        for n_tok in (16384, 32768, 65536, 131072, 1048576):
            for rho in (0.01, 0.02):
                plan = compute_tier1_budget_plan(
                    seq_len=n_tok, budget_cap=None, budget_ratio=rho
                )
                self.assertLessEqual(plan.effective_budget, 16384)
                self.assertLessEqual(
                    plan.anchor_tokens + plan.dyn_pages16 * 16, plan.effective_budget
                )
                self.assertLessEqual(
                    plan.anchor_blocks64 + plan.dyn_blocks64,
                    max(1, plan.effective_budget // 64),
                )
                if plan.effective_budget < 576:
                    self.assertLessEqual(
                        plan.anchor_pages16, max(1, (plan.effective_budget // 16) // 2)
                    )
                    self.assertGreaterEqual(plan.dyn_pages16, 1)

    def test_calibrated_qhead_weights_json_schema_and_remainder_law(self) -> None:
        self.assertTrue(CALIBRATED_JSON_PATH.is_file())
        cal = CalibratedQHeadParameters.load_json(CALIBRATED_JSON_PATH, device="cpu")
        self.assertEqual(
            tuple(sorted(cal.w_by_layer.keys())),
            tuple(sorted(GLOBAL_NOPE_LAYER_INDICES)),
        )
        self.assertEqual(
            tuple(sorted(cal.delta_by_layer.keys())),
            tuple(sorted(GLOBAL_NOPE_LAYER_INDICES)),
        )

        total_w = sum(t.numel() for t in cal.w_by_layer.values())
        total_d = sum(t.numel() for t in cal.delta_by_layer.values())
        self.assertEqual(total_w, EXPECTED_TIER1_CALIBRATED_W_SCALARS)
        self.assertEqual(total_d, EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS)
        self.assertEqual(total_w + total_d, EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS)

        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            w = cal.w_by_layer[l_idx]
            d = cal.delta_by_layer[l_idx]
            self.assertTrue(bool(torch.isfinite(w).all()))
            self.assertTrue(bool(((w >= 0.0) & (w <= 1.0)).all()))
            self.assertTrue(bool(torch.isfinite(d).all()))

        u = torch.randn(2, 32, 128)
        lse = torch.full((2, 32), 6.0)
        delta = torch.zeros(32)
        n_rem_zero = torch.zeros((2, 2), dtype=torch.int32)
        u0, ks0 = apply_remainder_offset_scaling(u, lse, n_rem_zero, delta)
        self.assertTrue(torch.allclose(u0, u, atol=0.0, rtol=0.0))
        self.assertTrue(bool(torch.all(ks0 == 1.0)))

        n_rem_pos = torch.full((2, 2), 1000, dtype=torch.int32)
        u1, ks1 = apply_remainder_offset_scaling(
            u, lse, n_rem_pos, delta, scale_with_log_n_rem=True
        )
        expected_sigma = torch.sigmoid(torch.tensor(6.0 - float(torch.log(torch.tensor(1000.0)).item())))
        self.assertTrue(torch.allclose(ks1, expected_sigma.expand_as(ks1), atol=1e-6))
        self.assertTrue(torch.allclose(u1, u * expected_sigma, atol=1e-6))

    def test_xattention_antidiagonal_needle_detection_and_loki_pca(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42)

        seq_len = 1024
        needle_dir = torch.nn.functional.normalize(
            torch.randn(128, device=device, dtype=torch.float32), dim=-1
        )
        q = torch.randn(1, 32, seq_len, 128, device=device, dtype=torch.float32) * 0.2
        k = torch.randn(1, 2, seq_len, 128, device=device, dtype=torch.float32) * 0.2
        q[:, 0, 640:704, :] = needle_dir * 20.0
        needle_block = 5
        needle_pos = needle_block * 64 + 37
        k[:, 0, needle_pos, :] = needle_dir * 11.0

        for stride in (8, 16):
            scores, qb_start, _ = score_xattention_blocks(
                q.to(torch.bfloat16),
                k.to(torch.bfloat16),
                stride=stride,
            )
            self.assertEqual(qb_start, 0)
            row10_kv0 = scores[0, 0, 10, :10]
            self.assertEqual(int(row10_kv0.argmax().item()), needle_block)

        k_samples = torch.randn(2, 4096, 128, device=device, dtype=torch.float64)
        cov = torch.bmm(k_samples.transpose(1, 2), k_samples) / 4096.0
        basis, ev_ratio = fit_loki_pca_basis_from_covariance(cov, pca_dim=32)
        self.assertEqual(basis.shape, (2, 128, 32))
        self.assertEqual(ev_ratio.shape, (2, 32))
        gram = torch.bmm(basis.transpose(1, 2), basis)
        eye32 = torch.eye(32, device=device).unsqueeze(0).expand(2, -1, -1)
        self.assertTrue(torch.allclose(gram, eye32, atol=1e-5))
        self.assertTrue(bool((ev_ratio[:, :-1] >= ev_ratio[:, 1:] - 1e-7).all()))

        pos = select_stratified_query_positions(seq_len=16384, num_queries=32, min_pos=2048)
        self.assertEqual(pos.numel(), 32)
        self.assertGreaterEqual(int(pos.min().item()), 2048)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires RTX 5090 CUDA")
    def test_nvfp4_layer3_tier1_chunked_dynamic_cache_and_xqa_decode(self) -> None:
        if not Path(DEFAULT_NVFP4_CHECKPOINT).is_dir():
            self.skipTest(
                f"Live NVFP4 checkpoint not mounted at {DEFAULT_NVFP4_CHECKPOINT}; set MUSE_NVFP4_MODEL_PATH to run."
            )
        layer3, text_cfg = load_single_nvfp4_decoder_layer(3, device="cuda")
        dev = torch.device("cuda")
        torch.manual_seed(1234)
        x = layer3.input_layernorm(
            torch.randn(1, 1536, text_cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        )
        x_step = layer3.input_layernorm(
            torch.randn(1, 1, text_cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        )
        cal = CalibratedQHeadParameters.load_json(CALIBRATED_JSON_PATH, device=dev)

        for mode, is_cal, kv_mode in (
            ("quest_xattention", False, "bfloat16"),
            ("quest_xattention", True, "bfloat16"),
            ("quest_xattention", False, "nvfp4"),
            ("loki", False, "bfloat16"),
        ):
            cfg = Tier1BaselineConfig(
                method_mode=mode,  # type: ignore[arg-type]
                calibrated=is_cal,
                budget_cap=640,
                kv_mode=kv_mode,  # type: ignore[arg-type]
                prefill_backend="flashinfer_bsr",
            )
            adapter = Tier1QuestXAttentionGlobalAttention(
                base_attn=layer3.self_attn,
                layer_idx=3,
                config=cfg,
                q_head_weights=cal.w_by_layer[3] if is_cal else None,
                remainder_offsets=cal.delta_by_layer[3] if is_cal else None,
            )

            out_bsr, _ = adapter(x, prefill_backend="flashinfer_bsr")
            out_ref, _ = adapter(x, prefill_backend="reference")
            self.assertLess((out_bsr.float() - out_ref.float()).abs().max().item(), 0.06)

            dc = DynamicCache(config=text_cfg)
            o0, _ = adapter(x[:, :768], past_key_values=dc)
            o1, _ = adapter(x[:, 768:], past_key_values=dc)
            out_chunked = torch.cat([o0, o1], dim=1)
            self.assertLess((out_chunked.float() - out_bsr.float()).abs().max().item(), 0.06)

            out_dec, res_dec = adapter(x_step, past_key_values=dc, return_tier1_result=True)
            assert res_dec is not None
            self.assertTrue(bool(torch.isfinite(out_dec).all()))
            self.assertLessEqual(int(res_dec.active_tokens_per_kv.max().item()), 640)


if __name__ == "__main__":
    unittest.main()
