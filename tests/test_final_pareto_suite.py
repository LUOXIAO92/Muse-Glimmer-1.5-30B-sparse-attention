"""Fast, strictly read-only unit tests (`<= 2.0 GiB` VRAM) for Task 10 Final Pareto & NVFP4 KV Suite.

Enforces strict operational invariants:
1. Never loads the 52-layer 30B checkpoint; peak CUDA VRAM stays strictly ``<= 2.0 GiB``.
2. Strictly read-only inside the repository: zero writes or mutations to any file in the worktree.
"""

from __future__ import annotations

import gc
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.attention import (  # noqa: E402
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    HNSARKVSession,
    Tier1BaselineConfig,
    Tier1QuestXAttentionGlobalAttention,
    compute_hnsar_budget_plan,
)
from muse_sparse.attention.baseline_quest_xattention import (  # noqa: E402
    _SharedTier1KernelWorkspaces,
)
from muse_sparse.attention.hnsar_attention import (  # noqa: E402
    _SharedHNSARKernelWorkspaces,
)
from muse_sparse.eval import (  # noqa: E402
    assemble_final_pareto_table,
    build_cudagraph_hnsar_1layer_runner,
    build_cudagraph_tier1_1layer_runner,
    check_pareto_monotonicity,
    snapshot_readonly_checkpoint,
    verify_readonly_checkpoints,
)
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_NVFP4_CHECKPOINT,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.muse_glimmer.configuration_muse_glimmer import (  # noqa: E402
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (  # noqa: E402
    MuseGlimmerTextAttention,
)

MAX_ALLOWED_PEAK_VRAM_BYTES: int = int(2.0 * (1024**3))


def _cleanup_cuda() -> None:
    _SharedHNSARKernelWorkspaces.release_all()
    _SharedTier1KernelWorkspaces.release_all()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _make_synthetic_text_config() -> MuseGlimmerTextConfig:
    cfg = MuseGlimmerTextConfig(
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
    cfg._attn_implementation = "flash_attention_2"
    return cfg


class TestFinalParetoAndNVFP4Suite(unittest.TestCase):
    """Read-only unit verification of Fine16@8k threshold, paged-only NVFP4 KV, CUDAGraphs, & metrics."""

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Task 10 unit tests.")
        _cleanup_cuda()
        torch.cuda.reset_peak_memory_stats()

    def tearDown(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            self.assertLessEqual(
                peak,
                MAX_ALLOWED_PEAK_VRAM_BYTES,
                f"Exceeded 2.0 GiB VRAM cap: {peak / (1024**3):.3f} GiB",
            )
        _cleanup_cuda()

    @classmethod
    def tearDownClass(cls) -> None:
        _cleanup_cuda()

    def test_01_fine16_budget_threshold_and_monotonicity_helper(self) -> None:
        p_default = compute_hnsar_budget_plan(seq_len=131_072, budget_cap=8_192)
        self.assertEqual(p_default.decode_granularity, "block64_as_4x16")

        p_upgraded = compute_hnsar_budget_plan(
            seq_len=131_072,
            budget_cap=8_192,
            fine16_budget_threshold=8_192,
        )
        self.assertEqual(p_upgraded.decode_granularity, "fine16")
        self.assertLessEqual(p_upgraded.max_total_active_tokens, 8_192)

        mono_ok = check_pareto_monotonicity(
            {"full": 0.0117, "16384": 0.0220, "8192": 0.0380, "4096": 0.0530, "2048": 0.0930}
        )
        self.assertTrue(mono_ok["strictly_monotonic"])
        self.assertEqual(len(mono_ok["violations"]), 0)

        mono_bad = check_pareto_monotonicity(
            {"full": 0.0117, "16384": 0.0220, "8192": 0.0625, "4096": 0.0530, "2048": 0.0930}
        )
        self.assertFalse(mono_bad["strictly_monotonic"])
        self.assertEqual(len(mono_bad["violations"]), 1)

    @torch.no_grad()
    def test_02_paged_only_nvfp4_kv_prefill_decode_and_rollback(self) -> None:
        torch.manual_seed(202610)
        dev = torch.device("cuda")
        cfg = _make_synthetic_text_config()
        base_attn = MuseGlimmerTextAttention(cfg, layer_idx=3).to(
            device=dev, dtype=torch.bfloat16
        )

        # 1. HNSARGlobalAttention with `_paged_global_only=True` & `kv_mode="nvfp4"`:
        h_cfg = HNSARConfig(
            budget_cap=512,
            fine16_budget_threshold=8192,
            kv_mode="nvfp4",
            default_max_seq_len=2048,
        )
        h_attn = HNSARGlobalAttention(base_attn, layer_idx=3, config=h_cfg).eval()
        x = torch.randn(1, 1024, 6656, device=dev, dtype=torch.bfloat16) * 0.2

        cache = DynamicCache(config=cfg)
        setattr(cache, "_paged_global_only", True)
        for c0 in range(0, 1024, 512):
            y_c, _ = h_attn(x[:, c0 : c0 + 512, :], past_key_values=cache)
            self.assertEqual(tuple(y_c.shape), (1, 512, 6656))

        # Verify DynamicCache layer 3 has zero duplicate BF16 KV tensors stored:
        self.assertEqual(cache.layers[3].get_seq_length(), 0)
        assert h_attn._kv_session is not None
        self.assertEqual(h_attn._kv_session.seq_len, 1024)

        x_step = torch.randn(1, 2, 6656, device=dev, dtype=torch.bfloat16) * 0.2
        for s_i in range(2):
            yd, rd = h_attn(
                x_step[:, s_i : s_i + 1, :],
                past_key_values=cache,
                return_hnsar_result=True,
            )
            assert rd is not None
            self.assertEqual(tuple(yd.shape), (1, 1, 6656))
            self.assertLessEqual(int(rd.total_active_tokens_per_kv.max().item()), 512)
        self.assertEqual(h_attn._kv_session.seq_len, 1026)

        # Rollback via `_paged_global_truncate_len`:
        setattr(cache, "_paged_global_truncate_len", {3: 960})
        yr, _ = h_attn(x[:, 960:1024, :], past_key_values=cache)
        self.assertEqual(tuple(yr.shape), (1, 64, 6656))
        self.assertEqual(h_attn._kv_session.seq_len, 1024)
        h_attn.release_dynamic_cache_session()

        # 2. Tier1QuestXAttentionGlobalAttention with `_paged_global_only=True` & `kv_mode="nvfp4"`:
        t_cfg = Tier1BaselineConfig(
            calibrated=True,
            budget_cap=512,
            kv_mode="nvfp4",
            default_max_seq_len=2048,
        )
        t_attn = Tier1QuestXAttentionGlobalAttention(
            base_attn,
            layer_idx=3,
            config=t_cfg,
            q_head_weights=torch.full((32,), 0.8),
            remainder_offsets=torch.full((32,), -2.0),
        ).eval()
        cache_t = DynamicCache(config=cfg)
        setattr(cache_t, "_paged_global_only", True)
        for c0 in range(0, 1024, 512):
            yt, _ = t_attn(x[:, c0 : c0 + 512, :], past_key_values=cache_t)
            self.assertEqual(tuple(yt.shape), (1, 512, 6656))
        self.assertEqual(cache_t.layers[3].get_seq_length(), 0)
        yd_t, rd_t = t_attn(
            x_step[:, :1, :], past_key_values=cache_t, return_tier1_result=True
        )
        assert rd_t is not None
        self.assertEqual(tuple(yd_t.shape), (1, 1, 6656))
        self.assertLessEqual(int(rd_t.active_tokens_per_kv.max().item()), 512)
        t_attn.release_dynamic_cache_session()

        # 3. Verify Tier1 dense passthrough (`budget_cap=None`) matches base MuseGlimmerTextAttention:
        t_dense = Tier1QuestXAttentionGlobalAttention(
            base_attn,
            layer_idx=3,
            config=Tier1BaselineConfig(budget_cap=None, kv_mode="bfloat16"),
        ).eval()
        y_base, _ = base_attn(
            x[:, :256, :],
            position_embeddings=None,
            attention_mask=None,
        )
        y_td, _ = t_dense(x[:, :256, :], past_key_values=None)
        cos_dense = float(
            F.cosine_similarity(
                y_base.float().reshape(1, -1), y_td.float().reshape(1, -1)
            ).item()
        )
        self.assertGreater(cos_dense, 0.9999)

    def test_03_cudagraph_hnsar_and_tier1_decode_parity(self) -> None:
        torch.manual_seed(202611)
        dev = torch.device("cuda")
        q = (
            F.normalize(torch.randn(1, 32, 128, device=dev), dim=-1).to(torch.bfloat16)
            * (3.87 * (128.0**0.5))
        )
        g = torch.sigmoid(torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16))

        for kv_mode in ("bfloat16", "nvfp4"):
            cfg = HNSARConfig(
                budget_cap=512,
                fine16_budget_threshold=8192,
                kv_mode=kv_mode,  # type: ignore[arg-type]
            )
            core = HNSARCore(cfg, layer_idx=3, device=dev).eval()
            sess = HNSARKVSession(
                batch_size=1, max_seq_len=2048, kv_mode=kv_mode, device=dev
            )
            k = (
                F.normalize(torch.randn(1, 2, 2048, 128, device=dev), dim=-1).to(
                    torch.bfloat16
                )
                * (128.0**0.5)
            )
            v = torch.randn(1, 2, 2048, 128, device=dev, dtype=torch.bfloat16) * 0.5
            sess.append(k, v, core)

            eager_u = core.forward_decode_paged(q, g, sess, budget_cap=512).u_fused
            h_fn = build_cudagraph_hnsar_1layer_runner(
                core, sess, budget_cap=512, fine16_budget_threshold=8192
            )
            for _ in range(2):
                _ = h_fn(q, g)
            torch.cuda.synchronize(dev)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                cg_u = h_fn(q, g)
            cg.replay()
            torch.cuda.synchronize(dev)

            cos = float(
                F.cosine_similarity(
                    eager_u.float().view(1, -1), cg_u.float().view(1, -1)
                ).item()
            )
            self.assertGreater(cos, 0.9999)

            t1_fn = build_cudagraph_tier1_1layer_runner(
                sess.kv_cache,
                budget_cap=512,
                w_lh=torch.ones(32),
                delta_lh=torch.full((32,), -4.0),
            )
            for _ in range(2):
                _ = t1_fn(q, g)
            torch.cuda.synchronize(dev)
            cg_t1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_t1):
                t1_u = t1_fn(q, g)
            cg_t1.replay()
            torch.cuda.synchronize(dev)
            self.assertTrue(bool(torch.isfinite(t1_u).all().item()))
            del cg, cg_t1, h_fn, t1_fn, sess, core

    def test_04_readonly_checkpoints_and_deliverable_schema_when_present(self) -> None:
        if (
            Path(DEFAULT_NVFP4_CHECKPOINT).is_dir()
            and Path(DEFAULT_BF16_CHECKPOINT).is_dir()
        ):
            s_nv = snapshot_readonly_checkpoint(DEFAULT_NVFP4_CHECKPOINT)
            s_bf = snapshot_readonly_checkpoint(DEFAULT_BF16_CHECKPOINT)
            rep = verify_readonly_checkpoints(s_nv, s_bf)
            self.assertTrue(rep["verified"])
            self.assertTrue(rep["nvfp4_primary"]["matches_task1_inventory"])
            self.assertTrue(rep["bf16_reference"]["matches_task1_inventory"])

        # Synthetic assembly smoke test:
        dummy_summ = {
            "model_tag": "test",
            "active_global_budget": 4096,
            "global_kv_mode": "bfloat16",
            "buckets_evaluated": ["16k"],
            "num_cases": 1,
            "mean_forward_kl": 0.05,
            "mean_reverse_kl": 0.05,
            "mean_jsd": 0.01,
            "mean_top1_agreement": 0.96,
            "mean_nll_drift": 0.02,
            "diffuse_top1_agreement": 0.95,
            "diffuse_nll_drift": 0.02,
            "diffuse_fact_recall": 1.0,
            "code_reasoning_top1_agreement": 0.94,
            "code_reasoning_nll_drift": 0.1,
            "needle_recall_by_variant": {"8_needle": 1.0, "3_hop": 1.0},
            "per_bucket_metrics": {},
        }
        dummy_fp4 = {**dummy_summ, "global_kv_mode": "nvfp4", "mean_forward_kl": 0.052}
        assembled = assemble_final_pareto_table(
            bf16_matrix={"4096": {"stage3_hnsar": dummy_summ}},
            nvfp4_matrix={"4096": {"stage3_hnsar": dummy_fp4}},
            dense_bf16_kl=0.0117,
        )
        self.assertIn("pareto_table", assembled)
        self.assertEqual(len(assembled["paired_bf16_vs_nvfp4_panel"]), 1)

        metrics_file = REPO_ROOT / "results" / "t10_final_pareto_metrics.json"
        if metrics_file.is_file():
            with open(metrics_file, "r", encoding="utf-8") as f:
                m_data = json.load(f)
            self.assertIn("pareto_table", m_data)
            self.assertIn("nvfp4_kv_comparison", m_data)
            self.assertIn("scaling_benchmarks", m_data)
            self.assertIn("ablation_summary", m_data)
            self.assertTrue(m_data["readonly_checkpoint_verification"]["verified"])


if __name__ == "__main__":
    unittest.main()
