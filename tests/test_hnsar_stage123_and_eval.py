"""Fast read-only unit tests (`<= 2.0 GiB` VRAM) for Task 9 H-NSAR DynamicCache, Stage 1-3, & metrics.

Enforces strict operational invariants:
1. Never loads the 52-layer 30B checkpoint; peak CUDA VRAM stays strictly ``<= 2.0 GiB``.
2. Strictly read-only inside the repository: never creates, modifies, or deletes any file in the
   worktree (temporary checkpoint round-trips use an OS temp directory cleaned up immediately).
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.attention import (  # noqa: E402
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    build_13_layer_hnsar_cores,
    count_trainable_parameters,
    seed_hnsar_cores_from_calibrated_json,
)
from muse_sparse.replay.train_stage12_hnsar import (  # noqa: E402
    _compute_exact_block_sparse_slc_on_qblocks,
    _compute_stage1_loss_on_sampled_qblocks,
    _forward_stage2_cmp_and_fusion_qblocks,
    load_hnsar_router_checkpoint,
    save_hnsar_router_checkpoint,
    stage2_residual_alignment_loss,
)
from muse_sparse.runtime.env import ensure_runtime_path  # noqa: E402
from muse_sparse.runtime.nvfp4_model import chunked_softcapped_kl_loss  # noqa: E402

ensure_runtime_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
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


def _make_synthetic_text_config() -> MuseGlimmerTextConfig:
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


class TestHNSARStage123AndEval(unittest.TestCase):
    """Read-only verification of DynamicCache bridge, seeding, checkpointing, Stage 1-3 losses, & deliverables."""

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Task 9 unit tests.")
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

    def test_01_calibrated_seeding_and_checkpoint_roundtrip(self) -> None:
        cal_json = REPO_ROOT / "configs" / "calibrated_qhead_weights.json"
        self.assertTrue(cal_json.is_file())

        cores = build_13_layer_hnsar_cores(
            HNSARConfig(fusion_mode="online_lse"), device="cpu"
        )
        self.assertEqual(
            count_trainable_parameters(cores), EXPECTED_TOTAL_PARAMS_13_LAYERS
        )
        seed_info = seed_hnsar_cores_from_calibrated_json(
            cores, cal_json, seed_delta_lh=True
        )
        self.assertEqual(seed_info["num_layers_seeded"], 13)
        self.assertEqual(seed_info["seeded_w_scalars"], 416)
        self.assertEqual(seed_info["seeded_delta_scalars"], 416)

        with open(cal_json, "r", encoding="utf-8") as f:
            expected_l3_w = torch.tensor(
                json.load(f)["layers"]["3"]["q_head_weights_w_lh"], dtype=torch.float32
            )
        core3: HNSARCore = cores["3"]  # type: ignore[assignment]
        self.assertTrue(
            torch.allclose(core3.attn_gate.q_head_weights(), expected_l3_w, atol=1e-5)
        )
        self.assertTrue(
            bool(
                ((core3.fusion.delta_lh >= -3.6) & (core3.fusion.delta_lh <= -0.4))
                .all()
                .item()
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_routers.pt"
            meta = save_hnsar_router_checkpoint(
                cores=cores,
                checkpoint_path=ckpt_path,
                stage="unit_test",
                fusion_mode="online_lse",
            )
            self.assertEqual(meta["num_parameters"], EXPECTED_TOTAL_PARAMS_13_LAYERS)
            self.assertEqual(len(meta["sha256"]), 64)

            loaded_cores, payload = load_hnsar_router_checkpoint(
                ckpt_path, device="cpu"
            )
            self.assertEqual(payload["fusion_mode"], "online_lse")
            for k, v in cores.state_dict().items():
                self.assertTrue(torch.equal(v, loaded_cores.state_dict()[k]))

    def test_02_dynamic_cache_chunked_prefill_fine16_decode_and_rollback(self) -> None:
        torch.manual_seed(202609)
        dev = torch.device("cuda")
        cfg = _make_synthetic_text_config()
        base_attn = MuseGlimmerTextAttention(cfg, layer_idx=3).to(
            device=dev, dtype=torch.bfloat16
        )
        hcfg = HNSARConfig(
            budget_cap=1024,
            fusion_mode="online_lse",
            default_max_seq_len=4096,
        )
        adapter = HNSARGlobalAttention(base_attn, layer_idx=3, config=hcfg)

        x_seq = torch.randn(1, 2048, 6656, device=dev, dtype=torch.bfloat16) * 0.2
        with torch.no_grad():
            # 1. Rectangular BSR vs exact FP32 reference across 4 chunks of 512 tokens:
            cache_bsr = DynamicCache(config=cfg)
            cache_ref = DynamicCache(config=cfg)
            for c0 in range(0, 2048, 512):
                y_bsr, r_bsr = adapter(
                    x_seq[:, c0 : c0 + 512, :],
                    past_key_values=cache_bsr,
                    prefill_backend="flashinfer_bsr",
                    return_hnsar_result=True,
                )
                y_ref, r_ref = adapter(
                    x_seq[:, c0 : c0 + 512, :],
                    past_key_values=cache_ref,
                    prefill_backend="reference",
                    return_hnsar_result=True,
                )
                assert r_bsr is not None and r_ref is not None
                if c0 >= 1024:
                    self.assertLess(
                        float(
                            (r_bsr.u_slc.float() - r_ref.u_slc.float()).abs().max().item()
                        ),
                        5e-3,
                    )
                    self.assertLess(
                        float(
                            (r_bsr.lse_slc.float() - r_ref.lse_slc.float())
                            .abs()
                            .max()
                            .item()
                        ),
                        5e-3,
                    )
                    self.assertLessEqual(
                        int(r_bsr.total_active_tokens_per_kv.max().item()), 1024
                    )

            # 2. Single-token greedy decode via DynamicCache -> HNSARKVSession Fine16 2*B xqa:
            x_dec = torch.randn(1, 2, 6656, device=dev, dtype=torch.bfloat16) * 0.2
            for t in range(2):
                yd, rd = adapter(
                    x_dec[:, t : t + 1, :],
                    past_key_values=cache_bsr,
                    return_hnsar_result=True,
                )
                assert rd is not None
                self.assertEqual(tuple(yd.shape), (1, 1, 6656))
                self.assertEqual(rd.budget_plan.decode_granularity, "fine16")
                self.assertLessEqual(
                    int(rd.total_active_tokens_per_kv.max().item()), 1024
                )
                self.assertEqual(
                    (rd.slc_active_tokens_per_kv + rd.n_rem.sum(dim=-1)).tolist(),
                    [[2049 + t, 2049 + t]],
                )

            # 3. Shared-prefix rollback (`truncate_to` triggered automatically on truncated DynamicCache),
            #    including BOTH aligned (`1984 % 64 == 0`) AND unaligned (`1995 % 64 == 11`) offsets vs reference:
            for rb_off in (1984, 1995):
                cache_bsr.layers[3].keys = cache_bsr.layers[3].keys[:, :, :rb_off, :]
                cache_bsr.layers[3].values = cache_bsr.layers[3].values[:, :, :rb_off, :]
                cache_ref.layers[3].keys = cache_ref.layers[3].keys[:, :, :rb_off, :]
                cache_ref.layers[3].values = cache_ref.layers[3].values[:, :, :rb_off, :]

                y_rb, r_rb = adapter(
                    x_seq[:, rb_off:2048, :],
                    past_key_values=cache_bsr,
                    prefill_backend="flashinfer_bsr",
                    return_hnsar_result=True,
                )
                y_rb_ref, r_rb_ref = adapter(
                    x_seq[:, rb_off:2048, :],
                    past_key_values=cache_ref,
                    prefill_backend="reference",
                    return_hnsar_result=True,
                )
                assert r_rb is not None and r_rb_ref is not None
                self.assertEqual(tuple(y_rb.shape), (1, 2048 - rb_off, 6656))
                self.assertTrue(bool(torch.isfinite(y_rb).all().item()))
                self.assertLessEqual(
                    int(r_rb.total_active_tokens_per_kv.max().item()), 1024
                )
                self.assertLess(
                    float(
                        (r_rb.u_slc.float() - r_rb_ref.u_slc.float()).abs().max().item()
                    ),
                    5e-3,
                )

            # 4. Length-extrapolation remainder cap invariance (`N_rem <= B_slc` -> 0.0 diff;
            #    `N_rem = 32 * B_slc` -> suppresses extensive log(N_rem) explosion):
            fus = adapter.hnsar.fusion
            q_d = torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16)
            g_d = torch.sigmoid(torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16))
            u_s = torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16)
            l_s = torch.full((1, 32), 10.0, device=dev, dtype=torch.float32)
            kc = torch.randn(1, 2, 16, 128, device=dev, dtype=torch.bfloat16) * 0.2
            vc = torch.randn(1, 2, 16, 128, device=dev, dtype=torch.bfloat16)
            n_rem_small = torch.full((1, 2, 16), 64, device=dev, dtype=torch.int32)  # sum = 1024 <= 2048
            f_uncapped = fus.forward_decode(q_d, g_d, u_s, l_s, kc, vc, n_rem_small, slc_budget_tokens=None)
            f_capped_in_dist = fus.forward_decode(
                q_d, g_d, u_s, l_s, kc, vc, n_rem_small, slc_budget_tokens=2048.0
            )
            self.assertEqual(
                float((f_uncapped.u_fused.float() - f_capped_in_dist.u_fused.float()).abs().max().item()),
                0.0,
            )
            n_rem_huge = torch.full((1, 2, 16), 4096, device=dev, dtype=torch.int32)  # sum = 65536 >> 2048
            f_huge_uncapped = fus.forward_decode(q_d, g_d, u_s, l_s, kc, vc, n_rem_huge, slc_budget_tokens=None)
            f_huge_capped = fus.forward_decode(
                q_d, g_d, u_s, l_s, kc, vc, n_rem_huge, slc_budget_tokens=2048.0
            )
            self.assertLess(
                float(f_huge_capped.lambda_cmp.mean().item()),
                float(f_huge_uncapped.lambda_cmp.mean().item()) * 0.2,
            )

        adapter.release_dynamic_cache_session()
        adapter.hnsar.release_workspaces()
        del adapter, base_attn, cache_bsr, cache_ref, x_seq

    def test_03_stage1_stage2_and_stage3_softcapped_kl_gradients(self) -> None:
        torch.manual_seed(777)
        dev = torch.device("cuda")
        cfg = _make_synthetic_text_config()
        base_attn = MuseGlimmerTextAttention(cfg, layer_idx=3).to(
            device=dev, dtype=torch.bfloat16
        )
        for p in base_attn.parameters():
            p.requires_grad_(False)
        post_norm = MuseGlimmerTextCenteredRMSNorm(6656, eps=1e-8).to(
            device=dev, dtype=torch.bfloat16
        )
        post_norm.requires_grad_(False)

        hcfg = HNSARConfig(
            budget_cap=256,
            fusion_mode="online_lse",
            prefill_backend="flex",
            enable_router_ste=True,
        )
        adapter = HNSARGlobalAttention(base_attn, layer_idx=3, config=hcfg)

        x_in = torch.randn(1, 512, 6656, device=dev, dtype=torch.bfloat16) * 0.2
        with torch.no_grad():
            q_t, k_t, v_t, g_bhsd, g_flat = adapter.project_qkv_and_gate(x_in)
            y_dense = base_attn.o_proj(
                torch.nn.functional.scaled_dot_product_attention(
                    q_t, k_t, v_t, is_causal=True, enable_gqa=True
                )
                .transpose(1, 2)
                .reshape(1, 512, 4096)
                * g_flat
            )
            dh_dense = post_norm(y_dense)

        # Stage-1 sampled-qblock loss check:
        qb_sel = torch.tensor([5, 6, 7], device=dev, dtype=torch.long)
        cap_pos = (
            qb_sel.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)
        ).reshape(-1)
        s1_loss = _compute_stage1_loss_on_sampled_qblocks(
            core_l=adapter.hnsar,
            attn_mod=base_attn,
            x_qblks=x_in[:, cap_pos, :],
            k_tilde_full=k_t,
            qb_sel=qb_sel,
        )
        self.assertTrue(bool(torch.isfinite(s1_loss).item()))
        s1_loss.backward()
        self.assertIsNotNone(adapter.hnsar.attn_gate.w_q.grad)
        adapter.hnsar.zero_grad(set_to_none=True)

        # Stage-2 qblock residual alignment check:
        u_slc_sub, lse_slc_sub, blk_mask_sub, dyadic_m = (
            _compute_exact_block_sparse_slc_on_qblocks(
                core_l=adapter.hnsar,
                q_sub_bhsd=q_t[:, :, cap_pos, :],
                gate_sub_bhsd=g_bhsd[:, :, cap_pos, :],
                k_full_bhsd=k_t,
                v_full_bhsd=v_t,
                qb_sel=qb_sel,
                budget_cap=256,
            )
        )
        y_pred, dh_pred, _ = _forward_stage2_cmp_and_fusion_qblocks(
            core_l=adapter.hnsar,
            o_proj=base_attn.o_proj,
            post_norm=post_norm,
            q_sub=q_t[:, :, cap_pos, :],
            gate_sub_bhsd=g_bhsd[:, :, cap_pos, :],
            gate_sub_flat=g_flat[:, cap_pos, :],
            u_slc_sub=u_slc_sub,
            lse_slc_sub=lse_slc_sub,
            k_full=k_t,
            v_full=v_t,
            blk_mask_sub=blk_mask_sub,
            qb_sel=qb_sel,
            dyadic_level_m=dyadic_m,
        )
        s2_loss, _ = stage2_residual_alignment_loss(
            y_pred, dh_pred, y_dense[:, cap_pos, :], dh_dense[:, cap_pos, :]
        )
        self.assertTrue(bool(torch.isfinite(s2_loss).item()))
        s2_loss.backward()
        self.assertIsNotNone(adapter.hnsar.cmp_branch.w_cmp_v2.grad)
        self.assertIsNotNone(adapter.hnsar.fusion.w_psi.grad)
        adapter.hnsar.zero_grad(set_to_none=True)

        # Stage-3 chunked softcapped logit KL (`beta_reverse=0.5` GKD) check with compact synthetic head:
        toy_head = nn.Linear(6656, 1024, bias=False, device=dev, dtype=torch.bfloat16)
        toy_head.requires_grad_(False)
        _, dh_s3, _ = adapter.forward_residual_delta(x_in, post_norm)
        s3_loss = chunked_softcapped_kl_loss(
            student_hidden=dh_s3[:, 256:, :],
            teacher_hidden=dh_dense[:, 256:, :],
            lm_head=toy_head,
            chunk_size=128,
            beta_reverse=0.5,
        )
        self.assertTrue(bool(torch.isfinite(s3_loss).item()))
        s3_loss.backward()
        self.assertIsNotNone(adapter.hnsar.attn_gate.w_q.grad)
        self.assertIsNotNone(adapter.hnsar.fusion.alpha_cmp.grad)
        del adapter, base_attn, post_norm, toy_head, x_in

    def test_04_deliverable_metrics_and_report_schema_when_present(self) -> None:
        metrics_path = REPO_ROOT / "results" / "t9_hnsar_alignment_metrics.json"
        report_path = REPO_ROOT / "reports" / "t9_stage123_alignment_and_ablation.md"
        if not metrics_path.is_file():
            return
        with open(metrics_path, "r", encoding="utf-8") as f:
            r = json.load(f)
        self.assertIn("stage3_eval", r)
        self.assertIn("fusion_ablation", r)
        self.assertIn("tier2b_escalation_check", r)
        self.assertIn("persistent_checkpoints", r)
        self.assertTrue(report_path.is_file())
        s3_vram = float(r.get("stage3_training", {}).get("peak_vram_gib", 0.0))
        self.assertGreater(s3_vram, 0.0)
        self.assertLess(s3_vram, 26.0)


if __name__ == "__main__":
    unittest.main()
