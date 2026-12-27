"""CPU-safe unit tests for streamlined ``NoPE-Indexer`` vLLM plugin & Docker serving assets."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    NoPEIndexerConfig,
    build_13_layer_nope_indexer_cores,
)
from muse_sparse.serving import (  # noqa: E402
    SUPPORTED_SPARSE_MODES,
    PagedGlobalBlockSummaryCache,
    SparseServingConfig,
    VLLMPagedGlobalSparseRunner,
    dequantize_mxfp8_weight,
    dequantize_quantized_vision_weights_stream,
    is_sparse_plugin_enabled,
    parse_sparse_budget_spec,
)


class TestVLLMPluginAndDockerAssets(unittest.TestCase):
    """Validates ``NoPE-Indexer`` vLLM plugin configuration, execution, and Docker assets on CPU."""

    def test_01_pyproject_vllm_entrypoint_and_supported_modes(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        vllm_eps = pyproject["project"]["entry-points"]["vllm.general_plugins"]
        self.assertEqual(
            vllm_eps.get("muse_sparse"),
            "muse_sparse.serving.vllm_plugin:register_vllm_sparse_plugin",
        )
        self.assertEqual(SUPPORTED_SPARSE_MODES, ("nope_indexer",))

    def test_02_sparse_serving_config_env_parsing_and_rejection_of_legacy_modes(self) -> None:
        self.assertTrue(is_sparse_plugin_enabled({}))
        self.assertFalse(is_sparse_plugin_enabled({"MUSE_SPARSE_ENABLE": "0"}))

        cfg_default = SparseServingConfig.from_env({})
        self.assertTrue(cfg_default.enabled)
        self.assertEqual(cfg_default.mode, "nope_indexer")
        self.assertEqual(cfg_default.budget_cap, 4096)
        self.assertTrue(cfg_default.background_summary)
        self.assertEqual(cfg_default.index_cache_mode, "nvfp4")
        self.assertEqual(cfg_default.weights_path, DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)

        cfg_extreme = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_MODE": "nope_indexer",
                "MUSE_SPARSE_BUDGET": "1024",
                "MUSE_SPARSE_BACKGROUND_SUMMARY": "0",
                "MUSE_SPARSE_INDEX_CACHE": "int4",
            }
        )
        self.assertEqual(cfg_extreme.budget_cap, 1024)
        self.assertFalse(cfg_extreme.background_summary)
        self.assertEqual(cfg_extreme.index_cache_mode, "q4_0")
        self.assertTrue(cfg_extreme.is_dense_passthrough_for_len(1024))
        self.assertFalse(cfg_extreme.is_dense_passthrough_for_len(8192))

        cap, rat, _, _, lbl = parse_sparse_budget_spec("top_2pct")
        self.assertIsNone(cap)
        self.assertEqual(rat, 0.02)
        self.assertEqual(lbl, "top_2pct")

        for legacy_mode in ("hnsar", "hnsar_lora", "quest_calibrated", "quest_free"):
            with self.assertRaises(ValueError):
                SparseServingConfig.from_env({"MUSE_SPARSE_MODE": legacy_mode})

    def test_03_mxfp8_and_vision_weight_dequantization_stream(self) -> None:
        torch.manual_seed(7)
        w_fp8 = torch.randn(4, 64).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
        scale_u8 = torch.full((4, 2), 127, dtype=torch.uint8)
        deq = dequantize_mxfp8_weight(w_fp8, scale_u8, group_size=32, out_dtype=torch.bfloat16)
        self.assertEqual(tuple(deq.shape), (4, 64))
        self.assertEqual(deq.dtype, torch.bfloat16)
        self.assertLess((deq.float() - w_fp8.float()).abs().max().item(), 1e-2)

        raw_stream = [
            ("model.language_model.norm.weight", torch.ones(8, dtype=torch.bfloat16)),
            ("model.vision_tower.blocks.0.attn.q.weight", w_fp8),
            ("model.vision_tower.blocks.0.attn.q.weight_scale_inv", scale_u8),
        ]
        mm_out = dict(dequantize_quantized_vision_weights_stream(raw_stream, skip_vision=False))
        self.assertIn("model.language_model.norm.weight", mm_out)
        self.assertIn("model.vision_tower.blocks.0.attn.q.weight", mm_out)
        self.assertEqual(mm_out["model.vision_tower.blocks.0.attn.q.weight"].dtype, torch.bfloat16)

        txt_out = dict(dequantize_quantized_vision_weights_stream(raw_stream, skip_vision=True))
        self.assertIn("model.language_model.norm.weight", txt_out)
        self.assertNotIn("model.vision_tower.blocks.0.attn.q.weight", txt_out)

    def test_04_paged_runner_prefill_and_decode_cpu(self) -> None:
        torch.manual_seed(99)
        idx_cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device="cpu")
        for bg_flag in (True, False):
            cfg = SparseServingConfig(
                enabled=True,
                mode="nope_indexer",
                budget_cap=64,
                background_summary=bg_flag,
                index_cache_mode="nvfp4",
            )
            runner = VLLMPagedGlobalSparseRunner(cfg, device="cpu", indexer_cores=cores)
            num_blocks = 12
            seq_len = 160
            kv_cache = torch.randn(num_blocks, 2, 16, 256, dtype=torch.bfloat16) * 0.1
            scache = runner.get_layer_summary_cache(3, kv_cache)

            h = torch.randn(1, seq_len, 128, dtype=torch.bfloat16)
            core = cores["3"]
            q_idx_5d, hw_4d = core.indexer.project_queries(h)
            k_raw_4d = core.indexer.project_raw_keys(h)
            q_idx_tok = q_idx_5d[0].permute(2, 0, 1, 3).contiguous()
            k_idx_tok = k_raw_4d[0].permute(1, 0, 2).contiguous()
            hw_tok = hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None

            slots = torch.arange(seq_len, dtype=torch.long)
            scache.update_subblock4_from_slot_mapping(
                k_idx_tok, slots, core.indexer.k_norm.weight, num_actual_tokens=seq_len
            )
            req_blocks = torch.arange(num_blocks, dtype=torch.int32)
            q_thd = torch.randn(seq_len, 32, 128, dtype=torch.bfloat16) * 0.1
            g_thd = torch.sigmoid(torch.randn(seq_len, 32, 128, dtype=torch.bfloat16))

            u_pre, act_pre = runner._forward_prefill_request(
                layer_idx=3,
                q_thd=q_thd,
                gate_thd=g_thd,
                q_idx_req=q_idx_tok,
                head_w_req=hw_tok,
                kv_cache=kv_cache,
                summary_cache=scache,
                req_blocks=req_blocks,
                seq_len=seq_len,
            )
            self.assertEqual(tuple(u_pre.shape), (seq_len, 32, 128))
            self.assertTrue(bool(torch.isfinite(u_pre).all().item()))
            self.assertGreater(act_pre, 0)

            u_dec, act_dec = runner._forward_decode_request(
                layer_idx=3,
                q_bhd=q_thd[-1:],
                gate_bhd=g_thd[-1:],
                q_idx_tok=q_idx_tok[-1:],
                head_w_tok=hw_tok[-1:] if hw_tok is not None else None,
                kv_cache=kv_cache,
                summary_cache=scache,
                req_blocks=req_blocks,
                seq_len=seq_len,
            )
            self.assertEqual(tuple(u_dec.shape), (1, 32, 128))
            self.assertTrue(bool(torch.isfinite(u_dec).all().item()))
            self.assertGreater(act_dec, 0)

    def test_05_docker_and_serving_scripts_use_clean_nope_indexer_defaults(self) -> None:
        for rel in (
            "Dockerfile",
            "docker-compose.yml",
            ".env.example",
            "docker/entrypoint.sh",
            "scripts/run_vllm_docker.sh",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("nope_indexer", txt, f"{rel} missing nope_indexer default")
            self.assertIn("4096", txt, f"{rel} missing 4096 default budget")
            self.assertIn("MUSE_SPARSE_BACKGROUND_SUMMARY", txt, f"{rel} missing background summary env")
            self.assertIn("MUSE_SPARSE_INDEX_CACHE", txt, f"{rel} missing index cache env")
            for legacy_tok in ("hnsar_lora", "quest_calibrated", "quest_free", "calibrated_qhead_weights"):
                self.assertNotIn(legacy_tok, txt, f"{rel} still contains legacy token {legacy_tok!r}")

        # Verify shell scripts parse cleanly with `bash -n`:
        for sh_rel in ("docker/entrypoint.sh", "scripts/run_vllm_docker.sh"):
            proc = subprocess.run(
                ["bash", "-n", str(REPO_ROOT / sh_rel)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed on {sh_rel}: {proc.stderr}")

        # Verify verify_openai_api.py & export_merged_bf16_and_gguf.py parse cleanly:
        for py_rel in (
            "scripts/verify_openai_api.py",
            "scripts/export_merged_bf16_and_gguf.py",
            "scripts/generate_nope_indexer_charts.py",
        ):
            ast.parse((REPO_ROOT / py_rel).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
