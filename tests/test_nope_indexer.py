"""CPU-safe unit tests for ``NoPE-Indexer`` architecture, 4-bit index cache, GGUF Q4_K_M, and export."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _indexer_fixture import (  # noqa: E402
    get_synthetic_bf16_indexer_safetensors,
    get_synthetic_fp8_indexer_safetensors,
)

from safetensors.torch import save_file as save_safetensors_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    NoPEIndexerConfig,
    NoPEIndexerCore,
    NoPEIndexerKVSession,
    build_13_layer_nope_indexer_cores,
    compute_nope_indexer_budget_plan,
    load_nope_indexer_checkpoint,
    save_nope_indexer_checkpoint,
)
from muse_sparse.eval import (  # noqa: E402
    verify_multimodal_splice_exactness_cpu,
)
from muse_sparse.export import (  # noqa: E402
    GGMLType,
    export_merged_model_to_gguf,
    export_standalone_indexer_gguf,
    merge_bf16_checkpoint,
    read_gguf_v3,
)
from muse_sparse.kv_cache import (  # noqa: E402
    QuantizedSummaryTensor,
    bytes_per_summary_vector,
    estimate_indexer_cache_bytes,
    normalize_index_cache_mode,
    quantize_dequantize_summary,
)
from muse_sparse.runtime import (  # noqa: E402
    GLOBAL_NOPE_LAYER_INDICES,
    BoundedSlidingWindowDynamicCache,
    MuseGlimmerBF16CausalLM,
    dequantize_ggml_q4_0_weight_ref,
    dequantize_ggml_q4_k_weight_ref,
    dequantize_ggml_q6_k_weight_ref,
    make_tiny_muse_glimmer_text_config,
    quantize_ggml_q4_0_weight,
    quantize_ggml_q4_k_weight,
    quantize_ggml_q6_k_weight,
)


class TestNoPEIndexerCoreAndExport(unittest.TestCase):
    """Comprehensive CPU unit tests for the streamlined ``NoPE-Indexer`` stack."""

    def test_01_index_cache_modes_and_memory_footprint(self) -> None:
        self.assertEqual(normalize_index_cache_mode("fp4"), "nvfp4")
        self.assertEqual(normalize_index_cache_mode("int4"), "q4_0")
        self.assertEqual(normalize_index_cache_mode("fp8"), "fp8_e4m3")
        self.assertEqual(normalize_index_cache_mode("bf16"), "bfloat16")

        self.assertEqual(bytes_per_summary_vector("nvfp4", dim=128), 72)
        self.assertEqual(bytes_per_summary_vector("q4_0", dim=128), 72)
        self.assertEqual(bytes_per_summary_vector("bfloat16", dim=128), 256)

        st_128k_fp4 = estimate_indexer_cache_bytes(131072, mode="nvfp4")
        st_128k_int4 = estimate_indexer_cache_bytes(131072, mode="q4_0")
        st_1m_fp4 = estimate_indexer_cache_bytes(1048576, mode="nvfp4")
        self.assertAlmostEqual(st_128k_fp4["total_mib"], 58.5, places=3)
        self.assertAlmostEqual(st_128k_int4["total_mib"], 58.5, places=3)
        self.assertAlmostEqual(st_1m_fp4["total_mib"], 468.0, places=3)

        torch.manual_seed(202635)
        x = F.normalize(torch.randn(4, 2, 16, 128), dim=-1) * 1.0
        for mode in ("nvfp4", "q4_0", "fp8_e4m3", "bfloat16"):
            rec = quantize_dequantize_summary(x, mode=mode)
            cos = float(F.cosine_similarity(x.reshape(1, -1), rec.float().reshape(1, -1)).item())
            self.assertGreater(cos, 0.96, f"Low roundtrip cosine for {mode}: {cos}")

            qst = QuantizedSummaryTensor((4, 2, 16, 128), mode=mode, device="cpu")
            qst.write_index(slice(None), x)
            sel = qst.index_select(0, torch.tensor([0, 2]), out_dtype=torch.float32)
            self.assertEqual(tuple(sel.shape), (2, 2, 16, 128))
            self.assertTrue(bool(torch.isfinite(sel).all().item()))

    def test_02_budget_plan_and_background_summary_toggle(self) -> None:
        plan_short = compute_nope_indexer_budget_plan(seq_len=2048, budget_cap=4096, enable_cmp=True)
        self.assertTrue(plan_short.is_dense_passthrough)

        plan_on = compute_nope_indexer_budget_plan(seq_len=131072, budget_cap=1024, enable_cmp=True)
        plan_off = compute_nope_indexer_budget_plan(seq_len=131072, budget_cap=1024, enable_cmp=False)
        self.assertFalse(plan_on.is_dense_passthrough)
        self.assertGreater(plan_on.cmp_total_blocks, 0)
        self.assertEqual(plan_off.cmp_total_blocks, 0)
        self.assertGreater(plan_off.slc_dyn_pages16, plan_on.slc_dyn_pages16)

    def test_03_nope_indexer_core_prefill_on_vs_off_cpu(self) -> None:
        torch.manual_seed(42)
        cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=32,
            subblock_size=4,
            page_size=16,
            q_tile_size=16,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        core = NoPEIndexerCore(cfg).eval()
        bsz, seq_len = 1, 256
        h = torch.randn(bsz, seq_len, 128, dtype=torch.bfloat16)
        q = torch.randn(bsz, 8, seq_len, 32, dtype=torch.bfloat16)
        k = torch.randn(bsz, 2, seq_len, 32, dtype=torch.bfloat16)
        v = torch.randn(bsz, 2, seq_len, 32, dtype=torch.bfloat16)
        g = torch.sigmoid(torch.randn(bsz, 8, seq_len, 32, dtype=torch.bfloat16))

        with torch.no_grad():
            res_on = core.forward_prefill(
                hidden_states_q=h,
                hidden_states_k=h,
                q_tilde_bhsd=q,
                k_tilde_bhsd=k,
                v_bhsd=v,
                gate_bhsd=g,
                budget_cap=128,
                enable_cmp=True,
                backend="reference",
            )
            res_off = core.forward_prefill(
                hidden_states_q=h,
                hidden_states_k=h,
                q_tilde_bhsd=q,
                k_tilde_bhsd=k,
                v_bhsd=v,
                gate_bhsd=g,
                budget_cap=128,
                enable_cmp=False,
                backend="reference",
            )

        self.assertEqual(tuple(res_on.u_fused.shape), (bsz, 8, seq_len, 32))
        self.assertEqual(tuple(res_off.u_fused.shape), (bsz, 8, seq_len, 32))
        self.assertTrue(bool(torch.isfinite(res_on.u_fused).all().item()))
        self.assertTrue(bool(torch.isfinite(res_off.u_fused).all().item()))

    def test_04_bounded_swa_dynamic_cache_eviction(self) -> None:
        cfg = make_tiny_muse_glimmer_text_config(num_hidden_layers=8, sliding_window=64)
        cache = BoundedSlidingWindowDynamicCache(config=cfg)
        k_chunk = torch.randn(1, 2, 100, 32, dtype=torch.bfloat16)
        v_chunk = torch.randn(1, 2, 100, 32, dtype=torch.bfloat16)
        for l_idx in range(8):
            cache.update(k_chunk.clone(), v_chunk.clone(), l_idx)
        cache.compact_sliding_window_layers_()

        self.assertLessEqual(cache.max_swa_cached_tokens(), 63)
        self.assertEqual(int(cache.layers[3].keys.shape[2]), 100)
        self.assertEqual(int(cache.layers[7].keys.shape[2]), 100)

    def test_05_ggml_q4k_q6k_q40_quantization_roundtrip(self) -> None:
        torch.manual_seed(123)
        w = torch.randn(16, 256, dtype=torch.float32) * 0.25

        for q_fn, dq_fn, min_cos in (
            (quantize_ggml_q4_k_weight, dequantize_ggml_q4_k_weight_ref, 0.990),
            (quantize_ggml_q6_k_weight, dequantize_ggml_q6_k_weight_ref, 0.999),
            (quantize_ggml_q4_0_weight, dequantize_ggml_q4_0_weight_ref, 0.985),
        ):
            packed = q_fn(w)
            rec = dq_fn(*packed, out_dtype=torch.float32)
            cos = float(F.cosine_similarity(w.reshape(1, -1), rec.reshape(1, -1)).item())
            self.assertGreater(cos, min_cos)

    def test_06_bf16_packaging_and_gguf_v3_roundtrip_export(self) -> None:
        cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            sliding_window=32,
        )
        model = MuseGlimmerBF16CausalLM.from_config(cfg, device="cpu", dtype=torch.bfloat16)
        idx_cfg = NoPEIndexerConfig(
            hidden_size=64,
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=16,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=16,
            enable_cmp=False,
            include_cmp_modules=False,
            summary_kv_mode="nvfp4",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device="cpu")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            base_dir = tmp_p / "base_bf16"
            base_dir.mkdir()
            (base_dir / "config.json").write_text(
                json.dumps(cfg.to_dict(), indent=2), encoding="utf-8"
            )
            base_tensors = {
                f"model.language_model.{k}" if not k.startswith("lm_head") else k: v.detach().cpu()
                for k, v in model.state_dict().items()
            }
            save_safetensors_file(base_tensors, str(base_dir / "model.safetensors"))

            idx_st = tmp_p / "nope_indexer_tiny.safetensors"
            save_nope_indexer_checkpoint(
                cores,
                idx_st,
                storage_dtype=torch.float8_e4m3fn,
            )

            merged_dir = tmp_p / "packaged_bf16"
            manifest = merge_bf16_checkpoint(
                base_model_dir=base_dir,
                output_dir=merged_dir,
                indexer_path=idx_st,
            )
            self.assertEqual(manifest["format"], "muse_sparse_nope_indexer_bf16_hf")
            self.assertTrue((merged_dir / "model-sparse-indexer.safetensors").is_file())

            full_gguf = tmp_p / "tiny_full.gguf"
            export_merged_model_to_gguf(
                merged_model_dir=merged_dir,
                output_gguf_path=full_gguf,
                out_type=GGMLType.F16,
                indexer_type=GGMLType.F16,
                default_top_k=4096,
            )
            parsed_full = read_gguf_v3(full_gguf, load_tensors=True)
            self.assertEqual(parsed_full.version, 3)
            self.assertEqual(parsed_full.metadata["muse_glimmer.attention.indexer.top_k"], 4096)
            self.assertIn("blk.3.indexer.attn_q_b.weight", parsed_full.tensor_specs)
            self.assertIn("blk.3.indexer.attn_k.weight", parsed_full.tensor_specs)

            solo_gguf = tmp_p / "tiny_solo.gguf"
            export_standalone_indexer_gguf(
                indexer_path=idx_st,
                output_gguf_path=solo_gguf,
                indexer_type=GGMLType.F16,
                default_top_k=4096,
            )
            parsed_solo = read_gguf_v3(solo_gguf, load_tensors=True)
            self.assertEqual(parsed_solo.version, 3)
            self.assertEqual(len(parsed_solo.tensor_specs), 5)

    def test_07_multimodal_splice_exactness_and_bundled_checkpoint_load(self) -> None:
        res = verify_multimodal_splice_exactness_cpu()
        self.assertTrue(res["verified"])
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertTrue(res["exact_bit_match"])

        for fixture_fn, expected_dtype, expected_tensors in (
            (get_synthetic_bf16_indexer_safetensors, "bfloat16", 195),
            (get_synthetic_fp8_indexer_safetensors, "float8_e4m3fn", 221),
        ):
            st_path = fixture_fn()
            self.assertTrue(st_path.is_file())
            cores, payload = load_nope_indexer_checkpoint(
                st_path,
                config_overrides={"prefill_backend": "reference", "budget_cap": 4096},
                device="cpu",
            )
            self.assertEqual(
                tuple(int(k) for k in sorted(cores.keys(), key=int)),
                GLOBAL_NOPE_LAYER_INDICES,
            )
            self.assertEqual(payload["metadata"]["storage_dtype"], expected_dtype)
            self.assertEqual(payload["num_tensors"], expected_tensors)

    def test_08_forward_decode_paged_4bit_bg_on_and_off_parity(self) -> None:
        """Verify NoPEIndexerCore.forward_decode_paged across nvfp4/q4_0/bf16 and BG ON/OFF."""
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        h_dim = 128 if use_cuda else 32
        n_q = 32 if use_cuda else 8
        seq_len = 2573 if use_cuda else 141  # includes non-aligned partial tail page
        budget = 1024 if use_cuda else 64

        for mode in ("nvfp4", "q4_0", "bfloat16"):
            for enable_cmp in (True, False):
                torch.manual_seed(202637)
                cfg = NoPEIndexerConfig(
                    hidden_size=256 if use_cuda else 64,
                    num_qo_heads=n_q,
                    num_kv_heads=2,
                    head_dim=h_dim,
                    num_indexer_q_heads_per_kv=4 if use_cuda else 2,
                    indexer_head_dim=h_dim,
                    subblock_size=4,
                    page_size=16,
                    q_tile_size=16,
                    enable_cmp=enable_cmp,
                    include_cmp_modules=True,
                    summary_kv_mode=mode,
                    prefill_backend="reference",
                )
                core_ref = NoPEIndexerCore(cfg).to(device=device).eval()
                h_ctx = torch.randn(1, seq_len, cfg.hidden_size, device=device, dtype=torch.bfloat16) * 0.3
                k_ctx = torch.randn(1, 2, seq_len, h_dim, device=device, dtype=torch.bfloat16) * 0.3
                v_ctx = torch.randn(1, 2, seq_len, h_dim, device=device, dtype=torch.bfloat16) * 0.3
                q_tok = torch.randn(1, n_q, h_dim, device=device, dtype=torch.bfloat16) * 0.3
                g_tok = torch.sigmoid(torch.randn(1, n_q, h_dim, device=device, dtype=torch.bfloat16))
                h_tok = h_ctx[:, -1:, :]

                sess = NoPEIndexerKVSession(
                    batch_size=1,
                    max_seq_len=seq_len + 64,
                    summary_kv_mode=mode,
                    enable_cmp=enable_cmp,
                    store_kv=False,
                    num_qo_heads=n_q,
                    num_kv_heads=2,
                    head_dim=h_dim,
                    indexer_head_dim=h_dim,
                    device=device,
                )
                sess.append(h_ctx, k_ctx, v_ctx, core_ref)

                with torch.no_grad():
                    res_ref = core_ref.forward_decode_paged(
                        hidden_states_q=h_tok,
                        q_tilde_bhd=q_tok,
                        gate_bhd=g_tok,
                        kv_session=sess,
                        k_full_bhsd=k_ctx,
                        v_full_bhsd=v_ctx,
                        budget_cap=budget,
                        enable_cmp=enable_cmp,
                    )
                self.assertEqual(tuple(res_ref.u_fused.shape), (1, n_q, h_dim))
                self.assertTrue(bool(torch.isfinite(res_ref.u_fused).all().item()))

                if use_cuda:
                    core_ref.config.prefill_backend = "triton"
                    with torch.no_grad():
                        res_tri = core_ref.forward_decode_paged(
                            hidden_states_q=h_tok,
                            q_tilde_bhd=q_tok,
                            gate_bhd=g_tok,
                            kv_session=sess,
                            k_full_bhsd=k_ctx,
                            v_full_bhsd=v_ctx,
                            budget_cap=budget,
                            enable_cmp=enable_cmp,
                        )
                    cos = float(
                        F.cosine_similarity(
                            res_ref.u_fused.float().reshape(1, -1),
                            res_tri.u_fused.float().reshape(1, -1),
                        ).item()
                    )
                    self.assertGreaterEqual(
                        cos,
                        0.9995,
                        f"forward_decode_paged parity failed for mode={mode}, enable_cmp={enable_cmp}: cos={cos:.6f}",
                    )


if __name__ == "__main__":
    unittest.main()
