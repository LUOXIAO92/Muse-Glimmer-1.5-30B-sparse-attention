"""CPU-safe unit tests for streamlined ``NoPE-Indexer`` vLLM plugin & Docker serving assets."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import tomllib
import types
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _indexer_fixture import get_synthetic_bf16_indexer_safetensors  # noqa: E402
import torch  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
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
        self.assertFalse(cfg_default.background_summary)
        self.assertEqual(cfg_default.index_cache_mode, "q4_0")
        self.assertEqual(cfg_default.weights_path, DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)

        # Verify lazy `resolve_weights_path()` auto-downloads BF16 master from HF Hub on runner init:
        bf16_st = get_synthetic_bf16_indexer_safetensors()
        dl_calls: list[tuple[str, str]] = []

        def _fake_hf_dl(repo_id: str, filename: str, **_kw):
            dl_calls.append((repo_id, filename))
            return str(bf16_st)

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.hf_hub_download = _fake_hf_dl  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            resolved_p = cfg_default.resolve_weights_path()
            self.assertEqual(resolved_p, bf16_st)
            self.assertEqual(
                dl_calls[-1],
                (DEFAULT_NOPE_INDEXER_HF_REPO_ID, "nope_indexer_bf16.safetensors"),
            )
            lazy_runner = VLLMPagedGlobalSparseRunner(cfg_default, device="cpu")
            self.assertEqual(len(lazy_runner.indexer_cores), 13)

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

        compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn(
            "${HF_HOME:-~/.cache/huggingface}:/root/.cache/huggingface",
            compose_txt,
            "docker-compose.yml must persist HuggingFace Hub cache across container restarts",
        )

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

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton 4-bit & CUDAGraph tests")
    def test_06_fused_triton_4bit_decode_and_prefill_parity_cuda(self) -> None:
        """Verify cos >= 0.9995 parity across FP4, INT4, FP8, BF16, BG ON & OFF, partial tails, & dense."""
        import torch.nn.functional as F
        from muse_sparse.serving import (
            pack_cmp_fusion_weights,
            run_triton_cudagraph_nope_decode,
            run_triton_score_prefill_tiles_p16_quant,
        )

        device = torch.device("cuda")
        torch.manual_seed(202637)

        idx_cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device=device)
        core = cores["3"]
        core.eval()
        # Give non-trivial cmp/fusion weights so BG ON genuinely exercises Online-LSE merge!
        with torch.no_grad():
            assert core.cmp_branch is not None and core.fusion is not None
            core.cmp_branch.w_dma.normal_(0.0, 0.1)
            core.cmp_branch.w_cmp_k2.normal_(0.0, 0.05)
            core.cmp_branch.w_cmp_v2.normal_(0.0, 0.05)
            core.fusion.delta_lh.fill_(0.0)
            core.fusion.w_psi.normal_(0.0, 0.05)

        cmp_pack = pack_cmp_fusion_weights(core)

        # Test all 4 cache modes x BG ON/OFF x (full blocks, partial tail, dyadic m>0, dense passthrough):
        test_cases = [
            ("nvfp4", True, 256, 2048),    # sparse + BG ON + dyadic m>0 + aligned
            ("nvfp4", True, 256, 2075),    # sparse + BG ON + partial tail page (2075 % 16 = 11, % 64 = 27)
            ("nvfp4", False, 256, 2075),   # sparse + BG OFF + partial tail page
            ("q4_0", True, 256, 2075),     # INT4 Q4_0 + BG ON + partial tail
            ("q4_0", False, 256, 2075),    # INT4 Q4_0 + BG OFF + partial tail
            ("fp8_e4m3", True, 256, 1543), # FP8 + BG ON + partial tail
            ("bfloat16", True, 256, 1543), # BF16 + BG ON + partial tail
            ("bfloat16", False, 1024, 523),# Dense passthrough (seq_len <= budget) + partial tail
            ("nvfp4", True, 1024, 523),    # Dense passthrough with BG ON
        ]

        for cache_mode, bg_on, budget, seq_len in test_cases:
            num_pages = (seq_len + 15) // 16
            num_blocks = num_pages + 16
            # Non-trivial scrambled physical block table:
            perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
            req_blocks = perm[:num_pages].contiguous()
            bt = torch.zeros((1, num_blocks), dtype=torch.int32, device=device)
            bt[0, :num_pages] = req_blocks

            # Contiguous reference KV & hidden states:
            h_seq = torch.randn(1, seq_len, 128, dtype=torch.bfloat16, device=device)
            q_seq = torch.randn(1, 32, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.3
            k_seq = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.3
            v_seq = torch.randn(1, 2, seq_len, 128, dtype=torch.bfloat16, device=device) * 0.3
            g_seq = torch.sigmoid(torch.randn(1, 32, seq_len, 128, dtype=torch.bfloat16, device=device))

            # Scatter into vLLM 5D non-contiguous paged KV layout [2, num_blocks, 16, 2, 128]:
            kv_cache = torch.zeros((2, num_blocks, 16, 2, 128), dtype=torch.bfloat16, device=device)
            pos = torch.arange(seq_len, device=device, dtype=torch.long)
            phys_pos = req_blocks[pos // 16].long()
            intra_pos = pos % 16
            kv_cache[0, phys_pos, intra_pos] = k_seq[0].transpose(0, 1)
            kv_cache[1, phys_pos, intra_pos] = v_seq[0].transpose(0, 1)
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_cache, head_dim=128)

            # Populate paged summary cache from prefix [0..seq_len-1), then update final decode token in-kernel!
            scache = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                num_kv_heads=2,
                page_size=16,
                head_dim=128,
                index_cache_mode=cache_mode,
                indexer_head_dim=128,
                enable_cmp=bg_on,
                device=device,
            )
            with torch.no_grad():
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
                if bg_on:
                    scache.update_cmp64_for_request(
                        req_blocks=req_blocks,
                        k_pages=k_pages,
                        v_pages=v_pages,
                        cmp_branch=core.cmp_branch,
                        seq_len=seq_len - 1,
                    )

                # Reference decode via NoPEIndexerCore.forward_decode_paged (exact PyTorch reference!):
                from muse_sparse.attention import NoPEIndexerKVSession

                core.set_summary_kv_mode(cache_mode)
                core.set_enable_cmp(bg_on)
                core.config.prefill_backend = "reference"
                ref_sess = NoPEIndexerKVSession(
                    batch_size=1,
                    max_seq_len=seq_len + 64,
                    summary_kv_mode=cache_mode,
                    enable_cmp=bg_on,
                    store_kv=False,
                    device=device,
                )
                ref_sess.append(h_seq, k_seq, v_seq, core)
                ref_res = core.forward_decode_paged(
                    hidden_states_q=h_seq[:, -1:, :],
                    q_tilde_bhd=q_seq[:, :, -1, :],
                    gate_bhd=g_seq[:, :, -1, :],
                    kv_session=ref_sess,
                    k_full_bhsd=k_seq,
                    v_full_bhsd=v_seq,
                    budget_cap=budget,
                    enable_cmp=bg_on,
                )

                # Fused Triton paged decode (updating final token slot_all[-1:] inside Kernel 1!):
                u_triton = torch.empty((1, 32, 128), dtype=torch.bfloat16, device=device)
                run_triton_cudagraph_nope_decode(
                    query=q_seq[:, :, -1, :].contiguous(),
                    gate_sig=g_seq[:, :, -1, :].contiguous(),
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
                    enable_cmp=bg_on,
                    norm_eps=core.indexer.k_norm.eps,
                    blk64_k_cmp=scache.blk64_k_cmp if bg_on else None,
                    blk64_v_cmp=scache.blk64_v_cmp if bg_on else None,
                    blk64_tag=scache.blk64_tag if bg_on else None,
                    cmp_pack=cmp_pack if bg_on else None,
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
                    f"Paged decode parity failed for ({cache_mode}, bg={bg_on}, B={budget}, S={seq_len}): cos={cos_paged:.6f}",
                )

                # Also verify contiguous NoPEIndexerCore fused Triton decode path (`prefill_backend="triton"`):
                core.config.prefill_backend = "triton"
                fast_res = core.forward_decode_paged(
                    hidden_states_q=h_seq[:, -1:, :],
                    q_tilde_bhd=q_seq[:, :, -1, :],
                    gate_bhd=g_seq[:, :, -1, :],
                    kv_session=ref_sess,
                    k_full_bhsd=k_seq,
                    v_full_bhsd=v_seq,
                    budget_cap=budget,
                    enable_cmp=bg_on,
                )
                cos_contig = float(
                    F.cosine_similarity(
                        ref_res.u_fused.float().reshape(1, -1),
                        fast_res.u_fused.float().reshape(1, -1),
                    ).item()
                )
                self.assertGreaterEqual(
                    cos_contig,
                    0.9995,
                    f"Contiguous decode parity failed for ({cache_mode}, bg={bg_on}, B={budget}, S={seq_len}): cos={cos_contig:.6f}",
                )

                # Verify fused Triton 4-bit/FP8/BF16 paged prefill tile-max scorer parity:
                ts_quant, qt0 = run_triton_score_prefill_tiles_p16_quant(
                    q_idx_bgrtd=q_idx_5d,
                    idx_k_sub4=scache.idx_k_sub4,
                    head_w_bgrt=hw_4d,
                    seq_len=seq_len,
                    q_offset=0,
                    q_tile_size=16,
                    req_blocks=req_blocks,
                )
                k_sub4_ref = ref_sess.active_subblock4_keys(core)
                ts_ref, qt0_ref = core.indexer.score_prefill_tiles_p16(
                    hidden_states_q=h_seq,
                    k_sub4_bgud=k_sub4_ref,
                    seq_len=seq_len,
                    q_offset=0,
                    q_tile_size=16,
                )
                self.assertEqual(qt0, qt0_ref)
                fin = torch.isfinite(ts_ref) & torch.isfinite(ts_quant)
                self.assertTrue(bool(torch.equal(torch.isfinite(ts_ref), torch.isfinite(ts_quant))))
                if bool(fin.any().item()):
                    cos_pre_sc = float(
                        F.cosine_similarity(
                            ts_ref[fin].reshape(1, -1), ts_quant[fin].reshape(1, -1)
                        ).item()
                    )
                    self.assertGreaterEqual(
                        cos_pre_sc,
                        0.9999,
                        f"Prefill tile-max quant scorer parity failed for {cache_mode}: cos={cos_pre_sc:.6f}",
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for live CUDAGraph capture/replay test")
    def test_07_live_cudagraph_capture_and_replay_bg_on_and_off_cuda(self) -> None:
        """Verify live torch.cuda.CUDAGraph capture & replay for BOTH BG ON and BG OFF (zero host syncs)."""
        import torch.nn.functional as F
        from muse_sparse.serving import (
            StaticNoPEDecodeScratch,
            pack_cmp_fusion_weights,
            run_triton_cudagraph_nope_decode,
        )

        device = torch.device("cuda")
        torch.manual_seed(202638)

        idx_cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device=device)
        core = cores["3"]
        core.eval()
        with torch.no_grad():
            assert core.cmp_branch is not None and core.fusion is not None
            core.cmp_branch.w_dma.normal_(0.0, 0.1)
            core.cmp_branch.w_cmp_k2.normal_(0.0, 0.05)
            core.cmp_branch.w_cmp_v2.normal_(0.0, 0.05)
            core.fusion.delta_lh.fill_(0.0)
            core.fusion.w_psi.normal_(0.0, 0.05)
        cmp_pack = pack_cmp_fusion_weights(core)

        bsz = 2
        max_bt_pages = 128  # 2048 max tokens
        num_blocks = 300
        budget = 256

        for bg_on in (True, False):
            kv_cache = torch.randn((2, num_blocks, 16, 2, 128), dtype=torch.bfloat16, device=device) * 0.25
            k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_cache, head_dim=128)
            scache = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                num_kv_heads=2,
                page_size=16,
                head_dim=128,
                index_cache_mode="nvfp4",
                indexer_head_dim=128,
                enable_cmp=bg_on,
                device=device,
            )
            scratch = StaticNoPEDecodeScratch(
                max_batch=bsz,
                max_blocks=max_bt_pages,
                max_k_topk=budget // 16,
                num_splits=32,
                cmp_splits=16,
                enable_cmp=bg_on,
                device=device,
            )

            # Static graph IO buffers:
            q_buf = torch.randn((bsz, 32, 128), dtype=torch.bfloat16, device=device) * 0.3
            g_buf = torch.sigmoid(torch.randn((bsz, 32, 128), dtype=torch.bfloat16, device=device))
            qi_buf = torch.randn((bsz, 2, 4, 128), dtype=torch.float32, device=device)
            ki_buf = torch.randn((bsz, 2, 128), dtype=torch.float32, device=device)
            hw_buf = torch.ones((bsz, 2, 4), dtype=torch.float32, device=device)
            bt_buf = torch.arange(bsz * max_bt_pages, dtype=torch.int32, device=device).view(bsz, max_bt_pages) % num_blocks
            sl_buf = torch.tensor([128, 640], dtype=torch.int32, device=device)  # req0 dense, req1 sparse!
            slot_buf = torch.tensor([bt_buf[0, 7].item() * 16 + 15, bt_buf[1, 39].item() * 16 + 15], dtype=torch.int64, device=device)
            out_buf = torch.empty((bsz, 32, 128), dtype=torch.bfloat16, device=device)

            # Warmup outside capture (triggers Triton JIT + populates block64 summaries):
            def _step() -> None:
                run_triton_cudagraph_nope_decode(
                    query=q_buf,
                    gate_sig=g_buf,
                    q_idx=qi_buf,
                    k_idx_raw=ki_buf,
                    head_w=hw_buf,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    seq_lens=sl_buf,
                    block_table=bt_buf,
                    slot_mapping=slot_buf,
                    output=out_buf,
                    idx_partial_sum=scache.idx_partial_sum,
                    idx_k_sub4=scache.idx_k_sub4,
                    k_norm_weight=core.indexer.k_norm.weight,
                    budget_cap=budget,
                    budget_ratio=None,
                    frac_min_budget=1024,
                    frac_hard_cap=16384,
                    enable_cmp=bg_on,
                    norm_eps=core.indexer.k_norm.eps,
                    blk64_k_cmp=scache.blk64_k_cmp if bg_on else None,
                    blk64_v_cmp=scache.blk64_v_cmp if bg_on else None,
                    blk64_tag=scache.blk64_tag if bg_on else None,
                    cmp_pack=cmp_pack if bg_on else None,
                    scratch=scratch,
                    is_paged=True,
                )

            _step()
            torch.cuda.synchronize()

            # Capture FULL CUDAGraph (any .item()/.cpu()/.tolist() inside raises CUDA stream capture error!):
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                _step()
            torch.cuda.synchronize()

            # Mutate runtime seq_lens (req0 crosses dense->sparse, req1 crosses 64-token boundary!) & replay:
            sl_buf.copy_(torch.tensor([320, 704], dtype=torch.int32, device=device))
            slot_buf.copy_(
                torch.tensor([bt_buf[0, 19].item() * 16 + 15, bt_buf[1, 43].item() * 16 + 15], dtype=torch.int64, device=device)
            )
            cg.replay()
            torch.cuda.synchronize()
            cg_out = out_buf.clone()
            self.assertTrue(bool(torch.isfinite(cg_out).all().item()))

            # Compare replay output against eager call on identical updated inputs:
            out_buf.zero_()
            _step()
            torch.cuda.synchronize()
            cos_cg = float(
                F.cosine_similarity(cg_out.float().reshape(1, -1), out_buf.float().reshape(1, -1)).item()
            )
            self.assertGreaterEqual(
                cos_cg,
                0.9999,
                f"CUDAGraph replay mismatch for bg_on={bg_on}: cos={cos_cg:.6f}",
            )


if __name__ == "__main__":
    unittest.main()
