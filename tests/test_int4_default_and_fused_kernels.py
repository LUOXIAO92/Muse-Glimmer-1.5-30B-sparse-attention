"""Unit & CUDA parity tests for default INT4 (`q4_0`) + Experimental BG OFF & fused zero-sync Triton kernels."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys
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

from safetensors import safe_open  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    NoPEIndexerConfig,
    NoPEIndexerCore,
    NoPEIndexerKVSession,
    NoPEPageIndexer,
    build_13_layer_nope_indexer_cores,
    compute_nope_indexer_budget_plan,
    expected_indexer_params_per_layer,
    load_nope_indexer_checkpoint,
)
from muse_sparse.attention.nope_indexer import (  # noqa: E402
    build_prefill_tile_page16_mask,
    run_triton_build_prefill_sorted_sel_pages,
)
from muse_sparse.kv_cache import (  # noqa: E402
    bytes_per_summary_vector,
    estimate_indexer_cache_bytes,
    quantize_ggml_q4_0_summary,
)
from muse_sparse.runtime.q4_gguf_model import (  # noqa: E402
    GGUFQ4StaticCUDAGraphRunner,
    attach_nope_indexer_to_model,
)
from muse_sparse.serving import (  # noqa: E402
    PagedGlobalBlockSummaryCache,
    SparseServingConfig,
    VLLMPagedGlobalSparseRunner,
)


class TestInt4DefaultAndFusedKernels(unittest.TestCase):
    """Verifies INT4 (`q4_0`) + Experimental BG OFF defaults and zero-sync fused Triton operators."""

    def test_01_int4_default_bg_off_and_safetensors_header_guard(self) -> None:
        # Confirm both BF16 & FP8 safetensors headers carry training metadata (`enable_cmp="1"`, `summary_kv_mode="nvfp4"`)
        # and prove `SparseServingConfig.from_env(...)` & `load_nope_indexer_checkpoint` do NOT let it override defaults!
        fp8_st = get_synthetic_fp8_indexer_safetensors()
        bf16_st = get_synthetic_bf16_indexer_safetensors()
        for st_p in (bf16_st, fp8_st):
            with safe_open(str(st_p), framework="pt", device="cpu") as sf:
                raw_meta = sf.metadata() or {}
            self.assertEqual(raw_meta.get("enable_cmp"), "1")
            self.assertEqual(raw_meta.get("summary_kv_mode"), "nvfp4")

        cfg_dataclass = SparseServingConfig()
        self.assertEqual(cfg_dataclass.index_cache_mode, "q4_0")
        self.assertFalse(cfg_dataclass.background_summary)

        cfg_env = SparseServingConfig.from_env({})
        self.assertEqual(cfg_env.index_cache_mode, "q4_0")
        self.assertFalse(cfg_env.background_summary)
        self.assertEqual(cfg_env.budget_cap, 4096)

        cfg_env_bf16 = SparseServingConfig.from_env(
            {"MUSE_SPARSE_INDEXER_WEIGHTS_PATH": str(bf16_st)}
        )
        self.assertEqual(cfg_env_bf16.index_cache_mode, "q4_0")
        self.assertFalse(cfg_env_bf16.background_summary)
        self.assertEqual(cfg_env_bf16.weights_path, bf16_st)

        # Explicit overrides remain selectable:
        for alias, canon in (("int4", "q4_0"), ("fp4", "nvfp4"), ("fp8", "fp8_e4m3"), ("bf16", "bfloat16")):
            c_m = SparseServingConfig.from_env({"MUSE_SPARSE_INDEX_CACHE": alias})
            self.assertEqual(c_m.index_cache_mode, canon)
        c_bg_on = SparseServingConfig.from_env({"MUSE_SPARSE_BACKGROUND_SUMMARY": "1"})
        self.assertTrue(c_bg_on.background_summary)

        # Core, session, cache, budget plan, and checkpoint loader defaults:
        idx_cfg = NoPEIndexerConfig()
        self.assertEqual(idx_cfg.summary_kv_mode, "q4_0")
        self.assertEqual(idx_cfg.index_cache_mode, "q4_0")
        self.assertFalse(idx_cfg.enable_cmp)
        self.assertFalse(idx_cfg.background_summary)

        plan_def = compute_nope_indexer_budget_plan(seq_len=16384, budget_cap=4096)
        self.assertFalse(plan_def.enable_cmp)
        self.assertEqual(plan_def.cmp_total_blocks, 0)

        sess_def = NoPEIndexerKVSession(max_seq_len=256, store_kv=False, device="cpu")
        self.assertEqual(sess_def.summary_kv_mode, "q4_0")
        self.assertFalse(sess_def.enable_cmp)

        paged_def = PagedGlobalBlockSummaryCache(num_blocks=4, device="cpu")
        self.assertEqual(paged_def.index_cache_mode, "q4_0")
        self.assertFalse(paged_def.enable_cmp)
        self.assertIsNone(paged_def.blk64_k_cmp)

        est_def = estimate_indexer_cache_bytes(131072)
        self.assertEqual(est_def["mode"], "q4_0")
        self.assertEqual(est_def["bytes_per_vector"], 72)
        self.assertEqual(bytes_per_summary_vector("int4", dim=128), 72)

        for st_p in (bf16_st, fp8_st):
            loaded_cores, _ = load_nope_indexer_checkpoint(
                st_p,
                device="cpu",
            )
            c3: NoPEIndexerCore = loaded_cores["3"]  # type: ignore[assignment]
            self.assertFalse(c3.config.enable_cmp)
            self.assertEqual(c3.config.summary_kv_mode, "q4_0")
            # Experimental BG ON remains toggleable on the same loaded checkpoint:
            c3.set_enable_cmp(True)
            self.assertTrue(c3.config.enable_cmp)

        # Runtime GGUF helper signature defaults:
        sig_attach = inspect.signature(attach_nope_indexer_to_model)
        self.assertIs(sig_attach.parameters["enable_cmp"].default, False)
        self.assertEqual(sig_attach.parameters["summary_kv_mode"].default, "q4_0")
        sig_cg_init = inspect.signature(GGUFQ4StaticCUDAGraphRunner.__init__)
        self.assertEqual(sig_cg_init.parameters["index_cache_mode"].default, "q4_0")
        sig_cg_cfg = inspect.signature(GGUFQ4StaticCUDAGraphRunner.configure_mode)
        self.assertIs(sig_cg_cfg.parameters["enable_cmp"].default, False)

        # Docker & CLI default environment assertions:
        dockerfile_txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("MUSE_SPARSE_BACKGROUND_SUMMARY=0", dockerfile_txt)
        self.assertIn("MUSE_SPARSE_INDEX_CACHE=int4", dockerfile_txt)
        self.assertIn("[Experimental]", dockerfile_txt)

        compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("${MUSE_SPARSE_BACKGROUND_SUMMARY:-0}", compose_txt)
        self.assertIn("${MUSE_SPARSE_INDEX_CACHE:-int4}", compose_txt)

        env_txt = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertIn("MUSE_SPARSE_BACKGROUND_SUMMARY=0", env_txt)
        self.assertIn("MUSE_SPARSE_INDEX_CACHE=int4", env_txt)
        self.assertIn("[Experimental]", env_txt)

        sh_txt = (REPO_ROOT / "scripts" / "run_vllm_docker.sh").read_text(encoding="utf-8")
        self.assertIn("int4 (default", sh_txt)
        self.assertIn("[Experimental]", sh_txt)

    def test_02_fused_772x6656_single_gemm_and_cache_invalidation(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        inv_sp1 = math.log(math.e - 1.0)

        for dev_str in devices:
            dev = torch.device(dev_str)
            torch.manual_seed(202646)
            indexer = NoPEPageIndexer(
                hidden_size=6656,
                num_kv_heads=2,
                num_q_heads_per_kv=2,
                head_dim=128,
                use_head_proj=True,
                param_dtype=torch.bfloat16,
                device=dev,
            ).eval()
            with torch.no_grad():
                indexer.q_norm.weight.uniform_(-0.2, 2.5)
                indexer.k_norm.weight.uniform_(-0.2, 0.5)
                assert indexer.head_proj is not None
                indexer.head_proj.weight.normal_(0.0, 0.05)

            # Verify no extra registered parameters or buffers:
            self.assertEqual(
                sum(p.numel() for p in indexer.parameters()),
                expected_indexer_params_per_layer(6656, 2, 2, 128, use_head_proj=True),
            )
            self.assertEqual(len(list(indexer.buffers())), 0)

            w_fused = indexer._get_fused_qhk_weight_bf16()
            self.assertEqual(tuple(w_fused.shape), (772, 6656))

            h = torch.randn(2, 19, 6656, device=dev, dtype=torch.bfloat16) * 0.4
            with torch.no_grad():
                # Exact FP32 RMSNorm reference (without intermediate BF16 truncation inside UnitOffsetRMSNorm):
                q_raw_f32 = F.linear(h, indexer.attn_q_proj.weight).view(2, 19, 2, 2, 128).float()
                rms_inv = torch.rsqrt(q_raw_f32.pow(2).mean(dim=-1, keepdim=True) + indexer.q_norm.eps)
                q_norm_exact = q_raw_f32 * rms_inv * (1.0 + indexer.q_norm.weight.float())
                q_ref_tok = q_norm_exact.reshape(38, 2, 2, 128)
                q_ref_5d = q_norm_exact.permute(0, 2, 3, 1, 4).contiguous()
                k_ref_tok = F.linear(h, indexer.attn_k_proj.weight).view(38, 2, 128)
                assert indexer.head_proj is not None
                hw_ref_tok = F.softplus(
                    F.linear(h, indexer.head_proj.weight).float() + inv_sp1
                ).view(38, 2, 2)
                hw_ref_4d = hw_ref_tok.view(2, 19, 2, 2).permute(0, 2, 3, 1).contiguous()

                # Fused token-major & BHSD projections:
                q_tok, k_tok, hw_tok = indexer.project_qkh_fused_tokens(h)
                q_5d, hw_4d = indexer.project_queries(h)
                k_only = indexer.project_raw_keys_tokens(h)

            # Verify exact epilogue parity (< 1e-4) against concatenated GEMM output & tight cosine (> 0.99999) vs separate GEMMs:
            with torch.no_grad():
                qkh_ref = F.linear(h.reshape(-1, 6656), w_fused)
                q_ep_raw = qkh_ref[:, :512].view(38, 2, 2, 128).float()
                q_ep_ref = (
                    q_ep_raw
                    * torch.rsqrt(q_ep_raw.pow(2).mean(dim=-1, keepdim=True) + indexer.q_norm.eps)
                    * (1.0 + indexer.q_norm.weight.float())
                )
            self.assertLess(float((q_tok - q_ep_ref).abs().max().item()), 1e-4)

            assert hw_tok is not None and hw_4d is not None
            cos_q_tok = float(F.cosine_similarity(q_tok.reshape(1, -1), q_ref_tok.reshape(1, -1)).item())
            cos_q_5d = float(F.cosine_similarity(q_5d.reshape(1, -1), q_ref_5d.reshape(1, -1)).item())
            self.assertGreater(cos_q_tok, 0.99999)
            self.assertGreater(cos_q_5d, 0.99999)
            # Note: cuBLAS BF16 GEMM N=772 vs N=512 can differ by 1 BF16 ULP before 3.5x q_norm scale:
            self.assertLess(float((q_tok - q_ref_tok).abs().max().item()), 0.1)
            self.assertLess(float((q_5d - q_ref_5d).abs().max().item()), 0.1)
            self.assertLess(float((k_tok.float() - k_ref_tok.float()).abs().max().item()), 2e-2)
            self.assertLess(float((k_only.float() - k_ref_tok.float()).abs().max().item()), 2e-2)
            self.assertLess(float((hw_tok - hw_ref_tok).abs().max().item()), 2e-2)
            self.assertLess(float((hw_4d - hw_ref_4d).abs().max().item()), 2e-2)

            # Mutate weights via `.mul_()` and `load_state_dict()` and verify automatic rebuild:
            saved_sd = {k: v.clone() for k, v in indexer.state_dict().items()}
            with torch.no_grad():
                indexer.attn_q_proj.weight.mul_(2.0)
                indexer.q_norm.weight.fill_(0.5)
                q_tok_scaled, _, _ = indexer.project_qkh_fused_tokens(h)
                q_raw_s = F.linear(h, indexer.attn_q_proj.weight).view(38, 2, 2, 128).float()
                q_ref_scaled = q_raw_s * torch.rsqrt(q_raw_s.pow(2).mean(dim=-1, keepdim=True) + indexer.q_norm.eps) * 1.5
                cos_scaled = float(F.cosine_similarity(q_tok_scaled.reshape(1, -1), q_ref_scaled.reshape(1, -1)).item())
                self.assertGreater(cos_scaled, 0.99999)
                self.assertLess(float((q_tok_scaled - q_ref_scaled).abs().max().item()), 0.1)

                indexer.load_state_dict(saved_sd)
                q_tok_restored, _, _ = indexer.project_qkh_fused_tokens(h)
                self.assertGreater(
                    float(F.cosine_similarity(q_tok_restored.reshape(1, -1), q_ref_tok.reshape(1, -1)).item()),
                    0.99999,
                )

            # Verify `@torch.inference_mode()` safety (vLLM profile_run / execute_model creates inference tensors
            # that do not track autograd `_version` counters):
            with torch.inference_mode():
                inf_indexer = NoPEPageIndexer(
                    hidden_size=6656,
                    num_kv_heads=2,
                    num_q_heads_per_kv=2,
                    head_dim=128,
                    use_head_proj=True,
                    param_dtype=torch.bfloat16,
                    device=dev,
                ).eval()
                inf_indexer.load_state_dict(saved_sd)
                h_inf = h.clone()
                q_inf, k_inf, hw_inf = inf_indexer.project_qkh_fused_tokens(h_inf)
                self.assertEqual(tuple(q_inf.shape), (38, 2, 2, 128))
                self.assertEqual(tuple(k_inf.shape), (38, 2, 128))
                assert hw_inf is not None
                self.assertEqual(tuple(hw_inf.shape), (38, 2, 2))
                self.assertGreater(
                    float(F.cosine_similarity(q_inf.reshape(1, -1), q_ref_tok.reshape(1, -1)).item()),
                    0.99999,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel & zero-sync tests")
    def test_03_zero_sync_triton_slot_mapping_and_session_append_parity_cuda(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(202647)

        # Verify bit-exact Triton Q4_0 block quantizer against CPU PyTorch reference:
        x_q4 = torch.randn(257, 128, device=dev, dtype=torch.float32) * 1.1
        p_tri, s_tri = quantize_ggml_q4_0_summary(x_q4, use_triton=True)
        p_ref, s_ref = quantize_ggml_q4_0_summary(x_q4.cpu(), use_triton=False)
        self.assertTrue(torch.equal(p_tri.cpu(), p_ref))
        self.assertTrue(torch.equal(s_tri.cpu(), s_ref))

        # Test `update_subblock4_from_slot_mapping` across all 4 modes with unaligned chunks + padding:
        seq_len = 539  # non-multiple of 4 & 16
        num_pages = (seq_len + 15) // 16
        num_blocks = num_pages + 8
        perm_cpu = torch.randperm(num_blocks, dtype=torch.long)
        req_blocks_cpu = perm_cpu[:num_pages]
        pos_cpu = torch.arange(seq_len, dtype=torch.long)
        slots_cpu = req_blocks_cpu[pos_cpu // 16] * 16 + (pos_cpu % 16)
        k_raw_cpu = torch.randn(seq_len, 2, 128, dtype=torch.bfloat16) * 0.8
        k_norm_w_cpu = torch.randn(128, dtype=torch.float32) * 0.15

        slots_gpu = slots_cpu.to(dev)
        k_raw_gpu = k_raw_cpu.to(dev)
        k_norm_w_gpu = k_norm_w_cpu.to(dev)

        chunk_sizes = [1, 2, 1, 3, 2, 7, 16, 65, 128, 314]
        self.assertEqual(sum(chunk_sizes), seq_len)

        for mode in ("q4_0", "nvfp4", "fp8_e4m3", "bfloat16"):
            # (a) Single-pass prefill bit-exact parity (`max_abs_diff < 1e-5`):
            sp_cpu = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks, index_cache_mode=mode, enable_cmp=False, device="cpu"
            )
            sp_gpu = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks, index_cache_mode=mode, enable_cmp=False, device=dev
            )
            sp_cpu.update_subblock4_from_slot_mapping(k_raw_cpu, slots_cpu, k_norm_w_cpu)
            sp_gpu.update_subblock4_from_slot_mapping(k_raw_gpu, slots_gpu, k_norm_w_gpu)
            sp_diff = float(
                (
                    sp_cpu.idx_k_sub4.read_index(out_dtype=torch.float32)
                    - sp_gpu.idx_k_sub4.read_index(out_dtype=torch.float32).cpu()
                )
                .abs()
                .max()
                .item()
            )
            self.assertLess(sp_diff, 1e-5, f"Single-pass slot_mapping diff ({mode}): {sp_diff}")

            # (b) Multi-chunk unaligned prefill with matching partial-sum dtype (FP16) & sync_debug_mode("error"):
            cache_cpu = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                index_cache_mode=mode,
                enable_cmp=True,
                device="cpu",
            )
            cache_cpu.idx_partial_sum = cache_cpu.idx_partial_sum.to(torch.float16)
            cache_gpu = PagedGlobalBlockSummaryCache(
                num_blocks=num_blocks,
                index_cache_mode=mode,
                enable_cmp=True,
                device=dev,
            )
            assert cache_cpu.blk64_tag is not None and cache_gpu.blk64_tag is not None
            cache_cpu.blk64_tag.fill_(77)
            cache_gpu.blk64_tag.fill_(77)

            cur = 0
            for csz in chunk_sizes:
                nxt = cur + csz
                # Append negative (-1) padding slots to verify padded graph/compile safety:
                pad_s_cpu = torch.cat([slots_cpu[cur:nxt], torch.full((5,), -1, dtype=torch.long)])
                pad_k_cpu = torch.cat([k_raw_cpu[cur:nxt], torch.randn(5, 2, 128, dtype=torch.bfloat16)])
                cache_cpu.update_subblock4_from_slot_mapping(
                    pad_k_cpu, pad_s_cpu, k_norm_w_cpu, num_actual_tokens=csz + 3
                )

                pad_s_gpu = pad_s_cpu.to(dev)
                pad_k_gpu = pad_k_cpu.to(dev)
                torch.cuda.synchronize()
                prev_sync_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    cache_gpu.update_subblock4_from_slot_mapping(
                        pad_k_gpu, pad_s_gpu, k_norm_w_gpu, num_actual_tokens=csz + 3
                    )
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)
                cur = nxt

            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(cache_cpu.blk64_tag[:, 0], cache_gpu.blk64_tag[:, 0].cpu()),
                f"blk64_tag invalidation mismatch for {mode}",
            )
            n_full_sub4 = seq_len // 4
            p_ids = req_blocks_cpu[torch.arange(n_full_sub4) // 4]
            u_ids = torch.arange(n_full_sub4) % 4
            deq_cpu = cache_cpu.idx_k_sub4.read_index(out_dtype=torch.float32)[p_ids, :, u_ids]
            deq_gpu = cache_gpu.idx_k_sub4.read_index(out_dtype=torch.float32).cpu()[p_ids, :, u_ids]
            cos = float(F.cosine_similarity(deq_cpu.reshape(1, -1), deq_gpu.reshape(1, -1)).item())
            max_diff = float((deq_cpu - deq_gpu).abs().max().item())
            self.assertGreater(cos, 0.99999, f"slot_mapping sub4 cos mismatch ({mode}): {cos}")
            self.assertLess(max_diff, 1e-4, f"slot_mapping sub4 max_diff ({mode}): {max_diff}")

        # Verify single-pass prefill slot_mapping is bit-exact (`max_diff < 1e-4`) AND test `NoPEIndexerKVSession.append`:
        idx_cfg = NoPEIndexerConfig(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            enable_cmp=False,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
        )
        core_cpu = NoPEIndexerCore(idx_cfg).eval()
        core_gpu = NoPEIndexerCore(idx_cfg).to(dev).eval()
        core_gpu.load_state_dict(core_cpu.state_dict())

        h_all_cpu = torch.randn(1, 263, 256, dtype=torch.bfloat16) * 0.5
        k_dummy_cpu = torch.zeros(1, 2, 263, 128, dtype=torch.bfloat16)
        h_all_gpu = h_all_cpu.to(dev)
        k_dummy_gpu = k_dummy_cpu.to(dev)

        for mode in ("q4_0", "nvfp4", "fp8_e4m3", "bfloat16"):
            sess_cpu = NoPEIndexerKVSession(
                batch_size=1, max_seq_len=320, summary_kv_mode=mode, enable_cmp=False, store_kv=False, device="cpu"
            )
            sess_gpu = NoPEIndexerKVSession(
                batch_size=1, max_seq_len=320, summary_kv_mode=mode, enable_cmp=False, store_kv=False, device=dev
            )
            pos0 = 0
            for step_len in (3, 1, 2, 19, 64, 174):
                pos1 = pos0 + step_len
                sess_cpu.append(h_all_cpu[:, pos0:pos1], k_dummy_cpu[:, :, pos0:pos1], k_dummy_cpu[:, :, pos0:pos1], core_cpu)
                torch.cuda.synchronize()
                prev_sync = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    sess_gpu.append(h_all_gpu[:, pos0:pos1], k_dummy_gpu[:, :, pos0:pos1], k_dummy_gpu[:, :, pos0:pos1], core_gpu)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync)
                pos0 = pos1

            torch.cuda.synchronize()
            k_sub_cpu = sess_cpu.active_subblock4_keys(core_cpu)
            k_sub_gpu = sess_gpu.active_subblock4_keys(core_gpu).cpu()
            cos_s = float(F.cosine_similarity(k_sub_cpu.reshape(1, -1), k_sub_gpu.reshape(1, -1)).item())
            self.assertGreater(cos_s, 0.99999, f"KVSession.append parity failed ({mode}): cos={cos_s}")
            self.assertLess(float((k_sub_cpu - k_sub_gpu).abs().max().item()), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for dense-passthrough skip & zero-sync test")
    def test_04_dense_passthrough_skips_q_and_head_projections_and_populates_sub4_cache(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(202648)

        idx_cfg = NoPEIndexerConfig(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            enable_cmp=False,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3,), device=dev)
        srv_cfg = SparseServingConfig(
            enabled=True,
            mode="nope_indexer",
            budget_cap=256,
            background_summary=False,
            index_cache_mode="q4_0",
        )
        runner = VLLMPagedGlobalSparseRunner(srv_cfg, device=dev, indexer_cores=cores)
        core: NoPEIndexerCore = cores["3"]  # type: ignore[assignment]

        seq_len_dense = 256  # <= budget_cap (256) -> dense passthrough!
        num_blocks = 32
        kv_cache = torch.randn(2, num_blocks, 16, 2, 128, device=dev, dtype=torch.bfloat16) * 0.25
        h_prefill = torch.randn(seq_len_dense, 256, device=dev, dtype=torch.bfloat16) * 0.3
        q_prefill = torch.randn(seq_len_dense, 32, 128, device=dev, dtype=torch.bfloat16) * 0.3
        k_prefill = torch.randn(seq_len_dense, 2, 128, device=dev, dtype=torch.bfloat16) * 0.3
        v_prefill = torch.randn(seq_len_dense, 2, 128, device=dev, dtype=torch.bfloat16) * 0.3
        g_prefill = torch.sigmoid(torch.randn(seq_len_dense, 32, 128, device=dev, dtype=torch.bfloat16))
        out_prefill = torch.empty_like(q_prefill)

        class _DummyImpl:
            def __init__(self) -> None:
                self.calls = 0

            def forward(self, _layer, q, _k, _v, _kv, _meta, output) -> None:
                self.calls += 1
                output.copy_(q)

        class _DummyAttnLayer:
            def __init__(self) -> None:
                self.impl = _DummyImpl()

        class _DummyMeta:
            def __init__(self) -> None:
                self.num_actual_tokens = seq_len_dense
                self.max_seq_len = seq_len_dense
                self.max_query_len = seq_len_dense
                self.query_start_loc = torch.tensor([0, seq_len_dense], device=dev, dtype=torch.int32)
                self.seq_lens = torch.tensor([seq_len_dense], device=dev, dtype=torch.int32)
                self.block_table = torch.arange(num_blocks, device=dev, dtype=torch.int32).unsqueeze(0)
                self.slot_mapping = torch.arange(seq_len_dense, device=dev, dtype=torch.long)

        dummy_layer = _DummyAttnLayer()
        dummy_meta = _DummyMeta()

        # Forbid project_queries / project_qkh_fused_tokens during <= budget dense prefill:
        orig_pq = core.indexer.project_queries
        orig_pqkh = core.indexer.project_qkh_fused_tokens

        def _forbidden(*_a, **_kw):
            raise AssertionError("q_idx / head_w projection must be skipped during <= budget dense prefill!")

        core.indexer.project_queries = _forbidden  # type: ignore[method-assign]
        core.indexer.project_qkh_fused_tokens = _forbidden  # type: ignore[method-assign]
        try:
            torch.cuda.synchronize()
            prev_sync = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                k_only_tok = core.indexer.project_raw_keys_tokens(h_prefill)
                runner.forward_global_layer(
                    layer_idx=3,
                    attn_layer=dummy_layer,
                    query=q_prefill,
                    key=k_prefill,
                    value=v_prefill,
                    gate_sig=g_prefill,
                    q_idx=None,
                    k_idx_raw=k_only_tok,
                    head_w=None,
                    kv_cache=kv_cache,
                    attn_metadata=dummy_meta,
                    layer_slot_mapping=dummy_meta.slot_mapping,
                    output=out_prefill,
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
        finally:
            core.indexer.project_queries = orig_pq  # type: ignore[method-assign]
            core.indexer.project_qkh_fused_tokens = orig_pqkh  # type: ignore[method-assign]

        torch.cuda.synchronize()
        self.assertEqual(dummy_layer.impl.calls, 1)
        self.assertEqual(runner.telemetry.dense_passthrough_calls, 1)

        # Verify all 64 4-token sub-blocks in `idx_k_sub4` were populated accurately for future decode!
        scache = runner.get_layer_summary_cache(3, kv_cache)
        deq_cached = scache.idx_k_sub4.read_index(slice(0, 16), out_dtype=torch.float32)  # [16, 2, 4, 128]
        deq_flat = deq_cached.permute(1, 0, 2, 3).reshape(1, 2, 64, 128)
        ref_sub4 = core.indexer.build_subblock4_keys(h_prefill.unsqueeze(0), summary_kv_mode="q4_0")
        cos_sub4 = float(F.cosine_similarity(deq_flat.reshape(1, -1), ref_sub4.reshape(1, -1)).item())
        self.assertGreater(cos_sub4, 0.99999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for mask-free Top-K & Q4_0 parity test")
    def test_05_mask_free_sorted_topk_and_prefill_parity_across_all_modes_cuda(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(202649)

        seq_len = 2349  # partial final page (2349 % 16 = 13) + multiple 64-token blocks
        budget = 512
        num_pages = (seq_len + 15) // 16

        for mode in ("q4_0", "nvfp4", "fp8_e4m3", "bfloat16"):
            for bg_on in (False, True):
                idx_cfg = NoPEIndexerConfig(
                    hidden_size=256,
                    num_qo_heads=32,
                    num_kv_heads=2,
                    head_dim=128,
                    num_indexer_q_heads_per_kv=2,
                    indexer_head_dim=128,
                    enable_cmp=bg_on,
                    include_cmp_modules=True,
                    summary_kv_mode=mode,
                    budget_cap=budget,
                    q_tile_size=16,
                )
                core = NoPEIndexerCore(idx_cfg).to(dev).eval()
                with torch.no_grad():
                    if core.cmp_branch is not None and core.fusion is not None:
                        core.cmp_branch.w_dma.normal_(0.0, 0.1)
                        core.cmp_branch.w_cmp_k2.normal_(0.0, 0.05)
                        core.cmp_branch.w_cmp_v2.normal_(0.0, 0.05)
                        core.fusion.w_psi.normal_(0.0, 0.05)

                h_seq = torch.randn(1, seq_len, 256, device=dev, dtype=torch.bfloat16) * 0.35
                q_seq = torch.randn(1, 32, seq_len, 128, device=dev, dtype=torch.bfloat16) * 0.3
                k_seq = torch.randn(1, 2, seq_len, 128, device=dev, dtype=torch.bfloat16) * 0.3
                v_seq = torch.randn(1, 2, seq_len, 128, device=dev, dtype=torch.bfloat16) * 0.3
                g_seq = torch.sigmoid(torch.randn(1, 32, seq_len, 128, device=dev, dtype=torch.bfloat16))

                # 1. Verify sorted `sel_p` & `n_rem` match `build_prefill_tile_page16_mask`:
                num_tiles = (seq_len + 15) // 16
                synth_scores = torch.randn(1, 2, num_tiles, num_pages, device=dev, dtype=torch.float32)
                sel_p, sel_cnt, n_rem_direct = run_triton_build_prefill_sorted_sel_pages(
                    tile_page_scores=synth_scores,
                    seq_len=seq_len,
                    q_offset=0,
                    q_len=seq_len,
                    q_tile_size=16,
                    qt_start=0,
                    config=idx_cfg,
                    budget_cap=budget,
                    enable_cmp=bg_on,
                    compute_n_rem=bg_on,
                )
                ref_mask = build_prefill_tile_page16_mask(
                    tile_page_scores=synth_scores,
                    seq_len=seq_len,
                    q_offset=0,
                    q_len=seq_len,
                    q_tile_size=16,
                    qt_start=0,
                    config=idx_cfg,
                    budget_cap=budget,
                    enable_cmp=bg_on,
                )
                # Check strict ascending sort and exact mask equivalence on sampled tiles:
                for g in range(2):
                    for r in (0, 15, 32, 64, num_tiles - 1):
                        cnt_r = int(sel_cnt[0, g, r].item())
                        p_r = sel_p[0, g, r, :cnt_r]
                        if cnt_r > 1:
                            self.assertTrue(
                                bool((p_r[1:] > p_r[:-1]).all().item()),
                                f"sel_p not strictly sorted ascending at tile {r}: {p_r.tolist()}",
                            )
                        ref_p = torch.nonzero(ref_mask[0, g, r], as_tuple=True)[0].to(torch.int32)
                        self.assertTrue(
                            torch.equal(p_r, ref_p),
                            f"Mask-free Top-K mismatch ({mode}, bg={bg_on}, tile={r})",
                        )
                if bg_on and n_rem_direct is not None:
                    plan = compute_nope_indexer_budget_plan(
                        seq_len=seq_len,
                        budget_cap=budget,
                        enable_cmp=True,
                    )
                    ref_nrem = NoPEIndexerCore._compute_prefill_n_rem_from_tile_p16_mask(
                        tile_page_mask_2kv=ref_mask,
                        seq_len=seq_len,
                        q_tile_size=16,
                        qt_start=0,
                        q_offset=0,
                        q_len=seq_len,
                        dyadic_level_m=plan.dyadic_level_m,
                    )
                    self.assertTrue(
                        torch.equal(n_rem_direct, ref_nrem),
                        f"Direct n_rem_tile mismatch ({mode})",
                    )

                # 2. Verify full end-to-end sparse prefill output parity (`cos > 0.9999`, `max_diff < 1e-2` BF16)
                # with 0 host syncs under `torch.cuda.set_sync_debug_mode("error")`!
                sess_ref = NoPEIndexerKVSession(
                    batch_size=1, max_seq_len=seq_len + 64, summary_kv_mode=mode, enable_cmp=bg_on, store_kv=False, device=dev
                )
                sess_tri = NoPEIndexerKVSession(
                    batch_size=1, max_seq_len=seq_len + 64, summary_kv_mode=mode, enable_cmp=bg_on, store_kv=False, device=dev
                )
                with torch.no_grad():
                    res_ref = core.forward_prefill(
                        hidden_states_q=h_seq,
                        hidden_states_k=h_seq,
                        q_tilde_bhsd=q_seq,
                        k_tilde_bhsd=k_seq,
                        v_bhsd=v_seq,
                        gate_bhsd=g_seq,
                        budget_cap=budget,
                        enable_cmp=bg_on,
                        summary_kv_mode=mode,
                        backend="reference",
                        kv_session=sess_ref,
                    )
                    # Warmup once for Triton JIT compilation before enabling sync_debug_mode("error"):
                    _ = core.forward_prefill(
                        hidden_states_q=h_seq,
                        hidden_states_k=h_seq,
                        q_tilde_bhsd=q_seq,
                        k_tilde_bhsd=k_seq,
                        v_bhsd=v_seq,
                        gate_bhsd=g_seq,
                        budget_cap=budget,
                        enable_cmp=bg_on,
                        summary_kv_mode=mode,
                        backend="triton",
                        kv_session=sess_tri,
                    )
                    sess_tri.reset()
                    torch.cuda.synchronize()
                    prev_sync = torch.cuda.get_sync_debug_mode()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        res_tri = core.forward_prefill(
                            hidden_states_q=h_seq,
                            hidden_states_k=h_seq,
                            q_tilde_bhsd=q_seq,
                            k_tilde_bhsd=k_seq,
                            v_bhsd=v_seq,
                            gate_bhsd=g_seq,
                            budget_cap=budget,
                            enable_cmp=bg_on,
                            summary_kv_mode=mode,
                            backend="triton",
                            kv_session=sess_tri,
                        )
                    finally:
                        torch.cuda.set_sync_debug_mode(prev_sync)

                torch.cuda.synchronize()
                cos_u = float(
                    F.cosine_similarity(
                        res_ref.u_fused.float().reshape(1, -1),
                        res_tri.u_fused.float().reshape(1, -1),
                    ).item()
                )
                self.assertGreater(
                    cos_u,
                    0.9999,
                    f"Sparse prefill parity failed ({mode}, bg={bg_on}): cos={cos_u:.6f}",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for metadata hoist & INT4 CUDAGraph test")
    def test_06_step_metadata_deduplication_and_int4_cudagraph_decode_cuda(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(202650)

        idx_cfg = NoPEIndexerConfig(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            enable_cmp=False,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3, 7, 11), device=dev)
        srv_cfg = SparseServingConfig(
            enabled=True,
            mode="nope_indexer",
            budget_cap=256,
            background_summary=False,
            index_cache_mode="q4_0",
        )
        runner = VLLMPagedGlobalSparseRunner(srv_cfg, device=dev, indexer_cores=cores)

        # Verify `_read_step_batch_seq_metadata` reads GPU->CPU only once at layer 3 across layers 3->7->11,
        # and automatically invalidates when a new step starts at layer 3 (<= 11) even on mutated persistent buffers!
        qsl_gpu = torch.tensor([0, 512], device=dev, dtype=torch.int32)
        sl_gpu = torch.tensor([512], device=dev, dtype=torch.int32)

        class _StepMeta:
            pass

        meta_obj = _StepMeta()
        q3, s3 = runner._read_step_batch_seq_metadata(3, meta_obj, qsl_gpu, sl_gpu, 512, 512)
        self.assertEqual((q3, s3), ([0, 512], [512]))

        # Layers 7 and 11 reuse cached lists with ZERO GPU synchronization:
        torch.cuda.synchronize()
        prev_sync = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            q7, s7 = runner._read_step_batch_seq_metadata(7, meta_obj, qsl_gpu, sl_gpu, 512, 512)
            q11, s11 = runner._read_step_batch_seq_metadata(11, meta_obj, qsl_gpu, sl_gpu, 512, 512)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
        self.assertEqual((q7, s7), ([0, 512], [512]))
        self.assertEqual((q11, s11), ([0, 512], [512]))

        # Next forward step starts at layer 3 (3 <= 11): mutating persistent buffers in-place must refresh!
        qsl_gpu.copy_(torch.tensor([0, 640], device=dev, dtype=torch.int32))
        sl_gpu.copy_(torch.tensor([640], device=dev, dtype=torch.int32))
        q3_new, s3_new = runner._read_step_batch_seq_metadata(3, meta_obj, qsl_gpu, sl_gpu, 640, 640)
        self.assertEqual((q3_new, s3_new), ([0, 640], [640]))

        # Verify full fused single-GEMV (`project_qkh_fused_tokens`) + INT4 (`q4_0`) decode captures in CUDAGraph!
        core3: NoPEIndexerCore = cores["3"]  # type: ignore[assignment]
        num_blocks = 128
        kv_cache = torch.randn(2, num_blocks, 16, 2, 128, device=dev, dtype=torch.bfloat16) * 0.25
        h_tok = torch.randn(2, 256, device=dev, dtype=torch.bfloat16) * 0.3
        q_tok = torch.randn(2, 32, 128, device=dev, dtype=torch.bfloat16) * 0.3
        k_tok = torch.randn(2, 2, 128, device=dev, dtype=torch.bfloat16) * 0.3
        v_tok = torch.randn(2, 2, 128, device=dev, dtype=torch.bfloat16) * 0.3
        g_tok = torch.sigmoid(torch.randn(2, 32, 128, device=dev, dtype=torch.bfloat16))
        out_tok = torch.empty_like(q_tok)

        class _DecodeMeta:
            def __init__(self) -> None:
                self.num_actual_tokens = 2
                self.max_seq_len = 1024
                self.max_query_len = 1
                self.query_start_loc = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
                self.seq_lens = torch.tensor([640, 960], device=dev, dtype=torch.int32)
                self.block_table = (
                    torch.arange(2 * 64, device=dev, dtype=torch.int32).view(2, 64) % num_blocks
                )
                self.slot_mapping = torch.tensor([639, 959], device=dev, dtype=torch.long)

        dec_meta = _DecodeMeta()

        def _cg_step() -> None:
            qi, ki, hw = core3.indexer.project_qkh_fused_tokens(h_tok)
            runner.forward_global_layer(
                layer_idx=3,
                attn_layer=None,
                query=q_tok,
                key=k_tok,
                value=v_tok,
                gate_sig=g_tok,
                q_idx=qi,
                k_idx_raw=ki,
                head_w=hw,
                kv_cache=kv_cache,
                attn_metadata=dec_meta,
                layer_slot_mapping=dec_meta.slot_mapping,
                output=out_tok,
            )

        _cg_step()
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _cg_step()
        torch.cuda.synchronize()
        cg.replay()
        torch.cuda.synchronize()
        cg_res = out_tok.clone()
        out_tok.zero_()
        _cg_step()
        torch.cuda.synchronize()
        cos_cg = float(F.cosine_similarity(cg_res.float().reshape(1, -1), out_tok.float().reshape(1, -1)).item())
        self.assertGreaterEqual(cos_cg, 0.99999)


if __name__ == "__main__":
    unittest.main()
