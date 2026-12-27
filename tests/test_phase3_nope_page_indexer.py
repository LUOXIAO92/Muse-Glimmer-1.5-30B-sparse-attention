"""Exhaustive CPU unit tests for Phase-3 (`H-NSAR v3`) Pure-NoPE `4x4 -> P=16` Indexer,
unit-scale `NVFP4`/`FP8` summary cache, adaptive `cmp` (`on/off`), parallel 13-layer trainer,
`vLLM` bridge, Colab `.ipynb` builders, and end-to-end `BF16 merge -> GGUF v3` exporter.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching any GPU or read-only base model.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file as save_safetensors_file  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from build_colab_phase3_notebooks import (  # noqa: E402
    PHASE3_NOTEBOOK_FILENAMES,
    generate_phase3_notebooks,
)
from muse_sparse.attention import (  # noqa: E402
    DecoupledNoPEPageIndexer,
    HNSARv3Config,
    HNSARv3Core,
    HNSARv3GlobalAttention,
    HNSARv3KVSession,
    adaptive_cmp_cap_for_budget,
    build_13_layer_hnsar_v3_cores,
    build_prefill_tile_page16_mask,
    compute_hnsar_v3_budget_plan,
    expected_indexer_params_per_layer,
    load_hnsar_v3_checkpoint,
    save_hnsar_v3_checkpoint,
)
from muse_sparse.export import (  # noqa: E402
    GGMLType,
    GGUF_MAGIC,
    GGUF_VERSION,
    INDEXER_COMPANION_SHARD_NAME,
    dequantize_ggml_q8_0,
    export_merged_model_to_gguf,
    export_standalone_indexer_gguf,
    merge_bf16_checkpoint,
    quantize_ggml_q8_0,
    read_gguf_v3,
)
from muse_sparse.kv_cache import (  # noqa: E402
    QuantizedSummaryTensor,
    bytes_per_summary_vector,
    dequantize_fp8_e4m3_per_vector,
    dequantize_ggml_q4_0_summary,
    dequantize_nvfp4_unit_scale,
    estimate_indexer_cache_bytes,
    normalize_summary_kv_mode,
    quantize_fp8_e4m3_per_vector,
    quantize_ggml_q4_0_summary,
    quantize_nvfp4_unit_scale,
)
from muse_sparse.replay import (  # noqa: E402
    Phase3NoPEIndexerTrainer,
    Phase3TrainConfig,
    evaluate_phase3_ablation,
)
from muse_sparse.runtime.bf16_lora_model import (  # noqa: E402
    GlobalNoPELoRAConfig,
    MuseGlimmerBF16LoRACausalLM,
    make_tiny_muse_glimmer_text_config,
)
from muse_sparse.runtime.q4_gguf_model import (  # noqa: E402
    BoundedSlidingWindowDynamicCache,
    FrozenGGUFQ4Linear,
    MuseGlimmerGGUFQ4CausalLM,
    attach_phase3_indexer_to_model,
    gguf_q4_tensor_type,
    set_phase3_indexer_runtime_params,
)
from muse_sparse.serving import (  # noqa: E402
    PagedGlobalBlockSummaryCache,
    SparseServingConfig,
    VLLMPagedGlobalSparseRunner,
    run_triton_cudagraph_sparse_decode_v3,
)


@dataclass
class _MockMeta:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class _MockAttnImpl:
    def __init__(self) -> None:
        self.calls: int = 0

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
        del layer, key, value, kv_cache, attn_metadata
        self.calls += 1
        output.copy_(query * 0.25)
        return output


class _MockAttnLayer:
    def __init__(self) -> None:
        self.impl = _MockAttnImpl()


class TestPhase3NoPEPageIndexer(unittest.TestCase):
    """Comprehensive CPU verification of Phase-3 (`H-NSAR v3`) architecture, training, serving, and export."""

    def test_01_exact_single_token_tile_max_vs_avgpool64_hex_uuid_retrieval(self) -> None:
        """Blind Spot 1 Fix: Exact-Q Tile-Max achieves 100% hex-UUID retrieval where AvgPool64(Q) collapses."""
        torch.manual_seed(202630)
        d_model = 128
        d_idx = 64
        seq_len = 512  # 32 P=16 pages, 8 64-token blocks
        needle_page = 11  # tokens [176..191], strictly past for final query block [448..511]
        needle_sub4_tok0 = needle_page * 16 + 4  # sub-block 1 inside needle_page

        indexer = DecoupledNoPEPageIndexer(
            hidden_size=d_model,
            num_kv_heads=2,
            num_q_heads_per_kv=4,
            head_dim=d_idx,
            use_head_proj=True,
        )
        # Configure orthonormal identity-like projection from first d_idx dims so synthetic UUID signature is exact:
        with torch.no_grad():
            indexer.attn_q_proj.weight.zero_()
            indexer.attn_k_proj.weight.zero_()
            for g in range(2):
                indexer.attn_k_proj.weight[g * d_idx : (g + 1) * d_idx, :d_idx] = torch.eye(d_idx)
                for r in range(4):
                    q_row0 = (g * 4 + r) * d_idx
                    indexer.attn_q_proj.weight[q_row0 : q_row0 + d_idx, :d_idx] = torch.eye(d_idx)

        # Build haystack with a strong coherent background distractor direction `u_bg` on distractor pages
        # + boilerplate query tokens pointing toward `u_bg`, and an orthogonal 4-token hex-UUID needle `u_uuid`:
        u_bg = F.normalize(torch.randn(d_idx), dim=0)
        u_uuid_raw = torch.randn(d_idx)
        u_uuid = F.normalize(u_uuid_raw - (u_uuid_raw @ u_bg) * u_bg, dim=0)

        h = torch.zeros((1, seq_len, d_model), dtype=torch.float32)
        # Haystack: 60 boilerplate/distractor tokens + 4-token UUID needle buried in `needle_page`:
        for t in range(seq_len):
            noise = F.normalize(torch.randn(d_idx), dim=0)
            h[0, t, :d_idx] = 0.75 * u_bg + 0.65 * noise

        # Embed exact 4-token hex UUID needle inside needle_page (sub-block 1):
        for i in range(4):
            h[0, needle_sub4_tok0 + i, :d_idx] = u_uuid

        # Final 64-token query block [448..511]: 60 generic boilerplate tokens aligned with `u_bg`
        # + ONLY 4 hex-UUID query tokens aligned with `u_uuid` at [504..507]:
        for t in range(448, 512):
            h[0, t, :d_idx] = 0.90 * u_bg + 0.15 * F.normalize(torch.randn(d_idx), dim=0)
        for t in range(504, 508):
            h[0, t, :d_idx] = u_uuid

        k_sub4 = indexer.build_subblock4_keys(h)  # [1, 2, 128, 64]

        # 1. Naive AvgPool64(Q) baseline: average query hidden states across [448..511] BEFORE dot product!
        q_avg64 = h[:, 448:512, :].mean(dim=1, keepdim=True)
        scores_avg64_p16, _ = indexer.score_decode_pages16(q_avg64, k_sub4, num_pages16=32)
        # Check rank of needle_page among candidate pages [4..23]:
        cand_avg = scores_avg64_p16[0, 0, 4:24]
        avg_top1_page = int(cand_avg.argmax().item()) + 4
        self.assertNotEqual(
            avg_top1_page,
            needle_page,
            "Sanity check failed: AvgPool64(Q) should lose the diluted 4-token UUID needle!",
        )

        # 2. Phase-3 Exact Single-Token `q_t` + Tile-Max Coalescing (`Q_TILE = 16` AND `Q_TILE = 64`):
        for q_tile in (16, 64):
            tile_scores, qt_start = indexer.score_prefill_tiles_p16(
                hidden_states_q=h,
                k_sub4_bgud=k_sub4,
                seq_len=seq_len,
                q_offset=0,
                q_tile_size=q_tile,
            )
            self.assertEqual(qt_start, 0)
            # Tile containing tokens [504..507] is the last tile:
            last_tile_cand = tile_scores[0, :, -1, 4:24]  # [2, 20]
            top1_per_kv = (last_tile_cand.argmax(dim=-1) + 4).tolist()
            self.assertEqual(
                top1_per_kv,
                [needle_page, needle_page],
                f"Tile-Max Exact-Q (Q_TILE={q_tile}) failed to rank hex-UUID needle #1!",
            )

            # Strict causal safety check: for tile r covering [r*Q_TILE .. (r+1)*Q_TILE - 1],
            # no page p with (p + 1) * 16 > last_token_in_tile may have a finite score!
            for r in range(tile_scores.shape[2]):
                last_t = min(seq_len - 1, (r + 1) * q_tile - 1)
                for p in range(32):
                    if (p + 1) * 16 > last_t:
                        self.assertFalse(
                            bool(torch.isfinite(tile_scores[0, :, r, p]).any().item()),
                            f"Causal leak at tile r={r} (last_t={last_t}) page p={p}!",
                        )

    def test_02_decoupled_nope_indexer_geometry_lora_composability_and_checkpoint_io(self) -> None:
        """Blind Spots 2 & 3: Pure-NoPE 6,656-dim GGUF-clean layout, unit RMSNorm, LoRA composability, safetensors I/O."""
        # Full Muse-Glimmer-1.5-30B parameter count math (without allocating 111M floats unnecessarily):
        p_with_hp = expected_indexer_params_per_layer(
            hidden_size=6656,
            num_kv_heads=2,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            use_head_proj=True,
        )
        p_no_hp = expected_indexer_params_per_layer(
            hidden_size=6656,
            num_kv_heads=2,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            use_head_proj=False,
        )
        self.assertEqual(p_with_hp, 8_573_184)
        self.assertEqual(p_no_hp, 8_519_936)

        # Tiny model composability: 100% frozen base + optional GlobalNoPELoRA + HNSARv3GlobalAttention:
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=8,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
        )
        model = MuseGlimmerBF16LoRACausalLM.from_config(
            tiny_cfg,
            device="cpu",
            dtype=torch.bfloat16,
            lora_config=GlobalNoPELoRAConfig(rank=4, alpha=8.0, target_projections=("q_proj", "k_proj")),
        )
        model.set_lora_enabled(True)
        model.lora_manager.set_trainable(False)

        v3_cfg = HNSARv3Config(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=32,
            q_tile_size=16,
            budget_cap=64,
            enable_cmp=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        cores = build_13_layer_hnsar_v3_cores(
            config=v3_cfg, layer_indices=model.global_nope_layers, device="cpu"
        )
        # Verify post-k_norm 4-token linear-mean keys have unit coordinate RMS (~1.0):
        h_test = torch.randn((1, 64, 128), dtype=torch.float32) * 5.0
        k_sub4 = cores["3"].indexer.build_subblock4_keys(h_test)
        rms = k_sub4.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-3))

        # Verify HNSARv3GlobalAttention enforces Pure-NoPE (rejects position_embeddings != None):
        v3_attn = HNSARv3GlobalAttention(
            base_attn=model.text_model.layers[3].self_attn,
            layer_idx=3,
            config=v3_cfg,
            core=cores["3"],
            freeze_base_attn=True,
        )
        with self.assertRaises(ValueError):
            _ = v3_attn(
                h_test.to(torch.bfloat16),
                position_embeddings=(torch.ones(1, 64, 32), torch.ones(1, 64, 32)),
            )
        y_out, res = v3_attn(
            h_test.to(torch.bfloat16), position_embeddings=None, return_hnsar_result=True
        )
        self.assertEqual(tuple(y_out.shape), (1, 64, 128))
        self.assertTrue(bool(torch.isfinite(y_out).all().item()))
        assert res is not None

        # Roundtrip safetensors save/load (full with cmp AND pure indexer without cmp):
        with tempfile.TemporaryDirectory() as tmpdir:
            p_full = Path(tmpdir) / "v3_full.safetensors"
            p_pure = Path(tmpdir) / "v3_pure.safetensors"
            m_full = save_hnsar_v3_checkpoint(cores, p_full, include_cmp=True)
            m_pure = save_hnsar_v3_checkpoint(cores, p_pure, include_cmp=False)
            self.assertTrue(m_full["has_cmp_weights"])
            self.assertFalse(m_pure["has_cmp_weights"])
            self.assertLess(m_pure["size_bytes"], m_full["size_bytes"])

            reloaded_full, _ = load_hnsar_v3_checkpoint(p_full, device="cpu")
            reloaded_pure, _ = load_hnsar_v3_checkpoint(p_pure, device="cpu")
            self.assertIsNotNone(reloaded_full["3"].cmp_branch)
            self.assertIsNone(reloaded_pure["3"].cmp_branch)
            with self.assertRaises(ValueError):
                _ = load_hnsar_v3_checkpoint(
                    p_pure, config_overrides={"enable_cmp": True}, device="cpu"
                )
            cos_q = float(
                F.cosine_similarity(
                    cores["3"].indexer.attn_q_proj.weight.reshape(1, -1),
                    reloaded_pure["3"].indexer.attn_q_proj.weight.reshape(1, -1),
                ).item()
            )
            self.assertGreater(cos_q, 0.9999)

    def test_03_unit_scale_nvfp4_and_fp8_summary_cache_footprint_and_recall_parity(self) -> None:
        """Unit-scale NVFP4 (`72 B/vec`, `3.556x` smaller) & FP8_E4M3 summary cache accuracy & recall > 0.99."""
        self.assertEqual(bytes_per_summary_vector("bfloat16", 128), 256)
        self.assertEqual(bytes_per_summary_vector("fp8_e4m3", 128), 132)
        self.assertEqual(bytes_per_summary_vector("nvfp4", 128), 72)

        est_1m_bf16 = estimate_indexer_cache_bytes(1_048_576, mode="bfloat16")
        est_1m_nvfp4 = estimate_indexer_cache_bytes(1_048_576, mode="nvfp4")
        est_128k_bf16 = estimate_indexer_cache_bytes(131_072, mode="bfloat16")
        est_128k_nvfp4 = estimate_indexer_cache_bytes(131_072, mode="nvfp4")
        self.assertAlmostEqual(est_1m_bf16["total_gib"], 1.625, places=6)
        self.assertAlmostEqual(est_1m_nvfp4["total_gib"], 0.457031, places=5)
        self.assertAlmostEqual(est_128k_bf16["total_mib"], 208.0, places=3)
        self.assertAlmostEqual(est_128k_nvfp4["total_mib"], 58.5, places=3)
        self.assertAlmostEqual(est_1m_nvfp4["compression_vs_bf16"], 256.0 / 72.0, places=3)

        # Verify unit-RMS post-RMSNorm 128-dim vectors round-trip with cos > 0.99 (NVFP4) & > 0.999 (FP8):
        torch.manual_seed(202631)
        x = torch.randn((1, 2, 256, 128), dtype=torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)  # exact unit coordinate RMS

        p_u8, s_fp8 = quantize_nvfp4_unit_scale(x, use_flashinfer=False)
        self.assertEqual(tuple(p_u8.shape), (1, 2, 256, 64))
        self.assertEqual(tuple(s_fp8.shape), (1, 2, 256, 8))
        x_nvfp4 = dequantize_nvfp4_unit_scale(p_u8, s_fp8, out_dtype=torch.float32, use_flashinfer=False)
        cos_nvfp4 = float(
            F.cosine_similarity(x.reshape(-1, 128), x_nvfp4.reshape(-1, 128), dim=-1).mean().item()
        )
        self.assertGreater(cos_nvfp4, 0.99)

        q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(x)
        x_fp8 = dequantize_fp8_e4m3_per_vector(q_fp8, s_f32, out_dtype=torch.float32)
        cos_fp8 = float(
            F.cosine_similarity(x.reshape(-1, 128), x_fp8.reshape(-1, 128), dim=-1).mean().item()
        )
        self.assertGreater(cos_fp8, 0.999)

        # Verify top-k P=16 page recall parity > 0.99 on structured sparse retrieval peaks:
        n_pages = 128
        n_sub4 = n_pages * 4
        q_idx = F.normalize(torch.randn((1, 2, 4, 16, 128)), dim=-1) * math.sqrt(128.0)
        k_sub4 = F.normalize(torch.randn((1, 2, n_sub4, 128)), dim=-1) * math.sqrt(128.0)
        # Plant 16 crisp sparse matching sub-blocks per query token across distinct pages:
        for t in range(16):
            for g in range(2):
                for j in range(8):
                    pg = (t * 7 + j * 13 + g * 5) % n_pages
                    k_sub4[0, g, pg * 4 + (j % 4)] = q_idx[0, g, j % 4, t]

        indexer = DecoupledNoPEPageIndexer(
            hidden_size=128, num_kv_heads=2, num_q_heads_per_kv=4, head_dim=128
        )
        s_bf16 = indexer.aggregate_subblocks4_to_pages16(
            indexer.score_subblocks4(q_idx, k_sub4.to(torch.bfloat16).float())
        )
        k_sub4_nvfp4 = dequantize_nvfp4_unit_scale(
            *quantize_nvfp4_unit_scale(k_sub4, use_flashinfer=False),
            out_dtype=torch.float32,
            use_flashinfer=False,
        )
        s_nvfp4 = indexer.aggregate_subblocks4_to_pages16(
            indexer.score_subblocks4(q_idx, k_sub4_nvfp4)
        )
        top_bf16 = torch.topk(s_bf16, k=8, dim=-1).indices
        top_nvfp4 = torch.topk(s_nvfp4, k=8, dim=-1).indices
        recall_nvfp4 = float(
            (top_nvfp4.unsqueeze(-1) == top_bf16.unsqueeze(-2)).any(dim=-2).float().mean().item()
        )
        self.assertGreater(recall_nvfp4, 0.99)

        # Verify QuantizedSummaryTensor exact compression ratio:
        buf_bf16 = QuantizedSummaryTensor((1, 2, 256, 128), mode="bfloat16", device="cpu")
        buf_nvfp4 = QuantizedSummaryTensor((1, 2, 256, 128), mode="nvfp4", device="cpu")
        buf_nvfp4.write_index(slice(None), x)
        rt_x = buf_nvfp4.read_index(slice(None), out_dtype=torch.float32)
        self.assertTrue(torch.allclose(rt_x, x_nvfp4, atol=1e-6))
        self.assertAlmostEqual(
            buf_bf16.nbytes / float(buf_nvfp4.nbytes), 256.0 / 72.0, places=5
        )

    def test_04_adaptive_low_budget_cmp_caps_and_cmp_on_off_invariants(self) -> None:
        """Blind Spot 4 Fix: Adaptive cmp caps (`<=64 @ <=1k`, `<=128 @ 2k`, `<=512 @ 4k`, `<=1024 @ >=8k`) & cmp=on/off."""
        for seq_len in (512, 2048, 8192, 32768, 131_072, 1_048_576):
            for b_cap in (512, 1024, 2048, 4096, 8192, 16384):
                plan_on = compute_hnsar_v3_budget_plan(
                    seq_len=seq_len, budget_cap=b_cap, enable_cmp=True
                )
                plan_off = compute_hnsar_v3_budget_plan(
                    seq_len=seq_len, budget_cap=b_cap, enable_cmp=False
                )
                self.assertLessEqual(plan_on.max_total_active_tokens, plan_on.effective_budget)
                self.assertLessEqual(plan_off.max_total_active_tokens, plan_off.effective_budget)

                if not plan_off.is_dense_passthrough:
                    self.assertEqual(plan_off.cmp_total_blocks, 0)
                    self.assertEqual(plan_off.cmp_cap_limit, 0)
                    # 100% of (B_eff - anchor) goes to slc P=16 pages when cmp=OFF:
                    self.assertEqual(
                        plan_off.slc_dyn_pages16,
                        (plan_off.effective_budget - plan_off.anchor_tokens) // 16,
                    )
                if not plan_on.is_dense_passthrough:
                    if b_cap <= 1024:
                        self.assertLessEqual(plan_on.cmp_total_blocks, 64)
                    elif b_cap <= 2048:
                        self.assertLessEqual(plan_on.cmp_total_blocks, 128)
                    elif b_cap <= 4096:
                        self.assertLessEqual(plan_on.cmp_total_blocks, 512)
                    else:
                        self.assertLessEqual(plan_on.cmp_total_blocks, 1024)
                    # cmp=OFF strictly yields >= slc pages than cmp=ON at identical budget:
                    self.assertGreaterEqual(plan_off.slc_dyn_pages16, plan_on.slc_dyn_pages16)

        # Verify exact same-checkpoint cmp=ON vs cmp=OFF forward execution & zero double-counting:
        torch.manual_seed(202632)
        cfg = HNSARv3Config(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=32,
            q_tile_size=16,
            budget_cap=256,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        core = HNSARv3Core(config=cfg, layer_idx=3)
        h = torch.randn((1, 512, 128), dtype=torch.bfloat16)
        q = F.normalize(torch.randn((1, 8, 512, 32)), dim=-1).to(torch.bfloat16) * 3.87
        k = F.normalize(torch.randn((1, 2, 512, 32)), dim=-1).to(torch.bfloat16)
        v = torch.randn((1, 2, 512, 32), dtype=torch.bfloat16) * 0.5
        g = torch.sigmoid(torch.randn((1, 8, 512, 32), dtype=torch.bfloat16))

        res_off = core.forward_prefill(h, h, q, k, v, g, budget_cap=256, enable_cmp=False)
        self.assertTrue(torch.equal(res_off.u_fused, res_off.u_slc))
        self.assertEqual(int(res_off.cmp_active_blocks_per_kv.max().item()), 0)
        self.assertEqual(float(res_off.lambda_cmp.abs().max().item()), 0.0)
        self.assertEqual(float((res_off.lambda_slc - 1.0).abs().max().item()), 0.0)
        self.assertLessEqual(int(res_off.total_active_tokens_per_kv.max().item()), 256)

        res_on = core.forward_prefill(h, h, q, k, v, g, budget_cap=256, enable_cmp=True)
        self.assertTrue(bool(torch.isfinite(res_on.u_fused).all().item()))
        self.assertGreater(int(res_on.cmp_active_blocks_per_kv.max().item()), 0)
        self.assertLessEqual(int(res_on.total_active_tokens_per_kv.max().item()), 256)
        self.assertGreater(float(res_on.lambda_cmp.max().item()), 0.0)

        # Verify session-based paged decode parity with both cmp=OFF and cmp=ON under NVFP4 summaries:
        sess_on = HNSARv3KVSession(
            batch_size=1,
            max_seq_len=640,
            summary_kv_mode="nvfp4",
            enable_cmp=True,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            indexer_head_dim=32,
            device="cpu",
        )
        sess_on.append(h[:, :512], k[:, :, :512], v[:, :, :512], core)
        dec_on = core.forward_decode_paged(
            h[:, 511:512], q[:, :, 511, :], g[:, :, 511, :], sess_on, budget_cap=256, enable_cmp=True
        )
        dec_off = core.forward_decode_paged(
            h[:, 511:512], q[:, :, 511, :], g[:, :, 511, :], sess_on, budget_cap=256, enable_cmp=False
        )
        self.assertTrue(bool(torch.isfinite(dec_on.u_fused).all().item()))
        self.assertTrue(torch.equal(dec_off.u_fused, dec_off.u_slc))
        self.assertLessEqual(int(dec_on.total_active_tokens_per_kv.max().item()), 256)
        self.assertLessEqual(int(dec_off.total_active_tokens_per_kv.max().item()), 256)

    def test_05_parallel_stage1_and_stage2_cpu_trainer_convergence(self) -> None:
        """2-4 step CPU parallel Stage-1 Indexer KL + Stage-2 cmp trainer convergence & strict base freeze."""
        torch.manual_seed(202633)
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=8,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
        )
        model = MuseGlimmerBF16LoRACausalLM.from_config(
            tiny_cfg, device="cpu", dtype=torch.bfloat16, seed=202633
        )
        v3_cfg = HNSARv3Config(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=32,
            q_tile_size=16,
            budget_cap=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        cores = build_13_layer_hnsar_v3_cores(
            config=v3_cfg, layer_indices=model.global_nope_layers, device="cpu"
        )
        samples = [
            {
                "input_ids": torch.randint(4, 250, (192,), dtype=torch.long),
                "loss_mask": torch.ones((192,), dtype=torch.uint8),
            }
            for _ in range(2)
        ]

        tcfg = Phase3TrainConfig(
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=32,
            q_tile_size=16,
            summary_kv_mode="nvfp4",
            stage1_steps=4,
            stage1_lr=3.0e-3,
            stage1_grad_accum=1,
            stage1_query_samples=48,
            stage1_qat_summary_ste=True,
            stage2_steps=3,
            stage2_lr=3.0e-3,
            stage2_grad_accum=1,
            stage2_budgets=(128,),
            max_seq_len=192,
            save_every=4,
        )
        trainer = Phase3NoPEIndexerTrainer(model, cores, config=tcfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            s1_res = trainer.train_stage1(samples, output_dir=tmpdir)
            self.assertLess(
                s1_res["final_loss"],
                s1_res["initial_loss"],
                f"Stage-1 parallel indexer loss failed to decrease: {s1_res}",
            )
            self.assertTrue((Path(tmpdir) / "hnsar_v3_stage1_indexer_bf16.safetensors").is_file())
            # Base weights must remain 100% frozen with zero gradients:
            model.assert_base_weights_frozen()
            for p in model.parameters():
                self.assertIsNone(p.grad)

            s2_res = trainer.train_stage2_cmp(samples, output_dir=tmpdir)
            self.assertLessEqual(s2_res["final_loss"], s2_res["initial_loss"])
            self.assertTrue((Path(tmpdir) / "hnsar_v3_stage2_full_bf16.safetensors").is_file())
            self.assertTrue((Path(tmpdir) / "hnsar_v3_indexer_only_bf16.safetensors").is_file())

            # Same-checkpoint ablation matrix (`cmp=on/off` x `bfloat16/fp8_e4m3/nvfp4`):
            ab = evaluate_phase3_ablation(
                model=model,
                cores=cores,
                input_ids_list=[samples[0]["input_ids"]],
                budgets=(128,),
                cmp_modes=(False, True),
                summary_kv_modes=("bfloat16", "fp8_e4m3", "nvfp4"),
            )
            self.assertEqual(len(ab), 6)
            for k_ab, v_ab in ab.items():
                self.assertGreater(v_ab["128"]["mean_cos_sim"], 0.5, f"Low cos on {k_ab}")

    def test_06_vllm_hnsar_v3_bridge_scrambled_paged_kv_and_static_decode(self) -> None:
        """vLLM `MUSE_SPARSE_MODE=hnsar_v3` + `ENABLE_CMP=0|1` + `SUMMARY_KV_MODE=nvfp4` bridge parity."""
        # 1. Config parsing preserves Landmark-1 (`hnsar`, `hnsar_lora`) and adds `hnsar_v3` / `phase3`:
        cfg_v3 = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_ENABLE": "1",
                "MUSE_SPARSE_MODE": "phase3",
                "MUSE_SPARSE_BUDGET": "4096",
                "MUSE_SPARSE_ENABLE_CMP": "0",
                "MUSE_SPARSE_SUMMARY_KV_MODE": "nvfp4",
                "MUSE_SPARSE_Q_TILE_SIZE": "64",
            }
        )
        self.assertEqual(cfg_v3.mode, "hnsar_v3")
        self.assertFalse(cfg_v3.enable_cmp)
        self.assertEqual(cfg_v3.summary_kv_mode, "nvfp4")
        self.assertEqual(cfg_v3.q_tile_size, 64)

        cfg_l1 = SparseServingConfig.from_env(
            {"MUSE_SPARSE_ENABLE": "1", "MUSE_SPARSE_MODE": "hnsar_lora", "MUSE_SPARSE_BUDGET": "8192"}
        )
        self.assertEqual(cfg_l1.mode, "hnsar")
        self.assertIsNotNone(cfg_l1.lora_path)

        # 2. Scrambled physical block_table prefill + decode parity against HNSARv3Core reference:
        torch.manual_seed(202634)
        v3_core_cfg = HNSARv3Config(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=4,
            indexer_head_dim=128,
            q_tile_size=16,
            budget_cap=256,
            enable_cmp=False,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        cores = build_13_layer_hnsar_v3_cores(config=v3_core_cfg, layer_indices=(3,), device="cpu")
        core = cores["3"]

        for cmp_flag in (False, True):
            serv_cfg = SparseServingConfig(
                enabled=True,
                mode="hnsar_v3",
                budget_label="256",
                budget_cap=256,
                enable_cmp=cmp_flag,
                summary_kv_mode="nvfp4",
                q_tile_size=16,
            )
            runner = VLLMPagedGlobalSparseRunner(
                serv_cfg, device="cpu", hnsar_v3_cores=cores
            )
            mock_layer = _MockAttnLayer()

            seq_len = 533  # includes partial trailing page (533 % 16 = 5)
            num_pages = (seq_len + 15) // 16  # 34 pages
            num_blocks = 48
            perm = torch.randperm(num_blocks)[:num_pages].to(torch.int32)
            slot_mapping = torch.tensor(
                [int(perm[t // 16].item()) * 16 + (t % 16) for t in range(seq_len)],
                dtype=torch.long,
            )

            h = torch.randn((1, seq_len, 256), dtype=torch.bfloat16)
            k = F.normalize(torch.randn((1, 2, seq_len, 128)), dim=-1).to(torch.bfloat16)
            v = (torch.randn((1, 2, seq_len, 128)) * 0.5).to(torch.bfloat16)
            q = (F.normalize(torch.randn((1, 32, seq_len, 128)), dim=-1) * 3.87).to(torch.bfloat16)
            g = torch.sigmoid(torch.randn((1, 32, seq_len, 128), dtype=torch.bfloat16))

            # Scatter KV into scrambled vLLM V1 `[num_blocks, 2, 16, 256]` cache:
            kv_cache = torch.zeros((num_blocks, 2, 16, 256), dtype=torch.bfloat16)
            for t in range(seq_len):
                pb = int(perm[t // 16].item())
                sl = t % 16
                kv_cache[pb, :, sl, :128] = k[0, :, t, :]
                kv_cache[pb, :, sl, 128:] = v[0, :, t, :]

            meta_pf = _MockMeta(
                num_actual_tokens=seq_len,
                max_query_len=seq_len,
                query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32),
                max_seq_len=seq_len,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                block_table=perm.unsqueeze(0),
                slot_mapping=slot_mapping,
            )
            out_vllm = torch.zeros((seq_len, 32, 128), dtype=torch.bfloat16)
            runner.forward_global_layer(
                layer_idx=3,
                attn_layer=mock_layer,
                query=q[0].transpose(0, 1).contiguous(),
                key=k[0].transpose(0, 1).contiguous(),
                value=v[0].transpose(0, 1).contiguous(),
                gate_sig=g[0].transpose(0, 1).contiguous(),
                kv_cache=kv_cache,
                attn_metadata=meta_pf,
                layer_slot_mapping=slot_mapping,
                output=out_vllm,
                hidden_states=h[0],
            )
            self.assertEqual(runner.telemetry.sparse_prefill_calls, 1)

            ref_res = core.forward_prefill(
                h, h, q, k, v, g, budget_cap=256, enable_cmp=cmp_flag, summary_kv_mode="nvfp4"
            )
            ref_thd = ref_res.u_fused[0].transpose(0, 1)
            cos_pf = float(
                F.cosine_similarity(
                    out_vllm.float().reshape(1, -1), ref_thd.float().reshape(1, -1)
                ).item()
            )
            self.assertGreater(
                cos_pf, 0.9999, f"vLLM hnsar_v3 prefill parity failed (cmp={cmp_flag}): cos={cos_pf}"
            )

            # Verify single-token decode step on the populated scrambled cache:
            meta_dec = _MockMeta(
                num_actual_tokens=1,
                max_query_len=1,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                max_seq_len=seq_len,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                block_table=perm.unsqueeze(0),
                slot_mapping=slot_mapping[-1:],
            )
            out_dec = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
            runner.forward_global_layer(
                layer_idx=3,
                attn_layer=mock_layer,
                query=q[0, :, -1:, :].transpose(0, 1).contiguous(),
                key=k[0, :, -1:, :].transpose(0, 1).contiguous(),
                value=v[0, :, -1:, :].transpose(0, 1).contiguous(),
                gate_sig=g[0, :, -1:, :].transpose(0, 1).contiguous(),
                kv_cache=kv_cache,
                attn_metadata=meta_dec,
                layer_slot_mapping=slot_mapping[-1:],
                output=out_dec,
                hidden_states=h[0, -1:, :],
            )
            self.assertTrue(bool(torch.isfinite(out_dec).all().item()))
            self.assertEqual(runner.telemetry.sparse_decode_calls, 1)

            # Verify static-shape zero-host-sync decode bridge (`run_triton_cudagraph_sparse_decode_v3`) when cmp=OFF:
            if not cmp_flag:
                sc = runner.get_layer_summary_cache(3, kv_cache)
                assert sc.idx_k_sub4 is not None and sc.idx_partial_sum is not None
                k_pages, v_pages = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_cache)
                q_idx_5d, hw_4d = core.indexer.project_queries(h[:, -1:, :])
                k_raw_4d = core.indexer.project_raw_keys(h[:, -1:, :])
                out_cg = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
                run_triton_cudagraph_sparse_decode_v3(
                    query=q[0, :, -1:, :].transpose(0, 1).contiguous(),
                    gate_sig=g[0, :, -1:, :].transpose(0, 1).contiguous(),
                    q_idx=q_idx_5d[0].permute(2, 0, 1, 3).contiguous(),
                    k_idx_raw=k_raw_4d[0].permute(1, 0, 2).contiguous(),
                    head_w=hw_4d[0].permute(2, 0, 1).contiguous() if hw_4d is not None else None,
                    k_pages=k_pages,
                    v_pages=v_pages,
                    seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                    block_table=perm.unsqueeze(0),
                    slot_mapping=None,
                    output=out_cg,
                    idx_partial_sum=sc.idx_partial_sum,
                    idx_k_sub4=sc.idx_k_sub4,
                    k_norm_weight=core.indexer.k_norm.weight,
                    budget_cap=256,
                    budget_ratio=None,
                    frac_min_budget=256,
                    frac_hard_cap=16384,
                    enable_cmp=False,
                )
                cos_cg = float(
                    F.cosine_similarity(
                        out_cg.float().reshape(1, -1), out_dec.float().reshape(1, -1)
                    ).item()
                )
                self.assertGreater(cos_cg, 0.9999)

    def test_07_end_to_end_bf16_lora_merge_and_gguf_v3_binary_roundtrip(self) -> None:
        """One-click `merge-bf16` (read-only base!) -> `export-gguf` (`BF16`/`Q8_0` + high-prec indexer) -> `read_gguf_v3`."""
        torch.manual_seed(202635)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_dir = root / "base_bf16_ro"
            base_dir.mkdir()

            # Build synthetic 2-shard BF16 HF checkpoint (shard 1: LM layers 0..3; shard 2: untouched vision tower!):
            hidden_size = 64
            inter_size = 128
            vocab_size = 128
            head_dim = 32
            n_q = 4
            n_kv = 2

            lm_tensors: dict[str, torch.Tensor] = {
                "model.language_model.embed_tokens.weight": torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16),
                "model.language_model.norm.weight": torch.ones((hidden_size,), dtype=torch.bfloat16),
                "lm_head.weight": torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16),
            }
            for bid in range(4):
                p = f"model.language_model.layers.{bid}"
                lm_tensors[f"{p}.input_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
                lm_tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
                lm_tensors[f"{p}.pre_feedforward_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
                lm_tensors[f"{p}.post_feedforward_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
                lm_tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn((n_q * head_dim, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn((n_kv * head_dim, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn((n_kv * head_dim, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn((hidden_size, n_q * head_dim), dtype=torch.bfloat16)
                lm_tensors[f"{p}.self_attn.gate_proj.weight"] = torch.randn((n_q * head_dim, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn((inter_size, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.mlp.up_proj.weight"] = torch.randn((inter_size, hidden_size), dtype=torch.bfloat16)
                lm_tensors[f"{p}.mlp.down_proj.weight"] = torch.randn((hidden_size, inter_size), dtype=torch.bfloat16)

            vision_tensors = {
                "model.vision_tower.ln_pre.weight": torch.ones((32,), dtype=torch.bfloat16),
            }
            s1_name = "model-00001-of-00002.safetensors"
            s2_name = "model-00002-of-00002.safetensors"
            save_safetensors_file(lm_tensors, str(base_dir / s1_name))
            save_safetensors_file(vision_tensors, str(base_dir / s2_name))

            wmap = {k: s1_name for k in lm_tensors}
            wmap.update({k: s2_name for k in vision_tensors})
            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 1000}, "weight_map": wmap}, indent=2),
                encoding="utf-8",
            )
            base_cfg = {
                "model_type": "muse_glimmer",
                "text_config": {
                    "hidden_size": hidden_size,
                    "intermediate_size": inter_size,
                    "num_hidden_layers": 4,
                    "num_attention_heads": n_q,
                    "num_key_value_heads": n_kv,
                    "head_dim": head_dim,
                    "vocab_size": vocab_size,
                    "sliding_window": 2048,
                    "max_position_embeddings": 1048576,
                    "rms_norm_eps": 1e-5,
                    "final_logit_softcapping": 20.0,
                    "output_multiplier": 0.19611613513818404,
                    "qk_scale_factor": 3.87,
                    "rope_parameters": {"rope_theta": 500000.0},
                },
            }
            (base_dir / "config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text('{"model_max_length": 1048576}\n', encoding="utf-8")

            # Snapshot base file hashes to prove strictly read-only behavior:
            base_hashes_before = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(base_dir.iterdir())
                if p.is_file()
            }

            # Synthetic Global-NoPE LoRA on layer 3 (q_proj + k_proj):
            lora_path = root / "lora.safetensors"
            r_lora = 4
            alpha_lora = 8.0
            q_a = torch.randn((r_lora, hidden_size), dtype=torch.bfloat16) * 0.1
            q_b = torch.randn((n_q * head_dim, r_lora), dtype=torch.bfloat16) * 0.1
            k_a = torch.randn((r_lora, hidden_size), dtype=torch.bfloat16) * 0.1
            k_b = torch.randn((n_kv * head_dim, r_lora), dtype=torch.bfloat16) * 0.1
            save_safetensors_file(
                {
                    "layers.3.self_attn.q_proj.lora_A": q_a,
                    "layers.3.self_attn.q_proj.lora_B": q_b,
                    "layers.3.self_attn.k_proj.lora_A": k_a,
                    "layers.3.self_attn.k_proj.lora_B": k_b,
                },
                str(lora_path),
                metadata={
                    "rank": str(r_lora),
                    "alpha": str(alpha_lora),
                    "scaling": str(alpha_lora / r_lora),
                    "target_projections": json.dumps(["q_proj", "k_proj"]),
                },
            )

            # Synthetic Phase-3 Pure-NoPE 4x4->P=16 Indexer on layer 3:
            idx_cfg = HNSARv3Config(
                hidden_size=hidden_size,
                num_qo_heads=n_q,
                num_kv_heads=n_kv,
                head_dim=head_dim,
                num_indexer_q_heads_per_kv=4,
                indexer_head_dim=32,
                q_tile_size=16,
                use_head_proj=True,
                enable_cmp=False,
                include_cmp_modules=False,
                summary_kv_mode="nvfp4",
            )
            v3_cores = build_13_layer_hnsar_v3_cores(config=idx_cfg, layer_indices=(3,), device="cpu")
            with torch.no_grad():
                v3_cores["3"].indexer.q_norm.weight.fill_(0.25)
                v3_cores["3"].indexer.k_norm.weight.fill_(-0.15)
                assert v3_cores["3"].indexer.head_proj is not None
                v3_cores["3"].indexer.head_proj.weight.normal_(0.0, 0.05)
            idx_path = root / "phase3_indexer.safetensors"
            save_hnsar_v3_checkpoint(v3_cores, idx_path, include_cmp=False)

            # 1. Execute `merge-bf16` mode:
            merged_dir = root / "merged_bf16"
            merge_manifest = merge_bf16_checkpoint(
                base_model_dir=base_dir,
                output_dir=merged_dir,
                lora_path=lora_path,
                indexer_path=idx_path,
                include_cmp=False,
                copy_all_shards=False,
            )
            self.assertEqual(merge_manifest["fused_lora_tensors"], 2)
            self.assertGreater(merge_manifest["max_abs_lora_delta"], 0.0)
            self.assertTrue((merged_dir / INDEXER_COMPANION_SHARD_NAME).is_file())
            self.assertTrue((merged_dir / "tokenizer_config.json").is_file())

            # Base directory MUST be 100% untouched:
            base_hashes_after = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(base_dir.iterdir())
                if p.is_file()
            }
            self.assertEqual(base_hashes_before, base_hashes_after)

            # Untouched vision shard must be zero-copy hardlinked (same inode!):
            self.assertEqual(
                (base_dir / s2_name).stat().st_ino,
                (merged_dir / s2_name).stat().st_ino,
            )

            # Verify exact FP32 algebraic fusion rounded to BF16 on fused q_proj:
            expected_q = (
                lm_tensors["model.language_model.layers.3.self_attn.q_proj.weight"].float()
                + (alpha_lora / r_lora) * (q_b.float() @ q_a.float())
            ).to(torch.bfloat16)
            with safe_open(str(merged_dir / s1_name), framework="pt", device="cpu") as sf:
                actual_q = sf.get_tensor("model.language_model.layers.3.self_attn.q_proj.weight")
            self.assertTrue(torch.equal(actual_q, expected_q))

            # Verify config.json["sparse_indexer_config"] and model.safetensors.index.json:
            merged_cfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
            self.assertIn("sparse_indexer_config", merged_cfg)
            self.assertFalse(merged_cfg["sparse_indexer_config"]["use_rope"])
            self.assertEqual(merged_cfg["sparse_indexer_config"]["global_nope_layers"], [3])
            merged_idx = json.loads(
                (merged_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                merged_idx["weight_map"]["model.language_model.layers.3.self_attn.indexer.attn_q_proj.weight"],
                INDEXER_COMPANION_SHARD_NAME,
            )

            # 2. Test GGML Q8_0 roundtrip fidelity directly:
            x_q8 = torch.randn((64, 64), dtype=torch.float32)
            raw_q8 = quantize_ggml_q8_0(x_q8)
            self.assertEqual(len(raw_q8), (64 * 64 // 32) * 34)
            x_q8_dec = dequantize_ggml_q8_0(raw_q8, (64, 64))
            cos_q8 = float(
                F.cosine_similarity(x_q8.reshape(1, -1), x_q8_dec.reshape(1, -1)).item()
            )
            self.assertGreater(cos_q8, 0.9999)

            # 3. Export Full Merged GGUF v3 (both BF16 and Q8_0 base with high-precision F16 indexer!):
            for out_t, idx_t in (("bf16", "f16"), ("q8_0", "q8_0")):
                gguf_path = root / f"merged_{out_t}_{idx_t}.gguf"
                g_stats = export_merged_model_to_gguf(
                    merged_model_dir=merged_dir,
                    output_gguf_path=gguf_path,
                    arch="muse_glimmer",
                    out_type=out_t,
                    indexer_type=idx_t,
                    default_top_k=4096,
                )
                self.assertEqual(g_stats["gguf_version"], GGUF_VERSION)
                self.assertEqual(g_stats["num_indexer_tensors"], 5)

                parsed = read_gguf_v3(gguf_path, load_tensors=True)
                self.assertEqual(parsed.version, 3)
                self.assertEqual(parsed.metadata["general.architecture"], "muse_glimmer")
                self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.head_count"], 8)
                self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.head_count_kv"], 2)
                self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.key_length"], 32)
                self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.top_k"], 4096)
                self.assertFalse(parsed.metadata["muse_glimmer.attention.indexer.use_rope"])

                # Verify standard llama.cpp indexer tensor slots & precision preservation:
                for slot in (
                    "blk.3.indexer.attn_q_b.weight",
                    "blk.3.indexer.attn_k.weight",
                    "blk.3.indexer.q_norm.weight",
                    "blk.3.indexer.k_norm.weight",
                    "blk.3.indexer.proj.weight",
                ):
                    self.assertIn(slot, parsed.tensor_specs)
                self.assertEqual(parsed.tensor_specs["blk.3.indexer.q_norm.weight"].ggml_type, GGMLType.F32)
                self.assertEqual(parsed.tensor_specs["blk.3.indexer.k_norm.weight"].ggml_type, GGMLType.F32)
                self.assertEqual(
                    parsed.tensor_specs["blk.3.indexer.attn_q_b.weight"].ggml_type,
                    GGMLType.F16 if idx_t == "f16" else GGMLType.Q8_0,
                )
                assert parsed.tensors is not None
                # Effective `(1 + w)` scale folded accurately into F32 GGUF norm vectors:
                self.assertTrue(
                    torch.allclose(
                        parsed.tensors["blk.3.indexer.q_norm.weight"],
                        torch.full((32,), 1.25, dtype=torch.float32),
                        atol=1e-6,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        parsed.tensors["blk.3.indexer.k_norm.weight"],
                        torch.full((32,), 0.85, dtype=torch.float32),
                        atol=1e-6,
                    )
                )
                # Verify merged layer-3 q_proj matches exact LoRA-fused BF16 tensor:
                if out_t == "bf16":
                    self.assertTrue(
                        torch.equal(parsed.tensors["blk.3.attn_q.weight"], expected_q)
                    )
                else:
                    cos_w = float(
                        F.cosine_similarity(
                            parsed.tensors["blk.3.attn_q.weight"].float().reshape(1, -1),
                            expected_q.float().reshape(1, -1),
                        ).item()
                    )
                    self.assertGreater(cos_w, 0.9999)

            # 4. Export Standalone Companion Indexer+LoRA GGUF v3 & verify roundtrip:
            sa_gguf = root / "standalone_indexer_lora.gguf"
            sa_stats = export_standalone_indexer_gguf(
                indexer_path=idx_path,
                output_gguf_path=sa_gguf,
                lora_path=lora_path,
                indexer_type="f16",
                default_top_k=4096,
            )
            self.assertEqual(sa_stats["lora_tensors_included"], 4)
            sa_parsed = read_gguf_v3(sa_gguf, load_tensors=True)
            self.assertEqual(sa_parsed.metadata["general.type"], "adapter")
            self.assertIn("blk.3.indexer.attn_q_b.weight", sa_parsed.tensor_specs)
            self.assertIn("blk.3.attn_q.weight.lora_a", sa_parsed.tensor_specs)

            # 5. Smoke-check CLI `scripts/export_merged_bf16_and_gguf.py verify-gguf` subprocess:
            cli_out = subprocess.check_output(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "export_merged_bf16_and_gguf.py"),
                    "verify-gguf",
                    "--gguf-path",
                    str(sa_gguf),
                ],
                text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            cli_json = json.loads(cli_out)
            self.assertEqual(cli_json["gguf_version"], 3)
            self.assertEqual(cli_json["indexer_tensor_count"], 5)

    def test_08_phase3_colab_notebooks_deterministic_ast_and_hygiene(self) -> None:
        """WebSocket-safe Phase-3 Colab .ipynb builders are deterministic, AST-clean, and leak-free."""
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            w1 = generate_phase3_notebooks(Path(d1))
            w2 = generate_phase3_notebooks(Path(d2))
            self.assertEqual(tuple(w1.keys()), PHASE3_NOTEBOOK_FILENAMES)
            for fname in PHASE3_NOTEBOOK_FILENAMES:
                raw1 = w1[fname].read_text(encoding="utf-8")
                raw2 = w2[fname].read_text(encoding="utf-8")
                self.assertEqual(raw1, raw2, f"Non-deterministic notebook output: {fname}")
                nb = json.loads(raw1)
                self.assertEqual(nb["nbformat"], 4)
                self.assertEqual(nb["nbformat_minor"], 5)
                code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
                self.assertGreaterEqual(len(code_cells), 2)
                for cell in code_cells:
                    src = "".join(cell["source"])
                    self.assertTrue(src.startswith("# @title "), f"Missing @title in {fname}")
                    ast.parse(src)
                self.assertIn("run_with_heartbeat", raw1)

    def test_09_dynamic_session_grow_in_place_preserves_history(self) -> None:
        """Chunked prefill crossing default_max_seq_len must grow in-place without dropping earlier KV/indexer history."""
        from transformers.cache_utils import DynamicCache

        torch.manual_seed(202639)
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=4,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
        )
        model = MuseGlimmerBF16LoRACausalLM.from_config(
            tiny_cfg, device="cpu", dtype=torch.bfloat16, seed=202639
        )
        base_attn = model.text_model.layers[3].self_attn
        cfg_small = HNSARv3Config(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=32,
            q_tile_size=16,
            budget_cap=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            default_max_seq_len=192,
            prefill_backend="reference",
        )
        cfg_large = HNSARv3Config(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=32,
            q_tile_size=16,
            budget_cap=128,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            default_max_seq_len=512,
            prefill_backend="reference",
        )
        core = HNSARv3Core(config=cfg_small, layer_idx=3)
        attn_grow = HNSARv3GlobalAttention(base_attn, layer_idx=3, config=cfg_small, core=core)
        attn_ref = HNSARv3GlobalAttention(base_attn, layer_idx=3, config=cfg_large, core=core)

        h_full = torch.randn((1, 270, 128), dtype=torch.bfloat16)
        cache_grow = DynamicCache()
        cache_ref = DynamicCache()
        with torch.no_grad():
            for c0 in (0, 128, 256):
                c1 = min(270, c0 + 128)
                out_g, _ = attn_grow(h_full[:, c0:c1, :], past_key_values=cache_grow)
                out_r, _ = attn_ref(h_full[:, c0:c1, :], past_key_values=cache_ref)
                self.assertEqual(
                    float((out_g - out_r).abs().max().item()),
                    0.0,
                    f"Chunk [{c0}:{c1}] mismatch after grow_to!",
                )
            # Also verify next-token decode matches bit-exact:
            h_dec = torch.randn((1, 1, 128), dtype=torch.bfloat16)
            dec_g, _ = attn_grow(h_dec, past_key_values=cache_grow)
            dec_r, _ = attn_ref(h_dec, past_key_values=cache_ref)
            self.assertEqual(float((dec_g - dec_r).abs().max().item()), 0.0)
            assert attn_grow._kv_session is not None
            self.assertEqual(attn_grow._kv_session.seq_len, 271)
            self.assertGreaterEqual(attn_grow._kv_session.max_seq_len, 271)

    def test_10_bundled_phase3_weights_manifest_and_one_click_hnsar_v3_mode(self) -> None:
        """Bundled 68.4 MiB Phase-3 FP8-packed safetensors + manifest pass SHA-256 & one-click vLLM config."""
        import hashlib
        from safetensors import safe_open
        from muse_sparse.runtime.env import (
            DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE3_MANIFEST,
        )

        st_path = DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS
        manifest_path = DEFAULT_BUNDLED_PHASE3_MANIFEST
        self.assertTrue(st_path.is_file(), f"Missing bundled Phase-3 weights: {st_path}")
        self.assertTrue(manifest_path.is_file(), f"Missing Phase-3 manifest: {manifest_path}")

        size_bytes = st_path.stat().st_size
        self.assertLess(size_bytes, 100 * 1024 * 1024, "Bundled weights must stay < 100 MB")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        art = manifest["artifacts"]["hnsar_v3_indexer_and_cmp"]
        self.assertEqual(size_bytes, int(art["size_bytes"]))
        self.assertEqual(hashlib.sha256(st_path.read_bytes()).hexdigest(), art["sha256"])

        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            self.assertEqual(len(list(sf.keys())), int(art["num_tensors"]))
            meta = sf.metadata() or {}
            self.assertEqual(meta.get("format"), "muse_sparse_hnsar_v3")
            self.assertEqual(meta.get("storage_dtype"), "float8_e4m3fn")
            self.assertEqual(meta.get("use_rope"), "0")
            self.assertEqual(meta.get("summary_kv_mode"), "nvfp4")

        # Verify one-click MUSE_SPARSE_MODE=hnsar_v3 with Docker Compose empty-string defaults:
        cfg_default = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_MODE": "hnsar_v3",
                "MUSE_SPARSE_BUDGET": "4096",
                "MUSE_SPARSE_ENABLE_CMP": "",
                "MUSE_SPARSE_SUMMARY_KV_MODE": "",
                "MUSE_SPARSE_Q_TILE_SIZE": "",
            }
        )
        self.assertEqual(cfg_default.mode, "hnsar_v3")
        self.assertEqual(cfg_default.weights_path, st_path)
        self.assertTrue(cfg_default.enable_cmp)
        self.assertEqual(cfg_default.summary_kv_mode, "nvfp4")
        self.assertEqual(cfg_default.q_tile_size, 16)
        self.assertIsNone(cfg_default.lora_path)

        # Verify explicit same-checkpoint cmp=OFF + bfloat16 summary toggle:
        cfg_off = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_MODE": "hnsar_v3",
                "MUSE_SPARSE_BUDGET": "2048",
                "MUSE_SPARSE_ENABLE_CMP": "0",
                "MUSE_SPARSE_SUMMARY_KV_MODE": "bfloat16",
            }
        )
        self.assertEqual(cfg_off.mode, "hnsar_v3")
        self.assertFalse(cfg_off.enable_cmp)
        self.assertEqual(cfg_off.summary_kv_mode, "bfloat16")

    def test_11_ggml_q4_0_summary_quantization_72b_and_indexer_cache(self) -> None:
        """GGML Q4_0 summary quantization matches exact 72 B/vec footprint and integrates end-to-end with H-NSAR v3."""
        self.assertEqual(normalize_summary_kv_mode("q4_0"), "q4_0")
        self.assertEqual(normalize_summary_kv_mode("ggml_q4_0"), "q4_0")
        self.assertEqual(bytes_per_summary_vector("q4_0", 128), 72)
        self.assertEqual(bytes_per_summary_vector("q4_0", 128), bytes_per_summary_vector("nvfp4", 128))

        est_128k = estimate_indexer_cache_bytes(131072, mode="q4_0")
        self.assertEqual(est_128k["bytes_per_vector"], 72)
        self.assertAlmostEqual(float(est_128k["total_mib"]), 58.5, places=3)
        self.assertAlmostEqual(float(est_128k["compression_vs_bf16"]), 3.5556, places=3)

        torch.manual_seed(202641)
        x = F.normalize(torch.randn(2, 3, 64, 128, dtype=torch.float32), dim=-1) * math.sqrt(128.0)
        packed, scales = quantize_ggml_q4_0_summary(x)
        self.assertEqual(tuple(packed.shape), (2, 3, 64, 64))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(scales.shape), (2, 3, 64, 4))
        self.assertEqual(scales.dtype, torch.float16)
        self.assertEqual(packed.nbytes + scales.nbytes, 2 * 3 * 64 * 72)

        x_rec = dequantize_ggml_q4_0_summary(packed, scales, out_dtype=torch.float32)
        cos = float(F.cosine_similarity(x.reshape(1, -1), x_rec.reshape(1, -1)).item())
        self.assertGreater(cos, 0.994)

        # QuantizedSummaryTensor exact storage + write/read/index_copy_/index_select/copy_prefix_from:
        qst = QuantizedSummaryTensor((1, 2, 16, 128), mode="q4_0", device="cpu")
        self.assertEqual(qst.nbytes, 1 * 2 * 16 * 72)
        vals = F.normalize(torch.randn(1, 2, 8, 128), dim=-1) * math.sqrt(128.0)
        qst.write_index((slice(None), slice(None), slice(0, 8)), vals)
        read_back = qst.read_index((slice(None), slice(None), slice(0, 8)), out_dtype=torch.float32)
        self.assertGreater(
            float(F.cosine_similarity(vals.reshape(1, -1), read_back.reshape(1, -1)).item()),
            0.994,
        )
        idx_t = torch.tensor([2, 5, 7], dtype=torch.long)
        sel = qst.index_select(2, idx_t, out_dtype=torch.float32)
        self.assertEqual(float((sel - read_back[:, :, idx_t, :]).abs().max().item()), 0.0)

        qst2 = QuantizedSummaryTensor((1, 2, 32, 128), mode="q4_0", device="cpu")
        qst2.copy_prefix_from(qst, dim=2, count=8)
        self.assertEqual(
            float((qst2.read_index((slice(None), slice(None), slice(0, 8))) - read_back).abs().max().item()),
            0.0,
        )

        # End-to-end HNSARv3Core prefill + decode using summary_kv_mode="q4_0" (both cmp=OFF & cmp=ON):
        for cmp_flag in (False, True):
            cfg = HNSARv3Config(
                hidden_size=64,
                num_qo_heads=4,
                num_kv_heads=2,
                head_dim=32,
                num_indexer_q_heads_per_kv=2,
                indexer_head_dim=32,
                q_tile_size=16,
                budget_cap=64,
                enable_cmp=cmp_flag,
                include_cmp_modules=True,
                summary_kv_mode="q4_0",
                prefill_backend="reference",
            )
            core = HNSARv3Core(config=cfg, layer_idx=3)
            sess = HNSARv3KVSession(
                batch_size=1,
                max_seq_len=256,
                summary_kv_mode="q4_0",
                enable_cmp=True,
                num_qo_heads=4,
                num_kv_heads=2,
                head_dim=32,
                indexer_head_dim=32,
                device="cpu",
            )
            h_in = torch.randn(1, 128, 64, dtype=torch.bfloat16)
            q_in = torch.randn(1, 4, 128, 32, dtype=torch.bfloat16)
            k_in = torch.randn(1, 2, 128, 32, dtype=torch.bfloat16)
            v_in = torch.randn(1, 2, 128, 32, dtype=torch.bfloat16)
            g_in = torch.sigmoid(torch.randn(1, 4, 128, 32, dtype=torch.bfloat16))
            with torch.no_grad():
                res_p = core.forward_prefill(
                    h_in, h_in, q_in, k_in, v_in, g_in, kv_session=sess
                )
                self.assertTrue(bool(torch.isfinite(res_p.u_fused).all().item()))
                res_d = core.forward_decode_paged(
                    torch.randn(1, 1, 64, dtype=torch.bfloat16),
                    torch.randn(1, 4, 32, dtype=torch.bfloat16),
                    torch.sigmoid(torch.randn(1, 4, 32, dtype=torch.bfloat16)),
                    sess,
                    k_new_bhsd=torch.randn(1, 2, 1, 32, dtype=torch.bfloat16),
                    v_new_bhsd=torch.randn(1, 2, 1, 32, dtype=torch.bfloat16),
                )
                self.assertTrue(bool(torch.isfinite(res_d.u_fused).all().item()))

    def test_12_frozen_gguf_q4_linear_and_model_with_phase3_indexer(self) -> None:
        """FrozenGGUFQ4Linear (Q4_0 / Q4_K / Q6_K) & MuseGlimmerGGUFQ4CausalLM + Phase-3 Indexer roundtrip on CPU."""
        torch.manual_seed(202642)
        w = torch.randn(64, 256, dtype=torch.float32) * 0.05
        x = torch.randn(2, 5, 256, dtype=torch.bfloat16)

        expected_bpw = {"q4_0": 4.5, "q4_k": 4.5, "q6_k": 6.5625}
        min_cos = {"q4_0": 0.993, "q4_k": 0.995, "q6_k": 0.9995}
        for gtype in ("q4_0", "q4_k", "q6_k"):
            lin = FrozenGGUFQ4Linear.from_float_weight(
                w, ggml_type=gtype, compute_dtype=torch.bfloat16
            )
            self.assertAlmostEqual(lin.bits_per_weight(), expected_bpw[gtype], places=4)
            w_deq = lin.dequantize_weight(torch.float32)
            w_cos = float(F.cosine_similarity(w.reshape(1, -1), w_deq.reshape(1, -1)).item())
            self.assertGreater(w_cos, min_cos[gtype], f"Low weight cosine for {gtype}: {w_cos}")

            y_lin = lin(x)
            y_ref = F.linear(x, lin.dequantize_weight(torch.bfloat16))
            self.assertEqual(tuple(y_lin.shape), (2, 5, 64))
            self.assertLess(float((y_lin - y_ref).abs().max().item()), 1e-5)

        # Verify llama.cpp Q4_K_M tensor assignment policy for 52-layer Muse-Glimmer:
        self.assertEqual(gguf_q4_tensor_type("lm_head", None, 52, "q4_k_m"), "q6_k")
        self.assertEqual(gguf_q4_tensor_type("v_proj", 10, 52, "q4_k_m"), "q6_k")
        self.assertEqual(gguf_q4_tensor_type("q_proj", 10, 52, "q4_k_m"), "q4_k")
        self.assertEqual(gguf_q4_tensor_type("mlp.down_proj", 0, 52, "q4_k_m"), "q6_k")
        self.assertEqual(gguf_q4_tensor_type("mlp.down_proj", 51, 52, "q4_k_m"), "q6_k")
        self.assertEqual(gguf_q4_tensor_type("mlp.down_proj", 7, 52, "q4_k_m"), "q4_k")
        self.assertEqual(gguf_q4_tensor_type("lm_head", None, 52, "q4_0"), "q4_0")

        # Full synthetic MuseGlimmerGGUFQ4CausalLM + zero-shot Phase-3 Indexer attachment on CPU:
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=4,
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
        )
        q4_model = MuseGlimmerGGUFQ4CausalLM.from_config(
            tiny_cfg, device="cpu", quant_scheme="q4_k_m", compute_dtype=torch.bfloat16, seed=202642
        )
        # 1D norms stay in FP32 matching llama.cpp GGUF F32 norm precision:
        self.assertEqual(q4_model.text_model.layers[0].input_layernorm.weight.dtype, torch.float32)
        self.assertEqual(q4_model.text_model.norm.weight.dtype, torch.float32)
        rep = q4_model.memory_report()
        self.assertGreater(rep.q4_k_tensors, 0)
        self.assertGreater(rep.q6_k_tensors, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_p = Path(tmpdir) / "tiny_v3.safetensors"
            v3_cfg = HNSARv3Config(
                hidden_size=256,
                num_qo_heads=8,
                num_kv_heads=2,
                head_dim=32,
                num_indexer_q_heads_per_kv=2,
                indexer_head_dim=32,
                q_tile_size=16,
                budget_cap=64,
                enable_cmp=True,
                include_cmp_modules=True,
                summary_kv_mode="q4_0",
                prefill_backend="reference",
            )
            cores = build_13_layer_hnsar_v3_cores(config=v3_cfg, layer_indices=(3,), device="cpu")
            save_hnsar_v3_checkpoint(cores, ckpt_p, storage_dtype=torch.float8_e4m3fn, include_cmp=True)

            installed, _ = attach_phase3_indexer_to_model(
                q4_model,
                checkpoint_path=ckpt_p,
                enable_cmp=False,
                summary_kv_mode="q4_0",
                budget_cap=64,
                prefill_backend="reference",
            )
            self.assertIn(3, installed)
            ids = torch.randint(0, 256, (1, 96), dtype=torch.long)
            with torch.no_grad():
                out_off = q4_model(input_ids=ids, use_cache=False, logits_to_keep=4).logits
                self.assertTrue(bool(torch.isfinite(out_off).all().item()))
                set_phase3_indexer_runtime_params(installed, enable_cmp=True, budget_cap=64)
                out_on = q4_model(input_ids=ids, use_cache=False, logits_to_keep=4).logits
                self.assertTrue(bool(torch.isfinite(out_on).all().item()))
            q4_model.restore_global_nope_attention()
            self.assertNotIsInstance(q4_model.text_model.layers[3].self_attn, HNSARv3GlobalAttention)

    def test_13_bounded_swa_2048_cache_equivalence_and_compaction(self) -> None:
        """BoundedSlidingWindowDynamicCache (window=2048) matches unbounded DynamicCache on L=4200 > 4096."""
        from transformers.cache_utils import DynamicCache

        torch.manual_seed(202643)
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
        )
        tiny_cfg.sliding_window = 2048
        tiny_cfg._attn_implementation = "sdpa"
        # Use float32 for exact mathematical equivalence verification without BF16 ULP noise:
        model = MuseGlimmerBF16LoRACausalLM.from_config(
            tiny_cfg, device="cpu", dtype=torch.float32, seed=202643
        )

        seq_len = 4200  # strictly > 4096 and > 2 * sliding_window (2048)!
        chunk_sz = 1024
        ids = torch.randint(0, 128, (1, seq_len + 1), dtype=torch.long)

        with torch.no_grad():
            # Unbounded DynamicCache() (keeps all 4200 tokens on SWA layers, still applies sliding mask):
            unb_cache = DynamicCache()
            for c0 in range(0, seq_len, chunk_sz):
                c1 = min(c0 + chunk_sz, seq_len)
                _ = model.text_model(
                    input_ids=ids[:, c0:c1], past_key_values=unb_cache, use_cache=True
                )
            logits_unb = model.forward(
                input_ids=ids[:, seq_len : seq_len + 1],
                past_key_values=unb_cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits

            # BoundedSlidingWindowDynamicCache(config=tiny_cfg) with chunk-wise view compaction:
            bnd_cache = BoundedSlidingWindowDynamicCache(config=tiny_cfg)
            for c0 in range(0, seq_len, chunk_sz):
                c1 = min(c0 + chunk_sz, seq_len)
                _ = model.text_model(
                    input_ids=ids[:, c0:c1], past_key_values=bnd_cache, use_cache=True
                )
                bnd_cache.compact_sliding_window_layers_()
                self.assertLessEqual(bnd_cache.max_swa_cached_tokens(), 2047)

            logits_bnd = model.forward(
                input_ids=ids[:, seq_len : seq_len + 1],
                past_key_values=bnd_cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits

        self.assertEqual(bnd_cache.max_swa_cached_tokens(), 2047)
        self.assertEqual(unb_cache.layers[0].keys.shape[-2], seq_len + 1)
        self.assertEqual(bnd_cache.layers[3].keys.shape[-2], seq_len + 1)  # Global NoPE intact
        self.assertLess(
            bnd_cache.swa_kv_bytes(),
            unb_cache.layers[0].keys.untyped_storage().nbytes() * 6,
        )
        max_diff = float((logits_bnd - logits_unb).abs().max().item())
        self.assertLess(
            max_diff,
            1e-4,
            f"Bounded SWA-2048 cache diverged from unbounded DynamicCache on L={seq_len}: {max_diff}",
        )

    def test_14_nope_indexer_public_aliases_and_backward_compat(self) -> None:
        """Public NoPE-Indexer / Background Summary / 4-Bit Index Cache aliases work without breaking legacy symbols."""
        from muse_sparse.attention import (
            DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
            DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE3_MANIFEST,
            NoPEIndexerBudgetPlan,
            NoPEIndexerConfig,
            NoPEIndexerCore,
            NoPEIndexerForwardResult,
            NoPEIndexerGlobalAttention,
            NoPEIndexerKVSession,
            NoPEPageIndexer,
            build_13_layer_nope_indexer_cores,
            compute_nope_indexer_budget_plan,
            load_nope_indexer_checkpoint,
            save_nope_indexer_checkpoint,
        )
        from muse_sparse.kv_cache import normalize_index_cache_mode
        from muse_sparse.runtime import (
            attach_nope_indexer_to_model,
            release_nope_indexer_caches,
            set_nope_indexer_runtime_params,
        )

        # Class & function identity aliases:
        self.assertIs(NoPEIndexerConfig, HNSARv3Config)
        self.assertIs(NoPEIndexerCore, HNSARv3Core)
        self.assertIs(NoPEIndexerGlobalAttention, HNSARv3GlobalAttention)
        self.assertIs(NoPEIndexerKVSession, HNSARv3KVSession)
        self.assertIs(NoPEPageIndexer, DecoupledNoPEPageIndexer)
        self.assertIs(build_13_layer_nope_indexer_cores, build_13_layer_hnsar_v3_cores)
        self.assertIs(compute_nope_indexer_budget_plan, compute_hnsar_v3_budget_plan)
        self.assertIs(load_nope_indexer_checkpoint, load_hnsar_v3_checkpoint)
        self.assertIs(save_nope_indexer_checkpoint, save_hnsar_v3_checkpoint)
        self.assertIs(attach_nope_indexer_to_model, attach_phase3_indexer_to_model)
        self.assertIs(set_nope_indexer_runtime_params, set_phase3_indexer_runtime_params)
        self.assertIsNotNone(NoPEIndexerBudgetPlan)
        self.assertIsNotNone(NoPEIndexerForwardResult)
        self.assertIsNotNone(release_nope_indexer_caches)
        self.assertEqual(
            DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE3_INDEXER_SAFETENSORS,
        )
        self.assertEqual(
            DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
            DEFAULT_BUNDLED_PHASE3_MANIFEST,
        )

        # 4-Bit Index Cache normalization aliases ("fp4" -> "nvfp4", "int4" -> "q4_0"):
        self.assertEqual(normalize_summary_kv_mode("fp4"), "nvfp4")
        self.assertEqual(normalize_summary_kv_mode("int4"), "q4_0")
        self.assertEqual(normalize_index_cache_mode("fp4"), "nvfp4")
        self.assertEqual(normalize_index_cache_mode("int4"), "q4_0")
        self.assertEqual(normalize_index_cache_mode("fp8"), "fp8_e4m3")
        self.assertEqual(normalize_index_cache_mode("bf16"), "bfloat16")

        # Config property aliases:
        cfg = NoPEIndexerConfig(
            hidden_size=128,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=32,
            indexer_head_dim=32,
            enable_cmp=False,
            summary_kv_mode="int4",  # type: ignore[arg-type]
        )
        self.assertFalse(cfg.background_summary)
        self.assertEqual(cfg.index_cache_mode, "q4_0")
        cfg.background_summary = True
        cfg.index_cache_mode = "fp4"
        self.assertTrue(cfg.enable_cmp)
        self.assertEqual(cfg.summary_kv_mode, "nvfp4")

        # Clean public env aliases in SparseServingConfig.from_env:
        cfg_fp4 = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_MODE": "nope_indexer",
                "MUSE_SPARSE_BUDGET": "4096",
                "MUSE_SPARSE_BACKGROUND_SUMMARY": "1",
                "MUSE_SPARSE_INDEX_CACHE": "fp4",
            }
        )
        self.assertEqual(cfg_fp4.mode, "hnsar_v3")
        self.assertEqual(cfg_fp4.budget_cap, 4096)
        self.assertTrue(cfg_fp4.enable_cmp)
        self.assertTrue(cfg_fp4.background_summary)
        self.assertEqual(cfg_fp4.summary_kv_mode, "nvfp4")
        self.assertEqual(cfg_fp4.index_cache_mode, "nvfp4")
        self.assertEqual(cfg_fp4.weights_path, DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)

        cfg_int4_off = SparseServingConfig.from_env(
            {
                "MUSE_SPARSE_MODE": "nope_indexer",
                "MUSE_SPARSE_BUDGET": "1024",
                "MUSE_SPARSE_BACKGROUND_SUMMARY": "0",
                "MUSE_SPARSE_INDEX_CACHE": "int4",
            }
        )
        self.assertEqual(cfg_int4_off.mode, "hnsar_v3")
        self.assertEqual(cfg_int4_off.budget_cap, 1024)
        self.assertFalse(cfg_int4_off.enable_cmp)
        self.assertFalse(cfg_int4_off.background_summary)
        self.assertEqual(cfg_int4_off.summary_kv_mode, "q4_0")
        self.assertEqual(cfg_int4_off.index_cache_mode, "q4_0")

        # Verify zero-sync build_prefill_tile_page16_mask invariants on unaligned chunked prefill:
        torch.manual_seed(202644)
        sc = torch.randn(1, 2, 16, 40)
        mask = build_prefill_tile_page16_mask(
            sc,
            seq_len=633,
            q_offset=389,
            q_len=244,
            q_tile_size=16,
            qt_start=389 // 16,
            config=cfg,
            budget_cap=256,
            enable_cmp=False,
        )
        self.assertEqual(tuple(mask.shape), (1, 2, 16, 40))
        # Every tile must respect strict causal upper bound:
        for r in range(16):
            t_last = min(632, (389 // 16 + r + 1) * 16 - 1)
            last_p = t_last // 16
            if last_p + 1 < 40:
                self.assertFalse(bool(mask[:, :, r, last_p + 1 :].any().item()))

    def test_15_triton_p16_prefill_and_cmp_parity_on_cuda(self) -> None:
        """When CUDA is available, verify fused Triton P=16 prefill + Background Summary parity."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available under CPU test run")
        dev = torch.device("cuda")
        torch.manual_seed(202645)
        cfg = HNSARv3Config(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            q_tile_size=16,
            budget_cap=512,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="triton",
        )
        core = HNSARv3Core(config=cfg, layer_idx=3, device=dev).eval()
        k_len = 1045
        h_all = torch.randn(1, k_len, 256, dtype=torch.bfloat16, device=dev) * 0.5
        k = F.normalize(torch.randn(1, 2, k_len, 128, device=dev), dim=-1).to(torch.bfloat16)
        v = (torch.randn(1, 2, k_len, 128, device=dev) * 0.5).to(torch.bfloat16)
        with torch.no_grad():
            for q_off in (0, 517):
                q_len = k_len - q_off
                q = (F.normalize(torch.randn(1, 32, q_len, 128, device=dev), dim=-1) * 3.87).to(torch.bfloat16)
                g = torch.sigmoid(torch.randn(1, 32, q_len, 128, dtype=torch.bfloat16, device=dev))
                h_q = h_all[:, q_off:k_len, :]
                for en_cmp in (False, True):
                    r_tri = core.forward_prefill(
                        h_q, h_all, q, k, v, g, budget_cap=512, enable_cmp=en_cmp, backend="triton", q_offset=q_off
                    )
                    r_ref = core.forward_prefill(
                        h_q, h_all, q, k, v, g, budget_cap=512, enable_cmp=en_cmp, backend="reference", q_offset=q_off
                    )
                    cos_u = float(
                        F.cosine_similarity(
                            r_tri.u_fused.float().reshape(1, -1),
                            r_ref.u_fused.float().reshape(1, -1),
                        ).item()
                    )
                    max_u = float((r_tri.u_fused.float() - r_ref.u_fused.float()).abs().max().item())
                    self.assertGreater(cos_u, 0.9999)
                    self.assertLess(max_u, 1e-2)

            # Verify split-K Triton P=16 decode immunity to uninitialized/NaN allocator reuse:
            from muse_sparse.attention.hnsar_v3_nope_indexer import _run_triton_p16_sparse_decode

            poison = [
                torch.full((2, 32, 16, 128), float("nan"), dtype=torch.float32, device=dev)
                for _ in range(8)
            ]
            del poison
            q_dec = (F.normalize(torch.randn(1, 32, 128, device=dev), dim=-1) * 3.87).to(torch.bfloat16)
            k_long = F.normalize(torch.randn(1, 2, 4096, 128, device=dev), dim=-1).to(torch.bfloat16)
            v_long = (torch.randn(1, 2, 4096, 128, device=dev) * 0.5).to(torch.bfloat16)
            for k_cnt in (1, 7, 15, 60, 64, 224, 240, 256):
                sel = (
                    torch.arange(k_cnt, device=dev, dtype=torch.long)
                    .view(1, 1, k_cnt)
                    .expand(1, 2, k_cnt)
                    .contiguous()
                )
                u_d, lse_d = _run_triton_p16_sparse_decode(
                    q_dec, k_long, v_long, sel, seq_len=4096, sm_scale=128**-0.5
                )
                self.assertTrue(bool(torch.isfinite(u_d).all().item()))
                self.assertTrue(bool(torch.isfinite(lse_d).all().item()))

    def test_16_multimodal_splice_exactness_cpu(self) -> None:
        """Verify quantized multimodal image-feature splice matches live MuseGlimmerModel bit-for-bit."""
        from muse_sparse.eval.nope_indexer_quantized_suite import (
            verify_multimodal_splice_exactness_cpu,
        )

        res = verify_multimodal_splice_exactness_cpu()
        self.assertTrue(bool(res["verified"]))
        self.assertTrue(bool(res["exact_bit_match"]))
        self.assertEqual(float(res["max_abs_diff"]), 0.0)


if __name__ == "__main__":
    unittest.main()
