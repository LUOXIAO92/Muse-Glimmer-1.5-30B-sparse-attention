"""Live RTX 5090 (sm_120) verification suite for Muse-Glimmer NVFP4 runtime, autograd & P=16 paged KV."""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import muse_sparse  # noqa: E402
from muse_sparse import (  # noqa: E402
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_OUTPUT_MULTIPLIER,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    FrozenNVFP4Linear,
    HierarchicalPagedKVCache,
    MuseGlimmerNVFP4CausalLM,
    apply_logit_softcap,
    chunked_softcapped_kl_loss,
    chunked_softcapped_lm_head,
    ensure_runtime_path,
    load_single_bf16_reference_decoder_layer,
    load_single_dequant_reference_decoder_layer,
    load_single_nvfp4_decoder_layer,
    load_tokenizer,
)
from muse_sparse.runtime.env import assert_not_inside_readonly_models  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.reshape(-1).float(), b.reshape(-1).float(), dim=0
        ).item()
    )


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).float()
    bf = b.reshape(-1).float()
    return float(((af - bf).norm() / (bf.norm() + 1e-12)).item())


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


_VERIFICATION_METRICS: dict[str, Any] = {
    "task_id": "5",
    "task_name": "nvfp4-runtime-autograd-and-paged-kv",
    "python_executable": "<PYTHON_ENV>/bin/python",
    "python_version": sys.version.split()[0],
}


class TestNVFP4RuntimeAndPagedKV(unittest.TestCase):
    """End-to-end hardware verification on NVIDIA GeForce RTX 5090 (Blackwell sm_120)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Task 5 sm_120 verification.")
        _VERIFICATION_METRICS["gpu_name"] = torch.cuda.get_device_name(0)
        _VERIFICATION_METRICS["compute_capability"] = list(
            torch.cuda.get_device_capability(0)
        )
        _VERIFICATION_METRICS["torch_version"] = torch.__version__

    @classmethod
    def tearDownClass(cls) -> None:
        if os.environ.get("MUSE_WRITE_T5_VERIFICATION_JSON") != "1":
            return
        results_dir = REPO_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / "t5_runtime_verification.json"
        assert_not_inside_readonly_models(out_path)
        _VERIFICATION_METRICS["all_recorded_sections_present"] = all(
            k in _VERIFICATION_METRICS
            for k in (
                "env_and_safety",
                "paged_kv_xqa",
                "layer3_forward_parity",
                "chunked_autograd_backward",
                "full_52_layer_model",
            )
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_VERIFICATION_METRICS, f, indent=2, sort_keys=False)
            f.write("\n")

    def test_01_environment_path_and_readonly_guards(self) -> None:
        path_str = ensure_runtime_path()
        parts = path_str.split(os.pathsep)
        expected_py_bin = str(Path(sys.executable).resolve().parent)
        expected_cuda_bin = os.path.join(
            os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin"
        )
        self.assertEqual(parts[0], expected_py_bin)
        self.assertEqual(parts[1], expected_cuda_bin)

        ninja_bin = shutil.which("ninja")
        nvcc_bin = shutil.which("nvcc")
        self.assertIsNotNone(ninja_bin)
        self.assertIsNotNone(nvcc_bin)

        with self.assertRaises(PermissionError):
            assert_not_inside_readonly_models(
                Path(DEFAULT_NVFP4_CHECKPOINT) / "forbidden_write.json"
            )
        with self.assertRaises(PermissionError):
            assert_not_inside_readonly_models(
                Path(DEFAULT_BF16_CHECKPOINT) / "forbidden_write.json"
            )

        _VERIFICATION_METRICS["env_and_safety"] = {
            "ninja_path": ninja_bin,
            "nvcc_path": nvcc_bin,
            "readonly_guard_verified": True,
            "global_nope_layers": list(GLOBAL_NOPE_LAYER_INDICES),
            "untouched_swa_layer_count": len(SLIDING_ROPE_LAYER_INDICES),
        }

    def test_02_unified_p16_paged_kv_bf16_and_nvfp4_2b_xqa_and_lse(self) -> None:
        _cleanup_cuda()
        torch.manual_seed(2026)
        device = torch.device("cuda")

        batch_size = 2
        prefill_len = 512  # 32 full pages
        decode_appends = 11  # total_len = 523 (32 full pages + 1 partial tail page with 11 tokens!)
        total_len = prefill_len + decode_appends
        num_valid_pages = (total_len + 15) // 16  # 33 pages
        top_k_pages = 12  # 192 budget (11 full + 1 partial tail = 187 active tokens!)

        k_prefill = F.normalize(
            torch.randn(batch_size, 2, prefill_len, 128, device=device), dim=-1
        ) * (128.0**0.5)
        k_prefill = k_prefill.to(torch.bfloat16)
        v_prefill = (
            torch.randn(batch_size, 2, prefill_len, 128, device=device) * 0.5
        ).to(torch.bfloat16)

        k_steps = [
            (
                F.normalize(torch.randn(batch_size, 2, 1, 128, device=device), dim=-1)
                * (128.0**0.5)
            ).to(torch.bfloat16)
            for _ in range(decode_appends)
        ]
        v_steps = [
            (torch.randn(batch_size, 2, 1, 128, device=device) * 0.5).to(
                torch.bfloat16
            )
            for _ in range(decode_appends)
        ]

        q_decode = (
            F.normalize(torch.randn(batch_size, 32, 128, device=device), dim=-1)
            * (3.87 * (128.0**0.5))
        ).to(torch.bfloat16)
        gate_decode = torch.sigmoid(
            torch.randn(batch_size, 32, 128, device=device, dtype=torch.bfloat16)
        )

        kv_metrics: dict[str, Any] = {}

        for mode in ("bfloat16", "nvfp4"):
            cache = HierarchicalPagedKVCache(
                batch_size=batch_size,
                max_seq_len=32768,
                page_size=16,
                num_qo_heads=32,
                num_kv_heads=2,
                head_dim=128,
                kv_mode=mode,
                device=device,
            )
            cache.append(k_prefill, v_prefill, kv_input_layout="BHSD")
            for ks, vs in zip(k_steps, v_steps):
                cache.append(ks, vs, kv_input_layout="BHSD")
            self.assertEqual(cache.get_seq_length(0), total_len)
            self.assertEqual(cache.get_seq_length(1), total_len)

            # 1. Verify Quest (m_p, M_p) upper-bound exactness against actual cached (or post-NVFP4-dequant) K!
            ub = cache.quest_page_upper_bounds(q_decode)  # [B, 32, 33]
            self.assertEqual(tuple(ub.shape), (batch_size, 32, num_valid_pages))
            max_bound_violation = 0.0
            deq_kv_per_b = [cache.dequantize_logical_kv(b) for b in range(batch_size)]

            for b in range(batch_size):
                k_deq_b, _ = deq_kv_per_b[b]  # [523, 2, 128]
                for p in range(num_valid_pages):
                    t0 = p * 16
                    t1 = min(total_len, (p + 1) * 16)
                    for g in range(2):
                        q_grp = q_decode[b, g * 16 : (g + 1) * 16].float()  # [16, 128]
                        k_page = k_deq_b[t0:t1, g].float()  # [<=16, 128]
                        exact_page_max = (
                            (q_grp @ k_page.T) * (128.0**-0.5)
                        ).amax(dim=-1)  # [16]
                        ub_page = ub[b, g * 16 : (g + 1) * 16, p]
                        violation = float((exact_page_max - ub_page).clamp(min=0.0).max().item())
                        max_bound_violation = max(max_bound_violation, violation)

            self.assertLessEqual(
                max_bound_violation,
                1e-3,
                f"Quest upper bound violated in mode={mode}: {max_bound_violation}",
            )

            # 2. Construct deliberately DISJOINT scores between KV head 0 and KV head 1 to prove independent 2*B routing!
            custom_scores = cache.score_pages_quest(
                q_decode,
                gate=gate_decode,
                sink_pages=2,
                recent_pages=2,
                pin_anchors=True,
            )
            # Boost even pages on KV head 0 and odd pages on KV head 1 in the middle region [4..28]
            custom_scores[:, 0, 4:28:2] += 50.0
            custom_scores[:, 1, 5:28:2] += 50.0

            res_no_lse = cache.decode_sparse(
                query=q_decode,
                top_k_pages=top_k_pages,
                page_scores=custom_scores,
                return_lse=False,
            )
            res_with_lse = cache.decode_sparse(
                query=q_decode,
                top_k_pages=top_k_pages,
                page_scores=custom_scores,
                return_lse=True,
            )
            self.assertIsNone(res_no_lse.lse)
            self.assertIsNotNone(res_with_lse.lse)
            assert res_with_lse.lse is not None
            assert res_with_lse.block_tables_2b is not None
            assert res_with_lse.sparse_seq_lens_2b is not None

            # Verify KV head 0 and KV head 1 genuinely selected distinct logical page sets!
            logical_g0 = (res_with_lse.block_tables_2b[0] // 2).tolist()
            logical_g1 = (res_with_lse.block_tables_2b[1] // 2).tolist()
            self.assertNotEqual(set(logical_g0), set(logical_g1))

            # 3. Ground-truth float32 attention check over the exact selected pages (including partial tail page!)
            ref_outs = torch.zeros_like(res_with_lse.output, dtype=torch.float32)
            ref_lses = torch.zeros_like(res_with_lse.lse, dtype=torch.float32)
            for b in range(batch_size):
                k_deq_b, v_deq_b = deq_kv_per_b[b]
                base_phys = int(cache.page_table[b, 0].item())
                for g in range(2):
                    row = 2 * b + g
                    s_len_row = int(res_with_lse.sparse_seq_lens_2b[row].item())
                    n_pages_row = (s_len_row + 15) // 16
                    phys_1kv = res_with_lse.block_tables_2b[row, :n_pages_row].tolist()
                    token_indices: list[int] = []
                    for idx_p, p1kv in enumerate(phys_1kv):
                        self.assertEqual(p1kv % 2, g)
                        phys_p = p1kv // 2
                        logical_p = phys_p - base_phys
                        take = (
                            16
                            if idx_p < n_pages_row - 1
                            else (s_len_row - 16 * (n_pages_row - 1))
                        )
                        for slot in range(take):
                            tok = logical_p * 16 + slot
                            self.assertLess(tok, total_len)
                            token_indices.append(tok)
                    self.assertEqual(len(token_indices), s_len_row)
                    t_idx = torch.tensor(token_indices, dtype=torch.long, device=device)
                    qh = q_decode[b, g * 16 : (g + 1) * 16].float()
                    kh = k_deq_b[t_idx, g].float()
                    vh = v_deq_b[t_idx, g].float()
                    logits = (qh @ kh.T) * (128.0**-0.5)
                    ref_lses[b, g * 16 : (g + 1) * 16] = torch.logsumexp(
                        logits, dim=-1
                    )
                    ref_outs[b, g * 16 : (g + 1) * 16] = (
                        torch.softmax(logits, dim=-1) @ vh
                    )

            cos_no_lse = _cosine_sim(res_no_lse.output, ref_outs)
            cos_with_lse = _cosine_sim(res_with_lse.output, ref_outs)
            max_out_diff = float(
                (res_no_lse.output.float() - ref_outs).abs().max().item()
            )
            max_lse_diff = float(
                (res_with_lse.lse.float() - ref_lses).abs().max().item()
            )

            self.assertGreaterEqual(cos_no_lse, 0.99999)
            self.assertGreaterEqual(cos_with_lse, 0.99999)
            self.assertLess(max_out_diff, 0.015)
            self.assertLess(max_lse_diff, 0.005)

            # 4. Micro-benchmark 32k context -> top-k 4,096 tokens (256 pages) decode latency on sm_120!
            bench_cache = HierarchicalPagedKVCache(
                batch_size=1,
                max_seq_len=32768,
                page_size=16,
                kv_mode=mode,
                device=device,
            )
            k_32k = (
                F.normalize(torch.randn(1, 2, 32768, 128, device=device), dim=-1)
                * (128.0**0.5)
            ).to(torch.bfloat16)
            v_32k = (torch.randn(1, 2, 32768, 128, device=device) * 0.5).to(
                torch.bfloat16
            )
            bench_cache.append(k_32k, v_32k)
            del k_32k, v_32k
            q_1 = q_decode[:1]
            sc_32k = bench_cache.score_pages_quest(q_1)
            for _ in range(5):
                _ = bench_cache.decode_sparse(
                    q_1, top_k_pages=256, page_scores=sc_32k, return_lse=False
                )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                _ = bench_cache.decode_sparse(
                    q_1, top_k_pages=256, page_scores=sc_32k, return_lse=False
                )
            torch.cuda.synchronize()
            xqa_4k_ms = (time.perf_counter() - t0) * 1000.0 / iters

            kv_metrics[mode] = {
                "tested_seq_len_with_partial_tail": total_len,
                "top_k_pages": top_k_pages,
                "independent_kv_head_tables_verified": True,
                "max_quest_upper_bound_violation": max_bound_violation,
                "xqa_output_cosine_vs_ref": cos_no_lse,
                "lse_path_output_cosine_vs_ref": cos_with_lse,
                "xqa_output_max_abs_diff": max_out_diff,
                "exact_lse_max_abs_diff_ln": max_lse_diff,
                "xqa_32k_to_4k_decode_latency_ms": round(xqa_4k_ms, 4),
            }
            del bench_cache, cache, deq_kv_per_b
            _cleanup_cuda()

        _VERIFICATION_METRICS["paged_kv_xqa"] = kv_metrics

    def test_03_layer3_forward_parity_and_chunked_autograd_backward(self) -> None:
        if not Path(DEFAULT_NVFP4_CHECKPOINT).is_dir():
            self.skipTest(
                f"Live NVFP4 checkpoint not mounted at {DEFAULT_NVFP4_CHECKPOINT}; set MUSE_NVFP4_MODEL_PATH to run."
            )
        if not Path(DEFAULT_BF16_CHECKPOINT).is_dir():
            self.skipTest(
                f"Live BF16 reference checkpoint not mounted at {DEFAULT_BF16_CHECKPOINT}; set MUSE_BF16_MODEL_PATH to run."
            )
        _cleanup_cuda()
        torch.manual_seed(1234)
        device = torch.device("cuda")

        # Produce realistic Layer-3 input hidden states via real NVFP4 embed_tokens -> Layers 0..2
        # so calibrated static W4A4 MLP input_scales operate in their true activation regime.
        from muse_sparse.runtime.nvfp4_linear import NVFP4NormedEmbedding
        from muse_sparse.runtime.nvfp4_model import (
            _ReadOnlySafetensorStore,
            load_text_config,
        )
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerTextRotaryEmbedding,
        )

        tok = load_tokenizer(DEFAULT_NVFP4_CHECKPOINT)
        prompt_text = (
            "Explain why 17 * 23 = 391 and implement an iterative binary search "
            "function in Python over a sorted list of integers with unit tests."
        )
        in_ids = tok.encode(prompt_text, return_tensors="pt").to(device)
        seq_len = int(in_ids.shape[1])
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        causal_mask = torch.triu(
            torch.full(
                (1, 1, seq_len, seq_len),
                float("-inf"),
                device=device,
                dtype=torch.bfloat16,
            ),
            diagonal=1,
        )

        text_cfg = load_text_config(DEFAULT_NVFP4_CHECKPOINT)
        rot = MuseGlimmerTextRotaryEmbedding(text_cfg)
        rot.inv_freq = rot.inv_freq.to(device)
        rot.original_inv_freq = rot.original_inv_freq.to(device)

        with torch.no_grad():
            with _ReadOnlySafetensorStore(
                DEFAULT_NVFP4_CHECKPOINT, device=device
            ) as store:
                emb = NVFP4NormedEmbedding(
                    num_embeddings=text_cfg.vocab_size,
                    embedding_dim=text_cfg.hidden_size,
                    weight=store.get_tensor(
                        "model.language_model.embed_tokens.weight"
                    ),
                    weight_scale=store.get_tensor(
                        "model.language_model.embed_tokens.weight_scale"
                    ),
                    weight_scale_2=store.get_tensor(
                        "model.language_model.embed_tokens.weight_scale_2"
                    ),
                    padding_idx=text_cfg.pad_token_id,
                    norm_eps=text_cfg.rms_norm_eps,
                )
            x = emb(in_ids)
            del emb
            pe = rot(x, pos_ids)
            for pre_idx in range(3):
                pre_layer, _ = load_single_nvfp4_decoder_layer(
                    layer_idx=pre_idx, device=device, mlp_mode="w4a4"
                )
                x = pre_layer(
                    x,
                    position_embeddings=pe,
                    attention_mask=causal_mask,
                    position_ids=pos_ids,
                )
                del pre_layer
            x = x.detach().clone()
        del rot
        _cleanup_cuda()

        nvfp4_layer, _ = load_single_nvfp4_decoder_layer(
            layer_idx=3, device=device, mlp_mode="w4a4"
        )
        deq_w4a4_layer = load_single_dequant_reference_decoder_layer(
            layer_idx=3, device=device, simulate_w4a4_mlp_input=True
        )
        deq_w4a16_layer = load_single_dequant_reference_decoder_layer(
            layer_idx=3, device=device, simulate_w4a4_mlp_input=False
        )
        bf16_ref_layer = load_single_bf16_reference_decoder_layer(
            layer_idx=3, device=device
        )

        with torch.no_grad():
            # Attention-only parity (Marlin W4A16 vs exact NVFP4 dequant & BF16 QAD)
            x_norm = nvfp4_layer.input_layernorm(x)
            attn_nv, _ = nvfp4_layer.self_attn(
                x_norm, position_embeddings=None, attention_mask=causal_mask
            )
            attn_deq, _ = deq_w4a16_layer.self_attn(
                x_norm, position_embeddings=None, attention_mask=causal_mask
            )
            attn_bf16, _ = bf16_ref_layer.self_attn(
                bf16_ref_layer.input_layernorm(x),
                position_embeddings=None,
                attention_mask=causal_mask,
            )

            # Full Layer-3 decoder output parity (Global NoPE -> position_embeddings=None)
            y_nv = nvfp4_layer(
                x,
                position_embeddings=None,
                attention_mask=causal_mask,
                position_ids=pos_ids,
            )
            y_deq_w4a4 = deq_w4a4_layer(
                x,
                position_embeddings=None,
                attention_mask=causal_mask,
                position_ids=pos_ids,
            )
            y_deq_w4a16 = deq_w4a16_layer(
                x,
                position_embeddings=None,
                attention_mask=causal_mask,
                position_ids=pos_ids,
            )
            y_bf16 = bf16_ref_layer(
                x,
                position_embeddings=None,
                attention_mask=causal_mask,
                position_ids=pos_ids,
            )

            # Verify zero autograd overhead when x.requires_grad is False!
            self.assertIsNone(y_nv.grad_fn)

        cos_attn_deq = _cosine_sim(attn_nv, attn_deq)
        cos_attn_bf16 = _cosine_sim(attn_nv, attn_bf16)
        cos_layer_deq_w4a4 = _cosine_sim(y_nv, y_deq_w4a4)
        cos_layer_deq_w4a16 = _cosine_sim(y_nv, y_deq_w4a16)
        cos_layer_bf16 = _cosine_sim(y_nv, y_bf16)
        cos_delta_deq_w4a4 = _cosine_sim(y_nv - x, y_deq_w4a4 - x)
        cos_delta_deq_w4a16 = _cosine_sim(y_nv - x, y_deq_w4a16 - x)
        cos_delta_bf16 = _cosine_sim(y_nv - x, y_bf16 - x)

        self.assertGreaterEqual(cos_attn_deq, 0.9999)
        self.assertGreaterEqual(cos_layer_deq_w4a4, 0.999)
        self.assertGreaterEqual(cos_layer_deq_w4a16, 0.999)
        self.assertGreaterEqual(cos_delta_deq_w4a4, 0.999)
        self.assertGreaterEqual(cos_delta_deq_w4a16, 0.999)
        self.assertGreaterEqual(cos_layer_bf16, 0.995)
        self.assertGreaterEqual(cos_delta_bf16, 0.995)

        _VERIFICATION_METRICS["layer3_forward_parity"] = {
            "seq_len": seq_len,
            "self_attn_cosine_vs_exact_nvfp4_dequant": round(cos_attn_deq, 7),
            "self_attn_cosine_vs_bf16_shard": round(cos_attn_bf16, 7),
            "full_layer3_cosine_vs_exact_w4a4_dequant": round(cos_layer_deq_w4a4, 7),
            "full_layer3_cosine_vs_exact_w4a16_dequant": round(cos_layer_deq_w4a16, 7),
            "full_layer3_cosine_vs_bf16_shard": round(cos_layer_bf16, 7),
            "residual_delta_cosine_vs_exact_w4a4_dequant": round(
                cos_delta_deq_w4a4, 7
            ),
            "residual_delta_cosine_vs_exact_w4a16_dequant": round(
                cos_delta_deq_w4a16, 7
            ),
            "residual_delta_cosine_vs_bf16_shard": round(cos_delta_bf16, 7),
            "full_layer3_rel_l2_vs_exact_w4a4_dequant": round(
                _rel_l2(y_nv, y_deq_w4a4), 6
            ),
            "full_layer3_rel_l2_vs_bf16_shard": round(_rel_l2(y_nv, y_bf16), 6),
        }

        # Free BF16 reference shard before autograd transient VRAM measurement
        del bf16_ref_layer, deq_w4a4_layer
        _cleanup_cuda()

        # --- Chunked-Dequant Autograd Verification (Marlin W4A16 + Cutlass W4A4 + Trainable Router) ---
        class _DummyTrainableRouterAttn(nn.Module):
            """Attaches a trainable GQA head-gate adapter inside Global NoPE Layer 3."""

            def __init__(self, base_attn: nn.Module) -> None:
                super().__init__()
                self.base_attn = base_attn
                self.router_proj = nn.Linear(
                    128, 32, bias=True, device=device, dtype=torch.bfloat16
                )
                nn.init.zeros_(self.router_proj.weight)
                nn.init.zeros_(self.router_proj.bias)

            def forward(self, hidden_states: torch.Tensor, **kwargs: Any):
                out, weights = self.base_attn(hidden_states, **kwargs)
                # Differentiable router modulation driven by post-qk_norm query summary
                q_probe = self.base_attn.qk_norm(
                    self.base_attn.q_proj(hidden_states).view(
                        hidden_states.shape[0], hidden_states.shape[1], 32, 128
                    )
                )
                head_scale = torch.sigmoid(
                    self.router_proj(q_probe.mean(dim=2))
                ).unsqueeze(-1)  # [B, S, 32, 1]
                out_view = out.view(
                    hidden_states.shape[0], hidden_states.shape[1], 32, -1
                )
                # Modulate before residual norm so gradients flow through both router AND frozen NVFP4 projections!
                modulated = (out_view * (0.5 + head_scale)).reshape_as(out)
                return modulated, weights

        orig_param_bytes = sum(p.nbytes for p in nvfp4_layer.parameters())
        bf16_linear_weights_before = [
            n
            for n, m in nvfp4_layer.named_modules()
            if isinstance(m, FrozenNVFP4Linear) and m.weight.dtype == torch.bfloat16
        ]
        self.assertEqual(len(bf16_linear_weights_before), 0)

        nv_router = _DummyTrainableRouterAttn(nvfp4_layer.self_attn)
        deq_router = _DummyTrainableRouterAttn(deq_w4a16_layer.self_attn)
        with torch.no_grad():
            deq_router.router_proj.weight.copy_(nv_router.router_proj.weight)
            deq_router.router_proj.bias.copy_(nv_router.router_proj.bias)

        nvfp4_layer.self_attn = nv_router
        deq_w4a16_layer.self_attn = deq_router

        target = torch.randn_like(x)
        # Warmup once so cuBLAS workspace is initialized prior to measuring transient dequant buffer!
        x_warm = x.detach().clone().requires_grad_(True)
        out_warm = nvfp4_layer(
            x_warm,
            position_embeddings=None,
            attention_mask=causal_mask,
            position_ids=pos_ids,
        )
        F.mse_loss(out_warm.float(), target.float()).backward()
        nv_router.zero_grad(set_to_none=True)
        del x_warm, out_warm
        torch.cuda.synchronize()

        # Measure peak transient backward memory strictly on a large Cutlass W4A4 MLP projection (down_proj [6656, 19968])
        # and Marlin W4A16 attention projection (o_proj [6656, 4096])!
        x_mlp = torch.randn(
            512, 19968, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        y_mlp = nvfp4_layer.mlp.down_proj(x_mlp)
        g_mlp = torch.randn_like(y_mlp)
        torch.cuda.synchronize()
        base_mem_cutlass = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        y_mlp.backward(g_mlp)
        torch.cuda.synchronize()
        assert x_mlp.grad is not None
        cutlass_transient_mib = (
            torch.cuda.max_memory_allocated(device)
            - base_mem_cutlass
            - x_mlp.grad.nbytes
        ) / float(1024**2)
        del x_mlp, y_mlp, g_mlp

        x_mar = torch.randn(
            512, 4096, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        y_mar = nv_router.base_attn.o_proj(x_mar)
        g_mar = torch.randn_like(y_mar)
        torch.cuda.synchronize()
        base_mem_marlin = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        y_mar.backward(g_mar)
        torch.cuda.synchronize()
        assert x_mar.grad is not None
        marlin_transient_mib = (
            torch.cuda.max_memory_allocated(device)
            - base_mem_marlin
            - x_mar.grad.nbytes
        ) / float(1024**2)
        del x_mar, y_mar, g_mar

        self.assertLess(cutlass_transient_mib, 25.0)
        self.assertLess(marlin_transient_mib, 25.0)

        # Full decoder layer backward parity (x.grad + router_proj.weight.grad) vs exact BF16 dequant reference!
        x_nv = x.detach().clone().requires_grad_(True)
        out_nv = nvfp4_layer(
            x_nv,
            position_embeddings=None,
            attention_mask=causal_mask,
            position_ids=pos_ids,
        )
        loss_nv = F.mse_loss(out_nv.float(), target.float())
        loss_nv.backward()

        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = deq_w4a16_layer(
            x_ref,
            position_embeddings=None,
            attention_mask=causal_mask,
            position_ids=pos_ids,
        )
        loss_ref = F.mse_loss(out_ref.float(), target.float())
        loss_ref.backward()

        assert x_nv.grad is not None and x_ref.grad is not None
        assert (
            nv_router.router_proj.weight.grad is not None
            and deq_router.router_proj.weight.grad is not None
        )
        self.assertTrue(bool(torch.isfinite(x_nv.grad).all().item()))
        self.assertTrue(
            bool(torch.isfinite(nv_router.router_proj.weight.grad).all().item())
        )
        self.assertGreater(float(nv_router.router_proj.weight.grad.norm().item()), 0.0)

        cos_grad_x = _cosine_sim(x_nv.grad, x_ref.grad)
        cos_grad_router = _cosine_sim(
            nv_router.router_proj.weight.grad, deq_router.router_proj.weight.grad
        )
        self.assertGreaterEqual(cos_grad_x, 0.998)
        self.assertGreaterEqual(cos_grad_router, 0.998)

        # Verify ZERO permanent BF16 copies were created on FrozenNVFP4Linear modules!
        nvfp4_only_bytes_after = sum(
            p.nbytes
            for n, p in nvfp4_layer.named_parameters()
            if "router_proj" not in n
        )
        self.assertEqual(nvfp4_only_bytes_after, orig_param_bytes)

        _VERIFICATION_METRICS["chunked_autograd_backward"] = {
            "grad_x_cosine_vs_exact_dequant": round(cos_grad_x, 7),
            "router_weight_grad_cosine_vs_exact_dequant": round(cos_grad_router, 7),
            "grad_x_finite": True,
            "router_grad_norm": round(
                float(nv_router.router_proj.weight.grad.float().norm().item()), 6
            ),
            "cutlass_down_proj_transient_mib": round(cutlass_transient_mib, 3),
            "marlin_o_proj_transient_mib": round(marlin_transient_mib, 3),
            "permanent_bf16_weight_copies": 0,
        }

        del nvfp4_layer, deq_w4a16_layer, nv_router, deq_router, x_nv, x_ref
        _cleanup_cuda()

    def test_04_full_52_layer_nvfp4_vram_hooks_softcap_and_greedy_generation(
        self,
    ) -> None:
        if not Path(DEFAULT_NVFP4_CHECKPOINT).is_dir():
            self.skipTest(
                f"Live NVFP4 checkpoint not mounted at {DEFAULT_NVFP4_CHECKPOINT}; set MUSE_NVFP4_MODEL_PATH to run."
            )
        _cleanup_cuda()
        torch.cuda.reset_peak_memory_stats()

        t_load_0 = time.perf_counter()
        model = MuseGlimmerNVFP4CausalLM.from_pretrained(
            DEFAULT_NVFP4_CHECKPOINT,
            device="cuda",
            mlp_mode="w4a4",
        )
        torch.cuda.synchronize()
        load_sec = time.perf_counter() - t_load_0

        mem = model.memory_report()
        self.assertLessEqual(
            mem.parameter_gib,
            15.0,
            f"Expected <= 15.0 GiB text-only parameter footprint, got {mem.parameter_gib:.3f} GiB",
        )
        self.assertLessEqual(
            mem.cuda_allocated_gib,
            15.2,
            f"Expected <= 15.2 GiB allocated VRAM after load, got {mem.cuda_allocated_gib:.3f} GiB",
        )

        # 1. Verify 512-token chunked softcapped lm_head parity & autograd across >2 chunks (S=1050)
        h_test = (
            torch.randn(1, 1050, 6656, device="cuda", dtype=torch.bfloat16) * 0.1
        ).requires_grad_(True)
        z_chunked = chunked_softcapped_lm_head(
            h_test,
            model.lm_head,
            chunk_size=512,
            output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
            final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
        )
        with torch.no_grad():
            z_direct = apply_logit_softcap(
                model.lm_head(h_test.detach()),
                output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
                final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
            )
        softcap_max_diff = float(
            (z_chunked.detach().float() - z_direct.float()).abs().max().item()
        )
        softcap_cos = _cosine_sim(z_chunked.detach(), z_direct)
        # Marlin split-K tiling differs by at most 1 BF16 ULP (~0.00195) between M=512 and M=1050.
        self.assertLessEqual(softcap_max_diff, 0.01)
        self.assertGreaterEqual(softcap_cos, 0.999999)
        self.assertLessEqual(float(z_chunked.detach().abs().max().item()), 20.0001)

        # Verify softcapped KL loss backward produces finite grad_h without materializing full [1050, 202048]
        del z_chunked, z_direct
        h_teacher = (h_test.detach() + 0.01 * torch.randn_like(h_test.detach()))
        kl_val = chunked_softcapped_kl_loss(
            h_test, h_teacher, model.lm_head, chunk_size=512, beta_reverse=0.3
        )
        kl_val.backward()
        assert h_test.grad is not None
        self.assertTrue(bool(torch.isfinite(h_test.grad).all().item()))
        del h_test, h_teacher, kl_val
        _cleanup_cuda()

        # 2. Verify 13 Global NoPE replacement & hook API (and SWA-2048 protection!)
        with self.assertRaises(ValueError):
            model.replace_global_nope_attention(
                lambda idx, orig: orig, layer_indices=[0]
            )

        swa_ids_before = {
            idx: id(model.layers[idx].self_attn) for idx in SLIDING_ROPE_LAYER_INDICES
        }
        global_ids_before = {
            idx: id(model.layers[idx].self_attn) for idx in GLOBAL_NOPE_LAYER_INDICES
        }

        visited_global_layers: list[int] = []

        class _PassthroughGlobalWrapper(nn.Module):
            def __init__(self, layer_idx: int, orig_attn: nn.Module) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.orig_attn = orig_attn

            def forward(self, *args: Any, **kwargs: Any):
                visited_global_layers.append(self.layer_idx)
                # Confirm Global NoPE invariant: position_embeddings must always be None!
                assert kwargs.get("position_embeddings", None) is None
                return self.orig_attn(*args, **kwargs)

        installed = model.replace_global_nope_attention(
            lambda idx, orig: _PassthroughGlobalWrapper(idx, orig)
        )
        self.assertEqual(tuple(sorted(installed.keys())), GLOBAL_NOPE_LAYER_INDICES)
        for idx in SLIDING_ROPE_LAYER_INDICES:
            self.assertEqual(id(model.layers[idx].self_attn), swa_ids_before[idx])

        tokenizer = load_tokenizer(DEFAULT_NVFP4_CHECKPOINT)

        # Quick 1-step forward check while wrapper is installed
        probe_ids = tokenizer.encode("Hello world", return_tensors="pt").to("cuda")
        with torch.no_grad():
            _ = model(input_ids=probe_ids, logits_to_keep=1)
        self.assertEqual(tuple(visited_global_layers), GLOBAL_NOPE_LAYER_INDICES)

        # Restore original dense Global NoPE attention modules cleanly
        model.restore_global_nope_attention()
        for idx in GLOBAL_NOPE_LAYER_INDICES:
            self.assertEqual(id(model.layers[idx].self_attn), global_ids_before[idx])

        # 3. Live Coherent Greedy Generation on Math & Coding Prompts!
        math_prompt = (
            "Compute 17 * 23 step by step. Final answer: 17 * 23 ="
        )
        math_in = tokenizer.encode(math_prompt, return_tensors="pt").to("cuda")
        t_gen0 = time.perf_counter()
        math_out_ids = model.generate_greedy(math_in, max_new_tokens=32)
        torch.cuda.synchronize()
        math_gen_sec = time.perf_counter() - t_gen0
        math_completion = tokenizer.decode(
            math_out_ids[0, math_in.shape[1] :], skip_special_tokens=True
        )

        code_prompt = (
            "Complete the Python function:\n```python\ndef factorial(n: int) -> int:\n"
            "    if n <= 1:\n        return 1\n"
        )
        code_in = tokenizer.encode(code_prompt, return_tensors="pt").to("cuda")
        t_gen1 = time.perf_counter()
        code_out_ids = model.generate_greedy(code_in, max_new_tokens=32)
        torch.cuda.synchronize()
        code_gen_sec = time.perf_counter() - t_gen1
        code_completion = tokenizer.decode(
            code_out_ids[0, code_in.shape[1] :], skip_special_tokens=True
        )

        self.assertIn(
            "391",
            math_completion,
            f"Expected '391' in greedy math output, got: {math_completion!r}",
        )
        self.assertIn(
            "return",
            code_completion,
            f"Expected 'return' in greedy Python completion, got: {code_completion!r}",
        )

        total_gen_tokens = int(
            (math_out_ids.shape[1] - math_in.shape[1])
            + (code_out_ids.shape[1] - code_in.shape[1])
        )
        gen_tok_per_s = total_gen_tokens / max(1e-6, math_gen_sec + code_gen_sec)

        _VERIFICATION_METRICS["full_52_layer_model"] = {
            "load_time_seconds": round(load_sec, 3),
            "parameter_vram_gib": round(mem.parameter_gib, 4),
            "loaded_cuda_allocated_gib": round(mem.cuda_allocated_gib, 4),
            "loaded_cuda_reserved_gib": round(mem.cuda_reserved_gib, 4),
            "softcapped_lm_head_chunk512_max_diff": softcap_max_diff,
            "global_nope_hook_and_restore_verified": True,
            "swa_39_layers_untouched_verified": True,
            "greedy_decode_tok_per_sec": round(gen_tok_per_s, 2),
            "math_prompt": math_prompt,
            "math_greedy_completion": math_completion,
            "code_prompt": code_prompt,
            "code_greedy_completion": code_completion,
        }

        del model
        _cleanup_cuda()


if __name__ == "__main__":
    unittest.main()
