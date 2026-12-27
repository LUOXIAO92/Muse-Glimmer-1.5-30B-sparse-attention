"""Unit & public-release hygiene tests for Phase-2 BF16 Global-NoPE QKV(/O) LoRA + H-NSAR joint trainer.

Operational invariants:
1. Strictly read-only inside the repository (`git status` stays 100% clean; temporary outputs
   live exclusively under `tempfile.TemporaryDirectory()`).
2. Peak CUDA VRAM stays strictly `<= 2.0 GiB` (uses tiny synthetic `MuseGlimmerTextConfig`
   models and temporary synthetic indexed safetensors shards; never loads the 30B base model).
3. Verifies:
   - Synthetic indexed safetensors `from_pretrained` read-only loader parity;
   - Step-0 bit-for-bit dense identity (`lora_B == 0` -> student == teacher);
   - Exact O(1)-VRAM `chunked_softcapped_full_kl_loss` value & gradient parity;
   - Non-zero finite gradient flow into BOTH `q/k/v/o` LoRA weights (`lora_A` & `lora_B`)
     AND `H-NSAR` routers (`attn_gate`, `cmp_branch`, `fusion`) with `use_reentrant=False`
     per-layer checkpointing while 100% of base BF16 weights stay frozen (`grad is None`);
   - Loss decrease over synthetic multi-budget joint training steps;
   - 100% self-replay trajectory generation via `DynamicCache` across all 4 families;
   - BF16 safetensors export/load round-trip + `vllm_plugin` LoRA residual parity (TP=1 & TP=2)
     and real CUDA Graph capture & replay;
   - Deterministic Colab `.ipynb` notebook builder schema, AST syntax, and zero-leak hygiene.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file as save_safetensors_file  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention.hnsar_attention import (  # noqa: E402
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    HNSARConfig,
)
from muse_sparse.replay.train_bf16_lora_hnsar_joint import (  # noqa: E402
    BF16JointLoRAHNSARTrainer,
    BF16SelfReplayGenerator,
    JOINT_SELF_REPLAY_FAMILIES,
    JointSelfReplayDataset,
    JointTrainConfig,
    capture_bf16_teacher_targets,
    evaluate_bf16_joint_smoke,
    export_joint_bf16_checkpoints,
    forward_bf16_student_joint_losses,
)
from muse_sparse.runtime.bf16_lora_model import (  # noqa: E402
    DEFAULT_LORA_TARGET_PROJECTIONS,
    GlobalNoPELoRAConfig,
    GlobalNoPELoRALinear,
    MuseGlimmerBF16LoRACausalLM,
    chunked_softcapped_full_kl_loss,
    make_tiny_muse_glimmer_text_config,
)
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BF16_MODEL_PATH,
    assert_not_inside_readonly_models,
)
from muse_sparse.runtime.nvfp4_model import apply_logit_softcap  # noqa: E402
from muse_sparse.serving import (  # noqa: E402
    GlobalNoPELoRAServingPack,
    SparseServingConfig,
    load_global_nope_lora_serving_pack,
    reset_vllm_lora_pack_cache,
)

# Hex-encoded forbidden personal/workstation tokens (zero raw literals in test source):
_FORBIDDEN_HEX_PATTERNS: tuple[tuple[str, str], ...] = (
    ("owner_username", "6c756f7869616f"),
    ("home_dir_prefix", "2f686f6d652f"),
    ("local_disk_mount", "7669727475616c4469736b"),
    ("mnt_mount_prefix", "2f6d6e742f"),
    ("local_conda_dir", "6d696e69636f6e6461"),
    ("local_conda_env_name", "7079332e3134"),
    ("agent_dot_dir", "2e67656d696e69"),
    ("agent_cli_name", "616e746967726176697479"),
    ("harness_worktree_dir", "2e67726170687472616a"),
    ("wsl_uppercase", "57534c"),
)


class _TinyWordTokenizer:
    """Deterministic lightweight tokenizer for synthetic self-replay unit tests."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        for word in text.split():
            h = int(hashlib.blake2b(word.encode("utf-8"), digest_size=4).hexdigest(), 16)
            tokens.append(4 + (h % (self.vocab_size - 4)))
        return tokens if tokens else [4]


def _make_tiny_joint_model(
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 202625,
) -> MuseGlimmerBF16LoRACausalLM:
    cfg = make_tiny_muse_glimmer_text_config(
        num_hidden_layers=8,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=512,
        sliding_window=64,
        attn_implementation="sdpa",
    )
    lora_cfg = GlobalNoPELoRAConfig(
        rank=rank,
        alpha=alpha,
        target_projections=DEFAULT_LORA_TARGET_PROJECTIONS,
    )
    hnsar_cfg = HNSARConfig(
        hidden_size=cfg.hidden_size,
        num_qo_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        gate_dim=16,
        base_block_size=64,
        budget_cap=64,
        fusion_mode="online_lse",
        prefill_backend="reference",
        enable_router_ste=True,
    )
    return MuseGlimmerBF16LoRACausalLM.from_config(
        cfg,
        device=device,
        dtype=dtype,
        seed=seed,
        lm_head_chunk_size=32,
        mlp_token_chunk=64,
        lora_config=lora_cfg,
        hnsar_config=hnsar_cfg,
    )


def _load_notebook_builder_module() -> object:
    script_path = REPO_ROOT / "scripts" / "build_colab_joint_train_notebook.py"
    spec = importlib.util.spec_from_file_location(
        "build_colab_joint_train_notebook", str(script_path)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBF16LoRAHNSARJoint(unittest.TestCase):
    """Comprehensive tests for BF16 loader, Global-NoPE LoRA + H-NSAR trainer, vLLM bridge & Colab notebooks."""

    def tearDown(self) -> None:
        reset_vllm_lora_pack_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def test_01_step0_bit_exact_identity_and_layer_scoping(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=8, alpha=16.0)
        self.assertEqual(model.global_nope_layers, (3, 7))
        self.assertEqual(model.sliding_rope_layers, (0, 1, 2, 4, 5, 6))
        model.assert_base_weights_frozen()

        # Verify SWA layers were NOT modified with LoRA and Global layers wrap ONLY Q/K/V/O:
        for l_swa in model.sliding_rope_layers:
            attn = model.layers[l_swa].self_attn
            for p_name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                self.assertNotIsInstance(getattr(attn, p_name), GlobalNoPELoRALinear)

        for l_glob in model.global_nope_layers:
            base_attn = model._dense_global_attentions[l_glob]
            for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(base_attn, p_name)
                self.assertIsInstance(mod, GlobalNoPELoRALinear)
                self.assertEqual(float(mod.lora_B.abs().max().item()), 0.0)
                self.assertFalse(mod.base_linear.weight.requires_grad)
                self.assertTrue(mod.lora_A.requires_grad)
                self.assertTrue(mod.lora_B.requires_grad)
            self.assertNotIsInstance(base_attn.gate_proj, GlobalNoPELoRALinear)

        # Attempting to inject LoRA into SWA layer 0 must be rejected transactionally:
        prev_mgr = model.lora_manager
        with self.assertRaises(ValueError):
            model.inject_global_nope_lora(
                GlobalNoPELoRAConfig(rank=4, layer_indices=(0, 3))
            )
        self.assertIs(model.lora_manager, prev_mgr)

        # Verify analytical 30B parameter budget matches ~0.04% of 30B:
        # 13 Global layers * r=16 on Q(6656->4096), K(6656->256), V(6656->256), O(4096->6656):
        full_30b_lora_params = 13 * 16 * (
            (6656 + 4096) + (6656 + 256) + (6656 + 256) + (4096 + 6656)
        )
        self.assertEqual(full_30b_lora_params, 7_348_224)
        self.assertEqual(
            full_30b_lora_params + EXPECTED_TOTAL_PARAMS_13_LAYERS, 13_636_064
        )

        # Step-0 exact bit-for-bit identity: lora_B == 0 -> dense+LoRA == dense Teacher!
        torch.manual_seed(1234)
        ids = torch.randint(4, model.config.vocab_size, (1, 128), device=dev)
        with torch.no_grad():
            model.set_teacher_mode()
            teacher_logits = model(input_ids=ids).logits
            model.set_lora_enabled(True)
            model.set_sparse_enabled(False)
            student_dense_step0_logits = model(input_ids=ids).logits
        assert teacher_logits is not None and student_dense_step0_logits is not None
        self.assertTrue(
            torch.equal(teacher_logits, student_dense_step0_logits),
            f"Step-0 dense LoRA max_abs_diff="
            f"{float((teacher_logits - student_dense_step0_logits).abs().max().item())}",
        )

        # Perturb lora_B -> student diverges when lora_enabled=True, restores bit-exact teacher when toggled off:
        assert model.lora_manager is not None
        with torch.no_grad():
            model.lora_manager.adapters[(3, "q_proj")].lora_B.fill_(0.05)
            model.set_lora_enabled(True)
            model.set_sparse_enabled(False)
            perturbed_logits = model(input_ids=ids).logits
            model.set_teacher_mode()
            restored_teacher_logits = model(input_ids=ids).logits
        assert perturbed_logits is not None and restored_teacher_logits is not None
        self.assertFalse(torch.equal(teacher_logits, perturbed_logits))
        self.assertTrue(torch.equal(teacher_logits, restored_teacher_logits))

    def test_02_chunked_softcapped_full_kl_exact_value_and_gradient_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(20262)
        hidden_dim, vocab_size, seq_len = 64, 192, 53
        lm_head = nn.Linear(hidden_dim, vocab_size, bias=False, device=dev, dtype=torch.bfloat16)
        for p in lm_head.parameters():
            p.requires_grad_(False)

        h_t = torch.randn((1, seq_len, hidden_dim), device=dev, dtype=torch.bfloat16)
        h_s_base = torch.randn((1, seq_len, hidden_dim), device=dev, dtype=torch.bfloat16)
        weights = torch.rand((1, seq_len), device=dev, dtype=torch.float32) + 0.25

        for temp, beta_rev in ((1.0, 0.0), (1.0, 0.4), (1.5, 0.0)):
            h_s_chunk = h_s_base.clone().detach().requires_grad_(True)
            h_s_ref = h_s_base.clone().detach().requires_grad_(True)

            loss_chunk = chunked_softcapped_full_kl_loss(
                student_hidden=h_s_chunk,
                teacher_hidden=h_t,
                lm_head=lm_head,
                chunk_size=17,
                temperature=temp,
                beta_reverse=beta_rev,
                token_weights=weights,
            )
            loss_chunk.backward()

            # Naive unchunked PyTorch autograd reference:
            z_s = apply_logit_softcap(lm_head(h_s_ref)).float()
            with torch.no_grad():
                z_t = apply_logit_softcap(lm_head(h_t)).float()
                log_pt = F.log_softmax(z_t / temp, dim=-1)
                pt = log_pt.exp()
            log_ps = F.log_softmax(z_s / temp, dim=-1)
            fwd_kl = (pt * (log_pt - log_ps)).sum(dim=-1)
            if beta_rev > 0.0:
                rev_kl = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
                kl_tok = ((1.0 - beta_rev) * fwd_kl + beta_rev * rev_kl) * (temp * temp)
            else:
                kl_tok = fwd_kl * (temp * temp)
            loss_ref = (kl_tok * weights).sum() / weights.sum()
            loss_ref.backward()

            self.assertAlmostEqual(
                float(loss_chunk.item()),
                float(loss_ref.item()),
                places=5,
                msg=f"KL value mismatch for T={temp}, beta_rev={beta_rev}",
            )
            assert h_s_chunk.grad is not None and h_s_ref.grad is not None
            grad_cos = float(
                F.cosine_similarity(
                    h_s_chunk.grad.float().reshape(1, -1),
                    h_s_ref.grad.float().reshape(1, -1),
                ).item()
            )
            self.assertGreater(grad_cos, 0.99999)
            self.assertLess(
                float((h_s_chunk.grad.float() - h_s_ref.grad.float()).abs().max().item()),
                2e-4,
            )

    def test_03_gradient_flow_into_lora_and_hnsar_with_frozen_bf16_base(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=4, alpha=8.0)

        torch.manual_seed(777)
        ids = torch.randint(4, model.config.vocab_size, (1, 192), device=dev)
        sample_ds = JointSelfReplayDataset.from_sequences([ids[0].cpu()])
        cfg = JointTrainConfig(
            num_steps=2,
            budgets=(64,),
            lora_lr=5e-3,
            attngate_lr=5e-3,
            hnsar_lr=5e-3,
            max_seq_len=192,
            max_kl_tokens=192,
            max_layer_align_tokens=128,
            max_router_qblocks=3,
            kl_chunk_size=32,
            mlp_token_chunk=64,
            gradient_checkpointing=True,
            prefill_backend="reference",
        )
        trainer = BF16JointLoRAHNSARTrainer(model, cfg)

        # Step 0 updates lora_B from zero -> non-zero so step 1 flows gradients into BOTH lora_A & lora_B:
        trainer.train_step([sample_ds[0]], step_idx=0, active_budget=64)

        # Step 1 manual forward+backward inspection BEFORE optimizer.zero_grad:
        trainer.optimizer.zero_grad(set_to_none=True)
        teacher_targets = capture_bf16_teacher_targets(
            model=model,
            input_ids_2d=ids,
            active_budget=64,
            max_kl_tokens=192,
            max_layer_align_tokens=128,
            max_router_qblocks=3,
            teacher_prefill_chunk_size=96,
        )
        loss, metrics = forward_bf16_student_joint_losses(
            model=model,
            input_ids_2d=ids,
            teacher_targets=teacher_targets,
            active_budget=64,
            prefill_backend="reference",
            kl_chunk_size=32,
            gradient_checkpointing=True,
            mlp_token_chunk=64,
        )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()

        # 1. Every LoRA lora_A and lora_B on every Global NoPE projection must have finite non-zero grad:
        assert model.lora_manager is not None
        for (l_idx, proj_name), mod in model.lora_manager.adapters.items():
            for tag, p in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                self.assertIsNotNone(p.grad, f"Missing grad on L{l_idx}.{proj_name}.{tag}")
                assert p.grad is not None
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                self.assertGreater(
                    float(p.grad.abs().max().item()),
                    0.0,
                    f"Zero grad on L{l_idx}.{proj_name}.{tag}",
                )

        # 2. H-NSAR attn_gate, cmp_branch, and fusion must all receive finite non-zero grads:
        assert model.hnsar_cores is not None
        for l_idx in model.global_nope_layers:
            core = model.hnsar_cores[str(l_idx)]
            for sub_name in ("attn_gate", "cmp_branch", "fusion"):
                sub_mod = getattr(core, sub_name)
                max_g = max(
                    float(p.grad.abs().max().item()) if p.grad is not None else 0.0
                    for p in sub_mod.parameters()
                )
                self.assertGreater(
                    max_g,
                    0.0,
                    f"Expected non-zero gradient on H-NSAR L{l_idx}.{sub_name}",
                )

        # 3. 100% of frozen base BF16 weights must have requires_grad=False AND grad is None:
        trainable_ptrs = {p.data_ptr() for p in model.trainable_parameters()}
        for name, p in model.named_parameters():
            if p.data_ptr() not in trainable_ptrs:
                self.assertFalse(p.requires_grad, f"Base param became trainable: {name}")
                self.assertIsNone(p.grad, f"Base param unexpectedly accumulated grad: {name}")

        self.assertGreater(metrics["total_loss"], 0.0)

    def test_04_loss_decreases_over_4_synthetic_joint_steps_and_smoke_eval(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        model = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=4, alpha=8.0, seed=42)
        torch.manual_seed(99)
        seq = torch.randint(4, model.config.vocab_size, (192,))
        dataset = JointSelfReplayDataset.from_sequences([seq])

        cfg = JointTrainConfig(
            num_steps=6,
            budgets=(64, 64),
            lora_lr=3e-3,
            attngate_lr=5e-3,
            hnsar_lr=5e-3,
            warmup_steps=1,
            max_seq_len=192,
            max_kl_tokens=192,
            max_layer_align_tokens=128,
            max_router_qblocks=3,
            kl_chunk_size=32,
            mlp_token_chunk=64,
            gradient_checkpointing=True,
            prefill_backend="reference",
            vram_limit_gib=2.0,
            save_every=0,
            log_every=10,
        )
        trainer = BF16JointLoRAHNSARTrainer(model, cfg)
        out = trainer.train(dataset)
        summary = out["summary"]
        self.assertEqual(len(summary["history"]), 6)
        self.assertLess(
            summary["final_loss"],
            summary["initial_loss"],
            f"Expected joint loss decrease over 6 steps: {summary['initial_loss']} -> {summary['final_loss']}",
        )
        if dev.type == "cuda":
            self.assertLess(summary["max_peak_vram_gib"], 2.0)

        eval_res = evaluate_bf16_joint_smoke(
            model=model,
            dataset=dataset,
            budgets=(64,),
            max_samples=1,
            max_seq_len=192,
            kl_chunk_size=32,
            prefill_backend="reference",
        )
        self.assertIn("64", eval_res["budgets"])
        self.assertGreaterEqual(eval_res["budgets"]["64"]["mean_softcapped_full_kl"], 0.0)

    def test_05_safetensors_export_roundtrip_from_pretrained_and_vllm_bridge_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=4, alpha=8.0, seed=2026)

        # Populate non-zero LoRA weights so residuals are genuinely tested:
        assert model.lora_manager is not None
        torch.manual_seed(555)
        with torch.no_grad():
            for mod in model.lora_manager.adapters.values():
                mod.lora_A.normal_(mean=0.0, std=0.05)
                mod.lora_B.normal_(mean=0.0, std=0.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            export_res = export_joint_bf16_checkpoints(
                model,
                tmp / "export",
                training_summary={"steps": 4},
            )
            lora_path = Path(export_res["lora_path"])
            router_path = Path(export_res["router_path"])
            manifest_path = Path(export_res["manifest_path"])
            self.assertTrue(lora_path.is_file())
            self.assertTrue(router_path.is_file())
            self.assertTrue(manifest_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                hashlib.sha256(lora_path.read_bytes()).hexdigest(),
                manifest["lora"]["sha256"],
            )
            self.assertEqual(
                hashlib.sha256(router_path.read_bytes()).hexdigest(),
                manifest["hnsar_routers"]["sha256"],
            )

            # Verify strictly BF16 storage in both safetensors checkpoints:
            with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
                self.assertEqual(len(list(sf.keys())), 2 * 4 * 2)  # 2 layers * 4 projs * {A,B}
                for k in sf.keys():
                    self.assertEqual(sf.get_tensor(k).dtype, torch.bfloat16)
            with safe_open(str(router_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    self.assertEqual(sf.get_tensor(k).dtype, torch.bfloat16)

            # Round-trip load LoRA into fresh model with identical base weights -> parity cos > 0.99999:
            model_rt = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=4, alpha=8.0, seed=2026)
            assert model_rt.lora_manager is not None
            model_rt.lora_manager.load_safetensors(lora_path)
            ids = torch.randint(4, model.config.vocab_size, (1, 96), device=dev)
            with torch.no_grad():
                model.set_lora_enabled(True)
                model.set_sparse_enabled(False)
                model_rt.set_lora_enabled(True)
                model_rt.set_sparse_enabled(False)
                out_orig = model(input_ids=ids).logits
                out_rt = model_rt(input_ids=ids).logits
            assert out_orig is not None and out_rt is not None
            cos_rt = float(
                F.cosine_similarity(
                    out_orig.float().reshape(1, -1), out_rt.float().reshape(1, -1)
                ).item()
            )
            self.assertGreater(cos_rt, 0.99999)

            # Verify SparseServingConfig parses MUSE_SPARSE_LORA_PATH:
            cfg_no_lora = SparseServingConfig.from_env({"MUSE_SPARSE_ENABLE": "1"})
            self.assertIsNone(cfg_no_lora.lora_path)
            cfg_with_lora = SparseServingConfig.from_env(
                {
                    "MUSE_SPARSE_ENABLE": "1",
                    "MUSE_SPARSE_LORA_PATH": str(lora_path),
                }
            )
            self.assertEqual(cfg_with_lora.lora_path, lora_path)

            # Verify vLLM serving bridge LoRA residual parity against GlobalNoPELoRALinear:
            pack = load_global_nope_lora_serving_pack(
                lora_path, device=dev, dtype=torch.bfloat16, tp_size=1, tp_rank=0
            )
            self.assertIsNone(pack.get_layer(0))  # SWA layer absent
            layer3_pack = pack.get_layer(3)
            self.assertIsNotNone(layer3_pack)
            assert layer3_pack is not None

            base_attn3 = model._dense_global_attentions[3]
            h_in = torch.randn((16, model.config.hidden_size), device=dev, dtype=torch.bfloat16)
            attn_in = torch.randn(
                (16, model.config.num_attention_heads * model.config.head_dim),
                device=dev,
                dtype=torch.bfloat16,
            )
            with torch.no_grad():
                q_base = base_attn3.q_proj.base_linear(h_in)
                k_base = base_attn3.k_proj.base_linear(h_in)
                v_base = base_attn3.v_proj.base_linear(h_in)
                o_base = base_attn3.o_proj.base_linear(attn_in)

                q_ref = base_attn3.q_proj(h_in)
                k_ref = base_attn3.k_proj(h_in)
                v_ref = base_attn3.v_proj(h_in)
                o_ref = base_attn3.o_proj(attn_in)

                q_vllm, k_vllm, v_vllm = layer3_pack.apply_qkv(h_in, q_base, k_base, v_base)
                o_vllm = layer3_pack.apply_o(attn_in, o_base)

            for name, ref_t, got_t in (
                ("q_proj", q_ref, q_vllm),
                ("k_proj", k_ref, k_vllm),
                ("v_proj", v_ref, v_vllm),
                ("o_proj", o_ref, o_vllm),
            ):
                cos = float(
                    F.cosine_similarity(
                        ref_t.float().reshape(1, -1), got_t.float().reshape(1, -1)
                    ).item()
                )
                self.assertGreater(cos, 0.9999, f"vLLM LoRA parity failed on {name}: cos={cos}")

            # Verify TP=2 sharding parity on Q/K/V/O:
            pack_tp0 = GlobalNoPELoRAServingPack.from_safetensors(
                lora_path, device=dev, dtype=torch.bfloat16, tp_size=2, tp_rank=0, total_num_kv_heads=2
            )
            pack_tp1 = GlobalNoPELoRAServingPack.from_safetensors(
                lora_path, device=dev, dtype=torch.bfloat16, tp_size=2, tp_rank=1, total_num_kv_heads=2
            )
            l3_r0 = pack_tp0.get_layer(3)
            l3_r1 = pack_tp1.get_layer(3)
            assert l3_r0 is not None and l3_r1 is not None
            q_half = q_base.shape[-1] // 2
            kv_half = k_base.shape[-1] // 2
            q0, k0, v0 = l3_r0.apply_qkv(h_in, q_base[:, :q_half], k_base[:, :kv_half], v_base[:, :kv_half])
            q1, k1, v1 = l3_r1.apply_qkv(h_in, q_base[:, q_half:], k_base[:, kv_half:], v_base[:, kv_half:])
            self.assertTrue(torch.allclose(torch.cat([q0, q1], dim=-1), q_vllm, atol=1e-2, rtol=1e-2))
            self.assertTrue(torch.allclose(torch.cat([k0, k1], dim=-1), k_vllm, atol=1e-2, rtol=1e-2))
            self.assertTrue(torch.allclose(torch.cat([v0, v1], dim=-1), v_vllm, atol=1e-2, rtol=1e-2))

            # Real CUDA Graph capture & replay compatibility check:
            if dev.type == "cuda":
                torch.cuda.synchronize()
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    q_cg, k_cg, v_cg = layer3_pack.apply_qkv(h_in, q_base, k_base, v_base)
                    o_cg = layer3_pack.apply_o(attn_in, o_base)
                cg.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.allclose(q_cg, q_vllm, atol=1e-3, rtol=1e-3))
                self.assertTrue(torch.allclose(o_cg, o_vllm, atol=1e-3, rtol=1e-3))

            # Verify vLLM `_patched_muse_glimmer_attention_forward` applies QKV LoRA BEFORE qk_norm & O LoRA AFTER o_proj:
            import muse_sparse.serving.vllm_plugin as vp_mod

            captured_qkv: dict[str, torch.Tensor] = {}

            class _FakeVLLMOp:
                def __call__(self, q3, k3, v3, g3, out3, name, kv_dep):
                    del g3, name, kv_dep
                    captured_qkv["q"] = q3.detach().clone()
                    captured_qkv["k"] = k3.detach().clone()
                    captured_qkv["v"] = v3.detach().clone()
                    out3.copy_(q3)

            class _FakeVLLMAttnBackend:
                forward_includes_kv_cache_update = True

            class _FakeVLLMAttnObj:
                per_layer_sliding_window = None
                attn_backend = _FakeVLLMAttnBackend()
                kv_sharing_target_layer_name = None
                use_direct_call = True
                layer_name = "model.layers.3.self_attn.attn"

            class _FakeMuseGlimmerAttention:
                def __init__(self) -> None:
                    self.layer_idx = 3
                    self.use_rope = False
                    self.use_qk_norm = True
                    self.use_output_gate = True
                    self.rotary_emb = None
                    self.head_dim = int(model.config.head_dim)
                    self.num_heads = int(model.config.num_attention_heads)
                    self.num_kv_heads = int(model.config.num_key_value_heads)
                    self.q_size = self.num_heads * self.head_dim
                    self.kv_size = self.num_kv_heads * self.head_dim
                    self.scale_query_by = float(model.config.qk_scale_factor)
                    self.qk_norm = base_attn3.qk_norm
                    self.attn = _FakeVLLMAttnObj()

                def qkv_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                    return (
                        torch.cat(
                            [
                                base_attn3.q_proj.base_linear(x),
                                base_attn3.k_proj.base_linear(x),
                                base_attn3.v_proj.base_linear(x),
                            ],
                            dim=-1,
                        ),
                        None,
                    )

                def output_gate_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                    return base_attn3.gate_proj(x), None

                def o_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                    return base_attn3.o_proj.base_linear(x), None

                def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
                    del positions, hidden_states
                    raise AssertionError("Global layer 3 should run patched forward")

            class _FakeMGMod:
                MuseGlimmerAttention = _FakeMuseGlimmerAttention

            vp_mod._patch_muse_glimmer_attention(_FakeMGMod)
            fake_attn = _FakeMuseGlimmerAttention()
            fake_positions = torch.arange(h_in.shape[0], device=dev)
            prev_cfg = vp_mod._ACTIVE_CONFIG
            try:
                vp_mod._ACTIVE_CONFIG = SparseServingConfig.from_env(
                    {
                        "MUSE_SPARSE_ENABLE": "1",
                        "MUSE_SPARSE_LORA_PATH": str(lora_path),
                    }
                )
                reset_vllm_lora_pack_cache()
                with mock.patch.object(
                    torch.ops.vllm,
                    "muse_global_sparse_attn_with_output",
                    new=_FakeVLLMOp(),
                    create=True,
                ):
                    patched_out = fake_attn.forward(fake_positions, h_in)
            finally:
                vp_mod._ACTIVE_CONFIG = prev_cfg
                reset_vllm_lora_pack_cache()

            # Compare captured post-qk_norm Q/K, V, and final output against reference GlobalNoPELoRALinear:
            with torch.no_grad():
                q_exp = (
                    base_attn3.qk_norm(q_ref.view(-1, fake_attn.head_dim))
                    .view(h_in.shape[0], fake_attn.num_heads, fake_attn.head_dim)
                    * fake_attn.scale_query_by
                ).to(torch.bfloat16)
                k_exp = base_attn3.qk_norm(k_ref.view(-1, fake_attn.head_dim)).view(
                    h_in.shape[0], fake_attn.num_kv_heads, fake_attn.head_dim
                ).to(torch.bfloat16)
                g_exp = torch.sigmoid(base_attn3.gate_proj(h_in))
                out_exp = base_attn3.o_proj(q_exp.reshape(h_in.shape[0], -1) * g_exp)

            self.assertGreater(
                float(
                    F.cosine_similarity(
                        q_exp.float().reshape(1, -1),
                        captured_qkv["q"].float().reshape(1, -1),
                    ).item()
                ),
                0.9999,
            )
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        k_exp.float().reshape(1, -1),
                        captured_qkv["k"].float().reshape(1, -1),
                    ).item()
                ),
                0.9999,
            )
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        out_exp.float().reshape(1, -1),
                        patched_out.float().reshape(1, -1),
                    ).item()
                ),
                0.9999,
            )

            # Verify read-only indexed safetensors `from_pretrained` loader round-trip on synthetic checkpoint:
            synth_ckpt = tmp / "synthetic_bf16_ckpt"
            synth_ckpt.mkdir(parents=True, exist_ok=True)
            cfg_dict = {
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": model.config.to_dict(),
            }
            (synth_ckpt / "config.json").write_text(
                json.dumps(cfg_dict, indent=2), encoding="utf-8"
            )
            sd_map: dict[str, torch.Tensor] = {
                "model.language_model.embed_tokens.weight": model.text_model.embed_tokens.weight.detach().cpu(),
                "model.language_model.norm.weight": model.text_model.norm.weight.detach().cpu(),
                "lm_head.weight": model.lm_head.weight.detach().cpu(),
            }
            for li in range(int(model.config.num_hidden_layers)):
                lyr = model.layers[li]
                base_a = (
                    model._dense_global_attentions[li]
                    if li in model._dense_global_attentions
                    else lyr.self_attn
                )
                p = f"model.language_model.layers.{li}"
                for pn in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
                    mod_p = getattr(base_a, pn)
                    w = (
                        mod_p.base_linear.weight
                        if isinstance(mod_p, GlobalNoPELoRALinear)
                        else mod_p.weight
                    )
                    sd_map[f"{p}.self_attn.{pn}.weight"] = w.detach().cpu()
                for pn in ("gate_proj", "up_proj", "down_proj"):
                    sd_map[f"{p}.mlp.{pn}.weight"] = getattr(lyr.mlp, pn).weight.detach().cpu()
                for nn_m in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                ):
                    sd_map[f"{p}.{nn_m}.weight"] = getattr(lyr, nn_m).weight.detach().cpu()

            shard_name = "model-00001-of-00001.safetensors"
            save_safetensors_file(sd_map, str(synth_ckpt / shard_name))
            (synth_ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in sd_map}}, indent=2),
                encoding="utf-8",
            )

            loaded_bf16 = MuseGlimmerBF16LoRACausalLM.from_pretrained(
                checkpoint_dir=synth_ckpt, device=dev, dtype=torch.bfloat16
            )
            with torch.no_grad():
                model.set_teacher_mode()
                ref_dense = model(input_ids=ids).logits
                got_dense = loaded_bf16(input_ids=ids).logits
            assert ref_dense is not None and got_dense is not None
            self.assertTrue(torch.equal(ref_dense, got_dense))

    def test_06_bf16_self_replay_generator_and_readonly_protection(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _make_tiny_joint_model(dev, dtype=torch.bfloat16, rank=4, alpha=8.0, seed=101)
        tok = _TinyWordTokenizer(vocab_size=int(model.config.vocab_size))
        gen = BF16SelfReplayGenerator(
            model=model,
            tokenizer=tok,
            prefill_chunk_size=64,
            temperature=0.8,
        )

        # Read-only base model protection guard:
        with self.assertRaises(PermissionError):
            assert_not_inside_readonly_models(
                Path(DEFAULT_BF16_MODEL_PATH) / "should_never_write.safetensors"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "replay"
            manifest = gen.generate_and_save_corpus(
                output_dir=out_dir,
                seq_lens=(192,),
                samples_per_family_per_bucket=1,
                filler_passages=2,
                filler_passage_tokens=32,
                seed=2026,
            )
            self.assertEqual(manifest["total_samples"], len(JOINT_SELF_REPLAY_FAMILIES))
            ds = JointSelfReplayDataset.from_manifest(
                out_dir / "bf16_self_replay_manifest.json"
            )
            self.assertEqual(len(ds), len(JOINT_SELF_REPLAY_FAMILIES))
            fams = {ds[i].family for i in range(len(ds))}
            self.assertEqual(fams, set(JOINT_SELF_REPLAY_FAMILIES))
            for i in range(len(ds)):
                s = ds[i]
                self.assertGreater(s.seq_len, 64)
                self.assertEqual(s.input_ids.shape, s.loss_mask.shape)
                self.assertGreater(int(s.loss_mask.sum().item()), 0)

    def test_07_colab_ipynb_builder_validity_determinism_and_zero_leaks(self) -> None:
        builder = _load_notebook_builder_module()
        forbidden = [
            (label, bytes.fromhex(hx).decode("utf-8"))
            for label, hx in _FORBIDDEN_HEX_PATTERNS
        ]
        secret_rx = re.compile(
            r"(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = Path(tmpdir) / "run_a"
            dir_b = Path(tmpdir) / "run_b"
            written_a = builder.write_colab_notebooks(dir_a)
            written_b = builder.write_colab_notebooks(dir_b)
            self.assertEqual(
                tuple(sorted(written_a.keys())),
                tuple(sorted(builder.NOTEBOOK_FILENAMES)),
            )

            for fname in builder.NOTEBOOK_FILENAMES:
                raw_a = (dir_a / fname).read_text(encoding="utf-8")
                raw_b = (dir_b / fname).read_text(encoding="utf-8")
                self.assertEqual(raw_a, raw_b, f"Non-deterministic notebook output for {fname}")

                # Check committed notebook matches generated output byte-for-byte:
                committed = REPO_ROOT / "notebooks" / fname
                self.assertTrue(committed.is_file(), f"Missing committed notebook: {committed}")
                self.assertEqual(
                    committed.read_text(encoding="utf-8"),
                    raw_a,
                    f"Committed {fname} out of sync with build_colab_joint_train_notebook.py",
                )

                nb = json.loads(raw_a)
                builder.validate_notebook_dict(nb, name=fname)
                self.assertIn("HEARTBEAT", raw_a)
                self.assertIsNone(secret_rx.search(raw_a), f"Secret match in {fname}")
                for label, token in forbidden:
                    self.assertNotIn(
                        token,
                        raw_a,
                        f"Forbidden personal/workstation token [{label}] found in {fname}",
                    )

    def test_08_qk_only_variant_freezing_export_and_vllm_serving_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=8,
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=512,
            sliding_window=64,
            attn_implementation="sdpa",
        )
        qk_cfg = GlobalNoPELoRAConfig(
            rank=4,
            alpha=8.0,
            target_projections=("q_proj", "k_proj"),
        )
        hnsar_cfg = HNSARConfig(
            hidden_size=cfg.hidden_size,
            num_qo_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            gate_dim=16,
            base_block_size=64,
            budget_cap=64,
            fusion_mode="online_lse",
            prefill_backend="reference",
            enable_router_ste=True,
        )
        model = MuseGlimmerBF16LoRACausalLM.from_config(
            cfg,
            device=dev,
            dtype=torch.bfloat16,
            seed=202626,
            lm_head_chunk_size=32,
            mlp_token_chunk=64,
            lora_config=qk_cfg,
            hnsar_config=hnsar_cfg,
        )
        for l_glob in model.global_nope_layers:
            base_attn = model._dense_global_attentions[l_glob]
            self.assertIsInstance(base_attn.q_proj, GlobalNoPELoRALinear)
            self.assertIsInstance(base_attn.k_proj, GlobalNoPELoRALinear)
            self.assertNotIsInstance(base_attn.v_proj, GlobalNoPELoRALinear)
            self.assertNotIsInstance(base_attn.o_proj, GlobalNoPELoRALinear)
            self.assertFalse(base_attn.v_proj.weight.requires_grad)
            self.assertFalse(base_attn.o_proj.weight.requires_grad)

        # Analytical 30B QK-only LoRA parameter count:
        full_30b_qk_params = 13 * 16 * ((6656 + 4096) + (6656 + 256))
        self.assertEqual(full_30b_qk_params, 3_674_112)

        torch.manual_seed(321)
        ids = torch.randint(4, cfg.vocab_size, (1, 192), device=dev)
        ds = JointSelfReplayDataset.from_sequences([ids[0].cpu()])
        trainer = BF16JointLoRAHNSARTrainer(
            model,
            JointTrainConfig(
                num_steps=2,
                budgets=(64,),
                lora_lr=5e-3,
                attngate_lr=5e-3,
                hnsar_lr=5e-3,
                max_seq_len=192,
                max_kl_tokens=192,
                max_layer_align_tokens=128,
                max_router_qblocks=3,
                kl_chunk_size=32,
                mlp_token_chunk=64,
                gradient_checkpointing=True,
                prefill_backend="reference",
            ),
        )
        trainer.train_step([ds[0]], step_idx=0, active_budget=64)
        model.assert_base_weights_frozen()

        with tempfile.TemporaryDirectory() as tmpdir:
            exp = export_joint_bf16_checkpoints(model, Path(tmpdir) / "variant_qk_only")
            lora_p = Path(exp["lora_path"])
            with safe_open(str(lora_p), framework="pt", device="cpu") as sf:
                keys = sorted(sf.keys())
                self.assertEqual(len(keys), 2 * 2 * 2)  # 2 layers * {q,k} * {A,B}
                self.assertTrue(all(".v_proj." not in k and ".o_proj." not in k for k in keys))
            pack = load_global_nope_lora_serving_pack(
                lora_p, device=dev, dtype=torch.bfloat16, tp_size=1, tp_rank=0
            )
            l3 = pack.get_layer(3)
            assert l3 is not None
            self.assertIsNotNone(l3.q_a)
            self.assertIsNotNone(l3.k_a)
            self.assertIsNone(l3.v_a)
            self.assertIsNone(l3.o_a)
            h_in = torch.randn((8, cfg.hidden_size), device=dev, dtype=torch.bfloat16)
            v_base = torch.randn((8, cfg.num_key_value_heads * cfg.head_dim), device=dev, dtype=torch.bfloat16)
            o_base = torch.randn((8, cfg.hidden_size), device=dev, dtype=torch.bfloat16)
            _, _, v_out = l3.apply_qkv(
                h_in,
                torch.zeros((8, cfg.num_attention_heads * cfg.head_dim), device=dev, dtype=torch.bfloat16),
                torch.zeros_like(v_base),
                v_base,
            )
            o_out = l3.apply_o(
                torch.randn((8, cfg.num_attention_heads * cfg.head_dim), device=dev, dtype=torch.bfloat16),
                o_base,
            )
            self.assertTrue(torch.equal(v_out, v_base))
            self.assertTrue(torch.equal(o_out, o_base))


if __name__ == "__main__":
    unittest.main()
