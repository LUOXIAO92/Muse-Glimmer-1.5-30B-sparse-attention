"""CPU-safe unit tests for Phase-2B differential-LR/margin tuning and RULER/ModelCard evaluators."""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

from muse_sparse.attention.hnsar_attention import HNSARConfig  # noqa: E402
from muse_sparse.eval.phase2b_ruler_and_modelcard_eval import (  # noqa: E402
    PUBLISHED_MODEL_CARD_SCORES,
    RULER_TASKS,
    _deterministic_lcr_match,
    build_ruler_items_with_tokenizer,
    extract_mcq_letter,
    parse_muse_glimmer_raw_text,
    parse_screenspot_click_point,
    score_numeric_range_answer,
    score_ruler_item,
    score_screenspot_bbox,
)
from muse_sparse.replay.train_bf16_lora_hnsar_joint import (  # noqa: E402
    BF16JointLoRAHNSARTrainer,
    JointSelfReplayDataset,
    JointTrainConfig,
    capture_bf16_teacher_targets,
    forward_bf16_student_joint_losses,
)
from muse_sparse.runtime.bf16_lora_model import (  # noqa: E402
    DEFAULT_LORA_TARGET_PROJECTIONS,
    GlobalNoPELoRAConfig,
    MuseGlimmerBF16LoRACausalLM,
    make_tiny_muse_glimmer_text_config,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (i % 100) for i in range(max(1, len(text.split())))]


def _make_tiny_model(
    *,
    targets: tuple[str, ...] = DEFAULT_LORA_TARGET_PROJECTIONS,
    rank: int = 4,
) -> MuseGlimmerBF16LoRACausalLM:
    cfg = make_tiny_muse_glimmer_text_config(
        num_hidden_layers=8,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        sliding_window=32,
        attn_implementation="sdpa",
    )
    return MuseGlimmerBF16LoRACausalLM.from_config(
        cfg,
        device="cpu",
        dtype=torch.bfloat16,
        seed=202627,
        lm_head_chunk_size=32,
        mlp_token_chunk=64,
        lora_config=GlobalNoPELoRAConfig(
            rank=rank,
            alpha=float(rank * 2),
            target_projections=targets,
        ),
        hnsar_config=HNSARConfig(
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
        ),
    )


class TestPhase2BTuningAndEval(unittest.TestCase):
    """Validates Phase-2B trainer enhancements and RULER/ModelCard evaluation helpers on CPU."""

    def tearDown(self) -> None:
        gc.collect()

    def test_01_differential_lr_and_frozen_vo_option(self) -> None:
        model = _make_tiny_model()
        torch.manual_seed(11)
        seq = torch.randint(4, model.config.vocab_size, (192,))
        ds = JointSelfReplayDataset.from_sequences([seq])

        # Mode A: Differential LR with vo_lora_lr = 1e-5 vs qk_lora_lr = 2e-4:
        cfg_diff = JointTrainConfig(
            num_steps=2,
            budgets=(64,),
            qk_lora_lr=2.0e-4,
            vo_lora_lr=1.0e-5,
            attngate_lr=3.0e-4,
            hnsar_lr=3.0e-4,
            key_margin_weight=0.25,
            p16_token_conc_weight=0.20,
            max_seq_len=192,
            max_kl_tokens=128,
            max_layer_align_tokens=128,
            max_router_qblocks=3,
            kl_chunk_size=32,
            mlp_token_chunk=64,
            offload_teacher_targets_to_cpu=True,
            prefill_backend="reference",
        )
        trainer = BF16JointLoRAHNSARTrainer(model, cfg_diff)
        pg_by_name = {pg["name"]: pg for pg in trainer.optimizer.param_groups}
        self.assertIn("global_nope_lora_qk", pg_by_name)
        self.assertIn("global_nope_lora_vo", pg_by_name)
        self.assertAlmostEqual(pg_by_name["global_nope_lora_qk"]["base_lr"], 2.0e-4)
        self.assertAlmostEqual(pg_by_name["global_nope_lora_vo"]["base_lr"], 1.0e-5)

        rec0 = trainer.train_step([ds[0]], step_idx=0, active_budget=64)
        rec1 = trainer.train_step([ds[0]], step_idx=1, active_budget=64)
        self.assertGreater(rec0["total_loss"], 0.0)
        self.assertGreater(rec1["key_conc_loss"], 0.0)
        model.assert_base_weights_frozen()

        # Mode B: vo_lora_lr = 0.0 keeps v_proj & o_proj LoRA strictly frozen at zero:
        model_vo0 = _make_tiny_model()
        cfg_vo0 = JointTrainConfig(
            num_steps=2,
            budgets=(64,),
            qk_lora_lr=2.0e-3,
            vo_lora_lr=0.0,
            key_margin_weight=0.25,
            p16_token_conc_weight=0.20,
            max_seq_len=192,
            max_kl_tokens=128,
            max_layer_align_tokens=128,
            max_router_qblocks=3,
            kl_chunk_size=32,
            mlp_token_chunk=64,
            prefill_backend="reference",
        )
        tr_vo0 = BF16JointLoRAHNSARTrainer(model_vo0, cfg_vo0)
        names_vo0 = {pg["name"] for pg in tr_vo0.optimizer.param_groups}
        self.assertIn("global_nope_lora_qk", names_vo0)
        self.assertNotIn("global_nope_lora_vo", names_vo0)
        tr_vo0.train_step([ds[0]], step_idx=0, active_budget=64)
        tr_vo0.train_step([ds[0]], step_idx=1, active_budget=64)
        assert model_vo0.lora_manager is not None
        for (_l, proj), mod in model_vo0.lora_manager.adapters.items():
            if proj in ("v_proj", "o_proj"):
                self.assertEqual(float(mod.lora_B.abs().max().item()), 0.0)
            else:
                self.assertGreater(float(mod.lora_B.abs().max().item()), 0.0)

    def test_02_margin_and_p16_token_conc_loss_parity_with_cpu_offload(self) -> None:
        model = _make_tiny_model(targets=("q_proj", "k_proj"), rank=4)
        torch.manual_seed(2026)
        ids = torch.randint(4, model.config.vocab_size, (1, 192))

        tgt_dev = capture_bf16_teacher_targets(
            model,
            ids,
            active_budget=64,
            max_kl_tokens=128,
            max_layer_align_tokens=96,
            max_router_qblocks=3,
            answer_start=160,
            offload_to_cpu=False,
        )
        tgt_cpu = capture_bf16_teacher_targets(
            model,
            ids,
            active_budget=64,
            max_kl_tokens=128,
            max_layer_align_tokens=96,
            max_router_qblocks=3,
            answer_start=160,
            offload_to_cpu=True,
        )
        loss_a, m_a = forward_bf16_student_joint_losses(
            model,
            ids,
            tgt_dev,
            active_budget=64,
            prefill_backend="reference",
            kl_chunk_size=32,
            key_margin_weight=0.30,
            key_margin_value=1.5,
            p16_token_conc_weight=0.25,
            mlp_token_chunk=64,
        )
        loss_b, m_b = forward_bf16_student_joint_losses(
            model,
            ids,
            tgt_cpu,
            active_budget=64,
            prefill_backend="reference",
            kl_chunk_size=32,
            key_margin_weight=0.30,
            key_margin_value=1.5,
            p16_token_conc_weight=0.25,
            mlp_token_chunk=64,
        )
        self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=5)
        self.assertAlmostEqual(m_a["key_conc_loss"], m_b["key_conc_loss"], places=5)

    def test_03_ruler_builder_and_modelcard_parsers(self) -> None:
        tok = _DummyTokenizer()
        items = build_ruler_items_with_tokenizer(tok, target_tokens=4096, samples_per_task=1)
        self.assertEqual(len(items), len(RULER_TASKS))
        self.assertEqual(tuple(it["subtask"] for it in items), RULER_TASKS)
        self.assertAlmostEqual(score_ruler_item("Answer is 1234567 and 7654321", ["1234567", "7654321"]), 1.0)
        self.assertAlmostEqual(score_ruler_item("Only 1234567", ["1234567", "7654321"]), 0.5)

        parsed = parse_muse_glimmer_raw_text(
            "<|start|>assistant to=self<|message|>thinking...<|eom|><|start|>assistant to=user<|message|>\\boxed{H}<|eot|>"
        )
        self.assertEqual(parsed["reasoning_text"], "thinking...")
        self.assertEqual(extract_mcq_letter(parsed["final_text"], "ABCDEFGHIJ"), "H")

        # ScreenSpot-Pro coordinate formats:
        self.assertTrue(
            score_screenspot_bbox(parse_screenspot_click_point("[500, 250]", 2000, 1000), [950, 200, 1050, 300])
        )
        self.assertTrue(
            score_screenspot_bbox(parse_screenspot_click_point("(0.5, 0.25)", 2000, 1000), [950, 200, 1050, 300])
        )
        self.assertTrue(
            score_screenspot_bbox(parse_screenspot_click_point('{"x": 500, "y": 250}', 2000, 1000), [950, 200, 1050, 300])
        )
        self.assertFalse(
            score_screenspot_bbox(parse_screenspot_click_point("[100, 100]", 2000, 1000), [950, 200, 1050, 300])
        )

        # Chartography numeric range & AA-LCR deterministic matching:
        ok_c, val_c = score_numeric_range_answer("Based on the chart, \\boxed{100.5 cm}.", 100.0, 101.0)
        self.assertTrue(ok_c)
        self.assertAlmostEqual(val_c or 0.0, 100.5)
        self.assertTrue(_deterministic_lcr_match("The value is 65.8%.", "65.8%"))
        self.assertTrue(_deterministic_lcr_match("0.658", "65.8%"))

        # Published Model Card reference integrity:
        self.assertAlmostEqual(PUBLISHED_MODEL_CARD_SCORES["mlcr_aa"]["published_bf16_score"], 23.3)
        self.assertAlmostEqual(PUBLISHED_MODEL_CARD_SCORES["mmmu_pro"]["published_bf16_score"], 80.0)
        self.assertAlmostEqual(PUBLISHED_MODEL_CARD_SCORES["screenspot_pro"]["published_bf16_score"], 72.6)
        self.assertAlmostEqual(PUBLISHED_MODEL_CARD_SCORES["chartography"]["published_bf16_score"], 29.8)

    def test_04_vllm_global_nope_lora_env_alias_and_shared_prefix_rollback(self) -> None:
        from muse_sparse.eval.phase2b_ruler_and_modelcard_eval import MultimodalSparseLoRAWrapper
        from muse_sparse.serving import SparseServingConfig

        cfg_alias = SparseServingConfig.from_env(
            {"MUSE_GLOBAL_NOPE_LORA_PATH": "/tmp/fake_lora.safetensors"}
        )
        self.assertEqual(str(cfg_alias.lora_path), "/tmp/fake_lora.safetensors")

        # Verify shared-prefix cache rollback gives bit-for-bit identical output vs fresh prefill:
        tiny_lm = _make_tiny_model(targets=("q_proj", "k_proj"), rank=4)
        tiny_lm.set_teacher_mode()

        class _FakeCondModel(torch.nn.Module):
            def __init__(self, lm: MuseGlimmerBF16LoRACausalLM) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = lm.text_model
                self._lm = lm

            def forward(self, input_ids=None, past_key_values=None, use_cache=True, logits_to_keep=1, **kw):
                return self._lm.forward(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                )

        class _FakeProc:
            def __init__(self) -> None:
                self.tokenizer = self

            def convert_tokens_to_ids(self, tok: str) -> int:
                return -1

            def decode(self, ids, skip_special_tokens=False) -> str:
                return " ".join(str(x) for x in ids)

        wrapper = MultimodalSparseLoRAWrapper(
            cond_model=_FakeCondModel(tiny_lm),
            processor=_FakeProc(),
            device=torch.device("cpu"),
            prefill_backend="reference",
        )
        torch.manual_seed(123)
        prefix = torch.randint(4, 250, (48,)).tolist()
        suf1 = torch.randint(4, 250, (12,)).tolist()
        suf2 = torch.randint(4, 250, (15,)).tolist()

        ref1, _, _ = wrapper.generate_text_from_ids(prefix + suf1, max_new_tokens=6, prefill_chunk_size=16)
        ref2, _, _ = wrapper.generate_text_from_ids(prefix + suf2, max_new_tokens=6, prefill_chunk_size=16)

        scache, ssnap = wrapper.prefill_shared_prefix(prefix, prefill_chunk_size=16)
        sh1, _, _ = wrapper.generate_from_shared_prefix(scache, ssnap, len(prefix), suf1, max_new_tokens=6, prefill_chunk_size=16)
        sh2, _, _ = wrapper.generate_from_shared_prefix(scache, ssnap, len(prefix), suf2, max_new_tokens=6, prefill_chunk_size=16)
        self.assertEqual(sh1, ref1)
        self.assertEqual(sh2, ref2)

    def test_05_page_continuity_propagation_and_safetensors_roundtrip(self) -> None:
        import tempfile
        from muse_sparse.attention.hnsar_attention import (
            HNSARConfig,
            apply_page_continuity_propagation,
        )
        from muse_sparse.replay.train_bf16_lora_hnsar_joint import (
            save_hnsar_cores_safetensors,
        )
        from muse_sparse.replay.train_stage12_hnsar import (
            build_13_layer_hnsar_cores,
            load_hnsar_router_checkpoint,
        )
        from muse_sparse.serving import SparseServingConfig

        # 1. Verify positive-only causal right+1 / right+2 / left-1 propagation rescues split peaks:
        scores = torch.tensor([[[-1.5, -0.5, 4.0, 0.1, -0.2, 0.0, -2.0, -3.0]]], dtype=torch.float32)
        valid = torch.tensor([[[True, True, True, True, True, True, True, False]]])
        scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))

        # alpha=0 is bit-identical identity:
        no_prop = apply_page_continuity_propagation(scores, valid, 0.0)
        self.assertTrue(torch.equal(no_prop, scores))

        # alpha=0.88 boosts right+1 (3.52), right+2 (3.0976), left-1 (1.76) while masking invalid slot:
        prop = apply_page_continuity_propagation(scores, valid, 0.88)
        self.assertAlmostEqual(float(prop[0, 0, 2]), 4.0, places=4)
        self.assertAlmostEqual(float(prop[0, 0, 3]), 0.88 * 4.0, places=4)
        self.assertAlmostEqual(float(prop[0, 0, 4]), (0.88**2) * 4.0, places=4)
        self.assertAlmostEqual(float(prop[0, 0, 1]), 0.44 * 4.0, places=4)
        self.assertAlmostEqual(float(prop[0, 0, 0]), -1.5, places=4)
        self.assertTrue(torch.isneginf(prop[0, 0, 7]).item())

        # 2. Verify safetensors roundtrip preserves fine16_budget_threshold & page_continuity_alpha:
        cfg = HNSARConfig(
            hidden_size=256,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            gate_dim=64,
            fine16_budget_threshold=32768,
            page_continuity_alpha=0.88,
        )
        cores = build_13_layer_hnsar_cores(config=cfg, device="cpu")
        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "test_routers_bf16.safetensors"
            info = save_hnsar_cores_safetensors(cores, st_path)
            self.assertEqual(info["fine16_budget_threshold"], 32768)
            self.assertAlmostEqual(info["page_continuity_alpha"], 0.88, places=4)

            loaded_cores, payload = load_hnsar_router_checkpoint(st_path, device="cpu")
            self.assertEqual(payload["fine16_budget_threshold"], 32768)
            self.assertAlmostEqual(payload["page_continuity_alpha"], 0.88, places=4)
            first_c = next(iter(loaded_cores.values()))
            self.assertAlmostEqual(first_c.config.page_continuity_alpha, 0.88, places=4)

            s_cfg = SparseServingConfig.from_env({"MUSE_SPARSE_WEIGHTS_PATH": str(st_path)})
            self.assertEqual(s_cfg.fine16_budget_threshold, 32768)
            self.assertAlmostEqual(s_cfg.page_continuity_alpha, 0.88, places=4)

    def test_06_asymmetric_qk_vo_lora_ranks_and_ultralow_budgets(self) -> None:
        import tempfile
        from muse_sparse.attention.hnsar_attention import compute_hnsar_budget_plan
        from muse_sparse.runtime.bf16_lora_model import (
            GlobalNoPELoRAConfig,
            MuseGlimmerBF16LoRACausalLM,
        )
        from muse_sparse.serving.vllm_plugin import GlobalNoPELoRAServingPack

        # 1. Verify ultra-low budgets 512..8192 strictly obey active_tokens <= budget:
        for sl in (16384, 32768, 65536, 131072):
            for b in (512, 1024, 2048, 4096, 8192):
                plan = compute_hnsar_budget_plan(
                    seq_len=sl, budget_cap=b, fine16_budget_threshold=32768
                )
                self.assertEqual(plan.effective_budget, b)
                self.assertLessEqual(plan.max_total_active_tokens, b)
                self.assertEqual(plan.decode_granularity, "fine16")

        # 2. Verify vo_rank=0 drops v_proj/o_proj cleanly:
        pure_cfg = GlobalNoPELoRAConfig(
            rank=32,
            alpha=64.0,
            target_projections=("q_proj", "k_proj", "v_proj", "o_proj"),
            qk_rank=32,
            vo_rank=0,
        )
        self.assertEqual(pure_cfg.target_projections, ("q_proj", "k_proj"))

        # 3. Verify asymmetric qk_rank=12, vo_rank=4 roundtrips across safetensors & vLLM pack:
        asym_cfg = GlobalNoPELoRAConfig(
            rank=12,
            alpha=24.0,
            target_projections=("q_proj", "k_proj", "v_proj", "o_proj"),
            qk_rank=12,
            vo_rank=4,
            qk_alpha=24.0,
            vo_alpha=8.0,
        )
        tiny_cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=8,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            sliding_window=32,
            attn_implementation="sdpa",
        )
        m1 = MuseGlimmerBF16LoRACausalLM.from_config(
            tiny_cfg, device="cpu", dtype=torch.bfloat16, lora_config=asym_cfg
        )
        assert m1.lora_manager is not None
        g0 = m1.global_nope_layers[0]
        self.assertEqual(tuple(m1.lora_manager.adapters[(g0, "q_proj")].lora_A.shape)[0], 12)
        self.assertEqual(tuple(m1.lora_manager.adapters[(g0, "k_proj")].lora_A.shape)[0], 12)
        self.assertEqual(tuple(m1.lora_manager.adapters[(g0, "v_proj")].lora_A.shape)[0], 4)
        self.assertEqual(tuple(m1.lora_manager.adapters[(g0, "o_proj")].lora_A.shape)[0], 4)
        with torch.no_grad():
            for mod in m1.lora_manager.adapters.values():
                mod.lora_B.normal_(std=0.02)

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "asym_lora.safetensors"
            info = m1.lora_manager.save_safetensors(lp)
            self.assertEqual(info["rank_by_projection"], {"q_proj": 12, "k_proj": 12, "v_proj": 4, "o_proj": 4})
            reconstructed = GlobalNoPELoRAConfig.from_safetensors(lp)
            self.assertEqual(reconstructed.rank_for_projection("q_proj"), 12)
            self.assertEqual(reconstructed.rank_for_projection("v_proj"), 4)
            self.assertAlmostEqual(reconstructed.scaling_for_projection("q_proj"), 2.0)
            self.assertAlmostEqual(reconstructed.scaling_for_projection("v_proj"), 2.0)

            m2 = MuseGlimmerBF16LoRACausalLM.from_config(
                tiny_cfg, device="cpu", dtype=torch.bfloat16, lora_config=reconstructed
            )
            assert m2.lora_manager is not None
            m2.lora_manager.load_safetensors(lp)
            pack = GlobalNoPELoRAServingPack.from_safetensors(lp, device="cpu", dtype=torch.bfloat16)
            layer_t = pack.get_layer(g0)
            assert layer_t is not None and layer_t.q_a is not None and layer_t.v_a is not None
            self.assertEqual(layer_t.q_a.shape[0], 12)
            self.assertEqual(layer_t.v_a.shape[0], 4)

    def test_07_bundled_phase2b_joint_weights_and_one_click_hnsar_lora_mode(self) -> None:
        import hashlib
        import json
        from safetensors import safe_open
        from muse_sparse.runtime.env import (
            DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS,
            DEFAULT_BUNDLED_PHASE2B_MANIFEST,
            GLOBAL_NOPE_LAYER_INDICES,
        )
        from muse_sparse.serving import SparseServingConfig
        from muse_sparse.serving.vllm_plugin import GlobalNoPELoRAServingPack

        # 1. Verify bundled Phase-2B artifacts & SHA-256 manifest integrity:
        self.assertTrue(DEFAULT_BUNDLED_PHASE2B_MANIFEST.is_file())
        self.assertTrue(DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS.is_file())
        self.assertTrue(DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS.is_file())
        manifest = json.loads(DEFAULT_BUNDLED_PHASE2B_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["variant"], "phase2b_pure_qk_r32_ultralow")
        self.assertEqual(manifest["lora_rank_qk"], 32)
        self.assertEqual(manifest["lora_rank_vo"], 0)
        self.assertEqual(manifest["fine16_budget_threshold"], 32768)

        for key, path in (
            ("hnsar_routers", DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS),
            ("global_nope_lora", DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS),
        ):
            rec = manifest["artifacts"][key]
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, rec["sha256"])
            self.assertEqual(path.stat().st_size, int(rec["size_bytes"]))
            with safe_open(str(path), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
            self.assertNotIn("/content/", json.dumps(meta))
            self.assertNotIn(bytes.fromhex("2f686f6d652f").decode("utf-8"), json.dumps(meta))

        # 2. Verify one-click MUSE_SPARSE_MODE=hnsar_lora auto-selects bundled Phase-2B pair:
        for alias in ("hnsar_lora", "hnsar_qk_lora", "joint_lora_hnsar", "phase2b"):
            cfg = SparseServingConfig.from_env(
                {"MUSE_SPARSE_ENABLE": "1", "MUSE_SPARSE_MODE": alias, "MUSE_SPARSE_BUDGET": "4096"}
            )
            self.assertEqual(cfg.mode, "hnsar")
            self.assertEqual(cfg.weights_path.resolve(), DEFAULT_BUNDLED_PHASE2B_HNSAR_SAFETENSORS.resolve())
            assert cfg.lora_path is not None
            self.assertEqual(cfg.lora_path.resolve(), DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS.resolve())
            self.assertEqual(cfg.fine16_budget_threshold, 32768)
            self.assertAlmostEqual(cfg.page_continuity_alpha, 0.0)

        # 3. Verify default MUSE_SPARSE_MODE=hnsar preserves backwards compatibility (no LoRA):
        cfg_default = SparseServingConfig.from_env({"MUSE_SPARSE_MODE": "hnsar"})
        self.assertIsNone(cfg_default.lora_path)
        self.assertEqual(cfg_default.weights_path.name, "hnsar_stage3_routers_bf16.safetensors")

        # 4. Verify GlobalNoPELoRAServingPack loads all 13 bundled Global-NoPE Pure QK r=32 layers:
        pack = GlobalNoPELoRAServingPack.from_safetensors(
            DEFAULT_BUNDLED_PHASE2B_LORA_SAFETENSORS, device="cpu", dtype=torch.bfloat16
        )
        self.assertEqual(pack.rank, 32)
        self.assertEqual(pack.target_projections, ("q_proj", "k_proj"))
        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            lt = pack.get_layer(l_idx)
            assert lt is not None
            self.assertIsNotNone(lt.q_a)
            self.assertIsNotNone(lt.k_a)
            self.assertIsNone(lt.v_a)
            self.assertIsNone(lt.o_a)
            assert lt.q_a is not None and lt.k_a is not None
            self.assertEqual(lt.q_a.shape[0], 32)
            self.assertEqual(lt.k_a.shape[0], 32)


if __name__ == "__main__":
    unittest.main()
