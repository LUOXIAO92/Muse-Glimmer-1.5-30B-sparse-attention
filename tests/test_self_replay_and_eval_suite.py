"""Read-only unit tests for Task 6 self-replay plugin, corpus manifest, and long-context eval suite.

Strictly adheres to Operational Rule 3: never writes to or dirties tracked paths (`configs/`,
`results/`, `reports/`).
"""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from muse_sparse.eval.long_context_suite import (  # noqa: E402
    compute_global_kv_bytes_per_decode_step,
    compute_window_softcapped_kl_metrics,
    evaluate_needle_exact_match,
    load_held_out_eval_shard,
)
from muse_sparse.replay.generate_trajectories import (  # noqa: E402
    BASE_UNIT_TRAIN_TOKENS,
    DEFAULT_MANIFEST_PATH,
    FAMILY_SPECS,
    SelfReplayShardDataset,
    _compute_scaled_bucket_counts,
    _make_deterministic_needles,
    compute_file_sha256,
)
from muse_sparse.runtime.env import resolve_sparse_cache_path  # noqa: E402
from muse_sparse.runtime.vllm_replay_plugin import (  # noqa: E402
    MAX_SAFE_GPU_MEMORY_UTILIZATION,
    SelfReplayEngine,
    register_vllm_nvfp4_replay_plugin,
    sample_top_k_top_p,
)


class TestSelfReplayAndEvalSuite(unittest.TestCase):
    def test_vllm_plugin_registration_and_vram_guard(self) -> None:
        self.assertTrue(register_vllm_nvfp4_replay_plugin())
        self.assertTrue(register_vllm_nvfp4_replay_plugin())  # idempotent

        with self.assertRaisesRegex(ValueError, "exceeds concurrent VRAM cap"):
            SelfReplayEngine(
                backend="pytorch",
                gpu_memory_utilization=MAX_SAFE_GPU_MEMORY_UTILIZATION + 0.05,
            )

    def test_sample_top_k_top_p_determinism_and_support(self) -> None:
        logits = torch.full((4, 128), -50.0)
        logits[:, 10] = 5.0
        logits[:, 20] = 4.5

        greedy = sample_top_k_top_p(logits, temperature=0.0)
        self.assertTrue(torch.equal(greedy, torch.full((4,), 10)))

        g1 = torch.Generator().manual_seed(777)
        g2 = torch.Generator().manual_seed(777)
        s1 = sample_top_k_top_p(
            logits, temperature=1.0, top_p=0.95, top_k=64, generator=g1
        )
        s2 = sample_top_k_top_p(
            logits, temperature=1.0, top_p=0.95, top_k=64, generator=g2
        )
        self.assertTrue(torch.equal(s1, s2))
        self.assertTrue(set(s1.tolist()).issubset({10, 20}))

    def test_scaled_bucket_counts_preserve_4_family_mix(self) -> None:
        base_plan = _compute_scaled_bucket_counts(BASE_UNIT_TRAIN_TOKENS)
        tot = sum(sl * cnt for f in base_plan.values() for sl, cnt in f.items())
        self.assertEqual(tot, 2_293_760)
        for fam, spec in FAMILY_SPECS.items():
            fam_toks = sum(sl * cnt for sl, cnt in base_plan[fam].items())
            self.assertTrue(
                math.isclose(
                    fam_toks / float(tot),
                    spec["target_ratio"],
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            )

        large_plan = _compute_scaled_bucket_counts(25_000_000)
        large_tot = sum(sl * cnt for f in large_plan.values() for sl, cnt in f.items())
        self.assertGreaterEqual(large_tot, 25_000_000)
        for fam, spec in FAMILY_SPECS.items():
            fam_toks = sum(sl * cnt for sl, cnt in large_plan[fam].items())
            self.assertLess(
                abs((fam_toks / float(large_tot)) - spec["target_ratio"]), 0.015
            )

    def test_needle_and_multihop_construction_and_exact_match(self) -> None:
        rng = random.Random(2026)
        needles, q_str, targets = _make_deterministic_needles(
            rng, num_needles=4, multihop=False
        )
        self.assertEqual(len(needles), 4)
        self.assertEqual(len(targets), 4)
        self.assertTrue(all(t.startswith("VAL-") for t in targets))
        self.assertTrue(all(n["key"] in q_str for n in needles))

        partial_ans = f"Found {targets[0]} and {targets[2]} in logs."
        res_partial = evaluate_needle_exact_match(
            partial_ans, targets, [0.1, 0.4, 0.6, 0.9]
        )
        self.assertEqual(res_partial["needle_recall"], 0.5)
        self.assertEqual(res_partial["all_exact_match"], 0.0)

        full_ans = " ; ".join(targets)
        res_full = evaluate_needle_exact_match(
            full_ans, targets, [0.1, 0.4, 0.6, 0.9]
        )
        self.assertEqual(res_full["needle_recall"], 1.0)
        self.assertEqual(res_full["all_exact_match"], 1.0)

        hops, hop_q, hop_targets = _make_deterministic_needles(
            rng, num_needles=3, multihop=True
        )
        self.assertEqual(len(hops), 3)
        self.assertEqual(len(hop_targets), 1)
        self.assertTrue(hop_targets[0].startswith("FINAL-"))
        self.assertIn("3-hop", hop_q)

    def test_softcapped_kl_metrics_exact_self_parity_and_drift(self) -> None:
        torch.manual_seed(123)
        vocab_small = 512
        hidden_dim = 64
        lm_head = nn.Linear(hidden_dim, vocab_small, bias=False)
        teacher_h = torch.randn(32, hidden_dim)
        targets = torch.randint(0, vocab_small, (32,))

        same = compute_window_softcapped_kl_metrics(
            student_hidden_window=teacher_h,
            teacher_hidden_window=teacher_h,
            target_token_ids_window=targets,
            lm_head=lm_head,
            chunk_size=16,
        )
        self.assertLess(abs(same["forward_kl"]), 1e-6)
        self.assertLess(abs(same["reverse_kl"]), 1e-6)
        self.assertLess(abs(same["jsd"]), 1e-6)
        self.assertEqual(same["top1_agreement"], 1.0)
        self.assertLess(abs(same["nll_drift"]), 1e-6)

        perturbed_h = teacher_h + 1.25 * torch.randn_like(teacher_h)
        diff = compute_window_softcapped_kl_metrics(
            student_hidden_window=perturbed_h,
            teacher_hidden_window=teacher_h,
            target_token_ids_window=targets,
            lm_head=lm_head,
            chunk_size=16,
        )
        self.assertGreater(diff["forward_kl"], 1e-3)
        self.assertGreater(diff["jsd"], 1e-4)

    def test_global_kv_bandwidth_accounting(self) -> None:
        dense_128k = compute_global_kv_bytes_per_decode_step(
            context_len=131072, active_global_budget=None, global_kv_mode="bfloat16"
        )
        self.assertTrue(
            math.isclose(dense_128k["global_kv_read_mib"], 1664.0, rel_tol=1e-6)
        )
        self.assertTrue(
            math.isclose(dense_128k["swa_kv_read_mib"], 78.0, rel_tol=1e-6)
        )

        sparse_4k_bf16 = compute_global_kv_bytes_per_decode_step(
            context_len=131072, active_global_budget=4096, global_kv_mode="bfloat16"
        )
        self.assertTrue(
            math.isclose(sparse_4k_bf16["global_kv_read_mib"], 52.0, rel_tol=1e-6)
        )
        self.assertTrue(
            math.isclose(
                sparse_4k_bf16["global_kv_compression_ratio_vs_dense_bf16"],
                32.0,
                rel_tol=1e-6,
            )
        )

        sparse_4k_nvfp4 = compute_global_kv_bytes_per_decode_step(
            context_len=131072, active_global_budget=4096, global_kv_mode="nvfp4"
        )
        self.assertTrue(
            math.isclose(sparse_4k_nvfp4["global_kv_read_mib"], 14.625, rel_tol=1e-6)
        )

    def test_persisted_manifest_and_shared_cache_integrity_if_present(self) -> None:
        if not DEFAULT_MANIFEST_PATH.is_file():
            self.skipTest("Manifest not yet generated")

        with open(DEFAULT_MANIFEST_PATH, "r", encoding="utf-8") as f:
            m = json.load(f)

        self.assertGreaterEqual(m["total_tokens"], 1_000_000)
        self.assertEqual(len(m["families"]), 4)
        self.assertEqual(m["held_out_eval"]["train_eval_sequence_overlap"], 0)
        self.assertTrue(
            str(m["shared_cache_dir"]).endswith("/replay_cache"),
            f"Unexpected shared_cache_dir in manifest: {m['shared_cache_dir']}",
        )
        for sh in m["shards"]:
            self.assertEqual(len(str(sh["sha256"])), 64)

        first_shard = m["shards"][0]
        resolved_first_shard = resolve_sparse_cache_path(first_shard["path"])
        if not resolved_first_shard.is_file():
            return

        self.assertEqual(
            compute_file_sha256(resolved_first_shard), first_shard["sha256"]
        )

        ds = SelfReplayShardDataset(
            manifest_path=DEFAULT_MANIFEST_PATH,
            buckets=["8k"],
            families=[first_shard["family"]],
            verify_checksums=True,
        )
        self.assertGreaterEqual(len(ds), 1)
        sample = ds[0]
        self.assertEqual(tuple(sample["input_ids"].shape), (8192,))
        self.assertGreater(int(sample["loss_mask"].sum().item()), 4000)

        eval_16k = load_held_out_eval_shard(
            "16k", eval_cache_dir=m["held_out_eval"]["eval_cache_dir"]
        )
        self.assertEqual(int(eval_16k["input_ids"].shape[1]), 16384)
        self.assertEqual(len(eval_16k["records"]), 6)


if __name__ == "__main__":
    unittest.main()
