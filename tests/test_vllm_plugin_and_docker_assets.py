"""Read-only unit tests for vLLM sparse-attention plugin, Docker serving assets, and public README.

Operational invariants:
1. Strictly read-only inside the repository (`git status` stays 100% clean).
2. Peak CUDA VRAM stays strictly `<= 2.0 GiB` (never loads the 30B base checkpoint).
3. Verifies both vLLM V1 `[num_blocks, 2, 16, 256]` and legacy `[2, num_blocks, 16, 2, 128]`
   paged KV layouts, scrambled physical `block_table` + `slot_mapping`, dummy warmup safety,
   short-context dense passthrough, exact `H-NSAR` (`cos > 0.9999`) & `Quest-Calibrated` / `Quest-Free` execution,
   13-Global-vs-39-SWA layer gating, Docker asset validity, jargon-free public documentation, and `README.md` completeness.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib.util
import os
import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention.hnsar_attention import HNSARKVSession  # noqa: E402
from muse_sparse.runtime.env import (  # noqa: E402
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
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
    register_vllm_sparse_plugin,
)


@dataclass
class _MockFlashAttnMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class _MockNativeAttnImpl:
    def __init__(self) -> None:
        self.calls: int = 0

    def forward(
        self,
        layer: object,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: object,
        output: torch.Tensor,
    ) -> torch.Tensor:
        del layer, key, value, kv_cache, attn_metadata
        self.calls += 1
        output.copy_(query * 0.5)
        return output


class _MockVLLMAttnLayer:
    def __init__(self) -> None:
        self.impl = _MockNativeAttnImpl()


class TestVLLMPluginAndDockerAssets(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def test_01_pyproject_vllm_general_plugins_entrypoint(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("project", {}).get("license"), "LicenseRef-MITNC-1.0")
        self.assertEqual(data.get("project", {}).get("license-files"), ["LICENSE"])
        eps = data.get("project", {}).get("entry-points", {})
        self.assertIn("vllm.general_plugins", eps)
        vllm_eps = eps["vllm.general_plugins"]
        self.assertEqual(
            vllm_eps.get("muse_sparse"),
            "muse_sparse.serving.vllm_plugin:register_vllm_sparse_plugin",
        )

    def test_02_docker_assets_scripts_and_readme_validity(self) -> None:
        required_files = (
            "Dockerfile",
            ".dockerignore",
            "docker-compose.yml",
            ".env.example",
            "LICENSE",
            "docker/entrypoint.sh",
            "scripts/run_vllm_docker.sh",
            "scripts/verify_openai_api.py",
            "scripts/run_head_to_head_benchmarks.py",
            "scripts/generate_readme_charts.py",
            "README.md",
            "reports/head_to_head_benchmarks.md",
            "reports/benchmarks_and_configuration.md",
            "results/head_to_head_benchmarks.json",
            "assets/architecture_overview.png",
            "assets/head_to_head_benchmarks.png",
            "assets/pareto_quality_vs_budget.png",
            "assets/scaling_speed_and_vram.png",
            "weights/hnsar_stage3_routers_bf16.safetensors",
            "configs/calibrated_qhead_weights.json",
        )
        for rel in required_files:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"Missing required release asset: {rel}")

        # Verify MITNC-1.0 license text & .dockerignore assets exclusion:
        license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT + NO CLAUDE License (MITNC-1.0)", license_txt)
        self.assertIn("SPDX-License-Identifier: LicenseRef-MITNC-1.0", license_txt)

        dockerignore_lines = {
            line.strip()
            for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        self.assertIn("assets", dockerignore_lines)

        # Verify PNG headers for all 4 README visual charts & reference tables doc:
        png_magic = b"\x89PNG\r\n\x1a\n"
        for png_rel in (
            "assets/architecture_overview.png",
            "assets/head_to_head_benchmarks.png",
            "assets/pareto_quality_vs_budget.png",
            "assets/scaling_speed_and_vram.png",
        ):
            png_bytes = (REPO_ROOT / png_rel).read_bytes()
            self.assertTrue(
                png_bytes.startswith(png_magic),
                f"Invalid PNG header in {png_rel}",
            )
            self.assertGreater(len(png_bytes), 50_000)

        bench_doc_txt = (REPO_ROOT / "reports/benchmarks_and_configuration.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("MUSE_SPARSE_MODE", bench_doc_txt)
        self.assertIn("MUSE_SPARSE_BUDGET", bench_doc_txt)
        self.assertIn("| :--- |", bench_doc_txt)

        # Shell syntax validation (`bash -n`):
        for sh_rel in ("docker/entrypoint.sh", "scripts/run_vllm_docker.sh"):
            subprocess.run(
                ["bash", "-n", str(REPO_ROOT / sh_rel)],
                cwd=str(REPO_ROOT),
                check=True,
            )

        dockerfile_txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("FROM vllm/vllm-openai:nightly", dockerfile_txt)
        self.assertIn("--no-deps", dockerfile_txt)
        self.assertIn("hnsar_stage3_routers_bf16.safetensors", dockerfile_txt)
        self.assertIn("calibrated_qhead_weights.json", dockerfile_txt)
        self.assertIn("LANGUAGE_MODEL_ONLY=0", dockerfile_txt)
        self.assertIn("LIMIT_MM_PER_PROMPT", dockerfile_txt)
        self.assertIn("ENTRYPOINT [\"/opt/muse-sparse/docker/entrypoint.sh\"]", dockerfile_txt)

        compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn(":/models/Muse-Glimmer-1.5-30B-NVFP4:ro", compose_txt)
        self.assertIn("MUSE_SPARSE_ENABLE", compose_txt)
        self.assertIn("MUSE_SPARSE_MODE", compose_txt)
        self.assertIn("MUSE_SPARSE_BUDGET", compose_txt)
        self.assertIn('LANGUAGE_MODEL_ONLY: "${LANGUAGE_MODEL_ONLY:-0}"', compose_txt)
        self.assertIn("LIMIT_MM_PER_PROMPT", compose_txt)
        self.assertIn("/health", compose_txt)

        env_txt = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertIn("LANGUAGE_MODEL_ONLY=0", env_txt)
        self.assertIn("LIMIT_MM_PER_PROMPT", env_txt)

        entry_txt = (REPO_ROOT / "docker/entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn('LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"', entry_txt)
        self.assertIn("--limit-mm-per-prompt", entry_txt)

        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for expected_section in (
            "docker compose up -d",
            "/v1/chat/completions",
            "MUSE_SPARSE_MODE",
            "MUSE_SPARSE_BUDGET",
            "hnsar_stage3_routers_bf16.safetensors",
            "quest_calibrated",
            "quest_free",
            "8,192",
            "4,096",
            "2,048",
            "MIT + NO CLAUDE License (MITNC-1.0)",
            "LicenseRef-MITNC-1.0",
            "Hybrid NoPE Sparse Attention Retrofit",
            "reports/head_to_head_benchmarks.md",
            "reports/benchmarks_and_configuration.md",
            "assets/architecture_overview.png",
            "assets/head_to_head_benchmarks.png",
            "assets/pareto_quality_vs_budget.png",
            "assets/scaling_speed_and_vram.png",
        ):
            self.assertIn(expected_section, readme_txt)

        # Guarantee zero internal research jargon across public-facing docs, reports, and serving configs:
        forbidden_jargon_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
            ("Tier-1/2", re.compile(r"\bTier-[12]\b", re.IGNORECASE)),
            (
                "legacy_tier1_mode",
                re.compile(
                    r"\btier1_(?:calibrated|free|training_free|calib)\b",
                    re.IGNORECASE,
                ),
            ),
            ("Stage-3", re.compile(r"\bStage-3\b", re.IGNORECASE)),
            ("Two-Tier", re.compile(r"\bTwo-Tier\b", re.IGNORECASE)),
            ("Fine16", re.compile(r"\bFine16\b", re.IGNORECASE)),
        )
        public_doc_targets = [
            "README.md",
            "reports/benchmarks_and_configuration.md",
            "reports/final_sparse_attention_report.md",
            ".env.example",
            "Dockerfile",
            "scripts/run_vllm_docker.sh",
        ]
        for extra_report in sorted((REPO_ROOT / "reports").glob("*.md")):
            rel_rep = str(extra_report.relative_to(REPO_ROOT))
            if rel_rep not in public_doc_targets:
                public_doc_targets.append(rel_rep)

        jargon_hits: list[str] = []
        for rel_doc in public_doc_targets:
            doc_text = (REPO_ROOT / rel_doc).read_text(encoding="utf-8")
            for label, rx in forbidden_jargon_patterns:
                for line_no, line in enumerate(doc_text.splitlines(), 1):
                    m = rx.search(line)
                    if m is not None:
                        jargon_hits.append(
                            f"{rel_doc}:{line_no} [{label}]: {m.group(0)!r}"
                        )
        self.assertEqual(
            jargon_hits,
            [],
            "Internal jargon detected in public docs/configs:\n"
            + "\n".join(jargon_hits),
        )

        # Guarantee visual-first README.md contains zero Markdown data tables:
        for line_no, line in enumerate(readme_txt.splitlines(), 1):
            stripped = line.strip()
            self.assertFalse(
                stripped.startswith("|") or "| ---" in stripped or "| :---" in stripped,
                f"Unexpected Markdown table row in README.md:{line_no}: {line}",
            )

        # Verify `scripts/verify_openai_api.py` imports cleanly and generates >2,500-word/token haystack:
        spec = importlib.util.spec_from_file_location(
            "verify_openai_api", str(REPO_ROOT / "scripts" / "verify_openai_api.py")
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        haystack = mod.build_needle_haystack_prompt(
            passkey="MUSE-TEST-KEY-9911", num_paragraphs=85
        )
        self.assertIn("MUSE-TEST-KEY-9911", haystack)
        self.assertGreater(len(haystack.split()), 2200)
        mm_png = mod.build_deterministic_quadrant_png_bytes(size=128)
        self.assertTrue(mm_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(mm_png), 200)
        mm_url = mod.build_multimodal_test_data_url(size=128)
        self.assertTrue(mm_url.startswith("data:image/png;base64,"))

    def test_03_env_config_parsing_across_modes_and_budgets(self) -> None:
        self.assertTrue(is_sparse_plugin_enabled({}))
        self.assertTrue(is_sparse_plugin_enabled({"MUSE_SPARSE_ENABLE": "1"}))
        self.assertFalse(is_sparse_plugin_enabled({"MUSE_SPARSE_ENABLE": "0"}))
        self.assertFalse(is_sparse_plugin_enabled({"MUSE_SPARSE_ENABLE": "false"}))

        for raw_b, exp_cap, exp_rat in (
            ("16384", 16384, None),
            ("8192", 8192, None),
            ("4096", 4096, None),
            ("2048", 2048, None),
            ("top_2pct", None, 0.02),
            ("top_1pct", None, 0.01),
        ):
            cap, rat, min_b, hard_c, _ = parse_sparse_budget_spec(raw_b)
            self.assertEqual(cap, exp_cap)
            self.assertEqual(rat, exp_rat)
            self.assertEqual(min_b, 2048)
            self.assertEqual(hard_c, 16384)

        self.assertEqual(
            SUPPORTED_SPARSE_MODES,
            ("hnsar", "hnsar_v3", "quest_calibrated", "quest_free"),
        )
        for mode_in, exp_mode in (
            ("hnsar", "hnsar"),
            ("hnsar_v3", "hnsar_v3"),
            ("phase3", "hnsar_v3"),
            ("stage3_hnsar", "hnsar"),
            ("tier2_hnsar", "hnsar"),
            ("quest_calibrated", "quest_calibrated"),
            ("quest_calib", "quest_calibrated"),
            ("calibrated", "quest_calibrated"),
            ("tier1_calibrated", "quest_calibrated"),
            ("tier1_calib", "quest_calibrated"),
            ("quest_free", "quest_free"),
            ("quest_training_free", "quest_free"),
            ("training_free", "quest_free"),
            ("free", "quest_free"),
            ("tier1_free", "quest_free"),
            ("tier1_training_free", "quest_free"),
        ):
            cfg = SparseServingConfig.from_env(
                {
                    "MUSE_SPARSE_ENABLE": "1",
                    "MUSE_SPARSE_MODE": mode_in,
                    "MUSE_SPARSE_BUDGET": "4096",
                }
            )
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.mode, exp_mode)
            self.assertEqual(cfg.budget_cap, 4096)
            self.assertTrue(cfg.is_dense_passthrough_for_len(4096))
            self.assertFalse(cfg.is_dense_passthrough_for_len(4097))
            direct_cfg = SparseServingConfig(mode=mode_in)  # type: ignore[arg-type]
            self.assertEqual(direct_cfg.mode, exp_mode)

    def test_04_scrambled_vllm_paged_kv_parity_and_telemetry(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = SparseServingConfig(
            enabled=True,
            mode="hnsar",
            budget_label="512",
            budget_cap=512,
        )
        runner = VLLMPagedGlobalSparseRunner(cfg, device=dev)
        assert runner.hnsar_cores is not None
        core = runner.hnsar_cores["3"]
        mock_layer = _MockVLLMAttnLayer()

        # 1. Dummy profiling warmup (`attn_metadata is None`):
        q_dummy = torch.ones((8, 32, 128), dtype=torch.bfloat16, device=dev)
        k_dummy = torch.ones((8, 2, 128), dtype=torch.bfloat16, device=dev)
        v_dummy = torch.ones((8, 2, 128), dtype=torch.bfloat16, device=dev)
        g_dummy = torch.full((8, 32, 128), 0.5, dtype=torch.bfloat16, device=dev)
        out_dummy = torch.ones_like(q_dummy)
        empty_kv = torch.empty((0,), dtype=torch.bfloat16, device=dev)

        runner.forward_global_layer(
            layer_idx=3,
            attn_layer=mock_layer,
            query=q_dummy,
            key=k_dummy,
            value=v_dummy,
            gate_sig=g_dummy,
            kv_cache=empty_kv,
            attn_metadata=None,
            layer_slot_mapping=None,
            output=out_dummy,
        )
        self.assertEqual(runner.telemetry.profiling_dummy_calls, 1)
        self.assertEqual(float(out_dummy.abs().max().item()), 0.0)

        # 2. Short-context dense passthrough (`seq_len <= 512`) & legacy 5D KV shape support:
        kv_5d = torch.randn((2, 12, 16, 2, 128), dtype=torch.bfloat16, device=dev)
        k_v, v_v = PagedGlobalBlockSummaryCache.split_vllm_kv_cache(kv_5d)
        self.assertEqual(tuple(k_v.shape), (12, 2, 16, 128))
        self.assertEqual(tuple(v_v.shape), (12, 2, 16, 128))

        kv_short = torch.zeros((40, 2, 16, 256), dtype=torch.bfloat16, device=dev)
        short_meta = _MockFlashAttnMetadata(
            num_actual_tokens=64,
            max_query_len=64,
            query_start_loc=torch.tensor([0, 64], dtype=torch.int32, device=dev),
            max_seq_len=64,
            seq_lens=torch.tensor([64], dtype=torch.int32, device=dev),
            block_table=torch.tensor([[3, 1, 7, 2]], dtype=torch.int32, device=dev),
            slot_mapping=torch.arange(64, dtype=torch.long, device=dev),
        )
        q_short = torch.ones((64, 32, 128), dtype=torch.bfloat16, device=dev)
        k_short = torch.ones((64, 2, 128), dtype=torch.bfloat16, device=dev)
        v_short = torch.ones((64, 2, 128), dtype=torch.bfloat16, device=dev)
        g_short = torch.full((64, 32, 128), 0.5, dtype=torch.bfloat16, device=dev)
        out_short = torch.zeros_like(q_short)

        runner.forward_global_layer(
            layer_idx=3,
            attn_layer=mock_layer,
            query=q_short,
            key=k_short,
            value=v_short,
            gate_sig=g_short,
            kv_cache=kv_short,
            attn_metadata=short_meta,
            layer_slot_mapping=short_meta.slot_mapping,
            output=out_short,
        )
        self.assertEqual(mock_layer.impl.calls, 1)
        self.assertEqual(runner.telemetry.dense_passthrough_calls, 1)
        self.assertTrue(torch.allclose(out_short, q_short * 0.5))

        # 3. Exact scrambled paged-KV sparse prefill + decode parity (`seq_len = 1024` & partial `1045`):
        for seq_len in (1024, 1045):
            torch.manual_seed(202612 + seq_len)
            n_b = (seq_len + 63) // 64
            blk_proto = F.normalize(torch.randn(1, 2, n_b, 1, 128, device=dev), dim=-1)
            k = (
                F.normalize(
                    blk_proto + 0.35 * torch.randn(1, 2, n_b, 64, 128, device=dev),
                    dim=-1,
                )
                .reshape(1, 2, n_b * 64, 128)[:, :, :seq_len, :]
                .to(torch.bfloat16)
            )
            v = (torch.randn(1, 2, seq_len, 128, device=dev) * 0.5).to(torch.bfloat16)
            # Realistic sparse attention structure: each query block attends to specific past
            # blocks (needle/topic hits) plus its own local block, avoiding isotropic 1e-5 ties.
            k_blk_mean = k[:, :, ::64, :].repeat_interleave(16, dim=1)
            past_tgt = (torch.arange(n_b, device=dev) * 5 + 2) % max(1, n_b - 4)
            q_dir = (
                0.70 * k_blk_mean[:, :, past_tgt, :]
                + 0.55 * k_blk_mean
                + 0.25 * torch.randn(1, 32, n_b, 128, device=dev)
            )
            q = (
                (F.normalize(q_dir, dim=-1) * 3.87)
                .repeat_interleave(64, dim=2)[:, :, :seq_len, :]
                .to(torch.bfloat16)
            )
            g = torch.sigmoid(
                torch.randn(1, 32, seq_len, 128, device=dev, dtype=torch.bfloat16)
            )

            num_pages = (seq_len + 15) // 16
            num_blocks = num_pages + 13
            perm = torch.randperm(num_blocks, device=dev)[:num_pages].to(torch.int32)
            kv_cache = torch.zeros(
                (num_blocks, 2, 16, 256), dtype=torch.bfloat16, device=dev
            )
            slots_list: list[int] = []
            for t in range(seq_len):
                lp, off = t // 16, t % 16
                pb = int(perm[lp].item())
                kv_cache[pb, :, off, :128] = k[0, :, t, :]
                kv_cache[pb, :, off, 128:] = v[0, :, t, :]
                slots_list.append(pb * 16 + off)
            slot_mapping = torch.tensor(slots_list, dtype=torch.long, device=dev)

            pf_meta = _MockFlashAttnMetadata(
                num_actual_tokens=seq_len,
                max_query_len=seq_len,
                query_start_loc=torch.tensor(
                    [0, seq_len], dtype=torch.int32, device=dev
                ),
                max_seq_len=seq_len,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=dev),
                block_table=perm.unsqueeze(0),
                slot_mapping=slot_mapping,
            )
            out_pf = torch.zeros((seq_len, 32, 128), dtype=torch.bfloat16, device=dev)
            runner.forward_global_layer(
                layer_idx=3,
                attn_layer=mock_layer,
                query=q[0].transpose(0, 1).contiguous(),
                key=k[0].transpose(0, 1).contiguous(),
                value=v[0].transpose(0, 1).contiguous(),
                gate_sig=g[0].transpose(0, 1).contiguous(),
                kv_cache=kv_cache,
                attn_metadata=pf_meta,
                layer_slot_mapping=slot_mapping,
                output=out_pf,
            )
            self.assertTrue(bool(torch.isfinite(out_pf).all().item()))

            if dev.type == "cuda":
                with torch.no_grad():
                    sess = HNSARKVSession(
                        batch_size=1, max_seq_len=2048, kv_mode="bfloat16", device=dev
                    )
                    sess.append(k, v, core)
                    u_ref_pf = core.forward_prefill(
                        q,
                        k,
                        v,
                        g,
                        budget_cap=512,
                        backend="reference",
                        kv_session=sess,
                        session_already_updated=True,
                    ).u_fused
                cos_pf = float(
                    F.cosine_similarity(
                        u_ref_pf[0].transpose(0, 1).float().reshape(1, -1),
                        out_pf.float().reshape(1, -1),
                    ).item()
                )
                self.assertGreater(cos_pf, 0.9999)

                # Decode step parity via forward_global_layer:
                dec_meta = _MockFlashAttnMetadata(
                    num_actual_tokens=1,
                    max_query_len=1,
                    query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    max_seq_len=seq_len,
                    seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=dev),
                    block_table=perm.unsqueeze(0),
                    slot_mapping=slot_mapping[-1:],
                )
                out_dec = torch.zeros((1, 32, 128), dtype=torch.bfloat16, device=dev)
                runner.forward_global_layer(
                    layer_idx=3,
                    attn_layer=mock_layer,
                    query=q[:, :, -1, :],
                    key=k[:, :, -1, :],
                    value=v[:, :, -1, :],
                    gate_sig=g[:, :, -1, :],
                    kv_cache=kv_cache,
                    attn_metadata=dec_meta,
                    layer_slot_mapping=slot_mapping[-1:],
                    output=out_dec,
                )
                u_ref_dec = core.forward_decode_paged(
                    q[:, :, -1, :], g[:, :, -1, :], sess, budget_cap=512
                ).u_fused
                cos_dec = float(
                    F.cosine_similarity(
                        u_ref_dec.float().reshape(1, -1),
                        out_dec.float().reshape(1, -1),
                    ).item()
                )
                self.assertGreater(cos_dec, 0.9999)
                del sess

        self.assertGreaterEqual(runner.telemetry.sparse_prefill_calls, 2)
        self.assertLess(runner.telemetry.avg_active_kv_ratio, 0.75)

        # 4. Verify Quest-Calibrated & Quest-Free runners (plus legacy aliases) execute cleanly:
        for q_mode in ("quest_calibrated", "quest_free", "tier1_calibrated", "tier1_free"):
            q_runner = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(
                    enabled=True,
                    mode=q_mode,  # type: ignore[arg-type]
                    budget_label="512",
                    budget_cap=512,
                ),
                device=dev,
            )
            self.assertIn(q_runner.config.mode, ("quest_calibrated", "quest_free"))
            out_q = torch.zeros((seq_len, 32, 128), dtype=torch.bfloat16, device=dev)
            q_runner.forward_global_layer(
                layer_idx=51,
                attn_layer=mock_layer,
                query=q[0].transpose(0, 1).contiguous(),
                key=k[0].transpose(0, 1).contiguous(),
                value=v[0].transpose(0, 1).contiguous(),
                gate_sig=g[0].transpose(0, 1).contiguous(),
                kv_cache=kv_cache,
                attn_metadata=pf_meta,
                layer_slot_mapping=slot_mapping,
                output=out_q,
            )
            self.assertTrue(bool(torch.isfinite(out_q).all().item()))
            self.assertEqual(q_runner.telemetry.layer51_sparse_steps, 1)
            self.assertLess(q_runner.telemetry.avg_active_kv_ratio, 0.75)

        # 5. Verify GPU-batched active sparse decode (`B=3` heterogeneous lengths) matches single-request (`cos > 0.9999`):
        for b_mode in ("hnsar", "quest_calibrated"):
            b_runner = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(
                    enabled=True,
                    mode=b_mode,  # type: ignore[arg-type]
                    budget_label="512",
                    budget_cap=512,
                ),
                device=dev,
            )
            s_lens_b = [1024, 1045, 1100]
            max_p_b = max((s + 15) // 16 for s in s_lens_b)
            n_blks_b = max_p_b * len(s_lens_b) + 8
            kv_b = (
                torch.randn((n_blks_b, 2, 16, 256), dtype=torch.bfloat16, device=dev) * 0.4
            )
            perm_b = torch.randperm(n_blks_b, device=dev, dtype=torch.int32)
            bt_b = torch.zeros((len(s_lens_b), max_p_b), dtype=torch.int32, device=dev)
            slots_b_all: list[int] = []
            slots_b_last: list[int] = []
            off_b = 0
            for bi, sl in enumerate(s_lens_b):
                np_i = (sl + 15) // 16
                bt_b[bi, :np_i] = perm_b[off_b : off_b + np_i]
                for t in range(sl):
                    slots_b_all.append(int(bt_b[bi, t // 16].item()) * 16 + (t % 16))
                slots_b_last.append(slots_b_all[-1])
                off_b += np_i
            sc_b = b_runner.get_layer_summary_cache(3, kv_b)
            sc_b.update_from_slot_mapping(
                kv_b,
                torch.tensor(slots_b_all, dtype=torch.long, device=dev),
                num_actual_tokens=len(slots_b_all),
            )
            q_bat = torch.randn((len(s_lens_b), 32, 128), dtype=torch.bfloat16, device=dev)
            k_bat = torch.randn((len(s_lens_b), 2, 128), dtype=torch.bfloat16, device=dev)
            v_bat = torch.randn((len(s_lens_b), 2, 128), dtype=torch.bfloat16, device=dev)
            g_bat = torch.sigmoid(
                torch.randn((len(s_lens_b), 32, 128), dtype=torch.bfloat16, device=dev)
            )
            u_singles: list[torch.Tensor] = []
            for bi, sl in enumerate(s_lens_b):
                np_i = (sl + 15) // 16
                if b_mode == "hnsar":
                    ui, _ = b_runner._forward_hnsar_decode_request(
                        3, q_bat[bi : bi + 1], g_bat[bi : bi + 1], kv_b, sc_b, bt_b[bi, :np_i], sl
                    )
                else:
                    ui, _ = b_runner._forward_tier1_decode_request(
                        3, q_bat[bi : bi + 1], g_bat[bi : bi + 1], kv_b, sc_b, bt_b[bi, :np_i], sl
                    )
                u_singles.append(ui)
            u_ref_b = torch.cat(u_singles, dim=0)
            bat_meta = _MockFlashAttnMetadata(
                num_actual_tokens=len(s_lens_b),
                max_query_len=1,
                query_start_loc=torch.arange(len(s_lens_b) + 1, dtype=torch.int32, device=dev),
                max_seq_len=max(s_lens_b),
                seq_lens=torch.tensor(s_lens_b, dtype=torch.int32, device=dev),
                block_table=bt_b,
                slot_mapping=torch.tensor(slots_b_last, dtype=torch.long, device=dev),
            )
            u_out_b = torch.empty_like(q_bat)
            b_runner.forward_global_layer(
                layer_idx=3,
                attn_layer=mock_layer,
                query=q_bat,
                key=k_bat,
                value=v_bat,
                gate_sig=g_bat,
                kv_cache=kv_b,
                attn_metadata=bat_meta,
                layer_slot_mapping=bat_meta.slot_mapping,
                output=u_out_b,
            )
            cos_bat = float(
                F.cosine_similarity(
                    u_ref_b.float().reshape(1, -1), u_out_b.float().reshape(1, -1)
                ).item()
            )
            self.assertGreater(cos_bat, 0.9999)

    def test_05_vllm_plugin_registration_and_13_global_vs_39_swa_layer_gating(self) -> None:
        self.assertEqual(len(GLOBAL_NOPE_LAYER_INDICES), 13)
        self.assertEqual(len(SLIDING_ROPE_LAYER_INDICES), 39)

        with mock.patch.dict(os.environ, {"MUSE_SPARSE_ENABLE": "0"}):
            self.assertFalse(register_vllm_sparse_plugin())

        try:
            import vllm.model_executor.models.muse_glimmer as mg_mod
        except ImportError:
            # Host Python without vLLM installed still validated all pure-PyTorch runner tests above.
            return

        with mock.patch.dict(
            os.environ,
            {
                "MUSE_SPARSE_ENABLE": "1",
                "MUSE_SPARSE_MODE": "hnsar",
                "MUSE_SPARSE_BUDGET": "8192",
            },
        ):
            self.assertTrue(register_vllm_sparse_plugin())
            self.assertTrue(register_vllm_sparse_plugin())  # idempotent
            self.assertTrue(
                getattr(mg_mod.MuseGlimmerAttention, "_muse_sparse_patched", False)
            )

    def test_06_mxfp8_and_nvfp4_vision_stream_dequantizer_and_bench_harness(self) -> None:
        # 1. Exact MXFP8 E4M3FN + E8M0 block-32 dequantization sanity:
        w_fp8 = torch.full((4, 64), 2.0, dtype=torch.float8_e4m3fn)
        # E8M0 exponent 125 -> 2^(125-127) = 0.25 -> 2.0 * 0.25 = 0.5
        s_inv = torch.full((4, 2), 125, dtype=torch.uint8)
        deq = dequantize_mxfp8_weight(w_fp8, s_inv, group_size=32, out_dtype=torch.bfloat16)
        self.assertEqual(tuple(deq.shape), (4, 64))
        self.assertEqual(deq.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(deq.float(), torch.full((4, 64), 0.5)))

        # 2. Streaming vision weight dequantizer (MXFP8 + W4A16_NVFP4 + passthrough + skip_vision):
        w_u8 = torch.zeros((4, 16), dtype=torch.uint8)  # 4 x 32 zeros
        s1 = torch.ones((4, 2), dtype=torch.float8_e4m3fn)
        s2 = torch.tensor([1.0], dtype=torch.float32)
        stream = [
            ("model.language_model.layers.0.input_layernorm.weight", torch.ones((8,), dtype=torch.bfloat16)),
            ("model.vision_tower.layers.0.attn.q_proj.weight", w_fp8),
            ("model.vision_tower.layers.0.attn.q_proj.weight_scale_inv", s_inv),
            ("model.vision_tower.layers.0.mlp.fc1.weight_scale_2", s2),
            ("model.vision_tower.layers.0.mlp.fc1.weight", w_u8),
            ("model.vision_tower.layers.0.mlp.fc1.weight_scale", s1),
            ("model.vision_adapter.fc1.weight", torch.ones((4, 4), dtype=torch.bfloat16)),
        ]
        out_mm = dict(dequantize_quantized_vision_weights_stream(stream, skip_vision=False))
        self.assertIn("model.language_model.layers.0.input_layernorm.weight", out_mm)
        self.assertEqual(out_mm["model.vision_tower.layers.0.attn.q_proj.weight"].dtype, torch.bfloat16)
        self.assertEqual(tuple(out_mm["model.vision_tower.layers.0.mlp.fc1.weight"].shape), (4, 32))
        self.assertEqual(out_mm["model.vision_tower.layers.0.mlp.fc1.weight"].dtype, torch.bfloat16)
        self.assertIn("model.vision_adapter.fc1.weight", out_mm)

        out_text = dict(dequantize_quantized_vision_weights_stream(stream, skip_vision=True))
        self.assertEqual(list(out_text.keys()), ["model.language_model.layers.0.input_layernorm.weight"])

        # 3. Head-to-head benchmark harness parser, IFEval checker, & RULER scorer:
        spec = importlib.util.spec_from_file_location(
            "run_head_to_head_benchmarks",
            str(REPO_ROOT / "scripts" / "run_head_to_head_benchmarks.py"),
        )
        assert spec is not None and spec.loader is not None
        h2h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h2h)

        p1 = h2h.parse_muse_glimmer_response(
            {
                "finish_reason": "stop",
                "message": {
                    "content": " to=self<|message|>step1<|eom|><|start|>assistant to=user<|message|>\\boxed{42}<|eot|>"
                },
            }
        )
        self.assertEqual(p1["reasoning_text"], "step1")
        self.assertEqual(p1["final_text"], "\\boxed{42}")
        self.assertFalse(p1["truncated_in_reasoning"])

        p2 = h2h.parse_muse_glimmer_response(
            {
                "finish_reason": "stop",
                "message": {
                    "content": "to=selfThink carefully.assistant to=userThe answer is red and blue."
                },
            }
        )
        self.assertEqual(p2["final_text"], "The answer is red and blue.")

        ev = h2h.evaluate_ifeval_item(
            "The *first* highlight and *second* highlight avoid that mark completely.",
            ["punctuation:no_comma", "detectable_format:number_highlighted_sections"],
            [{}, {"num_highlights": 2}],
        )
        self.assertTrue(ev["prompt_strict"])
        self.assertEqual(ev["inst_strict_hits"], 2)
        self.assertAlmostEqual(
            h2h.score_ruler_item("Values are 1234567 and 7654321.", ["1234567", "7654321"]),
            1.0,
        )

    def test_07_full_cudagraph_capture_and_mutated_replay_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for FULL CUDAGraph capture parity test.")
        dev = torch.device("cuda")
        mock_layer = _MockVLLMAttnLayer()

        # Verify actual torch.cuda.CUDAGraph capture (with dummy seq_lens=1, slot=-1, max_seq_len=1)
        # followed by in-place mutated replay covering:
        #   row 0: seq_len <= budget (unified bit-exact Full Dense Attention, cos > 0.9999)
        #   row 1: seq_len > budget at page-completion boundary tok_off == 15 (cos > 0.9999)
        #   row 2: seq_len > budget with partial trailing page (cos > 0.9999)
        #   row 3: padded unused CUDAGraph slot (seq_len == 0, slot == -1 -> exact zeros)
        for mode in ("hnsar", "quest_calibrated", "quest_free"):
            torch.manual_seed(202618)
            runner = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(
                    enabled=True,
                    mode=mode,  # type: ignore[arg-type]
                    budget_label="512",
                    budget_cap=512,
                ),
                device=dev,
            )
            bsz, max_blocks, num_blocks = 4, 128, 320
            kv_cache = (
                torch.randn((num_blocks, 2, 16, 256), dtype=torch.bfloat16, device=dev)
                * 0.35
            )
            sc = runner.get_layer_summary_cache(3, kv_cache)

            q_buf = torch.randn((bsz, 32, 128), dtype=torch.bfloat16, device=dev)
            k_buf = torch.randn((bsz, 2, 128), dtype=torch.bfloat16, device=dev)
            v_buf = torch.randn((bsz, 2, 128), dtype=torch.bfloat16, device=dev)
            g_buf = torch.sigmoid(
                torch.randn((bsz, 32, 128), dtype=torch.bfloat16, device=dev)
            )
            out_buf = torch.zeros_like(q_buf)
            seq_lens = torch.ones((bsz,), dtype=torch.int32, device=dev)
            bt = torch.zeros((bsz, max_blocks), dtype=torch.int32, device=dev)
            slot_map = torch.full((bsz,), -1, dtype=torch.long, device=dev)
            qsl = torch.arange(bsz + 1, dtype=torch.int32, device=dev)
            meta = _MockFlashAttnMetadata(bsz, 1, qsl, 1, seq_lens, bt, slot_map)

            # Eager warmup before capture (pre-compiles Triton kernels & allocates static scratch):
            runner.forward_global_layer(
                3, mock_layer, q_buf, k_buf, v_buf, g_buf, kv_cache, meta, slot_map, out_buf
            )
            torch.cuda.synchronize()
            self.assertTrue(bool(torch.isfinite(out_buf).all().item()))

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                runner.forward_global_layer(
                    3, mock_layer, q_buf, k_buf, v_buf, g_buf, kv_cache, meta, slot_map, out_buf
                )
            torch.cuda.synchronize()

            lens = [256, 1024, 1045, 0]
            perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
            off = 0
            prefill_slots: list[int] = []
            for bi, sl in enumerate(lens):
                if sl == 0:
                    bt[bi].zero_()
                    slot_map[bi] = -1
                    continue
                np_i = (sl + 15) // 16
                bt[bi, :np_i] = perm[off : off + np_i]
                for t in range(sl - 1):
                    prefill_slots.append(int(bt[bi, t // 16].item()) * 16 + (t % 16))
                slot_map[bi] = int(bt[bi, (sl - 1) // 16].item()) * 16 + ((sl - 1) % 16)
                off += np_i
            seq_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
            sc.update_from_slot_mapping(
                kv_cache, torch.tensor(prefill_slots, dtype=torch.long, device=dev)
            )
            if mode == "hnsar":
                assert runner.hnsar_cores is not None
                sc.ensure_hnsar_cmp16_from_block_table(
                    kv_cache,
                    bt,
                    (seq_lens - 1).clamp_min(0),
                    runner.hnsar_cores["3"],  # type: ignore[arg-type]
                )

            cg.replay()
            torch.cuda.synchronize()

            k_pages, v_pages = sc.split_vllm_kv_cache(kv_cache)
            u_dense_0 = runner._forward_single_request_dense_from_paged_kv(
                q_buf[0:1], k_pages, v_pages, bt[0, :16], 256
            )
            cos_dense = float(
                F.cosine_similarity(
                    u_dense_0.float().reshape(1, -1), out_buf[0:1].float().reshape(1, -1)
                ).item()
            )
            self.assertGreater(cos_dense, 0.9999, f"{mode}: dense passthrough cos={cos_dense}")

            for bi in (1, 2):
                sl = lens[bi]
                np_i = (sl + 15) // 16
                if mode == "hnsar":
                    u_ref, _ = runner._forward_hnsar_decode_request(
                        3, q_buf[bi : bi + 1], g_buf[bi : bi + 1], kv_cache, sc, bt[bi, :np_i], sl
                    )
                else:
                    u_ref, _ = runner._forward_tier1_decode_request(
                        3, q_buf[bi : bi + 1], g_buf[bi : bi + 1], kv_cache, sc, bt[bi, :np_i], sl
                    )
                cos_sp = float(
                    F.cosine_similarity(
                        u_ref.float().reshape(1, -1),
                        out_buf[bi : bi + 1].float().reshape(1, -1),
                    ).item()
                )
                self.assertGreater(cos_sp, 0.9999, f"{mode} sl={sl}: cos={cos_sp}")

            self.assertEqual(float(out_buf[3].abs().max().item()), 0.0)

    def test_08_unaligned_chunked_prefill_triton_parity_all_modes(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for zero-copy Triton unaligned chunked prefill test.")
        dev = torch.device("cuda")
        mock_layer = _MockVLLMAttnLayer()

        # Simulate realistic vLLM APC prefix-cached chunked prefill:
        #   chunk 0: tokens [0, 16)       (q_offset=0,    q_len=16,   seq_len=16   -> cached chat header!)
        #   chunk 1: tokens [16, 2064)    (q_offset=16,   q_len=2048, seq_len=2064 -> seq_len % 64 == 16!)
        #   chunk 2: tokens [2064, 2597)  (q_offset=2064, q_len=533,  seq_len=2597 -> unaligned % 64 & % 16!)
        total_len = 2597
        chunk_bounds = [(0, 16), (16, 2064), (2064, 2597)]
        budget = 512

        torch.manual_seed(202619)
        n_b = (total_len + 63) // 64
        blk_proto = F.normalize(torch.randn(1, 2, n_b, 1, 128, device=dev), dim=-1)
        # Match Muse-Glimmer-1.5-30B unit-RMS QK-norm (L2 norm ~ sqrt(128)) + qk_scale_factor=3.87:
        rms_scale = 128.0 ** 0.5
        k_all = (
            F.normalize(
                blk_proto + 0.30 * torch.randn(1, 2, n_b, 64, 128, device=dev), dim=-1
            )
            * rms_scale
        ).reshape(1, 2, n_b * 64, 128)[:, :, :total_len, :].to(torch.bfloat16)
        v_all = (torch.randn(1, 2, total_len, 128, device=dev) * 0.5).to(torch.bfloat16)
        k_blk_mean = k_all[:, :, ::64, :].repeat_interleave(16, dim=1)
        r_idx = torch.arange(n_b, device=dev)
        past_tgt1 = torch.full_like(r_idx, 1)
        past_tgt2 = torch.full_like(r_idx, 2)
        past_tgt3 = torch.full_like(r_idx, 3)
        past_tgt4 = torch.full_like(r_idx, 4)
        q_dir = (
            1.80 * k_blk_mean[:, :, past_tgt1, :]
            + 1.15 * k_blk_mean[:, :, past_tgt2, :]
            + 0.70 * k_blk_mean[:, :, past_tgt3, :]
            + 0.40 * k_blk_mean[:, :, past_tgt4, :]
            + 0.35 * k_blk_mean
            + 0.08 * rms_scale * torch.randn(1, 32, n_b, 128, device=dev)
        )
        q_all = (
            (F.normalize(q_dir, dim=-1) * (3.87 * 0.5 * rms_scale))
            .repeat_interleave(64, dim=2)[:, :, :total_len, :]
            .to(torch.bfloat16)
        )
        g_all = torch.sigmoid(
            torch.randn(1, 32, total_len, 128, device=dev, dtype=torch.bfloat16)
        )

        num_pages = (total_len + 15) // 16
        num_blocks = num_pages + 23
        perm = torch.randperm(num_blocks, device=dev)[:num_pages].to(torch.int32)
        kv_cache = torch.zeros((num_blocks, 2, 16, 256), dtype=torch.bfloat16, device=dev)
        all_slots: list[int] = []
        for t in range(total_len):
            pb = int(perm[t // 16].item())
            kv_cache[pb, :, t % 16, :128] = k_all[0, :, t, :]
            kv_cache[pb, :, t % 16, 128:] = v_all[0, :, t, :]
            all_slots.append(pb * 16 + (t % 16))
        slots_t = torch.tensor(all_slots, dtype=torch.long, device=dev)

        for mode in ("hnsar", "quest_calibrated", "quest_free"):
            runner = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(
                    enabled=True,
                    mode=mode,  # type: ignore[arg-type]
                    budget_label=str(budget),
                    budget_cap=budget,
                ),
                device=dev,
            )
            sc = runner.get_layer_summary_cache(3, kv_cache)
            k_pages, v_pages = sc.split_vllm_kv_cache(kv_cache)

            for c0, c1 in chunk_bounds:
                q_len = c1 - c0
                seq_len = c1
                np_c = (seq_len + 15) // 16
                meta = _MockFlashAttnMetadata(
                    num_actual_tokens=q_len,
                    max_query_len=q_len,
                    query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=dev),
                    max_seq_len=seq_len,
                    seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=dev),
                    block_table=perm[:np_c].unsqueeze(0),
                    slot_mapping=slots_t[c0:c1],
                )
                q_c = q_all[0, :, c0:c1, :].transpose(0, 1).contiguous()
                k_c = k_all[0, :, c0:c1, :].transpose(0, 1).contiguous()
                v_c = v_all[0, :, c0:c1, :].transpose(0, 1).contiguous()
                g_c = g_all[0, :, c0:c1, :].transpose(0, 1).contiguous()
                out_c = torch.zeros_like(q_c)

                runner.forward_global_layer(
                    layer_idx=3,
                    attn_layer=mock_layer,
                    query=q_c,
                    key=k_c,
                    value=v_c,
                    gate_sig=g_c,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    layer_slot_mapping=slots_t[c0:c1],
                    output=out_c,
                )
                self.assertTrue(bool(torch.isfinite(out_c).all().item()))

                if c0 == 0:
                    continue

                # Compare unaligned sparse Triton prefill against exact reference!
                with torch.no_grad():
                    if mode == "hnsar":
                        assert runner.hnsar_cores is not None
                        core = runner.hnsar_cores["3"]
                        u_ref = core.forward_prefill(
                            q_all[:, :, c0:c1, :],
                            k_all[:, :, :c1, :],
                            v_all[:, :, :c1, :],
                            g_all[:, :, c0:c1, :],
                            budget_cap=budget,
                            backend="reference",
                            q_offset=c0,
                        ).u_fused[0].transpose(0, 1)
                    else:
                        # Reference CPU-exact paged sparse attention using identical Tier-1 mask:
                        from muse_sparse.attention.baseline_quest_xattention import (
                            apply_remainder_offset_scaling,
                            build_tier1_prefill_block_mask,
                            score_xattention_blocks,
                        )

                        w_lh = (
                            runner.calib_params.w_by_layer[3]
                            if runner.calib_params is not None
                            else runner._ones_w32
                        )
                        delta_lh = (
                            runner.calib_params.delta_by_layer[3]
                            if runner.calib_params is not None
                            else runner._zeros_d32
                        )
                        assert runner.tier1_cfg is not None
                        gs_ref, qb0, _ = score_xattention_blocks(
                            q_tilde_bhsd=q_all[:, :, c0:c1, :],
                            k_tilde_bhsd=k_all[:, :, :c1, :],
                            gate_bhsd=g_all[:, :, c0:c1, :],
                            q_head_weights=w_lh,
                            q_offset=c0,
                            block_size=64,
                            stride=8,
                        )
                        m_ref = build_tier1_prefill_block_mask(
                            group_scores=gs_ref,
                            qb_start=qb0,
                            k_len=seq_len,
                            config=runner.tier1_cfg,
                        )
                        u_slc_ref, lse_slc_ref = runner._attend_block_sparse_prefill_from_paged_kv(
                            q_thd=q_c.cpu(),
                            k_pages=k_pages.cpu(),
                            v_pages=v_pages.cpu(),
                            req_blocks=perm[:np_c].cpu(),
                            blk_mask_2kv=m_ref.cpu(),
                            seq_len=seq_len,
                            q_offset=c0,
                            qb_start=qb0,
                            max_sel_kb=m_ref.shape[3],
                        )
                        u_slc_ref = u_slc_ref.to(dev)
                        lse_slc_ref = lse_slc_ref.to(dev)
                        if runner.tier1_cfg.calibrated:
                            nb_r = m_ref.shape[3]
                            mb_r = m_ref.shape[2]
                            b_idx = torch.arange(nb_r, device=dev, dtype=torch.int32)
                            vc64 = torch.clamp(seq_len - b_idx * 64, min=0, max=64)
                            q_pos = torch.arange(c0, c1, device=dev, dtype=torch.long)
                            qb_rel = (q_pos // 64) - qb0
                            qg_v = torch.arange(qb0, qb0 + mb_r, device=dev).view(1, mb_r, 1)
                            kg_v = torch.arange(nb_r, device=dev).view(1, 1, nb_r)
                            unsel = (kg_v < qg_v) & (~m_ref[0])
                            rem_qb = (unsel.to(torch.int32) * vc64.view(1, 1, nb_r)).sum(dim=-1)
                            n_rem_t = rem_qb.index_select(1, qb_rel).unsqueeze(0)
                            u_ref_4d, _ = apply_remainder_offset_scaling(
                                u_slc=u_slc_ref.transpose(0, 1).unsqueeze(0),
                                lse_slc=lse_slc_ref.transpose(0, 1).unsqueeze(0),
                                n_rem=n_rem_t,
                                delta_lh=delta_lh,
                                scale_with_log_n_rem=runner.tier1_cfg.remainder_scale_with_log_n_rem,
                            )
                            u_ref = u_ref_4d[0].transpose(0, 1)
                        else:
                            u_ref = u_slc_ref

                cos_chunk = float(
                    F.cosine_similarity(
                        u_ref.float().reshape(1, -1),
                        out_c.float().reshape(1, -1),
                    ).item()
                )
                self.assertGreater(
                    cos_chunk,
                    0.9999,
                    f"{mode} unaligned chunk [{c0}, {c1}) parity cos={cos_chunk}",
                )

            # Verify 100% phys3-keyed block64 cache hit rate for H-NSAR after unaligned chunked prefill:
            if mode == "hnsar":
                assert sc.blk64_tag is not None
                n_full_b64 = total_len // 64
                p0 = perm[0 : n_full_b64 * 4 : 4]
                p1 = perm[1 : n_full_b64 * 4 : 4]
                p2 = perm[2 : n_full_b64 * 4 : 4]
                p3 = perm[3 : n_full_b64 * 4 : 4].long()
                tags = sc.blk64_tag[p3]
                ok = (
                    (tags[:, :, 0] == p0.unsqueeze(-1))
                    & (tags[:, :, 1] == p1.unsqueeze(-1))
                    & (tags[:, :, 2] == p2.unsqueeze(-1))
                )
                self.assertTrue(bool(ok.all().item()))

    def test_09_ruler_64k_and_128k_generator_and_scorer(self) -> None:
        import time

        spec = importlib.util.spec_from_file_location(
            "run_head_to_head_benchmarks_ruler",
            str(REPO_ROOT / "scripts" / "run_head_to_head_benchmarks.py"),
        )
        assert spec is not None and spec.loader is not None
        h2h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h2h)

        # Verify canonical 11-suite registration and RULER target map:
        self.assertIn("ruler_64k", h2h.PLAN2_MULTIMODAL_BENCHMARKS)
        self.assertIn("ruler_128k", h2h.PLAN2_MULTIMODAL_BENCHMARKS)
        self.assertEqual(len(h2h.PLAN2_MULTIMODAL_BENCHMARKS), 11)
        self.assertEqual(h2h.RULER_BENCHMARK_TARGETS["ruler_64k"], 65536)
        self.assertEqual(h2h.RULER_BENCHMARK_TARGETS["ruler_128k"], 131072)
        self.assertEqual(len(h2h.RULER_TASKS), 13)

        # Verify deterministic generation, O(target_tokens) speed (< 1s/item), prompt structure,
        # gold presence, and exact scoring for both 64k and 128k across all 13 canonical tasks:
        for bench_id, target_toks in (("ruler_64k", 65536), ("ruler_128k", 131072)):
            t0 = time.monotonic()
            items_a = h2h.build_ruler_items(target_toks, 10, base_url=None, model_id="")
            elapsed = time.monotonic() - t0
            self.assertEqual(len(items_a), 130, f"{bench_id} must yield 130 items (13x10)")
            self.assertLess(
                elapsed / len(items_a),
                1.0,
                f"{bench_id} generation too slow: {elapsed:.2f}s for 130 items",
            )

            # Determinism check across repeated generation:
            items_b = h2h.build_ruler_items(target_toks, 1, base_url=None, model_id="")
            self.assertEqual(len(items_b), 13)
            by_id_a = {it["id"]: it for it in items_a}
            for it_b in items_b:
                self.assertEqual(it_b["prompt"], by_id_a[it_b["id"]]["prompt"])
                self.assertEqual(it_b["gold"], by_id_a[it_b["id"]]["gold"])

            # Verify all 13 tasks have 10 unique items, gold strings embedded in context, and scoring:
            counts: dict[str, int] = {}
            seen_ids: set[str] = set()
            for it in items_a:
                iid = it["id"]
                self.assertTrue(iid.startswith(f"ruler_{target_toks}_"))
                self.assertNotIn(iid, seen_ids)
                seen_ids.add(iid)
                st = it["subtask"]
                counts[st] = counts.get(st, 0) + 1
                self.assertGreater(len(it["gold"]), 0)
                self.assertIn("Question:", it["prompt"])
                # Scale sanity: 64k prompts > 150k chars, 128k prompts > 300k chars:
                self.assertGreater(len(it["prompt"]), target_toks * 2)
                # Every gold answer must appear inside the generated prompt:
                prompt_l = it["prompt"].lower()
                for g in it["gold"]:
                    self.assertIn(str(g).lower(), prompt_l)
                # Scorer exactness: full recall == 1.0, missing == 0.0:
                self.assertAlmostEqual(
                    h2h.score_ruler_item(", ".join(it["gold"]), it["gold"]), 1.0
                )
                self.assertAlmostEqual(
                    h2h.score_ruler_item("unrelated response without targets", it["gold"]),
                    0.0,
                )

            self.assertEqual(set(counts.keys()), set(h2h.RULER_TASKS))
            self.assertTrue(all(v == 10 for v in counts.values()))

    def test_10_uninitialized_nan_partial_kv_page_immunity(self) -> None:
        """Verify 100% NaN immunity when uninitialized trailing KV page slots hold NaN (0.0 * NaN guard)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Triton partial-page NaN immunity test")

        dev = torch.device("cuda")
        mock_layer = _MockVLLMAttnLayer()

        # Construct 3 partial-page test sequences (`seq_len % 16 != 0`):
        #   seq 0: len = 17   (exact live-probe trigger: 17 % 16 == 1 -> 15 NaN trailing slots, dense unified!)
        #   seq 1: len = 1585 (1585 % 16 == 1, sparse decode & mixed-batch decode)
        #   seq 2: len = 1603 (1603 % 16 == 3, sparse prefill chunk & batched decode)
        seq_lens_all = [17, 1585, 1603]
        max_len = max(seq_lens_all)
        budget = 512

        torch.manual_seed(202622)
        k_seqs: list[torch.Tensor] = []
        v_seqs: list[torch.Tensor] = []
        q_seqs: list[torch.Tensor] = []
        g_seqs: list[torch.Tensor] = []
        for s_len in seq_lens_all:
            k_s = (F.normalize(torch.randn(2, s_len, 128, device=dev), dim=-1) * (128.0 ** 0.5)).to(torch.bfloat16)
            v_s = (torch.randn(2, s_len, 128, device=dev) * 0.5).to(torch.bfloat16)
            q_s = (F.normalize(torch.randn(32, s_len, 128, device=dev), dim=-1) * (3.87 * 0.5 * (128.0 ** 0.5))).to(torch.bfloat16)
            g_s = torch.sigmoid(torch.randn(32, s_len, 128, device=dev, dtype=torch.bfloat16))
            k_seqs.append(k_s)
            v_seqs.append(v_s)
            q_seqs.append(q_s)
            g_seqs.append(g_s)

        pages_per_seq = [(s + 15) // 16 for s in seq_lens_all]
        total_used_pages = sum(pages_per_seq)
        num_blocks = total_used_pages + 32
        perm = torch.randperm(num_blocks, device=dev)[:total_used_pages].to(torch.int32)

        # Build two identical KV caches: one zero-initialized, one filled with float("nan") in ALL
        # unallocated blocks AND ALL unused trailing slots (`rem .. 15`) of every partial page!
        kv_zero = torch.zeros((num_blocks, 2, 16, 256), dtype=torch.bfloat16, device=dev)
        kv_nan = torch.full((num_blocks, 2, 16, 256), float("nan"), dtype=torch.bfloat16, device=dev)

        bts: list[torch.Tensor] = []
        slots_by_seq: list[torch.Tensor] = []
        cursor = 0
        for si, (s_len, np_s) in enumerate(zip(seq_lens_all, pages_per_seq)):
            p_seq = perm[cursor : cursor + np_s]
            cursor += np_s
            bts.append(p_seq)
            sl_list: list[int] = []
            for t in range(s_len):
                pb = int(p_seq[t // 16].item())
                off = t % 16
                kv_zero[pb, :, off, :128] = k_seqs[si][:, t, :]
                kv_zero[pb, :, off, 128:] = v_seqs[si][:, t, :]
                kv_nan[pb, :, off, :128] = k_seqs[si][:, t, :]
                kv_nan[pb, :, off, 128:] = v_seqs[si][:, t, :]
                sl_list.append(pb * 16 + off)
            slots_by_seq.append(torch.tensor(sl_list, dtype=torch.long, device=dev))
            # Confirm trailing slots of the last page genuinely contain NaN in kv_nan:
            last_pb = int(p_seq[-1].item())
            rem = s_len % 16
            self.assertGreater(rem, 0)
            self.assertTrue(bool(torch.isnan(kv_nan[last_pb, :, rem:, :]).all().item()))

        max_bt = max(pages_per_seq)
        bt_mat = torch.zeros((len(seq_lens_all), max_bt), dtype=torch.int32, device=dev)
        for si, p_seq in enumerate(bts):
            bt_mat[si, : p_seq.numel()] = p_seq

        for mode in ("hnsar", "quest_calibrated"):
            r_zero = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(enabled=True, mode=mode, budget_label=str(budget), budget_cap=budget),  # type: ignore[arg-type]
                device=dev,
            )
            r_nan = VLLMPagedGlobalSparseRunner(
                SparseServingConfig(enabled=True, mode=mode, budget_label=str(budget), budget_cap=budget),  # type: ignore[arg-type]
                device=dev,
            )

            # 1. Zero-copy Triton chunked sparse prefill on partial-page seq 2 (`q_offset=16`, `seq_len=1603 % 16 == 3`):
            c0, c1 = 16, seq_lens_all[2]
            q_pf = q_seqs[2][:, c0:c1, :].transpose(0, 1).contiguous()
            k_pf = k_seqs[2][:, c0:c1, :].transpose(0, 1).contiguous()
            v_pf = v_seqs[2][:, c0:c1, :].transpose(0, 1).contiguous()
            g_pf = g_seqs[2][:, c0:c1, :].transpose(0, 1).contiguous()
            meta_pf = _MockFlashAttnMetadata(
                num_actual_tokens=c1 - c0,
                max_query_len=c1 - c0,
                query_start_loc=torch.tensor([0, c1 - c0], dtype=torch.int32, device=dev),
                max_seq_len=c1,
                seq_lens=torch.tensor([c1], dtype=torch.int32, device=dev),
                block_table=bt_mat[2:3],
                slot_mapping=slots_by_seq[2][c0:c1],
            )
            # First prime page 0 summaries (tokens 0..15) so all summaries up to seq_len exist:
            for runner, kv_c in ((r_zero, kv_zero), (r_nan, kv_nan)):
                sc = runner.get_layer_summary_cache(3, kv_c)
                k_p, v_p = sc.split_vllm_kv_cache(kv_c)
                from muse_sparse.serving.triton_sparse_prefill import triton_update_prefill_req_summaries

                fpack = runner._hnsar_fast[3] if mode == "hnsar" else None
                for si, s_len in enumerate(seq_lens_all):
                    triton_update_prefill_req_summaries(
                        k_pages=k_p,
                        v_pages=v_p,
                        req_blocks=bt_mat[si],
                        p_start=0,
                        seq_len=s_len,
                        summary_cache=sc,
                        hnsar_pack=fpack,
                        only_if_dirty=False,
                    )

            out_pf_z = torch.zeros_like(q_pf)
            out_pf_n = torch.zeros_like(q_pf)
            r_zero.forward_global_layer(
                3, mock_layer, q_pf, k_pf, v_pf, g_pf, kv_zero, meta_pf, slots_by_seq[2][c0:c1], out_pf_z
            )
            r_nan.forward_global_layer(
                3, mock_layer, q_pf, k_pf, v_pf, g_pf, kv_nan, meta_pf, slots_by_seq[2][c0:c1], out_pf_n
            )
            self.assertTrue(bool(torch.isfinite(out_pf_n).all().item()), f"{mode} Triton prefill produced NaN/Inf!")
            cos_pf = float(F.cosine_similarity(out_pf_z.float().reshape(1, -1), out_pf_n.float().reshape(1, -1)).item())
            self.assertGreater(cos_pf, 0.9999, f"{mode} Triton prefill NaN-KV parity cos={cos_pf}")

            # 2. Mixed prefill + batched sparse decode (`max_query_len > 1` -> exercises PyTorch anchor/slc bmm paths!):
            #    Req 0: decode len=17 (dense passthrough), Req 1: decode len=1585 (sparse), Req 2: decode len=1603 (sparse),
            #    plus Req 3: 5-token chunked prefill on seq 2 (`1598..1603`) so `max_query_len = 5 > 1`!
            q_mix = torch.cat(
                [
                    q_seqs[0][:, -1:, :].transpose(0, 1),
                    q_seqs[1][:, -1:, :].transpose(0, 1),
                    q_seqs[2][:, -1:, :].transpose(0, 1),
                    q_seqs[2][:, -5:, :].transpose(0, 1),
                ],
                dim=0,
            ).contiguous()
            k_mix = torch.cat(
                [
                    k_seqs[0][:, -1:, :].transpose(0, 1),
                    k_seqs[1][:, -1:, :].transpose(0, 1),
                    k_seqs[2][:, -1:, :].transpose(0, 1),
                    k_seqs[2][:, -5:, :].transpose(0, 1),
                ],
                dim=0,
            ).contiguous()
            v_mix = torch.cat(
                [
                    v_seqs[0][:, -1:, :].transpose(0, 1),
                    v_seqs[1][:, -1:, :].transpose(0, 1),
                    v_seqs[2][:, -1:, :].transpose(0, 1),
                    v_seqs[2][:, -5:, :].transpose(0, 1),
                ],
                dim=0,
            ).contiguous()
            g_mix = torch.cat(
                [
                    g_seqs[0][:, -1:, :].transpose(0, 1),
                    g_seqs[1][:, -1:, :].transpose(0, 1),
                    g_seqs[2][:, -1:, :].transpose(0, 1),
                    g_seqs[2][:, -5:, :].transpose(0, 1),
                ],
                dim=0,
            ).contiguous()
            slots_mix = torch.cat(
                [slots_by_seq[0][-1:], slots_by_seq[1][-1:], slots_by_seq[2][-1:], slots_by_seq[2][-5:]],
                dim=0,
            )
            bt_mix = torch.cat([bt_mat, bt_mat[2:3]], dim=0)
            meta_mix = _MockFlashAttnMetadata(
                num_actual_tokens=int(q_mix.shape[0]),
                max_query_len=5,
                query_start_loc=torch.tensor([0, 1, 2, 3, 8], dtype=torch.int32, device=dev),
                max_seq_len=max_len,
                seq_lens=torch.tensor([17, 1585, 1603, 1603], dtype=torch.int32, device=dev),
                block_table=bt_mix,
                slot_mapping=slots_mix,
            )
            out_mix_z = torch.zeros_like(q_mix)
            out_mix_n = torch.zeros_like(q_mix)
            r_zero.forward_global_layer(
                3, mock_layer, q_mix, k_mix, v_mix, g_mix, kv_zero, meta_mix, slots_mix, out_mix_z
            )
            r_nan.forward_global_layer(
                3, mock_layer, q_mix, k_mix, v_mix, g_mix, kv_nan, meta_mix, slots_mix, out_mix_n
            )
            self.assertTrue(bool(torch.isfinite(out_mix_n).all().item()), f"{mode} mixed prefill+decode produced NaN/Inf!")
            cos_mix = float(F.cosine_similarity(out_mix_z.float().reshape(1, -1), out_mix_n.float().reshape(1, -1)).item())
            self.assertGreater(cos_mix, 0.9999, f"{mode} mixed prefill+decode NaN-KV parity cos={cos_mix}")

            # 3. FULL CUDAGraph pure-decode (`max_query_len == 1`, simultaneous dense seq_len=17 & sparse seq_lens=1585,1603!):
            q_dec = torch.cat(
                [q_seqs[i][:, -1:, :].transpose(0, 1) for i in range(3)], dim=0
            ).contiguous()
            k_dec = torch.cat(
                [k_seqs[i][:, -1:, :].transpose(0, 1) for i in range(3)], dim=0
            ).contiguous()
            v_dec = torch.cat(
                [v_seqs[i][:, -1:, :].transpose(0, 1) for i in range(3)], dim=0
            ).contiguous()
            g_dec = torch.cat(
                [g_seqs[i][:, -1:, :].transpose(0, 1) for i in range(3)], dim=0
            ).contiguous()
            slots_dec = torch.cat([slots_by_seq[i][-1:] for i in range(3)], dim=0)
            sl_dec = torch.tensor(seq_lens_all, dtype=torch.int32, device=dev)
            meta_dec = _MockFlashAttnMetadata(
                num_actual_tokens=3,
                max_query_len=1,
                query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
                max_seq_len=max_len,
                seq_lens=sl_dec,
                block_table=bt_mat,
                slot_mapping=slots_dec,
            )
            out_dec_z = torch.zeros_like(q_dec)
            out_dec_n = torch.zeros_like(q_dec)
            # Warmup + capture & replay inside a real CUDA graph on kv_nan!
            r_zero.forward_global_layer(
                3, mock_layer, q_dec, k_dec, v_dec, g_dec, kv_zero, meta_dec, slots_dec, out_dec_z
            )
            r_nan.forward_global_layer(
                3, mock_layer, q_dec, k_dec, v_dec, g_dec, kv_nan, meta_dec, slots_dec, out_dec_n
            )
            torch.cuda.synchronize()
            g_cg = torch.cuda.CUDAGraph()
            out_cg_n = torch.zeros_like(q_dec)
            with torch.cuda.graph(g_cg):
                r_nan.forward_global_layer(
                    3, mock_layer, q_dec, k_dec, v_dec, g_dec, kv_nan, meta_dec, slots_dec, out_cg_n
                )
            g_cg.replay()
            torch.cuda.synchronize()
            self.assertTrue(bool(torch.isfinite(out_dec_n).all().item()), f"{mode} Triton pure decode produced NaN/Inf!")
            self.assertTrue(bool(torch.isfinite(out_cg_n).all().item()), f"{mode} FULL CUDAGraph decode produced NaN/Inf!")
            cos_dec = float(F.cosine_similarity(out_dec_z.float().reshape(1, -1), out_cg_n.float().reshape(1, -1)).item())
            self.assertGreater(cos_dec, 0.9999, f"{mode} FULL CUDAGraph NaN-KV parity cos={cos_dec}")

            # 4. Simulate vLLM 0.35 ExtensibleKVCache shrink after FULL CUDAGraph capture:
            #    kv_cache.shape[0] shrinks (same base address) -> get_layer_summary_cache MUST keep
            #    the exact same buffer pointers so captured FULL CUDAGraphs never suffer use-after-free!
            sc_before = r_nan.get_layer_summary_cache(3, kv_nan)
            kv_shrunk = kv_nan[: max(1, total_used_pages)]
            sc_after = r_nan.get_layer_summary_cache(3, kv_shrunk)
            self.assertIs(sc_before, sc_after)
            self.assertEqual(sc_before.page_k_min.data_ptr(), sc_after.page_k_min.data_ptr())
            if sc_before.blk64_k_gate is not None and sc_after.blk64_k_gate is not None:
                self.assertEqual(
                    sc_before.blk64_k_gate.data_ptr(), sc_after.blk64_k_gate.data_ptr()
                )


if __name__ == "__main__":
    unittest.main()
