"""CPU-only read-only unit tests for multilingual READMEs (README.md, README_zh.md, README_ja.md).

Operational invariants:
1. Strictly CPU-only (zero PyTorch / CUDA / GPU imports) and strictly read-only.
2. Verifies cross-language switcher navigation across English, Simplified Chinese, and Japanese.
3. Verifies shared English visual chart embeds, relative link integrity, MITNC-1.0 licensing,
   H-NSAR design-lineage attribution, zero Markdown data tables, zero internal research jargon,
   and zero personal/workstation leaks.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LICENSE_BADGE = (
    "[![License: MITNC-1.0]"
    "(https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)"
)

README_SWITCHERS: dict[str, str] = {
    "README.md": "**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**",
    "README_zh.md": "**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**",
    "README_ja.md": "**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**",
}

REQUIRED_CHARTS: tuple[str, ...] = (
    "assets/architecture_overview.png",
    "assets/head_to_head_benchmarks.png",
    "assets/pareto_quality_vs_budget.png",
    "assets/scaling_speed_and_vram.png",
)

FORBIDDEN_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Tier-1/2", re.compile(r"\bTier-[12]\b", re.IGNORECASE)),
    ("legacy_tier1_prefix", re.compile(r"\btier1_[a-z0-9_]*\b", re.IGNORECASE)),
    ("Stage-3", re.compile(r"\bStage-3\b", re.IGNORECASE)),
    ("Two-Tier", re.compile(r"\bTwo-Tier\b", re.IGNORECASE)),
    ("Fine16", re.compile(r"\bFine16\b", re.IGNORECASE)),
)

# Hex-encoded workstation / personal tokens (zero raw literals in test source):
FORBIDDEN_HEX_LEAKS: tuple[tuple[str, str], ...] = (
    ("owner_username", "6c756f7869616f"),
    ("home_dir_prefix", "2f686f6d652f"),
    ("local_disk_mount", "7669727475616c4469736b"),
    ("mnt_mount_prefix", "2f6d6e742f"),
    ("local_conda_dir", "6d696e69636f6e6461"),
    ("agent_dot_dir", "2e67656d696e69"),
    ("agent_cli_name", "616e746967726176697479"),
    ("harness_worktree_dir", "2e67726170687472616a"),
    ("wsl_uppercase", "57534c"),
)

MARKDOWN_LINK_RX = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


class TestMultilingualReadmes(unittest.TestCase):
    """Validates README.md, README_zh.md, and README_ja.md without touching the GPU."""

    def _read_readme(self, filename: str) -> str:
        path = REPO_ROOT / filename
        self.assertTrue(path.is_file(), f"Missing README file: {filename}")
        return path.read_text(encoding="utf-8")

    def test_01_all_three_readmes_exist_with_native_scripts_and_section_parity(self) -> None:
        texts = {name: self._read_readme(name) for name in README_SWITCHERS}

        # Verify native Chinese & Japanese scripts are substantively present:
        zh_han_chars = re.findall(r"[\u4e00-\u9fff]", texts["README_zh.md"])
        ja_kana_chars = re.findall(r"[\u3040-\u30ff]", texts["README_ja.md"])
        self.assertGreater(len(zh_han_chars), 500, "README_zh.md lacks sufficient Chinese prose")
        self.assertGreater(len(ja_kana_chars), 500, "README_ja.md lacks sufficient Japanese kana prose")

        # Verify matching top-level `## ` section count across all 3 editions:
        h2_counts = {
            name: len([ln for ln in txt.splitlines() if ln.startswith("## ")])
            for name, txt in texts.items()
        }
        self.assertEqual(h2_counts["README.md"], 9)
        self.assertEqual(h2_counts["README_zh.md"], h2_counts["README.md"])
        self.assertEqual(h2_counts["README_ja.md"], h2_counts["README.md"])

    def test_02_top_language_switcher_immediately_below_mitnc_badge(self) -> None:
        for filename, expected_switcher in README_SWITCHERS.items():
            lines = self._read_readme(filename).splitlines()
            self.assertIn(LICENSE_BADGE, lines[:6], f"Missing MITNC-1.0 badge near top of {filename}")
            badge_idx = lines.index(LICENSE_BADGE)
            non_empty_after_badge = [
                ln.strip() for ln in lines[badge_idx + 1 : badge_idx + 5] if ln.strip()
            ]
            self.assertTrue(
                non_empty_after_badge,
                f"No content found after MITNC-1.0 badge in {filename}",
            )
            self.assertEqual(
                non_empty_after_badge[0],
                expected_switcher,
                f"Incorrect language switcher right below badge in {filename}",
            )

    def test_03_shared_english_charts_and_local_links_resolve(self) -> None:
        png_magic = b"\x89PNG\r\n\x1a\n"
        for chart_rel in REQUIRED_CHARTS:
            chart_path = REPO_ROOT / chart_rel
            self.assertTrue(chart_path.is_file(), f"Missing chart asset: {chart_rel}")
            self.assertTrue(
                chart_path.read_bytes().startswith(png_magic),
                f"Invalid PNG header in {chart_rel}",
            )

        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for chart_rel in REQUIRED_CHARTS:
                self.assertRegex(
                    txt,
                    re.compile(r"!\[[^\]]+\]\(" + re.escape(chart_rel) + r"\)"),
                    f"{filename} does not embed chart {chart_rel}",
                )

            # Verify every local relative Markdown link resolves to an existing repo file:
            for raw_target in MARKDOWN_LINK_RX.findall(txt):
                target = raw_target.strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_file = target.split("#", 1)[0]
                if not rel_file:
                    continue
                self.assertTrue(
                    (REPO_ROOT / rel_file).exists(),
                    f"Broken relative link in {filename}: {target}",
                )

    def test_04_required_license_attribution_reports_and_serving_tokens(self) -> None:
        required_tokens = (
            "MIT + NO CLAUDE License (MITNC-1.0)",
            "LicenseRef-MITNC-1.0",
            "https://github.com/LUOXIAO92/mitnc",
            "(LICENSE)",
            "reports/head_to_head_benchmarks.md",
            "results/head_to_head_benchmarks.json",
            "reports/benchmarks_and_configuration.md",
            "reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference",
            "reports/final_sparse_attention_report.md",
            "results/t10_final_pareto_metrics.json",
            "weights/hnsar_stage3_routers_bf16.safetensors",
            "configs/calibrated_qhead_weights.json",
            ".env.example",
            "Hybrid NoPE Sparse Attention Retrofit",
            "Quest / LServe",
            "XAttention",
            "SeerAttention-R",
            "NSA / InfLLM-v2",
            "Online-LSE",
            "output_gate_proj",
            "docker compose up -d",
            "LANGUAGE_MODEL_ONLY=0",
            "LIMIT_MM_PER_PROMPT",
            "MUSE_SPARSE_MODE",
            "MUSE_SPARSE_BUDGET",
            "MUSE_SPARSE_ENABLE",
            "quest_calibrated",
            "quest_free",
            "8,192",
            "4,096",
            "2,048",
            "19.97 GiB",
            "/v1/chat/completions",
        )
        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for token in required_tokens:
                self.assertIn(token, txt, f"{filename} missing required token: {token!r}")

    def test_05_zero_markdown_tables_across_all_readmes(self) -> None:
        table_sep_rx = re.compile(r"\|\s*:?-{3,}:?")
        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for line_no, line in enumerate(txt.splitlines(), 1):
                stripped = line.strip()
                self.assertFalse(
                    stripped.startswith("|")
                    or "| ---" in stripped
                    or "| :---" in stripped
                    or table_sep_rx.search(stripped) is not None,
                    f"Unexpected Markdown table syntax in {filename}:{line_no}: {line}",
                )

    def test_06_zero_internal_jargon_and_zero_personal_leaks(self) -> None:
        forbidden_leaks = [
            (label, bytes.fromhex(hx).decode("utf-8"))
            for label, hx in FORBIDDEN_HEX_LEAKS
        ]

        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for line_no, line in enumerate(txt.splitlines(), 1):
                for label, rx in FORBIDDEN_JARGON_PATTERNS:
                    m = rx.search(line)
                    self.assertIsNone(
                        m,
                        f"Internal jargon [{label}] found in {filename}:{line_no}: "
                        f"{m.group(0) if m else ''!r}",
                    )
                for label, token in forbidden_leaks:
                    self.assertNotIn(
                        token,
                        line,
                        f"Personal/workstation token [{label}] leaked in {filename}:{line_no}",
                    )


if __name__ == "__main__":
    unittest.main()
