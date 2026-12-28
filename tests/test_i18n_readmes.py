"""CPU-only read-only unit tests for multilingual ``NoPE-Indexer`` READMEs (EN / ZH / JA).

Operational invariants:
1. Strictly CPU-only (zero PyTorch / CUDA / GPU imports) and strictly read-only.
2. Verifies cross-language switcher navigation across English, Simplified Chinese, and Japanese.
3. Verifies shared English visual chart embeds, relative link integrity, MITNC-1.0 licensing,
   zero Markdown tables, zero banned internal/legacy codewords, and zero personal leaks.
"""

from __future__ import annotations

from pathlib import Path
import re
import unittest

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
    "assets/nope_indexer_architecture.png",
    "assets/nope_indexer_quantized_hero.png",
    "assets/nope_indexer_e2e_speed_and_breakdown.png",
)

# Banned legacy & internal research shorthand that MUST NOT appear in README.md / README_zh.md / README_ja.md:
FORBIDDEN_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Phase-2", re.compile(r"Phase-2", re.IGNORECASE)),
    ("Phase-3", re.compile(r"Phase-3", re.IGNORECASE)),
    ("Landmark-", re.compile(r"Landmark-", re.IGNORECASE)),
    ("H-NSAR", re.compile(r"H-NSAR", re.IGNORECASE)),
    ("Quest-", re.compile(r"Quest-", re.IGNORECASE)),
    ("Tier-", re.compile(r"Tier-", re.IGNORECASE)),
    ("Stage-3", re.compile(r"Stage-3", re.IGNORECASE)),
    ("Fine16", re.compile(r"Fine16", re.IGNORECASE)),
    ("cmp=ON", re.compile(r"cmp=ON", re.IGNORECASE)),
    ("cmp=OFF", re.compile(r"cmp=OFF", re.IGNORECASE)),
    ("Unit-Scale NVFP4", re.compile(r"Unit-Scale\s+NVFP4", re.IGNORECASE)),
)

# Hex-encoded workstation / personal / forbidden external tokens (zero raw literals in test source):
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
    ("forbidden_external_handle", "74616d616e656b6f6b6f726f"),
    ("forbidden_internal_indexer_tag", "7173615f696e6465786572"),
)

MARKDOWN_LINK_RX = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


class TestMultilingualReadmes(unittest.TestCase):
    """Validates ``README.md``, ``README_zh.md``, and ``README_ja.md`` on CPU."""

    def _read_readme(self, filename: str) -> str:
        path = REPO_ROOT / filename
        self.assertTrue(path.is_file(), f"Missing README file: {filename}")
        return path.read_text(encoding="utf-8")

    def test_01_all_three_readmes_exist_with_native_scripts_and_section_parity(self) -> None:
        texts = {name: self._read_readme(name) for name in README_SWITCHERS}

        zh_han_chars = re.findall(r"[\u4e00-\u9fff]", texts["README_zh.md"])
        ja_kana_chars = re.findall(r"[\u3040-\u30ff]", texts["README_ja.md"])
        self.assertGreater(len(zh_han_chars), 500, "README_zh.md lacks sufficient Chinese prose")
        self.assertGreater(len(ja_kana_chars), 500, "README_ja.md lacks sufficient Japanese kana prose")

        h2_counts = {
            name: len([ln for ln in txt.splitlines() if ln.startswith("## ")])
            for name, txt in texts.items()
        }
        self.assertEqual(h2_counts["README.md"], 7)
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
            self.assertTrue(non_empty_after_badge)
            self.assertEqual(non_empty_after_badge[0], expected_switcher)

    def test_03_shared_english_charts_and_local_links_resolve(self) -> None:
        png_magic = b"\x89PNG\r\n\x1a\n"
        for chart_rel in REQUIRED_CHARTS:
            chart_path = REPO_ROOT / chart_rel
            self.assertTrue(chart_path.is_file(), f"Missing chart asset: {chart_rel}")
            raw_bytes = chart_path.read_bytes()
            self.assertGreater(len(raw_bytes), 10_000, f"Chart asset unexpectedly small: {chart_rel}")
            self.assertTrue(
                raw_bytes.startswith(png_magic),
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

    def test_04_required_nope_indexer_fairness_serving_export_and_license_tokens(self) -> None:
        required_tokens = (
            "NoPE-Indexer",
            "MIT + NO CLAUDE License (MITNC-1.0)",
            "LicenseRef-MITNC-1.0",
            "https://github.com/LUOXIAO92/mitnc",
            "(LICENSE)",
            "weights/nope_indexer_fp8.safetensors",
            "weights/nope_indexer_manifest.json",
            "reports/nope_indexer_benchmarks_and_prefill.md",
            "reports/configuration_and_gguf_export.md",
            "results/nope_indexer_e2e_speed_and_swa_breakdown.json",
            "results/nope_indexer_quantized_benchmarks.json",
            "archive/README.md",
            "NVFP4",
            "GGUF Q4_K_M",
            "BF16 Full Attention",
            "4-Bit Index Cache",
            "72 B/vec",
            "58.5 MiB",
            "1,664 MiB",
            "78 MiB",
            "68.38 MiB",
            "±1σ",
            "256k",
            "65.9",
            "33.8",
            "107.2",
            "79.5",
            "SWA-2048",
            "39.2%",
            "0.0556",
            "0.1724",
            "3.10×",
            "W4A16 + Q6_K",
            "W4A4",
            "MUSE_SPARSE_MODE=nope_indexer",
            "MUSE_SPARSE_BUDGET=4096",
            "MUSE_SPARSE_BACKGROUND_SUMMARY",
            "MUSE_SPARSE_INDEX_CACHE",
            "LANGUAGE_MODEL_ONLY=0",
            "docker compose up -d",
            "scripts/export_merged_bf16_and_gguf.py",
            "src/muse_sparse/runtime/q4_gguf_model.py",
            "llama.cpp",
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

    def test_06_zero_banned_jargon_and_zero_personal_leaks(self) -> None:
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
                        f"Banned jargon [{label}] found in {filename}:{line_no}: "
                        f"{m.group(0) if m else ''!r}",
                    )
                for label, token in forbidden_leaks:
                    hay = line.lower() if label.startswith("forbidden_") else line
                    self.assertNotIn(
                        token,
                        hay,
                        f"Forbidden leak [{label}] found in {filename}:{line_no}",
                    )


if __name__ == "__main__":
    unittest.main()
