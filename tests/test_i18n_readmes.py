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
import unicodedata
import unittest
import xml.etree.ElementTree as ET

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
REQUIRED_BACKGROUND_SUMMARY_SVG = "assets/nope_indexer_background_summary.svg"
COMPANION_LINEAR_X_CHART = "assets/nope_indexer_e2e_speed_linear_x_comparison.png"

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
_ASCII_PUNCT: frozenset[str] = frozenset(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")


def _is_cm_whitespace(ch: str | None) -> bool:
    if ch is None:
        return True
    return ch in (" ", "\t", "\n", "\r", "\f") or unicodedata.category(ch) == "Zs"


def _is_cm_punct_or_symbol(ch: str | None) -> bool:
    if ch is None:
        return False
    return ch in _ASCII_PUNCT or unicodedata.category(ch)[0] in ("P", "S")


def _is_cm_strict_punct(ch: str | None) -> bool:
    if ch is None:
        return False
    return ch in _ASCII_PUNCT or unicodedata.category(ch)[0] == "P"


def _is_strict_left_flanking(prev_ch: str | None, next_ch: str | None) -> bool:
    """CommonMark/cmark-gfm left-flanking check (conservative across 0.29 & 0.31.2)."""
    if _is_cm_whitespace(next_ch):
        return False
    if _is_cm_punct_or_symbol(next_ch):
        return _is_cm_whitespace(prev_ch) or _is_cm_strict_punct(prev_ch)
    return True


def _is_strict_right_flanking(prev_ch: str | None, next_ch: str | None) -> bool:
    """CommonMark/cmark-gfm right-flanking check (conservative across 0.29 & 0.31.2)."""
    if _is_cm_whitespace(prev_ch):
        return False
    if _is_cm_punct_or_symbol(prev_ch):
        return _is_cm_whitespace(next_ch) or _is_cm_strict_punct(next_ch)
    return True


def _find_commonmark_bold_flanking_violations(text: str, source_name: str) -> list[str]:
    """Return all CommonMark ``**...**`` flanking-delimiter violations outside code blocks/spans."""
    violations: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_no, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        m_fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if m_fence:
            tok = m_fence.group(1)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
            elif (
                tok[0] == fence_char
                and len(tok) >= fence_len
                and stripped[len(tok) :].strip() == ""
            ):
                in_fence = False
            continue
        if in_fence:
            continue

        # Mask inline code spans (supporting arbitrary N-backtick spans) so ``**``
        # inside inline code is ignored while ``**`` adjacent to backticks sees '`'.
        n = len(line)
        inside_code = [False] * n
        i = 0
        while i < n:
            if line[i] == "`":
                j = i
                while j < n and line[j] == "`":
                    j += 1
                tick_len = j - i
                k = j
                found = -1
                while k < n:
                    if line[k] == "`":
                        k2 = k
                        while k2 < n and line[k2] == "`":
                            k2 += 1
                        if k2 - k == tick_len:
                            found = k
                            break
                        k = k2
                    else:
                        k += 1
                if found != -1:
                    for p in range(i, found + tick_len):
                        inside_code[p] = True
                    i = found + tick_len
                    continue
                i = j
            else:
                i += 1

        runs: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if not inside_code[i] and line[i] == "*":
                if i > 0 and line[i - 1] == "\\":
                    i += 1
                    continue
                j = i
                while j < n and not inside_code[j] and line[j] == "*":
                    j += 1
                if j - i >= 2:
                    runs.append((i, j))
                i = j
            else:
                i += 1

        if len(runs) % 2 != 0:
            violations.append(
                f"{source_name}:{line_no}: unbalanced '**' runs (count={len(runs)}): {line}"
            )
            continue

        for idx in range(0, len(runs), 2):
            open_s, open_e = runs[idx]
            close_s, close_e = runs[idx + 1]
            open_prev = line[open_s - 1] if open_s > 0 else None
            open_next = line[open_e] if open_e < n else None
            close_prev = line[close_s - 1] if close_s > 0 else None
            close_next = line[close_e] if close_e < n else None

            inner = line[open_e:close_s]
            if not any(ch.isalnum() for ch in inner):
                ctx = line[max(0, open_s - 12) : min(n, close_e + 12)]
                violations.append(
                    f"{source_name}:{line_no}: empty or punctuation-only bold span "
                    f"(likely nested '**'): {inner!r} in {ctx!r}"
                )
            if not _is_strict_left_flanking(open_prev, open_next):
                ctx = line[max(0, open_s - 12) : min(n, open_e + 16)]
                violations.append(
                    f"{source_name}:{line_no}: non-left-flanking opening '**' "
                    f"(prev={open_prev!r}, next={open_next!r}): {ctx!r}"
                )
            if not _is_strict_right_flanking(close_prev, close_next):
                ctx = line[max(0, close_s - 16) : min(n, close_e + 12)]
                violations.append(
                    f"{source_name}:{line_no}: non-right-flanking closing '**' "
                    f"(prev={close_prev!r}, next={close_next!r}): {ctx!r}"
                )

    return violations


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
        for chart_rel in (*REQUIRED_CHARTS, COMPANION_LINEAR_X_CHART):
            chart_path = REPO_ROOT / chart_rel
            self.assertTrue(chart_path.is_file(), f"Missing chart asset: {chart_rel}")
            raw_bytes = chart_path.read_bytes()
            self.assertGreater(len(raw_bytes), 10_000, f"Chart asset unexpectedly small: {chart_rel}")
            self.assertTrue(
                raw_bytes.startswith(png_magic),
                f"Invalid PNG header in {chart_rel}",
            )

        svg_path = REPO_ROOT / REQUIRED_BACKGROUND_SUMMARY_SVG
        self.assertTrue(svg_path.is_file(), f"Missing SVG asset: {REQUIRED_BACKGROUND_SUMMARY_SVG}")
        svg_bytes = svg_path.read_bytes()
        self.assertGreater(
            len(svg_bytes),
            5_000,
            f"SVG asset unexpectedly small: {REQUIRED_BACKGROUND_SUMMARY_SVG}",
        )
        svg_text = svg_bytes.decode("utf-8")
        self.assertIn("<svg", svg_text)
        self.assertNotIn("<script", svg_text.lower())
        self.assertNotIn("<foreignobject", svg_text.lower())
        svg_text_without_ns = svg_text.replace("http://www.w3.org/2000/svg", "")
        self.assertNotIn("http://", svg_text_without_ns.lower())
        self.assertNotIn("https://", svg_text_without_ns.lower())

        svg_tree = ET.parse(svg_path)
        svg_root = svg_tree.getroot()
        self.assertTrue(svg_root.tag.endswith("svg"), f"Unexpected SVG root tag: {svg_root.tag}")
        for elem in svg_tree.iter():
            local_tag = elem.tag.rsplit("}", 1)[-1].lower()
            self.assertNotIn(local_tag, ("script", "foreignobject"))
            for attr_name, attr_val in elem.attrib.items():
                val_lower = attr_val.lower()
                self.assertNotIn(
                    "http://",
                    val_lower,
                    f"External HTTP reference in SVG {attr_name}={attr_val!r}",
                )
                self.assertNotIn(
                    "https://",
                    val_lower,
                    f"External HTTPS reference in SVG {attr_name}={attr_val!r}",
                )

        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for chart_rel in (*REQUIRED_CHARTS, REQUIRED_BACKGROUND_SUMMARY_SVG):
                self.assertRegex(
                    txt,
                    re.compile(r"!\[[^\]]+\]\(" + re.escape(chart_rel) + r"\)"),
                    f"{filename} does not embed chart {chart_rel}",
                )
            self.assertRegex(
                txt,
                re.compile(r"(?<!!)\[[^\]]+\]\(" + re.escape(COMPANION_LINEAR_X_CHART) + r"\)"),
                f"{filename} does not reference companion chart {COMPANION_LINEAR_X_CHART} as a text link",
            )
            self.assertNotRegex(
                txt,
                re.compile(r"!\[[^\]]*\]\(" + re.escape(COMPANION_LINEAR_X_CHART) + r"\)"),
                f"{filename} should link (not inline-embed) companion chart {COMPANION_LINEAR_X_CHART}",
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

        bench_report = (REPO_ROOT / "reports" / "nope_indexer_benchmarks_and_prefill.md").read_text(
            encoding="utf-8"
        )
        self.assertRegex(
            bench_report,
            re.compile(
                r"(?<!!)\[[^\]]*"
                + re.escape(COMPANION_LINEAR_X_CHART)
                + r"[^\]]*\]\(\.\./"
                + re.escape(COMPANION_LINEAR_X_CHART)
                + r"\)"
            ),
            f"reports/nope_indexer_benchmarks_and_prefill.md missing companion link to {COMPANION_LINEAR_X_CHART}",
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
            "inject-gguf",
            "assets/nope_indexer_background_summary.svg",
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

    def test_07_commonmark_bold_flanking_delimiters_across_all_active_docs(self) -> None:
        # Sanity self-checks so the detector cannot silently become vacuous:
        self.assertTrue(
            _find_commonmark_bold_flanking_violations(
                "保持全部 **39 个局部滑动窗口层（`SWA-2048`，固定 `78 MiB` KV）**与",
                "<self-check-close>",
            )
        )
        self.assertTrue(
            _find_commonmark_bold_flanking_violations(
                "針對**`4,096`**预算",
                "<self-check-open>",
            )
        )
        self.assertTrue(
            _find_commonmark_bold_flanking_violations(
                "`128k` では **`39-SWA` と `52-MLP` の双方を上回り第 1 位（`9.95 s`、**`39.2%`**）** となります。",
                "<self-check-nested-punct-only>",
            )
        )
        self.assertEqual(
            _find_commonmark_bold_flanking_violations(
                "保持全部 **39 个局部滑动窗口层**（`SWA-2048`，固定 `78 MiB` KV）与 **`4,096` 默认预算**（`128k`）下",
                "<self-check-clean>",
            ),
            [],
        )

        active_docs: list[Path] = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "README_zh.md",
            REPO_ROOT / "README_ja.md",
            REPO_ROOT / "archive" / "README.md",
            *sorted((REPO_ROOT / "reports").glob("*.md")),
        ]
        self.assertGreaterEqual(len(active_docs), 6)

        all_violations: list[str] = []
        for doc_path in active_docs:
            self.assertTrue(doc_path.is_file(), f"Missing active doc: {doc_path}")
            rel_name = str(doc_path.relative_to(REPO_ROOT))
            all_violations.extend(
                _find_commonmark_bold_flanking_violations(
                    doc_path.read_text(encoding="utf-8"),
                    rel_name,
                )
            )

        self.assertEqual(
            all_violations,
            [],
            "CommonMark/GitHub bold '**' flanking-delimiter violations detected:\n"
            + "\n".join(all_violations),
        )


if __name__ == "__main__":
    unittest.main()
