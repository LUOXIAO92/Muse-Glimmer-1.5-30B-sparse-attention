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
HF_WEIGHTS_BADGE = (
    "[![Hugging Face: NoPE-Indexer]"
    "(https://img.shields.io/badge/Hugging%20Face-NoPE--Indexer-FFD21E?logo=huggingface&logoColor=000)]"
    "(https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)"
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

REQUIRED_ARXIV_PROVENANCE_URLS: tuple[str, ...] = (
    "https://arxiv.org/abs/2502.11089",
    "https://arxiv.org/abs/2509.24663",
    "https://arxiv.org/abs/2508.02124",
    "https://arxiv.org/abs/2403.09636",
    "https://arxiv.org/abs/1805.02867",
    "https://arxiv.org/abs/2205.14135",
    "https://arxiv.org/abs/2007.04825",
    "https://arxiv.org/abs/2310.11960",
)

FORBIDDEN_SVG_FORMULA_TOKENS: tuple[str, ...] = (
    "=",
    "∑",
    "Σ",
    "π",
    "λ",
    "γ",
    "ψ",
    "α",
    "σ",
    "φ",
    "softmax",
    "ln(",
    "exp(",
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
    ("Background Summary v1/v2", re.compile(r"Background\s+Summary\s+v[12]\b", re.IGNORECASE)),
    ("ZH/JA BG Summary v1/v2", re.compile(r"背景(?:摘要|要約)\s*v[12]\b", re.IGNORECASE)),
    ("BG v1/v2", re.compile(r"\bBG\s+v[12]\b", re.IGNORECASE)),
    ("upgraded in v2", re.compile(r"upgraded\s+in\s+v2\b", re.IGNORECASE)),
    ("v1 prose jargon", re.compile(r"(?<![/\w.-])v1(?![/\w.-])", re.IGNORECASE)),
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


_TEXT_LIKE_COMMANDS: tuple[str, ...] = (r"\text", r"\mathrm", r"\operatorname")
_GITHUB_DISALLOWED_MATH_MACROS: tuple[str, ...] = (
    r"\operatorname",
    r"\DeclareMathOperator",
    r"\newcommand",
    r"\renewcommand",
    r"\providecommand",
    r"\def",
    r"\gdef",
    r"\edef",
    r"\xdef",
    r"\let",
    r"\futurelet",
    r"\href",
    r"\url",
    r"\htmlClass",
    r"\htmlId",
    r"\htmlStyle",
    r"\htmlData",
    r"\cssId",
    r"\class",
    r"\style",
    r"\bbox",
    r"\unicode",
    r"\mmlToken",
    r"\require",
    r"\includegraphics",
    r"\dfrac",
)
_GITHUB_DISALLOWED_MATH_MACRO_RX = re.compile(
    r"(?:" + "|".join(re.escape(m) for m in _GITHUB_DISALLOWED_MATH_MACROS) + r")(?![A-Za-z])"
)
_INLINE_FORBIDDEN_ESCAPES: tuple[str, ...] = (r"\\", r"\|", r"\_", r"\{", r"\}", r"\,", r"\;", r"\!")
_DISPLAY_FORBIDDEN_ESCAPES: tuple[str, ...] = (r"\\", r"\|", r"\_", r"\{", r"\}")
_ALLOWED_BEFORE_INLINE_MATH: frozenset[str] = frozenset({" ", "\t", "(", "["})
_ALLOWED_AFTER_INLINE_MATH: frozenset[str] = frozenset(
    {" ", "\t", ".", ",", ";", ":", ")", "]", "）", "，", "。", "、", "：", "；"}
)


def _github_heading_slug(raw_heading: str) -> str:
    """Compute GitHub's exact cmark-gfm / github-slugger anchor ID for a Markdown heading."""
    cleaned = raw_heading.strip().replace("`", "")
    lowered = cleaned.lower()
    kept: list[str] = []
    for ch in lowered:
        if ch in ("-", "_", " ") or unicodedata.category(ch)[0] in ("L", "M", "N"):
            kept.append(ch)
    return "".join(kept).replace(" ", "-")


def _collect_github_heading_slugs(markdown_text: str) -> set[str]:
    """Collect all GitHub heading anchor slugs (with duplicate -1, -2 suffixing) outside code fences."""
    slugs: set[str] = set()
    seen_counts: dict[str, int] = {}
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in markdown_text.splitlines():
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

        m_hdr = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if not m_hdr:
            continue
        base_slug = _github_heading_slug(m_hdr.group(2))
        count = seen_counts.get(base_slug, 0)
        seen_counts[base_slug] = count + 1
        slugs.add(base_slug if count == 0 else f"{base_slug}-{count}")
    return slugs


def _commonmark_underscore_can_open(line: str, u_s: int, u_e: int) -> bool:
    """Return True if CommonMark (0.29 cmark-gfm or 0.31.2) treats '_' run [u_s, u_e) as can_open."""
    prev_ch = line[u_s - 1] if u_s > 0 else None
    next_ch = line[u_e] if u_e < len(line) else None
    prev_is_ws = _is_cm_whitespace(prev_ch)
    next_is_ws = _is_cm_whitespace(next_ch)
    if next_is_ws:
        return False
    for is_punct in (_is_cm_strict_punct, _is_cm_punct_or_symbol):
        left_flanking = (not is_punct(next_ch)) or prev_is_ws or is_punct(prev_ch)
        right_flanking = (not prev_is_ws) and (
            (not is_punct(prev_ch)) or next_is_ws or is_punct(next_ch)
        )
        if left_flanking and ((not right_flanking) or is_punct(prev_ch)):
            return True
    return False


def _find_underscores_in_text_commands(expr: str) -> list[str]:
    """Return any \\text{...}, \\mathrm{...}, or \\operatorname{...} argument containing '_'."""
    bad: list[str] = []
    n = len(expr)
    for cmd in _TEXT_LIKE_COMMANDS:
        start = 0
        while True:
            idx = expr.find(cmd, start)
            if idx == -1:
                break
            after = idx + len(cmd)
            if after < n and expr[after].isalpha():
                start = after
                continue
            pos = after
            while pos < n and expr[pos].isspace():
                pos += 1
            if pos < n and expr[pos] == "{":
                depth = 1
                k = pos + 1
                while k < n and depth > 0:
                    if expr[k] == "{" and expr[k - 1] != "\\":
                        depth += 1
                    elif expr[k] == "}" and expr[k - 1] != "\\":
                        depth -= 1
                    k += 1
                arg = expr[pos + 1 : k - 1] if depth == 0 else expr[pos + 1 :]
                if "_" in arg:
                    bad.append(f"{cmd}{{{arg}}}")
                start = k
            else:
                start = after
    return bad


def _find_github_gfm_katex_math_violations(text: str, source_name: str) -> list[str]:
    """Validate 100% GitHub cmark-gfm + KaTeX math rendering safety across Markdown prose."""
    violations: list[str] = []
    lines = text.splitlines()
    total_lines = len(lines)
    in_fence = False
    fence_char = ""
    fence_len = 0

    in_display = False
    display_open_line = 0
    display_buf: list[str] = []

    for idx, line in enumerate(lines):
        line_no = idx + 1
        stripped = line.lstrip()
        m_fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if not in_display and m_fence:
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

        if in_display:
            if line == "$$":
                if not display_buf:
                    violations.append(
                        f"{source_name}:{display_open_line}: empty '$$' display math block"
                    )
                if idx + 1 < total_lines and lines[idx + 1] != "":
                    violations.append(
                        f"{source_name}:{line_no}: closing '$$' must be followed by a blank line"
                    )
                body = "\n".join(display_buf)
                for bad_cmd in _find_underscores_in_text_commands(body):
                    violations.append(
                        f"{source_name}:{display_open_line}: '_' forbidden inside {bad_cmd}"
                    )
                for esc_tok in _DISPLAY_FORBIDDEN_ESCAPES:
                    if esc_tok in body:
                        violations.append(
                            f"{source_name}:{display_open_line}: forbidden '{esc_tok}' inside '$$' block"
                        )
                for bad_macro in _GITHUB_DISALLOWED_MATH_MACRO_RX.findall(body):
                    violations.append(
                        f"{source_name}:{display_open_line}: GitHub-disallowed LaTeX macro "
                        f"'{bad_macro}' inside '$$' block"
                    )
                in_display = False
                display_buf = []
                continue

            if line.strip() == "":
                violations.append(
                    f"{source_name}:{line_no}: blank line forbidden inside '$$' display block "
                    f"(opened at line {display_open_line})"
                )
            elif "$$" in line:
                violations.append(
                    f"{source_name}:{line_no}: non-column-0 or inline '$$' inside display block: {line!r}"
                )
            else:
                display_buf.append(line)
            continue

        if line == "$$":
            if idx > 0 and lines[idx - 1] != "":
                violations.append(
                    f"{source_name}:{line_no}: opening '$$' must be preceded by a blank line"
                )
            in_display = True
            display_open_line = line_no
            display_buf = []
            continue

        # Left-to-right inline code & inline math scanner on regular Markdown lines:
        n = len(line)
        i = 0
        while i < n:
            ch = line[i]
            if ch == "`":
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
                    i = found + tick_len
                    continue
                i = j
                continue

            if ch == "$" and not (i > 0 and line[i - 1] == "\\"):
                if i + 1 < n and line[i + 1] == "$":
                    violations.append(
                        f"{source_name}:{line_no}: '$$' must sit alone at column 0 on its own line: {line!r}"
                    )
                    break

                # Locate closing unescaped single '$':
                k = i + 1
                close_idx = -1
                while k < n:
                    if line[k] == "$" and line[k - 1] != "\\":
                        if k + 1 < n and line[k + 1] == "$":
                            violations.append(
                                f"{source_name}:{line_no}: unexpected '$$' on inline line: {line!r}"
                            )
                            close_idx = -2
                            break
                        close_idx = k
                        break
                    k += 1

                if close_idx == -2:
                    break
                if close_idx == -1:
                    violations.append(
                        f"{source_name}:{line_no}: unclosed inline '$' delimiter: {line!r}"
                    )
                    break

                inner = line[i + 1 : close_idx]
                span_repr = f"${inner}$"
                if not inner or inner[0].isspace() or inner[-1].isspace():
                    violations.append(
                        f"{source_name}:{line_no}: empty or space-padded inline math {span_repr!r}"
                    )
                if "`" in inner:
                    violations.append(
                        f"{source_name}:{line_no}: backtick forbidden inside inline math {span_repr!r}"
                    )
                for bad_cmd in _find_underscores_in_text_commands(inner):
                    violations.append(
                        f"{source_name}:{line_no}: '_' forbidden inside {bad_cmd} in {span_repr!r}"
                    )
                for esc_tok in _INLINE_FORBIDDEN_ESCAPES:
                    if esc_tok in inner:
                        violations.append(
                            f"{source_name}:{line_no}: cmark-gfm unsafe escape '{esc_tok}' in inline math {span_repr!r}"
                        )
                for bad_macro in _GITHUB_DISALLOWED_MATH_MACRO_RX.findall(inner):
                    violations.append(
                        f"{source_name}:{line_no}: GitHub-disallowed LaTeX macro "
                        f"'{bad_macro}' in inline math {span_repr!r}"
                    )
                if inner.count("_") > 1:
                    violations.append(
                        f"{source_name}:{line_no}: >1 '_' ({inner.count('_')}) in inline math risks cmark-gfm <em> pairing: {span_repr!r}"
                    )

                # Check CommonMark '_' emphasis can_open on every '_' run inside inline $...$:
                u_pos = i + 1
                while u_pos < close_idx:
                    if line[u_pos] == "_" and line[u_pos - 1] != "\\":
                        u_end = u_pos
                        while u_end < close_idx and line[u_end] == "_":
                            u_end += 1
                        if _commonmark_underscore_can_open(line, u_pos, u_end):
                            violations.append(
                                f"{source_name}:{line_no}: CommonMark can_open=True '_' inside inline math "
                                f"(use ' _ ' around '_'): {span_repr!r}"
                            )
                        u_pos = u_end
                    else:
                        u_pos += 1

                prev_ch = line[i - 1] if i > 0 else None
                next_ch = line[close_idx + 1] if close_idx + 1 < n else None
                if prev_ch is not None and prev_ch not in _ALLOWED_BEFORE_INLINE_MATH:
                    violations.append(
                        f"{source_name}:{line_no}: missing space before inline math (prev={prev_ch!r}) around {span_repr!r}"
                    )
                if next_ch is not None and next_ch not in _ALLOWED_AFTER_INLINE_MATH:
                    violations.append(
                        f"{source_name}:{line_no}: missing space after inline math (next={next_ch!r}) around {span_repr!r}"
                    )

                i = close_idx + 1
                continue

            i += 1

    if in_display:
        violations.append(
            f"{source_name}:{display_open_line}: unclosed '$$' display math block at EOF"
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
        self.assertEqual(h2_counts["README.md"], 8)
        self.assertEqual(h2_counts["README_zh.md"], h2_counts["README.md"])
        self.assertEqual(h2_counts["README_ja.md"], h2_counts["README.md"])

    def test_02_top_language_switcher_immediately_below_mitnc_badge(self) -> None:
        for filename, expected_switcher in README_SWITCHERS.items():
            lines = self._read_readme(filename).splitlines()
            badge_idx = next(
                (i for i, ln in enumerate(lines[:6]) if LICENSE_BADGE in ln),
                -1,
            )
            self.assertGreaterEqual(
                badge_idx, 0, f"Missing MITNC-1.0 badge near top of {filename}"
            )
            self.assertIn(
                HF_WEIGHTS_BADGE,
                lines[badge_idx],
                f"Missing HuggingFace badge next to MITNC-1.0 badge in {filename}",
            )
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

        jpg_path = REPO_ROOT / "assets" / "gemini_collaborator.jpg"
        self.assertTrue(jpg_path.is_file(), "Missing Gemini collaborator avatar asset")
        self.assertTrue(
            jpg_path.read_bytes().startswith(b"\xff\xd8\xff"),
            "Invalid JPEG header in assets/gemini_collaborator.jpg",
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
        svg_text_labels: list[str] = []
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
            if local_tag in ("text", "tspan"):
                chunks = [elem.text or "", elem.tail or ""]
                combined = "".join(chunks).strip()
                if combined:
                    svg_text_labels.append(combined)
                    lower_txt = combined.lower()
                    for forbidden_tok in FORBIDDEN_SVG_FORMULA_TOKENS:
                        chk_hay = lower_txt if forbidden_tok.isascii() and forbidden_tok.isalpha() else combined
                        if forbidden_tok in ("ln(", "exp(", "softmax"):
                            self.assertNotIn(
                                forbidden_tok,
                                lower_txt,
                                f"Formula token {forbidden_tok!r} forbidden inside Vaswani SVG text {combined!r}",
                            )
                        else:
                            self.assertNotIn(
                                forbidden_tok,
                                chk_hay,
                                f"Formula symbol {forbidden_tok!r} forbidden inside Vaswani SVG text {combined!r}",
                            )

        self.assertGreaterEqual(
            len(svg_text_labels),
            18,
            f"Expected >= 18 Vaswani module labels in {REQUIRED_BACKGROUND_SUMMARY_SVG}, got {len(svg_text_labels)}",
        )
        for required_svg_label in (
            "Block-Sparse Attention",
            "Page IDs",
            "Selected K, V",
            "Complement Mask",
            "Q",
            "K, V",
        ):
            self.assertIn(
                required_svg_label,
                svg_text_labels,
                f"{REQUIRED_BACKGROUND_SUMMARY_SVG} missing required label {required_svg_label!r}; got {svg_text_labels}",
            )
        self.assertNotIn(
            "Exact Page Attention",
            svg_text_labels,
            f"{REQUIRED_BACKGROUND_SUMMARY_SVG} must rename 'Exact Page Attention' to 'Block-Sparse Attention'",
        )
        self.assertNotIn("Exact Page Attention", svg_text)

        banned_highlights_headings = {
            "## Highlights",
            "## 核心亮点",
            "## 主な特長",
            "## ハイライト",
        }
        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            h2_lines = [ln.strip() for ln in txt.splitlines() if ln.startswith("## ")]
            for banned_h2 in banned_highlights_headings:
                self.assertNotIn(
                    banned_h2,
                    h2_lines,
                    f"{filename} must drop verbose {banned_h2!r} section in user-first layout",
                )
            # First H2 must be Table of Contents / 目录 / 目次, followed by Benchmarks -> Quickstart -> GGUF:
            self.assertIn(
                h2_lines[0],
                {"## Table of Contents", "## 目录", "## 目次"},
                f"First H2 in {filename} must be Table of Contents, got {h2_lines[0]!r}",
            )
            self.assertTrue(h2_lines[1].startswith("## 1. ") and "256k" in h2_lines[1])
            self.assertTrue(h2_lines[2].startswith("## 2. ") and "vLLM" in h2_lines[2])
            self.assertTrue(h2_lines[3].startswith("## 3. ") and "GGUF" in h2_lines[3])
            self.assertTrue(h2_lines[4].startswith("## 4. "))

            heading_slugs = _collect_github_heading_slugs(txt)
            anchor_targets: list[str] = []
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
                if target.startswith("#"):
                    slug = target[1:]
                    anchor_targets.append(slug)
                    self.assertIn(
                        slug,
                        heading_slugs,
                        f"Broken internal TOC/heading anchor {target!r} in {filename}; "
                        f"available heading slugs: {sorted(heading_slugs)}",
                    )
                    continue
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                rel_file = target.split("#", 1)[0]
                if not rel_file:
                    continue
                self.assertTrue(
                    (REPO_ROOT / rel_file).exists(),
                    f"Broken relative link in {filename}: {target}",
                )
            self.assertGreaterEqual(
                len(anchor_targets),
                9,
                f"{filename} TOC should contain >= 9 internal #anchor links (sections 1..6 + 4.1..4.3)",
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

        # Also verify every relative link across llama_cpp/README.md, archive/README.md, and reports/*.md resolves:
        extra_active_docs = [
            REPO_ROOT / "llama_cpp" / "README.md",
            REPO_ROOT / "archive" / "README.md",
            *sorted((REPO_ROOT / "reports").glob("*.md")),
        ]
        for doc_path in extra_active_docs:
            doc_txt = doc_path.read_text(encoding="utf-8")
            for raw_target in MARKDOWN_LINK_RX.findall(doc_txt):
                target = raw_target.strip()
                if target.startswith(("#", "http://", "https://", "mailto:")):
                    continue
                rel_file = target.split("#", 1)[0]
                if not rel_file:
                    continue
                resolved = (doc_path.parent / rel_file).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link in {doc_path.relative_to(REPO_ROOT)}: {target}",
                )

    def test_04_required_nope_indexer_fairness_serving_export_and_license_tokens(self) -> None:
        required_tokens = (
            "NoPE-Indexer",
            "MIT + NO CLAUDE License (MITNC-1.0)",
            "LicenseRef-MITNC-1.0",
            "https://github.com/LUOXIAO92/mitnc",
            "https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer",
            "--indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer",
            "(LICENSE)",
            "nope_indexer_bf16.safetensors",
            "nope_indexer_fp8.safetensors",
            "131.72 MiB",
            "weights/nope_indexer_manifest.json",
            "reports/nope_indexer_benchmarks_and_prefill.md",
            "reports/configuration_and_gguf_export.md",
            "results/int4_operator_fusion_and_bg_ratio_benchmarks.json",
            "results/nope_indexer_e2e_speed_and_swa_breakdown.json",
            "results/nope_indexer_quantized_benchmarks.json",
            "llama_cpp/README.md",
            "archive/README.md",
            "NVFP4",
            "GGUF Q4_K_M",
            "BF16 Full Attention",
            "4-Bit Index Cache",
            "58.5 MiB",
            "78 MiB",
            "68.38 MiB",
            "±1σ",
            "256k",
            "67.9",
            "26.6",
            "88.7",
            "67.0",
            "SWA-2048",
            "39.2%",
            "MUSE_SPARSE_MODE=nope_indexer",
            "MUSE_SPARSE_BUDGET=4096",
            "MUSE_SPARSE_BACKGROUND_SUMMARY",
            "MUSE_SPARSE_BG_BUDGET_RATIO",
            "MUSE_SPARSE_INDEX_CACHE",
            "LANGUAGE_MODEL_ONLY=0",
            "docker compose up -d",
            "scripts/export_merged_bf16_and_gguf.py",
            "inject-gguf",
            "assets/nope_indexer_background_summary.svg",
            "assets/gemini_collaborator.jpg",
            "ZipZipPipe",
            "https://space.bilibili.com/4168597",
            "https://x.com/798145343h/status/2117498752202133939",
            "CC BY-NC-SA 4.0",
            "src/muse_sparse/runtime/q4_gguf_model.py",
            "llama.cpp",
        )
        for filename in README_SWITCHERS:
            txt = self._read_readme(filename)
            for token in (*required_tokens, *REQUIRED_ARXIV_PROVENANCE_URLS):
                self.assertIn(token, txt, f"{filename} missing required token: {token!r}")

        bench_report = (REPO_ROOT / "reports" / "nope_indexer_benchmarks_and_prefill.md").read_text(
            encoding="utf-8"
        )
        report_ablation_tokens = (
            "72 B/vec",
            "1,664 MiB",
            "107.277",
            "76.741",
            "0.0556",
            "0.1724",
            "3.10×",
            "W4A16 + Q6_K",
            "W4A4",
        )
        for token in (*report_ablation_tokens, *REQUIRED_ARXIV_PROVENANCE_URLS):
            self.assertIn(
                token,
                bench_report,
                f"reports/nope_indexer_benchmarks_and_prefill.md missing required token/URL: {token!r}",
            )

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

    def test_08_github_gfm_katex_math_safety_across_all_active_docs(self) -> None:
        # Negative self-checks against the exact GitHub cmark-gfm + KaTeX failure modes:
        failing_samples = (
            ("underscore-in-text", r"Layer uses $\text{rope\_theta} = 0$ here."),
            ("inline-escaped-braces", r"Across $\ell \in \{3, 7\}$ layers."),
            (
                "inline-thinspace-and-multi-underscore",
                r"Query $\tilde{q}_{t,h} = 3.87\,\text{qk\_norm}(W_Q^{(h)} h_t)$.",
            ),
            ("single-line-display", "Equation:\n\n$$a = b$$\n"),
            ("indented-display", "1. Item:\n\n   $$\n   a = b\n   $$\n"),
            ("missing-blank-before-display", "Paragraph\n$$\na = b\n$$\n"),
            ("missing-blank-after-display", "\n$$\na = b\n$$\nParagraph\n"),
            ("multi-underscore-inline", "Pairs $u_a + u_b$ into italics."),
            (
                "cross-span-brace-underscore-can-open-1",
                r"Pages $\mathcal{S}_{t,g}$ and $\mathcal{S}_{\text{anc}}$ collide.",
            ),
            (
                "cross-span-brace-underscore-can-open-2",
                r"group $\mathcal{G}_b$ slots $N_{\text{bg}}$ collide.",
            ),
            ("underscore-in-mathrm", "$$\ny = \\mathrm{qk_norm}(x)\n$$\n"),
            ("underscore-in-operatorname", "$$\ny = \\operatorname{qk_norm}(x)\n$$\n"),
            (
                "disallowed-operatorname-display",
                "$$\n\\tilde{q}_{t,h} = 3.87 \\operatorname{QKNorm}(W_Q^{(h)} h_t)\n$$\n",
            ),
            (
                "disallowed-operatorname-inline",
                "Valid tokens $v _ p = \\operatorname{clamp}(N - 16p, 0, 16)$ here.",
            ),
            (
                "disallowed-dfrac-display",
                "$$\ns = \\dfrac{a}{b}\n$$\n",
            ),
            (
                "display-double-backslash-rowbreak",
                "$$\n\\begin{cases} a \\\\ b \\end{cases}\n$$\n",
            ),
            (
                "display-escaped-pipe-norm",
                "$$\n\\left\\| x \\right\\|_2\n$$\n",
            ),
            (
                "inline-escaped-pipe-norm",
                "Norm $\\| x \\|$ here.",
            ),
            ("backtick-in-math", "Bad $`code`$ span."),
            ("cjk-no-space-inline", "超块$b$内"),
        )
        for label, sample in failing_samples:
            self.assertTrue(
                _find_github_gfm_katex_math_violations(sample, f"<neg-{label}>"),
                f"Expected GFM+KaTeX math detector to reject [{label}]: {sample!r}",
            )
        operatorname_viols = _find_github_gfm_katex_math_violations(
            "$$\n\\tilde{q}_{t,h} = 3.87 \\operatorname{QKNorm}(W_Q^{(h)} h_t)\n$$\n",
            "<neg-operatorname-exact>",
        )
        self.assertTrue(
            any(r"\operatorname" in v for v in operatorname_viols),
            f"Expected explicit \\operatorname violation, got: {operatorname_viols}",
        )

        # Positive self-checks on valid GitHub-safe inline + column-0 multi-line display math:
        self.assertEqual(
            _find_github_gfm_katex_math_violations(
                "$$\n"
                "\\begin{aligned}\n"
                "e_K &= \\left\\lVert \\tilde{k}_{j,g} \\right\\rVert_2^2 \\cr\n"
                "s &= \\begin{cases}\n"
                "a, & n > 0 \\cr\n"
                "-\\infty, & n = 0\n"
                "\\end{cases}\n"
                "\\end{aligned}\n"
                "$$\n",
                "<pos-aligned-cr-lvert-cases>",
            ),
            [],
        )
        self.assertEqual(
            _find_github_gfm_katex_math_violations(
                r"Pages $\mathcal{S} _ {t,g}$ and $\mathcal{S} _ {\text{anc}}$ with group $\mathcal{G} _ b$ slots $N _ {\text{bg}}$.",
                "<pos-space-padded-inline-subscripts>",
            ),
            [],
        )
        clean_sample = (
            "Across `rope_theta = 0` layers with group $g = \\lfloor h / 16 \\rfloor$ and超块 $b$，\n"
            "\n"
            "$$\n"
            "\\tilde{q}_{t,h} = 3.87 \\mathrm{QKNorm}\\left(W_Q^{(h)} h_t\\right)\n"
            "$$\n"
            "\n"
            "Next paragraph with `MUSE_SPARSE_MODE=nope_indexer` and $n _ {\\text{rem}} > 0$.\n"
        ).replace("and超块", "and 超块")
        self.assertEqual(
            _find_github_gfm_katex_math_violations(clean_sample, "<pos-clean>"),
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
                _find_github_gfm_katex_math_violations(
                    doc_path.read_text(encoding="utf-8"),
                    rel_name,
                )
            )

        self.assertEqual(
            all_violations,
            [],
            "GitHub cmark-gfm + KaTeX math rendering violations detected:\n"
            + "\n".join(all_violations),
        )


if __name__ == "__main__":
    unittest.main()
