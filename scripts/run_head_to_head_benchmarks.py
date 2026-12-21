#!/usr/bin/env python3
"""Resumable, portable OpenAI-API head-to-head benchmark harness for Muse-Glimmer-1.5-30B.

Compares ``Full Attention (NVFP4)`` vs ``H-NSAR @ 8,192`` vs ``H-NSAR @ 4,096`` (or any
configured serving endpoint) across Plan-2 + Multimodal benchmarks and Plan-3 expansion suites.

Design invariants:
1. **Zero hardcoded local paths**: reads dataset roots strictly from environment variables:
   - ``MUSE_BENCH_DATA_ROOT``  : text datasets (`IFEval`, `GPQA Diamond`, `LiveCodeBench`, `MMLU-Redux`, `HumanEval`)
   - ``MUSE_BENCH_PREP_ROOT``  : prepared multimodal datasets (`MMMU`, `MathVista`, `OCRBench`)
   - ``MUSE_BENCH_HF_CACHE``   : optional Hugging Face cache directory (`AIME 2025`, `MATH-500`, `LongBench-v2`)
   - ``MUSE_SPARSE_CACHE_DIR`` : persistent local cache for per-item JSONL checkpoints (default: ``shared_cache``)
2. **Incremental per-item JSONL persistence**: every completed item is flushed immediately to
   ``<MUSE_SPARSE_CACHE_DIR>/benchmarks/<config_id>/<benchmark_id>.jsonl`` so interrupted runs
   and Plan-3 expansions reuse 100% of previously evaluated items with zero re-computation.
3. **Muse-Glimmer-1.5 channel-aware parsing**: separates private ``to=self`` / ``reasoning_content``
   traces from user-facing ``to=user`` final answers, tracking exact ``prompt_tokens``,
   ``completion_tokens``, ``total_tokens``, and sparse-budget crossing rates (`<=4k`, `4k-8k`, `>8k`).
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path(os.environ.get("MUSE_SPARSE_CACHE_DIR", "shared_cache"))
DEFAULT_OUTPUT_JSON = REPO_ROOT / "results" / "head_to_head_benchmarks.json"

PLAN2_MULTIMODAL_BENCHMARKS: tuple[str, ...] = (
    "ifeval",
    "ruler_16k",
    "ruler_32k",
    "ruler_64k",
    "ruler_128k",
    "gpqa_diamond",
    "aime_2025",
    "mmmu_val_150",
    "mathvista_100",
    "ocrbench_100",
    "mm_long_multi_image_8k",
)

RULER_BENCHMARK_TARGETS: dict[str, int] = {
    "ruler_16k": 16384,
    "ruler_32k": 32768,
    "ruler_64k": 65536,
    "ruler_128k": 131072,
}

PLAN3_EXPANSION_BENCHMARKS: tuple[str, ...] = (
    "livecodebench_v6",
    "aime_2024",
    "longbench_v2",
    "math500",
    "mmlu_redux",
    "humaneval",
    "mmmu_val_full",
    "mathvista_full",
    "ocrbench_full",
)

PLAN3_FULL_BENCHMARKS: tuple[str, ...] = (
    *PLAN2_MULTIMODAL_BENCHMARKS,
    *PLAN3_EXPANSION_BENCHMARKS,
)

# Canonical 13 RULER task types (NVIDIA RULER benchmark):
RULER_TASKS: tuple[str, ...] = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)

# ==============================================================================
# 1. Portable Environment Path Resolution & HTTP Client
# ==============================================================================


class BenchPaths:
    """Resolves external dataset roots strictly from runtime environment variables."""

    def __init__(self) -> None:
        raw_data = os.environ.get("MUSE_BENCH_DATA_ROOT", "").strip()
        raw_prep = os.environ.get("MUSE_BENCH_PREP_ROOT", "").strip()
        raw_hf = os.environ.get("MUSE_BENCH_HF_CACHE", "").strip()
        raw_cache = os.environ.get("MUSE_SPARSE_CACHE_DIR", "shared_cache").strip()

        self.data_root: Path | None = Path(raw_data) if raw_data else None
        self.prep_root: Path | None = Path(raw_prep) if raw_prep else None
        self.hf_cache: Path | None = Path(raw_hf) if raw_hf else None
        self.cache_dir: Path = Path(raw_cache) if raw_cache else Path("shared_cache")
        self.bench_cache_root: Path = self.cache_dir / "benchmarks"
        self.datasets_cache_dir: Path = self.bench_cache_root / "datasets"

    def resolve_prep_image(self, bench_name: str, raw_image_path: str) -> Path:
        """Resolve prepared multimodal image path portably via ``MUSE_BENCH_PREP_ROOT``."""
        fname = Path(raw_image_path).name
        if self.prep_root is not None:
            candidate = self.prep_root / bench_name / "img" / fname
            if candidate.is_file():
                return candidate
        direct = Path(raw_image_path)
        if direct.is_file():
            return direct
        raise FileNotFoundError(
            f"Could not locate image {fname!r} for benchmark {bench_name!r}. "
            "Set MUSE_BENCH_PREP_ROOT to the prepared multimodal directory."
        )


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def discover_model_id(base_url: str, api_key: str | None = None) -> str:
    payload = _http_json(
        f"{base_url.rstrip('/')}/v1/models", payload=None, api_key=api_key, timeout=30.0
    )
    models = payload.get("data", [])
    if not models:
        raise RuntimeError(f"Empty /v1/models response from {base_url}")
    return str(models[0]["id"])


def count_tokens_via_server(
    base_url: str | None,
    model_id: str,
    text: str,
    api_key: str | None = None,
) -> int:
    """Query vLLM's native ``/tokenize`` endpoint for exact Muse-Glimmer BPE token counts."""
    if base_url:
        try:
            resp = _http_json(
                f"{base_url.rstrip('/')}/tokenize",
                payload={"model": model_id, "prompt": text},
                api_key=api_key,
                timeout=60.0,
            )
            if "count" in resp:
                return int(resp["count"])
            if "tokens" in resp:
                return len(resp["tokens"])
        except Exception:  # noqa: BLE001
            pass
    # Fallback approximate tokenizer ratio (~1.33 tokens/word):
    return int(round(len(text.split()) * 1.33))


def query_chat_completion(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str = "medium",
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int | None = None,
    max_tokens: int = 2048,
    seed: int | None = None,
    api_key: str | None = None,
    timeout: float = 900.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "skip_special_tokens": False,
        "chat_template_kwargs": {"reasoning_effort": str(reasoning_effort)},
    }
    if temperature > 0.0:
        body["top_p"] = float(top_p)
        if top_k is not None:
            body["top_k"] = int(top_k)
    if seed is not None:
        body["seed"] = int(seed)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.monotonic()
        try:
            resp = _http_json(
                f"{base_url.rstrip('/')}/v1/chat/completions",
                payload=body,
                api_key=api_key,
                timeout=timeout,
            )
            resp["_client_latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            return resp
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(min(10.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"Chat completion failed after {max_retries} attempts: {last_err}")


# ==============================================================================
# 2. Muse-Glimmer-1.5 Chat-Channel Parser (`to=self` vs `to=user`)
# ==============================================================================

_SPECIAL_USER_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=user<\|message\|>", re.DOTALL
)
_SPECIAL_SELF_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=self<\|message\|>", re.DOTALL
)
# When vLLM strips special tokens (`<|start|>`, `<|message|>`, `<|eom|>`),
# Muse-Glimmer-1.5 emits `to=self<reasoning>assistant to=user<answer>` (often with zero spaces!).
_STRIPPED_USER_RE = re.compile(
    r"(?:assistant\s+to=user|^\s*to=user|\bto=user(?=\s|$|[A-Z0-9\"'\(\[\{\\<\*\#\-]))"
)
_STRIPPED_SELF_RE = re.compile(r"^\s*(?:assistant\s+)?to=self")


def _clean_special_tokens(text: str) -> str:
    for tok in ("<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "<|end_of_text|>"):
        text = text.replace(tok, "")
    return text.strip()


def parse_muse_glimmer_response(choice: dict[str, Any]) -> dict[str, Any]:
    """Separate private ``to=self`` reasoning from user-facing ``to=user`` final content."""
    msg = choice.get("message", {}) or {}
    finish_reason = str(choice.get("finish_reason", "") or "")
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    raw_content = msg.get("content")
    raw_str = "" if raw_content is None else str(raw_content)

    if rc is not None and str(rc).strip():
        final_text = _clean_special_tokens(raw_str)
        # Strip any residual leading `to=user` header if present:
        m_lead = re.match(r"^\s*(?:assistant\s+)?to=user\s*", final_text)
        if m_lead:
            final_text = final_text[m_lead.end() :].strip()
        return {
            "reasoning_text": _clean_special_tokens(str(rc)),
            "final_text": final_text,
            "truncated_in_reasoning": (not final_text and finish_reason == "length"),
            "finish_reason": finish_reason,
        }

    # Format A: raw special tokens retained in content
    user_matches = list(_SPECIAL_USER_RE.finditer(raw_str))
    if user_matches:
        last_m = user_matches[-1]
        reasoning_part = _clean_special_tokens(_SPECIAL_SELF_RE.sub("", raw_str[: last_m.start()]))
        final_part = _clean_special_tokens(raw_str[last_m.end() :])
        return {
            "reasoning_text": reasoning_part,
            "final_text": final_part,
            "truncated_in_reasoning": False,
            "finish_reason": finish_reason,
        }

    # Format B: vLLM stripped `<|start|>`, `<|message|>`, `<|eom|>`, leaving `to=self ... to=user ...`
    stripped_users = list(_STRIPPED_USER_RE.finditer(raw_str))
    if stripped_users:
        last_m = stripped_users[-1]
        before = raw_str[: last_m.start()]
        before = _STRIPPED_SELF_RE.sub("", before)
        reasoning_part = _clean_special_tokens(before)
        final_part = _clean_special_tokens(raw_str[last_m.end() :])
        return {
            "reasoning_text": reasoning_part,
            "final_text": final_part,
            "truncated_in_reasoning": False,
            "finish_reason": finish_reason,
        }

    # Format C: model started `to=self` reasoning but ran out of max_tokens before `to=user`
    if _SPECIAL_SELF_RE.search(raw_str) or _STRIPPED_SELF_RE.match(raw_str):
        cleaned = _clean_special_tokens(_STRIPPED_SELF_RE.sub("", _SPECIAL_SELF_RE.sub("", raw_str)))
        return {
            "reasoning_text": cleaned,
            "final_text": "",
            "truncated_in_reasoning": True,
            "finish_reason": finish_reason,
        }

    # Format D: direct response without channel prefix
    return {
        "reasoning_text": "",
        "final_text": _clean_special_tokens(raw_str),
        "truncated_in_reasoning": False,
        "finish_reason": finish_reason,
    }


def encode_image_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


# ==============================================================================
# 3. Official Google IFEval Verifier (All 25 Canonical Instruction IDs)
# ==============================================================================

_CONSTRAINED_RESPONSES = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)


def _count_words_ifeval(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_sentences_ifeval(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    try:
        import nltk  # type: ignore[import-untyped]

        return len(nltk.tokenize.sent_tokenize(stripped))
    except Exception:  # noqa: BLE001
        sents = [s for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
        return len(sents)


def _compare_relation(actual: int, threshold: int, relation: str) -> bool:
    rel = str(relation).strip().lower()
    if rel == "less than":
        return actual < threshold
    if rel == "at least":
        return actual >= threshold
    return actual == threshold


def _check_single_ifeval_instruction(
    text: str, instruction_id: str, kwargs: dict[str, Any]
) -> bool:
    if not text or not text.strip():
        return False

    kw = kwargs or {}

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "detectable_format:number_highlighted_sections":
        num_h = int(kw.get("num_highlights", 1))
        # Official IFEval counts `*...*` and `**...**` spans:
        highlights = re.findall(r"\*[^\n\*]+\*", text)
        double_h = re.findall(r"\*\*[^\n\*]+\*\*", text)
        count = 0
        for h in highlights:
            if h.strip("*").strip():
                count += 1
        for h in double_h:
            if h.strip("*").strip():
                count += 1
        # Avoid double counting `**x**` already counted only if regex overlaps; official IFEval checks separately:
        # In official Google instructions.py: highlights = re.findall(r"\*[^\n\*]*\*", value) and double_highlights = re.findall(r"\*\*[^\n\*]*\*\*", value)
        # Note `r"\*[^\n\*]+\*"` does NOT match `**foo**` because the first `**` has no non-`*` between them; it only matches `*foo*` inside `**foo**`!
        # Match official Google logic exactly:
        h1 = [m for m in re.findall(r"\*[^\n\*]*\*", text) if m.strip("*").strip()]
        return len(h1) >= num_h

    if instruction_id == "detectable_format:number_bullet_lists":
        num_b = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
        bullets += re.findall(r"^\s*-\s+.*$", text, flags=re.MULTILINE)
        return len(bullets) == num_b

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "Section"))
        num_sec = int(kw.get("num_sections", 1))
        pattern = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
        sections = re.split(pattern, text)
        return (len(sections) - 1) >= num_sec

    if instruction_id == "detectable_format:title":
        titles = re.findall(r"<<[^\n]+>>", text)
        return any(t.lstrip("<").rstrip(">").strip() for t in titles)

    if instruction_id == "detectable_format:json_format":
        cand = text.strip()
        cand = re.sub(r"^```(?:json|JSON)?\s*", "", cand)
        cand = re.sub(r"\s*```$", "", cand).strip()
        try:
            json.loads(cand)
            return True
        except Exception:  # noqa: BLE001
            return False

    if instruction_id == "detectable_format:constrained_response":
        trimmed = text.strip()
        return any(opt in trimmed for opt in _CONSTRAINED_RESPONSES)

    if instruction_id == "detectable_content:number_placeholders":
        num_p = int(kw.get("num_placeholders", 1))
        placeholders = re.findall(r"\[.*?\]", text)
        return len(placeholders) >= num_p

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        if marker == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, text.lower(), flags=re.MULTILINE))

    if instruction_id == "length_constraints:number_words":
        return _compare_relation(
            _count_words_ifeval(text),
            int(kw.get("num_words", 0)),
            str(kw.get("relation", "at least")),
        )

    if instruction_id == "length_constraints:number_sentences":
        return _compare_relation(
            _count_sentences_ifeval(text),
            int(kw.get("num_sentences", 0)),
            str(kw.get("relation", "at least")),
        )

    if instruction_id == "length_constraints:number_paragraphs":
        num_p = int(kw.get("num_paragraphs", 1))
        paragraphs = re.split(r"\s?\*\*\*\s?", text)
        non_empty = [p for p in paragraphs if p.strip()]
        if len(non_empty) == num_p and len(paragraphs) == num_p:
            return True
        # Handle edge case where leading/trailing *** is empty:
        if len(paragraphs) == num_p and all(p.strip() for p in paragraphs):
            return True
        return False

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_word = str(kw.get("first_word", "")).strip().lower()
        paragraphs = [p.strip() for p in re.split(r"\n\n", text) if p.strip()]
        if len(paragraphs) != num_p or nth < 1 or nth > len(paragraphs):
            return False
        words = paragraphs[nth - 1].split()
        if not words:
            return False
        w0 = words[0].strip().lstrip("'\"").rstrip(".,!?;:'\"").lower()
        return w0 == first_word

    if instruction_id == "keywords:existence":
        kws = [str(k) for k in kw.get("keywords", [])]
        return all(re.search(re.escape(k), text, flags=re.IGNORECASE) for k in kws)

    if instruction_id == "keywords:forbidden_words":
        fws = [str(k) for k in kw.get("forbidden_words", [])]
        return all(
            not re.search(r"\b" + re.escape(w) + r"\b", text, flags=re.IGNORECASE)
            for w in fws
        )

    if instruction_id == "keywords:frequency":
        keyword = str(kw.get("keyword", ""))
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation", "at least"))
        actual = len(re.findall(re.escape(keyword), text, flags=re.IGNORECASE))
        return _compare_relation(actual, freq, rel)

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation", "at least"))
        actual = Counter(text.lower()).get(letter, 0)
        return _compare_relation(actual, freq, rel)

    if instruction_id == "change_case:english_capital":
        if not text.isupper():
            return False
        try:
            import langdetect  # type: ignore[import-untyped]

            return langdetect.detect(text) == "en"
        except Exception:  # noqa: BLE001
            return True

    if instruction_id == "change_case:english_lowercase":
        if not text.islower():
            return False
        try:
            import langdetect  # type: ignore[import-untyped]

            return langdetect.detect(text) == "en"
        except Exception:  # noqa: BLE001
            return True

    if instruction_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation", "at least"))
        words = re.findall(r"\b\w+\b", text)
        cap_words = [w for w in words if w.isupper() and any(c.isalpha() for c in w)]
        return _compare_relation(len(cap_words), freq, rel)

    if instruction_id == "language:response_language":
        target_lang = str(kw.get("language", "en")).strip().lower()
        try:
            import langdetect  # type: ignore[import-untyped]

            detected = str(langdetect.detect(text)).lower()
            if detected == target_lang:
                return True
            # Handle zh-cn / zh-tw -> zh
            return detected.split("-")[0] == target_lang.split("-")[0]
        except Exception:  # noqa: BLE001
            return True

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().strip('"').lower()
        val = text.strip().strip('"').lower()
        return val.endswith(phrase)

    if instruction_id == "startend:quotation":
        val = text.strip()
        return len(val) >= 2 and val[0] == '"' and val[-1] == '"'

    if instruction_id == "combination:repeat_prompt":
        p_rep = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return text.strip().lower().startswith(p_rep)

    if instruction_id == "combination:two_responses":
        valid = [r.strip() for r in text.split("******") if r.strip()]
        return len(valid) == 2 and valid[0] != valid[1]

    raise ValueError(f"Unsupported IFEval instruction_id: {instruction_id!r}")


def evaluate_ifeval_item(
    final_text: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute official Google IFEval strict & loose prompt/instruction accuracy."""
    strict_flags = [
        _check_single_ifeval_instruction(final_text, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list)
    ]

    # Official 8 loose response transformations:
    lines = final_text.split("\n")
    r_no_first = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    r_no_last = "\n".join(lines[:-1]).strip() if len(lines) > 1 else ""
    r_no_both = "\n".join(lines[1:-1]).strip() if len(lines) > 2 else ""
    base_variants = [final_text, r_no_first, r_no_last, r_no_both]
    all_variants = base_variants + [v.replace("*", "") for v in base_variants]

    loose_flags = [
        any(_check_single_ifeval_instruction(v, iid, kw) for v in all_variants)
        for iid, kw in zip(instruction_id_list, kwargs_list)
    ]

    return {
        "prompt_strict": all(strict_flags) if strict_flags else False,
        "prompt_loose": all(loose_flags) if loose_flags else False,
        "inst_strict_hits": sum(1 for x in strict_flags if x),
        "inst_loose_hits": sum(1 for x in loose_flags if x),
        "inst_total": len(strict_flags),
    }


# ==============================================================================
# 4. Canonical 13-Task RULER Generator (16k, 32k, 64k, 128k) & Exact Official Scorer
# ==============================================================================

_ESSAY_PARAGRAPHS: tuple[str, ...] = (
    (
        "The design of distributed memory hierarchies revolves around balancing raw bandwidth against "
        "predictable tail latency across heterogeneous compute tiles. When working sets spill past "
        "on-chip SRAM, scheduling policies must coalesce irregular reads into contiguous page transfers "
        "so bus utilization stays high even under mixed workloads."
    ),
    (
        "Empirical studies of software reliability repeatedly demonstrate that deterministic replay "
        "harnesses uncover subtle concurrency defects far faster than stochastic soak tests. By "
        "logging event orderings and seeded scheduler choices, engineers can bisect regressions "
        "across dozens of commits in minutes rather than days."
    ),
    (
        "Modern optical interconnects have steadily lowered the energy cost per transmitted bit across "
        "rack-scale fabrics, yet protocol framing overhead still dominates small control packets. "
        "Careful batching and credit-based flow control allow link layers to stay saturated without "
        "triggering head-of-line blocking during bursty collective operations."
    ),
    (
        "Long-horizon archival pipelines face a persistent tension between lossless compression ratio "
        "and random-access seek speed. Chunked indexing schemes divide multi-gigabyte streams into "
        "independent frames with compact directory footers, enabling targeted extraction without "
        "decompressing unrelated segments of the repository."
    ),
    (
        "Coastal oceanographic buoys record barometric pressure, salinity gradients, and subsurface "
        "current velocity at regular intervals before relaying compressed telemetry bursts via "
        "low-earth-orbit constellations. Automated quality filters flag sensor drift early so "
        "assimilation models maintain accurate boundary conditions for regional forecasts."
    ),
    (
        "Historical cartographers relied on triangulation chains anchored between prominent mountain "
        "peaks to reconcile local cadastral surveys into unified national projections. Even minor "
        "angular measurement biases accumulated over hundreds of kilometers, requiring iterative "
        "least-squares adjustments once astronomical latitude fixes became widely available."
    ),
)

_RULER_ADJECTIVES: tuple[str, ...] = (
    "amber", "basalt", "cobalt", "crimson", "cypress", "emerald", "flint", "garnet",
    "granite", "hazel", "indigo", "ivory", "jasper", "lapis", "marble", "nickel",
    "obsidian", "ochre", "onyx", "opal", "pewter", "quartz", "russet", "saffron",
    "sable", "scarlet", "silver", "slate", "topaz", "umber", "vermilion", "zircon",
)

_RULER_NOUNS: tuple[str, ...] = (
    "albatross", "anvil", "archway", "astrolabe", "beacon", "boulder", "caliper", "canyon",
    "caravan", "citadel", "compass", "corridor", "dynamo", "estuary", "falcon", "foundry",
    "galleon", "glacier", "harbor", "horizon", "isthmus", "junction", "lantern", "lattice",
    "meadow", "monolith", "nebula", "orchard", "pavilion", "pendulum", "plateau", "prism",
    "quarry", "reservoir", "sanctuary", "sextant", "solstice", "spindle", "terrace", "turbine",
)

_QA_FIRST_NAMES: tuple[str, ...] = (
    "Amina", "Benoit", "Camila", "Darius", "Elena", "Farid", "Greta", "Hiroshi",
    "Ines", "Jarek", "Keiko", "Lorenzo", "Miriam", "Nikhil", "Orla", "Priya",
    "Quentin", "Rania", "Soren", "Talia", "Umar", "Valeria", "Willem", "Yara",
)

_QA_LAST_NAMES: tuple[str, ...] = (
    "Alvarez", "Bergstrom", "Chakraborty", "Delgado", "Esposito", "Fujimoto", "Galloway",
    "Haddad", "Ivanova", "Johansson", "Kowalski", "Lindholm", "Marchetti", "Nakamura",
    "Okafor", "Petrova", "Quintana", "Rostova", "Sorensen", "Takahashi", "Ueda", "Vargas",
)

_QA_CITIES: tuple[str, ...] = (
    "Bergen", "Coimbra", "Dunedin", "Freiburg", "Ghent", "Halifax", "Innsbruck", "Kanazawa",
    "Ljubljana", "Montevideo", "Nantes", "Oaxaca", "Plovdiv", "Reykjavik", "Salzburg",
    "Tallinn", "Utrecht", "Valparaiso", "Wroclaw", "Zadar",
)

_QA_FIELDS: tuple[str, ...] = (
    "acoustic metamaterials", "cryogenic spectroscopy", "geothermal hydrology",
    "photonic interferometry", "marine paleoclimatology", "solid-state electrochemistry",
    "adaptive optics", "structural seismology", "bioluminescent genomics",
    "autonomous glaciology", "radio astrometry", "computational fluid dynamics",
)


def _rand_uuid(rng: random.Random) -> str:
    hex_chars = "0123456789abcdef"
    parts = [8, 4, 4, 4, 12]
    return "-".join("".join(rng.choice(hex_chars) for _ in range(n)) for n in parts)


def _rand_key(rng: random.Random, used: set[str]) -> str:
    for _ in range(1000):
        k = f"{rng.choice(_RULER_ADJECTIVES)}-{rng.choice(_RULER_NOUNS)}"
        if k not in used:
            used.add(k)
            return k
    k = f"key-{rng.randint(100000, 999999)}"
    used.add(k)
    return k


def _rand_var(rng: random.Random, used: set[str]) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    for _ in range(1000):
        v = "".join(rng.choice(letters) for _ in range(4))
        if v not in used:
            used.add(v)
            return v
    v = f"V{rng.randint(1000, 9999)}"
    used.add(v)
    return v


def _build_single_ruler_item(
    task: str,
    sample_idx: int,
    target_tokens: int,
    toks_per_essay_para: float,
    toks_per_grass_para: float,
    toks_per_kv_line: float,
    toks_per_uuid_kv_line: float,
    toks_per_cwe_word: float,
    toks_per_fwe_word: float,
    toks_per_qa_doc: float,
) -> dict[str, Any]:
    """Deterministically generate one canonical RULER task item at exact target token horizon."""
    seed_src = f"ruler:{target_tokens}:{task}:{sample_idx}"
    seed = int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    depth = 0.08 + 0.80 * (sample_idx / 9.0)  # Spread cleanly from 8% to 88% depth

    # Reserve ~350 tokens for system chat template + question instructions:
    body_budget = max(2048, target_tokens - 380)

    if task in ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1"):
        if task == "niah_single_1":
            n_paras = max(20, int(round(body_budget / toks_per_grass_para)))
            base_p = (
                "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
                * 5
            ).strip()
            paras = [base_p for _ in range(n_paras)]
        else:
            n_paras = max(20, int(round(body_budget / toks_per_essay_para)))
            paras = [
                f"[Archive Log {i:04d}] {_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
                for i in range(n_paras)
            ]

        used_keys: set[str] = set()
        if task == "niah_single_3":
            target_key = _rand_key(rng, used_keys)
            target_val = _rand_uuid(rng)
            needle = f"One of the special magic UUIDs for {target_key} is: {target_val}."
            question = (
                f"What is the special magic UUID for {target_key} mentioned in the provided text? "
                "Reply with ONLY the exact UUID."
            )
        else:
            target_key = _rand_key(rng, used_keys)
            target_val = str(rng.randint(1000000, 9999999))
            needle = f"One of the special magic numbers for {target_key} is: {target_val}."
            question = (
                f"What is the special magic number for {target_key} mentioned in the provided text? "
                "Reply with ONLY the exact 7-digit number."
            )

        ins_pos = max(1, min(len(paras) - 1, int(round(depth * len(paras)))))
        paras.insert(ins_pos, needle)

        if task == "niah_multikey_1":
            for d_i in range(3):
                dk = _rand_key(rng, used_keys)
                dv = str(rng.randint(1000000, 9999999))
                d_pos = max(1, min(len(paras) - 1, int(round(((depth + 0.23 * (d_i + 1)) % 0.92) * len(paras)))))
                paras.insert(d_pos, f"One of the special magic numbers for {dk} is: {dv}.")

        prompt = (
            "A special magic value is hidden within the following text. Make sure to memorize it. "
            "I will quiz you about it afterwards.\n\n"
            + "\n\n".join(paras)
            + f"\n\nQuestion: {question}"
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": [target_val],
            "match_mode": "all",
        }

    if task in ("niah_multikey_2", "niah_multikey_3"):
        is_uuid = task == "niah_multikey_3"
        per_line = toks_per_uuid_kv_line if is_uuid else toks_per_kv_line
        n_lines = max(50, int(round(body_budget / per_line)))
        used_keys = set()
        lines: list[str] = []
        target_idx = max(1, min(n_lines - 2, int(round(depth * n_lines))))
        target_key = ""
        target_val = ""
        for i in range(n_lines):
            if is_uuid:
                k = _rand_uuid(rng)
                v = _rand_uuid(rng)
                lines.append(f"One of the special magic UUIDs for {k} is: {v}.")
            else:
                k = f"{rng.choice(_RULER_ADJECTIVES)}-{rng.choice(_RULER_NOUNS)}-{i:04d}"
                v = str(rng.randint(1000000, 9999999))
                lines.append(f"One of the special magic numbers for {k} is: {v}.")
            if i == target_idx:
                target_key = k
                target_val = v
        label = "UUID" if is_uuid else "number"
        prompt = (
            f"Some special magic {label}s are hidden within the following text. Make sure to memorize them. "
            "I will quiz you about one of them afterwards.\n\n"
            + "\n".join(lines)
            + f"\n\nQuestion: What is the special magic {label} for {target_key} mentioned in the provided text? "
            f"Reply with ONLY the exact {label}."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": [target_val],
            "match_mode": "all",
        }

    if task == "niah_multivalue":
        n_paras = max(20, int(round(body_budget / toks_per_essay_para)))
        paras = [
            f"[Section {i:04d}] {_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(n_paras)
        ]
        target_key = _rand_key(rng, set())
        gold_vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
        depths = [0.12, 0.34, 0.61, 0.84]
        for val, d in zip(gold_vals, depths):
            pos = max(1, min(len(paras) - 1, int(round(d * len(paras)))))
            paras.insert(pos, f"One of the special magic numbers for {target_key} is: {val}.")
        prompt = (
            "Some special magic numbers are hidden within the following text. Make sure to memorize all of them.\n\n"
            + "\n\n".join(paras)
            + f"\n\nQuestion: What are ALL FOUR special magic numbers for {target_key} mentioned in the provided text? "
            "List all four 7-digit numbers separated by commas."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": gold_vals,
            "match_mode": "all",
        }

    if task == "niah_multiquery":
        n_paras = max(20, int(round(body_budget / toks_per_essay_para)))
        paras = [
            f"[Record {i:04d}] {_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(n_paras)
        ]
        used_keys = set()
        q_keys: list[str] = []
        gold_vals: list[str] = []
        depths = [0.10, 0.36, 0.63, 0.86]
        for d in depths:
            k = _rand_key(rng, used_keys)
            v = str(rng.randint(1000000, 9999999))
            q_keys.append(k)
            gold_vals.append(v)
            pos = max(1, min(len(paras) - 1, int(round(d * len(paras)))))
            paras.insert(pos, f"One of the special magic numbers for {k} is: {v}.")
        keys_str = ", ".join(q_keys)
        prompt = (
            "Some special magic numbers are hidden within the following text. Make sure to memorize them.\n\n"
            + "\n\n".join(paras)
            + f"\n\nQuestion: What are the special magic numbers for each of the following four keys: {keys_str}? "
            "List all four 7-digit numbers clearly."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": gold_vals,
            "match_mode": "all",
        }

    if task == "vt":
        n_paras = max(20, int(round(body_budget / toks_per_essay_para)))
        paras = [
            f"[Trace {i:04d}] {_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(n_paras)
        ]
        used_vars: set[str] = set()
        target_num = str(rng.randint(10000, 99999))
        chain = [_rand_var(rng, used_vars) for _ in range(5)]
        stmts = [f"VAR {chain[0]} = {target_num}"] + [
            f"VAR {chain[j]} = {chain[j - 1]}" for j in range(1, len(chain))
        ]
        # Add 2 distractor chains so model must trace the right variable chain:
        dist_stmts: list[tuple[float, str]] = []
        for c_i in range(2):
            d_num = str(rng.randint(10000, 99999))
            while d_num == target_num:
                d_num = str(rng.randint(10000, 99999))
            d_chain = [_rand_var(rng, used_vars) for _ in range(3)]
            dist_stmts.append((0.15 + 0.12 * c_i, f"VAR {d_chain[0]} = {d_num}"))
            dist_stmts.append((0.45 + 0.12 * c_i, f"VAR {d_chain[1]} = {d_chain[0]}"))
            dist_stmts.append((0.72 + 0.08 * c_i, f"VAR {d_chain[2]} = {d_chain[1]}"))

        # Insert target chain in ascending order across context (10% -> 82% depth):
        placements: list[tuple[float, str]] = [
            (0.08 + 0.18 * j, stmts[j]) for j in range(len(stmts))
        ] + dist_stmts
        placements.sort(key=lambda x: x[0], reverse=True)
        for frac, stmt in placements:
            pos = max(1, min(len(paras) - 1, int(round(frac * len(paras)))))
            paras.insert(pos, f"ASSIGNMENT: {stmt}")

        prompt = (
            "Memorize and track the chain(s) of variable assignments hidden in the following text.\n\n"
            + "\n\n".join(paras)
            + f"\n\nQuestion: Find ALL 5 variables that are assigned the value {target_num} in the text above. "
            "List the exact variable names separated by commas."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": chain,
            "match_mode": "all",
        }

    if task == "cwe":
        # Common Words Extraction: 10 common words (30 occurrences each) among thousands of uncommon words (3 each)
        n_total_words = max(1200, int(round(body_budget / toks_per_cwe_word)))
        vocab: list[str] = [
            f"{a}{n}" for a in _RULER_ADJECTIVES for n in _RULER_NOUNS
        ]
        rng.shuffle(vocab)
        common_words = vocab[:10]
        uncommon_pool = vocab[10:]
        bag: list[str] = []
        for w in common_words:
            bag.extend([w] * 30)
        rem_slots = max(100, n_total_words - len(bag))
        n_uncommon = max(30, rem_slots // 3)
        for idx_u in range(n_uncommon):
            w = (
                uncommon_pool[idx_u]
                if idx_u < len(uncommon_pool)
                else f"rare{idx_u:04d}"
            )
            bag.extend([w] * 3)
        rng.shuffle(bag)
        numbered = " ".join(f"{i + 1}. {w}" for i, w in enumerate(bag[:n_total_words]))
        prompt = (
            "Below is a numbered list of words. In these words, some appear more often than others. "
            "Memorize the ones that appear most often.\n\n"
            f"{numbered}\n\n"
            "Question: What are the 10 most common words in the list above? "
            "Reply with ONLY the 10 words separated by commas."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": common_words,
            "match_mode": "all",
        }

    if task == "fwe":
        # Frequent Words Extraction: Zipfian coded 6-letter words, top 3 clearly separated
        n_total_words = max(1200, int(round(body_budget / toks_per_fwe_word)))
        alpha_l = "abcdefghjkmnpqrstuvwxyz"
        coded_vocab: list[str] = []
        seen_c: set[str] = set()
        while len(coded_vocab) < 220:
            cw = "".join(rng.choice(alpha_l) for _ in range(6))
            if cw not in seen_c:
                seen_c.add(cw)
                coded_vocab.append(cw)
        top3 = coded_vocab[:3]
        rest = coded_vocab[3:]
        bag = []
        top_count = max(45, int(round(n_total_words * 0.032)))
        for k_i, w in enumerate(top3):
            bag.extend([w] * (top_count - k_i * 4))
        mid_count = max(12, top_count // 3)
        for w in rest[:15]:
            bag.extend([w] * mid_count)
        rem_fwe = n_total_words - len(bag)
        if rem_fwe > 0:
            tail_pool = rest[15:]
            bag.extend(rng.choice(tail_pool) for _ in range(rem_fwe))
        rng.shuffle(bag)
        text_stream = " ".join(bag[:n_total_words])
        prompt = (
            "Read the following coded text and track the frequency of each coded word.\n\n"
            f"{text_stream}\n\n"
            "Question: What are the 3 most frequently appearing coded words in the text above? "
            "Reply with ONLY the 3 coded words separated by commas."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": top3,
            "match_mode": "all",
        }

    # qa_1 (single-doc factual lookup) & qa_2 (2-hop cross-document bridge QA):
    n_docs = max(30, int(round(body_budget / toks_per_qa_doc)))
    docs: list[str] = []
    used_people: set[str] = set()
    for i in range(n_docs):
        fn = rng.choice(_QA_FIRST_NAMES)
        ln = rng.choice(_QA_LAST_NAMES)
        person = f"{fn} {ln}-{i:03d}"
        used_people.add(person)
        city = rng.choice(_QA_CITIES)
        field = rng.choice(_QA_FIELDS)
        year = rng.randint(1965, 2024)
        proj = f"Project {rng.choice(_RULER_ADJECTIVES).title()}-{i:03d}"
        docs.append(
            f"Document {i + 1}:\n"
            f"Dr. {person} founded {proj} in {city} during {year}, specializing in {field}. "
            f"{_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
        )

    if task == "qa_1":
        t_idx = max(1, min(n_docs - 2, int(round(depth * n_docs))))
        t_person = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}"
        t_city = rng.choice(_QA_CITIES)
        t_inst = f"Institute of {rng.choice(_RULER_ADJECTIVES).title()} {rng.choice(_RULER_NOUNS).title()}"
        t_year = str(rng.randint(1972, 2023))
        docs[t_idx] = (
            f"Document {t_idx + 1}:\n"
            f"In {t_year}, researcher {t_person} established the {t_inst} in the city of {t_city} "
            f"to study long-range telemetry archives. {_ESSAY_PARAGRAPHS[sample_idx % len(_ESSAY_PARAGRAPHS)]}"
        )
        prompt = (
            "Answer the question based strictly on the provided documents. Give a short, exact answer.\n\n"
            + "\n\n".join(docs)
            + f"\n\nQuestion: In which city did {t_person} establish the {t_inst}? Reply with ONLY the city name."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": [t_city],
            "match_mode": "all",
        }

    # qa_2: Two-hop cross-document bridge (Doc A at ~18% depth, Doc B at ~74% depth)
    idx_a = max(1, min(n_docs // 3, int(round((0.12 + 0.02 * sample_idx) * n_docs))))
    idx_b = max(idx_a + 10, min(n_docs - 2, int(round((0.68 + 0.02 * sample_idx) * n_docs))))
    t_person = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}"
    bridge_code = f"Initiative {rng.choice(_RULER_ADJECTIVES).title()}-{rng.choice(_RULER_NOUNS).title()}"
    t_city = rng.choice(_QA_CITIES)
    docs[idx_a] = (
        f"Document {idx_a + 1}:\n"
        f"Biographical Note: Chief scientist {t_person} led the archival division known as {bridge_code} "
        f"for twelve years. {_ESSAY_PARAGRAPHS[0]}"
    )
    docs[idx_b] = (
        f"Document {idx_b + 1}:\n"
        f"Facility Registry: The permanent headquarters of {bridge_code} is located in {t_city}, "
        f"housing its primary calibration vault. {_ESSAY_PARAGRAPHS[1]}"
    )
    prompt = (
        "Answer the multi-hop question based strictly on the provided documents. Give a short, exact answer.\n\n"
        + "\n\n".join(docs)
        + f"\n\nQuestion: In which city is the permanent headquarters of the archival division led by {t_person}? "
        "Reply with ONLY the city name."
    )
    return {
        "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
        "subtask": task,
        "prompt": prompt,
        "gold": [t_city],
        "match_mode": "all",
    }


def build_ruler_items(
    target_tokens: int,
    samples_per_task: int,
    base_url: str | None = None,
    model_id: str = "",
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic 13-task RULER suite calibrated via the server's ``/tokenize`` endpoint."""
    sample_essay = "\n\n".join(
        f"[Archive Log {i:04d}] {_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
        for i in range(10)
    )
    toks_essay = max(35.0, count_tokens_via_server(base_url, model_id, sample_essay, api_key) / 10.0)

    grass_p = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        * 5
    ).strip()
    sample_grass = "\n\n".join(grass_p for _ in range(10))
    toks_grass = max(50.0, count_tokens_via_server(base_url, model_id, sample_grass, api_key) / 10.0)

    if target_tokens >= 65536:
        # Representative deterministic calibration for 64k/128k so random UUIDs, 5-digit CWE
        # indices + `rareXXXX` tail words, and coded FWE words land tightly near target_tokens
        # without overflowing MAX_MODEL_LEN, while keeping 16k/32k bit-for-bit unchanged.
        cal_rng = random.Random(202664 + int(target_tokens))

        sample_kv = "\n".join(
            f"One of the special magic numbers for "
            f"{cal_rng.choice(_RULER_ADJECTIVES)}-{cal_rng.choice(_RULER_NOUNS)}-{i * 100:04d} "
            f"is: {cal_rng.randint(1000000, 9999999)}."
            for i in range(40)
        )
        toks_kv = max(12.0, count_tokens_via_server(base_url, model_id, sample_kv, api_key) / 40.0)

        sample_uuid_kv = "\n".join(
            f"One of the special magic UUIDs for {_rand_uuid(cal_rng)} is: {_rand_uuid(cal_rng)}."
            for _ in range(40)
        )
        toks_uuid_kv = max(
            25.0, count_tokens_via_server(base_url, model_id, sample_uuid_kv, api_key) / 40.0
        )

        # Estimate CWE word count to represent the true mix of adj+noun (~4,110 slots) vs rareXXXX
        # and the true index digit width (up to 4-5 digits at 64k/128k).
        est_cwe_n = max(1200, int(round(target_tokens / 5.5)))
        vocab_cal = [f"{a}{n}" for a in _RULER_ADJECTIVES for n in _RULER_NOUNS]
        cal_rng.shuffle(vocab_cal)
        adj_noun_frac = min(1.0, (300.0 + (len(vocab_cal) - 10) * 3.0) / float(est_cwe_n))
        max_rare_idx = 1270 + max(1, (est_cwe_n - 4110) // 3)
        cwe_parts: list[str] = []
        for k in range(200):
            pos_num = 1 + int(round((k + 0.5) * est_cwe_n / 200.0))
            if cal_rng.random() < adj_noun_frac:
                w = vocab_cal[k % len(vocab_cal)]
            else:
                w = f"rare{cal_rng.randint(1270, max_rare_idx):04d}"
            cwe_parts.append(f"{pos_num}. {w}")
        sample_cwe = " ".join(cwe_parts)
        toks_cwe = max(2.5, count_tokens_via_server(base_url, model_id, sample_cwe, api_key) / 200.0)

        alpha_l = "abcdefghjkmnpqrstuvwxyz"
        sample_fwe = " ".join(
            "".join(cal_rng.choice(alpha_l) for _ in range(6)) for _ in range(200)
        )
        toks_fwe = max(1.5, count_tokens_via_server(base_url, model_id, sample_fwe, api_key) / 200.0)

        sample_qa = "\n\n".join(
            f"Document {i * 50 + 1}:\n"
            f"Dr. {cal_rng.choice(_QA_FIRST_NAMES)} {cal_rng.choice(_QA_LAST_NAMES)}-{i * 50:03d} "
            f"founded Project {cal_rng.choice(_RULER_ADJECTIVES).title()}-{i * 50:03d} in "
            f"{cal_rng.choice(_QA_CITIES)} during {cal_rng.randint(1965, 2024)}, "
            f"specializing in {cal_rng.choice(_QA_FIELDS)}. "
            f"{_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(20)
        )
        toks_qa = max(55.0, count_tokens_via_server(base_url, model_id, sample_qa, api_key) / 20.0)
    else:
        sample_kv = "\n".join(
            f"One of the special magic numbers for amber-beacon-{i:04d} is: {1000000 + i}."
            for i in range(20)
        )
        toks_kv = max(12.0, count_tokens_via_server(base_url, model_id, sample_kv, api_key) / 20.0)

        sample_uuid_kv = "\n".join(
            f"One of the special magic UUIDs for 12345678-1234-5678-9abc-def0123456{i:02d} is: "
            f"abcdef01-2345-6789-abcd-ef01234567{i:02d}."
            for i in range(20)
        )
        toks_uuid_kv = max(25.0, count_tokens_via_server(base_url, model_id, sample_uuid_kv, api_key) / 20.0)

        sample_cwe = " ".join(f"{i + 1}. amberbeacon" for i in range(100))
        toks_cwe = max(2.5, count_tokens_via_server(base_url, model_id, sample_cwe, api_key) / 100.0)

        sample_fwe = " ".join("krmtqv" for _ in range(100))
        toks_fwe = max(1.5, count_tokens_via_server(base_url, model_id, sample_fwe, api_key) / 100.0)

        sample_qa = "\n\n".join(
            f"Document {i + 1}:\n"
            f"Dr. Amina Alvarez-{i:03d} founded Project Amber-{i:03d} in Bergen during 2005, "
            f"specializing in acoustic metamaterials. {_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(10)
        )
        toks_qa = max(55.0, count_tokens_via_server(base_url, model_id, sample_qa, api_key) / 10.0)

    items: list[dict[str, Any]] = []
    for task in RULER_TASKS:
        for s_idx in range(samples_per_task):
            items.append(
                _build_single_ruler_item(
                    task=task,
                    sample_idx=s_idx,
                    target_tokens=target_tokens,
                    toks_per_essay_para=toks_essay,
                    toks_per_grass_para=toks_grass,
                    toks_per_kv_line=toks_kv,
                    toks_per_uuid_kv_line=toks_uuid_kv,
                    toks_per_cwe_word=toks_cwe,
                    toks_per_fwe_word=toks_fwe,
                    toks_per_qa_doc=toks_qa,
                )
            )
    return items


def score_ruler_item(final_text: str, gold_list: list[str]) -> float:
    """Official RULER `string_match_all` recall fraction over gold reference strings."""
    if not gold_list:
        return 0.0
    pred_l = final_text.lower()
    hits = sum(1 for g in gold_list if str(g).lower() in pred_l)
    return float(hits) / float(len(gold_list))


# ==============================================================================
# 5. GPQA Diamond, AIME 2025, & Multimodal Loaders + Answer Verifiers
# ==============================================================================


def extract_mcq_letter(text: str, valid_letters: str = "ABCD") -> str:
    """Extract final MCQ option letter robustly from formatted or free-form responses."""
    if not text:
        return ""
    cls_pat = f"[{re.escape(valid_letters)}]"
    patterns = (
        rf"\\boxed\{{\s*\(?({cls_pat})\)?\s*\}}",
        rf"(?:final\s+answer|the\s+answer|correct\s+answer|answer)\s*(?:is|:)\s*(?:\*\*|\()?({cls_pat})(?:\*\*|\))?\b",
        rf"\*\*({cls_pat})\*\*\s*$",
        rf"(?:^|\n)\s*\(?({cls_pat})\)?[\.\)]?\s*$",
    )
    for pat in patterns:
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()
    # Last standalone valid uppercase option letter near end of response:
    tail = text[-120:]
    m_all = list(re.finditer(rf"\b({cls_pat})\b", tail))
    if m_all:
        return m_all[-1].group(1).upper()
    return ""


def extract_aime_integer(text: str) -> str:
    """Extract canonical AIME integer answer in ``[0..999]``."""
    if not text:
        return ""
    boxed = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    if boxed:
        inner = boxed[-1].group(1).strip().replace(",", "")
        m_num = re.search(r"-?\d+", inner)
        if m_num:
            return str(int(m_num.group(0)))
    ans_m = list(
        re.finditer(
            r"(?:final\s+answer|answer)\s*(?:is|:)\s*(?:\$|\*\*)*(-?\d{1,4})(?:\$|\*\*)*",
            text,
            flags=re.IGNORECASE,
        )
    )
    if ans_m:
        return str(int(ans_m[-1].group(1)))
    nums = re.findall(r"\b\d{1,3}\b", text[-200:])
    if nums:
        return str(int(nums[-1]))
    return ""


def _parse_float_maybe(s: str) -> float | None:
    cleaned = s.strip().replace(",", "").replace("$", "").replace("%", "").replace("°", "")
    cleaned = cleaned.rstrip(".")
    # Handle simple fractions like 3/4
    m_frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", cleaned)
    if m_frac:
        denom = float(m_frac.group(2))
        return float(m_frac.group(1)) / denom if abs(denom) > 1e-12 else None
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_short_answer(text: str) -> str:
    """Extract concise final value from `\\boxed{...}`, `Answer: ...`, or last non-empty line."""
    if not text:
        return ""
    boxed = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    if boxed:
        return boxed[-1].group(1).strip()
    ans_m = list(
        re.finditer(
            r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*(.+?)(?:\n|$)",
            text,
            flags=re.IGNORECASE,
        )
    )
    if ans_m:
        return ans_m[-1].group(1).strip().strip("*").strip("$").rstrip(".")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip("*").strip("$").rstrip(".") if lines else ""


def score_open_or_numeric(final_text: str, gold: str) -> tuple[bool, str]:
    extracted = extract_short_answer(final_text)
    g_str = str(gold).strip()
    if extracted.lower() == g_str.lower():
        return True, extracted
    p_num = _parse_float_maybe(extracted)
    g_num = _parse_float_maybe(g_str)
    if p_num is not None and g_num is not None:
        tol = max(1e-2, 1e-3 * abs(g_num))
        if abs(p_num - g_num) <= tol:
            return True, extracted
    # Also check if final number in extracted matches gold number:
    if g_num is not None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", extracted)
        if nums:
            p2 = _parse_float_maybe(nums[-1])
            if p2 is not None and abs(p2 - g_num) <= max(1e-2, 1e-3 * abs(g_num)):
                return True, nums[-1]
    return False, extracted


def load_ifeval_items(paths: BenchPaths) -> list[dict[str, Any]]:
    if paths.data_root is not None:
        p = paths.data_root / "text" / "google" / "IFEval" / "ifeval_input_data.jsonl"
        if p.is_file():
            return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if paths.prep_root is not None:
        p = paths.prep_root / "ifeval" / "items.jsonl"
        if p.is_file():
            out: list[dict[str, Any]] = []
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    out.append(rec["q"])
            return out
    raise FileNotFoundError(
        "IFEval dataset not found. Set MUSE_BENCH_DATA_ROOT or MUSE_BENCH_PREP_ROOT."
    )


def load_gpqa_diamond_items(paths: BenchPaths) -> list[dict[str, Any]]:
    if paths.data_root is None:
        raise FileNotFoundError("Set MUSE_BENCH_DATA_ROOT to load GPQA Diamond.")
    csv_path = paths.data_root / "text" / "Idavidrein" / "gpqa" / "gpqa_diamond.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"GPQA Diamond CSV missing under MUSE_BENCH_DATA_ROOT: {csv_path.name}")

    items: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            q_text = str(row["Question"]).strip()
            correct = str(row["Correct Answer"]).strip()
            opts = [
                (correct, True),
                (str(row["Incorrect Answer 1"]).strip(), False),
                (str(row["Incorrect Answer 2"]).strip(), False),
                (str(row["Incorrect Answer 3"]).strip(), False),
            ]
            rng = random.Random(202615 + idx)
            rng.shuffle(opts)
            letters = ["A", "B", "C", "D"]
            gold_letter = ""
            opt_lines: list[str] = []
            for let, (txt, is_gold) in zip(letters, opts):
                opt_lines.append(f"({let}) {txt}")
                if is_gold:
                    gold_letter = let
            domain = str(row.get("High-level domain", row.get("Subdomain", "Science"))).strip()
            items.append(
                {
                    "id": f"gpqa_{idx:03d}",
                    "idx": idx,
                    "subtask": domain or "Science",
                    "prompt": (
                        "Solve the following graduate-level multiple-choice science question carefully.\n\n"
                        f"{q_text}\n\n"
                        + "\n".join(opt_lines)
                        + "\n\nConclude your final response with your chosen option letter in the exact format: \\boxed{X}"
                    ),
                    "gold": gold_letter,
                }
            )
    return items


def load_aime25_items(paths: BenchPaths) -> list[dict[str, Any]]:
    cache_file = paths.datasets_cache_dir / "aime25.jsonl"
    if not cache_file.is_file():
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        if paths.hf_cache is not None:
            os.environ.setdefault("HF_HOME", str(paths.hf_cache))
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds = load_dataset("math-ai/aime25", split="test")
        with cache_file.open("w", encoding="utf-8") as f:
            for idx, row in enumerate(ds):
                rec = {
                    "id": f"aime25_{idx:02d}",
                    "idx": idx,
                    "problem": str(row["problem"]).strip(),
                    "answer": str(int(str(row["answer"]).strip())),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    items: list[dict[str, Any]] = []
    for ln in cache_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        items.append(
            {
                "id": rec["id"],
                "idx": int(rec["idx"]),
                "subtask": "aime_2025",
                "prompt": (
                    "Solve the following AIME 2025 mathematics competition problem. "
                    "The answer is an integer from 0 to 999.\n\n"
                    f"{rec['problem']}\n\n"
                    "Conclude your final response with the exact integer answer inside \\boxed{N}."
                ),
                "gold": str(int(rec["answer"])),
            }
        )
    return items


def _stratified_select(
    items: list[dict[str, Any]],
    key_fn: Any,
    per_group: int,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[str(key_fn(it))].append(it)
    selected: list[dict[str, Any]] = []
    for gname in sorted(groups.keys()):
        glist = groups[gname]
        n = len(glist)
        if n <= per_group:
            selected.extend(glist)
        else:
            step = n / float(per_group)
            idxs = [min(n - 1, int(round(i * step))) for i in range(per_group)]
            # Guarantee unique indices preserving order:
            seen: set[int] = set()
            for ix in idxs:
                while ix in seen and ix + 1 < n:
                    ix += 1
                if ix not in seen:
                    seen.add(ix)
                    selected.append(glist[ix])
    return selected


def load_mmmu_items(paths: BenchPaths, stratified_per_subject: int | None = 5) -> list[dict[str, Any]]:
    if paths.prep_root is None:
        raise FileNotFoundError("Set MUSE_BENCH_PREP_ROOT to load MMMU.")
    p = paths.prep_root / "mmmu" / "items.jsonl"
    raw = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if stratified_per_subject is not None:
        raw = _stratified_select(
            raw,
            key_fn=lambda it: it.get("meta", {}).get("subject", "Unknown"),
            per_group=stratified_per_subject,
        )
    return raw


def load_mathvista_items(paths: BenchPaths, stratified_per_task: int | None = 20) -> list[dict[str, Any]]:
    if paths.prep_root is None:
        raise FileNotFoundError("Set MUSE_BENCH_PREP_ROOT to load MathVista.")
    p = paths.prep_root / "mathvista" / "items.jsonl"
    raw = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if stratified_per_task is not None:
        raw = _stratified_select(
            raw,
            key_fn=lambda it: it.get("meta", {}).get("task", "unknown"),
            per_group=stratified_per_task,
        )
    return raw


def load_ocrbench_items(paths: BenchPaths, stratified_per_type: int | None = 10) -> list[dict[str, Any]]:
    if paths.prep_root is None:
        raise FileNotFoundError("Set MUSE_BENCH_PREP_ROOT to load OCRBench.")
    p = paths.prep_root / "ocrbench" / "items.jsonl"
    raw = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if stratified_per_type is not None:
        raw = _stratified_select(
            raw,
            key_fn=lambda it: it.get("meta", {}).get("question_type", "unknown"),
            per_group=stratified_per_type,
        )
    return raw


def build_mmmu_messages(item: dict[str, Any], paths: BenchPaths) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    q = item["q"]
    q_text = str(q["question"]).strip()
    options = q.get("options") or []
    q_type = str(q.get("question_type", "multiple-choice"))
    img_map: dict[str, dict[str, Any]] = item.get("media", {}).get("images_by_number", {}) or {}

    parts: list[dict[str, Any]] = []
    used_nums: set[str] = set()
    tokens = re.split(r"(<image\s+\d+>)", q_text)
    for tok in tokens:
        m = re.fullmatch(r"<image\s+(\d+)>", tok)
        if m:
            num = m.group(1)
            if num in img_map:
                img_path = paths.resolve_prep_image("mmmu", img_map[num]["path"])
                parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})
                used_nums.add(num)
        elif tok:
            parts.append({"type": "text", "text": tok})

    # Prepend any attached image not explicitly referenced by `<image N>`:
    extra_imgs: list[dict[str, Any]] = []
    for num in sorted(img_map.keys(), key=lambda x: int(x) if x.isdigit() else 99):
        if num not in used_nums:
            img_path = paths.resolve_prep_image("mmmu", img_map[num]["path"])
            extra_imgs.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})
    parts = extra_imgs + parts

    if q_type == "multiple-choice" and options:
        letters = [chr(ord("A") + i) for i in range(len(options))]
        opt_block = "\n".join(f"({let}) {opt}" for let, opt in zip(letters, options))
        parts.append(
            {
                "type": "text",
                "text": (
                    f"\n\nOptions:\n{opt_block}\n\n"
                    "Answer the question based on the image(s) above. "
                    "Conclude with ONLY the chosen option letter inside \\boxed{X}."
                ),
            }
        )
        meta_ans = {"q_type": "mcq", "gold": str(item["answer"]).strip().upper(), "valid_letters": "".join(letters)}
    else:
        parts.append(
            {
                "type": "text",
                "text": (
                    "\n\nAnswer the question concisely based on the image(s) above. "
                    "Conclude with the exact final answer inside \\boxed{...}."
                ),
            }
        )
        meta_ans = {"q_type": "open", "gold": str(item["answer"]).strip()}

    return [{"role": "user", "content": parts}], meta_ans


def build_mathvista_messages(item: dict[str, Any], paths: BenchPaths) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    q = item["q"]
    imgs = item.get("media", {}).get("images", []) or []
    parts: list[dict[str, Any]] = []
    for im in imgs:
        img_path = paths.resolve_prep_image("mathvista", im["path"])
        parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})

    choices = q.get("choices") or []
    gold = str(item["answer"]).strip()
    if choices:
        letters = [chr(ord("A") + i) for i in range(len(choices))]
        gold_letter = ""
        for let, ch in zip(letters, choices):
            if str(ch).strip() == gold:
                gold_letter = let
                break
        opt_block = "\n".join(f"({let}) {ch}" for let, ch in zip(letters, choices))
        text_q = (
            f"{str(q.get('question', q.get('query', ''))).strip()}\n\n"
            f"Choices:\n{opt_block}\n\n"
            "Solve carefully based on the image and conclude with the chosen option letter in \\boxed{X}."
        )
        parts.append({"type": "text", "text": text_q})
        meta_ans = {
            "q_type": "mcq",
            "gold": gold_letter,
            "gold_text": gold,
            "valid_letters": "".join(letters),
        }
    else:
        query_text = str(q.get("query") or q.get("question") or "").strip()
        parts.append(
            {
                "type": "text",
                "text": (
                    f"{query_text}\n\n"
                    "Solve carefully based on the image and conclude with the exact final value inside \\boxed{...}."
                ),
            }
        )
        meta_ans = {"q_type": "open", "gold": gold}

    return [{"role": "user", "content": parts}], meta_ans


def build_ocrbench_messages(item: dict[str, Any], paths: BenchPaths) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    imgs = item.get("media", {}).get("images", []) or []
    parts: list[dict[str, Any]] = []
    for im in imgs:
        img_path = paths.resolve_prep_image("ocrbench", im["path"])
        parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})
    question = str(item["q"]["question"]).strip()
    parts.append(
        {
            "type": "text",
            "text": f"{question}\nReply directly and concisely with the exact answer shown in the image.",
        }
    )
    gold_raw = item["answer"]
    gold_list = [str(x).strip() for x in (gold_raw if isinstance(gold_raw, list) else [gold_raw])]
    return [{"role": "user", "content": parts}], {"q_type": "ocr", "gold_list": gold_list}


def score_multimodal_answer(final_text: str, meta_ans: dict[str, Any]) -> tuple[bool, str]:
    qt = meta_ans["q_type"]
    if qt == "mcq":
        valid = meta_ans.get("valid_letters", "ABCD")
        pred_let = extract_mcq_letter(final_text, valid_letters=valid)
        gold_let = str(meta_ans.get("gold", "")).upper()
        if gold_let and pred_let == gold_let:
            return True, pred_let
        # Fallback for MathVista where model outputs exact choice text instead of letter:
        gold_text = str(meta_ans.get("gold_text", "")).strip()
        if gold_text:
            ok_open, ext = score_open_or_numeric(final_text, gold_text)
            if ok_open:
                return True, ext
        return False, pred_let
    if qt == "ocr":
        gold_list = meta_ans["gold_list"]
        pred_clean = final_text.strip()
        pred_norm = re.sub(r"\s+", " ", pred_clean).lower()
        pred_nospace = re.sub(r"\s+", "", pred_clean).lower()
        for g in gold_list:
            g_norm = re.sub(r"\s+", " ", g.strip()).lower()
            g_nospace = re.sub(r"\s+", "", g.strip()).lower()
            if g_norm and (g_norm in pred_norm or (len(g_nospace) >= 3 and g_nospace in pred_nospace)):
                return True, pred_clean[:120]
        return False, pred_clean[:120]
    return score_open_or_numeric(final_text, str(meta_ans["gold"]))


def build_mm_long_multi_image_8k_items(
    paths: BenchPaths,
    base_url: str,
    model_id: str,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Construct 60 deterministic >8,192-token Multi-Image Long-Context Visual QA items.

    Each item embeds 5 images (1 labeled target Figure at 15%–45% depth + 4 distractor images)
    interleaved with ~9,500–11,500 tokens of technical archive text, placing the target figure
    >6,000 tokens before the final question (far beyond SWA-2048 and forcing 100% active sparse
    routing over mixed visual + text KV pages at BOTH 8,192 and 4,096 budgets!).
    """
    mmmu_all = load_mmmu_items(paths, stratified_per_subject=None)
    mv_all = load_mathvista_items(paths, stratified_per_task=None)
    ocr_all = load_ocrbench_items(paths, stratified_per_type=None)

    # Filter to single-image clean items so every multi-image prompt has exactly 5 images:
    mmmu_1img = [
        it for it in mmmu_all
        if len(it.get("media", {}).get("images_by_number", {})) == 1
        and it.get("q", {}).get("question_type") == "multiple-choice"
    ]
    mv_1img = [it for it in mv_all if len(it.get("media", {}).get("images", [])) == 1]
    ocr_1img = [it for it in ocr_all if len(it.get("media", {}).get("images", [])) == 1]

    # Pick 20 target items from each domain (using offset slice for diversity):
    targets: list[tuple[str, dict[str, Any]]] = []
    for idx_t in range(20):
        targets.append(("mmmu", mmmu_1img[(idx_t * 17 + 5) % len(mmmu_1img)]))
    for idx_t in range(20):
        targets.append(("mathvista", mv_1img[(idx_t * 29 + 11) % len(mv_1img)]))
    for idx_t in range(20):
        targets.append(("ocrbench", ocr_1img[(idx_t * 37 + 7) % len(ocr_1img)]))

    # Build distractor image pool (distinct from targets):
    target_ids = {(src, it["id"]) for src, it in targets}
    distractors: list[tuple[str, str]] = []
    for src, pool in (("mmmu", mmmu_1img), ("mathvista", mv_1img), ("ocrbench", ocr_1img)):
        for it in pool:
            if (src, it["id"]) in target_ids:
                continue
            if src == "mmmu":
                im_info = next(iter(it["media"]["images_by_number"].values()))
            else:
                im_info = it["media"]["images"][0]
            distractors.append((src, im_info["path"]))
            if len(distractors) >= 360:
                break

    # Calibrate prose tokens via /tokenize so every prompt hits ~10,500–12,500 total tokens (> 8,192!):
    sample_p = "\n\n".join(
        f"Archive Section {k:03d}: {_ESSAY_PARAGRAPHS[k % len(_ESSAY_PARAGRAPHS)]}"
        for k in range(10)
    )
    toks_per_para = max(35.0, count_tokens_via_server(base_url, model_id, sample_p, api_key) / 10.0)
    # Target ~9,600 text tokens + ~1,200–2,500 visual tokens = ~10,800–12,500 tokens (> 8,192 guaranteed!):
    total_text_paras = max(140, int(round(9600.0 / toks_per_para)))

    long_items: list[dict[str, Any]] = []
    for i, (src, tgt) in enumerate(targets):
        rng = random.Random(202699 + i)
        target_slot = 1 + (i % 2)  # Figure 1 or Figure 2 (always early -> >6,500 tokens before final Q!)
        if src == "mmmu":
            t_img_raw = next(iter(tgt["media"]["images_by_number"].values()))["path"]
        else:
            t_img_raw = tgt["media"]["images"][0]["path"]

        fig_specs: list[tuple[str, str, bool]] = []
        d_picked = [distractors[(i * 7 + k * 19) % len(distractors)] for k in range(4)]
        d_iter = iter(d_picked)
        for slot in range(1, 6):
            if slot == target_slot:
                fig_specs.append((src, t_img_raw, True))
            else:
                ds, dp = next(d_iter)
                fig_specs.append((ds, dp, False))

        # Distribute text paragraphs across the 6 gaps (heavy tail after Figure target_slot so target is >6k tokens back!):
        gap_counts = [
            12,
            24,
            max(35, total_text_paras // 5),
            max(35, total_text_paras // 5),
            max(35, total_text_paras // 5),
            max(40, total_text_paras - 12 - 24 - 3 * max(35, total_text_paras // 5)),
        ]
        long_items.append(
            {
                "id": f"mm_long8k_{src}_{i:02d}_{tgt['id']}",
                "subtask": f"long8k_{src}",
                "source_bench": src,
                "target_item": tgt,
                "target_slot": target_slot,
                "fig_specs": fig_specs,
                "gap_counts": gap_counts,
                "seed_offset": i,
            }
        )
    return long_items


def build_mm_long_messages(
    entry: dict[str, Any], paths: BenchPaths
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    src = entry["source_bench"]
    tgt = entry["target_item"]
    target_slot = int(entry["target_slot"])
    fig_specs = entry["fig_specs"]
    gap_counts = entry["gap_counts"]
    seed_off = int(entry["seed_offset"])

    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are reviewing a long multimodal technical dossier containing 5 labeled figures "
                "(Figure 1 through Figure 5) interleaved with archival text sections. "
                "Examine all figures carefully, then answer the question at the very end referring "
                f"strictly to Figure {target_slot}.\n\n"
            ),
        }
    ]
    para_counter = 0
    for gap_i, n_p in enumerate(gap_counts):
        chunk_lines = [
            f"[Dossier Note {para_counter + k:04d}] "
            f"{_ESSAY_PARAGRAPHS[(para_counter + k + seed_off) % len(_ESSAY_PARAGRAPHS)]}"
            for k in range(n_p)
        ]
        para_counter += n_p
        parts.append({"type": "text", "text": "\n\n".join(chunk_lines) + "\n\n"})
        if gap_i < len(fig_specs):
            f_src, f_raw, _ = fig_specs[gap_i]
            img_path = paths.resolve_prep_image(f_src, f_raw)
            parts.append({"type": "text", "text": f"=== Figure {gap_i + 1} ===\n"})
            parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})
            parts.append({"type": "text", "text": f"\n[End of Figure {gap_i + 1}]\n\n"})

    # Build target question referring explicitly to Figure <target_slot>:
    if src == "mmmu":
        q = tgt["q"]
        q_clean = re.sub(r"<image\s+\d+>", f"Figure {target_slot}", str(q["question"])).strip()
        options = q.get("options") or []
        letters = [chr(ord("A") + j) for j in range(len(options))]
        opt_block = "\n".join(f"({let}) {opt}" for let, opt in zip(letters, options))
        parts.append(
            {
                "type": "text",
                "text": (
                    f"Question (refer strictly to Figure {target_slot} above):\n{q_clean}\n\n"
                    f"Options:\n{opt_block}\n\n"
                    "Conclude with ONLY the chosen option letter inside \\boxed{X}."
                ),
            }
        )
        meta_ans = {
            "q_type": "mcq",
            "gold": str(tgt["answer"]).strip().upper(),
            "valid_letters": "".join(letters),
        }
    elif src == "mathvista":
        q = tgt["q"]
        choices = q.get("choices") or []
        gold = str(tgt["answer"]).strip()
        if choices:
            letters = [chr(ord("A") + j) for j in range(len(choices))]
            gold_letter = next(
                (let for let, ch in zip(letters, choices) if str(ch).strip() == gold), ""
            )
            opt_block = "\n".join(f"({let}) {ch}" for let, ch in zip(letters, choices))
            parts.append(
                {
                    "type": "text",
                    "text": (
                        f"Question (refer strictly to Figure {target_slot} above):\n"
                        f"{str(q.get('question', q.get('query', ''))).strip()}\n\n"
                        f"Choices:\n{opt_block}\n\n"
                        "Conclude with the chosen option letter inside \\boxed{X}."
                    ),
                }
            )
            meta_ans = {
                "q_type": "mcq",
                "gold": gold_letter,
                "gold_text": gold,
                "valid_letters": "".join(letters),
            }
        else:
            parts.append(
                {
                    "type": "text",
                    "text": (
                        f"Question (refer strictly to Figure {target_slot} above):\n"
                        f"{str(q.get('query') or q.get('question') or '').strip()}\n\n"
                        "Conclude with the exact final answer inside \\boxed{...}."
                    ),
                }
            )
            meta_ans = {"q_type": "open", "gold": gold}
    else:
        gold_raw = tgt["answer"]
        gold_list = [str(x).strip() for x in (gold_raw if isinstance(gold_raw, list) else [gold_raw])]
        parts.append(
            {
                "type": "text",
                "text": (
                    f"Question (refer strictly to Figure {target_slot} above):\n"
                    f"{str(tgt['q']['question']).strip()}\n"
                    "Reply directly and concisely with the exact text/answer visible in that figure."
                ),
            }
        )
        meta_ans = {"q_type": "ocr", "gold_list": gold_list}

    return [{"role": "user", "content": parts}], meta_ans


# ==============================================================================
# 6. Plan-3 Expansion Loaders (`livecodebench_v6`, `aime_2024`, `longbench_v2`,
#    `math500`, `mmlu_redux`, `humaneval`) — Ready for Overnight Runs
# ==============================================================================


def describe_plan3_hooks(paths: BenchPaths) -> dict[str, dict[str, Any]]:
    """Return portable availability & dataset contract metadata for Plan-3 expansion benchmarks."""
    hooks: dict[str, dict[str, Any]] = {
        "livecodebench_v6": {
            "source_env": "MUSE_BENCH_DATA_ROOT",
            "rel_path": "text/livecodebench/code_generation_lite",
            "reasoning_effort": "high",
            "max_tokens": 16384,
        },
        "aime_2024": {
            "source_env": "MUSE_BENCH_HF_CACHE",
            "hf_dataset": "HuggingFaceH4/aime_2024",
            "reasoning_effort": "xhigh",
            "max_tokens": 24576,
        },
        "longbench_v2": {
            "source_env": "MUSE_BENCH_HF_CACHE",
            "hf_dataset": "THUDM/LongBench-v2",
            "reasoning_effort": "medium",
            "max_tokens": 4096,
        },
        "math500": {
            "source_env": "MUSE_BENCH_HF_CACHE",
            "hf_dataset": "HuggingFaceH4/MATH-500",
            "reasoning_effort": "high",
            "max_tokens": 12288,
        },
        "mmlu_redux": {
            "source_env": "MUSE_BENCH_DATA_ROOT",
            "rel_path": "text/edinburgh-dawg/mmlu-redux",
            "reasoning_effort": "low",
            "max_tokens": 2048,
        },
        "humaneval": {
            "source_env": "MUSE_BENCH_DATA_ROOT",
            "rel_path": "text/openai/openai_humaneval",
            "reasoning_effort": "low",
            "max_tokens": 2048,
        },
    }
    for name, info in hooks.items():
        if "rel_path" in info and paths.data_root is not None:
            info["local_ready"] = (paths.data_root / info["rel_path"]).exists()
        else:
            info["local_ready"] = False
    return hooks


# ==============================================================================
# 7. Resumable Per-Item Execution Engine & Stratified Metrics Aggregator
# ==============================================================================


def load_completed_jsonl(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if rec.get("ok") is True and "item_id" in rec:
                done[str(rec["item_id"])] = rec
        except json.JSONDecodeError:
            continue
    return done


def _record_usage_flags(
    usage: dict[str, Any],
    effective_budget: int | None,
) -> dict[str, Any]:
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    tt = int(usage.get("total_tokens", pt + ct))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": tt,
        "effective_budget": effective_budget,
        "crossed_4096": tt > 4096,
        "crossed_8192": tt > 8192,
        "sparse_active": (tt > effective_budget) if (effective_budget and effective_budget > 0) else False,
    }


def run_single_benchmark(
    benchmark_id: str,
    *,
    config_id: str,
    effective_budget: int | None,
    base_url: str,
    model_id: str,
    api_key: str | None,
    paths: BenchPaths,
    concurrency: int = 8,
    limit: int | None = None,
) -> Path:
    out_dir = paths.bench_cache_root / config_id
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{benchmark_id}.jsonl"
    completed = load_completed_jsonl(jsonl_path)

    # Prepare task list & per-item executor:
    work_items: list[tuple[str, Any]] = []
    eff_conc = concurrency

    if benchmark_id == "ifeval":
        raw_items = load_ifeval_items(paths)
        work_items = [(f"ifeval_{it['key']}", it) for it in raw_items]
        eff_conc = min(concurrency, 14)
    elif benchmark_id in RULER_BENCHMARK_TARGETS:
        target_toks = RULER_BENCHMARK_TARGETS[benchmark_id]
        raw_items = build_ruler_items(target_toks, 10, base_url, model_id, api_key)
        work_items = [(it["id"], it) for it in raw_items]
        eff_conc = min(concurrency, 3 if target_toks >= 131072 else 4)
    elif benchmark_id == "gpqa_diamond":
        raw_items = load_gpqa_diamond_items(paths)
        work_items = [(it["id"], it) for it in raw_items]
        eff_conc = min(concurrency, 14)
    elif benchmark_id == "aime_2025":
        raw_items = load_aime25_items(paths)
        work_items = [(it["id"], it) for it in raw_items]
        eff_conc = min(concurrency, 6)
    elif benchmark_id in ("mmmu_val_150", "mmmu_val_full"):
        per_sub = 5 if benchmark_id == "mmmu_val_150" else None
        raw_items = load_mmmu_items(paths, stratified_per_subject=per_sub)
        work_items = [(str(it["id"]), it) for it in raw_items]
        eff_conc = min(concurrency, 8)
    elif benchmark_id in ("mathvista_100", "mathvista_full"):
        per_t = 20 if benchmark_id == "mathvista_100" else None
        raw_items = load_mathvista_items(paths, stratified_per_task=per_t)
        work_items = [(f"mv_{it['id']}", it) for it in raw_items]
        eff_conc = min(concurrency, 10)
    elif benchmark_id in ("ocrbench_100", "ocrbench_full"):
        per_t = 10 if benchmark_id == "ocrbench_100" else None
        raw_items = load_ocrbench_items(paths, stratified_per_type=per_t)
        work_items = [(f"ocr_{it['id']}", it) for it in raw_items]
        eff_conc = min(concurrency, 12)
    elif benchmark_id == "mm_long_multi_image_8k":
        raw_items = build_mm_long_multi_image_8k_items(paths, base_url, model_id, api_key)
        work_items = [(it["id"], it) for it in raw_items]
        eff_conc = min(concurrency, 4)
    else:
        raise ValueError(
            f"Benchmark {benchmark_id!r} is registered as a Plan-3 expansion hook or unsupported. "
            f"Supported live runners: {', '.join(PLAN2_MULTIMODAL_BENCHMARKS)}"
        )

    if limit is not None and limit > 0:
        work_items = work_items[:limit]

    pending = [(iid, item) for iid, item in work_items if iid not in completed]
    total_n = len(work_items)
    already_n = total_n - len(pending)
    print(
        f"[{config_id}] {benchmark_id}: total={total_n}, cached={already_n}, "
        f"remaining={len(pending)}, concurrency={eff_conc}",
        flush=True,
    )
    if not pending:
        return jsonl_path

    def _eval_one(iid: str, item: Any) -> dict[str, Any]:
        try:
            if benchmark_id == "ifeval":
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    [{"role": "user", "content": str(item["prompt"])}],
                    reasoning_effort="low",
                    temperature=0.0,
                    max_tokens=1536,
                    api_key=api_key,
                    timeout=300.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                ev = evaluate_ifeval_item(
                    parsed["final_text"],
                    list(item["instruction_id_list"]),
                    list(item["kwargs"]),
                )
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": "ifeval",
                    "ok": True,
                    "score": 1.0 if ev["prompt_strict"] else 0.0,
                    "ifeval": ev,
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id in RULER_BENCHMARK_TARGETS:
                target_toks = RULER_BENCHMARK_TARGETS[benchmark_id]
                ruler_timeout = (
                    1800.0 if target_toks >= 131072 else (1200.0 if target_toks >= 65536 else 600.0)
                )
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    [{"role": "user", "content": item["prompt"]}],
                    reasoning_effort="low",
                    temperature=0.0,
                    max_tokens=512,
                    api_key=api_key,
                    timeout=ruler_timeout,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                sc = score_ruler_item(parsed["final_text"], item["gold"])
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": item["subtask"],
                    "ok": True,
                    "score": sc,
                    "gold": item["gold"],
                    "final_preview": parsed["final_text"][:200],
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id == "gpqa_diamond":
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    [{"role": "user", "content": item["prompt"]}],
                    reasoning_effort="high",
                    temperature=0.6,
                    top_p=0.95,
                    top_k=64,
                    max_tokens=16384,
                    seed=202615 + int(item["idx"]),
                    api_key=api_key,
                    timeout=2400.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                pred = extract_mcq_letter(parsed["final_text"], "ABCD")
                correct = pred == item["gold"]
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": item["subtask"],
                    "ok": True,
                    "score": 1.0 if correct else 0.0,
                    "extracted": pred,
                    "gold": item["gold"],
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id == "aime_2025":
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    [{"role": "user", "content": item["prompt"]}],
                    reasoning_effort="xhigh",
                    temperature=0.6,
                    top_p=0.95,
                    top_k=64,
                    max_tokens=24576,
                    seed=202625 + int(item["idx"]),
                    api_key=api_key,
                    timeout=3600.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                pred = extract_aime_integer(parsed["final_text"])
                correct = pred == item["gold"]
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": "aime_2025",
                    "ok": True,
                    "score": 1.0 if correct else 0.0,
                    "extracted": pred,
                    "gold": item["gold"],
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id in ("mmmu_val_150", "mmmu_val_full"):
                msgs, meta_ans = build_mmmu_messages(item, paths)
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    msgs,
                    reasoning_effort="medium",
                    temperature=0.0,
                    max_tokens=3072,
                    api_key=api_key,
                    timeout=400.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                ok_ans, ext = score_multimodal_answer(parsed["final_text"], meta_ans)
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": str(item.get("meta", {}).get("subject", "Unknown")),
                    "ok": True,
                    "score": 1.0 if ok_ans else 0.0,
                    "extracted": ext,
                    "gold": meta_ans.get("gold", ""),
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id in ("mathvista_100", "mathvista_full"):
                msgs, meta_ans = build_mathvista_messages(item, paths)
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    msgs,
                    reasoning_effort="low",
                    temperature=0.0,
                    max_tokens=2048,
                    api_key=api_key,
                    timeout=400.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                ok_ans, ext = score_multimodal_answer(parsed["final_text"], meta_ans)
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": str(item.get("meta", {}).get("task", "unknown")),
                    "ok": True,
                    "score": 1.0 if ok_ans else 0.0,
                    "extracted": ext,
                    "gold": meta_ans.get("gold") or meta_ans.get("gold_text", ""),
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id in ("ocrbench_100", "ocrbench_full"):
                msgs, meta_ans = build_ocrbench_messages(item, paths)
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    msgs,
                    reasoning_effort="low",
                    temperature=0.0,
                    max_tokens=512,
                    api_key=api_key,
                    timeout=300.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                ok_ans, ext = score_multimodal_answer(parsed["final_text"], meta_ans)
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": str(item.get("meta", {}).get("question_type", "unknown")),
                    "ok": True,
                    "score": 1.0 if ok_ans else 0.0,
                    "extracted": ext,
                    "gold": meta_ans.get("gold_list", []),
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            if benchmark_id == "mm_long_multi_image_8k":
                msgs, meta_ans = build_mm_long_messages(item, paths)
                resp = query_chat_completion(
                    base_url,
                    model_id,
                    msgs,
                    reasoning_effort="low",
                    temperature=0.0,
                    max_tokens=2048,
                    api_key=api_key,
                    timeout=600.0,
                )
                parsed = parse_muse_glimmer_response(resp["choices"][0])
                ok_ans, ext = score_multimodal_answer(parsed["final_text"], meta_ans)
                uflags = _record_usage_flags(resp.get("usage", {}), effective_budget)
                return {
                    "item_id": iid,
                    "benchmark": benchmark_id,
                    "subtask": item["subtask"],
                    "ok": True,
                    "score": 1.0 if ok_ans else 0.0,
                    "extracted": ext,
                    "gold": meta_ans.get("gold") or meta_ans.get("gold_list", []),
                    "target_slot": item["target_slot"],
                    "latency_ms": resp.get("_client_latency_ms", 0.0),
                    "finish_reason": parsed["finish_reason"],
                    "truncated_in_reasoning": parsed["truncated_in_reasoning"],
                    "reasoning_chars": len(parsed["reasoning_text"]),
                    "final_chars": len(parsed["final_text"]),
                    **uflags,
                }

            raise ValueError(f"Unhandled benchmark_id={benchmark_id}")
        except Exception as exc:  # noqa: BLE001
            return {
                "item_id": iid,
                "benchmark": benchmark_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    write_lock = threading.Lock()
    t_bench0 = time.monotonic()
    done_now = 0
    errors_now = 0

    with jsonl_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, eff_conc)) as pool:
            futs = {pool.submit(_eval_one, iid, item): iid for iid, item in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_now += 1
                    if not rec.get("ok"):
                        errors_now += 1
                    if done_now == len(pending) or (done_now % max(1, min(20, len(pending) // 5 or 1)) == 0):
                        el = time.monotonic() - t_bench0
                        print(
                            f"  [{config_id}] {benchmark_id}: {already_n + done_now}/{total_n} "
                            f"(+{done_now} in {el:.1f}s, errs={errors_now})",
                            flush=True,
                        )

    return jsonl_path


def _summarize_benchmark_records(
    benchmark_id: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    ok_recs = [r for r in records if r.get("ok") is True]
    n = len(ok_recs)
    if n == 0:
        return {"n": 0}

    prompt_toks = [int(r.get("prompt_tokens", 0)) for r in ok_recs]
    comp_toks = [int(r.get("completion_tokens", 0)) for r in ok_recs]
    tot_toks = [int(r.get("total_tokens", 0)) for r in ok_recs]
    lat_ms = [float(r.get("latency_ms", 0.0)) for r in ok_recs]

    def _p90(vals: list[int]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return float(s[min(len(s) - 1, int(math.floor(0.90 * (len(s) - 1))))])

    summary: dict[str, Any] = {
        "n": n,
        "mean_score_pct": round(100.0 * sum(float(r.get("score", 0.0)) for r in ok_recs) / n, 2),
        "mean_prompt_tokens": round(sum(prompt_toks) / n, 1),
        "mean_completion_tokens": round(sum(comp_toks) / n, 1),
        "median_completion_tokens": round(float(statistics.median(comp_toks)), 1),
        "p90_completion_tokens": round(_p90(comp_toks), 1),
        "mean_total_tokens": round(sum(tot_toks) / n, 1),
        "max_total_tokens": max(tot_toks),
        "pct_crossed_4096": round(100.0 * sum(1 for r in ok_recs if r.get("crossed_4096")) / n, 2),
        "pct_crossed_8192": round(100.0 * sum(1 for r in ok_recs if r.get("crossed_8192")) / n, 2),
        "pct_sparse_active": round(100.0 * sum(1 for r in ok_recs if r.get("sparse_active")) / n, 2),
        "pct_truncated_in_reasoning": round(
            100.0 * sum(1 for r in ok_recs if r.get("truncated_in_reasoning")) / n, 2
        ),
        "mean_latency_ms": round(sum(lat_ms) / n, 1),
    }

    # Official IFEval 4-metric breakdown:
    if benchmark_id == "ifeval":
        ps = sum(1 for r in ok_recs if r.get("ifeval", {}).get("prompt_strict"))
        pl = sum(1 for r in ok_recs if r.get("ifeval", {}).get("prompt_loose"))
        is_hit = sum(int(r.get("ifeval", {}).get("inst_strict_hits", 0)) for r in ok_recs)
        il_hit = sum(int(r.get("ifeval", {}).get("inst_loose_hits", 0)) for r in ok_recs)
        i_tot = max(1, sum(int(r.get("ifeval", {}).get("inst_total", 0)) for r in ok_recs))
        summary["ifeval_metrics"] = {
            "prompt_strict_pct": round(100.0 * ps / n, 2),
            "instruction_strict_pct": round(100.0 * is_hit / i_tot, 2),
            "prompt_loose_pct": round(100.0 * pl / n, 2),
            "instruction_loose_pct": round(100.0 * il_hit / i_tot, 2),
            "total_instructions": i_tot,
        }

    # Trace-length stratification (`<=4096`, `4097-8192`, `>8192`):
    buckets = {
        "le_4096": [r for r in ok_recs if int(r.get("total_tokens", 0)) <= 4096],
        "4097_to_8192": [r for r in ok_recs if 4096 < int(r.get("total_tokens", 0)) <= 8192],
        "gt_8192": [r for r in ok_recs if int(r.get("total_tokens", 0)) > 8192],
    }
    summary["length_stratified"] = {
        bname: {
            "n": len(blist),
            "pct_of_items": round(100.0 * len(blist) / n, 2),
            "score_pct": round(
                100.0 * sum(float(r.get("score", 0.0)) for r in blist) / len(blist), 2
            )
            if blist
            else None,
        }
        for bname, blist in buckets.items()
    }

    # Subtask breakdown (critical for 13-task RULER, 30-subject MMMU, 5-task MathVista, 10-type OCRBench, 3-domain >8k MM):
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok_recs:
        by_sub[str(r.get("subtask", "default"))].append(r)
    if len(by_sub) > 1 or benchmark_id.startswith("ruler_"):
        summary["subtasks"] = {
            st: {
                "n": len(slist),
                "score_pct": round(
                    100.0 * sum(float(r.get("score", 0.0)) for r in slist) / len(slist), 2
                ),
            }
            for st, slist in sorted(by_sub.items())
        }

    return summary


def _build_cold_stream_prompt(
    target_tokens: int,
    toks_per_para: float,
    nonce: str,
) -> str:
    """Build a unique cold-prefill prompt with a token-0 nonce preventing APC prefix hits."""
    overhead = 120 if target_tokens <= 8192 else 220
    body_budget = max(512, target_tokens - overhead)
    n_paras = max(4, int(round(body_budget / toks_per_para)))
    seed = int(hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:8], 16)
    lines = [
        f"[Seg {i:04d}] {_ESSAY_PARAGRAPHS[(i + seed) % len(_ESSAY_PARAGRAPHS)]}"
        for i in range(n_paras)
    ]
    return (
        f"Session Nonce: {nonce}. Read the technical telemetry archive below carefully.\n\n"
        + "\n\n".join(lines)
        + "\n\nTask: Write a detailed technical summary of the recurring architectural themes in this archive."
    )


def _run_single_streaming_request(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    api_key: str | None = None,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """Execute one OpenAI ``stream=True`` chat request and measure exact SSE TTFT & decode TPOT."""
    body: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )

    t_send = time.perf_counter()
    t_first_tok: float | None = None
    t_end: float | None = None
    tok_timestamps: list[float] = []
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                t_end = time.perf_counter()
                break
            try:
                ev = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if txt:
                    now = time.perf_counter()
                    if t_first_tok is None:
                        t_first_tok = now
                    tok_timestamps.append(now)
                    t_end = now

    if t_end is None:
        t_end = time.perf_counter()
    if t_first_tok is None:
        t_first_tok = t_end

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", len(tok_timestamps)))
    ttft_s = max(1e-6, t_first_tok - t_send)
    decode_tokens = max(1, completion_tokens - 1)
    decode_s = max(1e-6, t_end - t_first_tok)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tokens": decode_tokens,
        "t_send": t_send,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "tok_timestamps": tok_timestamps,
        "ttft_s": ttft_s,
        "prefill_tok_per_s": prompt_tokens / ttft_s if prompt_tokens > 0 else 0.0,
        "decode_s": decode_s,
        "decode_tok_per_s": decode_tokens / decode_s,
        "tpot_ms": (decode_s * 1000.0) / decode_tokens,
    }


STREAMING_12PT_HORIZONS: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("2k", 2048, (1, 4, 8)),
    ("4k", 4096, (1, 4, 8)),
    ("8k", 8192, (1, 4, 8)),
    ("16k", 16384, (1, 4, 8)),
    ("32k", 32768, (1, 4, 8)),
    ("64k", 65536, (1, 4)),
    ("96k", 98304, (1, 4)),
    ("128k", 131072, (1, 2)),
    ("160k", 163840, (1,)),
    ("192k", 196608, (1,)),
    ("224k", 229376, (1,)),
    ("256k", 262144, (1,)),
)


def run_streaming_speed_sweep(
    *,
    config_id: str,
    base_url: str,
    model_id: str,
    api_key: str | None,
    paths: BenchPaths,
    decode_tokens: int = 128,
    horizons: tuple[tuple[str, int, tuple[int, ...]], ...] = STREAMING_12PT_HORIZONS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run cold-prefill SSE streaming TTFT & pure decode throughput sweep across 12 points (2k..256k)."""
    out_dir = paths.bench_cache_root / config_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = out_dir / "streaming_speed_sweep.json"
    existing: dict[str, Any] = {}
    if sweep_path.is_file() and not overwrite:
        try:
            existing = json.loads(sweep_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    sample_p = "\n\n".join(
        f"[Seg {i:04d}] {_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
        for i in range(10)
    )
    toks_per_para = max(
        35.0, count_tokens_via_server(base_url, model_id, sample_p, api_key) / 10.0
    )

    # Single short warmup call so JIT / FlashInfer BSR kernels are warm before timed sweeps:
    try:
        w_prompt = _build_cold_stream_prompt(9216, toks_per_para, f"warm-{config_id}-{int(time.time())}")
        _run_single_streaming_request(
            base_url, model_id, w_prompt, max_tokens=16, api_key=api_key, timeout=300.0
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [{config_id}] streaming warmup note: {exc}", flush=True)

    results: dict[str, Any] = dict(existing)
    for h_label, target_toks, conc_levels in horizons:
        h_map: dict[str, Any] = dict(results.get(h_label, {}))
        for conc in conc_levels:
            c_key = f"c{conc}"
            if c_key in h_map and h_map[c_key].get("ok") is True:
                print(
                    f"  [{config_id}] stream {h_label} {c_key}: cached "
                    f"(TTFT={h_map[c_key]['mean_ttft_s']:.2f}s, "
                    f"dec={h_map[c_key]['mean_per_stream_decode_tok_per_s']:.1f} tok/s, "
                    f"agg={h_map[c_key]['aggregate_decode_tok_per_s']:.1f} tok/s)",
                    flush=True,
                )
                continue

            repeats = 2 if (conc == 1 and target_toks <= 32768) else 1
            req_decode_toks = decode_tokens if conc == 1 else max(256, decode_tokens)
            req_timeout = 1800.0 if target_toks >= 131072 else 900.0
            trial_summaries: list[dict[str, Any]] = []
            try:
                for rep_i in range(repeats):
                    prompts = [
                        _build_cold_stream_prompt(
                            target_toks,
                            toks_per_para,
                            f"{config_id}-{h_label}-c{conc}-r{rep_i}-s{s_i}-{int(time.time()*1000)%100000}",
                        )
                        for s_i in range(conc)
                    ]
                    if conc == 1:
                        stats_list = [
                            _run_single_streaming_request(
                                base_url,
                                model_id,
                                prompts[0],
                                max_tokens=req_decode_toks,
                                api_key=api_key,
                                timeout=req_timeout,
                            )
                        ]
                    else:
                        barrier = threading.Barrier(conc)

                        def _worker(p_text: str) -> dict[str, Any]:
                            barrier.wait()
                            return _run_single_streaming_request(
                                base_url,
                                model_id,
                                p_text,
                                max_tokens=req_decode_toks,
                                api_key=api_key,
                                timeout=req_timeout,
                            )

                        with ThreadPoolExecutor(max_workers=conc) as pool:
                            futs = [pool.submit(_worker, p_txt) for p_txt in prompts]
                            stats_list = [f.result() for f in futs]

                    mean_pt = sum(s["prompt_tokens"] for s in stats_list) / conc
                    mean_ct = sum(s["completion_tokens"] for s in stats_list) / conc
                    mean_ttft = sum(s["ttft_s"] for s in stats_list) / conc
                    max_ttft = max(s["ttft_s"] for s in stats_list)
                    mean_pf_tps = sum(s["prefill_tok_per_s"] for s in stats_list) / conc

                    # Exact overlapping pure-decode window (strictly after ALL streams finish prefill!):
                    if conc == 1:
                        pure_per_stream = stats_list[0]["decode_tok_per_s"]
                        pure_agg = pure_per_stream
                        pure_tpot = stats_list[0]["tpot_ms"]
                    else:
                        t_win0 = max(s["t_first_tok"] for s in stats_list)
                        t_win1 = min(s["t_end"] for s in stats_list)
                        if t_win1 > t_win0 + 0.25:
                            toks_in_win = sum(
                                sum(1 for ts in s["tok_timestamps"] if t_win0 < ts <= t_win1)
                                for s in stats_list
                            )
                            win_s = max(1e-6, t_win1 - t_win0)
                            pure_agg = toks_in_win / win_s
                            pure_per_stream = pure_agg / conc
                            pure_tpot = 1000.0 / max(1e-6, pure_per_stream)
                        else:
                            agg_window_s = max(
                                1e-6,
                                max(s["t_end"] for s in stats_list)
                                - min(s["t_first_tok"] for s in stats_list),
                            )
                            pure_agg = sum(s["decode_tokens"] for s in stats_list) / agg_window_s
                            pure_per_stream = sum(s["decode_tok_per_s"] for s in stats_list) / conc
                            pure_tpot = sum(s["tpot_ms"] for s in stats_list) / conc

                    wall_s = max(s["t_end"] for s in stats_list) - min(s["t_send"] for s in stats_list)
                    trial_summaries.append(
                        {
                            "mean_prompt_tokens": mean_pt,
                            "mean_completion_tokens": mean_ct,
                            "mean_ttft_s": mean_ttft,
                            "max_ttft_s": max_ttft,
                            "mean_prefill_tok_per_s": mean_pf_tps,
                            "mean_per_stream_decode_tok_per_s": pure_per_stream,
                            "aggregate_decode_tok_per_s": pure_agg,
                            "mean_tpot_ms": pure_tpot,
                            "total_wall_s": wall_s,
                        }
                    )

                rec_out = {
                    "ok": True,
                    "horizon": h_label,
                    "concurrency": conc,
                    "repeats": repeats,
                    "mean_prompt_tokens": round(
                        sum(t["mean_prompt_tokens"] for t in trial_summaries) / repeats, 1
                    ),
                    "mean_completion_tokens": round(
                        sum(t["mean_completion_tokens"] for t in trial_summaries) / repeats, 1
                    ),
                    "mean_ttft_s": round(
                        sum(t["mean_ttft_s"] for t in trial_summaries) / repeats, 3
                    ),
                    "max_ttft_s": round(
                        sum(t["max_ttft_s"] for t in trial_summaries) / repeats, 3
                    ),
                    "mean_prefill_tok_per_s": round(
                        sum(t["mean_prefill_tok_per_s"] for t in trial_summaries) / repeats, 1
                    ),
                    "mean_per_stream_decode_tok_per_s": round(
                        sum(t["mean_per_stream_decode_tok_per_s"] for t in trial_summaries) / repeats, 2
                    ),
                    "aggregate_decode_tok_per_s": round(
                        sum(t["aggregate_decode_tok_per_s"] for t in trial_summaries) / repeats, 2
                    ),
                    "mean_tpot_ms": round(
                        sum(t["mean_tpot_ms"] for t in trial_summaries) / repeats, 2
                    ),
                    "total_wall_s": round(
                        sum(t["total_wall_s"] for t in trial_summaries) / repeats, 3
                    ),
                }
                h_map[c_key] = rec_out
                print(
                    f"  [{config_id}] stream {h_label} {c_key} (pt={rec_out['mean_prompt_tokens']:.0f}): "
                    f"TTFT={rec_out['mean_ttft_s']:.2f}s ({rec_out['mean_prefill_tok_per_s']:.0f} tok/s), "
                    f"decode={rec_out['mean_per_stream_decode_tok_per_s']:.2f} tok/s "
                    f"(TPOT={rec_out['mean_tpot_ms']:.1f} ms/tok, agg={rec_out['aggregate_decode_tok_per_s']:.2f} tok/s)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                h_map[c_key] = {
                    "ok": False,
                    "horizon": h_label,
                    "concurrency": conc,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  [{config_id}] stream {h_label} {c_key} ERROR: {exc}", flush=True)

            results[h_label] = h_map
            sweep_path.write_text(
                json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    return results


def aggregate_all_results(
    paths: BenchPaths,
    output_json: Path,
    telemetry_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate all completed per-item JSONL caches and streaming speed sweeps into sanitized JSON."""
    configs_out: dict[str, Any] = {}
    streaming_out: dict[str, Any] = {}
    telemetry_map: dict[str, Any] = {}
    if telemetry_path is not None and telemetry_path.is_file():
        telemetry_map = json.loads(telemetry_path.read_text(encoding="utf-8"))

    if paths.bench_cache_root.is_dir():
        for cfg_dir in sorted(paths.bench_cache_root.iterdir()):
            if not cfg_dir.is_dir() or cfg_dir.name == "datasets":
                continue
            cfg_id = cfg_dir.name
            benches: dict[str, Any] = {}
            for jf in sorted(cfg_dir.glob("*.jsonl")):
                bid = jf.stem
                recs = list(load_completed_jsonl(jf).values())
                if recs:
                    benches[bid] = _summarize_benchmark_records(bid, recs)
            sweep_f = cfg_dir / "streaming_speed_sweep.json"
            if sweep_f.is_file():
                try:
                    streaming_out[cfg_id] = json.loads(sweep_f.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            if benches or cfg_id in streaming_out:
                configs_out[cfg_id] = {
                    "benchmarks": benches,
                    "sparse_telemetry": telemetry_map.get(cfg_id, {}),
                }

    payload: dict[str, Any] = {
        "schema_version": "muse_head_to_head_v1",
        "model": "Muse-Glimmer-1.5-30B-NVFP4",
        "serving_engine": "vLLM V1 (LANGUAGE_MODEL_ONLY=0, Vision + Text)",
        "model_card_quantization_audit": {
            "official_nvfp4_vs_bf16_avg_accuracy_delta_pct": -1.3,
            "official_int4_vs_bf16_avg_accuracy_delta_pct": -2.0,
            "note": (
                "Official Meta Muse-Glimmer-1.5 model card discloses ~1.3% average accuracy loss "
                "from BF16 to QAD NVFP4 (vs ~2.0% for INT4). All head-to-head runs compare sparse "
                "attention strictly against Full Attention on the identical NVFP4 checkpoint."
            ),
        },
        "suite_plan2_multimodal": list(PLAN2_MULTIMODAL_BENCHMARKS),
        "suite_plan3_expansion_hooks": describe_plan3_hooks(paths),
        "configurations": configs_out,
        "streaming_speed_sweep": streaming_out,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable Plan-2 + Multimodal & Plan-3 head-to-head benchmark harness."
    )
    parser.add_argument("--base-url", default="http://localhost:8000", help="OpenAI vLLM server URL.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    parser.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    parser.add_argument(
        "--config-id",
        default="hnsar_8192",
        help="Configuration identifier (e.g., full_attn_nvfp4, hnsar_8192, hnsar_4096).",
    )
    parser.add_argument(
        "--effective-budget",
        type=int,
        default=8192,
        help="Active sparse token budget (0 for dense/full attention, 8192, 4096).",
    )
    parser.add_argument(
        "--suite",
        choices=("plan2_multimodal", "plan3_full"),
        default="plan2_multimodal",
        help="Preset benchmark suite.",
    )
    parser.add_argument(
        "--benchmarks",
        default=None,
        help="Optional comma-separated subset of benchmark IDs to execute.",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent requests (default: 8).")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-benchmark item cap for smoke tests.")
    parser.add_argument("--aggregate-only", action="store_true", help="Only aggregate cached JSONL into JSON.")
    parser.add_argument(
        "--streaming-speed-sweep",
        action="store_true",
        help="Run cold-prefill SSE stream=True 12-point 2k..256k TTFT & pure decode tok/s sweep.",
    )
    parser.add_argument(
        "--stream-overwrite",
        action="store_true",
        help="Overwrite any existing streaming_speed_sweep.json instead of resuming cached entries.",
    )
    parser.add_argument(
        "--stream-decode-tokens",
        type=int,
        default=128,
        help="Exact decode tokens generated per stream during --streaming-speed-sweep (default: 128).",
    )
    parser.add_argument("--telemetry-json", type=Path, default=None, help="Optional telemetry summary JSON.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output summary JSON.")
    args = parser.parse_args(argv)

    paths = BenchPaths()
    if args.aggregate_only:
        payload = aggregate_all_results(paths, args.output_json, telemetry_path=args.telemetry_json)
        print(f"Aggregated {len(payload['configurations'])} configs -> {args.output_json}")
        return 0

    model_id = args.model or discover_model_id(args.base_url, api_key=args.api_key)
    if args.streaming_speed_sweep:
        print(
            f"Starting 12-point 2k..256k streaming speed sweep: config={args.config_id} model={model_id}",
            flush=True,
        )
        run_streaming_speed_sweep(
            config_id=args.config_id,
            base_url=args.base_url,
            model_id=model_id,
            api_key=args.api_key,
            paths=paths,
            decode_tokens=args.stream_decode_tokens,
            overwrite=args.stream_overwrite,
        )
        print(f"Completed 12-point streaming speed sweep for config={args.config_id}", flush=True)
        return 0
    eff_budget = args.effective_budget if args.effective_budget > 0 else None
    if args.benchmarks:
        bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    elif args.suite == "plan3_full":
        bench_list = list(PLAN3_FULL_BENCHMARKS)
    else:
        bench_list = list(PLAN2_MULTIMODAL_BENCHMARKS)

    print(
        f"Starting head-to-head run: config={args.config_id} model={model_id} "
        f"effective_budget={eff_budget} benchmarks={bench_list}",
        flush=True,
    )
    for bid in bench_list:
        run_single_benchmark(
            bid,
            config_id=args.config_id,
            effective_budget=eff_budget,
            base_url=args.base_url,
            model_id=model_id,
            api_key=args.api_key,
            paths=paths,
            concurrency=args.concurrency,
            limit=args.limit,
        )

    aggregate_all_results(paths, args.output_json, telemetry_path=args.telemetry_json)
    print(f"Completed config={args.config_id} and updated {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
