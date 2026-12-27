"""Unified Native BF16 Multi-Budget RULER (16k-128k x 2k-32k) & Official Model Card Evaluator.

Supports two zero-reload native BF16 evaluation suites designed to execute inside headless
Jupyter `.ipynb` notebooks on a single >=75 GiB GPU (Colab G4 95 GiB or A100 80 GiB):

1. ``ruler-sweep`` (Stage A & Stage B):
   - Loads native BF16 ``Muse-Glimmer-1.5-30B`` ONCE and toggles ``Full Attention``,
     ``Phase-1 H-NSAR``, ``Phase-2A (QK-Only / QKV/O)``, and ``Phase-2B`` candidates in-place
     across context lengths ``16k / 32k / 64k / 128k`` and ``top-k`` budgets
     ``2048, 4096, 8192 (PRIMARY ANCHOR), 16384, 32768`` (< seq_len).
   - Uses the exact deterministic 13-subtask RULER generator & ``string_match_all`` scorer
     (``niah_single_1/2/3``, ``niah_multikey_1/2/3``, ``niah_multivalue``, ``niah_multiquery``,
     ``vt``, ``cwe``, ``fwe``, ``qa_1``, ``qa_2``) with incremental per-item JSONL checkpointing.

2. ``modelcard-eval`` (Stage C):
   - Loads FULL MULTIMODAL ``MuseGlimmerForConditionalGeneration`` (with the ``1.8B ViT-G/14``
     Perception Encoder vision tower intact — NEVER ``--language-model-only``!) and attaches
     toggleable 13-layer Global-NoPE LoRA + ``H-NSAR`` exclusively onto the 13 Global NoPE layers
     ``[3, 7, ..., 51]``, leaving all 39 SWA-2048 layers and the vision tower 100% untouched.
   - Evaluates ``Full Attention`` vs ``Winning Joint Sparse (@ 8,192 & @ 16,384)`` head-to-head
     alongside Published Official ``Muse Glimmer 1.5`` Model Card benchmarks:
     * Long-Context: ``MLCR (AA)`` (``ArtificialAnalysis/AA-LCR`` v1.1, Model Card = ``23.3``)
     * Multimodal: ``MMMU Pro`` (``MMMU/MMMU_Pro``, ``standard (10 options)`` + ``vision``, ``80.0``),
       ``ScreenSpot-Pro (Original)`` (``likaixin/ScreenSpot-Pro``, no Python tool, ``72.6``),
       ``Chartography (Original)`` (``surgeai/Chartography-v1.1``, no Python tool, ``29.8``).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any, Mapping, Sequence
import zipfile

from ..runtime.env import (
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

from safetensors import safe_open
import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache

from ..attention.hnsar_attention import (
    HNSARConfig,
    HNSARGlobalAttention,
    PrefillBackend,
)
from ..replay.train_stage12_hnsar import load_hnsar_router_checkpoint
from ..runtime.bf16_lora_model import (
    DEFAULT_LORA_TARGET_PROJECTIONS,
    GlobalNoPELoRAConfig,
    GlobalNoPELoRAManager,
    MuseGlimmerBF16LoRACausalLM,
    resolve_global_nope_layer_indices,
)
from ..runtime.nvfp4_model import load_tokenizer

# Official Published Muse Glimmer 1.5 (BF16, xhigh) Model Card Scores:
PUBLISHED_MODEL_CARD_SCORES: dict[str, dict[str, Any]] = {
    "mlcr_aa": {
        "display_name": "MLCR (AA)",
        "dataset": "ArtificialAnalysis/AA-LCR",
        "published_bf16_score": 23.3,
        "unit": "%",
    },
    "mmmu_pro": {
        "display_name": "MMMU Pro",
        "dataset": "MMMU/MMMU_Pro",
        "published_bf16_score": 80.0,
        "unit": "%",
    },
    "screenspot_pro": {
        "display_name": "Screenspot pro (Original)",
        "dataset": "likaixin/ScreenSpot-Pro",
        "published_bf16_score": 72.6,
        "unit": "%",
    },
    "chartography": {
        "display_name": "Chartography (Original)",
        "dataset": "surgeai/Chartography-v1.1",
        "published_bf16_score": 29.8,
        "unit": "%",
    },
}

# Canonical 13 RULER task types (matching scripts/run_head_to_head_benchmarks.py):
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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    out = assert_not_inside_readonly_models(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)


def _load_completed_jsonl(jsonl_path: Path) -> dict[str, dict[str, Any]]:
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


def _append_jsonl_record(jsonl_path: Path, rec: Mapping[str, Any]) -> None:
    out = assert_not_inside_readonly_models(jsonl_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


# ==============================================================================
# 1. Muse-Glimmer-1.5 Channel Parser (`to=self` vs `to=user`) & Answer Extractors
# ==============================================================================

_SPECIAL_USER_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=user<\|message\|>", re.DOTALL
)
_SPECIAL_SELF_RE = re.compile(
    r"(?:<\|start\|>assistant\s+)?to=self<\|message\|>", re.DOTALL
)
_STRIPPED_USER_RE = re.compile(
    r"(?:assistant\s+to=user|^\s*to=user|\bto=user(?=\s|$|[A-Z0-9\"'\(\[\{\\<\*\#\-]))"
)
_STRIPPED_SELF_RE = re.compile(r"^\s*(?:assistant\s+)?to=self")


def _clean_special_tokens(text: str) -> str:
    for tok in ("<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "<|end_of_text|>"):
        text = text.replace(tok, "")
    return text.strip()


def parse_muse_glimmer_raw_text(raw_text: str, finish_reason: str = "stop") -> dict[str, Any]:
    """Separate private ``to=self`` reasoning from user-facing ``to=user`` final content."""
    raw_str = "" if raw_text is None else str(raw_text)
    user_matches = list(_SPECIAL_USER_RE.finditer(raw_str))
    if user_matches:
        last_m = user_matches[-1]
        reasoning_part = _clean_special_tokens(
            _SPECIAL_SELF_RE.sub("", raw_str[: last_m.start()])
        )
        final_part = _clean_special_tokens(raw_str[last_m.end() :])
        return {
            "reasoning_text": reasoning_part,
            "final_text": final_part,
            "truncated_in_reasoning": False,
            "finish_reason": finish_reason,
        }

    stripped_users = list(_STRIPPED_USER_RE.finditer(raw_str))
    if stripped_users:
        last_m = stripped_users[-1]
        before = _STRIPPED_SELF_RE.sub("", raw_str[: last_m.start()])
        return {
            "reasoning_text": _clean_special_tokens(before),
            "final_text": _clean_special_tokens(raw_str[last_m.end() :]),
            "truncated_in_reasoning": False,
            "finish_reason": finish_reason,
        }

    if _SPECIAL_SELF_RE.search(raw_str) or _STRIPPED_SELF_RE.match(raw_str):
        cleaned = _clean_special_tokens(
            _STRIPPED_SELF_RE.sub("", _SPECIAL_SELF_RE.sub("", raw_str))
        )
        return {
            "reasoning_text": cleaned,
            "final_text": "",
            "truncated_in_reasoning": True,
            "finish_reason": finish_reason,
        }

    return {
        "reasoning_text": "",
        "final_text": _clean_special_tokens(raw_str),
        "truncated_in_reasoning": False,
        "finish_reason": finish_reason,
    }


def extract_mcq_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str:
    """Extract final MCQ option letter (supports 4-option A-D and 10-option A-J)."""
    if not text:
        return ""
    cls_pat = f"[{re.escape(valid_letters)}]"
    patterns = (
        rf"\\boxed\{{\s*\(?({cls_pat})\)?\s*\}}",
        rf"(?:final\s+answer|the\s+answer|correct\s+answer|answer|option)\s*(?:is|:)\s*(?:\*\*|\()?({cls_pat})(?:\*\*|\))?\b",
        rf"\*\*({cls_pat})\*\*\s*$",
        rf"(?:^|\n)\s*\(?({cls_pat})\)?[\.\)]?\s*$",
    )
    for pat in patterns:
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()
    tail = text[-160:]
    m_all = list(re.finditer(rf"\b({cls_pat})\b", tail))
    if m_all:
        return m_all[-1].group(1).upper()
    return ""


def parse_screenspot_click_point(
    text: str,
    img_width: int,
    img_height: int,
) -> tuple[float, float] | None:
    """Parse predicted GUI click coordinates from model output into pixel ``(x, y)``.

    Supports normalized ``[0, 1000]`` (default prompt), normalized ``[0, 1]``, raw pixel
    ``[x, y]``, ``(x, y)``, JSON ``{"x": ..., "y": ...}``, and bounding boxes ``[x1, y1, x2, y2]``
    (taking box center).
    """
    if not text:
        return None
    w = float(max(1, img_width))
    h = float(max(1, img_height))

    def _scale_pair(x_raw: float, y_raw: float) -> tuple[float, float]:
        if 0.0 <= x_raw <= 1.0 and 0.0 <= y_raw <= 1.0:
            return x_raw * w, y_raw * h
        if 0.0 <= x_raw <= 1000.0 and 0.0 <= y_raw <= 1000.0:
            return (x_raw / 1000.0) * w, (y_raw / 1000.0) * h
        return x_raw, y_raw

    # 1. Explicit JSON object {"x": ..., "y": ...}
    json_m = list(
        re.finditer(
            r'\{\s*"?x"?\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"?y"?\s*:\s*(-?\d+(?:\.\d+)?)\s*\}',
            text,
            flags=re.IGNORECASE,
        )
    )
    if json_m:
        return _scale_pair(float(json_m[-1].group(1)), float(json_m[-1].group(2)))

    # 2. Explicit 2-element [x, y] or (x, y) (including inside \boxed{[x, y]} or click(x, y))
    pair_m = list(
        re.finditer(
            r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
            text,
        )
    )
    if pair_m:
        return _scale_pair(float(pair_m[-1].group(1)), float(pair_m[-1].group(2)))

    # 3. 4-element bounding box [x1, y1, x2, y2] -> center point
    box_m = list(
        re.finditer(
            r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
            text,
        )
    )
    if box_m:
        x1, y1, x2, y2 = (float(box_m[-1].group(i)) for i in (1, 2, 3, 4))
        return _scale_pair(0.5 * (x1 + x2), 0.5 * (y1 + y2))

    # 4. x=..., y=... pattern
    xy_m = list(
        re.finditer(
            r"\bx\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*[,\s]+\by\s*[:=]\s*(-?\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
    )
    if xy_m:
        return _scale_pair(float(xy_m[-1].group(1)), float(xy_m[-1].group(2)))

    return None


def score_screenspot_bbox(
    pred_xy: tuple[float, float] | None,
    bbox: Sequence[float],
) -> bool:
    """Return True iff predicted pixel click point falls inside ground-truth ``[x1, y1, x2, y2]``."""
    if pred_xy is None or len(bbox) != 4:
        return False
    px, py = float(pred_xy[0]), float(pred_xy[1])
    x1, y1, x2, y2 = (float(v) for v in bbox)
    lo_x, hi_x = min(x1, x2), max(x1, x2)
    lo_y, hi_y = min(y1, y2), max(y1, y2)
    return (lo_x <= px <= hi_x) and (lo_y <= py <= hi_y)


def score_numeric_range_answer(
    text: str,
    low: float,
    high: float,
) -> tuple[bool, float | None]:
    """Extract committed numeric value from ``text`` and check if ``low <= val <= high``."""
    if not text:
        return False, None
    # Prefer \boxed{...} or final stated number:
    boxed = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    target_str = boxed[-1].group(1) if boxed else text
    nums = re.findall(r"-?\d+(?:\.\d+)?", target_str.replace(",", ""))
    if not nums and boxed:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not nums:
        return False, None
    val = float(nums[-1])
    return (float(low) <= val <= float(high)), val


# ==============================================================================
# 2. Deterministic 13-Subtask RULER Builder (Exact Parity With Head-to-Head Suite)
# ==============================================================================


def _rand_uuid(rng: random.Random) -> str:
    hex_chars = "0123456789abcdef"
    return "-".join("".join(rng.choice(hex_chars) for _ in range(n)) for n in (8, 4, 4, 4, 12))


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
    samples_per_task: int = 10,
) -> dict[str, Any]:
    """Deterministically generate one canonical RULER item at exact target token horizon."""
    seed_src = f"ruler:{target_tokens}:{task}:{sample_idx}"
    seed = int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    denom = float(max(1, samples_per_task - 1)) if samples_per_task > 1 else 1.0
    depth = 0.08 + 0.80 * (sample_idx / denom) if samples_per_task > 1 else 0.48
    body_budget = max(2048, int(target_tokens) - 380)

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
                d_pos = max(
                    1,
                    min(
                        len(paras) - 1,
                        int(round(((depth + 0.23 * (d_i + 1)) % 0.92) * len(paras))),
                    ),
                )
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
        }

    if task in ("niah_multikey_2", "niah_multikey_3"):
        is_uuid = task == "niah_multikey_3"
        per_line = toks_per_uuid_kv_line if is_uuid else toks_per_kv_line
        n_lines = max(50, int(round(body_budget / per_line)))
        lines: list[str] = []
        target_idx = max(1, min(n_lines - 2, int(round(depth * n_lines))))
        target_key, target_val = "", ""
        for i in range(n_lines):
            if is_uuid:
                k, v = _rand_uuid(rng), _rand_uuid(rng)
                lines.append(f"One of the special magic UUIDs for {k} is: {v}.")
            else:
                k = f"{rng.choice(_RULER_ADJECTIVES)}-{rng.choice(_RULER_NOUNS)}-{i:04d}"
                v = str(rng.randint(1000000, 9999999))
                lines.append(f"One of the special magic numbers for {k} is: {v}.")
            if i == target_idx:
                target_key, target_val = k, v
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
        }

    if task == "niah_multivalue":
        n_paras = max(20, int(round(body_budget / toks_per_essay_para)))
        paras = [
            f"[Section {i:04d}] {_ESSAY_PARAGRAPHS[(i + sample_idx) % len(_ESSAY_PARAGRAPHS)]}"
            for i in range(n_paras)
        ]
        target_key = _rand_key(rng, set())
        gold_vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
        for val, d in zip(gold_vals, (0.12, 0.34, 0.61, 0.84)):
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
        for d in (0.10, 0.36, 0.63, 0.86):
            k = _rand_key(rng, used_keys)
            v = str(rng.randint(1000000, 9999999))
            q_keys.append(k)
            gold_vals.append(v)
            pos = max(1, min(len(paras) - 1, int(round(d * len(paras)))))
            paras.insert(pos, f"One of the special magic numbers for {k} is: {v}.")
        prompt = (
            "Some special magic numbers are hidden within the following text. Make sure to memorize them.\n\n"
            + "\n\n".join(paras)
            + f"\n\nQuestion: What are the special magic numbers for each of the following four keys: {', '.join(q_keys)}? "
            "List all four 7-digit numbers clearly."
        )
        return {
            "id": f"ruler_{target_tokens}_{task}_{sample_idx:02d}",
            "subtask": task,
            "prompt": prompt,
            "gold": gold_vals,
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
        dist_stmts: list[tuple[float, str]] = []
        for c_i in range(2):
            d_num = str(rng.randint(10000, 99999))
            while d_num == target_num:
                d_num = str(rng.randint(10000, 99999))
            d_chain = [_rand_var(rng, used_vars) for _ in range(3)]
            dist_stmts.append((0.15 + 0.12 * c_i, f"VAR {d_chain[0]} = {d_num}"))
            dist_stmts.append((0.45 + 0.12 * c_i, f"VAR {d_chain[1]} = {d_chain[0]}"))
            dist_stmts.append((0.72 + 0.08 * c_i, f"VAR {d_chain[2]} = {d_chain[1]}"))
        placements = [(0.08 + 0.18 * j, stmts[j]) for j in range(len(stmts))] + dist_stmts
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
        }

    if task == "cwe":
        n_total_words = max(1200, int(round(body_budget / toks_per_cwe_word)))
        vocab = [f"{a}{n}" for a in _RULER_ADJECTIVES for n in _RULER_NOUNS]
        rng.shuffle(vocab)
        common_words = vocab[:10]
        uncommon_pool = vocab[10:]
        bag: list[str] = []
        for w in common_words:
            bag.extend([w] * 30)
        rem_slots = max(100, n_total_words - len(bag))
        n_uncommon = max(30, rem_slots // 3)
        for idx_u in range(n_uncommon):
            w = uncommon_pool[idx_u] if idx_u < len(uncommon_pool) else f"rare{idx_u:04d}"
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
        }

    if task == "fwe":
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
        }

    # qa_1 & qa_2
    n_docs = max(30, int(round(body_budget / toks_per_qa_doc)))
    docs: list[str] = []
    for i in range(n_docs):
        person = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}-{i:03d}"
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
        }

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
    }


def build_ruler_items_with_tokenizer(
    tokenizer: Any,
    target_tokens: int,
    samples_per_task: int,
) -> list[dict[str, Any]]:
    """Build deterministic 13-subtask RULER items calibrated with local ``tokenizer.encode``."""

    def _tok_len(txt: str) -> int:
        return len(tokenizer.encode(txt, add_special_tokens=False))

    sample_essay = "\n\n".join(
        f"[Archive Log {i:04d}] {_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
        for i in range(10)
    )
    toks_essay = max(35.0, _tok_len(sample_essay) / 10.0)

    grass_p = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        * 5
    ).strip()
    toks_grass = max(50.0, _tok_len("\n\n".join(grass_p for _ in range(10))) / 10.0)

    cal_rng = random.Random(202664 + int(target_tokens))
    sample_kv = "\n".join(
        f"One of the special magic numbers for "
        f"{cal_rng.choice(_RULER_ADJECTIVES)}-{cal_rng.choice(_RULER_NOUNS)}-{i * 100:04d} "
        f"is: {cal_rng.randint(1000000, 9999999)}."
        for i in range(40)
    )
    toks_kv = max(12.0, _tok_len(sample_kv) / 40.0)

    sample_uuid_kv = "\n".join(
        f"One of the special magic UUIDs for {_rand_uuid(cal_rng)} is: {_rand_uuid(cal_rng)}."
        for _ in range(40)
    )
    toks_uuid_kv = max(25.0, _tok_len(sample_uuid_kv) / 40.0)

    est_cwe_n = max(1200, int(round(target_tokens / 5.5)))
    vocab_cal = [f"{a}{n}" for a in _RULER_ADJECTIVES for n in _RULER_NOUNS]
    cal_rng.shuffle(vocab_cal)
    adj_noun_frac = min(1.0, (300.0 + (len(vocab_cal) - 10) * 3.0) / float(est_cwe_n))
    max_rare_idx = 1270 + max(1, (est_cwe_n - 4110) // 3)
    cwe_parts = []
    for k in range(200):
        pos_num = 1 + int(round((k + 0.5) * est_cwe_n / 200.0))
        w = (
            vocab_cal[k % len(vocab_cal)]
            if cal_rng.random() < adj_noun_frac
            else f"rare{cal_rng.randint(1270, max_rare_idx):04d}"
        )
        cwe_parts.append(f"{pos_num}. {w}")
    toks_cwe = max(2.5, _tok_len(" ".join(cwe_parts)) / 200.0)

    alpha_l = "abcdefghjkmnpqrstuvwxyz"
    sample_fwe = " ".join(
        "".join(cal_rng.choice(alpha_l) for _ in range(6)) for _ in range(200)
    )
    toks_fwe = max(1.5, _tok_len(sample_fwe) / 200.0)

    sample_qa = "\n\n".join(
        f"Document {i * 50 + 1}:\n"
        f"Dr. {cal_rng.choice(_QA_FIRST_NAMES)} {cal_rng.choice(_QA_LAST_NAMES)}-{i * 50:03d} "
        f"founded Project {cal_rng.choice(_RULER_ADJECTIVES).title()}-{i * 50:03d} in "
        f"{cal_rng.choice(_QA_CITIES)} during {cal_rng.randint(1965, 2024)}, "
        f"specializing in {cal_rng.choice(_QA_FIELDS)}. "
        f"{_ESSAY_PARAGRAPHS[i % len(_ESSAY_PARAGRAPHS)]}"
        for i in range(20)
    )
    toks_qa = max(55.0, _tok_len(sample_qa) / 20.0)

    items: list[dict[str, Any]] = []
    for task in RULER_TASKS:
        for s_idx in range(int(samples_per_task)):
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
                    samples_per_task=int(samples_per_task),
                )
            )
    return items


def score_ruler_item(final_text: str, gold_list: Sequence[str]) -> float:
    """Official RULER ``string_match_all`` recall fraction over gold reference strings."""
    if not gold_list:
        return 0.0
    pred_l = final_text.lower()
    hits = sum(1 for g in gold_list if str(g).lower() in pred_l)
    return float(hits) / float(len(gold_list))


# ==============================================================================
# 3. Multimodal + Sparse + LoRA Controller (Supports Text-Only AND Full ViT-G/14)
# ==============================================================================


def _read_lora_config_from_safetensors(lora_path: Path) -> GlobalNoPELoRAConfig:
    return GlobalNoPELoRAConfig.from_safetensors(lora_path)


def _read_router_fine16_threshold(hnsar_path: Path, default: int = 8192) -> int:
    try:
        with safe_open(str(hnsar_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        if "fine16_budget_threshold" in meta:
            return int(meta["fine16_budget_threshold"])
    except Exception:  # noqa: BLE001
        pass
    return int(default)


def _read_router_page_continuity_alpha(hnsar_path: Path, default: float = 0.0) -> float:
    try:
        with safe_open(str(hnsar_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        if "page_continuity_alpha" in meta:
            return float(meta["page_continuity_alpha"])
    except Exception:  # noqa: BLE001
        pass
    return float(default)


class MultimodalSparseLoRAWrapper:
    """Attaches toggleable 13-layer Global-NoPE LoRA + H-NSAR onto ``MuseGlimmerForConditionalGeneration``."""

    def __init__(
        self,
        cond_model: nn.Module,
        processor: Any,
        *,
        device: torch.device,
        prefill_backend: PrefillBackend = "flashinfer_bsr",
    ) -> None:
        self.cond_model = cond_model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.device = device
        self.prefill_backend = prefill_backend
        self.text_model = cond_model.model.language_model
        self.text_config = self.text_model.config
        self.global_nope_layers = resolve_global_nope_layer_indices(self.text_config)
        self._dense_global_attentions: dict[int, nn.Module] = {
            idx: self.text_model.layers[idx].self_attn
            for idx in self.global_nope_layers
        }
        self._sparse_global_attentions: dict[int, HNSARGlobalAttention] = {}
        self.lora_manager: GlobalNoPELoRAManager | None = None
        self.hnsar_cores: nn.ModuleDict | None = None
        self._active_lora_path: str | None = None
        self._active_hnsar_path: str | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path = DEFAULT_BF16_MODEL_PATH,
        *,
        device: str | torch.device = "cuda",
        attn_implementation: str = "sdpa",
        prefill_backend: PrefillBackend | None = None,
    ) -> "MultimodalSparseLoRAWrapper":
        from transformers import AutoProcessor
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerForConditionalGeneration,
        )

        dev = torch.device(device)
        processor = AutoProcessor.from_pretrained(str(model_path))
        cond_model = MuseGlimmerForConditionalGeneration.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            low_cpu_mem_usage=True,
        )
        cond_model.to(dev)
        cond_model.eval()
        for p in cond_model.parameters():
            p.requires_grad_(False)
        backend: PrefillBackend = (
            ("flashinfer_bsr" if dev.type == "cuda" else "reference")
            if prefill_backend is None
            else prefill_backend
        )
        return cls(cond_model=cond_model, processor=processor, device=dev, prefill_backend=backend)

    def load_checkpoint(
        self,
        *,
        hnsar_path: str | Path | None = None,
        lora_path: str | Path | None = None,
        fine16_budget_threshold: int | None = None,
        page_continuity_alpha: float | None = None,
    ) -> None:
        """Load/swap 13-layer H-NSAR routers and optional Global-NoPE LoRA without reloading base model."""
        # Always switch back to dense pointers before mutating LoRA wrappers:
        self.set_mode(sparse_enabled=False, lora_enabled=False)

        if lora_path is not None:
            lp = Path(lora_path)
            if str(lp) != self._active_lora_path:
                if self.lora_manager is not None:
                    self.lora_manager.remove()
                    self.lora_manager = None
                l_cfg = _read_lora_config_from_safetensors(lp)
                self.lora_manager = GlobalNoPELoRAManager.inject(
                    text_model=self.text_model,
                    config=l_cfg,
                    layer_indices=self.global_nope_layers,
                    lora_enabled=False,
                )
                self.lora_manager.load_safetensors(lp)
                self._active_lora_path = str(lp)
        elif self.lora_manager is not None:
            self.lora_manager.set_enabled(False)

        if hnsar_path is not None:
            hp = Path(hnsar_path)
            f16_th = (
                int(fine16_budget_threshold)
                if fine16_budget_threshold is not None
                else _read_router_fine16_threshold(hp, default=8192)
            )
            pca = (
                float(page_continuity_alpha)
                if page_continuity_alpha is not None
                else _read_router_page_continuity_alpha(hp, default=0.0)
            )
            cache_key = f"{hp}::f16={f16_th}::pca={pca:.4f}"
            if cache_key != self._active_hnsar_path:
                self.release_caches()
                cores, _ = load_hnsar_router_checkpoint(
                    hp,
                    config_overrides={
                        "budget_cap": 8192,
                        "fusion_mode": "online_lse",
                        "prefill_backend": self.prefill_backend,
                        "fine16_budget_threshold": f16_th,
                        "page_continuity_alpha": pca,
                    },
                    device=self.device,
                )
                cores.eval()
                first_core = next(iter(cores.values()))
                self.hnsar_cores = cores
                self._sparse_global_attentions = {}
                for l_idx in self.global_nope_layers:
                    self._sparse_global_attentions[l_idx] = HNSARGlobalAttention(
                        base_attn=self._dense_global_attentions[l_idx],
                        layer_idx=l_idx,
                        config=first_core.config,
                        core=cores[str(l_idx)],
                        freeze_base_attn=False,
                    )
                self._active_hnsar_path = cache_key

    def set_mode(
        self,
        *,
        sparse_enabled: bool,
        lora_enabled: bool,
        budget_cap: int | None = None,
        fine16_budget_threshold: int | None = None,
    ) -> None:
        if self.lora_manager is not None:
            self.lora_manager.set_enabled(bool(lora_enabled))
        for l_idx in self.global_nope_layers:
            if sparse_enabled:
                mod = self._sparse_global_attentions[l_idx]
                if budget_cap is not None:
                    mod.config.budget_cap = int(budget_cap)
                    mod.hnsar.config.budget_cap = int(budget_cap)
                if fine16_budget_threshold is not None:
                    mod.config.fine16_budget_threshold = int(fine16_budget_threshold)
                    mod.hnsar.config.fine16_budget_threshold = int(fine16_budget_threshold)
                self.text_model.layers[l_idx].self_attn = mod
            else:
                self.text_model.layers[l_idx].self_attn = self._dense_global_attentions[l_idx]

    def release_caches(self) -> None:
        for mod in self._sparse_global_attentions.values():
            mod.release_dynamic_cache_session()
            mod.hnsar.release_workspaces()

    def _stop_token_ids(self) -> set[int]:
        stops: set[int] = set()
        eos = getattr(self.text_config, "eos_token_id", None)
        if isinstance(eos, int):
            stops.add(eos)
        elif isinstance(eos, (list, tuple)):
            stops.update(int(x) for x in eos)
        for tok_s in ("<|eot|>", "<|end_of_text|>"):
            try:
                tid = self.tokenizer.convert_tokens_to_ids(tok_s)
                if isinstance(tid, int) and tid >= 0:
                    stops.add(tid)
            except Exception:  # noqa: BLE001
                pass
        return stops

    @torch.no_grad()
    def prefill_shared_prefix(
        self,
        prefix_ids: Sequence[int],
        *,
        prefill_chunk_size: int = 4096,
    ) -> tuple[DynamicCache, dict[int, tuple[torch.Tensor, torch.Tensor, int]]]:
        """Prefill a shared multi-document prefix once and snapshot SWA layer states on CPU."""
        ids = torch.tensor([[int(t) for t in prefix_ids]], dtype=torch.long, device=self.device)
        plen = int(ids.shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        for c0 in range(0, plen, int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen)
            _ = self.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        swa_snapshot: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        global_set = set(self.global_nope_layers)
        for li, layer_cache in enumerate(cache.layers):
            if li not in global_set and layer_cache.keys is not None and layer_cache.values is not None:
                cum = int(getattr(layer_cache, "cumulative_length", plen))
                swa_snapshot[li] = (
                    layer_cache.keys.detach().cpu().clone(),
                    layer_cache.values.detach().cpu().clone(),
                    cum,
                )
        return cache, swa_snapshot

    @torch.no_grad()
    def restore_shared_prefix(
        self,
        cache: DynamicCache,
        swa_snapshot: Mapping[int, tuple[torch.Tensor, torch.Tensor, int]],
        prefix_len: int,
    ) -> None:
        """Exact bit-for-bit rollback of DynamicCache + HNSARKVSession to ``prefix_len``."""
        plen = int(prefix_len)
        global_set = set(self.global_nope_layers)
        for li, layer_cache in enumerate(cache.layers):
            if li in global_set:
                if layer_cache.keys is not None and layer_cache.keys.shape[-2] > plen:
                    layer_cache.keys = layer_cache.keys[:, :, :plen, :].contiguous()
                if layer_cache.values is not None and layer_cache.values.shape[-2] > plen:
                    layer_cache.values = layer_cache.values[:, :, :plen, :].contiguous()
                if hasattr(layer_cache, "cumulative_length"):
                    layer_cache.cumulative_length = plen
            elif li in swa_snapshot:
                k_cpu, v_cpu, cum = swa_snapshot[li]
                layer_cache.keys = k_cpu.to(device=self.device, non_blocking=True).clone()
                layer_cache.values = v_cpu.to(device=self.device, non_blocking=True).clone()
                if hasattr(layer_cache, "cumulative_length"):
                    layer_cache.cumulative_length = int(cum)
        # Note: HNSARGlobalAttention._sync_dynamic_cache_to_session automatically calls
        # `session.truncate_to(q_offset, k_prefix, v_prefix)` on next suffix chunk!

    @torch.no_grad()
    def generate_from_shared_prefix(
        self,
        cache: DynamicCache,
        swa_snapshot: Mapping[int, tuple[torch.Tensor, torch.Tensor, int]],
        prefix_len: int,
        suffix_ids: Sequence[int],
        *,
        max_new_tokens: int = 1024,
        prefill_chunk_size: int = 4096,
    ) -> tuple[str, int, float]:
        """Restore shared prefix cache, prefill question suffix, and greedy-decode."""
        t0 = time.monotonic()
        self.restore_shared_prefix(cache, swa_snapshot, prefix_len)
        s_ids = torch.tensor([[int(t) for t in suffix_ids]], dtype=torch.long, device=self.device)
        slen = int(s_ids.shape[1])
        stop_ids = self._stop_token_ids()
        for c0 in range(0, max(0, slen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), slen - 1)
            _ = self.text_model(
                input_ids=s_ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        cur = s_ids[:, slen - 1 : slen]
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            out = self.cond_model(
                input_ids=cur,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt in stop_ids:
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)

    @torch.no_grad()
    def generate_text_from_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 512,
        prefill_chunk_size: int = 4096,
    ) -> tuple[str, int, float]:
        """Chunked prefill + greedy DynamicCache decode returning ``(raw_text, gen_tokens, latency_ms)``."""
        t0 = time.monotonic()
        ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=self.device)
        plen = int(ids.shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        stop_ids = self._stop_token_ids()
        try:
            for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
                c1 = min(c0 + int(prefill_chunk_size), plen - 1)
                _ = self.text_model(
                    input_ids=ids[:, c0:c1],
                    past_key_values=cache,
                    use_cache=True,
                )
            cur = ids[:, plen - 1 : plen]
            gen_ids: list[int] = []
            for _ in range(int(max_new_tokens)):
                out = self.cond_model(
                    input_ids=cur,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
                gen_ids.append(nxt)
                if nxt in stop_ids:
                    break
                cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
        finally:
            del cache
            self.release_caches()

    @torch.no_grad()
    def generate_multimodal(
        self,
        messages: list[dict[str, Any]],
        images: list[Any],
        *,
        reasoning_effort: str = "medium",
        max_new_tokens: int = 2048,
    ) -> tuple[str, int, int, float]:
        """Run full ViT-G/14 multimodal prefill + greedy DynamicCache decode.

        Returns ``(raw_text, prompt_tokens, gen_tokens, latency_ms)``.
        """
        t0 = time.monotonic()
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            current_date="2026-12-23",
        )
        inputs = self.processor(
            text=[prompt_text],
            images=images if images else None,
            return_tensors="pt",
        )
        inputs = {
            k: (
                v.to(
                    device=self.device,
                    dtype=torch.bfloat16 if torch.is_floating_point(v) else v.dtype,
                )
                if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in inputs.items()
        }
        plen = int(inputs["input_ids"].shape[1])
        cache = DynamicCache(config=self.text_config)
        self.release_caches()
        stop_ids = self._stop_token_ids()
        try:
            out = self.cond_model(
                **inputs,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids = [nxt]
            if nxt not in stop_ids:
                cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                for _ in range(int(max_new_tokens) - 1):
                    out = self.cond_model(
                        input_ids=cur,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
                    gen_ids.append(nxt)
                    if nxt in stop_ids:
                        break
                    cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            return raw_text, plen, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
        finally:
            del cache
            self.release_caches()


def _format_chat_prompt_ids(
    tokenizer: Any,
    user_prompt: str,
    *,
    reasoning_effort: str = "low",
    direct_to_user: bool = False,
) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        current_date="2026-12-23",
    )
    if direct_to_user:
        rendered = rendered + " to=user<|message|>"
    return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]


def _stop_ids_for_tokenizer(tokenizer: Any, config: Any) -> set[int]:
    stops: set[int] = set()
    eos = getattr(config, "eos_token_id", None)
    if isinstance(eos, int):
        stops.add(eos)
    elif isinstance(eos, (list, tuple)):
        stops.update(int(x) for x in eos)
    for tok_s in ("<|eot|>", "<|end_of_text|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
        except Exception:  # noqa: BLE001
            pass
    return stops


@torch.no_grad()
def _generate_text_bf16_lm(
    model: MuseGlimmerBF16LoRACausalLM,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    prefill_chunk_size: int = 4096,
) -> tuple[str, int, float]:
    """Chunked prefill + greedy DynamicCache decode on ``MuseGlimmerBF16LoRACausalLM``."""
    t0 = time.monotonic()
    dev = model.device
    ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=dev)
    plen = int(ids.shape[1])
    cache = DynamicCache(config=model.config)
    model.release_hnsar_caches()
    stop_ids = _stop_ids_for_tokenizer(tokenizer, model.config)
    try:
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        cur = ids[:, plen - 1 : plen]
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            out = model.forward(
                input_ids=cur,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert out.logits is not None
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt in stop_ids:
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return raw_text, len(gen_ids), round((time.monotonic() - t0) * 1000.0, 1)
    finally:
        del cache
        model.release_hnsar_caches()


# ==============================================================================
# 4. Stage A & Stage B: Multi-Size RULER (16k-128k x 2k-32k) Sweep Runner
# ==============================================================================


def run_ruler_sweep(
    *,
    model_path: str | Path,
    output_dir: str | Path,
    baseline_hnsar_path: str | Path,
    model_specs: Sequence[tuple[str, str | None]],
    seq_lens: Sequence[int] = (16384, 32768, 65536, 131072),
    budgets: Sequence[int] = (2048, 4096, 8192, 16384, 32768),
    anchor_budget: int = 8192,
    high_sample_budgets: Sequence[int] | None = None,
    anchor_samples_per_task: int = 3,
    elasticity_samples_per_task: int = 2,
    prompt_mode: str = "hybrid_fast",
    fine16_budget_threshold: int | None = None,
    page_continuity_alpha: float | None = None,
    attn_implementation: str = "sdpa",
    prefill_backend: PrefillBackend | None = None,
    prefill_chunk_size: int = 4096,
) -> dict[str, Any]:
    """Execute zero-reload multi-size RULER sweep across models, lengths, and top-k budgets."""
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_dir = out_root / "ruler_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "ruler_sweep_summary.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved_backend: PrefillBackend = (
        ("flashinfer_bsr" if dev.type == "cuda" else "reference")
        if prefill_backend is None
        else prefill_backend
    )
    tokenizer = load_tokenizer(model_path)
    model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
        checkpoint_dir=model_path,
        device=dev,
        attn_implementation=attn_implementation,
    )

    # Pre-build deterministic RULER items per seq_len (max needed samples_per_task):
    max_spt = max(int(anchor_samples_per_task), int(elasticity_samples_per_task))
    items_by_len: dict[int, list[dict[str, Any]]] = {}
    for sl in seq_lens:
        items_by_len[int(sl)] = build_ruler_items_with_tokenizer(
            tokenizer=tokenizer,
            target_tokens=int(sl),
            samples_per_task=max_spt,
        )

    def _subset_items(sl: int, spt: int) -> list[dict[str, Any]]:
        full_list = items_by_len[int(sl)]
        if spt >= max_spt:
            return full_list
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in full_list:
            by_t[it["subtask"]].append(it)
        out: list[dict[str, Any]] = []
        for t in RULER_TASKS:
            out.extend(by_t[t][:spt])
        return out

    # Load any existing summary to merge incrementally:
    if summary_path.is_file():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary_data = {
            "schema_version": "1.0",
            "prompt_mode": prompt_mode,
            "anchor_budget": int(anchor_budget),
            "anchor_samples_per_task": int(anchor_samples_per_task),
            "elasticity_samples_per_task": int(elasticity_samples_per_task),
            "seq_lens": [int(x) for x in seq_lens],
            "budgets": [int(x) for x in budgets],
            "results": {},
        }

    def _summarize_cell(records: list[dict[str, Any]]) -> dict[str, Any]:
        ok_r = [r for r in records if r.get("ok") is True]
        n = len(ok_r)
        if n == 0:
            return {"n": 0, "overall_pct": 0.0}
        by_sub: dict[str, list[float]] = defaultdict(list)
        for r in ok_r:
            by_sub[str(r["subtask"])].append(float(r["score"]))
        sub_pcts = {
            t: round(100.0 * sum(vs) / len(vs), 2) for t, vs in sorted(by_sub.items())
        }
        overall = round(100.0 * sum(float(r["score"]) for r in ok_r) / n, 2)
        niah_tasks = [t for t in sub_pcts if t.startswith("niah_")]
        niah_avg = round(sum(sub_pcts[t] for t in niah_tasks) / max(1, len(niah_tasks)), 2)
        return {
            "n": n,
            "overall_pct": overall,
            "niah_avg_pct": niah_avg,
            "mean_prompt_tokens": round(sum(int(r["prompt_tokens"]) for r in ok_r) / n, 1),
            "mean_gen_tokens": round(sum(int(r["gen_tokens"]) for r in ok_r) / n, 1),
            "mean_latency_ms": round(sum(float(r["latency_ms"]) for r in ok_r) / n, 1),
            "subtasks_pct": sub_pcts,
        }

    for model_tag, ckpt_dir in model_specs:
        is_full = model_tag == "full_attention"
        is_phase1 = model_tag == "phase1_hnsar"

        if is_full:
            if model.lora_manager is not None:
                model.lora_manager.set_enabled(False)
            model.set_teacher_mode()
            active_fine16 = None
            active_pca = 0.0
        elif is_phase1:
            if model.lora_manager is not None:
                model.lora_manager.set_enabled(False)
            hp = Path(baseline_hnsar_path)
            active_fine16 = (
                int(fine16_budget_threshold)
                if fine16_budget_threshold is not None
                else _read_router_fine16_threshold(hp, default=8192)
            )
            active_pca = (
                float(page_continuity_alpha)
                if page_continuity_alpha is not None
                else _read_router_page_continuity_alpha(hp, default=0.0)
            )
            model.install_hnsar(
                hnsar_config=HNSARConfig(
                    budget_cap=8192,
                    fusion_mode="online_lse",
                    prefill_backend=resolved_backend,
                    fine16_budget_threshold=active_fine16,
                    page_continuity_alpha=active_pca,
                ),
                checkpoint_path=hp,
                activate=False,
            )
        else:
            assert ckpt_dir is not None, f"Missing checkpoint dir for model {model_tag}"
            c_root = Path(ckpt_dir)
            v_lora = c_root / "global_nope_lora_bf16.safetensors"
            v_hnsar = c_root / "hnsar_joint_routers_bf16.safetensors"
            l_cfg = _read_lora_config_from_safetensors(v_lora)
            model.inject_global_nope_lora(l_cfg, enabled=False)
            assert model.lora_manager is not None
            model.lora_manager.load_safetensors(v_lora)
            active_fine16 = (
                int(fine16_budget_threshold)
                if fine16_budget_threshold is not None
                else _read_router_fine16_threshold(v_hnsar, default=8192)
            )
            active_pca = (
                float(page_continuity_alpha)
                if page_continuity_alpha is not None
                else _read_router_page_continuity_alpha(v_hnsar, default=0.0)
            )
            model.install_hnsar(
                hnsar_config=HNSARConfig(
                    budget_cap=8192,
                    fusion_mode="online_lse",
                    prefill_backend=resolved_backend,
                    fine16_budget_threshold=active_fine16,
                    page_continuity_alpha=active_pca,
                ),
                checkpoint_path=v_hnsar,
                activate=False,
            )

        summary_data["results"].setdefault(model_tag, {})

        for sl in seq_lens:
            sl_i = int(sl)
            sl_key = f"{sl_i // 1024}k"
            summary_data["results"][model_tag].setdefault(sl_key, {})

            if is_full:
                budget_list: list[int | None] = [None]
            else:
                budget_list = [int(b) for b in budgets if int(b) < sl_i]

            high_b_set = (
                {int(b) for b in high_sample_budgets}
                if high_sample_budgets is not None
                else {int(anchor_budget)}
            )
            for b_cap in budget_list:
                b_key = "full" if b_cap is None else str(int(b_cap))
                spt = (
                    int(anchor_samples_per_task)
                    if (b_cap is None or int(b_cap) in high_b_set)
                    else int(elasticity_samples_per_task)
                )
                cell_items = _subset_items(sl_i, spt)
                existing_cell = summary_data["results"].get(model_tag, {}).get(sl_key, {}).get(b_key)
                if (
                    isinstance(existing_cell, Mapping)
                    and int(existing_cell.get("n", 0)) >= len(cell_items)
                ):
                    print(
                        f"[RULER CACHED] {model_tag} | ctx={sl_key} | budget={b_key} "
                        f"-> overall={existing_cell.get('overall_pct', 0.0):.2f}% (n={existing_cell.get('n')})",
                        flush=True,
                    )
                    continue
                jsonl_path = jsonl_dir / f"{model_tag}_L{sl_key}_B{b_key}.jsonl"
                completed = _load_completed_jsonl(jsonl_path)

                print(
                    f"[RULER] {model_tag} | ctx={sl_key} | budget={b_key} | "
                    f"items={len(cell_items)} (cached={len(completed)}) | "
                    f"fine16_th={active_fine16} | pca={active_pca:.2f}",
                    flush=True,
                )

                pending = [it for it in cell_items if it["id"] not in completed]
                if pending:
                    if is_full:
                        model.set_teacher_mode()
                    else:
                        model.set_student_mode(
                            gradient_checkpointing=False,
                            lora_enabled=(not is_phase1),
                            sparse_enabled=True,
                            budget_cap=int(b_cap),
                            prefill_backend=resolved_backend,
                        )

                    for idx_p, it in enumerate(pending, start=1):
                        subtask = str(it["subtask"])
                        use_direct = (
                            prompt_mode == "direct_user"
                            or (
                                prompt_mode == "hybrid_fast"
                                and subtask not in ("vt", "cwe", "fwe")
                            )
                        )
                        p_ids = _format_chat_prompt_ids(
                            tokenizer,
                            it["prompt"],
                            reasoning_effort="low",
                            direct_to_user=use_direct,
                        )
                        max_toks = 96 if use_direct else 384
                        raw_txt, n_gen, lat_ms = _generate_text_bf16_lm(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_ids=p_ids,
                            max_new_tokens=max_toks,
                            prefill_chunk_size=int(prefill_chunk_size),
                        )
                        parsed = (
                            {"final_text": _clean_special_tokens(raw_txt), "reasoning_text": ""}
                            if use_direct
                            else parse_muse_glimmer_raw_text(raw_txt)
                        )
                        final_txt = parsed["final_text"] or parsed["reasoning_text"]
                        sc = score_ruler_item(final_txt, it["gold"])
                        rec = {
                            "item_id": it["id"],
                            "model": model_tag,
                            "seq_len": sl_i,
                            "budget": b_key,
                            "subtask": subtask,
                            "ok": True,
                            "score": sc,
                            "gold": it["gold"],
                            "final_preview": final_txt[:180],
                            "prompt_tokens": len(p_ids),
                            "gen_tokens": n_gen,
                            "latency_ms": lat_ms,
                        }
                        _append_jsonl_record(jsonl_path, rec)
                        completed[it["id"]] = rec
                        if idx_p % max(1, min(13, len(pending))) == 0 or idx_p == len(pending):
                            cur_sc = 100.0 * sum(
                                float(completed[x["id"]]["score"])
                                for x in cell_items
                                if x["id"] in completed
                            ) / max(1, sum(1 for x in cell_items if x["id"] in completed))
                            print(
                                f"  [{model_tag} {sl_key} B={b_key}] {len(completed)}/{len(cell_items)} "
                                f"running_score={cur_sc:.2f}% last_lat={lat_ms / 1000.0:.1f}s",
                                flush=True,
                            )

                cell_recs = [completed[x["id"]] for x in cell_items if x["id"] in completed]
                cell_sum = _summarize_cell(cell_recs)
                summary_data["results"][model_tag][sl_key][b_key] = cell_sum
                _atomic_write_json(summary_path, summary_data)
                print(
                    f"[RULER DONE] {model_tag} | {sl_key} | B={b_key} -> "
                    f"overall={cell_sum['overall_pct']:.2f}% (niah={cell_sum.get('niah_avg_pct', 0):.2f}%)",
                    flush=True,
                )

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return summary_data


# ==============================================================================
# 5. Stage C: Official Model Card Long-Context (MLCR/AA-LCR) & Multimodal Suite
# ==============================================================================

_AA_LCR_JUDGE_SYSTEM = """\
Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:
- Numbers should still match when they are the same value written differently (percentages, decimals, scales, units, notation).
- Where the question asks for a particular format (percentage, rounding, unit, ordering), the CANDIDATE ANSWER must meet it.
- Grade the value the CANDIDATE ANSWER finally commits to.
Reply strictly with JSON: {"verdict": "CORRECT"} or {"verdict": "INCORRECT"}."""


def _deterministic_lcr_match(pred: str, gold: str) -> bool:
    """Fast exact/numeric fallback match before/alongside official LLM equality judge."""
    p = re.sub(r"\s+", " ", pred.strip()).lower()
    g = re.sub(r"\s+", " ", gold.strip()).lower()
    if not p or not g:
        return False
    if g in p:
        return True
    # Numeric exact match when gold is a single number/percentage:
    g_nums = re.findall(r"-?\d+(?:\.\d+)?", g.replace(",", ""))
    if len(g_nums) == 1 and len(g) <= 24:
        g_val = float(g_nums[0])
        p_nums = re.findall(r"-?\d+(?:\.\d+)?", p.replace(",", ""))
        for pn in p_nums[-3:]:
            pv = float(pn)
            if abs(pv - g_val) <= max(1e-3, 1e-3 * abs(g_val)):
                return True
            if "%" in g and abs(pv * 100.0 - g_val) <= max(0.05, 1e-3 * abs(g_val)):
                return True
    return False


def _load_aa_lcr_items(max_docsets: int | None = None) -> list[dict[str, Any]]:
    """Load real multi-document ArtificialAnalysis/AA-LCR v1.1 items (`71k-115k` tokens)."""
    from huggingface_hub import hf_hub_download

    csv_path = hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
    zip_path = hf_hub_download(
        "ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset"
    )
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))

    # Group by document_set_id preserving category diversity:
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ds[r["document_set_id"]].append(r)

    # Stratified round-robin selection of document sets across all 7 categories:
    ds_by_cat: dict[str, list[str]] = defaultdict(list)
    for ds_id, ds_rows in sorted(by_ds.items()):
        ds_by_cat[ds_rows[0]["document_category"]].append(ds_id)

    selected_ds: list[str] = []
    cats = sorted(ds_by_cat.keys())
    cap = len(by_ds) if (max_docsets is None or max_docsets <= 0) else int(max_docsets)
    idx = 0
    while len(selected_ds) < min(cap, len(by_ds)):
        progressed = False
        for c in cats:
            if idx < len(ds_by_cat[c]) and len(selected_ds) < cap:
                selected_ds.append(ds_by_cat[c][idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    # Read extracted document texts from zip archive:
    doc_texts: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        by_basename = {Path(n).name: n for n in all_names if not n.endswith("/")}
        for ds_id in selected_ds:
            ds_rows = by_ds[ds_id]
            fnames = [fn.strip() for fn in ds_rows[0]["data_source_filenames"].split(";") if fn.strip()]
            parts: list[str] = []
            for d_i, fn in enumerate(fnames, start=1):
                zname = by_basename.get(fn)
                if zname is None:
                    # Try matching suffix path inside zip:
                    matches = [n for n in all_names if n.endswith("/" + fn) or n == fn]
                    zname = matches[0] if matches else None
                if zname is not None:
                    txt = zf.read(zname).decode("utf-8", errors="replace")
                    parts.append(f"BEGIN DOCUMENT {d_i}: {fn}\n{txt}\nEND DOCUMENT {d_i}")
            doc_texts[ds_id] = "\n\n".join(parts)

    items: list[dict[str, Any]] = []
    for ds_id in selected_ds:
        doc_blob = doc_texts.get(ds_id, "")
        for r in by_ds[ds_id]:
            items.append(
                {
                    "item_id": f"aalcr_{r['question_id']}",
                    "document_set_id": ds_id,
                    "category": r["document_category"],
                    "question": r["question"].strip(),
                    "official_answer": r["answer"].strip(),
                    "reported_tokens": int(r["input_tokens"]),
                    "doc_blob": doc_blob,
                }
            )
    return items


def _load_mmmu_pro_items(per_subject: int = 2) -> list[dict[str, Any]]:
    """Load stratified MMMU Pro items across BOTH `standard (10 options)` and `vision` splits."""
    from datasets import load_dataset
    from PIL import Image

    all_items: list[dict[str, Any]] = []
    for split_cfg, split_tag in (("standard (10 options)", "standard_10"), ("vision", "vision")):
        ds = load_dataset("MMMU/MMMU_Pro", split_cfg, split="test")
        by_sub: dict[str, list[int]] = defaultdict(list)
        for i in range(len(ds)):
            sub = str(ds[i].get("subject", "Unknown"))
            by_sub[sub].append(i)
        for sub in sorted(by_sub.keys()):
            idxs = by_sub[sub]
            n = len(idxs)
            k = min(int(per_subject), n) if per_subject > 0 else n
            if k < n:
                step = n / float(k)
                chosen = []
                seen: set[int] = set()
                for j in range(k):
                    ix = min(n - 1, int(round(j * step)))
                    while ix in seen and ix + 1 < n:
                        ix += 1
                    seen.add(ix)
                    chosen.append(idxs[ix])
            else:
                chosen = idxs

            for row_i in chosen:
                row = ds[row_i]
                raw_opts = row.get("options", "[]")
                if isinstance(raw_opts, str):
                    try:
                        opts = ast.literal_eval(raw_opts)
                    except Exception:  # noqa: BLE001
                        opts = []
                else:
                    opts = list(raw_opts or [])
                imgs: list[Any] = []
                if split_tag == "vision":
                    im = row.get("image")
                    if im is not None:
                        imgs.append(im.convert("RGB") if isinstance(im, Image.Image) else im)
                else:
                    for k_im in range(1, 8):
                        im = row.get(f"image_{k_im}")
                        if im is not None:
                            imgs.append(im.convert("RGB") if isinstance(im, Image.Image) else im)
                all_items.append(
                    {
                        "item_id": f"mmmupro_{split_tag}_{row['id']}",
                        "split": split_tag,
                        "subject": sub,
                        "question": str(row.get("question", "")).strip(),
                        "options": [str(o) for o in opts],
                        "answer": str(row.get("answer", "")).strip().upper(),
                        "images": imgs,
                    }
                )
    return all_items


def _load_screenspot_pro_items(per_group_ui: int = 6) -> list[dict[str, Any]]:
    """Load stratified high-resolution ScreenSpot-Pro items across all 6 domains & icon/text."""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    api = HfApi()
    ann_files = sorted(
        s.rfilename
        for s in (api.repo_info("likaixin/ScreenSpot-Pro", repo_type="dataset").siblings or [])
        if s.rfilename.startswith("annotations/") and s.rfilename.endswith(".json")
    )
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for af in ann_files:
        fp = hf_hub_download("likaixin/ScreenSpot-Pro", af, repo_type="dataset")
        entries = json.loads(Path(fp).read_text(encoding="utf-8"))
        for e in entries:
            grp = str(e.get("group", "Other"))
            utype = str(e.get("ui_type", "text"))
            by_bucket[(grp, utype)].append(e)

    selected: list[dict[str, Any]] = []
    for (grp, utype) in sorted(by_bucket.keys()):
        pool = by_bucket[(grp, utype)]
        n = len(pool)
        k = min(int(per_group_ui), n) if per_group_ui > 0 else n
        step = n / float(max(1, k))
        for j in range(k):
            e = pool[min(n - 1, int(round(j * step)))]
            img_rel = f"images/{e['img_filename']}"
            img_fp = hf_hub_download("likaixin/ScreenSpot-Pro", img_rel, repo_type="dataset")
            im = Image.open(img_fp).convert("RGB")
            selected.append(
                {
                    "item_id": f"sspro_{e['id']}",
                    "group": grp,
                    "ui_type": utype,
                    "application": str(e.get("application", "")),
                    "instruction": str(e["instruction"]).strip(),
                    "bbox": [float(v) for v in e["bbox"]],
                    "img_size": [int(im.width), int(im.height)],
                    "image": im,
                }
            )
    return selected


def _load_chartography_public_items() -> list[dict[str, Any]]:
    """Load all 2 official public tasks from ``surgeai/Chartography-v1.1`` with judge tolerances."""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    api = HfApi()
    files = [
        s.rfilename
        for s in (api.repo_info("surgeai/Chartography-v1.1", repo_type="dataset").siblings or [])
    ]
    specs = [
        {
            "task_id": "healthcare_20b800b0",
            "domain": "Healthcare",
            "ref_answer": "100.5 cm",
            "tol_low": 100.0,
            "tol_high": 101.0,
        },
        {
            "task_id": "stem_civil_environmental_engineering_379cb4d1",
            "domain": "STEM_Civil_Environmental",
            "ref_answer": "30 feet",
            "tol_low": 29.0,
            "tol_high": 31.0,
        },
    ]
    items: list[dict[str, Any]] = []
    for sp in specs:
        tid = sp["task_id"]
        prompt_rel = f"tasks/{tid}/tests/task_prompt.txt"
        png_rels = [
            f for f in files if f.startswith(f"tasks/{tid}/environment/initial_workspace/") and f.endswith(".png")
        ]
        prompt_fp = hf_hub_download("surgeai/Chartography-v1.1", prompt_rel, repo_type="dataset")
        png_fp = hf_hub_download("surgeai/Chartography-v1.1", png_rels[0], repo_type="dataset")
        im = Image.open(png_fp).convert("RGB")
        items.append(
            {
                "item_id": f"chartography_{tid}",
                "domain": sp["domain"],
                "prompt": Path(prompt_fp).read_text(encoding="utf-8").strip(),
                "ref_answer": sp["ref_answer"],
                "tol_low": sp["tol_low"],
                "tol_high": sp["tol_high"],
                "image": im,
            }
        )
    return items


def run_modelcard_eval(
    *,
    model_path: str | Path,
    winning_ckpt_dir: str | Path,
    output_dir: str | Path,
    benchmarks: Sequence[str] = ("mlcr_aa", "mmmu_pro", "screenspot_pro", "chartography"),
    sparse_budgets: Sequence[int] = (8192, 16384),
    fine16_budget_threshold: int | None = None,
    page_continuity_alpha: float | None = None,
    mlcr_max_docsets: int = 12,
    mmmu_per_subject: int = 2,
    screenspot_per_group_ui: int = 5,
    attn_implementation: str = "sdpa",
    prefill_backend: PrefillBackend | None = None,
) -> dict[str, Any]:
    """Run full multimodal Official Model Card head-to-head: Full BF16 vs Winning Sparse (@ 8k & @ 16k)."""
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_dir = out_root / "modelcard_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "modelcard_benchmarks_summary.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = MultimodalSparseLoRAWrapper.from_pretrained(
        model_path=model_path,
        device=dev,
        attn_implementation=attn_implementation,
        prefill_backend=prefill_backend,
    )
    w_root = Path(winning_ckpt_dir)
    w_lora = w_root / "global_nope_lora_bf16.safetensors"
    w_hnsar = w_root / "hnsar_joint_routers_bf16.safetensors"
    wrapper.load_checkpoint(
        hnsar_path=w_hnsar,
        lora_path=w_lora if w_lora.is_file() else None,
        fine16_budget_threshold=fine16_budget_threshold,
        page_continuity_alpha=page_continuity_alpha,
    )

    modes: list[tuple[str, bool, bool, int | None]] = [
        ("full_attention_bf16", False, False, None),
    ]
    for b in sparse_budgets:
        modes.append((f"winning_sparse_b{int(b)}", True, w_lora.is_file(), int(b)))

    if summary_path.is_file():
        summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "schema_version": "1.0",
            "winning_checkpoint_dir": str(w_root.name),
            "multimodal_vision_tower_loaded": True,
            "published_official_model_card": PUBLISHED_MODEL_CARD_SCORES,
            "benchmarks": {},
        }

    # --- 1. MLCR (AA) / ArtificialAnalysis/AA-LCR v1.1 ---
    if "mlcr_aa" in benchmarks:
        lcr_items = _load_aa_lcr_items(max_docsets=mlcr_max_docsets)
        print(f"[ModelCard][MLCR (AA)] Loaded {len(lcr_items)} multi-doc questions", flush=True)
        bench_out: dict[str, Any] = {
            "dataset": "ArtificialAnalysis/AA-LCR (v1.1)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mlcr_aa"]["published_bf16_score"],
            "n_items": len(lcr_items),
            "modes": {},
        }
        # First generate candidate answers under each mode:
        cand_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
        for mode_tag, sp_on, lora_on, b_cap in modes:
            jpath = jsonl_dir / f"mlcr_aa_{mode_tag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in lcr_items if it["item_id"] not in done]
            if pending:
                wrapper.set_mode(
                    sparse_enabled=sp_on,
                    lora_enabled=lora_on,
                    budget_cap=b_cap,
                    fine16_budget_threshold=fine16_budget_threshold,
                )
                # Group pending items by document_set_id so each ~95k-token document set is prefilled ONCE!
                pending_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for it in pending:
                    pending_by_ds[it["document_set_id"]].append(it)
                for ds_id, ds_qs in pending_by_ds.items():
                    doc_header = (
                        "Read all of the following documents carefully and answer the question at the end "
                        "based strictly on the provided documents. Be concise and commit to one final answer.\n\n"
                        f"{ds_qs[0]['doc_blob']}\n\n"
                    )
                    sentinel = "<<<MUSE_MLCR_QUESTION_SPLIT>>>"
                    tmpl_full = wrapper.tokenizer.apply_chat_template(
                        [{"role": "user", "content": doc_header + sentinel}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="medium",
                        current_date="2026-12-23",
                    )
                    prefix_str, suffix_tail_str = tmpl_full.split(sentinel, 1)
                    prefix_ids = [
                        int(t) for t in wrapper.tokenizer.encode(prefix_str, add_special_tokens=False)
                    ]
                    t_pf0 = time.monotonic()
                    shared_cache, swa_snap = wrapper.prefill_shared_prefix(
                        prefix_ids, prefill_chunk_size=4096
                    )
                    pf_ms = round((time.monotonic() - t_pf0) * 1000.0, 1)
                    print(
                        f"  [MLCR {mode_tag}] Prefilled shared docset={ds_id} "
                        f"({len(prefix_ids):,} tok in {pf_ms / 1000.0:.1f}s, {len(ds_qs)} questions)",
                        flush=True,
                    )
                    try:
                        for it in ds_qs:
                            q_str = (
                                f"Question: {it['question']}\n\n"
                                "Provide your final answer clearly."
                            ) + suffix_tail_str
                            suf_ids = [
                                int(t) for t in wrapper.tokenizer.encode(q_str, add_special_tokens=False)
                            ]
                            raw_txt, n_gen, q_ms = wrapper.generate_from_shared_prefix(
                                shared_cache,
                                swa_snap,
                                len(prefix_ids),
                                suf_ids,
                                max_new_tokens=1024,
                                prefill_chunk_size=4096,
                            )
                            parsed = parse_muse_glimmer_raw_text(raw_txt)
                            final_txt = parsed["final_text"] or parsed["reasoning_text"]
                            tot_p = len(prefix_ids) + len(suf_ids)
                            rec = {
                                "item_id": it["item_id"],
                                "category": it["category"],
                                "document_set_id": it["document_set_id"],
                                "question": it["question"],
                                "official_answer": it["official_answer"],
                                "candidate_answer": final_txt,
                                "prompt_tokens": tot_p,
                                "gen_tokens": n_gen,
                                "latency_ms": round(q_ms + pf_ms / max(1, len(ds_qs)), 1),
                                "sparse_active": (b_cap is not None and (tot_p + n_gen) > int(b_cap)),
                                "ok": True,
                            }
                            _append_jsonl_record(jpath, rec)
                            done[it["item_id"]] = rec
                            print(
                                f"  [MLCR {mode_tag}] {len(done)}/{len(lcr_items)} "
                                f"prompt_tok={tot_p:,} gen={n_gen} q_lat={q_ms / 1000.0:.1f}s",
                                flush=True,
                            )
                    finally:
                        del shared_cache, swa_snap
                        wrapper.release_caches()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
            cand_by_mode[mode_tag] = done

        # Grade ALL modes identically with frozen Dense BF16 Teacher using exact official AA-LCR v1.1 judge prompt:
        wrapper.set_mode(sparse_enabled=False, lora_enabled=False)
        for mode_tag, _sp, _lo, b_cap in modes:
            judge_path = jsonl_dir / f"mlcr_aa_{mode_tag}_judged.jsonl"
            judged = _load_completed_jsonl(judge_path)
            cands = cand_by_mode[mode_tag]
            for it in lcr_items:
                iid = it["item_id"]
                if iid in judged or iid not in cands:
                    continue
                c_rec = cands[iid]
                det_hit = _deterministic_lcr_match(c_rec["candidate_answer"], it["official_answer"])
                if det_hit:
                    verdict_ok = True
                    judge_raw = "deterministic_exact_match"
                else:
                    j_user = (
                        "Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.\n"
                        "For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.\n\n"
                        f"The question, for reference only: START QUESTION {it['question']}\nEND QUESTION\n\n"
                        f"The OFFICIAL ANSWER: {it['official_answer']}\nEND OFFICIAL ANSWER\n\n"
                        f"BEGIN CANDIDATE ANSWER TO ASSESS\n{c_rec['candidate_answer'][:1500]}\nEND CANDIDATE ANSWER TO ASSESS\n\n"
                        'Reply as JSON, with a verdict of CORRECT or INCORRECT: {"verdict": "CORRECT"} or {"verdict": "INCORRECT"}.'
                    )
                    j_msgs = [
                        {"role": "system", "content": _AA_LCR_JUDGE_SYSTEM},
                        {"role": "user", "content": j_user},
                    ]
                    j_rendered = wrapper.tokenizer.apply_chat_template(
                        j_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort="low",
                        current_date="2026-12-23",
                    ) + " to=user<|message|>"
                    j_ids = [int(t) for t in wrapper.tokenizer.encode(j_rendered, add_special_tokens=False)]
                    j_raw, _, _ = wrapper.generate_text_from_ids(j_ids, max_new_tokens=64, prefill_chunk_size=4096)
                    judge_raw = _clean_special_tokens(j_raw)
                    verdict_ok = bool(
                        re.search(r'"verdict"\s*:\s*"CORRECT"', judge_raw, flags=re.IGNORECASE)
                        or (
                            "CORRECT" in judge_raw.upper()
                            and "INCORRECT" not in judge_raw.upper()
                        )
                    )
                j_rec = {
                    **c_rec,
                    "score": 1.0 if verdict_ok else 0.0,
                    "judge_raw": judge_raw[:180],
                }
                _append_jsonl_record(judge_path, j_rec)
                judged[iid] = j_rec

            recs = [judged[it["item_id"]] for it in lcr_items if it["item_id"] in judged]
            n_ok = len(recs)
            by_cat: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_cat[r["category"]].append(float(r["score"]))
            bench_out["modes"][mode_tag] = {
                "n": n_ok,
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, n_ok), 2),
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, n_ok), 1),
                "pct_sparse_active": round(
                    100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, n_ok), 2
                ),
                "by_category_pct": {
                    c: round(100.0 * sum(vs) / len(vs), 2) for c, vs in sorted(by_cat.items())
                },
            }
            print(f"[ModelCard DONE][MLCR][{mode_tag}] {bench_out['modes'][mode_tag]}", flush=True)
        summary["benchmarks"]["mlcr_aa"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 2. MMMU Pro (`standard (10 options)` + `vision`) ---
    if "mmmu_pro" in benchmarks:
        mmmu_items = _load_mmmu_pro_items(per_subject=mmmu_per_subject)
        print(f"[ModelCard][MMMU Pro] Loaded {len(mmmu_items)} multimodal items", flush=True)
        bench_out = {
            "dataset": "MMMU/MMMU_Pro (standard 10-opt + vision)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["mmmu_pro"]["published_bf16_score"],
            "n_items": len(mmmu_items),
            "modes": {},
        }
        for mode_tag, sp_on, lora_on, b_cap in modes:
            jpath = jsonl_dir / f"mmmu_pro_{mode_tag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in mmmu_items if it["item_id"] not in done]
            if pending:
                wrapper.set_mode(
                    sparse_enabled=sp_on,
                    lora_enabled=lora_on,
                    budget_cap=b_cap,
                    fine16_budget_threshold=fine16_budget_threshold,
                )
                for idx_i, it in enumerate(pending, start=1):
                    parts: list[dict[str, Any]] = []
                    for _ in it["images"]:
                        parts.append({"type": "image"})
                    opts = it["options"]
                    letters = [chr(ord("A") + j) for j in range(len(opts))]
                    if it["split"] == "vision":
                        q_txt = (
                            "Read the question and options shown in the image carefully and solve it. "
                            "Conclude with ONLY the chosen option letter (A through J) inside \\boxed{X}."
                        )
                        valid_l = "ABCDEFGHIJ"
                    else:
                        opt_block = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
                        q_txt = (
                            f"{it['question']}\n\nOptions:\n{opt_block}\n\n"
                            f"Answer based on the image(s) above. Conclude with ONLY the chosen option letter inside \\boxed{{X}}."
                        )
                        valid_l = "".join(letters) or "ABCDEFGHIJ"
                    parts.append({"type": "text", "text": q_txt})
                    msgs = [{"role": "user", "content": parts}]
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        msgs, it["images"], reasoning_effort="medium", max_new_tokens=1536
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    pred = extract_mcq_letter(final_txt, valid_letters=valid_l)
                    ok_ans = pred == it["answer"]
                    rec = {
                        "item_id": it["item_id"],
                        "split": it["split"],
                        "subject": it["subject"],
                        "gold": it["answer"],
                        "pred": pred,
                        "score": 1.0 if ok_ans else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
                    if idx_i % 15 == 0 or idx_i == len(pending):
                        cur_acc = 100.0 * sum(r["score"] for r in done.values()) / max(1, len(done))
                        print(
                            f"  [MMMU Pro {mode_tag}] {len(done)}/{len(mmmu_items)} acc={cur_acc:.2f}%",
                            flush=True,
                        )

            recs = [done[it["item_id"]] for it in mmmu_items if it["item_id"] in done]
            by_sp: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_sp[r["split"]].append(float(r["score"]))
            sp_pcts = {s: round(100.0 * sum(vs) / len(vs), 2) for s, vs in sorted(by_sp.items())}
            overall = round(sum(sp_pcts.values()) / max(1, len(sp_pcts)), 2)
            bench_out["modes"][mode_tag] = {
                "n": len(recs),
                "score_pct": overall,
                "by_split_pct": sp_pcts,
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1),
                "pct_sparse_active": round(
                    100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2
                ),
            }
            print(f"[ModelCard DONE][MMMU Pro][{mode_tag}] {bench_out['modes'][mode_tag]}", flush=True)
        summary["benchmarks"]["mmmu_pro"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 3. ScreenSpot-Pro (Original, No Python Tool) ---
    if "screenspot_pro" in benchmarks:
        ss_items = _load_screenspot_pro_items(per_group_ui=screenspot_per_group_ui)
        print(f"[ModelCard][ScreenSpot-Pro] Loaded {len(ss_items)} high-res GUI items", flush=True)
        bench_out = {
            "dataset": "likaixin/ScreenSpot-Pro (Original, no Python tool)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["screenspot_pro"]["published_bf16_score"],
            "n_items": len(ss_items),
            "modes": {},
        }
        for mode_tag, sp_on, lora_on, b_cap in modes:
            jpath = jsonl_dir / f"screenspot_pro_{mode_tag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in ss_items if it["item_id"] not in done]
            if pending:
                wrapper.set_mode(
                    sparse_enabled=sp_on,
                    lora_enabled=lora_on,
                    budget_cap=b_cap,
                    fine16_budget_threshold=fine16_budget_threshold,
                )
                for idx_i, it in enumerate(pending, start=1):
                    q_txt = (
                        f"You are given a high-resolution desktop screenshot. Locate the exact UI element "
                        f"described by the following instruction:\n\"{it['instruction']}\"\n\n"
                        "Output ONLY the normalized click coordinates [x, y] on a 0 to 1000 scale "
                        "(where [0, 0] is top-left and [1000, 1000] is bottom-right), e.g., [512, 340]."
                    )
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": q_txt},
                            ],
                        }
                    ]
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        msgs, [it["image"]], reasoning_effort="low", max_new_tokens=512
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    pred_xy = parse_screenspot_click_point(
                        final_txt, it["img_size"][0], it["img_size"][1]
                    )
                    hit = score_screenspot_bbox(pred_xy, it["bbox"])
                    rec = {
                        "item_id": it["item_id"],
                        "group": it["group"],
                        "ui_type": it["ui_type"],
                        "bbox": it["bbox"],
                        "pred_xy": list(pred_xy) if pred_xy is not None else None,
                        "final_preview": final_txt[:140],
                        "score": 1.0 if hit else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
                    if idx_i % 15 == 0 or idx_i == len(pending):
                        cur_acc = 100.0 * sum(r["score"] for r in done.values()) / max(1, len(done))
                        print(
                            f"  [ScreenSpot-Pro {mode_tag}] {len(done)}/{len(ss_items)} acc={cur_acc:.2f}%",
                            flush=True,
                        )

            recs = [done[it["item_id"]] for it in ss_items if it["item_id"] in done]
            by_grp: dict[str, list[float]] = defaultdict(list)
            by_ui: dict[str, list[float]] = defaultdict(list)
            for r in recs:
                by_grp[r["group"]].append(float(r["score"]))
                by_ui[r["ui_type"]].append(float(r["score"]))
            bench_out["modes"][mode_tag] = {
                "n": len(recs),
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, len(recs)), 2),
                "by_group_pct": {g: round(100.0 * sum(vs) / len(vs), 2) for g, vs in sorted(by_grp.items())},
                "by_ui_type_pct": {u: round(100.0 * sum(vs) / len(vs), 2) for u, vs in sorted(by_ui.items())},
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "pct_sparse_active": round(
                    100.0 * sum(1 for r in recs if r.get("sparse_active")) / max(1, len(recs)), 2
                ),
            }
            print(f"[ModelCard DONE][ScreenSpot-Pro][{mode_tag}] {bench_out['modes'][mode_tag]}", flush=True)
        summary["benchmarks"]["screenspot_pro"] = bench_out
        _atomic_write_json(summary_path, summary)

    # --- 4. Chartography (Original, No Python Tool) ---
    if "chartography" in benchmarks:
        cg_items = _load_chartography_public_items()
        print(f"[ModelCard][Chartography] Loaded {len(cg_items)} official public tasks", flush=True)
        bench_out = {
            "dataset": "surgeai/Chartography-v1.1 (Original, no Python tool; full 2-task public release)",
            "published_model_card_pct": PUBLISHED_MODEL_CARD_SCORES["chartography"]["published_bf16_score"],
            "n_items": len(cg_items),
            "note": "surgeai/Chartography-v1.1 publicly releases 2 representative tasks from the 100-task private suite; all 2/2 public tasks are evaluated against official judge.toml tolerances.",
            "modes": {},
        }
        for mode_tag, sp_on, lora_on, b_cap in modes:
            jpath = jsonl_dir / f"chartography_{mode_tag}.jsonl"
            done = _load_completed_jsonl(jpath)
            pending = [it for it in cg_items if it["item_id"] not in done]
            if pending:
                wrapper.set_mode(
                    sparse_enabled=sp_on,
                    lora_enabled=lora_on,
                    budget_cap=b_cap,
                    fine16_budget_threshold=fine16_budget_threshold,
                )
                for it in pending:
                    q_txt = (
                        f"{it['prompt']}\n\n"
                        "Examine the chart carefully without external code tools and conclude with "
                        "your exact final numerical answer inside \\boxed{...}."
                    )
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": q_txt},
                            ],
                        }
                    ]
                    raw_txt, p_tok, n_gen, lat_ms = wrapper.generate_multimodal(
                        msgs, [it["image"]], reasoning_effort="high", max_new_tokens=2048
                    )
                    parsed = parse_muse_glimmer_raw_text(raw_txt)
                    final_txt = parsed["final_text"] or parsed["reasoning_text"]
                    hit, val = score_numeric_range_answer(final_txt, it["tol_low"], it["tol_high"])
                    rec = {
                        "item_id": it["item_id"],
                        "domain": it["domain"],
                        "ref_answer": it["ref_answer"],
                        "tol_range": [it["tol_low"], it["tol_high"]],
                        "extracted_value": val,
                        "final_preview": final_txt[:200],
                        "score": 1.0 if hit else 0.0,
                        "prompt_tokens": p_tok,
                        "gen_tokens": n_gen,
                        "latency_ms": lat_ms,
                        "sparse_active": (b_cap is not None and (p_tok + n_gen) > int(b_cap)),
                        "ok": True,
                    }
                    _append_jsonl_record(jpath, rec)
                    done[it["item_id"]] = rec
            recs = [done[it["item_id"]] for it in cg_items if it["item_id"] in done]
            bench_out["modes"][mode_tag] = {
                "n": len(recs),
                "hits": int(sum(r["score"] for r in recs)),
                "score_pct": round(100.0 * sum(r["score"] for r in recs) / max(1, len(recs)), 2),
                "items": [
                    {
                        "item_id": r["item_id"],
                        "domain": r["domain"],
                        "extracted_value": r["extracted_value"],
                        "ref_answer": r["ref_answer"],
                        "ok": bool(r["score"] >= 1.0),
                    }
                    for r in recs
                ],
                "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / max(1, len(recs)), 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / max(1, len(recs)), 1),
            }
            print(f"[ModelCard DONE][Chartography][{mode_tag}] {bench_out['modes'][mode_tag]}", flush=True)
        summary["benchmarks"]["chartography"] = bench_out
        _atomic_write_json(summary_path, summary)

    return summary


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _parse_model_specs(raw: str) -> list[tuple[str, str | None]]:
    specs: list[tuple[str, str | None]] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if "=" in p:
            tag, path_s = p.split("=", 1)
            specs.append((tag.strip(), path_s.strip()))
        else:
            specs.append((p, None))
    return specs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified Native BF16 RULER (2k-32k) & Official Model Card Evaluator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_r = sub.add_parser("ruler-sweep", help="Run multi-size RULER across top-k 2k-32k budgets.")
    p_r.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_r.add_argument("--output-dir", type=str, required=True)
    p_r.add_argument(
        "--baseline-hnsar-path", type=str, default=str(DEFAULT_BUNDLED_HNSAR_SAFETENSORS)
    )
    p_r.add_argument(
        "--models",
        type=str,
        required=True,
        help="Comma-separated model specs: full_attention,phase1_hnsar,variant_qk_only=/path,variant_qkvo=/path",
    )
    p_r.add_argument("--seq-lens", type=str, default="16384,32768,65536,131072")
    p_r.add_argument("--budgets", type=str, default="2048,4096,8192,16384,32768")
    p_r.add_argument("--anchor-budget", type=int, default=8192)
    p_r.add_argument("--high-sample-budgets", type=str, default="")
    p_r.add_argument("--anchor-samples-per-task", type=int, default=3)
    p_r.add_argument("--elasticity-samples-per-task", type=int, default=2)
    p_r.add_argument(
        "--prompt-mode",
        type=str,
        choices=("hybrid_fast", "direct_user", "chat_low"),
        default="hybrid_fast",
    )
    p_r.add_argument("--fine16-budget-threshold", type=int, default=None)
    p_r.add_argument("--page-continuity-alpha", type=float, default=None)
    p_r.add_argument("--attn-impl", type=str, default="sdpa")
    p_r.add_argument("--prefill-backend", type=str, default="auto")
    p_r.add_argument("--prefill-chunk-size", type=int, default=4096)

    p_mc = sub.add_parser(
        "modelcard-eval",
        help="Run Official Muse Glimmer 1.5 Model Card Long-Context & Multimodal Head-to-Head.",
    )
    p_mc.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_mc.add_argument("--winning-ckpt-dir", type=str, required=True)
    p_mc.add_argument("--output-dir", type=str, required=True)
    p_mc.add_argument(
        "--benchmarks",
        type=str,
        default="mlcr_aa,mmmu_pro,screenspot_pro,chartography",
    )
    p_mc.add_argument("--sparse-budgets", type=str, default="8192,16384")
    p_mc.add_argument("--fine16-budget-threshold", type=int, default=None)
    p_mc.add_argument("--page-continuity-alpha", type=float, default=None)
    p_mc.add_argument("--mlcr-max-docsets", type=int, default=12)
    p_mc.add_argument("--mmmu-per-subject", type=int, default=2)
    p_mc.add_argument("--screenspot-per-group-ui", type=int, default=5)
    p_mc.add_argument("--attn-impl", type=str, default="sdpa")
    p_mc.add_argument("--prefill-backend", type=str, default="auto")

    args = parser.parse_args(argv)
    if args.command == "ruler-sweep":
        pf_b: PrefillBackend | None = (
            None if args.prefill_backend == "auto" else args.prefill_backend
        )
        run_ruler_sweep(
            model_path=args.model_path,
            output_dir=args.output_dir,
            baseline_hnsar_path=args.baseline_hnsar_path,
            model_specs=_parse_model_specs(args.models),
            seq_lens=_parse_int_csv(args.seq_lens),
            budgets=_parse_int_csv(args.budgets),
            anchor_budget=int(args.anchor_budget),
            high_sample_budgets=(
                _parse_int_csv(args.high_sample_budgets)
                if str(args.high_sample_budgets).strip()
                else None
            ),
            anchor_samples_per_task=int(args.anchor_samples_per_task),
            elasticity_samples_per_task=int(args.elasticity_samples_per_task),
            prompt_mode=str(args.prompt_mode),
            fine16_budget_threshold=args.fine16_budget_threshold,
            page_continuity_alpha=args.page_continuity_alpha,
            attn_implementation=str(args.attn_impl),
            prefill_backend=pf_b,
            prefill_chunk_size=int(args.prefill_chunk_size),
        )
        return 0

    if args.command == "modelcard-eval":
        pf_b = None if args.prefill_backend == "auto" else args.prefill_backend
        run_modelcard_eval(
            model_path=args.model_path,
            winning_ckpt_dir=args.winning_ckpt_dir,
            output_dir=args.output_dir,
            benchmarks=[x.strip() for x in args.benchmarks.split(",") if x.strip()],
            sparse_budgets=_parse_int_csv(args.sparse_budgets),
            fine16_budget_threshold=args.fine16_budget_threshold,
            page_continuity_alpha=args.page_continuity_alpha,
            mlcr_max_docsets=int(args.mlcr_max_docsets),
            mmmu_per_subject=int(args.mmmu_per_subject),
            screenspot_per_group_ui=int(args.screenspot_per_group_ui),
            attn_implementation=str(args.attn_impl),
            prefill_backend=pf_b,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
