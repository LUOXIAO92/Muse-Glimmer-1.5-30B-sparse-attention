"""Shared deterministic RULER & Model Card benchmark builders, loaders, and scorers for `NoPE-Indexer`."""

from __future__ import annotations

import ast
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence
import zipfile

from ..runtime.env import assert_not_inside_readonly_models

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
        "display_name": "ScreenSpot-Pro (Original)",
        "dataset": "likaixin/ScreenSpot-Pro",
        "published_bf16_score": 72.6,
        "unit": "%",
    },
}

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
    """Parse predicted GUI click coordinates from model output into pixel ``(x, y)``."""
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

    json_m = list(
        re.finditer(
            r'\{\s*"?x"?\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"?y"?\s*:\s*(-?\d+(?:\.\d+)?)\s*\}',
            text,
            flags=re.IGNORECASE,
        )
    )
    if json_m:
        return _scale_pair(float(json_m[-1].group(1)), float(json_m[-1].group(2)))

    pair_m = list(
        re.finditer(
            r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
            text,
        )
    )
    if pair_m:
        return _scale_pair(float(pair_m[-1].group(1)), float(pair_m[-1].group(2)))

    box_m = list(
        re.finditer(
            r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]",
            text,
        )
    )
    if box_m:
        x1, y1, x2, y2 = (float(box_m[-1].group(i)) for i in (1, 2, 3, 4))
        return _scale_pair(0.5 * (x1 + x2), 0.5 * (y1 + y2))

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


def _summarize_ruler_cell(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_r = [r for r in records if r.get("ok") is True]
    n = len(ok_r)
    if n == 0:
        return {"n": 0, "overall_pct": 0.0}
    by_sub: dict[str, list[float]] = defaultdict(list)
    for r in ok_r:
        by_sub[str(r["subtask"])].append(float(r["score"]))
    sub_pcts = {t: round(100.0 * sum(vs) / len(vs), 2) for t, vs in sorted(by_sub.items())}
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


_AA_LCR_JUDGE_SYSTEM = """\
Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:
- Numbers should still match when they are the same value written differently (percentages, decimals, scales, units, notation).
- Where the question asks for a particular format (percentage, rounding, unit, ordering), the CANDIDATE ANSWER must meet it.
- Grade the value the CANDIDATE ANSWER finally commits to.
Reply strictly with JSON: {"verdict": "CORRECT"} or {"verdict": "INCORRECT"}."""


def _deterministic_lcr_match(pred: str, gold: str) -> bool:
    p = re.sub(r"\s+", " ", pred.strip()).lower()
    g = re.sub(r"\s+", " ", gold.strip()).lower()
    if not p or not g:
        return False
    if g in p:
        return True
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
    from huggingface_hub import hf_hub_download

    csv_path = hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
    zip_path = hf_hub_download(
        "ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset"
    )
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ds[r["document_set_id"]].append(r)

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
