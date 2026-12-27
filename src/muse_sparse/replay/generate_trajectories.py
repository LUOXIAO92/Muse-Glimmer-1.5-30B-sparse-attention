"""Stage-0 100% Self-Replay Long-Context Trajectory & Held-Out Eval Corpus Generator.

Generates the self-replay alignment and evaluation corpus directly from frozen
``Muse-Glimmer-1.5-30B-NVFP4`` (`temperature=1.0, top_p=0.95, top_k=64`) with **zero external
datasets**, spanning ``8k / 16k / 32k / 64k / 128k`` token buckets across 4 balanced families:

1. ``long_cot_math_logic`` (`30%`): Multi-step mathematical proofs, recurrences, graph/DP
   algorithms, formal verification, and cross-lemma synthesis.
2. ``multi_file_code_synthesis_debug`` (`25%`): Multi-file systems/compiler/runtime codebases and
   cross-module bug root-cause diagnosis.
3. ``diffuse_long_doc_summarization_aggregation`` (`25%`): Multi-chapter distributed architecture
   audits, telemetry digests, and global cross-section aggregation (critical for testing ``cmp``
   at ``4k`` / ``2k`` budgets).
4. ``multi_needle_multihop_qa`` (`20%`): Self-generated state/ledger chronicles with embedded
   exact key-value needles (``1/4/8``-needle) and ``3-hop`` pointer chains across depths `5%..92%`.

All raw token tensors and dense-teacher eval hidden windows are saved strictly outside Git in
``<SPARSE_CACHE_DIR>/replay_cache/`` as pure
``weights_only=True``-compatible ``.pt`` shards, with SHA256 checksums and metadata recorded in
``configs/self_replay_manifest.json``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..runtime.env import (
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
    resolve_sparse_cache_path,
)

ensure_runtime_path()

import torch
from torch.utils.data import Dataset
from transformers.cache_utils import DynamicCache

from ..runtime.nvfp4_model import MuseGlimmerNVFP4CausalLM, load_tokenizer

DEFAULT_VLLM_GPU_MEMORY_UTILIZATION: float = 0.68
ReplayBackend = str


def _sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    vocab_size = scaled.shape[-1]
    if 0 < top_k < vocab_size:
        topk_vals, topk_idx = torch.topk(scaled, k=int(top_k), dim=-1)
    else:
        topk_vals, topk_idx = torch.sort(scaled, descending=True, dim=-1)
    probs = torch.softmax(topk_vals, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sort_order = torch.sort(probs, descending=True, dim=-1)
        sorted_idx = torch.gather(topk_idx, -1, sort_order)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        drop_mask = (cum_probs - sorted_probs) > float(top_p)
        drop_mask[..., 0] = False
        filtered = sorted_probs.masked_fill(drop_mask, 0.0)
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_local = torch.multinomial(filtered, num_samples=1, generator=generator)
        return torch.gather(sorted_idx, -1, sampled_local).squeeze(-1)
    sampled_local = torch.multinomial(probs, num_samples=1, generator=generator)
    return torch.gather(topk_idx, -1, sampled_local).squeeze(-1)


class _ReplayOutput:
    def __init__(self, prompt_token_ids: list[int], generated_token_ids: list[int], text: str) -> None:
        self.prompt_token_ids = prompt_token_ids
        self.generated_token_ids = generated_token_ids
        self.text = text


class SelfReplayEngine:
    """Lightweight PyTorch NVFP4 self-replay trajectory generator (zero legacy replay plugin deps)."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
        backend: ReplayBackend = "pytorch",
        gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len: int = 32768,
        max_num_seqs: int = 48,
    ) -> None:
        del backend, gpu_memory_utilization, max_model_len, max_num_seqs
        self.checkpoint_dir = Path(checkpoint_dir)
        self.active_backend = "pytorch"
        self.fallback_reason: str | None = None
        self.tokenizer = load_tokenizer(self.checkpoint_dir)
        self.model: MuseGlimmerNVFP4CausalLM | None = None

    def __enter__(self) -> "SelfReplayEngine":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MuseGlimmerNVFP4CausalLM.from_pretrained(
            self.checkpoint_dir, device=dev, mlp_mode="w4a4"
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(
        self,
        prompt_token_ids: Sequence[Sequence[int]],
        max_new_tokens: int = 2048,
        min_new_tokens: int = 0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        seed: int = 42,
    ) -> list[_ReplayOutput]:
        assert self.model is not None
        dev = self.model.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        eos = getattr(self.model.config, "eos_token_id", None)
        eos_set = {eos} if isinstance(eos, int) else set(eos or ())
        results: list[_ReplayOutput] = []
        for p_ids in prompt_token_ids:
            ids = torch.tensor([list(map(int, p_ids))], dtype=torch.long, device=dev)
            cache = DynamicCache(config=self.model.config)
            gen_ids: list[int] = []
            cur = ids
            for step in range(int(max_new_tokens)):
                out = self.model.forward(
                    input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                assert out.logits is not None
                logits = out.logits[:, -1, :].float()
                if step < int(min_new_tokens):
                    for eid in eos_set:
                        logits[:, int(eid)] = float("-inf")
                nxt = _sample_top_k_top_p(
                    logits, temperature=temperature, top_p=top_p, top_k=top_k, generator=gen
                )
                tid = int(nxt.item())
                gen_ids.append(tid)
                if tid in eos_set:
                    break
                cur = nxt.view(1, 1)
            del cache
            results.append(
                _ReplayOutput(
                    list(map(int, p_ids)),
                    gen_ids,
                    self.tokenizer.decode(gen_ids, skip_special_tokens=False),
                )
            )
        return results

DEFAULT_SHARED_REPLAY_CACHE_DIR = DEFAULT_SPARSE_CACHE_DIR / "replay_cache"
DEFAULT_MANIFEST_PATH = Path("configs/self_replay_manifest.json")
FIXED_TEMPLATE_DATE = "2026-12-20"

TRAIN_BASE_SEED: int = 20261220
EVAL_BASE_SEED: int = 20269999

TRAIN_BUCKET_TOKENS: tuple[int, ...] = (8192, 16384, 32768, 65536, 131072)
EVAL_BUCKET_TOKENS: tuple[int, ...] = (16384, 32768, 65536, 131072)
BUCKET_LABELS: dict[int, str] = {
    8192: "8k",
    16384: "16k",
    32768: "32k",
    65536: "64k",
    131072: "128k",
}

# Exact base unit allocation (280 * 8192 = 2,293,760 train tokens -> exact 30% / 25% / 25% / 20%!).
FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "long_cot_math_logic": {
        "target_ratio": 0.30,
        "description": "Long-CoT mathematical derivations, formal proofs, combinatorics, and algorithmic logic reasoning",
        "base_bucket_counts": {8192: 16, 16384: 8, 32768: 5, 65536: 2, 131072: 1},
    },
    "multi_file_code_synthesis_debug": {
        "target_ratio": 0.25,
        "description": "Multi-file systems/compiler/kernel code synthesis and cross-function root-cause debugging",
        "base_bucket_counts": {8192: 10, 16384: 6, 32768: 4, 65536: 2, 131072: 1},
    },
    "diffuse_long_doc_summarization_aggregation": {
        "target_ratio": 0.25,
        "description": "Multi-chapter technical reports, telemetry digests, and diffuse global cross-document aggregation",
        "base_bucket_counts": {8192: 10, 16384: 6, 32768: 4, 65536: 2, 131072: 1},
    },
    "multi_needle_multihop_qa": {
        "target_ratio": 0.20,
        "description": "Self-generated multi-needle key-value ledgers and multi-hop variable/pointer tracking QA",
        "base_bucket_counts": {8192: 8, 16384: 4, 32768: 2, 65536: 2, 131072: 1},
    },
}

BASE_UNIT_TRAIN_TOKENS: int = sum(
    seq_len * cnt
    for f_spec in FAMILY_SPECS.values()
    for seq_len, cnt in f_spec["base_bucket_counts"].items()
)  # 2,293,760 tokens


# ---------------------------------------------------------------------------
# Deterministic Seed Prompt Factories (100% Zero-External-Corpus Parametric Blueprints)
# ---------------------------------------------------------------------------

_MATH_TOPICS: tuple[str, ...] = (
    "generating functions and asymptotic saddle-point bounds for constrained lattice paths",
    "spectral graph theory, Cheeger inequalities, and random walk mixing times on expander families",
    "dynamic programming on tree decompositions with convex hull / SMAWK quadrangle optimization",
    "modular arithmetic, Hensel lifting, and p-adic valuation invariants in nonlinear recurrences",
    "min-cost circulation duality, complementary slackness, and potential-reduced scaling algorithms",
    "martingale optional stopping, Azuma-Hoeffding concentration, and branching process extinction thresholds",
    "polynomial interpolation over finite fields, Reed-Solomon syndrome decoding, and Berlekamp-Massey",
    "symplectic integrators, discrete variational mechanics, and backward error Hamiltonian series",
    "tropical semiring matrix powers, parametric shortest-path cycles, and Karp minimum mean weight",
    "inclusion-exclusion over poset Mobius functions, chromatic polynomials, and acyclic orientations",
    "suffix automaton equivalence classes, Burrows-Wheeler run-length bounds, and Lempel-Ziv complexity",
    "semidefinite relaxation duality gaps, Gram vector rounding, and Max-Cut / Lovasz theta invariants",
)

_CODE_DOMAINS: tuple[str, ...] = (
    "a lock-free paged KV memory allocator with buddy coalescing, reference counting, and epoch reclamation",
    "a bytecode JIT compiler IR pass manager with SSA dominance frontiers, phi elimination, and register coalescing",
    "a Raft-like replicated write-ahead log engine with snapshot compaction, term fencing, and out-of-order RPCs",
    "an asynchronous tensor pipeline scheduler with CUDA stream events, double-buffered prefetch, and deadlock detection",
    "a columnar LSM-tree storage engine with bloom filters, prefix delta compression, and MVCC range iterators",
    "a deterministic discrete-event network simulator with priority calendar queues, TCP congestion state, and packet replay",
    "a static type checker and Hindley-Milner constraint solver supporting row polymorphism and recursive algebraic types",
    "a distributed DAG workflow orchestrator with lease heartbeats, idempotent retry tokens, and topological backpressure",
    "a custom HTTP/2 multiplexing proxy with HPACK dynamic table eviction, flow-control window accounting, and stream resets",
    "a block-sparse matrix runtime with BSR index compression, symbolic factorization, and tile-level checksums",
)

_DIFFUSE_DOMAINS: tuple[str, ...] = (
    "planetary-scale GPU cluster reliability audit covering power transients, NVLink CRC retries, thermal throttling, and checkpoint MTBF",
    "multi-region payment clearinghouse post-incident review spanning ledger reconciliation, FX liquidity buffers, and settlement latency",
    "autonomous robotics fleet telemetry synthesis across LiDAR calibration drift, SLAM loop-closure residuals, and actuator wear",
    "compiler toolchain release qualification report comparing code-size, vectorization IPC, spill counts, and compile-time regressions",
    "biomedical clinical trial data monitoring synthesis covering cohort stratification, assay batch variance, and longitudinal endpoints",
    "global CDN edge-cache architecture study analyzing tail TTFB percentiles, anycast BGP flap impact, and tiered eviction policies",
    "semiconductor wafer fab yield excursion investigation tracking lithography overlay, plasma etch uniformity, and parametric bin shifts",
    "orbital constellation link-budget operational digest covering optical crosslink pointing jitter, Doppler handoffs, and battery DoD",
)

_LEDGER_DOMAINS: tuple[str, ...] = (
    "distributed configuration registry and cryptographic lease audit log",
    "compiler symbol table snapshot and cross-module constant propagation trace",
    "high-frequency telemetry state machine and fault-escalation register",
    "autonomous research lab sample provenance and reagent chain-of-custody ledger",
    "cloud microservice secret rotation manifest and dependency routing table",
    "hardware verification register transfer trace and assertion checkpoint journal",
)


def _format_chat_prompt(
    tokenizer: Any,
    user_text: str,
    reasoning_effort: str = "xhigh",
    system_note: str | None = None,
) -> list[int]:
    msgs: list[dict[str, str]] = []
    if system_note:
        msgs.append({"role": "developer", "content": system_note})
    msgs.append({"role": "user", "content": user_text})
    rendered = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        current_date=FIXED_TEMPLATE_DATE,
    )
    return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]


def _format_followup_turn_tokens(
    tokenizer: Any,
    user_followup_text: str,
) -> list[int]:
    """Encode ``<|start|>user<|message|>...<|eot|><|start|>assistant`` continuation header."""
    safe_body = (
        user_followup_text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )
    raw = f"<|start|>user<|message|>{safe_body}<|eot|><|start|>assistant"
    return [int(t) for t in tokenizer.encode(raw, add_special_tokens=False)]


def build_episode_prompt(
    family: str,
    episode_idx: int,
    rng: random.Random,
    tokenizer: Any,
) -> tuple[list[int], dict[str, Any]]:
    """Construct a deterministic zero-external-data seed prompt for one self-replay episode."""
    if family == "long_cot_math_logic":
        topic = _MATH_TOPICS[episode_idx % len(_MATH_TOPICS)]
        p_a = rng.randint(7, 29)
        p_b = rng.randint(31, 97)
        p_c = rng.randint(5, 19)
        prompt = (
            f"Research Episode #{episode_idx + 1}: Formulate a non-trivial, self-contained mathematical "
            f"and algorithmic problem on {topic} parameterized by constants (alpha={p_a}, beta={p_b}, k={p_c}).\n"
            f"1. State precise definitions, boundary conditions, and three progressively deeper theorems/claims.\n"
            f"2. Provide complete step-by-step proofs and closed-form or asymptotic derivations, verifying small cases "
            f"(n=1..{min(8, p_c)}) explicitly by arithmetic.\n"
            f"3. Design an optimal algorithm, prove its correctness invariant, and derive exact time/space complexity."
        )
        ids = _format_chat_prompt(tokenizer, prompt, reasoning_effort="xhigh")
        return ids, {"topic": topic, "params": [p_a, p_b, p_c]}

    if family == "multi_file_code_synthesis_debug":
        domain = _CODE_DOMAINS[episode_idx % len(_CODE_DOMAINS)]
        mod_id = 100 + (episode_idx % 900)
        cap = rng.choice([64, 128, 256, 512, 1024])
        prompt = (
            f"Engineering Module Paket #{mod_id}: Architect and implement a production-grade Python/C++ module "
            f"suite for {domain} (default page/slot capacity={cap}).\n"
            f"1. Write 3 cohesive source files (`core_{mod_id}.py`, `scheduler_{mod_id}.py`, `diagnostics_{mod_id}.py`) "
            f"with full type annotations, invariant checks, and edge-case handling (no placeholders).\n"
            f"2. Inject and then rigorously diagnose a subtle concurrency, boundary-wrap, or state-aliasing bug across "
            f"two interacting functions, showing the failing execution trace, root-cause invariant violation, and patched code.\n"
            f"3. Provide deterministic unit test assertions covering corner cases."
        )
        ids = _format_chat_prompt(tokenizer, prompt, reasoning_effort="xhigh")
        return ids, {"domain": domain, "module_id": mod_id, "capacity": cap}

    if family == "diffuse_long_doc_summarization_aggregation":
        domain = _DIFFUSE_DOMAINS[episode_idx % len(_DIFFUSE_DOMAINS)]
        sec_num = (episode_idx % 16) + 1
        region = f"ZONE-{chr(65 + (episode_idx % 8))}{(episode_idx // 8) % 9 + 1}"
        metric_val = rng.randint(112, 987)
        incident_cnt = rng.randint(3, 27)
        tag_code = f"DIGEST-{region}-{metric_val}"
        prompt = (
            f"Authoritative Technical Dossier Chapter {sec_num} ({region}, Audit Tag `{tag_code}`): "
            f"Write an exhaustive, data-rich technical report chapter on {domain}.\n"
            f"- Naturally integrate the verified regional baseline telemetry index `{metric_val}` and "
            f"confirmed anomaly count `{incident_cnt}` alongside detailed subsystem breakdowns, "
            f"root-cause narratives, comparative tables, mitigation trade-offs, and cross-subsystem dependencies.\n"
            f"- Maintain dense technical prose with concrete architectural observations in every paragraph so "
            f"downstream global summarization requires aggregating evidence across the entire chapter."
        )
        ids = _format_chat_prompt(tokenizer, prompt, reasoning_effort="high")
        return ids, {
            "domain": domain,
            "region": region,
            "metric_val": metric_val,
            "incident_cnt": incident_cnt,
            "tag_code": tag_code,
        }

    if family == "multi_needle_multihop_qa":
        domain = _LEDGER_DOMAINS[episode_idx % len(_LEDGER_DOMAINS)]
        epoch_id = 1000 + episode_idx
        prompt = (
            f"System State Chronicle Epoch #{epoch_id}: Generate a detailed operational log and architectural "
            f"commentary for a {domain}.\n"
            f"Include realistic timestamped state transitions, subsystem health narratives, variable bindings, "
            f"protocol handshakes, and dependency checks across multiple components."
        )
        ids = _format_chat_prompt(tokenizer, prompt, reasoning_effort="high")
        return ids, {"domain": domain, "epoch_id": epoch_id}

    raise ValueError(f"Unknown self-replay family: {family!r}")


def _make_deterministic_needles(
    rng: random.Random,
    num_needles: int,
    multihop: bool = False,
) -> tuple[list[dict[str, str]], str, list[str]]:
    """Create unique alphanumeric key-value needles or a multi-hop pointer chain."""
    if not multihop:
        needles: list[dict[str, str]] = []
        target_vals: list[str] = []
        for i in range(num_needles):
            k_hex = f"{rng.randrange(16**6):06X}"
            v_hex = f"VAL-{rng.randrange(16**8):08X}"
            key_name = f"REG_KEY_{i + 1:02d}_{k_hex}"
            stmt = (
                f"\n[VERIFIED_STATE_RECORD] Register `{key_name}` is assigned immutable "
                f"authorization token `{v_hex}` (checksum OK).\n"
            )
            needles.append({"key": key_name, "value": v_hex, "statement": stmt})
            target_vals.append(v_hex)
        keys_str = ", ".join(f"`{n['key']}`" for n in needles)
        question = (
            f"Retrieve the exact immutable authorization token (`VAL-XXXXXXXX`) recorded in the "
            f"chronicle above for each of the following registers in order: {keys_str}. "
            f"List every exact `VAL-XXXXXXXX` token verbatim."
        )
        return needles, question, target_vals

    # Multi-hop chain: HOP_0 -> HOP_1 -> ... -> FINAL_VAL
    hop_nodes = [
        f"PTR_NODE_{h}_{rng.randrange(16**5):05X}" for h in range(num_needles + 1)
    ]
    final_secret = f"FINAL-{rng.randrange(16**8):08X}"
    chain_entries: list[dict[str, str]] = []
    for h in range(num_needles):
        src = hop_nodes[h]
        if h < num_needles - 1:
            dst = hop_nodes[h + 1]
            stmt = (
                f"\n[POINTER_ROUTING_ENTRY] Symbolic handle `{src}` forwards alias resolution "
                f"directly to target handle `{dst}`.\n"
            )
            chain_entries.append({"key": src, "value": dst, "statement": stmt})
        else:
            stmt = (
                f"\n[TERMINAL_VAULT_BINDING] Terminal handle `{src}` resolves to sealed payload "
                f"identifier `{final_secret}`.\n"
            )
            chain_entries.append({"key": src, "value": final_secret, "statement": stmt})

    # Permute placement order so hops require non-monotonic backward & forward attention!
    perm_indices = list(range(num_needles))
    if num_needles == 3:
        perm_indices = [1, 2, 0]
    else:
        rng.shuffle(perm_indices)
    placed_entries = [chain_entries[i] for i in perm_indices]

    question = (
        f"Trace the {num_needles}-hop symbolic handle forwarding chain starting at root handle "
        f"`{hop_nodes[0]}` across all `[POINTER_ROUTING_ENTRY]` and `[TERMINAL_VAULT_BINDING]` "
        f"records in the context above. Output the concise chain on one line in the exact format: "
        f"`{hop_nodes[0]}` -> `<hop_1>` -> ... -> `<FINAL-XXXXXXXX>`."
    )
    return placed_entries, question, [final_secret]


def _build_tail_synthesis_question(
    family: str,
    episode_metas: Sequence[dict[str, Any]],
    needle_question: str | None = None,
) -> str:
    """Build the final cross-context query requiring attention across the full assembled prefix."""
    if family == "long_cot_math_logic":
        topics_preview = "; ".join(
            str(m.get("topic", "episode"))[:52] for m in episode_metas[:4]
        )
        return (
            f"Cross-Episode Mathematical Synthesis: Across all preceding research episodes "
            f"({topics_preview}, ...), compare the key invariants, recurrence/duality constants, "
            f"and complexity bottlenecks established in each episode, then derive a unified "
            f"meta-theorem connecting the earliest and latest derivations."
        )
    if family == "multi_file_code_synthesis_debug":
        mods = ", ".join(f"#{m.get('module_id')}" for m in episode_metas[:6])
        return (
            f"Cross-Repository Integration & Audit: Review all preceding engineering module suites "
            f"({mods}, ...). Identify cross-module interface invariants, summarize every diagnosed "
            f"bug class and its fix, and write an integrated end-to-end orchestration harness "
            f"connecting the allocator/scheduler/storage abstractions."
        )
    if family == "diffuse_long_doc_summarization_aggregation":
        regions = [str(m.get("region", "")) for m in episode_metas if m.get("region")]
        reg_str = ", ".join(regions[:10])
        return (
            f"Executive Global Aggregation & Cross-Chapter Synthesis: Aggregate the quantitative "
            f"baseline telemetry indices, confirmed anomaly counts, audit tags (`DIGEST-...`), and "
            f"primary root-cause findings across ALL preceding chapters ({reg_str}). Compute total "
            f"and comparative statistics across every chapter without omitting early or middle sections."
        )
    if family == "multi_needle_multihop_qa":
        assert needle_question is not None
        return needle_question
    raise ValueError(f"Unknown family: {family!r}")


def _assemble_prefix_with_optional_needles(
    episodes: Sequence[ tuple[list[int], list[int], dict[str, Any]] ],
    target_prefix_len: int,
    tokenizer: Any,
    needles: Sequence[dict[str, str]] | None = None,
    needle_depths: Sequence[float] | None = None,
) -> tuple[list[int], list[int], list[float]]:
    """Assemble ``(prompt_ids, gen_ids, meta)`` episodes into a prefix of length ``<= target_prefix_len``.

    Returns:
        ``(prefix_token_ids, prefix_loss_mask, actual_needle_depths)``
        where ``prefix_loss_mask`` is ``1`` on model-generated tokens and ``0`` on prompt headers.
    """
    bos_id = tokenizer.bos_token_id
    raw_tokens: list[int] = []
    raw_mask: list[int] = []

    for ep_i, (p_ids, g_ids, _meta) in enumerate(episodes):
        p_slice = list(p_ids)
        if ep_i > 0 and bos_id is not None and p_slice and p_slice[0] == bos_id:
            # Strip duplicate <|begin_of_text|> on subsequent episodes in the same long session.
            p_slice = p_slice[1:]
        raw_tokens.extend(p_slice)
        raw_mask.extend([0] * len(p_slice))
        raw_tokens.extend(g_ids)
        raw_mask.extend([1] * len(g_ids))
        if len(raw_tokens) >= target_prefix_len + 2048:
            break

    # Reserve exact room for embedded needle statements if present.
    needle_tok_lists: list[list[int]] = []
    if needles:
        for nd in needles:
            n_ids = [
                int(t)
                for t in tokenizer.encode(nd["statement"], add_special_tokens=False)
            ]
            needle_tok_lists.append(n_ids)

    total_needle_toks = sum(len(x) for x in needle_tok_lists)
    base_budget = max(256, target_prefix_len - total_needle_toks)
    if len(raw_tokens) > base_budget:
        raw_tokens = raw_tokens[:base_budget]
        raw_mask = raw_mask[:base_budget]

    actual_depths: list[float] = []
    if needles and needle_tok_lists:
        depths = (
            list(needle_depths)
            if needle_depths is not None and len(needle_depths) == len(needles)
            else [
                0.08 + 0.82 * (i + 0.5) / float(len(needles))
                for i in range(len(needles))
            ]
        )
        # Insert needles from deepest to shallowest or compute offset adjustment cleanly:
        indexed_needles = sorted(
            zip(depths, needle_tok_lists), key=lambda pair: float(pair[0])
        )
        out_toks: list[int] = []
        out_mask: list[int] = []
        prev_pos = 0
        base_len = len(raw_tokens)
        insert_positions_final: list[int] = []
        for d_frac, n_ids in indexed_needles:
            ins_pos = min(base_len, max(64, int(round(float(d_frac) * base_len))))
            ins_pos = max(prev_pos, ins_pos)
            out_toks.extend(raw_tokens[prev_pos:ins_pos])
            out_mask.extend(raw_mask[prev_pos:ins_pos])
            insert_positions_final.append(len(out_toks))
            out_toks.extend(n_ids)
            out_mask.extend([0] * len(n_ids))
            prev_pos = ins_pos
        out_toks.extend(raw_tokens[prev_pos:])
        out_mask.extend(raw_mask[prev_pos:])
        raw_tokens = out_toks[:target_prefix_len]
        raw_mask = out_mask[:target_prefix_len]
        denom = float(max(1, len(raw_tokens)))
        actual_depths = [round(pos / denom, 4) for pos in insert_positions_final]

    return raw_tokens, raw_mask, actual_depths


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> tuple[str, int]:
    """Atomically write a pure ``weights_only=True``-compatible ``.pt`` shard and return `(sha256, bytes)`."""
    assert_not_inside_readonly_models(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, target_path)
    sha = compute_file_sha256(target_path)
    size_b = target_path.stat().st_size
    return sha, int(size_b)


def _compute_scaled_bucket_counts(target_tokens: int) -> dict[str, dict[int, int]]:
    """Scale per-family `(8k, 16k, 32k, 64k, 128k)` sequence counts to meet ``target_tokens``."""
    if target_tokens >= BASE_UNIT_TRAIN_TOKENS:
        mult = float(target_tokens) / float(BASE_UNIT_TRAIN_TOKENS)
        scaled: dict[str, dict[int, int]] = {}
        for fam, spec in FAMILY_SPECS.items():
            scaled[fam] = {}
            for seq_len, base_cnt in spec["base_bucket_counts"].items():
                scaled[fam][seq_len] = max(1, int(round(base_cnt * mult)))
        # Top up 8k sequences if rounding fell slightly below target_tokens
        cur_total = sum(
            sl * c for f in scaled.values() for sl, c in f.items()
        )
        while cur_total < target_tokens:
            for fam in FAMILY_SPECS:
                if cur_total >= target_tokens:
                    break
                scaled[fam][8192] += 1
                cur_total += 8192
        return scaled

    # Sub-2M custom/smoke target: preserve all 4 families proportionally.
    frac = max(0.02, float(target_tokens) / float(BASE_UNIT_TRAIN_TOKENS))
    scaled_small: dict[str, dict[int, int]] = {}
    for fam, spec in FAMILY_SPECS.items():
        scaled_small[fam] = {}
        for seq_len, base_cnt in spec["base_bucket_counts"].items():
            val = int(round(base_cnt * frac))
            if seq_len == 8192 and val == 0:
                val = 1
            scaled_small[fam][seq_len] = val
    return scaled_small


def _generate_episode_pool(
    engine: SelfReplayEngine,
    family: str,
    num_episodes: int,
    base_seed: int,
    batch_size: int = 32,
    min_new_tokens: int = 1900,
    max_new_tokens: int = 2560,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> list[tuple[list[int], list[int], dict[str, Any]]]:
    """Generate a pool of 100% self-replay episodes from ``Muse-Glimmer-1.5-30B-NVFP4``."""
    episodes: list[tuple[list[int], list[int], dict[str, Any]]] = []
    prompts_all: list[list[int]] = []
    metas_all: list[dict[str, Any]] = []

    for ep_i in range(num_episodes):
        ep_rng = random.Random(base_seed + ep_i * 7919)
        p_ids, meta = build_episode_prompt(
            family=family,
            episode_idx=ep_i,
            rng=ep_rng,
            tokenizer=engine.tokenizer,
        )
        prompts_all.append(p_ids)
        metas_all.append(meta)

    if batch_size <= 0 or engine.active_backend == "vllm":
        # Submit full family queue at once to vLLM continuous batching (eliminates batch-drain bubbles!)
        outs = engine.generate(
            prompt_token_ids=prompts_all,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=base_seed,
        )
        for p_ids, out, meta in zip(prompts_all, outs, metas_all):
            episodes.append((p_ids, out.generated_token_ids, meta))
    else:
        for b0 in range(0, num_episodes, batch_size):
            b1 = min(b0 + batch_size, num_episodes)
            outs = engine.generate(
                prompt_token_ids=prompts_all[b0:b1],
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=base_seed + b0,
            )
            for p_ids, out, meta in zip(prompts_all[b0:b1], outs, metas_all[b0:b1]):
                episodes.append((p_ids, out.generated_token_ids, meta))

    return episodes


@torch.no_grad()
def _populate_eval_teacher_hidden_windows(
    eval_shard_paths: Sequence[Path],
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    kl_window_tokens: int = 128,
    prefill_chunk_size: int = 1024,
    attn_implementation: str = "flash_attention_2",
) -> None:
    """Populate exact PyTorch NVFP4 dense-teacher hidden windows inside held-out eval shards.

    Uses ``flash_attention_2`` + ``prefill_chunk_size = 1024`` so zero 4D ``[1, 1, C, 131072]``
    causal/SWA masks are allocated and the 39 SWA layers stay bounded at ``2,047`` cached tokens
    (`78 MiB`), keeping peak VRAM ``~17.2 GiB`` (`< 18.5 GiB`) even at ``128k`` context.
    """
    if not eval_shard_paths:
        return
    model = MuseGlimmerNVFP4CausalLM.from_pretrained(
        checkpoint_dir=checkpoint_dir,
        device="cuda",
        attn_implementation=attn_implementation,
    )
    dev = model.device
    hidden_dim = int(model.config.hidden_size)

    try:
        for shard_path in eval_shard_paths:
            payload = torch.load(str(shard_path), map_location="cpu", weights_only=True)
            if (
                "teacher_window_hidden" in payload
                and "teacher_window_bounds" in payload
                and payload["teacher_window_hidden"].shape[0] == payload["num_sequences"]
            ):
                continue

            t_sh = time.time()
            input_ids_all: torch.Tensor = payload["input_ids"]
            records: list[dict[str, Any]] = list(payload["records"])
            n_cases = len(records)
            seq_len = int(payload["seq_len"])
            b_lbl = str(payload.get("bucket_label", f"{seq_len // 1024}k"))

            win_hidden = torch.zeros(
                (n_cases, kl_window_tokens, hidden_dim), dtype=torch.bfloat16
            )
            win_bounds = torch.zeros((n_cases, 2), dtype=torch.int32)

            for idx, rec in enumerate(records):
                ans_start = int(rec.get("answer_token_start", seq_len - kl_window_tokens - 1))
                ans_end = int(rec.get("answer_token_end", seq_len))
                w_end = min(seq_len - 1, max(ans_start + 1, ans_end - 1))
                w_start = max(0, w_end - kl_window_tokens)
                w_len = w_end - w_start
                win_bounds[idx, 0] = w_start
                win_bounds[idx, 1] = w_end

                seq_ids = input_ids_all[idx, :w_end].to(device=dev, dtype=torch.long).unsqueeze(0)
                cache = DynamicCache(config=model.config)
                slices: list[torch.Tensor] = []
                for c0 in range(0, w_end, prefill_chunk_size):
                    c1 = min(c0 + prefill_chunk_size, w_end)
                    out = model.text_model(
                        input_ids=seq_ids[:, c0:c1],
                        past_key_values=cache,
                        use_cache=True,
                    )
                    h_c = out.last_hidden_state[0]
                    ov0 = max(c0, w_start)
                    ov1 = min(c1, w_end)
                    if ov0 < ov1:
                        slices.append(h_c[ov0 - c0 : ov1 - c0].detach().cpu())
                    del out, h_c
                    if ((c0 // prefill_chunk_size) + 1) % 16 == 0 and dev.type == "cuda":
                        torch.cuda.empty_cache()
                del cache, seq_ids
                if slices:
                    h_cat = torch.cat(slices, dim=0)
                    win_hidden[idx, :w_len] = h_cat[:w_len]
                gc.collect()
                torch.cuda.empty_cache()

            peak_gib = (
                float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
                if dev.type == "cuda"
                else 0.0
            )
            payload["teacher_window_hidden"] = win_hidden
            payload["teacher_window_bounds"] = win_bounds
            _atomic_torch_save(payload, shard_path)
            print(
                f"[Task6 Self-Replay] Cached dense-teacher hidden windows for eval [{b_lbl}] "
                f"({n_cases} x {seq_len:,} tok) in {time.time() - t_sh:.1f}s | peak_alloc={peak_gib:.2f} GiB",
                flush=True,
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _build_held_out_eval_shards(
    engine: SelfReplayEngine,
    eval_dir: Path,
    eval_buckets: Sequence[int] = EVAL_BUCKET_TOKENS,
    resume: bool = True,
    episode_pool_cap: int | None = None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Build deterministic held-out evaluation shards (`16k / 32k / 64k / 128k`) in shared_cache."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = engine.tokenizer

    # Determine if all requested eval shards already exist on resume
    need_build_buckets: list[int] = []
    existing_paths: list[Path] = []
    for seq_len in eval_buckets:
        b_label = BUCKET_LABELS[seq_len]
        s_path = eval_dir / f"long_context_eval_{b_label}.pt"
        if resume and s_path.is_file():
            existing_paths.append(s_path)
        else:
            need_build_buckets.append(seq_len)

    if need_build_buckets:
        # Generate strictly disjoint held-out background episode pools (EVAL_BASE_SEED = 20269999)
        max_b = max(need_build_buckets)
        base_eval_eps = max(16, math.ceil((max_b * 1.05) / 2250))
        if episode_pool_cap is not None and episode_pool_cap > 0:
            base_eval_eps = min(base_eval_eps, max(32, int(episode_pool_cap)))
        eps_needed_ledger = base_eval_eps
        eps_needed_diffuse = base_eval_eps
        eps_needed_code = base_eval_eps

        ledger_pool = _generate_episode_pool(
            engine=engine,
            family="multi_needle_multihop_qa",
            num_episodes=eps_needed_ledger,
            base_seed=EVAL_BASE_SEED + 100_000,
            batch_size=16,
            min_new_tokens=1900,
            max_new_tokens=2500,
        )
        diffuse_pool = _generate_episode_pool(
            engine=engine,
            family="diffuse_long_doc_summarization_aggregation",
            num_episodes=eps_needed_diffuse,
            base_seed=EVAL_BASE_SEED + 200_000,
            batch_size=16,
            min_new_tokens=1900,
            max_new_tokens=2500,
        )
        code_pool = _generate_episode_pool(
            engine=engine,
            family="multi_file_code_synthesis_debug",
            num_episodes=eps_needed_code,
            base_seed=EVAL_BASE_SEED + 300_000,
            batch_size=16,
            min_new_tokens=1900,
            max_new_tokens=2500,
        )

        # 6 deterministic held-out task specs per bucket:
        # 1-needle, 4-needle, 8-needle, 3-hop, diffuse_global_aggregation, multi_file_code_reasoning
        case_templates: list[dict[str, Any]] = [
            {
                "task_type": "needle_retrieval",
                "needle_count": 1,
                "depths": [0.47],
                "multihop": False,
                "tail_reserve": 256,
                "max_eval_decode_tokens": 48,
            },
            {
                "task_type": "needle_retrieval",
                "needle_count": 4,
                "depths": [0.12, 0.37, 0.63, 0.86],
                "multihop": False,
                "tail_reserve": 320,
                "max_eval_decode_tokens": 64,
            },
            {
                "task_type": "needle_retrieval",
                "needle_count": 8,
                "depths": [0.07, 0.19, 0.31, 0.43, 0.56, 0.68, 0.79, 0.90],
                "multihop": False,
                "tail_reserve": 384,
                "max_eval_decode_tokens": 96,
            },
            {
                "task_type": "multihop_retrieval",
                "needle_count": 3,
                "depths": [0.24, 0.53, 0.78],
                "multihop": True,
                "tail_reserve": 384,
                "max_eval_decode_tokens": 96,
            },
            {
                "task_type": "diffuse_global_aggregation",
                "needle_count": 0,
                "depths": [],
                "multihop": False,
                "tail_reserve": 512,
                "max_eval_decode_tokens": 96,
            },
            {
                "task_type": "multi_file_code_reasoning",
                "needle_count": 0,
                "depths": [],
                "multihop": False,
                "tail_reserve": 512,
                "max_eval_decode_tokens": 96,
            },
        ]

        for seq_len in need_build_buckets:
            b_label = BUCKET_LABELS[seq_len]
            n_cases = len(case_templates)
            prompts_for_tail: list[list[int]] = []
            tail_needs: list[int] = []
            case_records: list[dict[str, Any]] = []

            for c_idx, tmpl in enumerate(case_templates):
                case_seed = EVAL_BASE_SEED + seq_len * 31 + c_idx * 997
                c_rng = random.Random(case_seed)
                t_type = str(tmpl["task_type"])
                n_cnt = int(tmpl["needle_count"])
                tail_res = int(tmpl["tail_reserve"])

                # Rotate starting offset in pool so every case has distinct context ordering
                if t_type in ("needle_retrieval", "multihop_retrieval"):
                    rot = (c_idx * 3) % len(ledger_pool)
                    ep_seq = ledger_pool[rot:] + ledger_pool[:rot]
                    needles, q_str, target_vals = _make_deterministic_needles(
                        rng=c_rng,
                        num_needles=n_cnt,
                        multihop=bool(tmpl["multihop"]),
                    )
                    extra_instr = (
                        ""
                        if bool(tmpl["multihop"])
                        else " Respond concisely with the exact `VAL-XXXXXXXX` identifier(s) in order."
                    )
                    q_toks = _format_followup_turn_tokens(
                        tokenizer,
                        q_str + extra_instr,
                    )
                    # Force concise final response (`to=user<|message|>`) so 48-96 greedy decode tokens
                    # immediately emit the exact retrieved values without spending tokens on long CoT!
                    direct_hdr = [
                        int(t)
                        for t in tokenizer.encode(
                            " to=user<|message|>", add_special_tokens=False
                        )
                    ]
                    q_toks = q_toks + direct_hdr
                    prefix_target = seq_len - len(q_toks) - tail_res
                    prefix_ids, _, act_depths = _assemble_prefix_with_optional_needles(
                        episodes=ep_seq,
                        target_prefix_len=prefix_target,
                        tokenizer=tokenizer,
                        needles=needles,
                        needle_depths=tmpl["depths"],
                    )
                elif t_type == "diffuse_global_aggregation":
                    rot = (c_idx * 2) % len(diffuse_pool)
                    ep_seq = diffuse_pool[rot:] + diffuse_pool[:rot]
                    # Identify chapters that actually fit inside seq_len
                    est_eps = max(2, min(len(ep_seq), seq_len // 2300))
                    used_metas = [ep_seq[i][2] for i in range(est_eps)]
                    target_vals = [str(m["tag_code"]) for m in used_metas[:6]]
                    q_str = (
                        "Summarize the overarching findings across ALL preceding chapters and "
                        "list every chapter's exact `DIGEST-...` audit tag and anomaly count in order."
                    )
                    direct_hdr = [
                        int(t)
                        for t in tokenizer.encode(
                            " to=user<|message|>", add_special_tokens=False
                        )
                    ]
                    q_toks = _format_followup_turn_tokens(tokenizer, q_str) + direct_hdr
                    prefix_target = seq_len - len(q_toks) - tail_res
                    prefix_ids, _, act_depths = _assemble_prefix_with_optional_needles(
                        episodes=ep_seq,
                        target_prefix_len=prefix_target,
                        tokenizer=tokenizer,
                    )
                else:
                    rot = (c_idx * 2) % len(code_pool)
                    ep_seq = code_pool[rot:] + code_pool[:rot]
                    est_eps = max(2, min(len(ep_seq), seq_len // 2300))
                    used_metas = [ep_seq[i][2] for i in range(est_eps)]
                    target_vals = []
                    q_str = _build_tail_synthesis_question(
                        "multi_file_code_synthesis_debug", used_metas
                    )
                    direct_hdr = [
                        int(t)
                        for t in tokenizer.encode(
                            " to=user<|message|>", add_special_tokens=False
                        )
                    ]
                    q_toks = _format_followup_turn_tokens(tokenizer, q_str) + direct_hdr
                    prefix_target = seq_len - len(q_toks) - tail_res
                    prefix_ids, _, act_depths = _assemble_prefix_with_optional_needles(
                        episodes=ep_seq,
                        target_prefix_len=prefix_target,
                        tokenizer=tokenizer,
                    )

                full_prompt_ids = prefix_ids + q_toks
                rem_len = seq_len - len(full_prompt_ids)
                prompts_for_tail.append(full_prompt_ids)
                tail_needs.append(rem_len)
                case_records.append(
                    {
                        "case_id": f"eval_{b_label}_{c_idx:02d}_{t_type}_n{n_cnt}",
                        "bucket_label": b_label,
                        "seq_len": seq_len,
                        "seed": case_seed,
                        "task_type": t_type,
                        "needle_count": n_cnt,
                        "needle_depths": act_depths,
                        "target_values": target_vals,
                        "query_token_start": len(prefix_ids),
                        "answer_token_start": len(full_prompt_ids),
                        "answer_token_end": seq_len,
                        "max_eval_decode_tokens": int(tmpl["max_eval_decode_tokens"]),
                    }
                )

            # Generate deterministic greedy (temperature=0.0) dense-teacher reference continuations!
            # Run 1-2 sequences at a time for 64k/128k so KV cache fits inside 4.24 GiB cleanly.
            sub_batch = 1 if seq_len >= 131072 else (2 if seq_len >= 65536 else 6)
            seq_rows: list[torch.Tensor] = []
            for s0 in range(0, n_cases, sub_batch):
                s1 = min(s0 + sub_batch, n_cases)
                max_p_len = max(len(p) for p in prompts_for_tail[s0:s1])
                avail_toks = max(1, engine.max_model_len - max_p_len)
                max_need = min(avail_toks, max(tail_needs[s0:s1]) + 16)
                outs = engine.generate(
                    prompt_token_ids=prompts_for_tail[s0:s1],
                    max_new_tokens=max_need,
                    min_new_tokens=max_need,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=-1,
                    seed=EVAL_BASE_SEED + seq_len + s0,
                    ignore_eos=True,
                )
                for p_ids, out, rec in zip(
                    prompts_for_tail[s0:s1], outs, case_records[s0:s1]
                ):
                    combined = (p_ids + out.generated_token_ids)[:seq_len]
                    if len(combined) < seq_len:
                        pad_id = int(tokenizer.pad_token_id or 200018)
                        combined.extend([pad_id] * (seq_len - len(combined)))
                    seq_rows.append(torch.tensor(combined, dtype=torch.int32))
                    ans_s = int(rec["answer_token_start"])
                    rec["teacher_reference_preview"] = tokenizer.decode(
                        combined[ans_s : min(seq_len, ans_s + 96)],
                        skip_special_tokens=True,
                    )

            input_tensor = torch.stack(seq_rows, dim=0)
            s_path = eval_dir / f"long_context_eval_{b_label}.pt"
            shard_payload: dict[str, Any] = {
                "schema_version": "1.0",
                "split": "eval",
                "bucket_label": b_label,
                "seq_len": int(seq_len),
                "num_sequences": int(n_cases),
                "total_tokens": int(n_cases * seq_len),
                "seed_namespace": EVAL_BASE_SEED,
                "input_ids": input_tensor,
                "records": case_records,
            }
            _atomic_torch_save(shard_payload, s_path)
            existing_paths.append(s_path)

    all_eval_paths = sorted(
        [eval_dir / f"long_context_eval_{BUCKET_LABELS[b]}.pt" for b in eval_buckets],
        key=lambda p: LABEL_TO_BUCKET_TOKENS_LOCAL(p.stem),
    )
    meta_entries: list[dict[str, Any]] = []
    for p in all_eval_paths:
        data = torch.load(str(p), map_location="cpu", weights_only=True)
        sha = compute_file_sha256(p)
        meta_entries.append(
            {
                "bucket": str(data["bucket_label"]),
                "seq_len": int(data["seq_len"]),
                "num_cases": int(data["num_sequences"]),
                "total_tokens": int(data["total_tokens"]),
                "path": str(p.resolve()),
                "sha256": sha,
                "size_bytes": int(p.stat().st_size),
                "has_cached_teacher_hidden": bool("teacher_window_hidden" in data),
                "task_types": [str(r["task_type"]) for r in data["records"]],
            }
        )
    return meta_entries, all_eval_paths


def LABEL_TO_BUCKET_TOKENS_LOCAL(stem: str) -> int:
    for tok, lbl in BUCKET_LABELS.items():
        if stem.endswith(f"_{lbl}"):
            return tok
    return 0


def generate_self_replay_corpus(
    target_tokens: int = BASE_UNIT_TRAIN_TOKENS,
    shared_cache_dir: str | Path = DEFAULT_SHARED_REPLAY_CACHE_DIR,
    manifest_path: str | Path | None = DEFAULT_MANIFEST_PATH,
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    backend: ReplayBackend = "auto",
    gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    base_seed: int = TRAIN_BASE_SEED,
    build_eval_suite: bool = True,
    cache_eval_teacher_hidden: bool = True,
    resume: bool = True,
    episode_pool_cap: int | None = None,
) -> dict[str, Any]:
    """Generate the balanced 4-family ``8k..128k`` self-replay corpus + held-out eval suite."""
    t_start = time.time()
    cache_root = assert_not_inside_readonly_models(shared_cache_dir)
    train_root = cache_root / "train"
    eval_root = cache_root / "eval"
    train_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    bucket_plan = _compute_scaled_bucket_counts(target_tokens)
    planned_train_tokens = sum(
        sl * cnt for fam_map in bucket_plan.values() for sl, cnt in fam_map.items()
    )

    # Check which family/bucket shards still need generation
    pending_families: list[str] = []
    for fam, b_map in bucket_plan.items():
        for seq_len, count in b_map.items():
            if count <= 0:
                continue
            b_lbl = BUCKET_LABELS[seq_len]
            s_path = train_root / fam / f"bucket_{b_lbl}_shard_000.pt"
            if not (resume and s_path.is_file()):
                pending_families.append(fam)
                break

    eval_paths_missing = False
    if build_eval_suite:
        for b_tok in EVAL_BUCKET_TOKENS:
            p = eval_root / f"long_context_eval_{BUCKET_LABELS[b_tok]}.pt"
            if not (resume and p.is_file()):
                eval_paths_missing = True
                break

    active_backend_name = "vllm_0.28.0_nvfp4_plugin"
    fallback_reason: str | None = None
    vllm_launched_in_this_proc = False

    if pending_families or eval_paths_missing:
        max_needed_len = max(
            [
                sl
                for b_map in bucket_plan.values()
                for sl, c in b_map.items()
                if c > 0
            ]
            + (list(EVAL_BUCKET_TOKENS) if build_eval_suite else [8192])
        )
        with SelfReplayEngine(
            checkpoint_dir=checkpoint_dir,
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max(32768, max_needed_len + 256),
            max_num_seqs=48,
        ) as engine:
            vllm_launched_in_this_proc = engine.active_backend == "vllm"
            active_backend_name = (
                "vllm_0.28.0_nvfp4_plugin"
                if engine.active_backend == "vllm"
                else "pytorch_nvfp4"
            )
            fallback_reason = engine.fallback_reason
            tokenizer = engine.tokenizer

            for fam_idx, (fam, b_map) in enumerate(bucket_plan.items()):
                fam_dir = train_root / fam
                fam_dir.mkdir(parents=True, exist_ok=True)
                fam_seed = base_seed + (fam_idx + 1) * 1_000_000

                missing_buckets = [
                    (sl, cnt)
                    for sl, cnt in sorted(b_map.items())
                    if cnt > 0
                    and not (
                        resume
                        and (fam_dir / f"bucket_{BUCKET_LABELS[sl]}_shard_000.pt").is_file()
                    )
                ]
                if not missing_buckets:
                    continue

                fam_tokens_needed = sum(sl * cnt for sl, cnt in missing_buckets)
                est_tokens_per_ep = 2150
                num_episodes = max(
                    sum(cnt for _, cnt in missing_buckets) * 3,
                    math.ceil(fam_tokens_needed / float(est_tokens_per_ep)) + 6,
                )
                if episode_pool_cap is not None and episode_pool_cap > 0:
                    # Keep >= 64 unique ~2.3k-token episodes (>145k tokens > 128k) so no single
                    # trajectory ever repeats an episode internally, while bounding generation time!
                    min_no_intra_repeat = math.ceil(
                        max(sl for sl, _ in missing_buckets) / float(est_tokens_per_ep)
                    ) + 4
                    num_episodes = min(
                        num_episodes, max(min_no_intra_repeat, int(episode_pool_cap))
                    )
                print(
                    f"[Task6 Self-Replay] Generating {num_episodes} unique episodes for family={fam} "
                    f"(target={fam_tokens_needed:,} tokens)...",
                    flush=True,
                )
                ep_pool = _generate_episode_pool(
                    engine=engine,
                    family=fam,
                    num_episodes=num_episodes,
                    base_seed=fam_seed,
                    batch_size=32,
                    min_new_tokens=1950,
                    max_new_tokens=2600,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
                ep_cursor = 0

                for seq_len, count in missing_buckets:
                    b_lbl = BUCKET_LABELS[seq_len]
                    tail_gen_budget = 640 if seq_len >= 16384 else 512
                    tail_prompts: list[list[int]] = []
                    prefix_masks: list[list[int]] = []
                    seq_records: list[dict[str, Any]] = []

                    for s_i in range(count):
                        seq_seed = fam_seed + seq_len * 17 + s_i * 131
                        s_rng = random.Random(seq_seed)

                        # Consume shuffled non-repeating episodes per trajectory so every sequence
                        # has a distinct episode combination and zero intra-sequence repetition!
                        chosen_eps: list[tuple[list[int], list[int], dict[str, Any]]] = []
                        acc_toks = 0
                        target_pref_approx = seq_len - tail_gen_budget - 192
                        if ep_cursor + math.ceil(target_pref_approx / 2000.0) <= len(ep_pool):
                            while acc_toks < target_pref_approx:
                                ep = ep_pool[ep_cursor]
                                ep_cursor += 1
                                chosen_eps.append(ep)
                                acc_toks += len(ep[0]) + len(ep[1])
                        else:
                            perm_indices = list(range(len(ep_pool)))
                            s_rng.shuffle(perm_indices)
                            for p_i in perm_indices:
                                ep = ep_pool[p_i]
                                chosen_eps.append(ep)
                                acc_toks += len(ep[0]) + len(ep[1])
                                if acc_toks >= target_pref_approx:
                                    break

                        needles = None
                        needle_q = None
                        n_cnt = 0
                        is_mhop = False
                        target_vals: list[str] = []
                        if fam == "multi_needle_multihop_qa":
                            variant = s_i % 4
                            if variant == 0:
                                n_cnt, is_mhop = 1, False
                            elif variant == 1:
                                n_cnt, is_mhop = 4, False
                            elif variant == 2:
                                n_cnt, is_mhop = 8, False
                            else:
                                n_cnt, is_mhop = 3, True
                            needles, needle_q, target_vals = _make_deterministic_needles(
                                rng=s_rng,
                                num_needles=n_cnt,
                                multihop=is_mhop,
                            )

                        q_text = _build_tail_synthesis_question(
                            family=fam,
                            episode_metas=[e[2] for e in chosen_eps],
                            needle_question=needle_q,
                        )
                        q_toks = _format_followup_turn_tokens(tokenizer, q_text)
                        pref_target = seq_len - len(q_toks) - tail_gen_budget

                        pref_ids, pref_mask, act_depths = _assemble_prefix_with_optional_needles(
                            episodes=chosen_eps,
                            target_prefix_len=pref_target,
                            tokenizer=tokenizer,
                            needles=needles,
                        )
                        full_p = pref_ids + q_toks
                        full_m = pref_mask + ([0] * len(q_toks))
                        tail_prompts.append(full_p)
                        prefix_masks.append(full_m)
                        seq_records.append(
                            {
                                "seq_id": f"train_{fam}_{b_lbl}_{s_i:03d}",
                                "family": fam,
                                "bucket_label": b_lbl,
                                "bucket_tokens": int(seq_len),
                                "seed": int(seq_seed),
                                "num_episodes": len(chosen_eps),
                                "tail_query_start": len(pref_ids),
                                "tail_answer_start": len(full_p),
                                "needle_count": int(n_cnt),
                                "is_multihop": bool(is_mhop),
                                "needle_depths": act_depths,
                                "target_values": target_vals,
                            }
                        )

                    # Run true full-context (8k/16k/32k/64k/128k) tail synthesis generation!
                    sub_bsz = (
                        1
                        if seq_len >= 131072
                        else (2 if seq_len >= 65536 else (6 if seq_len >= 32768 else 16))
                    )
                    rows_ids: list[torch.Tensor] = []
                    rows_mask: list[torch.Tensor] = []
                    tail_starts: list[int] = []
                    total_self_gen = 0

                    print(
                        f"[Task6 Self-Replay] Synthesizing full-context tails for {fam} [{b_lbl}] "
                        f"({count} x {seq_len:,} tokens)...",
                        flush=True,
                    )
                    for c0 in range(0, count, sub_bsz):
                        c1 = min(c0 + sub_bsz, count)
                        max_p_len = max(len(p) for p in tail_prompts[c0:c1])
                        avail_toks = max(1, engine.max_model_len - max_p_len)
                        need_toks = min(
                            avail_toks,
                            max(seq_len - len(p) for p in tail_prompts[c0:c1]) + 16,
                        )
                        outs = engine.generate(
                            prompt_token_ids=tail_prompts[c0:c1],
                            max_new_tokens=need_toks,
                            min_new_tokens=need_toks,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            seed=fam_seed + seq_len + c0,
                            ignore_eos=True,
                        )
                        for p_ids, p_mask, out, rec in zip(
                            tail_prompts[c0:c1],
                            prefix_masks[c0:c1],
                            outs,
                            seq_records[c0:c1],
                        ):
                            g_ids = out.generated_token_ids
                            comb_ids = (p_ids + g_ids)[:seq_len]
                            comb_mask = (p_mask + ([1] * len(g_ids)))[:seq_len]
                            if len(comb_ids) < seq_len:
                                pad_len = seq_len - len(comb_ids)
                                pad_id = int(tokenizer.pad_token_id or 200018)
                                comb_ids.extend([pad_id] * pad_len)
                                comb_mask.extend([0] * pad_len)

                            self_gen_cnt = int(sum(comb_mask))
                            total_self_gen += self_gen_cnt
                            rec["self_generated_token_count"] = self_gen_cnt
                            rec["prompt_framing_token_count"] = int(seq_len - self_gen_cnt)
                            rows_ids.append(torch.tensor(comb_ids, dtype=torch.int32))
                            rows_mask.append(torch.tensor(comb_mask, dtype=torch.uint8))
                            tail_starts.append(int(rec["tail_answer_start"]))

                    s_path = fam_dir / f"bucket_{b_lbl}_shard_000.pt"
                    shard_data: dict[str, Any] = {
                        "schema_version": "1.0",
                        "split": "train",
                        "family": fam,
                        "bucket_label": b_lbl,
                        "seq_len": int(seq_len),
                        "num_sequences": int(count),
                        "total_tokens": int(count * seq_len),
                        "self_generated_tokens": int(total_self_gen),
                        "sampling_params": {
                            "temperature": float(temperature),
                            "top_p": float(top_p),
                            "top_k": int(top_k),
                        },
                        "input_ids": torch.stack(rows_ids, dim=0),
                        "loss_mask": torch.stack(rows_mask, dim=0),
                        "tail_eval_start": torch.tensor(tail_starts, dtype=torch.int32),
                        "records": seq_records,
                    }
                    _atomic_torch_save(shard_data, s_path)

            if build_eval_suite:
                print(
                    "[Task6 Self-Replay] Building deterministic held-out evaluation suite (16k/32k/64k/128k)...",
                    flush=True,
                )
                _, _ = _build_held_out_eval_shards(
                    engine=engine,
                    eval_dir=eval_root,
                    eval_buckets=EVAL_BUCKET_TOKENS,
                    resume=resume,
                    episode_pool_cap=episode_pool_cap,
                )

    # After vLLM frees VRAM, populate dense PyTorch NVFP4 teacher hidden windows on eval shards
    eval_meta_list: list[dict[str, Any]] = []
    if build_eval_suite:
        eval_shard_files = [
            eval_root / f"long_context_eval_{BUCKET_LABELS[b]}.pt"
            for b in EVAL_BUCKET_TOKENS
            if (eval_root / f"long_context_eval_{BUCKET_LABELS[b]}.pt").is_file()
        ]
        if cache_eval_teacher_hidden and eval_shard_files:
            needs_teacher = any(
                "teacher_window_hidden"
                not in torch.load(str(p), map_location="cpu", weights_only=True)
                for p in eval_shard_files
            )
            if needs_teacher:
                print(
                    "[Task6 Self-Replay] Caching exact dense-teacher softcap hidden windows for eval shards...",
                    flush=True,
                )
                if vllm_launched_in_this_proc:
                    # Isolate from in-process vLLM's retained ~22 GiB CUDA memory pool!
                    src_root = str(Path(__file__).resolve().parents[2])
                    sub_env = dict(os.environ)
                    prev_py = sub_env.get("PYTHONPATH", "")
                    sub_env["PYTHONPATH"] = (
                        f"{src_root}{os.pathsep}{prev_py}" if prev_py else src_root
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "muse_sparse.replay.generate_trajectories",
                            "--populate-eval-teacher-only",
                            "--shared-cache-dir",
                            str(cache_root),
                            "--checkpoint-dir",
                            str(checkpoint_dir),
                        ],
                        env=sub_env,
                        check=True,
                    )
                else:
                    _populate_eval_teacher_hidden_windows(
                        eval_shard_paths=eval_shard_files,
                        checkpoint_dir=checkpoint_dir,
                        kl_window_tokens=128,
                    )

        for p in eval_shard_files:
            d = torch.load(str(p), map_location="cpu", weights_only=True)
            eval_meta_list.append(
                {
                    "bucket": str(d["bucket_label"]),
                    "seq_len": int(d["seq_len"]),
                    "num_cases": int(d["num_sequences"]),
                    "total_tokens": int(d["total_tokens"]),
                    "path": str(p.resolve()),
                    "sha256": compute_file_sha256(p),
                    "size_bytes": int(p.stat().st_size),
                    "has_cached_teacher_hidden": bool("teacher_window_hidden" in d),
                    "task_types": [str(r["task_type"]) for r in d["records"]],
                }
            )

    # Assemble manifest from all persisted shards on disk
    all_train_shards: list[dict[str, Any]] = []
    families_summary: dict[str, Any] = {}
    buckets_summary: dict[str, dict[str, Any]] = {
        BUCKET_LABELS[sl]: {"seq_len": sl, "num_sequences": 0, "total_tokens": 0, "self_generated_tokens": 0}
        for sl in TRAIN_BUCKET_TOKENS
    }
    total_train_tokens = 0
    total_train_self_gen = 0
    total_train_seqs = 0
    train_seq_hashes: set[str] = set()

    for fam, spec in FAMILY_SPECS.items():
        fam_shards: list[dict[str, Any]] = []
        fam_toks = 0
        fam_self_gen = 0
        fam_seqs = 0
        fam_buckets: dict[str, int] = {}

        for seq_len in TRAIN_BUCKET_TOKENS:
            b_lbl = BUCKET_LABELS[seq_len]
            s_path = train_root / fam / f"bucket_{b_lbl}_shard_000.pt"
            if not s_path.is_file():
                continue
            d = torch.load(str(s_path), map_location="cpu", weights_only=True)
            sha = compute_file_sha256(s_path)
            n_s = int(d["num_sequences"])
            n_t = int(d["total_tokens"])
            n_sg = int(d["self_generated_tokens"])

            ids_np_bytes = d["input_ids"].numpy().tobytes()
            row_stride = len(ids_np_bytes) // max(1, n_s)
            for r_i in range(n_s):
                rh = hashlib.sha256(
                    ids_np_bytes[r_i * row_stride : (r_i + 1) * row_stride]
                ).hexdigest()
                train_seq_hashes.add(rh)

            entry = {
                "shard_id": f"{fam}_{b_lbl}_000",
                "split": "train",
                "family": fam,
                "bucket": b_lbl,
                "seq_len": int(seq_len),
                "num_sequences": n_s,
                "total_tokens": n_t,
                "self_generated_tokens": n_sg,
                "path": str(s_path.resolve()),
                "sha256": sha,
                "size_bytes": int(s_path.stat().st_size),
            }
            all_train_shards.append(entry)
            fam_shards.append(entry)
            fam_toks += n_t
            fam_self_gen += n_sg
            fam_seqs += n_s
            fam_buckets[b_lbl] = n_t

            buckets_summary[b_lbl]["num_sequences"] += n_s
            buckets_summary[b_lbl]["total_tokens"] += n_t
            buckets_summary[b_lbl]["self_generated_tokens"] += n_sg

        total_train_tokens += fam_toks
        total_train_self_gen += fam_self_gen
        total_train_seqs += fam_seqs
        families_summary[fam] = {
            "description": spec["description"],
            "target_ratio": spec["target_ratio"],
            "actual_ratio": 0.0,
            "num_sequences": fam_seqs,
            "total_tokens": fam_toks,
            "self_generated_tokens": fam_self_gen,
            "self_generated_fraction": round(fam_self_gen / float(max(1, fam_toks)), 6),
            "tokens_by_bucket": fam_buckets,
            "shard_paths": [e["path"] for e in fam_shards],
        }

    for fam_entry in families_summary.values():
        fam_entry["actual_ratio"] = round(
            fam_entry["total_tokens"] / float(max(1, total_train_tokens)), 6
        )

    # Verify zero sequence overlap between train and held-out eval
    eval_seq_hashes: set[str] = set()
    for em in eval_meta_list:
        ed = torch.load(em["path"], map_location="cpu", weights_only=True)
        n_s = int(ed["num_sequences"])
        eb = ed["input_ids"].numpy().tobytes()
        stride = len(eb) // max(1, n_s)
        for r_i in range(n_s):
            eval_seq_hashes.add(
                hashlib.sha256(eb[r_i * stride : (r_i + 1) * stride]).hexdigest()
            )
    train_eval_overlap = len(train_seq_hashes.intersection(eval_seq_hashes))
    eval_total_tokens = sum(int(e["total_tokens"]) for e in eval_meta_list)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "task_id": "6",
        "task_name": "self-replay-trajectory-corpus-and-eval-suite",
        "generator_model": str(Path(checkpoint_dir).resolve()),
        "generator_backend": active_backend_name,
        "fallback_reason": fallback_reason,
        "data_source_policy": "100% self-replay generated directly from frozen Muse-Glimmer-1.5-30B-NVFP4 (zero external datasets)",
        "shared_cache_dir": str(cache_root.resolve()),
        "sampling_params": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
        },
        "train_seed_namespace": int(base_seed),
        "eval_seed_namespace": EVAL_BASE_SEED,
        "planned_target_tokens": int(planned_train_tokens),
        "total_tokens": int(total_train_tokens),
        "total_self_generated_tokens": int(total_train_self_gen),
        "self_generated_token_fraction": round(
            total_train_self_gen / float(max(1, total_train_tokens)), 6
        ),
        "total_sequences": int(total_train_seqs),
        "eval_total_tokens": int(eval_total_tokens),
        "grand_total_tokens_including_eval": int(total_train_tokens + eval_total_tokens),
        "buckets": buckets_summary,
        "families": families_summary,
        "shards": all_train_shards,
        "held_out_eval": {
            "eval_cache_dir": str(eval_root.resolve()),
            "seed_namespace": EVAL_BASE_SEED,
            "buckets": [e["bucket"] for e in eval_meta_list],
            "total_cases": sum(int(e["num_cases"]) for e in eval_meta_list),
            "total_tokens": int(eval_total_tokens),
            "train_eval_sequence_overlap": int(train_eval_overlap),
            "shards": eval_meta_list,
        },
        "generation_elapsed_seconds": round(time.time() - t_start, 2),
    }

    if manifest_path is not None:
        m_path = assert_not_inside_readonly_models(manifest_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def load_replay_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_replay_shard(
    shard_path: str | Path,
    verify_sha256: str | None = None,
) -> dict[str, Any]:
    path = resolve_sparse_cache_path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Self-replay shard missing: {path}")
    if verify_sha256 is not None:
        actual = compute_file_sha256(path)
        if actual != verify_sha256:
            raise ValueError(
                f"SHA256 mismatch on {path}: expected {verify_sha256}, got {actual}"
            )
    return torch.load(str(path), map_location="cpu", weights_only=True)


class SelfReplayShardDataset(Dataset):
    """PyTorch ``Dataset`` over ``configs/self_replay_manifest.json`` for Tasks 7, 8, and 9."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        buckets: Sequence[str] | None = None,
        families: Sequence[str] | None = None,
        verify_checksums: bool = False,
    ) -> None:
        self.manifest = load_replay_manifest(manifest_path)
        allowed_b = {b.lower() for b in buckets} if buckets is not None else None
        allowed_f = set(families) if families is not None else None

        self.items: list[dict[str, Any]] = []
        self._loaded_shards: dict[str, dict[str, Any]] = {}

        for sh in self.manifest["shards"]:
            if allowed_b is not None and str(sh["bucket"]).lower() not in allowed_b:
                continue
            if allowed_f is not None and str(sh["family"]) not in allowed_f:
                continue
            s_path = str(sh["path"])
            data = load_replay_shard(
                s_path,
                verify_sha256=sh["sha256"] if verify_checksums else None,
            )
            self._loaded_shards[s_path] = data
            for row_idx in range(int(data["num_sequences"])):
                self.items.append(
                    {
                        "shard_path": s_path,
                        "row_idx": row_idx,
                        "family": sh["family"],
                        "bucket": sh["bucket"],
                        "seq_len": int(sh["seq_len"]),
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.items[idx]
        sh = self._loaded_shards[meta["shard_path"]]
        r = int(meta["row_idx"])
        return {
            "input_ids": sh["input_ids"][r].long(),
            "loss_mask": sh["loss_mask"][r].bool(),
            "tail_eval_start": int(sh["tail_eval_start"][r].item()),
            "family": meta["family"],
            "bucket": meta["bucket"],
            "seq_len": meta["seq_len"],
            "record": sh["records"][r],
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 100% self-replay long-context corpus & held-out eval suite from Muse-Glimmer-1.5-30B-NVFP4."
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=BASE_UNIT_TRAIN_TOKENS,
        help="Target training self-replay token volume (default: 2,293,760; configurable up to 20M-50M).",
    )
    parser.add_argument(
        "--shared-cache-dir",
        type=str,
        default=str(DEFAULT_SHARED_REPLAY_CACHE_DIR),
        help="Persistent git-ignored shared_cache/replay_cache directory.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to write JSON manifest (pass '' to skip writing manifest).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_NVFP4_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B-NVFP4 checkpoint path.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "vllm", "pytorch"],
        default="auto",
        help="Generation engine backend ('auto' uses vLLM 0.28.0 plugin with PyTorch fallback).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
        help="vLLM GPU memory utilization cap (<= 0.72 so >= 8 GiB VRAM stays free for sibling tasks).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=TRAIN_BASE_SEED)
    parser.add_argument(
        "--no-eval-suite",
        action="store_true",
        help="Skip building held-out evaluation shards.",
    )
    parser.add_argument(
        "--no-eval-teacher-cache",
        action="store_true",
        help="Skip caching dense PyTorch NVFP4 teacher hidden windows in eval shards.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Regenerate shards from scratch instead of resuming completed shards.",
    )
    parser.add_argument(
        "--episode-pool-cap",
        type=int,
        default=None,
        help="Optional per-family unique episode pool cap (>=65 guarantees zero intra-128k repetition).",
    )
    parser.add_argument(
        "--populate-eval-teacher-only",
        action="store_true",
        help="Internal isolated subprocess entrypoint: only populate teacher_window_hidden on eval shards.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.populate_eval_teacher_only:
        eval_root = assert_not_inside_readonly_models(args.shared_cache_dir) / "eval"
        eval_files = [
            eval_root / f"long_context_eval_{BUCKET_LABELS[b]}.pt"
            for b in EVAL_BUCKET_TOKENS
            if (eval_root / f"long_context_eval_{BUCKET_LABELS[b]}.pt").is_file()
        ]
        _populate_eval_teacher_hidden_windows(
            eval_shard_paths=eval_files,
            checkpoint_dir=args.checkpoint_dir,
            kl_window_tokens=128,
        )
        return
    m_path = args.manifest_path if args.manifest_path else None
    manifest = generate_self_replay_corpus(
        target_tokens=args.target_tokens,
        shared_cache_dir=args.shared_cache_dir,
        manifest_path=m_path,
        checkpoint_dir=args.checkpoint_dir,
        backend=args.backend,  # type: ignore[arg-type]
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        base_seed=args.seed,
        build_eval_suite=not args.no_eval_suite,
        cache_eval_teacher_hidden=not args.no_eval_teacher_cache,
        resume=not args.no_resume,
        episode_pool_cap=args.episode_pool_cap,
    )
    print(
        json.dumps(
            {
                "total_tokens": manifest["total_tokens"],
                "eval_total_tokens": manifest["eval_total_tokens"],
                "grand_total_tokens_including_eval": manifest[
                    "grand_total_tokens_including_eval"
                ],
                "self_generated_token_fraction": manifest[
                    "self_generated_token_fraction"
                ],
                "families": {
                    k: {
                        "total_tokens": v["total_tokens"],
                        "actual_ratio": v["actual_ratio"],
                    }
                    for k, v in manifest["families"].items()
                },
                "train_eval_sequence_overlap": manifest["held_out_eval"][
                    "train_eval_sequence_overlap"
                ],
                "elapsed_seconds": manifest["generation_elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
