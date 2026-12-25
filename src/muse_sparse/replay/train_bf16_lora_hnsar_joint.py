"""Phase-2 Native BF16 13-Layer Global-NoPE QKV(/O) LoRA + H-NSAR Joint Self-Replay Alignment Trainer.

Implements the complete Phase-2 joint alignment pipeline for native BF16 ``Muse-Glimmer-1.5-30B``
within ``<= 72 GiB`` peak VRAM (safe on both A100 80GB and G4 96GB GPUs):

1. **100% Self-Replay Trajectory Generator (Zero External Corpora)**:
   - Runs the frozen BF16 Dense Teacher (``model.set_teacher_mode()`` + ``DynamicCache``) to
     self-generate balanced long-context trajectories across 4 structured families:
     ``uuid_multikey_retrieval`` (dense homogeneous UUID key-value collision stress),
     ``multihop_variable_chain`` (non-monotonic multi-hop pointer tracking),
     ``long_cot_math_code_reasoning`` (multi-step derivations & multi-file debugging), and
     ``diffuse_long_doc_aggregation`` (cross-chapter global synthesis).
   - All filler prose and target retrieval/reasoning continuations are generated strictly by
     the BF16 Dense Teacher itself.

2. **Single-Model Zero-Duplicate-VRAM Joint Alignment Step**:
   - **Teacher Pass** (``set_teacher_mode()``, ``torch.no_grad()``): caches final pre-``lm_head``
     hidden states, per-Global-layer pre-``o_proj`` & post-``o_proj`` dense attention outputs,
     and exact GQA-group-max block-64 oracle attention mass distributions ``p_oracle_blk64``.
   - **Student Pass** (``set_student_mode()``, per-layer ``use_reentrant=False`` checkpointing,
     multi-budget schedule ``16384 / 8192 / 4096``): jointly optimizes Global-NoPE ``QKV(/O)``
     LoRA + ``H-NSAR`` routers under:
     * Chunked ``512``-token softcapped Full Vocabulary KL (``T = 1.0``, ``< 0.5 GiB`` logits);
     * Layerwise Global-NoPE pre-``o_proj`` & post-``o_proj`` output alignment (``1 - cos + NMSE``);
     * Adaptive Key-Concentration & Router Block-64 KL (``KL(p_oracle_blk64 || p_attngate_blk64)``
       + top-k oracle block probability concentration + direct post-``qk_norm`` block contrast).

3. **Portable BF16 Safetensors Export**:
   - Exports ``global_nope_lora_bf16.safetensors``, ``hnsar_joint_routers_bf16.safetensors``,
     and ``joint_manifest.json`` (SHA256 checksums, zero personal paths) directly consumable by
     ``src/muse_sparse/serving/vllm_plugin.py`` on both NVFP4 and BF16 serving runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

from ..runtime.env import (
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

from safetensors.torch import save_file as save_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import DynamicCache

from ..attention.hnsar_attention import (
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    PrefillBackend,
    _pool_block64_max_min_avg,
    _pool_block64_mean,
    compute_hnsar_budget_plan,
)
from ..runtime.bf16_lora_model import (
    DEFAULT_LORA_TARGET_PROJECTIONS,
    GlobalNoPELoRAConfig,
    MuseGlimmerBF16LoRACausalLM,
    _run_decoder_layer_mlp_residual,
    chunked_softcapped_full_kl_loss,
)
from ..runtime.nvfp4_model import load_tokenizer
from ..runtime.vllm_replay_plugin import sample_top_k_top_p

JOINT_SELF_REPLAY_FAMILIES: tuple[str, ...] = (
    "uuid_multikey_retrieval",
    "multihop_variable_chain",
    "long_cot_math_code_reasoning",
    "diffuse_long_doc_aggregation",
)

DEFAULT_JOINT_BUDGETS: tuple[int, ...] = (16384, 8192, 4096)
DEFAULT_JOINT_REPLAY_DIR: Path = DEFAULT_SPARSE_CACHE_DIR / "bf16_joint_replay"
DEFAULT_JOINT_EXPORT_DIR: Path = DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "bf16_joint_lora_hnsar"
MAX_BF16_JOINT_VRAM_GIB: float = 72.0

_CHRONICLE_DOMAINS: tuple[str, ...] = (
    "distributed consensus ledger and shard lease audit journal",
    "compiler intermediate representation optimization and symbol table trace",
    "high-availability GPU cluster telemetry and fabric health chronicle",
    "storage engine compaction manifest and block checksum verification log",
    "autonomous control plane state machine and fault isolation report",
    "cryptographic key-rotation governance and enclave attestation ledger",
)

_REASONING_TOPICS: tuple[str, ...] = (
    "combinatorial generating functions, recurrence invariants, and modular bounds",
    "lock-free ring buffer memory ordering, ABA hazard diagnosis, and formal invariants",
    "spectral graph conductance, expander mixing bounds, and random walk convergence",
    "SSA dominance frontier construction, phi pruning, and register coalescing bugs",
    "convex duality, min-cost circulation optimality, and strongly polynomial scaling",
    "paged KV block allocator fragmentation bounds, reference counting, and leak recovery",
)

_DIFFUSE_TOPICS: tuple[str, ...] = (
    "multi-region datacenter reliability review across thermal, power, and link telemetry",
    "cross-subsystem compiler benchmark audit spanning vectorization, spills, and cache misses",
    "global edge routing postmortem covering BGP convergence, tail latency, and failover",
    "semiconductor yield excursion dossier tracking overlay drift, etch variance, and binning",
)


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _fsync_replace(tmp_path: Path, target_path: Path) -> None:
    """Flush file descriptor to stable storage before atomic ``os.replace``."""
    with open(tmp_path, "rb") as f_sync:
        os.fsync(f_sync.fileno())
    os.replace(tmp_path, target_path)


def _atomic_write_text(text: str, target_path: Path) -> None:
    out = assert_not_inside_readonly_models(target_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> tuple[str, int]:
    out = assert_not_inside_readonly_models(target_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    _fsync_replace(tmp, out)
    return _compute_file_sha256(out), int(out.stat().st_size)


def _read_vm_uptime_seconds() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except Exception:  # noqa: BLE001
        return None


def _make_deterministic_uuid(rng: random.Random) -> str:
    h = f"{rng.randrange(16**32):032x}"
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}"


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _format_user_turn(tokenizer: Any, prompt: str, reasoning_effort: str = "high") -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
                current_date="2026-12-21",
            )
            return _encode_text(tokenizer, rendered)
        except Exception:  # noqa: BLE001
            pass
    return _encode_text(tokenizer, f"User: {prompt}\nAssistant: ")


@torch.no_grad()
def generate_bf16_teacher_continuation(
    model: MuseGlimmerBF16LoRACausalLM,
    prompt_token_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    min_new_tokens: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 64,
    prefill_chunk_size: int = 2048,
    eos_token_id: int | None = None,
    seed: int = 202625,
) -> list[int]:
    """Generate a continuation strictly from the frozen BF16 Dense Teacher using ``DynamicCache``."""
    if max_new_tokens <= 0:
        return []
    dev = model.device
    ids = torch.tensor(
        [int(t) for t in prompt_token_ids], dtype=torch.long, device=dev
    ).unsqueeze(0)
    prompt_len = int(ids.shape[1])
    if prompt_len == 0:
        raise ValueError("prompt_token_ids must be non-empty.")

    resolved_eos = (
        int(eos_token_id)
        if eos_token_id is not None
        else getattr(model.config, "eos_token_id", None)
    )
    gen_rng = torch.Generator(device=dev)
    gen_rng.manual_seed(int(seed))

    generated: list[int] = []
    with model.teacher_mode():
        cache = DynamicCache(config=model.config)
        # Chunked prefill of prompt[:prompt_len - 1]
        if prompt_len > 1:
            pre_end = prompt_len - 1
            for c0 in range(0, pre_end, int(prefill_chunk_size)):
                c1 = min(c0 + int(prefill_chunk_size), pre_end)
                _ = model.text_model(
                    input_ids=ids[:, c0:c1],
                    past_key_values=cache,
                    use_cache=True,
                )

        cur_tok = ids[:, prompt_len - 1 : prompt_len]
        for step_i in range(int(max_new_tokens)):
            out = model.forward(
                input_ids=cur_tok,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert out.logits is not None
            next_logits = out.logits[:, -1, :].float()
            if resolved_eos is not None and step_i < int(min_new_tokens):
                next_logits[:, int(resolved_eos)] = float("-inf")
            if temperature <= 0.0:
                next_id_t = next_logits.argmax(dim=-1)
            else:
                next_id_t = sample_top_k_top_p(
                    next_logits,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    generator=gen_rng,
                )
            tok_val = int(next_id_t.item())
            generated.append(tok_val)
            if resolved_eos is not None and tok_val == int(resolved_eos):
                break
            cur_tok = next_id_t.view(1, 1)

        del cache
    return generated


@dataclass
class SelfReplaySample:
    """Single 100% BF16 self-replay alignment sequence."""

    sample_id: str
    family: str
    input_ids: torch.Tensor  # [S] int64 CPU
    loss_mask: torch.Tensor  # [S] uint8 CPU (1 on supervised/teacher-generated tokens)
    answer_start: int
    answer_end: int
    metadata: dict[str, Any]

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[0])


class BF16SelfReplayGenerator:
    """100% zero-external-data self-replay trajectory generator backed by frozen BF16 Dense Teacher."""

    def __init__(
        self,
        model: MuseGlimmerBF16LoRACausalLM,
        tokenizer: Any,
        *,
        prefill_chunk_size: int = 2048,
        temperature: float = 0.85,
        top_p: float = 0.95,
        top_k: int = 64,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)

    def _generate_filler_pool(
        self,
        num_passages: int,
        passage_tokens: int,
        seed: int,
    ) -> list[list[int]]:
        """Generate self-replay background technical prose passages directly from BF16 Dense Teacher."""
        passages: list[list[int]] = []
        for idx in range(int(num_passages)):
            dom = _CHRONICLE_DOMAINS[idx % len(_CHRONICLE_DOMAINS)]
            prompt = (
                f"Operational Technical Chronicle Segment #{idx + 1}: Write a dense, self-contained "
                f"engineering log and architectural analysis for a {dom}. Include concrete state "
                f"transitions, metrics, and diagnostic annotations."
            )
            p_ids = _format_user_turn(self.tokenizer, prompt, reasoning_effort="medium")
            gen_ids = generate_bf16_teacher_continuation(
                self.model,
                p_ids,
                max_new_tokens=int(passage_tokens),
                min_new_tokens=max(16, int(passage_tokens * 0.65)),
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                prefill_chunk_size=self.prefill_chunk_size,
                seed=seed + idx * 1009,
            )
            passages.append(gen_ids)
        return passages

    def build_uuid_multikey_sample(
        self,
        sample_idx: int,
        target_seq_len: int,
        *,
        filler_pool: Sequence[Sequence[int]],
        num_target_keys: int = 4,
        num_distractor_keys: int = 64,
        answer_max_tokens: int = 192,
        seed: int = 202601,
    ) -> SelfReplaySample:
        """Build a stratified multi-key/UUID/multi-value collision stress sample with BF16-teacher answer.

        Cycles across 4 complementary long-context retrieval regimes (100% zero external corpora):
        * ``mode 0 (pure_uuid_haystack)``: 100% homogeneous UUID-to-UUID bindings (zero prose filler);
        * ``mode 1 (pure_num_kv_haystack)``: 100% homogeneous word-key-to-7-digit bindings;
        * ``mode 2 (uuid_in_teacher_prose)``: UUID needles embedded in BF16 teacher-generated prose;
        * ``mode 3 (multivalue_in_teacher_prose)``: 4 values bound to 1 key scattered across teacher prose.
        """
        rng = random.Random(int(seed) + sample_idx * 7919)
        sub_modes = (
            "pure_uuid_haystack",
            "pure_num_kv_haystack",
            "uuid_in_teacher_prose",
            "multivalue_in_teacher_prose",
            "multiquery_in_teacher_prose",
        )
        sub_mode = sub_modes[int(sample_idx) % len(sub_modes)]

        _adj = (
            "amber", "brisk", "cobalt", "crimson", "delta", "emerald", "ferric",
            "granite", "helium", "indigo", "jasper", "kinetic", "lunar", "nickel",
            "obsidian", "prism", "quartz", "radiant", "silver", "titanium",
            "umbra", "vector", "xenon", "zenith",
        )
        _noun = (
            "anchor", "beacon", "cipher", "conduit", "engine", "falcon", "glacier",
            "harbor", "kernel", "lantern", "matrix", "nexus", "oracle", "pulsar",
            "quorum", "router", "sentinel", "tensor", "vortex", "warden",
        )

        def _rand_word_key(idx_tag: int) -> str:
            return f"{rng.choice(_adj)}-{rng.choice(_noun)}-{idx_tag:04d}"

        if sub_mode in ("pure_uuid_haystack", "pure_num_kv_haystack"):
            is_uuid = sub_mode == "pure_uuid_haystack"
            n_targets = 2 if int(target_seq_len) >= 4096 else 1
            sample_line = (
                f"One of the special magic UUIDs for {_make_deterministic_uuid(rng)} is: "
                f"{_make_deterministic_uuid(rng)}.\n"
                if is_uuid
                else f"One of the special magic numbers for {_rand_word_key(0)} is: 7654321.\n"
            )
            est_line_toks = max(6, len(_encode_text(self.tokenizer, sample_line)))
            header_text = (
                f"Some special magic {'UUIDs' if is_uuid else 'numbers'} are hidden within the "
                "following registry. Memorize every binding carefully.\n\n"
            )
            target_pairs = [
                (
                    _make_deterministic_uuid(rng) if is_uuid else _rand_word_key(9000 + t_i),
                    _make_deterministic_uuid(rng)
                    if is_uuid
                    else str(rng.randint(1000000, 9999999)),
                )
                for t_i in range(n_targets)
            ]
            keys_str = ", ".join(k for k, _ in target_pairs)
            label_s = "UUIDs" if is_uuid else "numbers"
            query_text = (
                f"\nQuestion: What are the exact special magic {label_s} recorded above for "
                f"{keys_str}? Reply with the exact {label_s} verbatim.\nAnswer: "
            )
            query_ids = _encode_text(self.tokenizer, query_text)
            header_ids = _encode_text(self.tokenizer, header_text)
            prefix_budget = max(128, int(target_seq_len) - len(query_ids) - int(answer_max_tokens))
            n_total_lines = max(
                n_targets + 2,
                (prefix_budget - len(header_ids)) // est_line_toks,
            )
            n_dist = max(2, n_total_lines - n_targets)

            all_lines: list[tuple[str, bool]] = []
            for d_i in range(n_dist):
                dk = _make_deterministic_uuid(rng) if is_uuid else _rand_word_key(d_i)
                dv = (
                    _make_deterministic_uuid(rng)
                    if is_uuid
                    else str(rng.randint(1000000, 9999999))
                )
                all_lines.append(
                    (f"One of the special magic {label_s} for {dk} is: {dv}.\n", False)
                )
            target_lines = [
                (f"One of the special magic {label_s} for {k} is: {v}.\n", True)
                for k, v in target_pairs
            ]
            combined = list(all_lines)
            for ti, t_entry in enumerate(target_lines):
                depth = 0.10 + 0.78 * ((ti + 0.5 + (sample_idx % 3) * 0.08) / float(max(1, len(target_lines))))
                depth = min(0.90, max(0.06, depth))
                ins_idx = min(len(combined), max(1, int(round(depth * len(combined)))))
                combined.insert(ins_idx, t_entry)

            prefix_ids = list(header_ids)
            prefix_mask = [0] * len(prefix_ids)
            needle_positions: list[int] = []
            for line_txt, is_target in combined:
                l_ids = _encode_text(self.tokenizer, line_txt)
                if len(prefix_ids) + len(l_ids) > prefix_budget and not is_target:
                    continue
                if is_target:
                    needle_positions.append(len(prefix_ids))
                prefix_ids.extend(l_ids)
                prefix_mask.extend([0] * len(l_ids))
                if len(prefix_ids) >= prefix_budget:
                    break
            prefix_ids = prefix_ids[:prefix_budget]
            prefix_mask = prefix_mask[:prefix_budget]
        else:
            if sub_mode == "multivalue_in_teacher_prose":
                shared_key = _rand_word_key(sample_idx)
                target_pairs = [
                    (shared_key, str(rng.randint(1000000, 9999999)))
                    for _ in range(int(num_target_keys))
                ]
                target_lines = [
                    (f"One of the special magic numbers for {k} is: {v}.\n", True)
                    for k, v in target_pairs
                ]
                distractor_pairs = [
                    (_rand_word_key(100 + d_i), str(rng.randint(1000000, 9999999)))
                    for d_i in range(max(4, int(num_distractor_keys) // 2))
                ]
                all_lines = [
                    (f"One of the special magic numbers for {k} is: {v}.\n", False)
                    for k, v in distractor_pairs
                ]
                header_text = (
                    "Below is an archival registry containing special magic numbers interleaved "
                    "with technical chronicles. Memorize all values for every key.\n\n"
                )
                query_text = (
                    f"\nQuestion: What are ALL {len(target_pairs)} special magic numbers recorded "
                    f"above for {shared_key}? Provide every exact 7-digit number verbatim.\nAnswer: "
                )
            elif sub_mode == "multiquery_in_teacher_prose":
                target_pairs = [
                    (_rand_word_key(5000 + sample_idx * 10 + t_i), str(rng.randint(1000000, 9999999)))
                    for t_i in range(int(num_target_keys))
                ]
                target_lines = [
                    (f"One of the special magic numbers for {k} is: {v}.\n", True)
                    for k, v in target_pairs
                ]
                distractor_pairs = [
                    (_rand_word_key(200 + d_i), str(rng.randint(1000000, 9999999)))
                    for d_i in range(max(4, int(num_distractor_keys) // 2))
                ]
                all_lines = [
                    (f"One of the special magic numbers for {k} is: {v}.\n", False)
                    for k, v in distractor_pairs
                ]
                header_text = (
                    "Below is an archival registry containing multiple special magic numbers interleaved "
                    "with technical chronicles. Memorize every key-number mapping carefully.\n\n"
                )
                keys_list_str = ", ".join(k for k, _ in target_pairs)
                query_text = (
                    f"\nQuestion: What are the exact special magic numbers recorded above for each of "
                    f"the following keys in order: {keys_list_str}? Provide every exact 7-digit number verbatim.\n"
                    f"Answer: "
                )
            else:
                target_pairs = [
                    (_make_deterministic_uuid(rng), _make_deterministic_uuid(rng))
                    for _ in range(min(3, int(num_target_keys)))
                ]
                distractor_pairs = [
                    (_make_deterministic_uuid(rng), _make_deterministic_uuid(rng))
                    for _ in range(max(4, int(num_distractor_keys) // 2))
                ]
                header_text = (
                    "Below is an archival registry containing special magic UUID key-value bindings "
                    "interleaved with system engineering chronicles. Read carefully and remember "
                    "every exact UUID mapping.\n\n"
                )
                all_lines = [
                    (f"One of the special magic UUIDs for {k} is: {v}.\n", False)
                    for k, v in distractor_pairs
                ]
                target_lines = [
                    (f"One of the special magic UUIDs for {k} is: {v}.\n", True)
                    for k, v in target_pairs
                ]
                keys_list_str = ", ".join(k for k, _ in target_pairs)
                query_text = (
                    f"\nQuestion: What are the exact special magic UUIDs recorded above for each of "
                    f"the following keys in order: {keys_list_str}? Provide every exact UUID verbatim.\n"
                    f"Answer: "
                )

            combined = list(all_lines)
            rng.shuffle(combined)
            for ti, t_entry in enumerate(target_lines):
                depth = 0.08 + 0.82 * (ti + 0.5) / float(max(1, len(target_lines)))
                ins_idx = min(len(combined), max(1, int(round(depth * len(combined)))))
                combined.insert(ins_idx, t_entry)

            query_ids = _encode_text(self.tokenizer, query_text)
            prefix_budget = max(128, int(target_seq_len) - len(query_ids) - int(answer_max_tokens))

            prefix_ids = _encode_text(self.tokenizer, header_text)
            prefix_mask = [0] * len(prefix_ids)
            needle_positions = []

            n_entries = len(combined)
            filler_stride = max(1, n_entries // max(1, len(filler_pool) * 2))
            filler_cursor = sample_idx % max(1, len(filler_pool))
            est_entries_toks = sum(len(_encode_text(self.tokenizer, s)) for s, _ in combined)
            rem_for_filler = max(0, prefix_budget - len(prefix_ids) - est_entries_toks)
            num_filler_slots = max(1, (n_entries + filler_stride - 1) // filler_stride)
            filler_slice_len = rem_for_filler // num_filler_slots

            for idx_e, (line_txt, is_target) in enumerate(combined):
                if is_target:
                    needle_positions.append(len(prefix_ids))
                l_ids = _encode_text(self.tokenizer, line_txt)
                prefix_ids.extend(l_ids)
                prefix_mask.extend([0] * len(l_ids))
                if filler_pool and filler_slice_len > 8 and (idx_e % filler_stride == 0):
                    fp = list(filler_pool[filler_cursor % len(filler_pool)])
                    filler_cursor += 1
                    chunk = fp[:filler_slice_len]
                    prefix_ids.extend(chunk)
                    prefix_mask.extend([1] * len(chunk))

            while filler_pool and len(prefix_ids) < prefix_budget:
                fp = list(filler_pool[filler_cursor % len(filler_pool)])
                filler_cursor += 1
                need = prefix_budget - len(prefix_ids)
                chunk = fp[:need]
                if not chunk:
                    break
                prefix_ids.extend(chunk)
                prefix_mask.extend([1] * len(chunk))

            if len(prefix_ids) > prefix_budget:
                prefix_ids = prefix_ids[:prefix_budget]
                prefix_mask = prefix_mask[:prefix_budget]

        prompt_ids = prefix_ids + query_ids
        q_mask = [1] * len(query_ids)
        prompt_mask = prefix_mask + q_mask
        answer_start = len(prompt_ids)

        # Generate the exact target continuation strictly from the BF16 Dense Teacher!
        gen_answer = generate_bf16_teacher_continuation(
            self.model,
            prompt_ids,
            max_new_tokens=int(answer_max_tokens),
            min_new_tokens=min(24, int(answer_max_tokens)),
            temperature=0.0,  # Greedy exact teacher retrieval continuation
            prefill_chunk_size=self.prefill_chunk_size,
            seed=seed + sample_idx * 97,
        )
        full_ids = (prompt_ids + gen_answer)[: int(target_seq_len)]
        full_mask = (prompt_mask + [1] * len(gen_answer))[: int(target_seq_len)]
        answer_end = len(full_ids)

        return SelfReplaySample(
            sample_id=f"uuid_multikey_{sub_mode}_{target_seq_len}_{sample_idx:04d}",
            family="uuid_multikey_retrieval",
            input_ids=torch.tensor(full_ids, dtype=torch.long),
            loss_mask=torch.tensor(full_mask, dtype=torch.uint8),
            answer_start=int(min(answer_start, answer_end)),
            answer_end=int(answer_end),
            metadata={
                "sub_mode": sub_mode,
                "num_target_keys": len(target_pairs),
                "target_pairs": [[k, v] for k, v in target_pairs],
                "needle_token_positions": needle_positions,
                "needle_block64_indices": sorted({p // 64 for p in needle_positions}),
            },
        )

    def build_multihop_chain_sample(
        self,
        sample_idx: int,
        target_seq_len: int,
        *,
        filler_pool: Sequence[Sequence[int]],
        num_hops: int = 4,
        num_distractor_chains: int = 12,
        answer_max_tokens: int = 160,
        seed: int = 202602,
    ) -> SelfReplaySample:
        """Build a non-monotonic multi-hop variable/pointer chain sample answered by BF16 Teacher."""
        rng = random.Random(int(seed) + sample_idx * 6151)
        nodes = [f"VAR_{h}_{rng.randrange(16**6):06X}" for h in range(int(num_hops) + 1)]
        terminal_uuid = _make_deterministic_uuid(rng)

        chain_stmts: list[tuple[str, bool]] = []
        for h in range(int(num_hops)):
            if h < int(num_hops) - 1:
                chain_stmts.append(
                    (
                        f"[ALIAS_BINDING] Variable {nodes[h]} is assigned the exact value of {nodes[h + 1]}.\n",
                        True,
                    )
                )
            else:
                chain_stmts.append(
                    (
                        f"[TERMINAL_ASSIGNMENT] Variable {nodes[h]} holds immutable payload {terminal_uuid}.\n",
                        True,
                    )
                )
        # Non-monotonic order forces backward + forward cross-block attention hops:
        rng.shuffle(chain_stmts)

        distractors: list[tuple[str, bool]] = []
        for d_i in range(int(num_distractor_chains)):
            d_a = f"DVAR_{d_i:02d}_{rng.randrange(16**5):05X}"
            d_b = f"DVAR_{d_i:02d}_{rng.randrange(16**5):05X}"
            d_val = _make_deterministic_uuid(rng)
            distractors.append(
                (f"[ALIAS_BINDING] Variable {d_a} is assigned the exact value of {d_b}.\n", False)
            )
            distractors.append(
                (f"[TERMINAL_ASSIGNMENT] Variable {d_b} holds immutable payload {d_val}.\n", False)
            )
        rng.shuffle(distractors)

        combined = list(distractors)
        for ti, stmt in enumerate(chain_stmts):
            depth = 0.10 + 0.80 * (ti + 0.5) / float(max(1, len(chain_stmts)))
            pos = min(len(combined), max(1, int(round(depth * len(combined)))))
            combined.insert(pos, stmt)

        query_text = (
            f"\nQuestion: Starting from root variable {nodes[0]}, follow every [ALIAS_BINDING] "
            f"and [TERMINAL_ASSIGNMENT] entry above and state the full chain ending in the final "
            f"immutable UUID payload.\nAnswer: "
        )
        query_ids = _encode_text(self.tokenizer, query_text)
        prefix_budget = max(256, int(target_seq_len) - len(query_ids) - int(answer_max_tokens))

        prefix_ids = _encode_text(
            self.tokenizer,
            "Trace the variable alias bindings embedded inside the systems log below:\n\n",
        )
        prefix_mask = [0] * len(prefix_ids)
        hop_positions: list[int] = []
        filler_cursor = (sample_idx + 3) % max(1, len(filler_pool))
        est_stmt_toks = sum(len(_encode_text(self.tokenizer, s)) for s, _ in combined)
        rem_filler = max(0, prefix_budget - len(prefix_ids) - est_stmt_toks)
        per_slot = rem_filler // max(1, len(combined))

        for line_txt, is_hop in combined:
            if is_hop:
                hop_positions.append(len(prefix_ids))
            l_ids = _encode_text(self.tokenizer, line_txt)
            prefix_ids.extend(l_ids)
            prefix_mask.extend([0] * len(l_ids))
            if filler_pool and per_slot > 8:
                fp = list(filler_pool[filler_cursor % len(filler_pool)])
                filler_cursor += 1
                chunk = fp[:per_slot]
                prefix_ids.extend(chunk)
                prefix_mask.extend([1] * len(chunk))

        while filler_pool and len(prefix_ids) < prefix_budget:
            fp = list(filler_pool[filler_cursor % len(filler_pool)])
            filler_cursor += 1
            chunk = fp[: prefix_budget - len(prefix_ids)]
            if not chunk:
                break
            prefix_ids.extend(chunk)
            prefix_mask.extend([1] * len(chunk))

        prefix_ids = prefix_ids[:prefix_budget]
        prefix_mask = prefix_mask[:prefix_budget]
        prompt_ids = prefix_ids + query_ids
        prompt_mask = prefix_mask + [0] * len(query_ids)
        answer_start = len(prompt_ids)

        gen_answer = generate_bf16_teacher_continuation(
            self.model,
            prompt_ids,
            max_new_tokens=int(answer_max_tokens),
            min_new_tokens=min(24, int(answer_max_tokens)),
            temperature=0.0,
            prefill_chunk_size=self.prefill_chunk_size,
            seed=seed + sample_idx * 131,
        )
        full_ids = (prompt_ids + gen_answer)[: int(target_seq_len)]
        full_mask = (prompt_mask + [1] * len(gen_answer))[: int(target_seq_len)]
        return SelfReplaySample(
            sample_id=f"multihop_chain_{target_seq_len}_{sample_idx:04d}",
            family="multihop_variable_chain",
            input_ids=torch.tensor(full_ids, dtype=torch.long),
            loss_mask=torch.tensor(full_mask, dtype=torch.uint8),
            answer_start=int(min(answer_start, len(full_ids))),
            answer_end=int(len(full_ids)),
            metadata={
                "num_hops": int(num_hops),
                "root_var": nodes[0],
                "terminal_uuid": terminal_uuid,
                "hop_block64_indices": sorted({p // 64 for p in hop_positions}),
            },
        )

    def build_reasoning_or_diffuse_sample(
        self,
        family: str,
        sample_idx: int,
        target_seq_len: int,
        *,
        filler_pool: Sequence[Sequence[int]],
        answer_max_tokens: int = 384,
        seed: int = 202603,
    ) -> SelfReplaySample:
        """Build a pure self-generated long-CoT math/code or diffuse global aggregation sample."""
        rng = random.Random(int(seed) + sample_idx * 4099)
        if family == "long_cot_math_code_reasoning":
            topic = _REASONING_TOPICS[sample_idx % len(_REASONING_TOPICS)]
            a_c, b_c = rng.randint(7, 43), rng.randint(11, 89)
            seed_prompt = (
                f"Deep Technical Derivation #{sample_idx + 1}: Analyze {topic} with parameters "
                f"(p={a_c}, q={b_c}). Provide complete proofs, explicit edge-case verification, "
                f"and clean reference code."
            )
            tail_q = (
                "\nQuestion: Synthesize the central theorems, complexity invariants, and edge-case "
                "fixes from all preceding sections into a concise unified summary.\nAnswer: "
            )
        else:
            topic = _DIFFUSE_TOPICS[sample_idx % len(_DIFFUSE_TOPICS)]
            tag = f"AUDIT-{rng.randrange(1000, 9999)}"
            seed_prompt = (
                f"Global Dossier {tag}: Write an exhaustive multi-subsystem report on {topic} "
                f"containing concrete quantitative findings across every subsystem."
            )
            tail_q = (
                "\nQuestion: Aggregate all quantitative metrics, root causes, and cross-subsystem "
                "dependencies across the entire dossier above without omitting early chapters.\nAnswer: "
            )

        p_ids = _format_user_turn(self.tokenizer, seed_prompt, reasoning_effort="high")
        tail_ids = _encode_text(self.tokenizer, tail_q)
        prefix_budget = max(256, int(target_seq_len) - len(tail_ids) - int(answer_max_tokens))

        prefix_ids = list(p_ids)
        prefix_mask = [0] * len(p_ids)

        # First fresh teacher episode for this topic:
        first_gen = generate_bf16_teacher_continuation(
            self.model,
            p_ids,
            max_new_tokens=min(512, max(64, prefix_budget // 2)),
            min_new_tokens=min(64, max(16, prefix_budget // 4)),
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            prefill_chunk_size=self.prefill_chunk_size,
            seed=seed + sample_idx * 53,
        )
        prefix_ids.extend(first_gen)
        prefix_mask.extend([1] * len(first_gen))

        cursor = sample_idx % max(1, len(filler_pool))
        while filler_pool and len(prefix_ids) < prefix_budget:
            fp = list(filler_pool[cursor % len(filler_pool)])
            cursor += 1
            chunk = fp[: prefix_budget - len(prefix_ids)]
            if not chunk:
                break
            prefix_ids.extend(chunk)
            prefix_mask.extend([1] * len(chunk))

        prefix_ids = prefix_ids[:prefix_budget]
        prefix_mask = prefix_mask[:prefix_budget]
        prompt_ids = prefix_ids + tail_ids
        prompt_mask = prefix_mask + [0] * len(tail_ids)
        answer_start = len(prompt_ids)

        tail_gen = generate_bf16_teacher_continuation(
            self.model,
            prompt_ids,
            max_new_tokens=int(answer_max_tokens),
            min_new_tokens=min(32, int(answer_max_tokens)),
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            prefill_chunk_size=self.prefill_chunk_size,
            seed=seed + sample_idx * 173,
        )
        full_ids = (prompt_ids + tail_gen)[: int(target_seq_len)]
        full_mask = (prompt_mask + [1] * len(tail_gen))[: int(target_seq_len)]
        return SelfReplaySample(
            sample_id=f"{family}_{target_seq_len}_{sample_idx:04d}",
            family=family,
            input_ids=torch.tensor(full_ids, dtype=torch.long),
            loss_mask=torch.tensor(full_mask, dtype=torch.uint8),
            answer_start=int(min(answer_start, len(full_ids))),
            answer_end=int(len(full_ids)),
            metadata={"topic": topic},
        )

    def generate_and_save_corpus(
        self,
        output_dir: str | Path,
        *,
        seq_lens: Sequence[int] = (8192, 16384),
        samples_per_family_per_bucket: int | Sequence[int] = 4,
        filler_passages: int = 8,
        filler_passage_tokens: int = 512,
        seed: int = 202625,
    ) -> dict[str, Any]:
        """Generate balanced 4-family BF16 self-replay shards and persist manifest outside Git."""
        out_root = assert_not_inside_readonly_models(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        if isinstance(samples_per_family_per_bucket, int):
            per_bucket_counts = [int(samples_per_family_per_bucket)] * len(seq_lens)
        else:
            per_bucket_counts = [int(x) for x in samples_per_family_per_bucket]
            if len(per_bucket_counts) == 1:
                per_bucket_counts = per_bucket_counts * len(seq_lens)
            elif len(per_bucket_counts) != len(seq_lens):
                raise ValueError(
                    f"samples_per_family_per_bucket length {len(per_bucket_counts)} "
                    f"does not match seq_lens length {len(seq_lens)}"
                )

        print(
            f"[BF16 Self-Replay] Generating {filler_passages} teacher filler passages "
            f"({filler_passage_tokens} tok each) with frozen BF16 Dense Teacher...",
            flush=True,
        )
        filler_pool = self._generate_filler_pool(
            num_passages=filler_passages,
            passage_tokens=filler_passage_tokens,
            seed=seed,
        )

        shards_meta: list[dict[str, Any]] = []
        total_samples = 0
        total_tokens = 0

        for b_i, s_len in enumerate(seq_lens):
            s_len_i = int(s_len)
            n_per_fam = per_bucket_counts[b_i]
            samples: list[SelfReplaySample] = []
            for fam in JOINT_SELF_REPLAY_FAMILIES:
                for k_i in range(n_per_fam):
                    g_idx = b_i * 100 + k_i
                    if fam == "uuid_multikey_retrieval":
                        n_dist = max(8, min(192, s_len_i // 128))
                        samp = self.build_uuid_multikey_sample(
                            sample_idx=g_idx,
                            target_seq_len=s_len_i,
                            filler_pool=filler_pool,
                            num_target_keys=4,
                            num_distractor_keys=n_dist,
                            answer_max_tokens=min(192, max(32, s_len_i // 16)),
                            seed=seed + 1000,
                        )
                    elif fam == "multihop_variable_chain":
                        n_dch = max(4, min(48, s_len_i // 384))
                        samp = self.build_multihop_chain_sample(
                            sample_idx=g_idx,
                            target_seq_len=s_len_i,
                            filler_pool=filler_pool,
                            num_hops=4,
                            num_distractor_chains=n_dch,
                            answer_max_tokens=min(160, max(32, s_len_i // 16)),
                            seed=seed + 2000,
                        )
                    else:
                        samp = self.build_reasoning_or_diffuse_sample(
                            family=fam,
                            sample_idx=g_idx,
                            target_seq_len=s_len_i,
                            filler_pool=filler_pool,
                            answer_max_tokens=min(384, max(48, s_len_i // 12)),
                            seed=seed + 3000,
                        )
                    samples.append(samp)
                    print(
                        f"[BF16 Self-Replay] Built {samp.sample_id} "
                        f"(len={samp.seq_len}, elapsed={time.time() - t0:.1f}s)",
                        flush=True,
                    )

            max_l = max(s.seq_len for s in samples)
            pad_id = int(getattr(self.model.config, "pad_token_id", 0) or 0)
            ids_mat = torch.full((len(samples), max_l), pad_id, dtype=torch.long)
            mask_mat = torch.zeros((len(samples), max_l), dtype=torch.uint8)
            records: list[dict[str, Any]] = []
            for r_i, s in enumerate(samples):
                ids_mat[r_i, : s.seq_len] = s.input_ids
                mask_mat[r_i, : s.seq_len] = s.loss_mask
                records.append(
                    {
                        "sample_id": s.sample_id,
                        "family": s.family,
                        "seq_len": s.seq_len,
                        "answer_start": s.answer_start,
                        "answer_end": s.answer_end,
                        "metadata": s.metadata,
                    }
                )
                total_tokens += s.seq_len
            total_samples += len(samples)

            shard_name = f"bf16_self_replay_{s_len_i}.pt"
            shard_path = out_root / shard_name
            sha, size_b = _atomic_torch_save(
                {
                    "schema_version": "1.0",
                    "seq_len": s_len_i,
                    "num_sequences": len(samples),
                    "input_ids": ids_mat,
                    "loss_mask": mask_mat,
                    "records": records,
                },
                shard_path,
            )
            shards_meta.append(
                {
                    "file": shard_name,
                    "seq_len": s_len_i,
                    "num_sequences": len(samples),
                    "sha256": sha,
                    "size_bytes": size_b,
                }
            )

        manifest = {
            "schema_version": "1.0",
            "generator": "bf16_dense_teacher_self_replay",
            "families": list(JOINT_SELF_REPLAY_FAMILIES),
            "total_samples": total_samples,
            "total_tokens": total_tokens,
            "shards": shards_meta,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        manifest_path = out_root / "bf16_self_replay_manifest.json"
        _atomic_write_text(json.dumps(manifest, indent=2) + "\n", manifest_path)
        print(
            f"[BF16 Self-Replay] Complete: {total_samples} samples, {total_tokens:,} tokens -> "
            f"{manifest_path}",
            flush=True,
        )
        return manifest


class JointSelfReplayDataset:
    """Lightweight dataset loading Phase-2 BF16 replay shards or direct in-memory tensors."""

    def __init__(self, samples: list[SelfReplaySample]) -> None:
        if not samples:
            raise ValueError("JointSelfReplayDataset requires at least one sample.")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SelfReplaySample:
        return self.samples[idx]

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "JointSelfReplayDataset":
        m_path = Path(manifest_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Replay manifest not found: {m_path}")
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        samples: list[SelfReplaySample] = []
        for s_entry in payload.get("shards", []):
            s_file = m_path.parent / str(s_entry["file"])
            shard = torch.load(str(s_file), map_location="cpu", weights_only=True)
            ids_all: torch.Tensor = shard["input_ids"]
            mask_all: torch.Tensor = shard["loss_mask"]
            for i, rec in enumerate(shard["records"]):
                sl = int(rec["seq_len"])
                samples.append(
                    SelfReplaySample(
                        sample_id=str(rec["sample_id"]),
                        family=str(rec["family"]),
                        input_ids=ids_all[i, :sl].clone(),
                        loss_mask=mask_all[i, :sl].clone(),
                        answer_start=int(rec.get("answer_start", max(0, sl - 128))),
                        answer_end=int(rec.get("answer_end", sl)),
                        metadata=dict(rec.get("metadata", {})),
                    )
                )
        return cls(samples)

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[torch.Tensor],
        *,
        family: str = "synthetic_self_replay",
    ) -> "JointSelfReplayDataset":
        samples: list[SelfReplaySample] = []
        for idx, seq in enumerate(sequences):
            s1d = seq.detach().cpu().reshape(-1).long()
            sl = int(s1d.shape[0])
            samples.append(
                SelfReplaySample(
                    sample_id=f"{family}_{idx:04d}",
                    family=family,
                    input_ids=s1d,
                    loss_mask=torch.ones((sl,), dtype=torch.uint8),
                    answer_start=max(0, sl // 2),
                    answer_end=sl,
                    metadata={},
                )
            )
        return cls(samples)


@dataclass
class DenseTeacherStepTargets:
    """Cached native BF16 Dense Teacher targets for one alignment step (~0.75 GiB at 16k)."""

    supervised_positions: torch.Tensor  # [S_sup] long
    supervised_weights: torch.Tensor | None  # [S_sup] float32 or None
    final_hidden: torch.Tensor  # [B, S_sup, H] bf16
    align_positions: torch.Tensor  # [M_align] long
    qb_sel: torch.Tensor  # [M_qb] long
    qb_weights: torch.Tensor | None  # [M_qb] float32 or None
    pre_o_proj: dict[int, torch.Tensor]  # layer_idx -> [B, M_align, Q_dim] bf16
    post_o_proj: dict[int, torch.Tensor]  # layer_idx -> [B, M_align, H] bf16
    p_oracle_blk64: dict[int, torch.Tensor]  # layer_idx -> [B, H_kv, M_qb, NB] float32
    answer_start: int | None = None
    offloaded_to_cpu: bool = False


@torch.no_grad()
def compute_oracle_block64_attention_mass(
    q_tilde_sub: torch.Tensor,
    k_tilde_full: torch.Tensor,
    gate_sub: torch.Tensor,
    qb_sel: torch.Tensor,
    *,
    block_size: int = 64,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute exact GQA-group-max block-64 oracle attention probability table ``[B, H_kv, M_qb, NB]``.

    Never materializes ``[B, H_q, S, S]``; streams one 64-token query block at a time via BF16/FP32 GEMMs.
    """
    bsz, h_q, _, dim = q_tilde_sub.shape
    _, h_kv, seq_len, _ = k_tilde_full.shape
    grp = h_q // h_kv
    blk = int(block_size)
    nb = (seq_len + blk - 1) // blk
    m_qb = int(qb_sel.numel())
    device = q_tilde_sub.device
    sm_scale = dim**-0.5

    use_bf16 = seq_len >= 2048 and device.type == "cuda"
    mat_dtype = torch.bfloat16 if use_bf16 else torch.float32
    k_mat = k_tilde_full.to(mat_dtype).reshape(bsz * h_kv, seq_len, dim)
    gamma_tok = gate_sub.float().norm(p=2, dim=-1) / math.sqrt(float(dim))  # [B, H_q, T_sub]

    teacher_probs = torch.zeros(
        (bsz, h_kv, m_qb, nb), dtype=torch.float32, device=device
    )
    tok_pos_all = torch.arange(seq_len, device=device)

    cursor = 0
    for m_i, qb in enumerate(qb_sel.tolist()):
        t0 = qb * blk
        t1 = min(seq_len, (qb + 1) * blk)
        tq = t1 - t0
        k_end = t1

        q_m = (
            q_tilde_sub[:, :, cursor : cursor + tq, :]
            .to(mat_dtype)
            .reshape(bsz, h_kv, grp, tq, dim)
            .reshape(bsz * h_kv, grp * tq, dim)
        )
        k_m = k_mat[:, :k_end, :]
        logits = (
            torch.bmm(q_m, k_m.transpose(1, 2))
            .float()
            .view(bsz, h_kv, grp, tq, k_end)
            * sm_scale
        )
        q_pos = tok_pos_all[t0:t1].view(1, 1, 1, tq, 1)
        k_pos = tok_pos_all[:k_end].view(1, 1, 1, 1, k_end)
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
        gamma_m = gamma_tok[:, :, cursor : cursor + tq].view(bsz, h_kv, grp, tq, 1)
        alpha = torch.softmax(logits, dim=-1) * gamma_m
        blk_tok_max = alpha.amax(dim=(2, 3))  # [B, H_kv, k_end]

        n_full_kb = k_end // blk
        if n_full_kb > 0:
            teacher_probs[:, :, m_i, :n_full_kb] = (
                blk_tok_max[:, :, : n_full_kb * blk]
                .view(bsz, h_kv, n_full_kb, blk)
                .amax(dim=-1)
            )
        if k_end % blk != 0:
            teacher_probs[:, :, m_i, n_full_kb] = blk_tok_max[
                :, :, n_full_kb * blk : k_end
            ].amax(dim=-1)
        cursor += tq

    row_sums = teacher_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    return teacher_probs / row_sums


def _select_query_blocks_for_router_loss(
    seq_len: int,
    *,
    block_size: int = 64,
    max_qblocks: int = 24,
    active_budget: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    nb = (int(seq_len) + int(block_size) - 1) // int(block_size)
    if nb <= 1:
        return torch.zeros((1,), dtype=torch.long, device=device)
    # Focus heavily on sparse query blocks beyond active_budget while still covering earlier blocks:
    min_sparse_qb = (
        min(nb - 1, max(1, int(active_budget) // int(block_size)))
        if active_budget is not None and active_budget < seq_len
        else 1
    )
    if nb - min_sparse_qb <= max_qblocks:
        return torch.arange(min_sparse_qb, nb, dtype=torch.long, device=device)
    # Always include the last 4 query blocks (retrieval/answer zone) + stratified span:
    tail_count = min(4, max_qblocks // 2)
    tail_qbs = torch.arange(nb - tail_count, nb, dtype=torch.long, device=device)
    span_count = max(1, max_qblocks - tail_count)
    span_qbs = torch.linspace(
        min_sparse_qb, nb - tail_count - 1, steps=span_count, device=device
    ).round().long()
    return torch.unique(torch.cat([span_qbs, tail_qbs], dim=0), sorted=True)


def _select_positions(
    seq_len: int,
    loss_mask_1d: torch.Tensor | None,
    *,
    max_positions: int,
    prefer_tail_start: int = 0,
    device: torch.device,
) -> torch.Tensor:
    if max_positions <= 0 or max_positions >= seq_len:
        if loss_mask_1d is not None:
            valid = torch.nonzero(loss_mask_1d.to(device=device) > 0, as_tuple=True)[0]
            if valid.numel() >= 8:
                return valid.long()
        return torch.arange(seq_len, device=device, dtype=torch.long)

    start = max(0, min(int(prefer_tail_start), max(0, seq_len - 32)))
    if loss_mask_1d is not None:
        m = loss_mask_1d.to(device=device) > 0
        cand = torch.nonzero(m[start:seq_len], as_tuple=True)[0] + start
        if cand.numel() < 16:
            cand = torch.nonzero(m, as_tuple=True)[0]
        if cand.numel() < 16:
            cand = torch.arange(start, seq_len, device=device, dtype=torch.long)
    else:
        cand = torch.arange(start, seq_len, device=device, dtype=torch.long)

    if cand.numel() <= max_positions:
        return cand.long()
    # Keep the final quarter (answer / retrieval tail) densely + stratified prefix:
    tail_n = min(max_positions // 2, cand.numel())
    head_n = max_positions - tail_n
    head_pool = cand[: cand.numel() - tail_n]
    tail_sel = cand[cand.numel() - tail_n :]
    if head_n > 0 and head_pool.numel() > 0:
        idx = torch.linspace(0, head_pool.numel() - 1, steps=head_n, device=device).round().long()
        head_sel = head_pool[idx]
        return torch.unique(torch.cat([head_sel, tail_sel], dim=0), sorted=True)
    return tail_sel.long()


@torch.no_grad()
def capture_bf16_teacher_targets(
    model: MuseGlimmerBF16LoRACausalLM,
    input_ids_2d: torch.Tensor,
    *,
    loss_mask_1d: torch.Tensor | None = None,
    active_budget: int | None = None,
    max_kl_tokens: int = 2048,
    max_layer_align_tokens: int = 1024,
    max_router_qblocks: int = 24,
    teacher_prefill_chunk_size: int = 4096,
    block_size: int = 64,
    answer_weight_boost: float = 2.0,
    answer_start: int | None = None,
    offload_to_cpu: bool = False,
) -> DenseTeacherStepTargets:
    """Run zero-duplicate-VRAM native BF16 Dense Teacher pass and cache compact supervision targets."""
    dev = model.device
    ids = input_ids_2d.to(device=dev, dtype=torch.long)
    bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])

    sparse_start = (
        min(int(active_budget), max(0, seq_len - 64))
        if active_budget is not None and active_budget < seq_len
        else 0
    )
    sup_pos = _select_positions(
        seq_len,
        loss_mask_1d,
        max_positions=max_kl_tokens,
        prefer_tail_start=sparse_start,
        device=dev,
    )
    align_pos = _select_positions(
        seq_len,
        loss_mask_1d,
        max_positions=max_layer_align_tokens,
        prefer_tail_start=sparse_start,
        device=dev,
    )
    qb_sel = _select_query_blocks_for_router_loss(
        seq_len=seq_len,
        block_size=block_size,
        max_qblocks=max_router_qblocks,
        active_budget=active_budget,
        device=dev,
    )

    # Exact token positions belonging to selected router query blocks `qb_sel`:
    qb_tok_parts: list[torch.Tensor] = []
    for qb in qb_sel.tolist():
        t0 = qb * int(block_size)
        t1 = min(seq_len, (qb + 1) * int(block_size))
        qb_tok_parts.append(torch.arange(t0, t1, device=dev, dtype=torch.long))
    qb_tok_pos = torch.cat(qb_tok_parts, dim=0)

    # Optional answer-zone upweighting so UUID/multi-hop retrieval answers receive strong Full-KL signal:
    sup_weights: torch.Tensor | None = None
    qb_weights: torch.Tensor | None = None
    if answer_start is not None and answer_weight_boost > 1.0:
        w = torch.ones((sup_pos.numel(),), dtype=torch.float32, device=dev)
        w = torch.where(
            sup_pos >= int(answer_start),
            torch.full_like(w, float(answer_weight_boost)),
            w,
        )
        sup_weights = w
        ans_qb_start = max(0, (int(answer_start) - int(block_size)) // int(block_size))
        qw = torch.ones((qb_sel.numel(),), dtype=torch.float32, device=dev)
        qw = torch.where(
            qb_sel >= ans_qb_start,
            torch.full_like(qw, float(max(answer_weight_boost, 3.0))),
            qw,
        )
        qb_weights = qw

    global_layers = model.global_nope_layers
    pre_o_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in global_layers}
    post_o_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in global_layers}
    q_sub_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in global_layers}
    g_sub_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in global_layers}
    k_full_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in global_layers}
    cursor_box = [0]

    handles: list[torch.utils.hooks.RemovableHandle] = []
    h_q = int(model.config.num_attention_heads)
    h_kv = int(model.config.num_key_value_heads)
    head_dim = int(model.config.head_dim)
    scale_f = float(getattr(model.config, "qk_scale_factor", 3.87))

    with model.teacher_mode():
        # Hook both `base_attn` (for q_tilde/k_tilde/gate) and `base_attn.o_proj` (for exact pre/post o_proj):
        for l_idx in global_layers:
            base_attn = model._dense_global_attentions[l_idx]

            def _make_o_hook(lid: int):
                def _o_hook(_mod: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
                    c0 = cursor_box[0]
                    pre_in: torch.Tensor = args[0]
                    c1 = c0 + int(pre_in.shape[1])
                    in_c = (align_pos >= c0) & (align_pos < c1)
                    if bool(in_c.any().item()):
                        rel = (align_pos[in_c] - c0).long()
                        pre_o_chunks[lid].append(pre_in.index_select(1, rel).detach())
                        post_o_chunks[lid].append(output.index_select(1, rel).detach())

                return _o_hook

            def _make_attn_pre_hook(lid: int, attn_m: Any):
                def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    c0 = cursor_box[0]
                    t_c = int(h_in.shape[1])
                    c1 = c0 + t_c
                    # Always capture compact K_tilde [B, H_kv, t_c, D] (`8 MiB` total at 16k):
                    k_raw = attn_m.k_proj(h_in).view(bsz, t_c, h_kv, head_dim).transpose(1, 2)
                    k_full_chunks[lid].append(attn_m.qk_norm(k_raw).detach())
                    # Capture Q_tilde & gate ONLY on `qb_tok_pos` query blocks:
                    in_q = (qb_tok_pos >= c0) & (qb_tok_pos < c1)
                    if bool(in_q.any().item()):
                        rel_q = (qb_tok_pos[in_q] - c0).long()
                        h_sub = h_in.index_select(1, rel_q)
                        tq = int(h_sub.shape[1])
                        q_raw = attn_m.q_proj(h_sub).view(bsz, tq, h_q, head_dim).transpose(1, 2)
                        q_sub_chunks[lid].append((attn_m.qk_norm(q_raw) * scale_f).detach())
                        g_raw = torch.sigmoid(attn_m.gate_proj(h_sub)).view(
                            bsz, tq, h_q, head_dim
                        ).transpose(1, 2)
                        g_sub_chunks[lid].append(g_raw.detach())

                return _pre_hook

            handles.append(base_attn.o_proj.register_forward_hook(_make_o_hook(l_idx)))
            handles.append(
                base_attn.register_forward_pre_hook(
                    _make_attn_pre_hook(l_idx, base_attn), with_kwargs=True
                )
            )

        try:
            final_slices: list[torch.Tensor] = []
            if seq_len <= int(teacher_prefill_chunk_size):
                cursor_box[0] = 0
                out = model.text_model(input_ids=ids, use_cache=False)
                final_slices.append(
                    out.last_hidden_state.index_select(1, sup_pos).detach().clone()
                )
                del out
            else:
                cache = DynamicCache(config=model.config)
                for c0 in range(0, seq_len, int(teacher_prefill_chunk_size)):
                    c1 = min(c0 + int(teacher_prefill_chunk_size), seq_len)
                    cursor_box[0] = c0
                    out = model.text_model(
                        input_ids=ids[:, c0:c1],
                        past_key_values=cache,
                        use_cache=True,
                    )
                    in_sup = (sup_pos >= c0) & (sup_pos < c1)
                    if bool(in_sup.any().item()):
                        rel = (sup_pos[in_sup] - c0).long()
                        final_slices.append(
                            out.last_hidden_state.index_select(1, rel).detach().clone()
                        )
                    del out
                del cache
        finally:
            for h in handles:
                h.remove()

    final_hidden = (
        torch.cat(final_slices, dim=1) if len(final_slices) > 1 else final_slices[0]
    )

    pre_o_by_layer: dict[int, torch.Tensor] = {}
    post_o_by_layer: dict[int, torch.Tensor] = {}
    p_oracle_by_layer: dict[int, torch.Tensor] = {}

    for l_idx in global_layers:
        pre_o_by_layer[l_idx] = (
            torch.cat(pre_o_chunks[l_idx], dim=1)
            if len(pre_o_chunks[l_idx]) > 1
            else pre_o_chunks[l_idx][0]
        )
        post_o_by_layer[l_idx] = (
            torch.cat(post_o_chunks[l_idx], dim=1)
            if len(post_o_chunks[l_idx]) > 1
            else post_o_chunks[l_idx][0]
        )
        q_sub = (
            torch.cat(q_sub_chunks[l_idx], dim=2)
            if len(q_sub_chunks[l_idx]) > 1
            else q_sub_chunks[l_idx][0]
        )
        g_sub = (
            torch.cat(g_sub_chunks[l_idx], dim=2)
            if len(g_sub_chunks[l_idx]) > 1
            else g_sub_chunks[l_idx][0]
        )
        k_full = (
            torch.cat(k_full_chunks[l_idx], dim=2)
            if len(k_full_chunks[l_idx]) > 1
            else k_full_chunks[l_idx][0]
        )
        p_oracle_by_layer[l_idx] = compute_oracle_block64_attention_mass(
            q_tilde_sub=q_sub,
            k_tilde_full=k_full,
            gate_sub=g_sub,
            qb_sel=qb_sel,
            block_size=block_size,
        )
        del q_sub, g_sub, k_full
        pre_o_chunks[l_idx].clear()
        post_o_chunks[l_idx].clear()
        q_sub_chunks[l_idx].clear()
        g_sub_chunks[l_idx].clear()
        k_full_chunks[l_idx].clear()

    if offload_to_cpu:
        final_hidden = final_hidden.detach().cpu()
        pre_o_by_layer = {k: v.detach().cpu() for k, v in pre_o_by_layer.items()}
        post_o_by_layer = {k: v.detach().cpu() for k, v in post_o_by_layer.items()}
        p_oracle_by_layer = {k: v.detach().cpu() for k, v in p_oracle_by_layer.items()}

    return DenseTeacherStepTargets(
        supervised_positions=sup_pos,
        supervised_weights=sup_weights,
        final_hidden=final_hidden,
        align_positions=align_pos,
        qb_sel=qb_sel,
        qb_weights=qb_weights,
        pre_o_proj=pre_o_by_layer,
        post_o_proj=post_o_by_layer,
        p_oracle_blk64=p_oracle_by_layer,
        answer_start=answer_start,
        offloaded_to_cpu=bool(offload_to_cpu),
    )


def _compute_layer_output_alignment_loss(
    pre_o_student: torch.Tensor,
    post_o_student: torch.Tensor,
    pre_o_teacher: torch.Tensor,
    post_o_teacher: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Combined pre-``o_proj`` + post-``o_proj`` cosine + normalized MSE alignment loss."""
    ps = pre_o_student.float()
    pt = pre_o_teacher.float()
    ys = post_o_student.float()
    yt = post_o_teacher.float()

    cos_pre = (1.0 - F.cosine_similarity(ps, pt, dim=-1, eps=eps)).mean()
    nmse_pre = ((ps - pt).pow(2).sum(dim=-1) / (pt.pow(2).sum(dim=-1) + eps)).mean()

    cos_post = (1.0 - F.cosine_similarity(ys, yt, dim=-1, eps=eps)).mean()
    nmse_post = ((ys - yt).pow(2).sum(dim=-1) / (yt.pow(2).sum(dim=-1) + eps)).mean()

    return 0.5 * (cos_pre + nmse_pre) + 0.5 * (cos_post + nmse_post)


def _compute_non_anchor_hard_margin_loss(
    scores_bgmn: torch.Tensor,
    p_ora_bgmn: torch.Tensor,
    eval_blk_bgmn: torch.Tensor,
    qb_w_11m: torch.Tensor,
    *,
    margin: float = 1.5,
    top_pos_k: int = 2,
    hard_neg_k: int = 4,
) -> torch.Tensor:
    """Calibrated non-anchor hard-negative margin separating oracle evidence from top distractors."""
    bsz, h_kv, m_qb, nb = scores_bgmn.shape
    device = scores_bgmn.device
    eval_mask = eval_blk_bgmn.expand(bsz, h_kv, m_qb, nb)
    eval_cnt = eval_mask.sum(dim=-1)  # [B, H_kv, M_qb]
    if int(eval_cnt.max().item()) <= top_pos_k:
        return torch.zeros((), dtype=torch.float32, device=device)

    k_pos = max(1, min(int(top_pos_k), nb))
    ora_masked = p_ora_bgmn.masked_fill(~eval_mask, -1.0)
    pos_idx = torch.topk(ora_masked, k=k_pos, dim=-1).indices  # [B, H_kv, M_qb, k_pos]
    pos_scores = torch.gather(scores_bgmn, dim=-1, index=pos_idx)
    pos_w = torch.gather(p_ora_bgmn, dim=-1, index=pos_idx)
    pos_w = pos_w / pos_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    s_pos = (pos_scores * pos_w).sum(dim=-1)  # [B, H_kv, M_qb]

    # Mask out oracle top-(2*k_pos) blocks so hard negatives are strictly competing distractors:
    k_excl = max(k_pos, min(2 * k_pos, nb - 1))
    excl_idx = torch.topk(ora_masked, k=k_excl, dim=-1).indices
    is_excl = torch.zeros((bsz, h_kv, m_qb, nb), dtype=torch.bool, device=device)
    is_excl.scatter_(-1, excl_idx, True)
    neg_mask = eval_mask & (~is_excl)
    has_neg = neg_mask.any(dim=-1)  # [B, H_kv, M_qb]
    if not bool(has_neg.any().item()):
        return torch.zeros((), dtype=torch.float32, device=device)

    neg_scores = scores_bgmn.masked_fill(~neg_mask, float("-inf"))
    k_neg = max(1, min(int(hard_neg_k), nb))
    top_neg_vals = torch.topk(neg_scores, k=k_neg, dim=-1).values
    fin_neg = torch.isfinite(top_neg_vals)
    safe_neg = torch.where(fin_neg, top_neg_vals, torch.zeros_like(top_neg_vals))
    mean_top_neg = safe_neg.sum(dim=-1) / fin_neg.float().sum(dim=-1).clamp_min(1.0)
    max_neg = safe_neg[..., 0]
    s_neg = 0.5 * max_neg + 0.5 * mean_top_neg

    raw_margin = F.softplus(float(margin) - (s_pos - s_neg))
    valid_pair = has_neg & torch.isfinite(s_pos) & torch.isfinite(s_neg)
    weighted = torch.where(valid_pair, raw_margin * qb_w_11m, torch.zeros_like(raw_margin))
    return weighted.sum() / valid_pair.float().sum().clamp_min(1.0)


def _compute_joint_router_and_concentration_loss(
    core: HNSARCore,
    q_tilde: torch.Tensor,
    k_tilde: torch.Tensor,
    gate_bhsd: torch.Tensor,
    p_oracle_blk64: torch.Tensor,
    qb_sel: torch.Tensor,
    *,
    active_budget: int | None = None,
    qb_weights: torch.Tensor | None = None,
    key_margin_weight: float = 0.0,
    key_margin_value: float = 1.5,
    p16_token_conc_weight: float = 0.0,
    answer_start: int | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute non-anchor differentiable Router Block-64 KL + Adaptive Key-Concentration loss.

    Evaluates all routing & key-concentration terms strictly over **non-anchor competing
    candidate blocks** (excluding always-pinned sink & local-tail blocks whenever non-empty)
    so 100% of gradient capacity separates distant needle blocks from distractor blocks across
    both ``AttnGate`` (Block-64) and ``Quest P=16`` (16-token sub-page) scoring spaces!
    """
    bsz, h_q, seq_len, dim = q_tilde.shape
    h_kv = core.config.num_kv_heads
    grp = h_q // h_kv
    blk = core.config.base_block_size
    nb = (seq_len + blk - 1) // blk
    m_qb = int(qb_sel.numel())
    device = q_tilde.device

    # 1. Differentiable SeerAttention-R AttnGate block-64 scores on `qb_sel`:
    k_gate = core.attn_gate.compute_block64_key_gate(k_tilde)  # [B, H_kv, NB, d_g]
    q_blk_all = _pool_block64_mean(q_tilde, block_size=blk)  # [B, H_q, NB, D]
    q_blk_sel = q_blk_all.index_select(2, qb_sel)  # [B, H_q, M_qb, D]
    q_proj = core.attn_gate.project_queries(q_blk_sel).view(
        bsz, h_kv, grp, m_qb, core.attn_gate.gate_dim
    )
    tok_gamma = gate_bhsd.float().norm(p=2, dim=-1, keepdim=True) / math.sqrt(float(dim))
    blk_gamma = (
        _pool_block64_mean(tok_gamma, block_size=blk).squeeze(-1).index_select(2, qb_sel)
    )
    w_lh = core.attn_gate.q_head_weights().view(1, h_q, 1)
    head_bias = torch.log(w_lh * blk_gamma + 1e-6).view(bsz, h_kv, grp, m_qb, 1)

    group_scores = (
        torch.einsum("bghmf,bgnf->bghmn", q_proj, k_gate.float())
        * core.attn_gate.gate_scale
        + head_bias
    ).amax(dim=2)  # [B, H_kv, M_qb, NB]

    q_idx = qb_sel.view(1, 1, m_qb, 1)
    k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)
    causal_blk = k_idx <= q_idx

    eff_b_for_anc = int(active_budget) if active_budget is not None else seq_len
    sink_blks = 1 if eff_b_for_anc >= 256 else 0
    tail_blks = 7 if eff_b_for_anc >= 4096 else (3 if eff_b_for_anc >= 512 else 1)
    non_anchor_blk = causal_blk & (k_idx >= sink_blks) & (k_idx <= (q_idx - tail_blks))
    has_non_anchor = non_anchor_blk.any(dim=-1, keepdim=True)
    eval_blk = torch.where(has_non_anchor, non_anchor_blk, causal_blk)

    p_ora_masked = torch.where(eval_blk, p_oracle_blk64, torch.zeros_like(p_oracle_blk64))
    p_ora_sum = p_ora_masked.sum(dim=-1, keepdim=True)
    eval_cnt = eval_blk.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_ora = torch.where(
        p_ora_sum > eps,
        p_ora_masked / p_ora_sum.clamp_min(eps),
        torch.where(eval_blk, 1.0 / eval_cnt, torch.zeros_like(p_oracle_blk64)),
    )

    if qb_weights is not None and int(qb_weights.numel()) == m_qb:
        qb_w = (qb_weights.float() / qb_weights.float().mean().clamp_min(1e-6)).view(
            1, 1, m_qb
        )
    else:
        qb_w = torch.ones((1, 1, m_qb), dtype=torch.float32, device=device)

    masked_scores = group_scores.masked_fill(~eval_blk, float("-inf"))
    log_p_router = F.log_softmax(masked_scores, dim=-1)
    safe_log_p_router = torch.where(
        eval_blk, log_p_router, torch.zeros_like(log_p_router)
    )
    safe_log_p_oracle = torch.where(
        eval_blk & (p_ora > 0.0),
        torch.log(p_ora.clamp_min(eps)),
        torch.zeros_like(p_ora),
    )
    router_kl = (
        ((p_ora * (safe_log_p_oracle - safe_log_p_router)).sum(dim=-1) * qb_w)
        .sum(dim=1)
        .mean()
    )

    # 2. Adaptive Key-Concentration Loss on competing non-anchor blocks:
    k_focus = max(
        1,
        min(
            4,
            nb,
            (int(active_budget) // blk) if active_budget is not None else 4,
        ),
    )
    oracle_for_topk = p_ora.masked_fill(~eval_blk, -1.0)
    topk_idx = torch.topk(oracle_for_topk, k=k_focus, dim=-1).indices  # [B, H_kv, M_qb, k_focus]
    p_router = torch.where(eval_blk, log_p_router.exp(), torch.zeros_like(log_p_router))
    gathered_mass = torch.gather(p_router, dim=-1, index=topk_idx).sum(dim=-1)
    mass_conc_loss = (-torch.log(gathered_mass.clamp_min(1e-6)) * qb_w).mean()

    #    (b) Direct post-qk_norm Block-64 AND Page-16 (Quest P=16) contrast so Q/K LoRA sharpens
    #        BOTH vLLM @ 16,384 (Block64) AND vLLM @ 8,192 / 4,096 (Fine16 Quest P=16) routing!
    k_stats = _pool_block64_max_min_avg(k_tilde, block_size=blk)  # [B, H_kv, NB, 3*D]
    k_max_blk = k_stats[..., :dim]
    k_min_blk = k_stats[..., dim : 2 * dim]
    k_avg_blk = k_stats[..., 2 * dim :]
    q_grp = q_blk_sel.view(bsz, h_kv, grp, m_qb, dim)
    q_pos_part = F.relu(q_grp)
    q_neg_part = -F.relu(-q_grp)
    quest_blk = (
        torch.einsum("bghmd,bgnd->bghmn", q_pos_part, k_max_blk)
        + torch.einsum("bghmd,bgnd->bghmn", q_neg_part, k_min_blk)
    )
    avg_blk = torch.einsum("bghmd,bgnd->bghmn", q_grp, k_avg_blk)
    direct_b64_scores = (
        (0.5 * quest_blk + 0.5 * avg_blk) * (dim**-0.5) + head_bias
    ).amax(dim=2)  # [B, H_kv, M_qb, NB]
    log_p_b64 = F.log_softmax(
        direct_b64_scores.masked_fill(~eval_blk, float("-inf")), dim=-1
    )
    safe_log_p_b64 = torch.where(eval_blk, log_p_b64, torch.zeros_like(log_p_b64))
    qk_b64_kl = (
        ((p_ora * (safe_log_p_oracle - safe_log_p_b64)).sum(dim=-1) * qb_w)
        .sum(dim=1)
        .mean()
    )

    p16 = 16
    n_p16_full = seq_len // p16
    if n_p16_full >= 4 and (blk % p16 == 0):
        k_p16 = k_tilde[:, :, : n_p16_full * p16, :].float().view(
            bsz, h_kv, n_p16_full, p16, dim
        )
        k_max16 = k_p16.amax(dim=3)
        k_min16 = k_p16.amin(dim=3)
        if seq_len % p16 != 0:
            k_tail16 = k_tilde[:, :, n_p16_full * p16 :, :].float()
            k_max16 = torch.cat([k_max16, k_tail16.amax(dim=2, keepdim=True)], dim=2)
            k_min16 = torch.cat([k_min16, k_tail16.amin(dim=2, keepdim=True)], dim=2)
        n_p16 = int(k_max16.shape[2])
        q_p16_scores = (
            (
                torch.einsum("bghmd,bgpd->bghmp", q_pos_part, k_max16)
                + torch.einsum("bghmd,bgpd->bghmp", q_neg_part, k_min16)
            )
            * (dim**-0.5)
            + head_bias
        ).amax(dim=2)  # [B, H_kv, M_qb, n_p16]
        pad_p16 = nb * (blk // p16) - n_p16
        if pad_p16 > 0:
            q_p16_scores = F.pad(q_p16_scores, (0, pad_p16), value=float("-inf"))
        direct_p16_blk_scores = q_p16_scores.view(
            bsz, h_kv, m_qb, nb, blk // p16
        ).amax(dim=-1)
        log_p_p16 = F.log_softmax(
            direct_p16_blk_scores.masked_fill(~eval_blk, float("-inf")), dim=-1
        )
        safe_log_p_p16 = torch.where(eval_blk, log_p_p16, torch.zeros_like(log_p_p16))
        qk_p16_kl = (
            ((p_ora * (safe_log_p_oracle - safe_log_p_p16)).sum(dim=-1) * qb_w)
            .sum(dim=1)
            .mean()
        )
        qk_block_kl = 0.5 * qk_b64_kl + 0.5 * qk_p16_kl
    else:
        direct_p16_blk_scores = None
        k_max16 = None
        k_min16 = None
        qk_block_kl = qk_b64_kl

    conc_loss = 0.5 * mass_conc_loss + 0.5 * qk_block_kl

    # 3. Optional Phase-2B Calibrated Non-Anchor Margin Loss (AttnGate + Block-64 + Quest P=16):
    if float(key_margin_weight) > 0.0:
        m_ag = _compute_non_anchor_hard_margin_loss(
            group_scores, p_ora, eval_blk, qb_w, margin=float(key_margin_value)
        )
        m_b64 = _compute_non_anchor_hard_margin_loss(
            direct_b64_scores, p_ora, eval_blk, qb_w, margin=float(key_margin_value)
        )
        if direct_p16_blk_scores is not None:
            m_p16 = _compute_non_anchor_hard_margin_loss(
                direct_p16_blk_scores, p_ora, eval_blk, qb_w, margin=float(key_margin_value)
            )
            margin_term = (m_ag + m_b64 + 2.0 * m_p16) / 4.0
        else:
            margin_term = 0.5 * (m_ag + m_b64)
        conc_loss = conc_loss + float(key_margin_weight) * margin_term

    # 4. Optional Phase-2B Per-Token Decode-Query Quest P=16 Concentration on Question/Answer Zone:
    #    Eliminates the 64-token Q-averaging blur so exact per-token decode queries (`forward_decode_paged`)
    #    sharply separate needle P=16 pages from competing non-anchor distractors!
    if (
        float(p16_token_conc_weight) > 0.0
        and k_max16 is not None
        and k_min16 is not None
        and nb >= 4
    ):
        ans_center = (
            int(answer_start)
            if answer_start is not None
            else max(0, seq_len - 32)
        )
        t_lo = max(0, min(seq_len - 1, ans_center - 16))
        t_hi = min(seq_len, t_lo + 32)
        if t_hi > t_lo:
            q_ans = q_tilde[:, :, t_lo:t_hi, :].float().view(
                bsz, h_kv, grp, t_hi - t_lo, dim
            )
            g_ans = (
                gate_bhsd[:, :, t_lo:t_hi, :].float().norm(p=2, dim=-1)
                / math.sqrt(float(dim))
            )
            ans_hb = torch.log(
                w_lh.view(1, h_q, 1) * g_ans + 1e-6
            ).view(bsz, h_kv, grp, t_hi - t_lo, 1)
            tok_p16 = (
                (
                    torch.einsum("bghmd,bgpd->bghmp", F.relu(q_ans), k_max16)
                    + torch.einsum("bghmd,bgpd->bghmp", -F.relu(-q_ans), k_min16)
                )
                * (dim**-0.5)
                + ans_hb
            ).amax(dim=2)  # [B, H_kv, T_ans, n_p16]
            n_p16_tok = int(tok_p16.shape[-1])
            pad_tok_p16 = nb * (blk // p16) - n_p16_tok
            if pad_tok_p16 > 0:
                tok_p16 = F.pad(tok_p16, (0, pad_tok_p16), value=float("-inf"))
            tok_p16_blk = tok_p16.view(
                bsz, h_kv, t_hi - t_lo, nb, blk // p16
            ).amax(dim=-1)
            # Align with the final selected oracle query block (`m_qb - 1`, covering the answer zone):
            eval_last = eval_blk[:, :, -1:, :].expand(-1, -1, t_hi - t_lo, -1)
            p_ora_last = p_ora[:, :, -1:, :].expand(-1, -1, t_hi - t_lo, -1)
            safe_log_ora_last = safe_log_p_oracle[:, :, -1:, :].expand(
                -1, -1, t_hi - t_lo, -1
            )
            log_p_tok = F.log_softmax(
                tok_p16_blk.masked_fill(~eval_last, float("-inf")), dim=-1
            )
            safe_log_tok = torch.where(eval_last, log_p_tok, torch.zeros_like(log_p_tok))
            tok_p16_kl = (
                (p_ora_last * (safe_log_ora_last - safe_log_tok)).sum(dim=-1).sum(dim=1).mean()
            )
            tok_w_ones = torch.ones((1, 1, t_hi - t_lo), dtype=torch.float32, device=device)
            tok_p16_margin = _compute_non_anchor_hard_margin_loss(
                tok_p16_blk, p_ora_last, eval_last, tok_w_ones, margin=float(key_margin_value)
            )
            conc_loss = conc_loss + float(p16_token_conc_weight) * (
                0.5 * tok_p16_kl + 0.5 * tok_p16_margin
            )

    return router_kl, conc_loss


def forward_bf16_student_joint_losses(
    model: MuseGlimmerBF16LoRACausalLM,
    input_ids_2d: torch.Tensor,
    teacher_targets: DenseTeacherStepTargets,
    *,
    active_budget: int | None = None,
    active_budget_ratio: float | None = None,
    prefill_backend: PrefillBackend | None = None,
    kl_chunk_size: int = 512,
    kl_temperature: float = 1.0,
    kl_beta_reverse: float = 0.0,
    kl_weight: float = 1.0,
    layer_out_weight: float = 0.25,
    router_kl_weight: float = 0.25,
    key_conc_weight: float = 0.15,
    key_margin_weight: float = 0.0,
    key_margin_value: float = 1.5,
    p16_token_conc_weight: float = 0.0,
    freeze_vo_lora: bool = False,
    gradient_checkpointing: bool = True,
    mlp_token_chunk: int = 4096,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run checkpointed 52-layer BF16 Student pass returning joint loss + exact scalar breakdown.

    All per-layer auxiliary losses are returned directly as differentiable scalar outputs of each
    ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` Global layer call — zero
    side-effect hooks and zero extra saved activations across layers.
    """
    dev = model.device
    ids = input_ids_2d.to(device=dev, dtype=torch.long)
    bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])

    model.set_student_mode(
        gradient_checkpointing=gradient_checkpointing,
        lora_enabled=True,
        sparse_enabled=True,
        budget_cap=active_budget,
        budget_ratio=active_budget_ratio,
        prefill_backend=prefill_backend,
    )
    if freeze_vo_lora and model.lora_manager is not None:
        for (_li, _pn), _mod in model.lora_manager.adapters.items():
            if _pn not in ("q_proj", "k_proj"):
                _mod.set_lora_trainable(False)

    with torch.no_grad():
        inputs_embeds = model.text_model.embed_tokens(ids)
        position_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        causal_mask_mapping = model._build_causal_mask_mapping(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=None,
            past_key_values=None,
        )
        position_embeddings = model.text_model.rotary_emb(inputs_embeds, position_ids)

    hidden_states = inputs_embeds
    global_set = set(model.global_nope_layers)
    layer_out_losses: list[torch.Tensor] = []
    router_kl_losses: list[torch.Tensor] = []
    key_conc_losses: list[torch.Tensor] = []

    align_pos = teacher_targets.align_positions
    qb_sel = teacher_targets.qb_sel
    use_cpu_ckpt = bool(
        gradient_checkpointing
        and torch.is_grad_enabled()
        and dev.type == "cuda"
        and seq_len > 32768
    )

    for i in range(int(model.config.num_hidden_layers)):
        layer_i = model.text_model.layers[i]
        l_type = model.config.layer_types[i]
        l_mask = causal_mask_mapping[l_type]
        l_pos_emb = position_embeddings if model.config.layer_rope_theta[i] else None

        if i not in global_set:
            def _swa_layer_fn(
                h_in: torch.Tensor,
                mod: Any = layer_i,
                attn_m: torch.Tensor | None = l_mask,
                p_emb: Any = l_pos_emb,
                c_mlp: int = mlp_token_chunk,
            ) -> torch.Tensor:
                normed = mod.input_layernorm(h_in)
                y_attn, _ = mod.self_attn(
                    hidden_states=normed,
                    position_embeddings=p_emb,
                    attention_mask=attn_m,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
                h_mid = h_in + mod.post_attention_layernorm(y_attn)
                return _run_decoder_layer_mlp_residual(mod, h_mid, mlp_token_chunk=c_mlp)

            if gradient_checkpointing and torch.is_grad_enabled():
                with (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if use_cpu_ckpt
                    else contextlib.nullcontext()
                ):
                    hidden_states = torch_checkpoint(
                        _swa_layer_fn, hidden_states, use_reentrant=False
                    )
            else:
                hidden_states = _swa_layer_fn(hidden_states)
            continue

        # Global NoPE layer with LoRA + H-NSAR + exact checkpoint-safe auxiliary losses:
        sparse_attn = layer_i.self_attn
        if not isinstance(sparse_attn, HNSARGlobalAttention):
            raise RuntimeError(
                f"Expected HNSARGlobalAttention on Global layer {i}, got {type(sparse_attn)}"
            )
        pre_t = teacher_targets.pre_o_proj[i]
        post_t = teacher_targets.post_o_proj[i]
        p_ora = teacher_targets.p_oracle_blk64[i]

        def _global_layer_joint_fn(
            h_in: torch.Tensor,
            mod: Any = layer_i,
            s_attn: HNSARGlobalAttention = sparse_attn,
            pre_tgt: torch.Tensor = pre_t,
            post_tgt: torch.Tensor = post_t,
            oracle_p: torch.Tensor = p_ora,
            c_mlp: int = mlp_token_chunk,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            normed = mod.input_layernorm(h_in)
            q_tilde, k_tilde, v, gate_bhsd, gate_flat = s_attn.project_qkv_and_gate(normed)
            res = s_attn.hnsar.forward_prefill(
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_tilde,
                v_bhsd=v,
                gate_bhsd=gate_bhsd,
                budget_cap=active_budget,
                budget_ratio=active_budget_ratio,
                backend=prefill_backend,
            )
            u_flat = res.u_fused.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
            pre_o = u_flat * gate_flat
            post_o = s_attn.base_attn.o_proj(pre_o)

            l_out = _compute_layer_output_alignment_loss(
                pre_o_student=pre_o.index_select(1, align_pos),
                post_o_student=post_o.index_select(1, align_pos),
                pre_o_teacher=pre_tgt.to(device=dev, non_blocking=True)
                if pre_tgt.device != dev
                else pre_tgt,
                post_o_teacher=post_tgt.to(device=dev, non_blocking=True)
                if post_tgt.device != dev
                else post_tgt,
            )
            l_rkl, l_conc = _compute_joint_router_and_concentration_loss(
                core=s_attn.hnsar,
                q_tilde=q_tilde,
                k_tilde=k_tilde,
                gate_bhsd=gate_bhsd,
                p_oracle_blk64=oracle_p.to(device=dev, non_blocking=True)
                if oracle_p.device != dev
                else oracle_p,
                qb_sel=qb_sel,
                active_budget=active_budget,
                qb_weights=teacher_targets.qb_weights,
                key_margin_weight=key_margin_weight,
                key_margin_value=key_margin_value,
                p16_token_conc_weight=p16_token_conc_weight,
                answer_start=teacher_targets.answer_start,
            )
            h_mid = h_in + mod.post_attention_layernorm(post_o)
            h_out = _run_decoder_layer_mlp_residual(mod, h_mid, mlp_token_chunk=c_mlp)
            return h_out, l_out, l_rkl, l_conc

        if gradient_checkpointing and torch.is_grad_enabled():
            with (
                torch.autograd.graph.save_on_cpu(pin_memory=True)
                if use_cpu_ckpt
                else contextlib.nullcontext()
            ):
                hidden_states, l_out_i, l_rkl_i, l_conc_i = torch_checkpoint(
                    _global_layer_joint_fn, hidden_states, use_reentrant=False
                )
        else:
            hidden_states, l_out_i, l_rkl_i, l_conc_i = _global_layer_joint_fn(
                hidden_states
            )

        layer_out_losses.append(l_out_i)
        router_kl_losses.append(l_rkl_i)
        key_conc_losses.append(l_conc_i)

    sup_student_h = model.text_model.norm(
        hidden_states.index_select(1, teacher_targets.supervised_positions)
    )
    teacher_final_h = (
        teacher_targets.final_hidden.to(device=dev, non_blocking=True)
        if teacher_targets.final_hidden.device != dev
        else teacher_targets.final_hidden
    )
    kl_loss = chunked_softcapped_full_kl_loss(
        student_hidden=sup_student_h,
        teacher_hidden=teacher_final_h,
        lm_head=model.lm_head,
        chunk_size=kl_chunk_size,
        temperature=kl_temperature,
        beta_reverse=kl_beta_reverse,
        token_weights=teacher_targets.supervised_weights,
        output_multiplier=model.output_multiplier,
        final_logit_softcapping=model.final_logit_softcapping,
    )

    mean_layer_out = torch.stack(layer_out_losses).mean()
    mean_router_kl = torch.stack(router_kl_losses).mean()
    mean_key_conc = torch.stack(key_conc_losses).mean()

    total_loss = (
        float(kl_weight) * kl_loss
        + float(layer_out_weight) * mean_layer_out
        + float(router_kl_weight) * mean_router_kl
        + float(key_conc_weight) * mean_key_conc
    )

    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "full_kl_loss": float(kl_loss.detach().item()),
        "layer_out_loss": float(mean_layer_out.detach().item()),
        "router_kl_loss": float(mean_router_kl.detach().item()),
        "key_conc_loss": float(mean_key_conc.detach().item()),
    }
    return total_loss, metrics


def save_hnsar_cores_safetensors(
    cores: nn.ModuleDict,
    output_path: str | Path,
    *,
    stage: str = "phase2_bf16_joint_lora_hnsar",
    storage_dtype: torch.dtype = torch.bfloat16,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ``H-NSAR`` cores to compact BF16 safetensors matching ``weights/hnsar_stage3_routers_bf16.safetensors``."""
    out_path = assert_not_inside_readonly_models(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {
        k: v.detach().to(device="cpu", dtype=storage_dtype).contiguous()
        for k, v in cores.state_dict().items()
    }
    first_core = next(iter(cores.values()))
    assert isinstance(first_core, HNSARCore)
    layer_indices = sorted(int(k) for k in cores.keys())
    num_params = sum(int(t.numel()) for t in tensors.values())

    header_meta: dict[str, str] = {
        "schema_version": "1.0",
        "stage": str(stage),
        "fusion_mode": str(first_core.fusion.fusion_mode),
        "fine16_budget_threshold": str(int(first_core.config.fine16_budget_threshold)),
        "page_continuity_alpha": f"{float(first_core.config.page_continuity_alpha):.4f}",
        "global_layer_indices": json.dumps(layer_indices),
        "num_parameters": str(num_params),
        "storage_dtype": str(storage_dtype).replace("torch.", ""),
    }
    if extra_metadata is not None:
        for k, v in extra_metadata.items():
            header_meta[str(k)] = (
                v if isinstance(v, str) else json.dumps(v, sort_keys=True)
            )

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_safetensors_file(tensors, str(tmp_path), metadata=header_meta)
    _fsync_replace(tmp_path, out_path)

    sha = _compute_file_sha256(out_path)
    size_bytes = int(out_path.stat().st_size)
    return {
        "path": str(out_path.resolve()),
        "sha256": sha,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "num_tensors": len(tensors),
        "num_parameters": num_params,
        "fusion_mode": str(first_core.fusion.fusion_mode),
        "fine16_budget_threshold": int(first_core.config.fine16_budget_threshold),
        "page_continuity_alpha": float(first_core.config.page_continuity_alpha),
        "global_layer_indices": layer_indices,
        "storage_dtype": header_meta["storage_dtype"],
    }


def export_joint_bf16_checkpoints(
    model: MuseGlimmerBF16LoRACausalLM,
    output_dir: str | Path,
    *,
    training_summary: Mapping[str, Any] | None = None,
    lora_filename: str = "global_nope_lora_bf16.safetensors",
    router_filename: str = "hnsar_joint_routers_bf16.safetensors",
    manifest_filename: str = "joint_manifest.json",
) -> dict[str, Any]:
    """Export ``global_nope_lora_bf16.safetensors``, ``hnsar_joint_routers_bf16.safetensors``, & ``joint_manifest.json``."""
    if model.lora_manager is None or model.hnsar_cores is None:
        raise RuntimeError(
            "Both Global-NoPE LoRA and H-NSAR cores must be installed before exporting."
        )
    out_root = assert_not_inside_readonly_models(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    lora_path = out_root / lora_filename
    router_path = out_root / router_filename
    manifest_path = out_root / manifest_filename

    lora_info = model.lora_manager.save_safetensors(
        lora_path, storage_dtype=torch.bfloat16
    )
    router_info = save_hnsar_cores_safetensors(
        model.hnsar_cores, router_path, storage_dtype=torch.bfloat16
    )

    manifest = {
        "schema_version": "1.0",
        "bundle_type": "muse_sparse_phase2_bf16_joint_lora_hnsar",
        "global_layer_indices": list(model.global_nope_layers),
        "lora": {
            "file": lora_filename,
            "sha256": lora_info["sha256"],
            "size_bytes": lora_info["size_bytes"],
            "size_mib": lora_info["size_mib"],
            "num_tensors": lora_info["num_tensors"],
            "num_parameters": lora_info["num_parameters"],
            "rank": lora_info["rank"],
            "alpha": lora_info["alpha"],
            "scaling": lora_info["scaling"],
            "rank_by_projection": lora_info.get("rank_by_projection", {}),
            "alpha_by_projection": lora_info.get("alpha_by_projection", {}),
            "target_projections": lora_info["target_projections"],
            "storage_dtype": lora_info["storage_dtype"],
        },
        "hnsar_routers": {
            "file": router_filename,
            "sha256": router_info["sha256"],
            "size_bytes": router_info["size_bytes"],
            "size_mib": router_info["size_mib"],
            "num_tensors": router_info["num_tensors"],
            "num_parameters": router_info["num_parameters"],
            "fusion_mode": router_info["fusion_mode"],
            "fine16_budget_threshold": router_info["fine16_budget_threshold"],
            "page_continuity_alpha": router_info["page_continuity_alpha"],
            "storage_dtype": router_info["storage_dtype"],
        },
        "total_trainable_parameters": int(
            lora_info["num_parameters"] + router_info["num_parameters"]
        ),
        "training_summary": dict(training_summary) if training_summary else {},
    }
    _atomic_write_text(json.dumps(manifest, indent=2) + "\n", manifest_path)
    return {
        "output_dir": str(out_root.resolve()),
        "lora_path": str(lora_path.resolve()),
        "router_path": str(router_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest": manifest,
    }


@dataclass
class JointTrainConfig:
    """Hyperparameters for Phase-2 BF16 Global-NoPE QKV(/O) LoRA + H-NSAR joint training."""

    num_steps: int = 80
    grad_accum_steps: int = 1
    budgets: tuple[int, ...] = DEFAULT_JOINT_BUDGETS
    lora_lr: float = 1.0e-4
    qk_lora_lr: float | None = None
    vo_lora_lr: float | None = None
    attngate_lr: float = 2.0e-4
    hnsar_lr: float = 3.0e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 8
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 1.0

    # Loss weights:
    kl_chunk_size: int = 512
    kl_temperature: float = 1.0
    kl_beta_reverse: float = 0.0
    kl_weight: float = 1.0
    layer_out_weight: float = 0.25
    router_kl_weight: float = 0.25
    key_conc_weight: float = 0.15
    key_margin_weight: float = 0.0
    key_margin_value: float = 1.5
    p16_token_conc_weight: float = 0.0

    # Memory & supervision caps:
    max_seq_len: int = 16384
    max_kl_tokens: int = 2048
    max_layer_align_tokens: int = 1024
    max_router_qblocks: int = 24
    teacher_prefill_chunk_size: int = 4096
    mlp_token_chunk: int = 4096
    offload_teacher_targets_to_cpu: bool = False
    fine16_budget_threshold: int = 8192
    page_continuity_alpha: float = 0.0
    gradient_checkpointing: bool = True
    prefill_backend: PrefillBackend | None = None
    vram_limit_gib: float = MAX_BF16_JOINT_VRAM_GIB
    max_vm_uptime_hours: float = 0.0
    save_every: int = 20
    log_every: int = 1
    seed: int = 202625


def build_joint_optimizer(
    model: MuseGlimmerBF16LoRACausalLM,
    cfg: JointTrainConfig,
) -> torch.optim.AdamW:
    """Create differential-LR AdamW over Global-NoPE LoRA + H-NSAR parameters (base frozen)."""
    if model.lora_manager is None or model.hnsar_cores is None:
        raise RuntimeError("Install both Global-NoPE LoRA and H-NSAR before building optimizer.")
    model.assert_base_weights_frozen()

    gate_params: list[nn.Parameter] = []
    cmp_fusion_params: list[nn.Parameter] = []
    for core_mod in model.hnsar_cores.values():
        assert isinstance(core_mod, HNSARCore)
        gate_params.extend(list(core_mod.attn_gate.parameters()))
        cmp_fusion_params.extend(list(core_mod.cmp_branch.parameters()))
        cmp_fusion_params.extend(list(core_mod.fusion.parameters()))

    param_groups: list[dict[str, Any]] = []
    use_diff_lora_lr = cfg.qk_lora_lr is not None or cfg.vo_lora_lr is not None
    if use_diff_lora_lr:
        qk_lr = float(cfg.lora_lr if cfg.qk_lora_lr is None else cfg.qk_lora_lr)
        vo_lr = float(cfg.lora_lr if cfg.vo_lora_lr is None else cfg.vo_lora_lr)
        qk_params: list[nn.Parameter] = []
        vo_params: list[nn.Parameter] = []
        for l_idx in model.lora_manager.layer_indices:
            for proj_name in model.lora_manager.config.target_projections:
                mod = model.lora_manager.adapters[(l_idx, proj_name)]
                if proj_name in ("q_proj", "k_proj"):
                    mod.set_lora_trainable(qk_lr > 0.0)
                    if qk_lr > 0.0:
                        qk_params.extend([mod.lora_A, mod.lora_B])
                else:
                    mod.set_lora_trainable(vo_lr > 0.0)
                    if vo_lr > 0.0:
                        vo_params.extend([mod.lora_A, mod.lora_B])
        if qk_params:
            param_groups.append(
                {
                    "name": "global_nope_lora_qk",
                    "params": qk_params,
                    "lr": qk_lr,
                    "base_lr": qk_lr,
                    "weight_decay": float(cfg.weight_decay),
                }
            )
        if vo_params:
            param_groups.append(
                {
                    "name": "global_nope_lora_vo",
                    "params": vo_params,
                    "lr": vo_lr,
                    "base_lr": vo_lr,
                    "weight_decay": float(cfg.weight_decay),
                }
            )
    else:
        lora_params = model.lora_parameters()
        for p in lora_params:
            p.requires_grad_(True)
        param_groups.append(
            {
                "name": "global_nope_lora",
                "params": lora_params,
                "lr": float(cfg.lora_lr),
                "base_lr": float(cfg.lora_lr),
                "weight_decay": float(cfg.weight_decay),
            }
        )

    for p in [*gate_params, *cmp_fusion_params]:
        p.requires_grad_(True)

    param_groups.extend(
        [
            {
                "name": "hnsar_attngate",
                "params": gate_params,
                "lr": float(cfg.attngate_lr),
                "base_lr": float(cfg.attngate_lr),
                "weight_decay": float(cfg.weight_decay),
            },
            {
                "name": "hnsar_cmp_fusion",
                "params": cmp_fusion_params,
                "lr": float(cfg.hnsar_lr),
                "base_lr": float(cfg.hnsar_lr),
                "weight_decay": float(cfg.weight_decay),
            },
        ]
    )
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95))


def _resolve_active_budget_for_sample(
    seq_len: int,
    nominal_budget: int,
) -> int:
    """Keep training strictly in the sparse regime when seq_len > 128."""
    if seq_len > nominal_budget:
        return int(nominal_budget)
    # When testing on shorter synthetic sequences, scale down cleanly to ~50% (aligned to 64):
    if seq_len >= 128:
        return max(64, ((seq_len // 2) // 64) * 64)
    return max(16, seq_len // 2)


class BF16JointLoRAHNSARTrainer:
    """Orchestrates Phase-2 BF16 Global-NoPE QKV(/O) LoRA + H-NSAR joint self-replay training."""

    def __init__(
        self,
        model: MuseGlimmerBF16LoRACausalLM,
        config: JointTrainConfig | None = None,
    ) -> None:
        self.model = model
        self.config = JointTrainConfig() if config is None else config
        self.optimizer = build_joint_optimizer(self.model, self.config)

    def _update_lr(self, step_idx: int) -> float:
        cfg = self.config
        warmup = max(1, min(int(cfg.warmup_steps), max(1, int(cfg.num_steps))))
        if step_idx < warmup:
            mult = float(step_idx + 1) / float(warmup)
        else:
            prog = float(step_idx - warmup) / float(max(1, int(cfg.num_steps) - warmup))
            mult = cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (
                1.0 + math.cos(math.pi * prog)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult
        return mult

    def train_step(
        self,
        samples: Sequence[SelfReplaySample],
        *,
        step_idx: int = 0,
        active_budget: int | None = None,
    ) -> dict[str, Any]:
        """Execute one joint optimizer step over `samples` (zero-duplicate-VRAM teacher -> student)."""
        cfg = self.config
        dev = self.model.device
        t0 = time.time()
        lr_mult = self._update_lr(step_idx)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        self.optimizer.zero_grad(set_to_none=True)
        n_accum = max(1, len(samples))
        agg_metrics = {
            "total_loss": 0.0,
            "full_kl_loss": 0.0,
            "layer_out_loss": 0.0,
            "router_kl_loss": 0.0,
            "key_conc_loss": 0.0,
        }
        budgets_used: list[int] = []

        for micro_i, sample in enumerate(samples):
            raw_ids = sample.input_ids[: int(cfg.max_seq_len)]
            raw_mask = sample.loss_mask[: int(cfg.max_seq_len)]
            seq_len = int(raw_ids.shape[0])
            if cfg.prefill_backend == "flex" and seq_len >= 2048:
                bucket = 16384 if seq_len > 16384 else 2048
                if seq_len % bucket != 0:
                    pad_target = min(int(cfg.max_seq_len), ((seq_len + bucket - 1) // bucket) * bucket)
                    pad_n = pad_target - seq_len
                    if pad_n > 0:
                        pad_id = int(getattr(self.model.config, "pad_token_id", 0) or 0)
                        raw_ids = torch.cat(
                            [raw_ids, torch.full((pad_n,), pad_id, dtype=raw_ids.dtype)], dim=0
                        )
                        raw_mask = torch.cat(
                            [raw_mask, torch.zeros((pad_n,), dtype=raw_mask.dtype)], dim=0
                        )
                        seq_len = int(raw_ids.shape[0])

            nom_b = (
                int(active_budget)
                if active_budget is not None
                else int(cfg.budgets[(step_idx + micro_i) % len(cfg.budgets)])
            )
            eff_b = _resolve_active_budget_for_sample(seq_len, nom_b)
            budgets_used.append(eff_b)

            ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
            use_cpu_offload = bool(cfg.offload_teacher_targets_to_cpu or seq_len > 32768)
            eff_teacher_chunk = min(
                int(cfg.teacher_prefill_chunk_size), 2048 if seq_len > 32768 else 4096
            )
            eff_mlp_chunk = min(
                int(cfg.mlp_token_chunk), 2048 if seq_len > 32768 else int(cfg.mlp_token_chunk)
            )
            teacher_targets = capture_bf16_teacher_targets(
                model=self.model,
                input_ids_2d=ids_2d,
                loss_mask_1d=raw_mask,
                active_budget=eff_b,
                max_kl_tokens=cfg.max_kl_tokens,
                max_layer_align_tokens=cfg.max_layer_align_tokens,
                max_router_qblocks=cfg.max_router_qblocks,
                teacher_prefill_chunk_size=eff_teacher_chunk,
                answer_start=sample.answer_start,
                offload_to_cpu=use_cpu_offload,
            )

            loss_micro, m_micro = forward_bf16_student_joint_losses(
                model=self.model,
                input_ids_2d=ids_2d,
                teacher_targets=teacher_targets,
                active_budget=eff_b,
                prefill_backend=cfg.prefill_backend,
                kl_chunk_size=cfg.kl_chunk_size,
                kl_temperature=cfg.kl_temperature,
                kl_beta_reverse=cfg.kl_beta_reverse,
                kl_weight=cfg.kl_weight,
                layer_out_weight=cfg.layer_out_weight,
                router_kl_weight=cfg.router_kl_weight,
                key_conc_weight=cfg.key_conc_weight,
                key_margin_weight=cfg.key_margin_weight,
                key_margin_value=cfg.key_margin_value,
                p16_token_conc_weight=cfg.p16_token_conc_weight,
                freeze_vo_lora=(
                    cfg.vo_lora_lr is not None and float(cfg.vo_lora_lr) <= 0.0
                ),
                gradient_checkpointing=cfg.gradient_checkpointing,
                mlp_token_chunk=eff_mlp_chunk,
            )
            (loss_micro / float(n_accum)).backward()

            for k in agg_metrics:
                agg_metrics[k] += m_micro[k] / float(n_accum)
            del teacher_targets, loss_micro, ids_2d
            if dev.type == "cuda" and seq_len > 16384:
                torch.cuda.empty_cache()

        trainable = self.model.trainable_parameters()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                trainable, max_norm=float(cfg.max_grad_norm)
            ).item()
        )
        self.optimizer.step()

        peak_vram_gib = 0.0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            peak_vram_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
            if peak_vram_gib > float(cfg.vram_limit_gib):
                raise RuntimeError(
                    f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded limit {cfg.vram_limit_gib:.2f} GiB!"
                )

        return {
            "step": int(step_idx),
            "lr_mult": round(lr_mult, 6),
            "budgets": budgets_used,
            "grad_norm": round(grad_norm, 6),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "elapsed_seconds": round(time.time() - t0, 3),
            **{k: round(v, 6) for k, v in agg_metrics.items()},
        }

    def train(
        self,
        dataset: JointSelfReplayDataset,
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run full multi-budget joint alignment loop with periodic checkpoints & heartbeats."""
        cfg = self.config
        t0 = time.time()
        history: list[dict[str, Any]] = []
        max_peak_vram = 0.0
        n_ds = len(dataset)
        rng = random.Random(int(cfg.seed))
        retrieval_fams = {"uuid_multikey_retrieval", "multihop_variable_chain"}
        ret_idx = [i for i in range(n_ds) if dataset[i].family in retrieval_fams]
        gen_idx = [i for i in range(n_ds) if dataset[i].family not in retrieval_fams]

        def _make_balanced_order() -> list[int]:
            if not ret_idx or not gen_idx:
                arr = list(range(n_ds))
                rng.shuffle(arr)
                return arr
            r_shuf = list(ret_idx)
            g_shuf = list(gen_idx)
            rng.shuffle(r_shuf)
            rng.shuffle(g_shuf)
            merged: list[int] = []
            max_len = max(len(r_shuf), len(g_shuf))
            for k in range(max_len):
                merged.append(r_shuf[k % len(r_shuf)])
                merged.append(g_shuf[k % len(g_shuf)])
            return merged

        order = _make_balanced_order()
        cursor = 0

        for step_idx in range(int(cfg.num_steps)):
            vm_up_s = _read_vm_uptime_seconds()
            if (
                vm_up_s is not None
                and float(cfg.max_vm_uptime_hours) > 0.0
                and (vm_up_s / 3600.0) >= float(cfg.max_vm_uptime_hours)
            ):
                print(
                    f"[BF16 Joint Deadline Guard] VM uptime {vm_up_s / 3600.0:.2f}h reached "
                    f"safety ceiling {cfg.max_vm_uptime_hours:.2f}h at step {step_idx}; "
                    f"saving clean checkpoint and stopping early.",
                    flush=True,
                )
                break

            micro_samples: list[SelfReplaySample] = []
            for _ in range(max(1, int(cfg.grad_accum_steps))):
                if cursor >= len(order):
                    order = _make_balanced_order()
                    cursor = 0
                micro_samples.append(dataset[order[cursor]])
                cursor += 1

            rec = self.train_step(micro_samples, step_idx=step_idx)
            history.append(rec)
            max_peak_vram = max(max_peak_vram, float(rec["peak_vram_gib"]))

            if (step_idx + 1) % max(1, int(cfg.log_every)) == 0 or step_idx == 0:
                print(
                    f"[BF16 Joint Step {step_idx + 1}/{cfg.num_steps}] "
                    f"total={rec['total_loss']:.4f} kl={rec['full_kl_loss']:.4f} "
                    f"out={rec['layer_out_loss']:.4f} rkl={rec['router_kl_loss']:.4f} "
                    f"conc={rec['key_conc_loss']:.4f} gnorm={rec['grad_norm']:.3f} "
                    f"budgets={rec['budgets']} peak_vram={rec['peak_vram_gib']:.2f}GiB",
                    flush=True,
                )

            if (
                output_dir is not None
                and cfg.save_every > 0
                and (step_idx + 1) % int(cfg.save_every) == 0
                and (step_idx + 1) < int(cfg.num_steps)
            ):
                export_joint_bf16_checkpoints(
                    self.model,
                    output_dir,
                    training_summary={
                        "completed_steps": step_idx + 1,
                        "total_planned_steps": int(cfg.num_steps),
                        "budgets": list(cfg.budgets),
                        "last_step": rec,
                        "max_peak_vram_gib": round(max_peak_vram, 3),
                    },
                )
                print(
                    f"[BF16 Joint Checkpoint] Auto-saved intermediate checkpoint at step "
                    f"{step_idx + 1} -> {output_dir}",
                    flush=True,
                )

        summary = {
            "num_steps": int(cfg.num_steps),
            "budgets": list(cfg.budgets),
            "initial_loss": history[0]["total_loss"] if history else 0.0,
            "final_loss": history[-1]["total_loss"] if history else 0.0,
            "initial_kl_loss": history[0]["full_kl_loss"] if history else 0.0,
            "final_kl_loss": history[-1]["full_kl_loss"] if history else 0.0,
            "max_peak_vram_gib": round(max_peak_vram, 3),
            "elapsed_seconds": round(time.time() - t0, 2),
            "history": history,
        }

        export_result: dict[str, Any] | None = None
        if output_dir is not None:
            export_result = export_joint_bf16_checkpoints(
                self.model, output_dir, training_summary=summary
            )
            print(
                f"[BF16 Joint Complete] Exported final checkpoints -> {output_dir}",
                flush=True,
            )

        return {"summary": summary, "export": export_result}


@torch.no_grad()
def _compute_chunked_kl_and_top1_agreement(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    model: MuseGlimmerBF16LoRACausalLM,
    *,
    chunk_size: int = 512,
) -> tuple[float, float, float]:
    """Compute exact chunked softcapped Full-KL, greedy top-1 token agreement %, and output cosine."""
    s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
    t_flat = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    n_tok = int(s_flat.shape[0])
    if n_tok == 0:
        return 0.0, 100.0, 1.0

    cos_val = float(
        F.cosine_similarity(s_flat.float(), t_flat.float(), dim=-1).mean().item()
    )
    total_kl = 0.0
    total_agree = 0
    for start in range(0, n_tok, int(chunk_size)):
        end = min(start + int(chunk_size), n_tok)
        z_t = model.forward_logits_from_hidden(
            t_flat[start:end].unsqueeze(0), chunk_size=chunk_size
        ).squeeze(0).float()
        z_s = model.forward_logits_from_hidden(
            s_flat[start:end].unsqueeze(0), chunk_size=chunk_size
        ).squeeze(0).float()
        log_pt = F.log_softmax(z_t, dim=-1)
        log_ps = F.log_softmax(z_s, dim=-1)
        total_kl += float((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).sum().item())
        total_agree += int((z_t.argmax(dim=-1) == z_s.argmax(dim=-1)).sum().item())
        del z_t, z_s, log_pt, log_ps
    return (
        total_kl / float(n_tok),
        100.0 * float(total_agree) / float(n_tok),
        cos_val,
    )


@torch.no_grad()
def evaluate_bf16_joint_smoke(
    model: MuseGlimmerBF16LoRACausalLM,
    dataset: JointSelfReplayDataset,
    *,
    budgets: Sequence[int] = DEFAULT_JOINT_BUDGETS,
    max_samples: int = 4,
    max_seq_len: int = 16384,
    kl_chunk_size: int = 512,
    prefill_backend: PrefillBackend | None = None,
    baseline_hnsar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate BF16 Dense Teacher vs Phase-2 Joint Sparse Student (and optional Phase-1 baseline) across budgets."""
    dev = model.device
    # Pick stratified samples across all families when available:
    by_fam: dict[str, list[SelfReplaySample]] = {}
    for i in range(len(dataset)):
        s = dataset[i]
        by_fam.setdefault(s.family, []).append(s)
    eval_samples: list[SelfReplaySample] = []
    fams_sorted = sorted(by_fam.keys())
    cursor_f = 0
    while len(eval_samples) < min(int(max_samples), len(dataset)):
        added = False
        for fam in fams_sorted:
            if cursor_f < len(by_fam[fam]) and len(eval_samples) < int(max_samples):
                eval_samples.append(by_fam[fam][cursor_f])
                added = True
        if not added:
            break
        cursor_f += 1

    # Cache BF16 Dense Teacher final hidden states once per sample:
    teacher_hidden_cache: list[tuple[SelfReplaySample, torch.Tensor, int]] = []
    for samp in eval_samples:
        raw_ids = samp.input_ids[: int(max_seq_len)]
        seq_len = int(raw_ids.shape[0])
        ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
        with model.teacher_mode():
            t_out, _ = model.forward_hidden_states(
                input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
            )
        sup_start = max(0, min(samp.answer_start, seq_len - 16))
        teacher_hidden_cache.append((samp, t_out[:, sup_start:, :].detach().cpu(), sup_start))
        del t_out, ids_2d

    def _eval_active_mode(lora_on: bool) -> dict[str, Any]:
        out_by_budget: dict[str, Any] = {}
        for b_cap in budgets:
            kl_vals: list[float] = []
            top1_vals: list[float] = []
            cos_vals: list[float] = []
            fam_kls: dict[str, list[float]] = {}
            for samp, t_sup_cpu, sup_start in teacher_hidden_cache:
                raw_ids = samp.input_ids[: int(max_seq_len)]
                seq_len = int(raw_ids.shape[0])
                eff_b = _resolve_active_budget_for_sample(seq_len, int(b_cap))
                ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                with model.student_mode(
                    gradient_checkpointing=False,
                    lora_enabled=lora_on,
                    sparse_enabled=True,
                    budget_cap=eff_b,
                    prefill_backend=prefill_backend,
                ):
                    s_out, _ = model.forward_hidden_states(
                        input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
                    )
                kl, top1, cos_v = _compute_chunked_kl_and_top1_agreement(
                    student_hidden=s_out[:, sup_start:, :],
                    teacher_hidden=t_sup_cpu.to(device=dev),
                    model=model,
                    chunk_size=kl_chunk_size,
                )
                kl_vals.append(kl)
                top1_vals.append(top1)
                cos_vals.append(cos_v)
                fam_kls.setdefault(samp.family, []).append(kl)
                del s_out, ids_2d

            out_by_budget[str(int(b_cap))] = {
                "num_samples": len(kl_vals),
                "mean_softcapped_full_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
                "max_softcapped_full_kl": round(max(kl_vals) if kl_vals else 0.0, 6),
                "mean_top1_agreement_pct": round(sum(top1_vals) / max(1, len(top1_vals)), 3),
                "mean_hidden_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
                "by_family_kl": {
                    f: round(sum(vs) / max(1, len(vs)), 6)
                    for f, vs in sorted(fam_kls.items())
                },
            }
        return out_by_budget

    joint_res = _eval_active_mode(lora_on=True)
    result: dict[str, Any] = {"budgets": joint_res}

    if baseline_hnsar_path is not None and Path(baseline_hnsar_path).is_file():
        # Temporarily swap in Phase-1 H-NSAR routers with LoRA disabled for exact apples-to-apples delta:
        saved_joint_state = (
            {k: v.detach().cpu().clone() for k, v in model.hnsar_cores.state_dict().items()}
            if model.hnsar_cores is not None
            else None
        )
        try:
            model.install_hnsar(
                hnsar_config=model.hnsar_config,
                checkpoint_path=baseline_hnsar_path,
                activate=False,
            )
            base_res = _eval_active_mode(lora_on=False)
            result["phase1_hnsar_only_budgets"] = base_res
            deltas: dict[str, dict[str, float]] = {}
            for b_key, j_m in joint_res.items():
                if b_key in base_res:
                    b_m = base_res[b_key]
                    b_kl = float(b_m["mean_softcapped_full_kl"])
                    j_kl = float(j_m["mean_softcapped_full_kl"])
                    rel_red = (100.0 * (b_kl - j_kl) / max(1e-8, b_kl)) if b_kl > 0 else 0.0
                    deltas[b_key] = {
                        "kl_delta": round(j_kl - b_kl, 6),
                        "kl_reduction_pct": round(rel_red, 2),
                        "top1_agreement_delta_pct": round(
                            float(j_m["mean_top1_agreement_pct"])
                            - float(b_m["mean_top1_agreement_pct"]),
                            3,
                        ),
                        "hidden_cosine_delta": round(
                            float(j_m["mean_hidden_cosine"])
                            - float(b_m["mean_hidden_cosine"]),
                            6,
                        ),
                    }
            result["phase2_vs_phase1_delta"] = deltas
        finally:
            if saved_joint_state is not None and model.hnsar_cores is not None:
                model.hnsar_cores.load_state_dict(
                    {k: v.to(device=dev) for k, v in saved_joint_state.items()}
                )

    return result


@torch.no_grad()
def _greedy_generate_with_cache(
    model: MuseGlimmerBF16LoRACausalLM,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 44,
    prefill_chunk_size: int = 4096,
) -> list[int]:
    """Greedy decode via ``DynamicCache`` supporting both Dense Teacher and ``HNSARGlobalAttention``."""
    dev = model.device
    ids = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=dev)
    plen = int(ids.shape[1])
    cache = DynamicCache(config=model.config)
    model.release_hnsar_caches()
    try:
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                input_ids=ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
        cur = ids[:, plen - 1 : plen]
        gen: list[int] = []
        eos = getattr(model.config, "eos_token_id", None)
        for _ in range(int(max_new_tokens)):
            out = model.forward(
                input_ids=cur,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert out.logits is not None
            nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
            gen.append(nxt)
            if eos is not None and nxt == int(eos):
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        return gen
    finally:
        del cache
        model.release_hnsar_caches()


def _build_heldout_needle_cases(
    tokenizer: Any,
    *,
    target_tokens: int = 16384,
    cases_per_type: int = 4,
    seed_base: int = 990000,
) -> list[dict[str, Any]]:
    """Build brand-new held-out multi-key UUID, numeric KV, and prose-UUID needle cases."""
    cases: list[dict[str, Any]] = []
    depths = [0.12 + 0.76 * (i / float(max(1, cases_per_type - 1))) for i in range(cases_per_type)]
    if cases_per_type == 1:
        depths = [0.45]

    def _calibrate_lines(sample_line: str, budget_toks: int) -> int:
        l_toks = max(6, len(_encode_text(tokenizer, sample_line)))
        return max(12, budget_toks // l_toks)

    adj = ("amber", "cobalt", "crimson", "delta", "emerald", "ferric", "indigo", "lunar", "obsidian", "prism", "quartz", "silver")
    noun = ("anchor", "beacon", "cipher", "conduit", "falcon", "glacier", "kernel", "lantern", "matrix", "nexus", "oracle", "router")

    body_budget = max(512, int(target_tokens) - 160)
    for kind in ("uuid_haystack", "num_kv_haystack", "uuid_in_prose"):
        for idx in range(int(cases_per_type)):
            rng = random.Random(int(seed_base) + idx * 1337 + hash(kind) % 10000)
            depth = depths[idx % len(depths)]
            if kind == "uuid_haystack":
                s_line = f"One of the special magic UUIDs for {_make_deterministic_uuid(rng)} is: {_make_deterministic_uuid(rng)}.\n"
                n_lines = _calibrate_lines(s_line, body_budget)
                t_idx = max(1, min(n_lines - 2, int(round(depth * n_lines))))
                lines, tk, tv = [], "", ""
                for i in range(n_lines):
                    k, v = _make_deterministic_uuid(rng), _make_deterministic_uuid(rng)
                    lines.append(f"One of the special magic UUIDs for {k} is: {v}.")
                    if i == t_idx:
                        tk, tv = k, v
                prompt = (
                    "Some special magic UUIDs are hidden below. Memorize them.\n\n"
                    + "\n".join(lines)
                    + f"\n\nQuestion: What is the special magic UUID for {tk}? Reply with ONLY the exact UUID.\nAnswer: "
                )
            elif kind == "num_kv_haystack":
                s_line = "One of the special magic numbers for amber-anchor-0001 is: 1234567.\n"
                n_lines = _calibrate_lines(s_line, body_budget)
                t_idx = max(1, min(n_lines - 2, int(round(depth * n_lines))))
                lines, tk, tv = [], "", ""
                for i in range(n_lines):
                    k = f"{rng.choice(adj)}-{rng.choice(noun)}-{i:04d}"
                    v = str(rng.randint(1000000, 9999999))
                    lines.append(f"One of the special magic numbers for {k} is: {v}.")
                    if i == t_idx:
                        tk, tv = k, v
                prompt = (
                    "Some special magic numbers are hidden below. Memorize them.\n\n"
                    + "\n".join(lines)
                    + f"\n\nQuestion: What is the special magic number for {tk}? Reply with ONLY the exact 7-digit number.\nAnswer: "
                )
            else:
                para = (
                    "Operational logs track distributed lease epochs, shard checkpoints, fabric telemetry, "
                    "consensus verification hashes, and thermal margins across cluster nodes without pause. "
                ) * 3
                s_para = f"[Log 0000] {para}\n\n"
                n_p = _calibrate_lines(s_para, body_budget)
                t_idx = max(1, min(n_p - 2, int(round(depth * n_p))))
                tk = f"{rng.choice(adj)}-{rng.choice(noun)}-{idx:04d}"
                tv = _make_deterministic_uuid(rng)
                paras = [f"[Log {i:04d}] {para}" for i in range(n_p)]
                paras.insert(t_idx, f"One of the special magic UUIDs for {tk} is: {tv}.")
                prompt = (
                    "A special magic UUID is hidden within the following text. Memorize it.\n\n"
                    + "\n\n".join(paras)
                    + f"\n\nQuestion: What is the special magic UUID for {tk}? Reply with ONLY the exact UUID.\nAnswer: "
                )
            p_ids = _encode_text(tokenizer, prompt)
            cases.append(
                {
                    "id": f"{kind}_{idx:02d}",
                    "kind": kind,
                    "depth": round(depth, 3),
                    "gold": tv,
                    "prompt_ids": p_ids,
                    "num_tokens": len(p_ids),
                }
            )
    return cases


def _load_lora_config_from_safetensors(lora_path: str | Path) -> GlobalNoPELoRAConfig:
    from safetensors import safe_open

    with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
    return GlobalNoPELoRAConfig(
        rank=int(meta.get("rank", 16)),
        alpha=float(meta.get("alpha", 32.0)),
        target_projections=tuple(
            json.loads(
                meta.get(
                    "target_projections",
                    json.dumps(list(DEFAULT_LORA_TARGET_PROJECTIONS)),
                )
            )
        ),
    )


@torch.no_grad()
def evaluate_bf16_ab_variants(
    model: MuseGlimmerBF16LoRACausalLM,
    tokenizer: Any,
    dataset: JointSelfReplayDataset,
    *,
    baseline_hnsar_path: str | Path,
    variant_dirs: Mapping[str, str | Path],
    budgets: Sequence[int] = DEFAULT_JOINT_BUDGETS,
    max_samples_per_bucket: int = 8,
    max_seq_len: int = 32768,
    needle_seq_len: int = 16384,
    needle_cases_per_type: int = 4,
    needle_budgets: Sequence[int] = (8192, 4096),
    kl_chunk_size: int = 512,
    prefill_backend: PrefillBackend | None = None,
) -> dict[str, Any]:
    """Run apples-to-apples 4-way BF16 evaluation: Dense Teacher vs Phase-1 vs Variant A vs Variant B."""
    dev = model.device
    buckets: dict[str, list[SelfReplaySample]] = {}
    for i in range(len(dataset)):
        s = dataset[i]
        b_label = "32k" if s.seq_len > 20000 else "16k"
        buckets.setdefault(b_label, []).append(s)

    def _pick_stratified(pool: list[SelfReplaySample], cap: int) -> list[SelfReplaySample]:
        by_fam: dict[str, list[SelfReplaySample]] = {}
        for s in pool:
            by_fam.setdefault(s.family, []).append(s)
        chosen: list[SelfReplaySample] = []
        fams = sorted(by_fam.keys())
        c = 0
        while len(chosen) < min(cap, len(pool)):
            progressed = False
            for f in fams:
                if c < len(by_fam[f]) and len(chosen) < cap:
                    chosen.append(by_fam[f][c])
                    progressed = True
            if not progressed:
                break
            c += 1
        return chosen

    # Cache BF16 Dense Teacher hidden states per bucket once:
    teacher_by_bucket: dict[str, list[tuple[SelfReplaySample, torch.Tensor, int]]] = {}
    for b_label, pool in sorted(buckets.items()):
        picked = _pick_stratified(pool, int(max_samples_per_bucket))
        cached_list: list[tuple[SelfReplaySample, torch.Tensor, int]] = []
        for samp in picked:
            raw_ids = samp.input_ids[: int(max_seq_len)]
            seq_len = int(raw_ids.shape[0])
            ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
            with model.teacher_mode():
                t_out, _ = model.forward_hidden_states(
                    input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
                )
            sup_start = max(0, min(samp.answer_start, seq_len - 16))
            cached_list.append((samp, t_out[:, sup_start:, :].detach().cpu(), sup_start))
            del t_out, ids_2d
        teacher_by_bucket[b_label] = cached_list

    # Build held-out needle cases & evaluate Dense Teacher once:
    needle_cases = (
        _build_heldout_needle_cases(
            tokenizer,
            target_tokens=int(needle_seq_len),
            cases_per_type=int(needle_cases_per_type),
        )
        if int(needle_cases_per_type) > 0
        else []
    )
    retrieval_results: dict[str, Any] = {}
    if needle_cases:
        t_hits, t_by_kind = 0, {}
        t_case_recs = []
        with model.teacher_mode():
            for c in needle_cases:
                gen_ids = _greedy_generate_with_cache(model, c["prompt_ids"], max_new_tokens=44)
                pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
                ok = c["gold"].lower() in pred.lower()
                t_hits += int(ok)
                t_by_kind.setdefault(c["kind"], []).append(int(ok))
                t_case_recs.append({"id": c["id"], "kind": c["kind"], "depth": c["depth"], "ok": ok})
        retrieval_results["dense_teacher"] = {
            "hits": t_hits,
            "total": len(needle_cases),
            "acc_pct": round(100.0 * t_hits / len(needle_cases), 2),
            "by_kind_pct": {
                k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(t_by_kind.items())
            },
            "cases": t_case_recs,
        }
        print(
            f"[AB Eval][dense_teacher] heldout retrieval: {t_hits}/{len(needle_cases)} "
            f"({retrieval_results['dense_teacher']['acc_pct']}%)",
            flush=True,
        )

    def _eval_current_model_kl(lora_on: bool) -> dict[str, Any]:
        kl_by_bucket: dict[str, Any] = {}
        for b_label, cached_list in sorted(teacher_by_bucket.items()):
            b_res: dict[str, Any] = {}
            for b_cap in budgets:
                kl_vals, top1_vals, cos_vals = [], [], []
                fam_kls: dict[str, list[float]] = {}
                for samp, t_sup_cpu, sup_start in cached_list:
                    raw_ids = samp.input_ids[: int(max_seq_len)]
                    seq_len = int(raw_ids.shape[0])
                    eff_b = _resolve_active_budget_for_sample(seq_len, int(b_cap))
                    ids_2d = raw_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                    with model.student_mode(
                        gradient_checkpointing=False,
                        lora_enabled=lora_on,
                        sparse_enabled=True,
                        budget_cap=eff_b,
                        prefill_backend=prefill_backend,
                    ):
                        s_out, _ = model.forward_hidden_states(
                            input_ids=ids_2d, use_cache=False, use_gradient_checkpointing=False
                        )
                    kl, top1, cos_v = _compute_chunked_kl_and_top1_agreement(
                        student_hidden=s_out[:, sup_start:, :],
                        teacher_hidden=t_sup_cpu.to(device=dev),
                        model=model,
                        chunk_size=kl_chunk_size,
                    )
                    kl_vals.append(kl)
                    top1_vals.append(top1)
                    cos_vals.append(cos_v)
                    fam_kls.setdefault(samp.family, []).append(kl)
                    del s_out, ids_2d

                ret_kls = fam_kls.get("uuid_multikey_retrieval", []) + fam_kls.get("multihop_variable_chain", [])
                gen_kls = fam_kls.get("long_cot_math_code_reasoning", []) + fam_kls.get("diffuse_long_doc_aggregation", [])
                b_res[str(int(b_cap))] = {
                    "num_samples": len(kl_vals),
                    "mean_softcapped_full_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
                    "max_softcapped_full_kl": round(max(kl_vals) if kl_vals else 0.0, 6),
                    "mean_top1_agreement_pct": round(sum(top1_vals) / max(1, len(top1_vals)), 3),
                    "mean_hidden_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
                    "retrieval_mean_kl": round(sum(ret_kls) / max(1, len(ret_kls)), 6) if ret_kls else None,
                    "reasoning_diffuse_mean_kl": round(sum(gen_kls) / max(1, len(gen_kls)), 6) if gen_kls else None,
                    "by_family_kl": {
                        f: round(sum(vs) / max(1, len(vs)), 6) for f, vs in sorted(fam_kls.items())
                    },
                }
            kl_by_bucket[b_label] = b_res
        return kl_by_bucket

    def _eval_current_model_retrieval(tag: str, lora_on: bool) -> None:
        if not needle_cases:
            return
        for nb_cap in needle_budgets:
            hits, by_kind = 0, {}
            case_recs = []
            with model.student_mode(
                gradient_checkpointing=False,
                lora_enabled=lora_on,
                sparse_enabled=True,
                budget_cap=int(nb_cap),
                prefill_backend=prefill_backend,
            ):
                for c in needle_cases:
                    gen_ids = _greedy_generate_with_cache(model, c["prompt_ids"], max_new_tokens=44)
                    pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    ok = c["gold"].lower() in pred.lower()
                    hits += int(ok)
                    by_kind.setdefault(c["kind"], []).append(int(ok))
                    case_recs.append({"id": c["id"], "kind": c["kind"], "depth": c["depth"], "ok": ok})
            r_key = f"{tag}_b{int(nb_cap)}"
            retrieval_results[r_key] = {
                "budget": int(nb_cap),
                "hits": hits,
                "total": len(needle_cases),
                "acc_pct": round(100.0 * hits / len(needle_cases), 2),
                "by_kind_pct": {
                    k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_kind.items())
                },
                "cases": case_recs,
            }
            print(
                f"[AB Eval][{r_key}] heldout retrieval: {hits}/{len(needle_cases)} "
                f"({retrieval_results[r_key]['acc_pct']}%) | by_kind={retrieval_results[r_key]['by_kind_pct']}",
                flush=True,
            )

    kl_results: dict[str, Any] = {}
    # 1. Phase-1 H-NSAR-only baseline:
    model.install_hnsar(
        hnsar_config=HNSARConfig(
            budget_cap=8192,
            fusion_mode="online_lse",
            prefill_backend=prefill_backend or ("flashinfer_bsr" if dev.type == "cuda" else "reference"),
            fine16_budget_threshold=8192,
        ),
        checkpoint_path=baseline_hnsar_path,
        activate=False,
    )
    kl_results["phase1_hnsar_only"] = _eval_current_model_kl(lora_on=False)
    _eval_current_model_retrieval("phase1_hnsar_only", lora_on=False)

    # 2. Each trained Phase-2 variant (variant_qkvo, variant_qk_only):
    variant_meta: dict[str, Any] = {}
    for v_name, v_dir in variant_dirs.items():
        v_root = Path(v_dir)
        v_lora = v_root / "global_nope_lora_bf16.safetensors"
        v_hnsar = v_root / "hnsar_joint_routers_bf16.safetensors"
        l_cfg = _load_lora_config_from_safetensors(v_lora)
        model.inject_global_nope_lora(l_cfg, enabled=False)
        assert model.lora_manager is not None
        model.lora_manager.load_safetensors(v_lora)
        model.install_hnsar(
            hnsar_config=HNSARConfig(
                budget_cap=8192,
                fusion_mode="online_lse",
                prefill_backend=prefill_backend or ("flashinfer_bsr" if dev.type == "cuda" else "reference"),
                fine16_budget_threshold=8192,
            ),
            checkpoint_path=v_hnsar,
            activate=False,
        )
        variant_meta[v_name] = {
            "target_projections": list(l_cfg.target_projections),
            "lora_parameters": model.lora_manager.num_parameters(),
            "rank": l_cfg.rank,
            "alpha": l_cfg.alpha,
        }
        kl_results[v_name] = _eval_current_model_kl(lora_on=True)
        _eval_current_model_retrieval(v_name, lora_on=True)

    return {
        "schema_version": "1.0",
        "needle_seq_len": int(needle_seq_len),
        "needle_case_count": len(needle_cases),
        "variants_meta": variant_meta,
        "kl_by_variant_and_bucket": kl_results,
        "heldout_needle_retrieval": retrieval_results,
    }


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _parse_str_csv(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BF16 13-Layer Global-NoPE QKV(/O) LoRA + H-NSAR Joint Self-Replay CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser(
        "generate-replay",
        help="Generate 100% self-replay trajectories using frozen BF16 Dense Teacher.",
    )
    p_gen.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_gen.add_argument("--output-dir", type=str, default=str(DEFAULT_JOINT_REPLAY_DIR))
    p_gen.add_argument("--seq-lens", type=str, default="8192,16384")
    p_gen.add_argument("--samples-per-family", type=str, default="4")
    p_gen.add_argument("--filler-passages", type=int, default=8)
    p_gen.add_argument("--filler-tokens", type=int, default=512)
    p_gen.add_argument("--attn-impl", type=str, default="flash_attention_2")
    p_gen.add_argument("--seed", type=int, default=202625)

    p_tr = sub.add_parser(
        "train-joint",
        help="Train 13-layer Global-NoPE QKV(/O) LoRA + H-NSAR jointly on BF16 self-replay shards.",
    )
    p_tr.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_tr.add_argument("--replay-manifest", type=str, required=True)
    p_tr.add_argument("--output-dir", type=str, default=str(DEFAULT_JOINT_EXPORT_DIR))
    p_tr.add_argument(
        "--init-hnsar-path", type=str, default=str(DEFAULT_BUNDLED_HNSAR_SAFETENSORS)
    )
    p_tr.add_argument("--init-lora-path", type=str, default="")
    p_tr.add_argument("--lora-rank", type=int, default=16)
    p_tr.add_argument("--lora-alpha", type=float, default=32.0)
    p_tr.add_argument("--qk-lora-rank", type=int, default=None)
    p_tr.add_argument("--vo-lora-rank", type=int, default=None)
    p_tr.add_argument("--qk-lora-alpha", type=float, default=None)
    p_tr.add_argument("--vo-lora-alpha", type=float, default=None)
    p_tr.add_argument(
        "--lora-targets",
        type=str,
        default=",".join(DEFAULT_LORA_TARGET_PROJECTIONS),
    )
    p_tr.add_argument("--budgets", type=str, default="16384,8192,4096")
    p_tr.add_argument("--num-steps", type=int, default=80)
    p_tr.add_argument("--grad-accum-steps", type=int, default=1)
    p_tr.add_argument("--max-seq-len", type=int, default=16384)
    p_tr.add_argument("--lora-lr", type=float, default=1.0e-4)
    p_tr.add_argument("--qk-lora-lr", type=float, default=None)
    p_tr.add_argument("--vo-lora-lr", type=float, default=None)
    p_tr.add_argument("--attngate-lr", type=float, default=2.0e-4)
    p_tr.add_argument("--hnsar-lr", type=float, default=3.0e-4)
    p_tr.add_argument("--kl-weight", type=float, default=1.0)
    p_tr.add_argument("--layer-out-weight", type=float, default=0.25)
    p_tr.add_argument("--router-kl-weight", type=float, default=0.35)
    p_tr.add_argument("--key-conc-weight", type=float, default=0.25)
    p_tr.add_argument("--key-margin-weight", type=float, default=0.0)
    p_tr.add_argument("--key-margin-value", type=float, default=1.5)
    p_tr.add_argument("--p16-token-conc-weight", type=float, default=0.0)
    p_tr.add_argument("--mlp-token-chunk", type=int, default=4096)
    p_tr.add_argument("--offload-teacher-targets-to-cpu", action="store_true")
    p_tr.add_argument("--fine16-budget-threshold", type=int, default=8192)
    p_tr.add_argument("--page-continuity-alpha", type=float, default=0.0)
    p_tr.add_argument("--prefill-backend", type=str, default="auto")
    p_tr.add_argument("--save-every", type=int, default=20)
    p_tr.add_argument("--attn-impl", type=str, default="sdpa")
    p_tr.add_argument("--vram-limit-gib", type=float, default=MAX_BF16_JOINT_VRAM_GIB)
    p_tr.add_argument("--max-vm-uptime-hours", type=float, default=0.0)
    p_tr.add_argument("--seed", type=int, default=202625)

    p_ev = sub.add_parser(
        "smoke-eval",
        help="Smoke-evaluate exported Global-NoPE LoRA + H-NSAR checkpoints vs BF16 Dense Teacher.",
    )
    p_ev.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_ev.add_argument("--replay-manifest", type=str, required=True)
    p_ev.add_argument("--lora-path", type=str, required=True)
    p_ev.add_argument("--hnsar-path", type=str, required=True)
    p_ev.add_argument("--baseline-hnsar-path", type=str, default="")
    p_ev.add_argument("--budgets", type=str, default="16384,8192,4096")
    p_ev.add_argument("--max-samples", type=int, default=4)
    p_ev.add_argument("--max-seq-len", type=int, default=16384)
    p_ev.add_argument("--attn-impl", type=str, default="sdpa")
    p_ev.add_argument("--prefill-backend", type=str, default="auto")
    p_ev.add_argument("--metrics-out", type=str, default="")

    p_ab = sub.add_parser(
        "ab-eval",
        help="4-way BF16 A/B evaluation: Dense Teacher vs Phase-1 H-NSAR vs Variant A (QKV/O) vs Variant B (QK-only).",
    )
    p_ab.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_ab.add_argument("--replay-manifest", type=str, required=True)
    p_ab.add_argument(
        "--baseline-hnsar-path", type=str, default=str(DEFAULT_BUNDLED_HNSAR_SAFETENSORS)
    )
    p_ab.add_argument("--qkvo-dir", type=str, required=True)
    p_ab.add_argument("--qk-only-dir", type=str, required=True)
    p_ab.add_argument("--budgets", type=str, default="16384,8192,4096")
    p_ab.add_argument("--max-samples-per-bucket", type=int, default=8)
    p_ab.add_argument("--max-seq-len", type=int, default=32768)
    p_ab.add_argument("--needle-seq-len", type=int, default=16384)
    p_ab.add_argument("--needle-cases-per-type", type=int, default=4)
    p_ab.add_argument("--needle-budgets", type=str, default="8192,4096")
    p_ab.add_argument("--attn-impl", type=str, default="sdpa")
    p_ab.add_argument("--prefill-backend", type=str, default="auto")
    p_ab.add_argument("--metrics-out", type=str, default="")

    args = parser.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.command == "generate-replay":
        tokenizer = load_tokenizer(args.model_path)
        model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
            checkpoint_dir=args.model_path,
            device=dev,
            attn_implementation=args.attn_impl,
        )
        gen = BF16SelfReplayGenerator(model=model, tokenizer=tokenizer)
        gen.generate_and_save_corpus(
            output_dir=args.output_dir,
            seq_lens=_parse_int_csv(args.seq_lens),
            samples_per_family_per_bucket=_parse_int_csv(str(args.samples_per_family)),
            filler_passages=int(args.filler_passages),
            filler_passage_tokens=int(args.filler_tokens),
            seed=int(args.seed),
        )
        return 0

    if args.command == "train-joint":
        dataset = JointSelfReplayDataset.from_manifest(args.replay_manifest)
        eff_rank = int(args.qk_lora_rank) if args.qk_lora_rank is not None else int(args.lora_rank)
        eff_alpha = (
            float(args.qk_lora_alpha)
            if args.qk_lora_alpha is not None
            else (float(2 * eff_rank) if args.qk_lora_rank is not None else float(args.lora_alpha))
        )
        lora_cfg = GlobalNoPELoRAConfig(
            rank=eff_rank,
            alpha=eff_alpha,
            target_projections=_parse_str_csv(args.lora_targets),
            qk_rank=int(args.qk_lora_rank) if args.qk_lora_rank is not None else None,
            vo_rank=int(args.vo_lora_rank) if args.vo_lora_rank is not None else None,
            qk_alpha=float(args.qk_lora_alpha) if args.qk_lora_alpha is not None else None,
            vo_alpha=float(args.vo_lora_alpha) if args.vo_lora_alpha is not None else None,
        )
        init_hnsar = Path(args.init_hnsar_path) if args.init_hnsar_path else None
        resolved_backend: PrefillBackend = (
            ("flex" if dev.type == "cuda" else "reference")
            if args.prefill_backend == "auto"
            else args.prefill_backend  # type: ignore[assignment]
        )
        model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
            checkpoint_dir=args.model_path,
            device=dev,
            attn_implementation=args.attn_impl,
            lora_config=lora_cfg,
            hnsar_checkpoint_path=init_hnsar if (init_hnsar and init_hnsar.is_file()) else None,
            hnsar_config=HNSARConfig(
                budget_cap=8192,
                fusion_mode="online_lse",
                prefill_backend=resolved_backend,
                fine16_budget_threshold=int(args.fine16_budget_threshold),
                page_continuity_alpha=float(args.page_continuity_alpha),
                enable_router_ste=True,
            ),
        )
        if args.init_lora_path and model.lora_manager is not None:
            model.lora_manager.load_safetensors(args.init_lora_path)

        t_cfg = JointTrainConfig(
            num_steps=int(args.num_steps),
            grad_accum_steps=int(args.grad_accum_steps),
            budgets=_parse_int_csv(args.budgets),
            lora_lr=float(args.lora_lr),
            qk_lora_lr=args.qk_lora_lr,
            vo_lora_lr=args.vo_lora_lr,
            attngate_lr=float(args.attngate_lr),
            hnsar_lr=float(args.hnsar_lr),
            kl_weight=float(args.kl_weight),
            layer_out_weight=float(args.layer_out_weight),
            router_kl_weight=float(args.router_kl_weight),
            key_conc_weight=float(args.key_conc_weight),
            key_margin_weight=float(args.key_margin_weight),
            key_margin_value=float(args.key_margin_value),
            p16_token_conc_weight=float(args.p16_token_conc_weight),
            max_seq_len=int(args.max_seq_len),
            mlp_token_chunk=int(args.mlp_token_chunk),
            offload_teacher_targets_to_cpu=bool(args.offload_teacher_targets_to_cpu),
            fine16_budget_threshold=int(args.fine16_budget_threshold),
            page_continuity_alpha=float(args.page_continuity_alpha),
            save_every=int(args.save_every),
            vram_limit_gib=float(args.vram_limit_gib),
            max_vm_uptime_hours=float(args.max_vm_uptime_hours),
            prefill_backend=resolved_backend,
            seed=int(args.seed),
        )
        trainer = BF16JointLoRAHNSARTrainer(model=model, config=t_cfg)
        trainer.train(dataset=dataset, output_dir=args.output_dir)
        return 0

    if args.command == "smoke-eval":
        dataset = JointSelfReplayDataset.from_manifest(args.replay_manifest)
        lora_cfg = GlobalNoPELoRAConfig.from_safetensors(args.lora_path)
        model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
            checkpoint_dir=args.model_path,
            device=dev,
            attn_implementation=args.attn_impl,
            lora_config=lora_cfg,
            hnsar_checkpoint_path=args.hnsar_path,
        )
        assert model.lora_manager is not None
        model.lora_manager.load_safetensors(args.lora_path)
        eval_backend: PrefillBackend = (
            ("flashinfer_bsr" if dev.type == "cuda" else "reference")
            if args.prefill_backend == "auto"
            else args.prefill_backend  # type: ignore[assignment]
        )
        res = evaluate_bf16_joint_smoke(
            model=model,
            dataset=dataset,
            budgets=_parse_int_csv(args.budgets),
            max_samples=int(args.max_samples),
            max_seq_len=int(args.max_seq_len),
            prefill_backend=eval_backend,
            baseline_hnsar_path=args.baseline_hnsar_path or None,
        )
        print(json.dumps(res, indent=2), flush=True)
        if args.metrics_out:
            _atomic_write_text(
                json.dumps(res, indent=2) + "\n", Path(args.metrics_out)
            )
        return 0

    if args.command == "ab-eval":
        tokenizer = load_tokenizer(args.model_path)
        dataset = JointSelfReplayDataset.from_manifest(args.replay_manifest)
        model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
            checkpoint_dir=args.model_path,
            device=dev,
            attn_implementation=args.attn_impl,
        )
        eval_backend: PrefillBackend = (
            ("flashinfer_bsr" if dev.type == "cuda" else "reference")
            if args.prefill_backend == "auto"
            else args.prefill_backend  # type: ignore[assignment]
        )
        res = evaluate_bf16_ab_variants(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            baseline_hnsar_path=args.baseline_hnsar_path,
            variant_dirs={
                "variant_qkvo": args.qkvo_dir,
                "variant_qk_only": args.qk_only_dir,
            },
            budgets=_parse_int_csv(args.budgets),
            max_samples_per_bucket=int(args.max_samples_per_bucket),
            max_seq_len=int(args.max_seq_len),
            needle_seq_len=int(args.needle_seq_len),
            needle_cases_per_type=int(args.needle_cases_per_type),
            needle_budgets=_parse_int_csv(args.needle_budgets),
            prefill_backend=eval_backend,
        )
        print(json.dumps(res, indent=2), flush=True)
        if args.metrics_out:
            _atomic_write_text(
                json.dumps(res, indent=2) + "\n", Path(args.metrics_out)
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
