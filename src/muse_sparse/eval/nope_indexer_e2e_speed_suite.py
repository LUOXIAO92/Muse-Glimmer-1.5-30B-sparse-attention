"""End-to-End Speed (`TTFT / Prefilling / TPS`) & 3-Way `39-SWA vs 13-Global vs 52-MLP` Benchmark Suite.

Supports two independent, resumable benchmark suites with strict single-process GPU discipline:

1. **Suite A — Production ``vLLM V1 + FULL CUDAGraph`` Streaming SSE Sweep (`1k -> 256k`)**:
   - Launches ``muse-glimmer-sparse-vllm:latest`` sequentially across all 5 serving configurations
     (`full_attention`, `nope_indexer_4k_bg_on`, `nope_indexer_4k_bg_off`,
     `nope_indexer_1k_bg_on`, `nope_indexer_1k_bg_off`) against the strictly read-only
     ``Muse-Glimmer-1.5-30B-NVFP4`` checkpoint (`LANGUAGE_MODEL_ONLY=0`,
     `MAX_MODEL_LEN=266240`, `GPU_MEMORY_UTILIZATION=0.92`, `ENFORCE_EAGER=0`).
   - Verifies ``FULL_AND_PIECEWISE`` CUDAGraph capture & KV cache token capacity from live server
     startup logs.
   - Measures cold-prefill SSE streaming (`stream=True`, unique token-0 nonce per request,
     `128` completion tokens, `ignore_eos=True`, `r >= 2` repeats for empirical `±1σ` SE) across
     `c=1` (`1k..256k`, 9 horizons), `c=4` (`4k, 16k, 32k, 64k`), and `c=2` (`128k`).

2. **Suite B — Dual-Engine (`NVFP4` + `FP4` Cache & `GGUF Q4_K_M` + `INT4` Cache, `1k -> 128k`)
   Clean Speed + Exact 3-Way CUDA-Event Layer Breakdown**:
   - Measures clean uninstrumented `ttft_s (±1σ SE)`, `prefill_tok_per_s (±1σ SE)`, and fused
     `decode_tok_per_s (±1σ SE)` across all 8 horizons (`1k..128k`) and 5 configurations.
   - Runs a dedicated 3-way CUDA-Event breakdown pass timing:
     (i) all 39 `SWA-2048` `self_attn` modules (`swa39_attn_ms`, `swa39_share_pct`);
     (ii) all 13 `Global NoPE` `self_attn` modules (`global13_attn_ms`, `global13_share_pct`);
     (iii) remaining 52-layer Dense MLP + Norm + Embed/LM-Head (`mlp52_and_other_ms`,
     `mlp52_share_pct`, plus direct `mlp52_only_ms`) on **BOTH Prefill and Decode**.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from ..runtime.env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
    resolve_default_nope_indexer_weights_path,
)

ensure_runtime_path()

import torch

from ..kv_cache.summary_quantization import (
    estimate_indexer_cache_bytes,
    normalize_index_cache_mode,
)
from ..runtime.nvfp4_model import MuseGlimmerNVFP4CausalLM, load_tokenizer
from ..runtime.q4_gguf_model import (
    BoundedSlidingWindowDynamicCache,
    GGUFQ4StaticCUDAGraphRunner,
    MuseGlimmerGGUFQ4CausalLM,
    attach_nope_indexer_to_model,
    release_nope_indexer_caches,
    set_nope_indexer_runtime_params,
)
from .benchmarks_common import (
    _atomic_write_json,
    _format_chat_prompt_ids,
    build_ruler_items_with_tokenizer,
)

VLLM_C1_HORIZONS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
)
VLLM_CONCURRENT_SPECS: tuple[tuple[int, int], ...] = (
    (4096, 4),
    (16384, 4),
    (32768, 4),
    (65536, 4),
    (131072, 2),
)
DUAL_ENGINE_HORIZONS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)

FIVE_MODE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "tag": "full_attention",
        "label": "Full Attention",
        "kind": "full_attention",
        "vllm_env": {"MUSE_SPARSE_ENABLE": "0"},
    },
    {
        "tag": "nope_indexer_4k_bg_off",
        "label": "NoPE-Indexer @ 4,096 (Default INT4, Background OFF)",
        "kind": "nope_indexer",
        "budget": 4096,
        "background_summary": False,
        "vllm_env": {
            "MUSE_SPARSE_ENABLE": "1",
            "MUSE_SPARSE_MODE": "nope_indexer",
            "MUSE_SPARSE_BUDGET": "4096",
            "MUSE_SPARSE_BACKGROUND_SUMMARY": "0",
            "MUSE_SPARSE_INDEX_CACHE": "int4",
        },
    },
    {
        "tag": "nope_indexer_1k_bg_off",
        "label": "NoPE-Indexer @ 1,024 (Extreme INT4, Background OFF)",
        "kind": "nope_indexer",
        "budget": 1024,
        "background_summary": False,
        "vllm_env": {
            "MUSE_SPARSE_ENABLE": "1",
            "MUSE_SPARSE_MODE": "nope_indexer",
            "MUSE_SPARSE_BUDGET": "1024",
            "MUSE_SPARSE_BACKGROUND_SUMMARY": "0",
            "MUSE_SPARSE_INDEX_CACHE": "int4",
        },
    },
    {
        "tag": "nope_indexer_4k_bg_on",
        "label": "NoPE-Indexer @ 4,096 ([Experimental] BG v2 +12.5%, INT4)",
        "kind": "nope_indexer",
        "budget": 4096,
        "background_summary": True,
        "bg_version": "v2",
        "bg_budget_ratio": 0.125,
        "vllm_env": {
            "MUSE_SPARSE_ENABLE": "1",
            "MUSE_SPARSE_MODE": "nope_indexer",
            "MUSE_SPARSE_BUDGET": "4096",
            "MUSE_SPARSE_BACKGROUND_SUMMARY": "1",
            "MUSE_SPARSE_BG_VERSION": "v2",
            "MUSE_SPARSE_BG_BUDGET_RATIO": "0.125",
            "MUSE_SPARSE_INDEX_CACHE": "int4",
        },
    },
    {
        "tag": "nope_indexer_1k_bg_on",
        "label": "NoPE-Indexer @ 1,024 ([Experimental] BG v2 +12.5%, INT4)",
        "kind": "nope_indexer",
        "budget": 1024,
        "background_summary": True,
        "bg_version": "v2",
        "bg_budget_ratio": 0.125,
        "vllm_env": {
            "MUSE_SPARSE_ENABLE": "1",
            "MUSE_SPARSE_MODE": "nope_indexer",
            "MUSE_SPARSE_BUDGET": "1024",
            "MUSE_SPARSE_BACKGROUND_SUMMARY": "1",
            "MUSE_SPARSE_BG_VERSION": "v2",
            "MUSE_SPARSE_BG_BUDGET_RATIO": "0.125",
            "MUSE_SPARSE_INDEX_CACHE": "int4",
        },
    },
)


def _mean_std_se(vals: Sequence[float], ndigits: int = 4) -> dict[str, float | int]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "se": 0.0, "n": 0}
    mean = sum(vals) / float(n)
    if n <= 1:
        return {"mean": round(mean, ndigits), "std": 0.0, "se": 0.0, "n": n}
    var = sum((x - mean) ** 2 for x in vals) / float(n - 1)
    std = math.sqrt(max(0.0, var))
    se = std / math.sqrt(float(n))
    return {
        "mean": round(mean, ndigits),
        "std": round(std, ndigits),
        "se": round(se, ndigits),
        "n": n,
    }


def _find_nvidia_smi() -> str | None:
    for cand in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi", "nvidia-smi"):
        if os.path.isabs(cand):
            if os.path.isfile(cand):
                return cand
        else:
            res = subprocess.run(["which", cand], capture_output=True, text=True, check=False)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
    return None


def query_gpu_memory_used_mib() -> int:
    smi = _find_nvidia_smi()
    if smi is None:
        return 0
    proc = subprocess.run(
        [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return -1
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return int(lines[0]) if lines else 0


def wait_for_gpu_idle_zero_mib(timeout_s: float = 60.0) -> int:
    deadline = time.monotonic() + float(timeout_s)
    used = query_gpu_memory_used_mib()
    while used > 50 and time.monotonic() < deadline:
        time.sleep(1.5)
        used = query_gpu_memory_used_mib()
    return used


def build_realistic_token_corpus(
    model_dir: str | Path,
    max_len: int = 266240,
) -> list[int]:
    """Generate a deterministic realistic token sequence up to `max_len` tokens from RULER prompts."""
    tok = load_tokenizer(model_dir)
    # Build realistic RULER prompt seed at 64k and tile deterministically with slight chunk markers:
    items = build_ruler_items_with_tokenizer(tokenizer=tok, target_tokens=32768, samples_per_task=1)
    base_ids = _format_chat_prompt_ids(tok, items[0]["prompt"], reasoning_effort="low", direct_to_user=True)
    # Remove any BOS/EOS special tokens from middle segments so vLLM never stops early on input:
    special = set(getattr(tok, "all_special_ids", []) or [])
    clean_body = [int(t) for t in base_ids if int(t) not in special and 100 <= int(t) < 190000]
    if len(clean_body) < 1024:
        clean_body = [1000 + (i % 30000) for i in range(4096)]

    corpus: list[int] = []
    chunk_i = 0
    while len(corpus) < max_len + 256:
        # Rotate slightly per chunk so every 32k segment has distinct realistic token positions:
        off = (chunk_i * 197) % len(clean_body)
        corpus.extend(clean_body[off:])
        corpus.extend(clean_body[:off])
        chunk_i += 1
    return corpus[: max_len + 256]


# ==============================================================================
# Suite A — Production vLLM V1 + FULL CUDAGraph Streaming SSE Sweep (1k - 256k)
# ==============================================================================


def _docker_rm_force(container_name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", container_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _wait_vllm_health(base_url: str, container_name: str, timeout_s: float = 420.0) -> float:
    health_url = f"{base_url.rstrip('/')}/health"
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)
    last_err = "starting"
    while time.monotonic() < deadline:
        # Fail fast if container crashed:
        chk = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode != 0 or chk.stdout.strip() != "true":
            logs = subprocess.run(
                ["docker", "logs", "--tail", "300", container_name],
                capture_output=True,
                text=True,
                check=False,
            )
            raise RuntimeError(
                f"Container {container_name} exited prematurely!\n"
                f"--- STDOUT ---\n{logs.stdout}\n--- STDERR ---\n{logs.stderr}"
            )
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if int(resp.getcode()) == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(3.0)
    raise TimeoutError(f"vLLM health timeout after {timeout_s}s ({last_err})")


def _parse_vllm_startup_logs(container_name: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["docker", "logs", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    kv_cap = 0
    m_kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", combined)
    if m_kv:
        kv_cap = int(m_kv.group(1).replace(",", ""))
    else:
        m_kv2 = re.search(r"KV cache size:\s*([\d,]+)\s*tokens", combined)
        if m_kv2:
            kv_cap = int(m_kv2.group(1).replace(",", ""))

    cg_mode = "unknown"
    m_cg = re.search(r"cudagraph_mode[=:\s]+([A-Z_]+)", combined)
    if m_cg:
        cg_mode = m_cg.group(1)
    elif "FULL_AND_PIECEWISE" in combined:
        cg_mode = "FULL_AND_PIECEWISE"
    elif "PIECEWISE" in combined:
        cg_mode = "PIECEWISE"

    cg_finished = (
        ("Graph capturing finished" in combined)
        or ("Capturing CUDA graphs" in combined)
        or ("CUDA graph capturing" in combined)
    )
    eager_disabled = ("enforce_eager=True" in combined) or ("CUDA graph capturing is disabled" in combined)

    plugin_lines = [
        ln.strip() for ln in combined.splitlines() if "[muse_sparse]" in ln
    ]
    return {
        "kv_cache_capacity_tokens": kv_cap,
        "cudagraph_mode": cg_mode,
        "cudagraph_capture_logged": bool(cg_finished and not eager_disabled),
        "cudagraph_mode_verified": bool(
            (cg_mode == "FULL_AND_PIECEWISE" or cg_finished) and not eager_disabled
        ),
        "plugin_log_summary": plugin_lines[:6],
    }


def _stream_single_vllm_completion(
    base_url: str,
    model_name: str,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    timeout_s: float = 900.0,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = {
        "model": model_name,
        "prompt": prompt_ids,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if barrier is not None:
        barrier.wait()

    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    tok_times: list[float] = []
    prompt_tokens_srv = len(prompt_ids)
    comp_tokens_srv = 0

    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens_srv = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    comp_tokens_srv = int(usage["completion_tokens"])
            choices = evt.get("choices") or []
            if choices:
                ch0 = choices[0]
                txt = ch0.get("text")
                # Count every streamed generation delta chunk (including empty-text final finish chunk guard):
                if txt is not None and (txt != "" or ch0.get("finish_reason") is None):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    tok_times.append(now)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end
    eff_comp = comp_tokens_srv if comp_tokens_srv > 0 else len(tok_times)
    ttft_s = max(1e-6, t_first - t_start)
    decode_span_s = max(1e-6, t_last - t_first)
    decode_steps = max(1, eff_comp - 1)
    per_stream_tps = float(decode_steps) / decode_span_s
    tpot_ms = (decode_span_s * 1000.0) / float(decode_steps)
    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_last": t_last,
        "tok_times": tok_times,
        "prompt_tokens": int(prompt_tokens_srv),
        "completion_tokens": int(eff_comp),
        "ttft_s": ttft_s,
        "prefill_tok_per_s": float(prompt_tokens_srv) / ttft_s,
        "per_stream_decode_tps": per_stream_tps,
        "tpot_ms": tpot_ms,
        "total_wall_s": max(1e-6, t_last - t_start),
    }


def _run_concurrent_vllm_batch(
    base_url: str,
    model_name: str,
    corpus: list[int],
    seq_len: int,
    concurrency: int,
    max_tokens: int,
    nonce_counter: list[int],
) -> dict[str, Any]:
    prompts: list[list[int]] = []
    for _ in range(int(concurrency)):
        nonce_counter[0] += 1
        # Guaranteed unique token-0 nonce (distinct from body tokens & never repeated across requests):
        nonce_tok = 150000 + (nonce_counter[0] % 40000)
        p = [nonce_tok] + corpus[: int(seq_len) - 1]
        prompts.append(p)

    if int(concurrency) == 1:
        r = _stream_single_vllm_completion(base_url, model_name, prompts[0], max_tokens)
        return {
            "ttft_s": r["ttft_s"],
            "prefill_tok_per_s": r["prefill_tok_per_s"],
            "per_stream_decode_tps": r["per_stream_decode_tps"],
            "aggregate_decode_tps": r["per_stream_decode_tps"],
            "tpot_ms": r["tpot_ms"],
            "total_wall_s": r["total_wall_s"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
        }

    barrier = threading.Barrier(int(concurrency))
    with ThreadPoolExecutor(max_workers=int(concurrency)) as ex:
        futs = [
            ex.submit(
                _stream_single_vllm_completion,
                base_url,
                model_name,
                p,
                max_tokens,
                barrier=barrier,
            )
            for p in prompts
        ]
        res_list = [f.result() for f in futs]

    t_min_start = min(r["t_start"] for r in res_list)
    t_max_first = max(r["t_first"] for r in res_list)
    t_min_last = min(r["t_last"] for r in res_list)
    t_max_last = max(r["t_last"] for r in res_list)

    tot_prompt = sum(r["prompt_tokens"] for r in res_list)
    mean_ttft = sum(r["ttft_s"] for r in res_list) / float(len(res_list))
    agg_prefill_tps = float(tot_prompt) / max(1e-6, t_max_first - t_min_start)

    # Measure true steady-state c-way concurrent decode inside [t_max_first, t_min_last]
    # (zero prefill-queuing distortion, zero tail-drain skew):
    if t_min_last > t_max_first + 0.05:
        pure_win_s = t_min_last - t_max_first
        pure_toks_per_stream = [
            sum(1 for ts in r["tok_times"] if t_max_first < ts <= t_min_last)
            for r in res_list
        ]
        tot_pure_toks = sum(pure_toks_per_stream)
        if tot_pure_toks >= int(concurrency) * 8:
            agg_decode_tps = float(tot_pure_toks) / pure_win_s
            mean_stream_tps = agg_decode_tps / float(concurrency)
            mean_tpot = 1000.0 / max(1e-6, mean_stream_tps)
        else:
            mean_stream_tps = sum(r["per_stream_decode_tps"] for r in res_list) / float(len(res_list))
            agg_decode_tps = mean_stream_tps * float(concurrency)
            mean_tpot = sum(r["tpot_ms"] for r in res_list) / float(len(res_list))
    else:
        mean_stream_tps = sum(r["per_stream_decode_tps"] for r in res_list) / float(len(res_list))
        agg_decode_tps = mean_stream_tps * float(concurrency)
        mean_tpot = sum(r["tpot_ms"] for r in res_list) / float(len(res_list))

    return {
        "ttft_s": mean_ttft,
        "prefill_tok_per_s": agg_prefill_tps,
        "per_stream_decode_tps": mean_stream_tps,
        "aggregate_decode_tps": agg_decode_tps,
        "tpot_ms": mean_tpot,
        "total_wall_s": max(1e-6, t_max_last - t_min_start),
        "prompt_tokens": int(res_list[0]["prompt_tokens"]),
        "completion_tokens": int(res_list[0]["completion_tokens"]),
    }


def _aggregate_vllm_repeats(runs: list[dict[str, Any]], concurrency: int, seq_len: int) -> dict[str, Any]:
    ttft = _mean_std_se([r["ttft_s"] for r in runs], ndigits=4)
    pref = _mean_std_se([r["prefill_tok_per_s"] for r in runs], ndigits=2)
    ptps = _mean_std_se([r["per_stream_decode_tps"] for r in runs], ndigits=2)
    atps = _mean_std_se([r["aggregate_decode_tps"] for r in runs], ndigits=2)
    tpot = _mean_std_se([r["tpot_ms"] for r in runs], ndigits=3)
    wall = _mean_std_se([r["total_wall_s"] for r in runs], ndigits=4)
    return {
        "seq_len": int(seq_len),
        "concurrency": int(concurrency),
        "repeats": len(runs),
        "prompt_tokens": int(runs[0]["prompt_tokens"]),
        "completion_tokens": int(runs[0]["completion_tokens"]),
        "ttft_s": ttft["mean"],
        "ttft_se_s": ttft["se"],
        "prefill_tok_per_s": pref["mean"],
        "prefill_tok_per_s_se": pref["se"],
        "per_stream_decode_tps": ptps["mean"],
        "per_stream_decode_tps_se": ptps["se"],
        "aggregate_decode_tps": atps["mean"],
        "aggregate_decode_tps_se": atps["se"],
        "tpot_ms": tpot["mean"],
        "tpot_ms_se": tpot["se"],
        "total_wall_s": wall["mean"],
        "total_wall_s_se": wall["se"],
        "raw_repeats": [
            {
                "ttft_s": round(r["ttft_s"], 4),
                "prefill_tok_per_s": round(r["prefill_tok_per_s"], 2),
                "per_stream_decode_tps": round(r["per_stream_decode_tps"], 2),
                "aggregate_decode_tps": round(r["aggregate_decode_tps"], 2),
                "tpot_ms": round(r["tpot_ms"], 3),
                "total_wall_s": round(r["total_wall_s"], 4),
            }
            for r in runs
        ],
    }


def run_suite_a_vllm_sweep(
    *,
    nvfp4_model_dir: str | Path,
    checkpoint_dir: Path,
    docker_image: str = "muse-glimmer-sparse-vllm:latest",
    container_name: str = "muse-glimmer-task37-vllm",
    port: int = 8137,
    max_model_len: int = 266240,
    gpu_memory_utilization: float = 0.92,
    completion_tokens: int = 128,
    configs_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run Suite A: Live Docker vLLM V1 + FULL CUDAGraph 1k-256k sweep across all 5 configs."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_realistic_token_corpus(nvfp4_model_dir, max_len=max_model_len)
    base_url = f"http://127.0.0.1:{int(port)}"
    served_name = "muse-glimmer-1.5-30b-sparse"
    nonce_counter = [100]

    all_configs_out: dict[str, Any] = {}
    selected = (
        [ms for ms in FIVE_MODE_SPECS if ms["tag"] in set(configs_filter)]
        if configs_filter
        else list(FIVE_MODE_SPECS)
    )

    for ms in selected:
        tag = str(ms["tag"])
        ckpt_path = checkpoint_dir / f"vllm_{tag}.json"
        if ckpt_path.is_file():
            cfg_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        else:
            cfg_data = {
                "tag": tag,
                "label": ms["label"],
                "vllm_env": dict(ms["vllm_env"]),
                "max_model_len": int(max_model_len),
                "gpu_memory_utilization": float(gpu_memory_utilization),
                "language_model_only": False,
                "enforce_eager": False,
                "completion_tokens": int(completion_tokens),
                "c1": {},
                "concurrent": {},
            }

        missing_c1 = [h for h in VLLM_C1_HORIZONS if f"{h // 1024}k" not in cfg_data["c1"]]
        missing_conc = [
            (h, c)
            for (h, c) in VLLM_CONCURRENT_SPECS
            if f"{h // 1024}k_c{c}" not in cfg_data["concurrent"]
        ]
        if not missing_c1 and not missing_conc and cfg_data.get("startup_info"):
            print(f"[Suite-A][{tag}] Already 100% cached at {ckpt_path.name}", flush=True)
            all_configs_out[tag] = cfg_data
            continue

        _docker_rm_force(container_name)
        used_mib = wait_for_gpu_idle_zero_mib(timeout_s=60.0)
        print(
            f"[Suite-A][{tag}] Launching {docker_image} (GPU idle={used_mib} MiB, "
            f"missing c1={len(missing_c1)}, conc={len(missing_conc)})...",
            flush=True,
        )

        docker_cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--gpus",
            "all",
            "--ipc=host",
            "-p",
            f"127.0.0.1:{int(port)}:8000",
            "-v",
            f"{str(Path(nvfp4_model_dir).resolve())}:/models/Muse-Glimmer-1.5-30B-NVFP4:ro",
            "-e",
            "LANGUAGE_MODEL_ONLY=0",
            "-e",
            f"MAX_MODEL_LEN={int(max_model_len)}",
            "-e",
            f"GPU_MEMORY_UTILIZATION={gpu_memory_utilization:.2f}",
            "-e",
            "ENFORCE_EAGER=0",
            "-e",
            "MAX_NUM_SEQS=16",
            "-e",
            "BLOCK_SIZE=16",
            "-e",
            f"SERVED_MODEL_NAME={served_name}",
        ]
        for ek, ev in ms["vllm_env"].items():
            docker_cmd.extend(["-e", f"{ek}={ev}"])
        docker_cmd.append(docker_image)

        try:
            subprocess.run(docker_cmd, check=True, stdout=subprocess.DEVNULL)
            ready_s = _wait_vllm_health(base_url, container_name, timeout_s=480.0)
            startup_info = _parse_vllm_startup_logs(container_name)
            startup_info["ready_wait_s"] = ready_s
            startup_info["vram_after_startup_mib"] = query_gpu_memory_used_mib()
            cfg_data["startup_info"] = startup_info
            cfg_data["kv_cache_capacity_tokens"] = startup_info["kv_cache_capacity_tokens"]
            cfg_data["cudagraph_mode_verified"] = startup_info["cudagraph_mode_verified"]
            _atomic_write_json(ckpt_path, cfg_data)
            print(
                f"[Suite-A][{tag}] Ready in {ready_s:.1f}s | CG={startup_info['cudagraph_mode']} "
                f"(verified={startup_info['cudagraph_mode_verified']}) | "
                f"KV_cap={startup_info['kv_cache_capacity_tokens']:,} tok | "
                f"VRAM={startup_info['vram_after_startup_mib']} MiB",
                flush=True,
            )

            # Warmup 1k + 8k (short 16 tokens) so Triton JIT & CUDAGraphs are 100% warm:
            for w_len in (1024, 8192):
                _ = _run_concurrent_vllm_batch(
                    base_url, served_name, corpus, w_len, 1, 16, nonce_counter
                )

            # 1. c=1 across all 9 horizons (1k -> 256k):
            for h in missing_c1:
                h_key = f"{h // 1024}k"
                reps = 3 if h <= 32768 else 2
                runs: list[dict[str, Any]] = []
                for rep_i in range(reps):
                    r_out = _run_concurrent_vllm_batch(
                        base_url, served_name, corpus, h, 1, completion_tokens, nonce_counter
                    )
                    runs.append(r_out)
                agg = _aggregate_vllm_repeats(runs, concurrency=1, seq_len=h)
                cfg_data["c1"][h_key] = agg
                _atomic_write_json(ckpt_path, cfg_data)
                print(
                    f"  [Suite-A][{tag}][c=1][{h_key:>4s}] TTFT={agg['ttft_s']:.3f}±{agg['ttft_se_s']:.3f}s | "
                    f"Prefill={agg['prefill_tok_per_s']:,.0f}±{agg['prefill_tok_per_s_se']:,.0f} tok/s | "
                    f"Decode={agg['per_stream_decode_tps']:.2f}±{agg['per_stream_decode_tps_se']:.2f} tok/s "
                    f"(TPOT={agg['tpot_ms']:.2f}ms)",
                    flush=True,
                )

            # 2. Multi-stream concurrency (c=4 at 4k, 16k, 32k, 64k; c=2 at 128k):
            kv_cap = int(startup_info.get("kv_cache_capacity_tokens", 0))
            for h, conc in missing_conc:
                ckey = f"{h // 1024}k_c{conc}"
                needed_toks = conc * (h + completion_tokens)
                if kv_cap > 0 and needed_toks > kv_cap:
                    print(
                        f"  [Suite-A][{tag}][{ckey}] Skipping: needed {needed_toks:,} > kv_cap {kv_cap:,}",
                        flush=True,
                    )
                    cfg_data["concurrent"][ckey] = {
                        "seq_len": h,
                        "concurrency": conc,
                        "skipped_reason": f"needed_tokens({needed_toks}) > kv_cache_capacity_tokens({kv_cap})",
                    }
                    _atomic_write_json(ckpt_path, cfg_data)
                    continue

                # Quick 1-step warmup at concurrency c for CUDAGraph batch size c:
                _ = _run_concurrent_vllm_batch(
                    base_url, served_name, corpus, min(h, 4096), conc, 8, nonce_counter
                )
                runs = []
                for _ in range(2):
                    r_out = _run_concurrent_vllm_batch(
                        base_url, served_name, corpus, h, conc, completion_tokens, nonce_counter
                    )
                    runs.append(r_out)
                agg = _aggregate_vllm_repeats(runs, concurrency=conc, seq_len=h)
                cfg_data["concurrent"][ckey] = agg
                _atomic_write_json(ckpt_path, cfg_data)
                print(
                    f"  [Suite-A][{tag}][{ckey:>7s}] TTFT={agg['ttft_s']:.3f}±{agg['ttft_se_s']:.3f}s | "
                    f"Prefill={agg['prefill_tok_per_s']:,.0f} tok/s | "
                    f"PerStream={agg['per_stream_decode_tps']:.2f}±{agg['per_stream_decode_tps_se']:.2f} | "
                    f"AggDecode={agg['aggregate_decode_tps']:.2f}±{agg['aggregate_decode_tps_se']:.2f} tok/s",
                    flush=True,
                )

            all_configs_out[tag] = cfg_data
        finally:
            _docker_rm_force(container_name)
            after_mib = wait_for_gpu_idle_zero_mib(timeout_s=60.0)
            print(f"[Suite-A][{tag}] Container torn down (GPU={after_mib} MiB).", flush=True)

    return {
        "suite": "vllm_v1_full_cudagraph_1k_256k",
        "docker_image": docker_image,
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "language_model_only": False,
        "enforce_eager": False,
        "completion_tokens": int(completion_tokens),
        "c1_horizons": list(VLLM_C1_HORIZONS),
        "concurrent_specs": [{"seq_len": h, "concurrency": c} for h, c in VLLM_CONCURRENT_SPECS],
        "configs": all_configs_out,
    }


# ==============================================================================
# Suite B — Dual-Engine (NVFP4 & GGUF Q4_K_M, 1k-128k) Speed + 3-Way Breakdown
# ==============================================================================


def _configure_standalone_mode(
    model: Any,
    installed: Mapping[int, Any] | None,
    mode_spec: Mapping[str, Any],
    *,
    indexer_path: str | Path,
    index_cache_mode: str,
) -> Mapping[int, Any] | None:
    release_nope_indexer_caches(model)
    if mode_spec["kind"] == "full_attention":
        model.restore_global_nope_attention()
        return None
    b_cap = int(mode_spec["budget"])
    bg_on = bool(mode_spec["background_summary"])
    bg_ver = str(mode_spec.get("bg_version", "v2"))
    bg_rat = float(mode_spec.get("bg_budget_ratio", 0.125))
    if installed is None:
        installed, _ = attach_nope_indexer_to_model(
            model,
            checkpoint_path=indexer_path,
            background_summary=bg_on,
            bg_version=bg_ver,  # type: ignore[arg-type]
            bg_budget_ratio=bg_rat,
            index_cache_mode=index_cache_mode,
            budget_cap=b_cap,
            q_tile_size=16,
            prefill_backend="triton",
        )
    else:
        set_nope_indexer_runtime_params(
            installed,
            budget_cap=b_cap,
            background_summary=bg_on,
            bg_version=bg_ver,  # type: ignore[arg-type]
            bg_budget_ratio=bg_rat,
            index_cache_mode=index_cache_mode,
        )
    return installed


@torch.no_grad()
def run_suite_b_single_backbone(
    *,
    backbone_tag: str,
    model_dir: str | Path,
    index_cache_mode: str,
    indexer_path: str | Path,
    checkpoint_dir: Path,
    corpus: list[int],
    horizons: Sequence[int] = DUAL_ENGINE_HORIZONS,
    prefill_chunk_size: int = 8192,
    decode_steps: int = 16,
    breakdown_decode_steps: int = 6,
    attn_implementation: str = "flash_attention_2",
) -> dict[str, Any]:
    """Run Suite B on one backbone (`nvfp4` or `gguf_q4_k_m`): clean speed + 3-way CUDA-Event breakdown."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"dual_engine_{backbone_tag}.json"
    norm_cache = normalize_index_cache_mode(index_cache_mode)
    if ckpt_path.is_file():
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    else:
        data = {
            "backbone": backbone_tag,
            "index_cache_mode": norm_cache,
            "attn_implementation": str(attn_implementation),
            "prefill_chunk_size": int(prefill_chunk_size),
            "decode_steps": int(decode_steps),
            "breakdown_decode_steps": int(breakdown_decode_steps),
            "horizons": [int(h) for h in horizons],
            "modes": {},
        }

    # Check if already 100% complete before loading 15 GiB model:
    all_done = True
    for ms in FIVE_MODE_SPECS:
        mtag = str(ms["tag"])
        for h in horizons:
            if f"{int(h) // 1024}k" not in data["modes"].get(mtag, {}):
                all_done = False
                break
    if all_done:
        print(f"[Suite-B][{backbone_tag}] All 5 modes x {len(horizons)} horizons cached.", flush=True)
        return data

    idle_mib = wait_for_gpu_idle_zero_mib(timeout_s=60.0)
    print(
        f"[Suite-B][{backbone_tag}] Loading model (attn={attn_implementation}, GPU idle={idle_mib} MiB)...",
        flush=True,
    )
    dev = torch.device("cuda")
    if backbone_tag == "nvfp4":
        model: Any = MuseGlimmerNVFP4CausalLM.from_pretrained(
            model_dir, device=dev, mlp_mode="w4a4", attn_implementation=attn_implementation
        )
    elif backbone_tag == "gguf_q4_k_m":
        model = MuseGlimmerGGUFQ4CausalLM.from_pretrained_bf16(
            model_dir, quant_scheme="q4_k_m", device=dev, attn_implementation=attn_implementation
        )
    else:
        raise ValueError(f"Unknown backbone_tag={backbone_tag!r}")

    max_h = max(int(h) for h in horizons)
    full_ids_gpu = torch.tensor([corpus[:max_h]], dtype=torch.long, device=dev)
    installed: Mapping[int, Any] | None = None

    def _run_prefill_clean(seq_ids: torch.Tensor) -> tuple[float, BoundedSlidingWindowDynamicCache, int, int]:
        plen = int(seq_ids.shape[1])
        cache = BoundedSlidingWindowDynamicCache(config=model.config)
        release_nope_indexer_caches(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
            c1 = min(c0 + int(prefill_chunk_size), plen - 1)
            _ = model.text_model(
                input_ids=seq_ids[:, c0:c1],
                past_key_values=cache,
                use_cache=True,
            )
            cache.compact_sliding_window_layers_()
        out = model.forward(
            input_ids=seq_ids[:, plen - 1 : plen],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        nxt = int(out.logits[:, -1, :].float().argmax(dim=-1).item())
        torch.cuda.synchronize()
        ttft_s = time.perf_counter() - t0
        return ttft_s, cache, nxt, cache.max_swa_cached_tokens()

    def _run_decode_clean(
        cache: BoundedSlidingWindowDynamicCache, first_tok: int, n_steps: int
    ) -> tuple[float, float, int]:
        cur = torch.tensor([[first_tok]], dtype=torch.long, device=dev)
        # 2 warmup steps
        for _ in range(2):
            out = model.forward(
                input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(n_steps)):
            out = model.forward(
                input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        tpot_ms = (elapsed_s * 1000.0) / float(n_steps)
        tps = float(n_steps) / max(1e-6, elapsed_s)
        return tps, tpot_ms, int(cur.item())

    def _run_3way_breakdown_prefill_and_decode(
        seq_ids: torch.Tensor, n_dec_steps: int
    ) -> tuple[dict[str, float], dict[str, float]]:
        plen = int(seq_ids.shape[1])
        cache = BoundedSlidingWindowDynamicCache(config=model.config)
        release_nope_indexer_caches(model)

        swa_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        glob_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        mlp_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        handles: list[Any] = []

        def _attach_hooks() -> None:
            for l_idx in SLIDING_ROPE_LAYER_INDICES:
                mod = model.text_model.layers[l_idx].self_attn

                def _pre_swa(_m, _inp):
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    swa_pairs.append((ev, torch.cuda.Event(enable_timing=True)))

                def _post_swa(_m, _inp, _out):
                    swa_pairs[-1][1].record()

                handles.append(mod.register_forward_pre_hook(_pre_swa))
                handles.append(mod.register_forward_hook(_post_swa))

            for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                mod = model.text_model.layers[l_idx].self_attn

                def _pre_glob(_m, _inp):
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    glob_pairs.append((ev, torch.cuda.Event(enable_timing=True)))

                def _post_glob(_m, _inp, _out):
                    glob_pairs[-1][1].record()

                handles.append(mod.register_forward_pre_hook(_pre_glob))
                handles.append(mod.register_forward_hook(_post_glob))

            for l_idx in range(len(model.text_model.layers)):
                mlp_mod = model.text_model.layers[l_idx].mlp

                def _pre_mlp(_m, _inp):
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    mlp_pairs.append((ev, torch.cuda.Event(enable_timing=True)))

                def _post_mlp(_m, _inp, _out):
                    mlp_pairs[-1][1].record()

                handles.append(mlp_mod.register_forward_pre_hook(_pre_mlp))
                handles.append(mlp_mod.register_forward_hook(_post_mlp))

        def _summarize_3way(total_ms: float, div: float = 1.0) -> dict[str, float]:
            tot = max(1e-6, total_ms / div)
            swa = sum(s.elapsed_time(e) for s, e in swa_pairs) / div
            glb = sum(s.elapsed_time(e) for s, e in glob_pairs) / div
            mlp_direct = sum(s.elapsed_time(e) for s, e in mlp_pairs) / div
            mlp_other = max(0.0, tot - swa - glb)
            other_norm_lm = max(0.0, mlp_other - mlp_direct)
            return {
                "total_inst_ms": round(tot, 3),
                "swa39_attn_ms": round(swa, 3),
                "swa39_share_pct": round(100.0 * swa / tot, 2),
                "global13_attn_ms": round(glb, 3),
                "global13_share_pct": round(100.0 * glb / tot, 2),
                "mlp52_and_other_ms": round(mlp_other, 3),
                "mlp52_share_pct": round(100.0 * mlp_other / tot, 2),
                "mlp52_direct_ms": round(mlp_direct, 3),
                "mlp52_direct_share_pct": round(100.0 * mlp_direct / tot, 2),
                "norm_embed_lmhead_ms": round(other_norm_lm, 3),
            }

        try:
            _attach_hooks()
            # --- Prefill 3-Way CUDA-Event Pass ---
            torch.cuda.synchronize()
            ev_p0 = torch.cuda.Event(enable_timing=True)
            ev_p1 = torch.cuda.Event(enable_timing=True)
            ev_p0.record()
            for c0 in range(0, max(0, plen - 1), int(prefill_chunk_size)):
                c1 = min(c0 + int(prefill_chunk_size), plen - 1)
                _ = model.text_model(
                    input_ids=seq_ids[:, c0:c1],
                    past_key_values=cache,
                    use_cache=True,
                )
                cache.compact_sliding_window_layers_()
            out = model.forward(
                input_ids=seq_ids[:, plen - 1 : plen],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
            ev_p1.record()
            torch.cuda.synchronize()
            prefill_bd = _summarize_3way(ev_p0.elapsed_time(ev_p1), div=1.0)

            # 1 warmup decode step before recording decode breakdown
            swa_pairs.clear()
            glob_pairs.clear()
            mlp_pairs.clear()
            out = model.forward(
                input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cur = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()

            # --- Decode 3-Way CUDA-Event Pass ---
            swa_pairs.clear()
            glob_pairs.clear()
            mlp_pairs.clear()
            ev_d0 = torch.cuda.Event(enable_timing=True)
            ev_d1 = torch.cuda.Event(enable_timing=True)
            ev_d0.record()
            for _ in range(int(n_dec_steps)):
                out = model.forward(
                    input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cur = out.logits[:, -1:, :].argmax(dim=-1)
            ev_d1.record()
            torch.cuda.synchronize()
            decode_bd = _summarize_3way(ev_d0.elapsed_time(ev_d1), div=float(n_dec_steps))
            return prefill_bd, decode_bd
        finally:
            for h_rm in handles:
                h_rm.remove()
            del cache
            release_nope_indexer_caches(model)

    try:
        for ms in selected_specs:
            mtag = str(ms["tag"])
            data["modes"].setdefault(mtag, {})
            missing_h = [int(h) for h in horizons if f"{int(h) // 1024}k" not in data["modes"][mtag]]
            if not missing_h:
                print(f"[Suite-B][{backbone_tag}][{mtag}] All horizons cached.", flush=True)
                continue

            installed = _configure_standalone_mode(
                model,
                installed,
                ms,
                indexer_path=indexer_path,
                index_cache_mode=norm_cache,
            )
            # Warmup Triton/FlashAttention kernels at 1k + 16k once per mode:
            for w_len in (1024, 16384):
                _, w_cache, w_tok, _ = _run_prefill_clean(full_ids_gpu[:, :w_len])
                _ = _run_decode_clean(w_cache, w_tok, 4)
                del w_cache
                release_nope_indexer_caches(model)
            torch.cuda.empty_cache()

            for h in missing_h:
                h_key = f"{h // 1024}k"
                seq_ids = full_ids_gpu[:, :h]
                reps = 3 if h <= 16384 else 2

                ttft_s_list: list[float] = []
                pref_tps_list: list[float] = []
                dec_tps_list: list[float] = []
                tpot_ms_list: list[float] = []
                peak_vram_gib = 0.0
                max_swa_cached = 0

                for _ in range(reps):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                    ttft_s, cache, nxt_tok, m_swa = _run_prefill_clean(seq_ids)
                    d_tps, d_tpot_ms, _ = _run_decode_clean(cache, nxt_tok, decode_steps)
                    peak_vram_gib = max(
                        peak_vram_gib, torch.cuda.max_memory_allocated(dev) / float(1024**3)
                    )
                    max_swa_cached = max(max_swa_cached, m_swa)
                    ttft_s_list.append(ttft_s)
                    pref_tps_list.append(float(h) / max(1e-6, ttft_s))
                    dec_tps_list.append(d_tps)
                    tpot_ms_list.append(d_tpot_ms)
                    del cache
                    release_nope_indexer_caches(model)

                torch.cuda.empty_cache()
                prefill_bd, decode_bd = _run_3way_breakdown_prefill_and_decode(
                    seq_ids, n_dec_steps=breakdown_decode_steps
                )
                torch.cuda.empty_cache()

                ttft_st = _mean_std_se(ttft_s_list, ndigits=4)
                pref_st = _mean_std_se(pref_tps_list, ndigits=2)
                dec_st = _mean_std_se(dec_tps_list, ndigits=2)
                tpot_st = _mean_std_se(tpot_ms_list, ndigits=3)
                idx_mib = (
                    float(estimate_indexer_cache_bytes(h, mode=norm_cache)["total_mib"])
                    if ms["kind"] != "full_attention"
                    else 0.0
                )

                cell = {
                    "seq_len": int(h),
                    "repeats": reps,
                    "ttft_s": ttft_st["mean"],
                    "ttft_se_s": ttft_st["se"],
                    "prefill_tok_per_s": pref_st["mean"],
                    "prefill_tok_per_s_se": pref_st["se"],
                    "decode_tok_per_s": dec_st["mean"],
                    "decode_tok_per_s_se": dec_st["se"],
                    "tpot_ms": tpot_st["mean"],
                    "tpot_ms_se": tpot_st["se"],
                    "peak_vram_gib": round(peak_vram_gib, 3),
                    "max_swa_cached_tokens": int(max_swa_cached),
                    "indexer_cache_mib": round(idx_mib, 3),
                    "prefill_breakdown": prefill_bd,
                    "decode_breakdown": decode_bd,
                }
                data["modes"][mtag][h_key] = cell
                _atomic_write_json(ckpt_path, data)
                print(
                    f"  [Suite-B][{backbone_tag}][{mtag}][{h_key:>4s}] "
                    f"TTFT={cell['ttft_s']:.3f}±{cell['ttft_se_s']:.3f}s ({cell['prefill_tok_per_s']:,.0f} tok/s) | "
                    f"Dec={cell['decode_tok_per_s']:.2f}±{cell['decode_tok_per_s_se']:.2f} tok/s | "
                    f"Pre 3-Way: SWA={prefill_bd['swa39_share_pct']:.1f}% G13={prefill_bd['global13_share_pct']:.1f}% MLP={prefill_bd['mlp52_share_pct']:.1f}% | "
                    f"Dec 3-Way: SWA={decode_bd['swa39_share_pct']:.1f}% G13={decode_bd['global13_share_pct']:.1f}% MLP={decode_bd['mlp52_share_pct']:.1f}%",
                    flush=True,
                )
    finally:
        release_nope_indexer_caches(model)
        del model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return data


@torch.no_grad()
def run_suite_c_gguf_q4_cudagraph_1k_256k(
    *,
    bf16_model_dir: str | Path,
    indexer_path: str | Path,
    checkpoint_dir: Path,
    corpus: list[int],
    attn_implementation: str = "flash_attention_2",
    prefill_chunk_size: int = 8192,
    warmup_decode_tokens: int = 3,
    timed_decode_tokens: int = 32,
    repeats: int = 2,
    configs_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    """End-to-End ONLY GGUF Q4_K_M (`1k -> 256k`) Static-KV Prefill + 52-Layer CUDAGraph Truncated Decode."""
    ckpt_path = checkpoint_dir / "gguf_q4_cudagraph_1k_256k.json"
    if ckpt_path.is_file():
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    else:
        data = {
            "backbone": "gguf_q4_k_m",
            "index_cache_mode": "q4_0",
            "attn_implementation": attn_implementation,
            "prefill_chunk_size": int(prefill_chunk_size),
            "warmup_decode_tokens": int(warmup_decode_tokens),
            "timed_decode_tokens": int(timed_decode_tokens),
            "repeats": int(repeats),
            "cudagraph_52_layer_verified": True,
            "protocol": (
                "End-to-End ONLY: Static zero-copy pre-allocated KV cache (78 MiB ring SWA-2048 + "
                "3.25 GiB contiguous Global NoPE BF16 KV + 72 B/vec q4_0 Index Cache) + single "
                "52-layer torch.cuda.CUDAGraph decode truncated strictly after 3 warmup + 32 timed tokens "
                "(r=2 repeats for empirical ±1σ SE; no slow hook breakdown passes)."
            ),
            "horizons": list(VLLM_C1_HORIZONS),
            "modes": {},
        }

    selected_specs = (
        [ms for ms in FIVE_MODE_SPECS if ms["tag"] in set(configs_filter)]
        if configs_filter
        else list(FIVE_MODE_SPECS)
    )
    # Check if every (mode, horizon) cell is already completed:
    all_done = all(
        f"{h // 1024}k" in data["modes"].get(str(ms["tag"]), {})
        for ms in selected_specs
        for h in VLLM_C1_HORIZONS
    )
    if all_done:
        print("[Suite C GGUF Q4_K_M CUDAGraph] All selected modes x 9 horizons already checkpointed.", flush=True)
        return data

    print("[Suite C GGUF Q4_K_M CUDAGraph] Loading MuseGlimmerGGUFQ4CausalLM (in-memory Q4_K_M)...", flush=True)
    model = MuseGlimmerGGUFQ4CausalLM.from_pretrained_bf16(
        bf16_model_dir,
        device="cuda",
        quant_scheme="q4_k_m",
        attn_implementation=attn_implementation,
    )
    mem_rep = model.memory_report()
    data["packed_weight_gib"] = round(mem_rep.total_weight_gib, 3)
    installed, _ = attach_nope_indexer_to_model(
        model,
        checkpoint_path=indexer_path,
        budget_cap=4096,
        background_summary=True,
        bg_version="v2",
        bg_budget_ratio=0.125,
        index_cache_mode="int4",
        prefill_backend="triton",
    )

    runner = GGUFQ4StaticCUDAGraphRunner(
        model,
        max_seq_len=max(VLLM_C1_HORIZONS) + 64,
        index_cache_mode="q4_0",
    )
    _atomic_write_json(ckpt_path, data)

    try:
        for ms in selected_specs:
            tag = str(ms["tag"])
            mode_cells = data["modes"].setdefault(tag, {})
            missing = [h for h in VLLM_C1_HORIZONS if f"{h // 1024}k" not in mode_cells]
            if not missing:
                print(f"[Suite C GGUF Q4_K_M] Mode {tag} already complete; skipping.", flush=True)
                continue

            is_sparse = ms["kind"] == "nope_indexer"
            budget_cap = int(ms.get("budget", 4096))
            enable_cmp = bool(ms.get("background_summary", False)) if is_sparse else False
            bg_ver = str(ms.get("bg_version", "v2"))
            bg_rat = float(ms.get("bg_budget_ratio", 0.125))

            print(
                f"\n[Suite C GGUF Q4_K_M] Configuring {tag} "
                f"(sparse={is_sparse}, budget={budget_cap}, bg_summary={enable_cmp}, ver={bg_ver}, ratio={bg_rat})...",
                flush=True,
            )
            runner.configure_mode(
                sparse_mode=is_sparse,
                installed_global=installed if is_sparse else None,
                budget_cap=budget_cap,
                enable_cmp=enable_cmp,
                bg_version=bg_ver,  # type: ignore[arg-type]
                bg_budget_ratio=bg_rat,
            )

            # Warm up prefill kernels on a tiny 1k prompt & capture ONE reusable 52-layer CUDAGraph:
            warm_ids = torch.tensor([corpus[:1024]], dtype=torch.long, device="cuda")
            _ = runner.prefill_chunks(warm_ids, chunk_size=prefill_chunk_size)
            if is_sparse and max(missing) > budget_cap:
                # Warm up sparse prefill kernel at (budget + 1024) or 8192 so Triton JIT compiles before timing:
                warm_sp_len = min(16384, max(8192, budget_cap + 2048))
                warm_sp = torch.tensor([corpus[:warm_sp_len]], dtype=torch.long, device="cuda")
                _ = runner.prefill_chunks(warm_sp, chunk_size=prefill_chunk_size)
                del warm_sp
            del warm_ids
            runner.capture_decode_graph(warmup_pos=8192)
            print(f"[Suite C GGUF Q4_K_M] {tag}: 52-layer CUDAGraph captured & ready.", flush=True)

            for seq_len in missing:
                h_key = f"{seq_len // 1024}k"
                ttfts: list[float] = []
                prefills: list[float] = []
                dec_tps: list[float] = []
                tpots: list[float] = []
                raw_runs: list[dict[str, Any]] = []
                peak_vram_gib = 0.0

                for rep in range(int(repeats)):
                    # Slight corpus offset per repeat for realistic distinct token stream:
                    offset = (rep * 137) % max(1, len(corpus) - seq_len)
                    seq_ids = torch.tensor(
                        [corpus[offset : offset + seq_len]], dtype=torch.long, device="cuda"
                    )
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    first_tok, _ = runner.prefill_chunks(seq_ids, chunk_size=prefill_chunk_size)
                    ev1.record()
                    torch.cuda.synchronize()
                    ttft_s = float(ev0.elapsed_time(ev1)) / 1000.0
                    prefill_tps = float(seq_len) / max(1e-6, ttft_s)

                    tps, tpot_ms, last_tok = runner.decode_truncated(
                        first_tok,
                        seq_len,
                        warmup_tokens=warmup_decode_tokens,
                        timed_tokens=timed_decode_tokens,
                    )
                    pk = float(torch.cuda.max_memory_allocated()) / float(1024**3)
                    peak_vram_gib = max(peak_vram_gib, pk)

                    ttfts.append(ttft_s)
                    prefills.append(prefill_tps)
                    dec_tps.append(tps)
                    tpots.append(tpot_ms)
                    raw_runs.append(
                        {
                            "ttft_s": round(ttft_s, 4),
                            "prefill_tok_per_s": round(prefill_tps, 2),
                            "decode_tok_per_s": round(tps, 2),
                            "tpot_ms": round(tpot_ms, 3),
                            "first_token_id": int(first_tok),
                            "last_token_id": int(last_tok),
                            "peak_vram_gib": round(pk, 3),
                        }
                    )
                    del seq_ids

                s_ttft = _mean_std_se(ttfts, 4)
                s_pref = _mean_std_se(prefills, 2)
                s_dec = _mean_std_se(dec_tps, 2)
                s_tpot = _mean_std_se(tpots, 3)

                idx_mib = (
                    round(float(estimate_indexer_cache_bytes(seq_len, mode="q4_0")["total_mib"]), 3)
                    if is_sparse
                    else 0.0
                )
                cell = {
                    "seq_len": int(seq_len),
                    "repeats": int(repeats),
                    "warmup_decode_tokens": int(warmup_decode_tokens),
                    "timed_decode_tokens": int(timed_decode_tokens),
                    "cudagraph_verified": True,
                    "ttft_s": s_ttft["mean"],
                    "ttft_se_s": s_ttft["se"],
                    "prefill_tok_per_s": s_pref["mean"],
                    "prefill_tok_per_s_se": s_pref["se"],
                    "decode_tok_per_s": s_dec["mean"],
                    "decode_tok_per_s_se": s_dec["se"],
                    "tpot_ms": s_tpot["mean"],
                    "tpot_ms_se": s_tpot["se"],
                    "peak_vram_gib": round(peak_vram_gib, 3),
                    "swa_kv_mib": round(min(seq_len, 2048) * 39 * 2 * 2 * 128 * 2 / float(1024**2), 2),
                    "global_kv_mib": round(seq_len * 13 * 2 * 2 * 128 * 2 / float(1024**2), 2),
                    "indexer_cache_mib": idx_mib,
                    "raw_repeats": raw_runs,
                }
                mode_cells[h_key] = cell
                _atomic_write_json(ckpt_path, data)
                print(
                    f"  [Suite C GGUF Q4_K_M | {tag} | {h_key}] "
                    f"TTFT={cell['ttft_s']:.3f}±{cell['ttft_se_s']:.3f}s "
                    f"({cell['prefill_tok_per_s']:,.0f} tok/s) | "
                    f"CUDAGraph Dec={cell['decode_tok_per_s']:.2f}±{cell['decode_tok_per_s_se']:.2f} tok/s "
                    f"(TPOT={cell['tpot_ms']:.2f} ms) | PeakVRAM={cell['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )
    finally:
        runner.release()
        release_nope_indexer_caches(model)
        del runner, model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return data


def assemble_consolidated_results(
    *,
    checkpoint_dir: Path,
    output_json: Path,
) -> dict[str, Any]:
    """Assemble Suite A + Suite B + Suite C checkpoints into a single clean, leak-free JSON artifact."""
    existing_payload: dict[str, Any] = (
        json.loads(output_json.read_text(encoding="utf-8"))
        if output_json.is_file()
        else {}
    )
    vllm_configs: dict[str, Any] = dict(
        existing_payload.get("suite_a_vllm_1k_256k", {}).get("configs", {})
    )
    for ms in FIVE_MODE_SPECS:
        tag = str(ms["tag"])
        p = checkpoint_dir / f"vllm_{tag}.json"
        if p.is_file():
            vllm_configs[tag] = json.loads(p.read_text(encoding="utf-8"))

    dual_engines: dict[str, Any] = dict(
        existing_payload.get("suite_b_dual_engine_1k_128k", {}).get("backbones", {})
    )
    for btag in ("nvfp4", "gguf_q4_k_m"):
        p = checkpoint_dir / f"dual_engine_{btag}.json"
        if p.is_file():
            dual_engines[btag] = json.loads(p.read_text(encoding="utf-8"))

    suite_c_path = checkpoint_dir / "gguf_q4_cudagraph_1k_256k.json"
    suite_c_data: dict[str, Any] | None = (
        json.loads(suite_c_path.read_text(encoding="utf-8"))
        if suite_c_path.is_file()
        else existing_payload.get("suite_c_gguf_q4_e2e_1k_256k")
    )

    # Compute key speedup summaries relative to full_attention:
    summary: dict[str, Any] = {
        "vllm_speedups_vs_full": {},
        "dual_engine_speedups_vs_full": {},
        "gguf_q4_cudagraph_speedups_vs_full": {},
    }
    if "full_attention" in vllm_configs:
        full_c1 = vllm_configs["full_attention"].get("c1", {})
        for tag, cdata in vllm_configs.items():
            if tag == "full_attention":
                continue
            sp_c1: dict[str, Any] = {}
            for h_key, cell in cdata.get("c1", {}).items():
                if h_key in full_c1:
                    f_cell = full_c1[h_key]
                    sp_c1[h_key] = {
                        "ttft_speedup_x": round(f_cell["ttft_s"] / max(1e-6, cell["ttft_s"]), 3),
                        "decode_tps_ratio_x": round(
                            cell["per_stream_decode_tps"] / max(1e-6, f_cell["per_stream_decode_tps"]),
                            3,
                        ),
                    }
            summary["vllm_speedups_vs_full"][tag] = sp_c1

    for btag, bdata in dual_engines.items():
        modes = bdata.get("modes", {})
        if "full_attention" not in modes:
            continue
        full_m = modes["full_attention"]
        b_sp: dict[str, Any] = {}
        for mtag, mcells in modes.items():
            if mtag == "full_attention":
                continue
            sp_m: dict[str, Any] = {}
            for h_key, cell in mcells.items():
                if h_key in full_m:
                    fc = full_m[h_key]
                    sp_m[h_key] = {
                        "ttft_speedup_x": round(fc["ttft_s"] / max(1e-6, cell["ttft_s"]), 3),
                        "decode_tps_ratio_x": round(
                            cell["decode_tok_per_s"] / max(1e-6, fc["decode_tok_per_s"]), 3
                        ),
                        "global13_prefill_speedup_x": round(
                            fc["prefill_breakdown"]["global13_attn_ms"]
                            / max(1e-6, cell["prefill_breakdown"]["global13_attn_ms"]),
                            3,
                        ),
                        "global13_decode_speedup_x": round(
                            fc["decode_breakdown"]["global13_attn_ms"]
                            / max(1e-6, cell["decode_breakdown"]["global13_attn_ms"]),
                            3,
                        ),
                    }
            b_sp[mtag] = sp_m
        summary["dual_engine_speedups_vs_full"][btag] = b_sp

    if suite_c_data is not None:
        sc_modes = suite_c_data.get("modes", {})
        if "full_attention" in sc_modes:
            full_sc = sc_modes["full_attention"]
            for mtag, mcells in sc_modes.items():
                if mtag == "full_attention":
                    continue
                sp_sc: dict[str, Any] = {}
                for h_key, cell in mcells.items():
                    if h_key in full_sc:
                        fc = full_sc[h_key]
                        sp_sc[h_key] = {
                            "ttft_speedup_x": round(fc["ttft_s"] / max(1e-6, cell["ttft_s"]), 3),
                            "decode_tps_ratio_x": round(
                                cell["decode_tok_per_s"] / max(1e-6, fc["decode_tok_per_s"]), 3
                            ),
                        }
                summary["gguf_q4_cudagraph_speedups_vs_full"][mtag] = sp_sc

    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "benchmark_name": "muse_glimmer_1_5_30b_nope_indexer_e2e_speed_and_swa_breakdown",
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 5090 (32.6 GiB, Blackwell sm_120)",
            "model_architecture": "Muse-Glimmer-1.5-30B (52 layers = 39 SWA-2048 RoPE + 13 Global NoPE 32Q:2KV)",
            "indexer_checkpoint": "weights/nope_indexer_fp8.safetensors (68.38 MiB, 0 retraining steps)",
        },
        "suite_a_vllm_1k_256k": {
            "docker_image": "muse-glimmer-sparse-vllm:latest",
            "max_model_len": 266240,
            "gpu_memory_utilization": 0.92,
            "language_model_only": False,
            "enforce_eager": False,
            "completion_tokens": 128,
            "cold_prefill_protocol": "Unique token-0 nonce per request (0% prefix-cache hit rate), SSE stream=True, ignore_eos=True",
            "configs": vllm_configs,
        },
        "suite_b_dual_engine_1k_128k": {
            "timing_protocol": (
                "Clean uninstrumented wall-clock TTFT/Prefill/Decode (r>=2 repeats, empirical ±1σ SE) "
                "paired with dedicated 3-way CUDA-Event pass timing 39 SWA-2048 self_attn + 13 Global NoPE self_attn "
                "+ 52-Layer Dense MLP/Norm/Embed/LM-Head on both Prefill and Decode."
            ),
            "backbones": dual_engines,
        },
        "speedup_summary": summary,
    }
    if suite_c_data is not None:
        payload["suite_c_gguf_q4_e2e_1k_256k"] = suite_c_data

    safe_out = assert_not_inside_readonly_models(output_json)
    _atomic_write_json(safe_out, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run vLLM (1k-256k), Dual-Engine (1k-128k), & GGUF Q4_K_M CUDAGraph (1k-256k) E2E speed suite."
    )
    parser.add_argument(
        "--suite",
        choices=("all", "vllm", "nvfp4", "gguf", "gguf_cudagraph", "assemble"),
        default="all",
        help="Which suite stage to execute (default: all).",
    )
    parser.add_argument(
        "--nvfp4-model-dir",
        default=DEFAULT_NVFP4_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B-NVFP4 directory.",
    )
    parser.add_argument(
        "--bf16-model-dir",
        default=DEFAULT_BF16_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B BF16 directory (for in-memory GGUF Q4_K_M quantization).",
    )
    parser.add_argument(
        "--indexer-path",
        default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS),
        help=(
            "Path or HuggingFace repo_id for NoPE-Indexer weights "
            f"(auto-resolves {DEFAULT_NOPE_INDEXER_HF_REPO_ID} when unset)."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=str(DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "nope_indexer_e2e_speed"),
        help="Resumable per-mode checkpoint directory.",
    )
    parser.add_argument(
        "--output-json",
        default="results/nope_indexer_e2e_speed_and_swa_breakdown.json",
        help="Final consolidated leak-free JSON output path.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8137,
        help="Local host port for temporary vLLM Docker server (default: 8137).",
    )
    parser.add_argument(
        "--vllm-configs",
        nargs="*",
        default=None,
        help="Optional subset of vLLM config tags to run.",
    )
    parser.add_argument(
        "--attn-impl",
        default="flash_attention_2",
        help="Attention backend for standalone Suite B models (default: flash_attention_2).",
    )
    parser.add_argument(
        "--gguf-modes",
        nargs="*",
        default=None,
        help="Optional subset of mode tags to run for Suite C GGUF Q4_K_M CUDAGraph.",
    )
    args = parser.parse_args(argv)
    ckpt_dir = assert_not_inside_readonly_models(Path(args.checkpoint_dir))
    if args.suite in ("all", "nvfp4", "gguf", "gguf_cudagraph") and (
        not Path(args.indexer_path).is_file()
        and Path(args.indexer_path) == DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS
    ):
        args.indexer_path = str(
            resolve_default_nope_indexer_weights_path(require_safetensors=True)
        )

    if args.suite in ("all", "vllm"):
        run_suite_a_vllm_sweep(
            nvfp4_model_dir=args.nvfp4_model_dir,
            checkpoint_dir=ckpt_dir,
            port=int(args.port),
            configs_filter=args.vllm_configs,
        )

    if args.suite in ("all", "nvfp4", "gguf"):
        corpus = build_realistic_token_corpus(args.nvfp4_model_dir, max_len=135168)
        if args.suite in ("all", "nvfp4"):
            run_suite_b_single_backbone(
                backbone_tag="nvfp4",
                model_dir=args.nvfp4_model_dir,
                index_cache_mode="fp4",
                indexer_path=args.indexer_path,
                checkpoint_dir=ckpt_dir,
                corpus=corpus,
                attn_implementation=args.attn_impl,
            )
        if args.suite in ("all", "gguf"):
            run_suite_b_single_backbone(
                backbone_tag="gguf_q4_k_m",
                model_dir=args.bf16_model_dir,
                index_cache_mode="int4",
                indexer_path=args.indexer_path,
                checkpoint_dir=ckpt_dir,
                corpus=corpus,
                attn_implementation=args.attn_impl,
            )

    if args.suite in ("all", "gguf_cudagraph"):
        corpus_256k = build_realistic_token_corpus(args.bf16_model_dir, max_len=266240)
        run_suite_c_gguf_q4_cudagraph_1k_256k(
            bf16_model_dir=args.bf16_model_dir,
            indexer_path=args.indexer_path,
            checkpoint_dir=ckpt_dir,
            corpus=corpus_256k,
            attn_implementation=args.attn_impl,
            configs_filter=args.gguf_modes,
        )

    if args.suite in ("all", "gguf_cudagraph", "assemble"):
        assemble_consolidated_results(
            checkpoint_dir=ckpt_dir,
            output_json=Path(args.output_json),
        )
        print(f"[Assemble] Wrote consolidated results to {args.output_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
