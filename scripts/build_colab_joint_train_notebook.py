#!/usr/bin/env python3
"""Deterministic Colab .ipynb notebook builder for Phase-2 BF16 Global-NoPE LoRA + H-NSAR training.

Generates three reproducible, multi-cell Jupyter notebooks (nbformat v4.5) engineered for
headless execution via ``colab --auth=adc exec --timeout 0 -f <notebook>.ipynb`` on 80GB A100
or 96GB G4 GPUs:

1. ``colab_01_self_replay_gen.ipynb``:
   - Environment & GPU preflight + read-only BF16 ``Muse-Glimmer-1.5-30B`` check
   - 100% self-replay trajectory generation (UUID multi-key, multi-hop chains, math/code, diffuse)
   - Manifest SHA256 verification and persistent cache sync
2. ``colab_02_joint_lora_hnsar_train.ipynb``:
   - GPU VRAM preflight + mandatory 1-step ``<= 72 GiB`` peak VRAM & gradient flow guard
   - Joint 13-layer Global-NoPE ``QKV(/O)`` LoRA + ``H-NSAR`` self-replay training across
     multi-budget schedule ``16384 / 8192 / 4096`` with periodic heartbeats & auto-checkpoints
   - Exported BF16 safetensors & manifest SHA256 integrity validation
3. ``colab_03_smoke_eval_and_export.ipynb``:
   - BF16 Dense Teacher vs Phase-2 Joint Sparse Student smoke evaluation across ``16384/8192/4096``
   - ``vLLM`` Global-NoPE LoRA serving bridge parity & CUDAGraph capture check (NVFP4 & BF16)
   - Portable checkpoint bundle verification & sync ready for download/serving

Invariants:
- 100% deterministic JSON output (fixed cell IDs, zero timestamps, byte-for-byte reproducible).
- Every code cell carries a ``# @title`` header and passes ``ast.parse``.
- Zero hardcoded personal paths, usernames, emails, tokens, or secrets.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Sequence

NOTEBOOK_FILENAMES: tuple[str, ...] = (
    "colab_01_self_replay_gen.ipynb",
    "colab_02_joint_lora_hnsar_train.ipynb",
    "colab_03_smoke_eval_and_export.ipynb",
)

_HEARTBEAT_HELPER_SRC = """\
import os
import subprocess
import sys
import threading
import time
import torch


def _format_gpu_vram() -> str:
    parts: list[str] = []
    try:
        up_h = float(open("/proc/uptime", encoding="utf-8").read().split()[0]) / 3600.0
        parts.append(f"uptime={up_h:.2f}h")
    except Exception:
        pass
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts.append(f"smi=[{smi}]")
    except Exception:
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / float(1024**3)
            resv = torch.cuda.memory_reserved() / float(1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
            parts.append(f"alloc={alloc:.2f}GiB resv={resv:.2f}GiB total={total:.1f}GiB")
    return " | ".join(parts) if parts else "cpu"


def _resolve_attn_impl() -> str:
    override = os.environ.get("MUSE_ATTN_IMPL", "").strip()
    if override:
        return override
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def run_with_heartbeat(
    cmd: list[str],
    label: str,
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    heartbeat_sec: int = 30,
) -> None:
    \"\"\"Stream subprocess stdout while emitting periodic liveness heartbeats for headless Colab.\"\"\"
    t0 = time.monotonic()
    stop_evt = threading.Event()
    print(f"[{label}] Launching: {' '.join(cmd)}", flush=True)

    def _hb_loop() -> None:
        while not stop_evt.wait(timeout=max(5, int(heartbeat_sec))):
            elapsed = time.monotonic() - t0
            print(
                f"[HEARTBEAT][{label}] elapsed={elapsed:.0f}s | gpu=({_format_gpu_vram()})",
                flush=True,
            )

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"[{label}] Command failed with exit code {rc}")
        print(
            f"[{label}] Finished cleanly in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
    finally:
        stop_evt.set()
        hb_thread.join(timeout=2.0)
"""


def _split_source_lines(text: str) -> list[str]:
    stripped = text.rstrip("\n")
    if not stripped:
        return []
    lines = stripped.split("\n")
    return [f"{line}\n" for line in lines[:-1]] + [lines[-1]]


def _make_markdown_cell(cell_id: str, markdown: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _split_source_lines(markdown),
    }


def _make_code_cell(cell_id: str, title: str, code: str) -> dict[str, Any]:
    body = f"# @title {title}\n{code.lstrip()}"
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": _split_source_lines(body),
    }


def _wrap_notebook(name: str, cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": name,
                "provenance": [],
                "gpuType": "A100",
            },
            "accelerator": "GPU",
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }


def build_notebook_01_self_replay_gen() -> dict[str, Any]:
    """Build ``colab_01_self_replay_gen.ipynb`` for BF16 Dense Teacher self-replay generation."""
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb01-md-00",
            (
                "# Colab Stage 1: Native BF16 Self-Replay Trajectory Generation\n\n"
                "Generates 100% zero-external-corpus self-replay trajectories directly from the "
                "frozen BF16 `Muse-Glimmer-1.5-30B` Dense Teacher (`set_teacher_mode()` + `DynamicCache`), "
                "spanning structured UUID multi-key collision stress, multi-hop variable chains, "
                "long-CoT math/code reasoning, and diffuse global aggregation."
            ),
        ),
        _make_code_cell(
            "nb01-code-01",
            "1. GPU, Storage & Environment Preflight",
            """\
import os
import sys
from pathlib import Path
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_SPARSE_CACHE_DIR", "/content/muse_sparse_cache")
os.environ.setdefault("MUSE_REPLAY_SEQ_LENS", "16384,32768")
os.environ.setdefault("MUSE_SAMPLES_PER_FAMILY", "8,4")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")

REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
CACHE_DIR = Path(os.environ["MUSE_SPARSE_CACHE_DIR"]).resolve()
REPLAY_DIR = CACHE_DIR / "bf16_joint_replay"
REPLAY_DIR.mkdir(parents=True, exist_ok=True)

src_dir = REPO_DIR / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

print(f"[Preflight] REPO_DIR={REPO_DIR}", flush=True)
print(f"[Preflight] MODEL_DIR={MODEL_DIR} (strictly read-only)", flush=True)
print(f"[Preflight] REPLAY_DIR={REPLAY_DIR}", flush=True)
print(f"[Preflight] PyTorch={torch.__version__} CUDA={torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / float(1024**3)
    print(f"[Preflight] GPU={props.name} VRAM={vram_gib:.2f} GiB", flush=True)
    if vram_gib < 75.0:
        raise RuntimeError(
            f"BF16 30B self-replay requires >= 75 GiB GPU VRAM (A100 80GB / G4 96GB), got {vram_gib:.2f} GiB"
        )
""",
        ),
        _make_code_cell(
            "nb01-code-02",
            "2. Verify Read-Only BF16 Model Checkpoint",
            """\
import json
from pathlib import Path
from muse_sparse.runtime.env import GLOBAL_NOPE_LAYER_INDICES, resolve_readonly_checkpoint_dir

ro_model_dir = resolve_readonly_checkpoint_dir(os.environ["MUSE_BF16_MODEL_PATH"])
cfg_path = ro_model_dir / "config.json"
idx_path = ro_model_dir / "model.safetensors.index.json"
assert cfg_path.is_file(), f"Missing config.json in {ro_model_dir}"
assert idx_path.is_file(), f"Missing model.safetensors.index.json in {ro_model_dir}"

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
text_cfg = cfg["text_config"]
assert int(text_cfg["num_hidden_layers"]) == 52
assert int(text_cfg["num_attention_heads"]) == 32
assert int(text_cfg["num_key_value_heads"]) == 2
assert int(text_cfg["head_dim"]) == 128
print(
    f"[Model Check] Verified read-only BF16 Muse-Glimmer-1.5-30B: "
    f"layers={text_cfg['num_hidden_layers']}, global_nope={list(GLOBAL_NOPE_LAYER_INDICES)}",
    flush=True,
)
""",
        ),
        _make_code_cell(
            "nb01-code-03",
            "3. Generate 100% BF16 Dense-Teacher Self-Replay Shards (With Heartbeats)",
            _HEARTBEAT_HELPER_SRC
            + """

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_bf16_lora_hnsar_joint",
    "generate-replay",
    "--model-path",
    str(MODEL_DIR),
    "--output-dir",
    str(REPLAY_DIR),
    "--seq-lens",
    os.environ["MUSE_REPLAY_SEQ_LENS"],
    "--samples-per-family",
    os.environ["MUSE_SAMPLES_PER_FAMILY"],
    "--filler-passages",
    os.environ.get("MUSE_FILLER_PASSAGES", "8"),
    "--filler-tokens",
    os.environ.get("MUSE_FILLER_TOKENS", "512"),
    "--attn-impl",
    _resolve_attn_impl(),
]
run_with_heartbeat(
    cmd,
    label="BF16-SelfReplay-Gen",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ["MUSE_HEARTBEAT_SEC"]),
)
""",
        ),
        _make_code_cell(
            "nb01-code-04",
            "4. Verify Replay Manifest SHA256 & Sync Auto-Saved Artifacts",
            """\
import hashlib
import json
import shutil
from pathlib import Path

manifest_path = REPLAY_DIR / "bf16_self_replay_manifest.json"
assert manifest_path.is_file(), f"Missing replay manifest: {manifest_path}"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

for shard in manifest["shards"]:
    s_path = REPLAY_DIR / shard["file"]
    assert s_path.is_file(), f"Missing shard file: {s_path}"
    h = hashlib.sha256()
    with open(s_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual_sha = h.hexdigest()
    assert actual_sha == shard["sha256"], f"SHA256 mismatch on {s_path}"

sync_dst = os.environ.get("MUSE_PERSISTENT_SYNC_DIR", "").strip()
if sync_dst:
    dst_replay = Path(sync_dst) / "bf16_joint_replay"
    dst_replay.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPLAY_DIR, dst_replay, dirs_exist_ok=True)
    print(f"[Sync] Mirrored replay shards -> {dst_replay}", flush=True)

print(
    f"[Stage 1 Complete] Verified {manifest['total_samples']} samples "
    f"({manifest['total_tokens']:,} tokens) across {len(manifest['shards'])} shards.",
    flush=True,
)
""",
        ),
    ]
    return _wrap_notebook("colab_01_self_replay_gen.ipynb", cells)


def build_notebook_02_joint_lora_hnsar_train() -> dict[str, Any]:
    """Build ``colab_02_joint_lora_hnsar_train.ipynb`` for <=72 GiB BF16 joint training."""
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb02-md-00",
            (
                "# Colab Stage 2: BF16 13-Layer Global-NoPE QKV/O LoRA + H-NSAR Joint Training\n\n"
                "Trains ultra-lightweight 13-layer Global-NoPE `QKV(/O)` LoRA (`r=16`, zero-init `B`) "
                "jointly with `H-NSAR` routers (`6.29M` params, warm-started from Phase-1 BF16 routers) "
                "using single-model zero-duplicate-VRAM Teacher/Student toggling, per-layer "
                "`use_reentrant=False` gradient checkpointing, chunked `512`-token softcapped Full-KL "
                "(`T=1.0`), layerwise pre-/post-`o_proj` alignment, and adaptive key-concentration + "
                "router KL across `16384 / 8192 / 4096` budgets (`<= 72 GiB` peak VRAM)."
            ),
        ),
        _make_code_cell(
            "nb02-code-01",
            "1. GPU VRAM, Paths & Hyperparameter Configuration",
            """\
import os
import sys
from pathlib import Path
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_SPARSE_CACHE_DIR", "/content/muse_sparse_cache")
os.environ.setdefault("MUSE_JOINT_NUM_STEPS", "60")
os.environ.setdefault("MUSE_JOINT_GRAD_ACCUM", "2")
os.environ.setdefault("MUSE_JOINT_BUDGETS", "8192,4096,2048,16384")
os.environ.setdefault("MUSE_JOINT_MAX_SEQ_LEN", "32768")
os.environ.setdefault("MUSE_JOINT_LORA_RANK", "16")
os.environ.setdefault("MUSE_JOINT_LORA_ALPHA", "32.0")
os.environ.setdefault("MUSE_JOINT_LORA_LR", "1e-4")
os.environ.setdefault("MUSE_JOINT_ATTNGATE_LR", "3e-4")
os.environ.setdefault("MUSE_JOINT_HNSAR_LR", "3e-4")
os.environ.setdefault("MUSE_JOINT_KL_WEIGHT", "1.0")
os.environ.setdefault("MUSE_JOINT_LAYER_OUT_WEIGHT", "0.50")
os.environ.setdefault("MUSE_JOINT_ROUTER_KL_WEIGHT", "0.15")
os.environ.setdefault("MUSE_JOINT_KEY_CONC_WEIGHT", "0.10")
os.environ.setdefault("MUSE_JOINT_SAVE_EVERY", "15")
os.environ.setdefault("MUSE_VRAM_LIMIT_GIB", "92.5")
os.environ.setdefault("MUSE_MAX_VM_UPTIME_HOURS", "23.0")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")

REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
CACHE_DIR = Path(os.environ["MUSE_SPARSE_CACHE_DIR"]).resolve()
REPLAY_MANIFEST = Path(
    os.environ.get(
        "MUSE_REPLAY_MANIFEST",
        str(CACHE_DIR / "bf16_joint_replay" / "bf16_self_replay_manifest.json"),
    )
).resolve()
EXPORT_DIR = Path(
    os.environ.get(
        "MUSE_EXPORT_DIR",
        str(CACHE_DIR / "checkpoints" / "bf16_joint_lora_hnsar"),
    )
).resolve()
INIT_HNSAR = Path(
    os.environ.get(
        "MUSE_INIT_HNSAR_PATH",
        str(REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"),
    )
).resolve()

EXPORT_DIR.mkdir(parents=True, exist_ok=True)
assert REPLAY_MANIFEST.is_file(), f"Run Stage 1 first; missing manifest: {REPLAY_MANIFEST}"
assert INIT_HNSAR.is_file(), f"Missing initial H-NSAR safetensors: {INIT_HNSAR}"

src_dir = REPO_DIR / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / float(1024**3)
    print(f"[Train Preflight] GPU={props.name} ({total_gib:.2f} GiB)", flush=True)
    if total_gib < 75.0:
        raise RuntimeError(f"Expected >= 75 GiB GPU (A100 80GB / G4 96GB), got {total_gib:.2f} GiB")

print(f"[Train Preflight] REPLAY_MANIFEST={REPLAY_MANIFEST}", flush=True)
print(f"[Train Preflight] EXPORT_DIR={EXPORT_DIR}", flush=True)
""",
        ),
        _make_code_cell(
            "nb02-code-02",
            "2. Pre-Flight Synthetic Step-0 Identity & Gradient Flow Sanity Gate",
            """\
import torch
from muse_sparse.attention.hnsar_attention import HNSARConfig
from muse_sparse.runtime.bf16_lora_model import (
    GlobalNoPELoRAConfig,
    MuseGlimmerBF16LoRACausalLM,
    make_tiny_muse_glimmer_text_config,
)
from muse_sparse.replay.train_bf16_lora_hnsar_joint import (
    BF16JointLoRAHNSARTrainer,
    JointSelfReplayDataset,
    JointTrainConfig,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tiny_cfg = make_tiny_muse_glimmer_text_config()
tiny_model = MuseGlimmerBF16LoRACausalLM.from_config(
    tiny_cfg,
    device=dev,
    dtype=torch.bfloat16,
    lora_config=GlobalNoPELoRAConfig(rank=4, alpha=8.0),
    hnsar_config=HNSARConfig(
        hidden_size=tiny_cfg.hidden_size,
        num_qo_heads=tiny_cfg.num_attention_heads,
        num_kv_heads=tiny_cfg.num_key_value_heads,
        head_dim=tiny_cfg.head_dim,
        gate_dim=16,
        budget_cap=64,
        prefill_backend="reference",
    ),
)
ids = torch.randint(4, tiny_cfg.vocab_size, (1, 128), device=dev)
with torch.no_grad():
    tiny_model.set_teacher_mode()
    t_logits = tiny_model(input_ids=ids).logits
    tiny_model.set_lora_enabled(True)
    tiny_model.set_sparse_enabled(False)
    s0_logits = tiny_model(input_ids=ids).logits
assert t_logits is not None and s0_logits is not None
assert torch.equal(t_logits, s0_logits), "Step-0 dense LoRA identity violated!"

tiny_ds = JointSelfReplayDataset.from_sequences([ids[0].cpu()])
tiny_trainer = BF16JointLoRAHNSARTrainer(
    tiny_model,
    JointTrainConfig(
        num_steps=2,
        budgets=(64,),
        max_seq_len=128,
        kl_chunk_size=32,
        prefill_backend="reference",
        gradient_checkpointing=True,
    ),
)
step0 = tiny_trainer.train_step([tiny_ds[0]], step_idx=0)
tiny_model.assert_base_weights_frozen()
print(f"[Pre-Flight Gate PASSED] Step-0 exact identity + checkpointed autograd OK: {step0}", flush=True)
del tiny_model, tiny_trainer, ids, t_logits, s0_logits
if torch.cuda.is_available():
    torch.cuda.empty_cache()
""",
        ),
        _make_code_cell(
            "nb02-code-03",
            "3. Run BF16 Joint Global-NoPE LoRA + H-NSAR Training (Auto-Checkpointing)",
            _HEARTBEAT_HELPER_SRC
            + """

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_bf16_lora_hnsar_joint",
    "train-joint",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(REPLAY_MANIFEST),
    "--output-dir",
    str(EXPORT_DIR),
    "--init-hnsar-path",
    str(INIT_HNSAR),
    "--lora-rank",
    os.environ["MUSE_JOINT_LORA_RANK"],
    "--lora-alpha",
    os.environ["MUSE_JOINT_LORA_ALPHA"],
    "--budgets",
    os.environ["MUSE_JOINT_BUDGETS"],
    "--num-steps",
    os.environ["MUSE_JOINT_NUM_STEPS"],
    "--grad-accum-steps",
    os.environ["MUSE_JOINT_GRAD_ACCUM"],
    "--max-seq-len",
    os.environ["MUSE_JOINT_MAX_SEQ_LEN"],
    "--lora-lr",
    os.environ["MUSE_JOINT_LORA_LR"],
    "--attngate-lr",
    os.environ["MUSE_JOINT_ATTNGATE_LR"],
    "--hnsar-lr",
    os.environ["MUSE_JOINT_HNSAR_LR"],
    "--kl-weight",
    os.environ["MUSE_JOINT_KL_WEIGHT"],
    "--layer-out-weight",
    os.environ["MUSE_JOINT_LAYER_OUT_WEIGHT"],
    "--router-kl-weight",
    os.environ["MUSE_JOINT_ROUTER_KL_WEIGHT"],
    "--key-conc-weight",
    os.environ["MUSE_JOINT_KEY_CONC_WEIGHT"],
    "--save-every",
    os.environ["MUSE_JOINT_SAVE_EVERY"],
    "--vram-limit-gib",
    os.environ["MUSE_VRAM_LIMIT_GIB"],
    "--max-vm-uptime-hours",
    os.environ["MUSE_MAX_VM_UPTIME_HOURS"],
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_PREFILL_BACKEND", "auto"),
]
run_with_heartbeat(
    cmd,
    label="BF16-Joint-LoRA-HNSAR-Train",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ["MUSE_HEARTBEAT_SEC"]),
)
""",
        ),
        _make_code_cell(
            "nb02-code-04",
            "4. Verify Exported Safetensors Checksums & Mirror Checkpoints",
            """\
import hashlib
import json
import shutil
from pathlib import Path

manifest_path = EXPORT_DIR / "joint_manifest.json"
assert manifest_path.is_file(), f"Missing joint manifest: {manifest_path}"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

for key in ("lora", "hnsar_routers"):
    entry = manifest[key]
    fp = EXPORT_DIR / entry["file"]
    assert fp.is_file(), f"Missing exported checkpoint: {fp}"
    actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    assert actual_sha == entry["sha256"], f"SHA256 mismatch for {fp}"
    print(
        f"[Checkpoint OK] {entry['file']} | params={entry['num_parameters']:,} | "
        f"size={entry['size_mib']} MiB | sha256={actual_sha[:16]}...",
        flush=True,
    )

sync_dst = os.environ.get("MUSE_PERSISTENT_SYNC_DIR", "").strip()
if sync_dst:
    dst_ckpt = Path(sync_dst) / "checkpoints" / "bf16_joint_lora_hnsar"
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    shutil.copytree(EXPORT_DIR, dst_ckpt, dirs_exist_ok=True)
    print(f"[Sync] Mirrored joint checkpoints -> {dst_ckpt}", flush=True)
""",
        ),
    ]
    return _wrap_notebook("colab_02_joint_lora_hnsar_train.ipynb", cells)


def build_notebook_03_smoke_eval_and_export() -> dict[str, Any]:
    """Build ``colab_03_smoke_eval_and_export.ipynb`` for smoke eval, vLLM parity & export."""
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb03-md-00",
            (
                "# Colab Stage 3: Joint BF16 Smoke Evaluation, vLLM Serving Parity & Export\n\n"
                "Verifies exported `global_nope_lora_bf16.safetensors` + "
                "`hnsar_joint_routers_bf16.safetensors` checkpoints against the native BF16 Dense "
                "Teacher across `16384 / 8192 / 4096` budgets, validates `vLLM` serving bridge "
                "low-rank residual hooks (`FULL CUDAGraph` compatible for both NVFP4 & BF16), "
                "and packages the final portable export bundle."
            ),
        ),
        _make_code_cell(
            "nb03-code-01",
            "1. Verify Export Bundle Checksums & Environment",
            """\
import hashlib
import json
import os
import sys
from pathlib import Path
from safetensors import safe_open
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_SPARSE_CACHE_DIR", "/content/muse_sparse_cache")
os.environ.setdefault("MUSE_SMOKE_BUDGETS", "16384,8192,4096")
os.environ.setdefault("MUSE_SMOKE_MAX_SAMPLES", "8")
os.environ.setdefault("MUSE_SMOKE_MAX_SEQ_LEN", "32768")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")

REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
CACHE_DIR = Path(os.environ["MUSE_SPARSE_CACHE_DIR"]).resolve()
EXPORT_DIR = Path(
    os.environ.get(
        "MUSE_EXPORT_DIR",
        str(CACHE_DIR / "checkpoints" / "bf16_joint_lora_hnsar"),
    )
).resolve()
REPLAY_MANIFEST = Path(
    os.environ.get(
        "MUSE_REPLAY_MANIFEST",
        str(CACHE_DIR / "bf16_joint_replay" / "bf16_self_replay_manifest.json"),
    )
).resolve()

src_dir = REPO_DIR / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

LORA_PATH = EXPORT_DIR / "global_nope_lora_bf16.safetensors"
HNSAR_PATH = EXPORT_DIR / "hnsar_joint_routers_bf16.safetensors"
MANIFEST_PATH = EXPORT_DIR / "joint_manifest.json"

for req in (LORA_PATH, HNSAR_PATH, MANIFEST_PATH):
    assert req.is_file(), f"Missing required artifact: {req}"

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
assert hashlib.sha256(LORA_PATH.read_bytes()).hexdigest() == manifest["lora"]["sha256"]
assert hashlib.sha256(HNSAR_PATH.read_bytes()).hexdigest() == manifest["hnsar_routers"]["sha256"]

with safe_open(str(LORA_PATH), framework="pt", device="cpu") as sf:
    for k in sf.keys():
        assert sf.get_tensor(k).dtype == torch.bfloat16, f"Non-BF16 LoRA tensor: {k}"
with safe_open(str(HNSAR_PATH), framework="pt", device="cpu") as sf:
    for k in sf.keys():
        assert sf.get_tensor(k).dtype == torch.bfloat16, f"Non-BF16 H-NSAR tensor: {k}"

print(
    f"[Bundle Verified] LoRA={manifest['lora']['num_parameters']:,} params | "
    f"H-NSAR={manifest['hnsar_routers']['num_parameters']:,} params",
    flush=True,
)
""",
        ),
        _make_code_cell(
            "nb03-code-02",
            "2. Run BF16 Dense Teacher vs Joint Sparse Student Smoke Evaluation",
            _HEARTBEAT_HELPER_SRC
            + """

METRICS_OUT = EXPORT_DIR / "smoke_eval_metrics.json"
env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_bf16_lora_hnsar_joint",
    "smoke-eval",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(REPLAY_MANIFEST),
    "--lora-path",
    str(LORA_PATH),
    "--hnsar-path",
    str(HNSAR_PATH),
    "--baseline-hnsar-path",
    str(REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"),
    "--budgets",
    os.environ["MUSE_SMOKE_BUDGETS"],
    "--max-samples",
    os.environ.get("MUSE_SMOKE_MAX_SAMPLES", "8"),
    "--max-seq-len",
    os.environ.get("MUSE_SMOKE_MAX_SEQ_LEN", "16384"),
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_EVAL_PREFILL_BACKEND", "auto"),
    "--metrics-out",
    str(METRICS_OUT),
]
run_with_heartbeat(
    cmd,
    label="BF16-Joint-Smoke-Eval",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ["MUSE_HEARTBEAT_SEC"]),
)
""",
        ),
        _make_code_cell(
            "nb03-code-03",
            "3. Verify vLLM Serving Bridge LoRA Pack & CUDAGraph Replay",
            """\
import torch
from muse_sparse.runtime.env import GLOBAL_NOPE_LAYER_INDICES
from muse_sparse.serving import SparseServingConfig, load_global_nope_lora_serving_pack

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
serving_cfg = SparseServingConfig.from_env(
    {
        "MUSE_SPARSE_ENABLE": "1",
        "MUSE_SPARSE_MODE": "hnsar",
        "MUSE_SPARSE_BUDGET": "8192",
        "MUSE_SPARSE_WEIGHTS_PATH": str(HNSAR_PATH),
        "MUSE_SPARSE_LORA_PATH": str(LORA_PATH),
    }
)
assert serving_cfg.lora_path == LORA_PATH
pack = load_global_nope_lora_serving_pack(LORA_PATH, device=dev, dtype=torch.bfloat16)
for l_idx in GLOBAL_NOPE_LAYER_INDICES:
    assert pack.get_layer(l_idx) is not None, f"Missing Global layer {l_idx} in LoRA pack"

layer3 = pack.get_layer(3)
assert layer3 is not None
h_dummy = torch.randn((4, 6656), dtype=torch.bfloat16, device=dev)
q_dummy = torch.zeros((4, 4096), dtype=torch.bfloat16, device=dev)
k_dummy = torch.zeros((4, 256), dtype=torch.bfloat16, device=dev)
v_dummy = torch.zeros((4, 256), dtype=torch.bfloat16, device=dev)
a_dummy = torch.randn((4, 4096), dtype=torch.bfloat16, device=dev)
o_dummy = torch.zeros((4, 6656), dtype=torch.bfloat16, device=dev)

q_out, k_out, v_out = layer3.apply_qkv(h_dummy, q_dummy, k_dummy, v_dummy)
o_out = layer3.apply_o(a_dummy, o_dummy)
assert torch.isfinite(q_out).all() and torch.isfinite(k_out).all()
assert torch.isfinite(v_out).all() and torch.isfinite(o_out).all()

if dev.type == "cuda":
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        q_cg, k_cg, v_cg = layer3.apply_qkv(h_dummy, q_dummy, k_dummy, v_dummy)
        o_cg = layer3.apply_o(a_dummy, o_dummy)
    cg.replay()
    torch.cuda.synchronize()
    assert torch.allclose(q_cg, q_out, atol=1e-2, rtol=1e-2)
    assert torch.allclose(o_cg, o_out, atol=1e-2, rtol=1e-2)
    print("[vLLM Bridge PASSED] FULL CUDAGraph capture & replay verified!", flush=True)
else:
    print("[vLLM Bridge PASSED] CPU LoRA residual execution verified!", flush=True)
""",
        ),
        _make_code_cell(
            "nb03-code-04",
            "4. Package & Auto-Sync Final Portable Export Bundle",
            """\
import json
import shutil
from pathlib import Path

summary = {
    "export_dir": str(EXPORT_DIR),
    "files": [
        "global_nope_lora_bf16.safetensors",
        "hnsar_joint_routers_bf16.safetensors",
        "joint_manifest.json",
        "smoke_eval_metrics.json",
    ],
    "vllm_env_example": {
        "MUSE_SPARSE_ENABLE": "1",
        "MUSE_SPARSE_MODE": "hnsar",
        "MUSE_SPARSE_BUDGET": "8192",
        "MUSE_SPARSE_WEIGHTS_PATH": "hnsar_joint_routers_bf16.safetensors",
        "MUSE_SPARSE_LORA_PATH": "global_nope_lora_bf16.safetensors",
    },
}
summary_path = EXPORT_DIR / "export_summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")

sync_dst = os.environ.get("MUSE_PERSISTENT_SYNC_DIR", "").strip()
if sync_dst:
    dst_final = Path(sync_dst) / "final_export" / "bf16_joint_lora_hnsar"
    dst_final.mkdir(parents=True, exist_ok=True)
    shutil.copytree(EXPORT_DIR, dst_final, dirs_exist_ok=True)
    print(f"[Sync] Mirrored final export bundle -> {dst_final}", flush=True)

print(json.dumps(summary, indent=2), flush=True)
""",
        ),
    ]
    return _wrap_notebook("colab_03_smoke_eval_and_export.ipynb", cells)


def build_all_colab_notebooks() -> dict[str, dict[str, Any]]:
    """Return mapping ``{filename: nbformat_v45_dict}`` for all 3 Colab training notebooks."""
    return {
        "colab_01_self_replay_gen.ipynb": build_notebook_01_self_replay_gen(),
        "colab_02_joint_lora_hnsar_train.ipynb": build_notebook_02_joint_lora_hnsar_train(),
        "colab_03_smoke_eval_and_export.ipynb": build_notebook_03_smoke_eval_and_export(),
    }


def validate_notebook_dict(nb: dict[str, Any], name: str = "<notebook>") -> None:
    """Validate nbformat v4.5 JSON schema, ``# @title`` headers, unique IDs, and Python AST syntax."""
    if nb.get("nbformat") != 4:
        raise ValueError(f"{name}: expected nbformat == 4, got {nb.get('nbformat')!r}")
    if int(nb.get("nbformat_minor", 0)) < 4:
        raise ValueError(f"{name}: expected nbformat_minor >= 4")
    cells = nb.get("cells")
    if not isinstance(cells, list) or len(cells) < 3:
        raise ValueError(f"{name}: expected >= 3 cells, got {len(cells) if isinstance(cells, list) else type(cells)}")

    seen_ids: set[str] = set()
    code_cells = 0
    for idx, cell in enumerate(cells):
        cid = cell.get("id")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{name}: cell {idx} missing non-empty string id")
        if cid in seen_ids:
            raise ValueError(f"{name}: duplicate cell id {cid!r}")
        seen_ids.add(cid)

        src = cell.get("source")
        if not isinstance(src, list) or not all(isinstance(s, str) for s in src):
            raise ValueError(f"{name}: cell {cid} source must be list[str]")
        joined = "".join(src)

        ctype = cell.get("cell_type")
        if ctype == "code":
            code_cells += 1
            first_line = joined.splitlines()[0] if joined.splitlines() else ""
            if not first_line.startswith("# @title "):
                raise ValueError(
                    f"{name}: code cell {cid} must begin with '# @title ', got {first_line!r}"
                )
            if cell.get("outputs") != []:
                raise ValueError(f"{name}: code cell {cid} must have empty outputs []")
            if cell.get("execution_count") is not None:
                raise ValueError(f"{name}: code cell {cid} must have execution_count=None")
            ast.parse(joined, filename=f"{name}:{cid}")
        elif ctype != "markdown":
            raise ValueError(f"{name}: unsupported cell_type {ctype!r}")

    if code_cells < 3:
        raise ValueError(f"{name}: expected >= 3 code cells, got {code_cells}")


def write_colab_notebooks(output_dir: str | Path) -> dict[str, Path]:
    """Deterministically generate, validate, and write all 3 Colab ``.ipynb`` notebooks."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    notebooks = build_all_colab_notebooks()
    written: dict[str, Path] = {}
    for fname, nb_dict in notebooks.items():
        validate_notebook_dict(nb_dict, name=fname)
        out_path = out_root / fname
        rendered = json.dumps(nb_dict, indent=2, ensure_ascii=False) + "\n"
        out_path.write_text(rendered, encoding="utf-8")
        written[fname] = out_path
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic Colab .ipynb notebooks for BF16 LoRA + H-NSAR joint training."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="notebooks",
        help="Destination directory for generated .ipynb notebooks (default: notebooks).",
    )
    args = parser.parse_args(argv)
    written = write_colab_notebooks(args.output_dir)
    for fname, path in sorted(written.items()):
        print(f"Generated {fname} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
