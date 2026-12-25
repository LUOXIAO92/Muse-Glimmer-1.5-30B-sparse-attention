#!/usr/bin/env python3
"""Deterministic WebSocket-safe Colab .ipynb notebook builder for Phase-3 (`H-NSAR v3`).

Generates three reproducible nbformat v4.5 notebooks engineered for unattended headless execution
on Colab G4 (96GB) / A100 (80GB) GPUs via:
    colab --auth=adc exec -s muse-train --timeout 0 -f <notebook>.ipynb

Notebooks:
  1. ``colab_30a_phase3_stage1_indexer_train.ipynb``:
     - GPU & 12/12 multimodal BF16 shard verification (strictly read-only base model)
     - Parallel 13-layer Dense-Teacher `4-token` sub-block + `P=16` page KL Stage-1 trainer
       (zero 52-layer backbone backprop, optional composable LoRA, 30s WebSocket heartbeats)
     - Exported `hnsar_v3_stage1_indexer_bf16.safetensors` SHA256 verification
  2. ``colab_30b_phase3_stage2_cmp_and_ablation.ipynb``:
     - Stage-2 adaptive low-budget `cmp` + Online-LSE alignment (`1024..16384`)
     - Exact same-checkpoint ablation matrix: `cmp=ON` vs `cmp=OFF` &
       `summary_kv_mode` (`bfloat16` vs `fp8_e4m3` vs `nvfp4`)
  3. ``colab_30c_phase3_export_bf16_and_gguf.ipynb``:
     - One-click `merge-bf16` (FP32 LoRA fusion -> BF16 + `model-sparse-indexer.safetensors`
       + `sparse_indexer_config` in `config.json`, leaving base checkpoint strictly read-only)
     - One-click `export-standalone-gguf` & `export-gguf` (`GGUF v3` with high-precision
       `blk.{bid}.indexer.*` in `F16` / `Q8_0`) + `verify-gguf` binary roundtrip verification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_colab_joint_train_notebook import (
    _HEARTBEAT_HELPER_SRC,
    _make_code_cell,
    _make_markdown_cell,
    _wrap_notebook,
)
from build_colab_phase2b_notebooks import (
    _KERNEL_GPU_CLEANUP_SRC,
    _format_env_overrides,
)

PHASE3_NOTEBOOK_FILENAMES: tuple[str, ...] = (
    "colab_30a_phase3_stage1_indexer_train.ipynb",
    "colab_30b_phase3_stage2_cmp_and_ablation.ipynb",
    "colab_30c_phase3_export_bf16_and_gguf.ipynb",
)


def build_notebook_30a_stage1_indexer(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb30a-md-00",
            (
                "# Phase-3 Stage 1: Parallel 13-Layer Pure-NoPE `4x4 -> P=16` Indexer Training\n\n"
                "Trains the decoupled Pure-NoPE `4x4-token` linear-mean to `P=16` physical page indexer "
                "across the 13 Global NoPE layers (`[3, 7, ..., 51]`) directly from frozen post-`input_layernorm` "
                "`hidden_states` (`6,656`-dim, zero RoPE, zero `AvgPool64(Q)`, zero 52-layer backbone backprop) "
                "against exact Dense-Teacher `4-token` sub-block and `P=16` page distributions."
            ),
        ),
        _make_code_cell(
            "nb30a-code-01",
            "1. Preflight GPU, Read-Only BF16 Model Shards (12/12) & Self-Replay Manifest",
            _KERNEL_GPU_CLEANUP_SRC
            + """\
import json
import os
from pathlib import Path
import shutil
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_phase3")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")
"""
            + env_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)

props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / float(1024**3)
free_disk = shutil.disk_usage("/content").free / float(1024**3)
print(
    f"[Phase3-Stage1 Preflight] GPU={props.name} ({vram_gib:.2f} GiB) | free_disk={free_disk:.1f} GiB",
    flush=True,
)
assert vram_gib >= 75.0, f"Expected >=75 GiB GPU (A100/G4), got {vram_gib:.2f} GiB"

idx_path = MODEL_DIR / "model.safetensors.index.json"
assert idx_path.is_file(), f"Missing read-only BF16 index: {idx_path}"
wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
shards = sorted(set(wmap.values()))
missing = [s for s in shards if not (MODEL_DIR / s).is_file()]
assert not missing, f"Missing BF16 shards: {missing}"
print(f"[Phase3-Stage1 Preflight] Verified {len(shards)}/{len(shards)} read-only BF16 shards!", flush=True)
""",
        ),
        _make_code_cell(
            "nb30a-code-02",
            "2. Run Parallel 13-Layer Dense-Teacher Sub4 + P=16 Page KL Trainer (With 30s Heartbeats)",
            _HEARTBEAT_HELPER_SRC
            + """
from pathlib import Path
import hashlib
import json

STAGE1_OUT = WORK_DIR / "stage1_nope_indexer"
STAGE1_OUT.mkdir(parents=True, exist_ok=True)

REPLAY_MANIFEST = Path(
    os.environ.get(
        "MUSE_PHASE3_REPLAY_MANIFEST",
        str(WORK_DIR / "shared_replay" / "bf16_self_replay_manifest.json"),
    )
).resolve()
assert REPLAY_MANIFEST.is_file(), f"Missing self-replay manifest: {REPLAY_MANIFEST}"

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_phase3_nope_indexer",
    "train-stage1",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(REPLAY_MANIFEST),
    "--output-dir",
    str(STAGE1_OUT),
    "--num-indexer-q-heads-per-kv",
    os.environ.get("MUSE_PHASE3_HQ_PER_KV", "4"),
    "--indexer-head-dim",
    os.environ.get("MUSE_PHASE3_D_IDX", "128"),
    "--q-tile-size",
    os.environ.get("MUSE_PHASE3_Q_TILE", "16"),
    "--summary-kv-mode",
    os.environ.get("MUSE_PHASE3_SUMMARY_KV_MODE", "nvfp4"),
    "--steps",
    os.environ.get("MUSE_PHASE3_STAGE1_STEPS", "64"),
    "--lr",
    os.environ.get("MUSE_PHASE3_STAGE1_LR", "5e-4"),
    "--grad-accum",
    os.environ.get("MUSE_PHASE3_STAGE1_GRAD_ACCUM", "2"),
    "--query-samples",
    os.environ.get("MUSE_PHASE3_QUERY_SAMPLES", "256"),
    "--max-seq-len",
    os.environ.get("MUSE_PHASE3_MAX_SEQ_LEN", "32768"),
    "--save-every",
    os.environ.get("MUSE_PHASE3_SAVE_EVERY", "16"),
    "--attn-impl",
    _resolve_attn_impl(),
]
lora_p = os.environ.get("MUSE_PHASE3_LORA_PATH", "").strip()
if lora_p:
    cmd.extend(["--lora-path", lora_p])
if os.environ.get("MUSE_PHASE3_QAT_STE", "0") == "1":
    cmd.append("--qat-summary-ste")

run_with_heartbeat(
    cmd,
    label="Phase3-Stage1-Indexer",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)

ckpt = STAGE1_OUT / "hnsar_v3_stage1_indexer_bf16.safetensors"
assert ckpt.is_file(), f"Missing exported Stage-1 checkpoint: {ckpt}"
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
print(
    f"[Phase3-Stage1 Verified] {ckpt.name} | size={ckpt.stat().st_size / float(1024**2):.2f} MiB | sha256={sha}",
    flush=True,
)
""",
        ),
    ]
    return _wrap_notebook(PHASE3_NOTEBOOK_FILENAMES[0], cells)


def build_notebook_30b_stage2_cmp_and_ablation(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb30b-md-00",
            (
                "# Phase-3 Stage 2: Adaptive Low-Budget `cmp` Alignment & Same-Checkpoint Ablations\n\n"
                "Trains the optional adaptive `cmp` + Online-LSE branch (`<=64` at `<=1k`, `<=128` at `2k`, "
                "`<=512` at `4k`, `<=1024` at `>=8k`), then executes the controlled same-checkpoint ablation "
                "matrix across `enable_cmp=ON/OFF` and `summary_kv_mode` (`bfloat16` / `fp8_e4m3` / `nvfp4`)."
            ),
        ),
        _make_code_cell(
            "nb30b-code-01",
            "1. Train Stage-2 Adaptive `cmp` + Online-LSE Alignment",
            _KERNEL_GPU_CLEANUP_SRC
            + "\n"
            + _HEARTBEAT_HELPER_SRC
            + """
import json
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_phase3")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")
"""
            + env_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
STAGE2_OUT = WORK_DIR / "stage2_cmp_aligned"
STAGE2_OUT.mkdir(parents=True, exist_ok=True)

INIT_V3 = Path(
    os.environ.get(
        "MUSE_PHASE3_INIT_V3_PATH",
        str(WORK_DIR / "stage1_nope_indexer" / "hnsar_v3_stage1_indexer_bf16.safetensors"),
    )
).resolve()
REPLAY_MANIFEST = Path(
    os.environ.get(
        "MUSE_PHASE3_REPLAY_MANIFEST",
        str(WORK_DIR / "shared_replay" / "bf16_self_replay_manifest.json"),
    )
).resolve()
assert INIT_V3.is_file(), f"Missing Stage-1 checkpoint: {INIT_V3}"
assert REPLAY_MANIFEST.is_file(), f"Missing replay manifest: {REPLAY_MANIFEST}"

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd_s2 = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_phase3_nope_indexer",
    "train-stage2-cmp",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(REPLAY_MANIFEST),
    "--init-v3-path",
    str(INIT_V3),
    "--output-dir",
    str(STAGE2_OUT),
    "--summary-kv-mode",
    os.environ.get("MUSE_PHASE3_SUMMARY_KV_MODE", "nvfp4"),
    "--steps",
    os.environ.get("MUSE_PHASE3_STAGE2_STEPS", "32"),
    "--lr",
    os.environ.get("MUSE_PHASE3_STAGE2_LR", "3e-4"),
    "--grad-accum",
    os.environ.get("MUSE_PHASE3_STAGE2_GRAD_ACCUM", "2"),
    "--budgets",
    os.environ.get("MUSE_PHASE3_STAGE2_BUDGETS", "1024,2048,4096,8192,16384"),
    "--max-seq-len",
    os.environ.get("MUSE_PHASE3_MAX_SEQ_LEN", "32768"),
    "--attn-impl",
    _resolve_attn_impl(),
]
lora_p = os.environ.get("MUSE_PHASE3_LORA_PATH", "").strip()
if lora_p:
    cmd_s2.extend(["--lora-path", lora_p])

run_with_heartbeat(
    cmd_s2,
    label="Phase3-Stage2-CMP",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)
""",
        ),
        _make_code_cell(
            "nb30b-code-02",
            "2. Run Controlled Same-Checkpoint `cmp=ON/OFF` x `BF16/FP8/NVFP4` Ablation Matrix",
            _HEARTBEAT_HELPER_SRC
            + """
from pathlib import Path
import json

FULL_V3 = STAGE2_OUT / "hnsar_v3_stage2_full_bf16.safetensors"
assert FULL_V3.is_file(), f"Missing Stage-2 full checkpoint: {FULL_V3}"

cmd_ab = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_phase3_nope_indexer",
    "eval-ablation",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(REPLAY_MANIFEST),
    "--init-v3-path",
    str(FULL_V3),
    "--output-dir",
    str(STAGE2_OUT),
    "--budgets",
    os.environ.get("MUSE_PHASE3_ABLATION_BUDGETS", "512,1024,2048,4096,8192,16384"),
    "--max-samples",
    os.environ.get("MUSE_PHASE3_ABLATION_SAMPLES", "4"),
    "--max-seq-len",
    os.environ.get("MUSE_PHASE3_MAX_SEQ_LEN", "32768"),
    "--attn-impl",
    _resolve_attn_impl(),
]
lora_p = os.environ.get("MUSE_PHASE3_LORA_PATH", "").strip()
if lora_p:
    cmd_ab.extend(["--lora-path", lora_p])

run_with_heartbeat(
    cmd_ab,
    label="Phase3-Ablation-Matrix",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)
ab_path = STAGE2_OUT / "phase3_ablation_summary.json"
print("[Phase3 Ablation]", ab_path.read_text(encoding="utf-8")[:4000], flush=True)
""",
        ),
    ]
    return _wrap_notebook(PHASE3_NOTEBOOK_FILENAMES[1], cells)


def build_notebook_30c_export_bf16_and_gguf(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb30c-md-00",
            (
                "# Phase-3 Stage 3: One-Click Full BF16 Weight Fusion & GGUF v3 Export\n\n"
                "Algebraically merges any optional `GlobalNoPELoRA` delta in FP32 -> BF16 (leaving the "
                "base checkpoint 100% read-only), embeds 13-layer `self_attn.indexer.*` tensors into "
                "`model-sparse-indexer.safetensors` + `config.json['sparse_indexer_config']`, and exports "
                "both a compact standalone Indexer GGUF and a full `llama.cpp`-compatible GGUF v3 binary "
                "keeping `blk.{bid}.indexer.*` in high precision (`F16` / `Q8_0`)."
            ),
        ),
        _make_code_cell(
            "nb30c-code-01",
            "1. Fuse Optional LoRA & Embed 13-Layer Pure-NoPE Indexer into Merged BF16 HF Directory",
            _KERNEL_GPU_CLEANUP_SRC
            + "\n"
            + _HEARTBEAT_HELPER_SRC
            + """
import json
from pathlib import Path

os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_phase3")
os.environ.setdefault("MUSE_HEARTBEAT_SEC", "30")
"""
            + env_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
MERGED_DIR = WORK_DIR / "merged_bf16_hnsar_v3"
GGUF_DIR = WORK_DIR / "gguf_exports"
GGUF_DIR.mkdir(parents=True, exist_ok=True)

INDEXER_PATH = Path(
    os.environ.get(
        "MUSE_PHASE3_EXPORT_INDEXER_PATH",
        str(WORK_DIR / "stage2_cmp_aligned" / "hnsar_v3_indexer_only_bf16.safetensors"),
    )
).resolve()
assert INDEXER_PATH.is_file(), f"Missing indexer checkpoint: {INDEXER_PATH}"

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd_merge = [
    sys.executable,
    str(REPO_DIR / "scripts" / "export_merged_bf16_and_gguf.py"),
    "merge-bf16",
    "--base-model-dir",
    str(MODEL_DIR),
    "--output-dir",
    str(MERGED_DIR),
    "--indexer-path",
    str(INDEXER_PATH),
]
lora_p = os.environ.get("MUSE_PHASE3_LORA_PATH", "").strip()
if lora_p:
    cmd_merge.extend(["--lora-path", lora_p])
if os.environ.get("MUSE_PHASE3_COPY_ALL_SHARDS", "0") == "1":
    cmd_merge.append("--copy-all-shards")

run_with_heartbeat(
    cmd_merge,
    label="Phase3-Merge-BF16",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)
""",
        ),
        _make_code_cell(
            "nb30c-code-02",
            "2. Export Standalone Indexer GGUF & Full Merged GGUF v3 + Binary Roundtrip Verify",
            _HEARTBEAT_HELPER_SRC
            + """
from pathlib import Path

STANDALONE_GGUF = GGUF_DIR / "muse_glimmer_1_5_30b_phase3_indexer_f16.gguf"
cmd_sa = [
    sys.executable,
    str(REPO_DIR / "scripts" / "export_merged_bf16_and_gguf.py"),
    "export-standalone-gguf",
    "--indexer-path",
    str(INDEXER_PATH),
    "--output-gguf",
    str(STANDALONE_GGUF),
    "--indexer-type",
    os.environ.get("MUSE_PHASE3_GGUF_INDEXER_TYPE", "f16"),
    "--top-k",
    os.environ.get("MUSE_PHASE3_GGUF_TOP_K", "4096"),
]
lora_p = os.environ.get("MUSE_PHASE3_LORA_PATH", "").strip()
if lora_p:
    cmd_sa.extend(["--lora-path", lora_p])

run_with_heartbeat(
    cmd_sa,
    label="Phase3-Standalone-GGUF",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)

run_with_heartbeat(
    [
        sys.executable,
        str(REPO_DIR / "scripts" / "export_merged_bf16_and_gguf.py"),
        "verify-gguf",
        "--gguf-path",
        str(STANDALONE_GGUF),
    ],
    label="Phase3-Verify-Standalone-GGUF",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=30,
)

if os.environ.get("MUSE_PHASE3_EXPORT_FULL_GGUF", "0") == "1":
    out_type = os.environ.get("MUSE_PHASE3_GGUF_OUT_TYPE", "bf16")
    full_gguf = GGUF_DIR / f"muse_glimmer_1_5_30b_hnsar_v3_{out_type}.gguf"
    cmd_full = [
        sys.executable,
        str(REPO_DIR / "scripts" / "export_merged_bf16_and_gguf.py"),
        "export-gguf",
        "--merged-model-dir",
        str(MERGED_DIR),
        "--output-gguf",
        str(full_gguf),
        "--out-type",
        out_type,
        "--indexer-type",
        os.environ.get("MUSE_PHASE3_GGUF_INDEXER_TYPE", "f16"),
        "--top-k",
        os.environ.get("MUSE_PHASE3_GGUF_TOP_K", "4096"),
    ]
    run_with_heartbeat(
        cmd_full,
        label="Phase3-Full-GGUF",
        env=env,
        cwd=str(REPO_DIR),
        heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
    )
    run_with_heartbeat(
        [
            sys.executable,
            str(REPO_DIR / "scripts" / "export_merged_bf16_and_gguf.py"),
            "verify-gguf",
            "--gguf-path",
            str(full_gguf),
        ],
        label="Phase3-Verify-Full-GGUF",
        env=env,
        cwd=str(REPO_DIR),
        heartbeat_sec=30,
    )
""",
        ),
    ]
    return _wrap_notebook(PHASE3_NOTEBOOK_FILENAMES[2], cells)


def generate_phase3_notebooks(
    out_dir: Path,
    *,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        PHASE3_NOTEBOOK_FILENAMES[0]: lambda: build_notebook_30a_stage1_indexer(env_overrides),
        PHASE3_NOTEBOOK_FILENAMES[1]: lambda: build_notebook_30b_stage2_cmp_and_ablation(env_overrides),
        PHASE3_NOTEBOOK_FILENAMES[2]: lambda: build_notebook_30c_export_bf16_and_gguf(env_overrides),
    }
    written: dict[str, Path] = {}
    for fname, fn in builders.items():
        nb = fn()
        p = out_dir / fname
        p.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        written[fname] = p
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Phase-3 (H-NSAR v3) WebSocket-safe Colab .ipynb notebooks."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("notebooks"))
    parser.add_argument("--env", action="append", default=[])
    args = parser.parse_args()
    overrides: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v
    written = generate_phase3_notebooks(args.output_dir, env_overrides=overrides or None)
    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
