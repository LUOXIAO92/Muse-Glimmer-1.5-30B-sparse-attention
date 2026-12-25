#!/usr/bin/env python3
"""Deterministic Colab .ipynb notebook builder for Task 27 (Stages A, B, C).

Generates three reproducible nbformat v4.5 Jupyter notebooks with 30s GPU VRAM heartbeats
for continuous single-node Colab execution via:
    colab --auth=adc exec -s muse-train --timeout 0 -f <notebook>.ipynb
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

PHASE2B_NOTEBOOK_FILENAMES: tuple[str, ...] = (
    "colab_27a_sync_and_stageA_ruler.ipynb",
    "colab_27b_stageB_8k_tuning_and_reeval.ipynb",
    "colab_27c_stageC_modelcard_eval.ipynb",
)


def _format_env_overrides(env_overrides: dict[str, str] | None) -> str:
    if not env_overrides:
        return ""
    lines = ["# Explicit stage configuration overrides:"]
    for k, v in env_overrides.items():
        lines.append(f"os.environ[{k!r}] = {str(v)!r}")
    return "\n".join(lines) + "\n"


_KERNEL_GPU_CLEANUP_SRC = """\
# Release any lingering GPU models/tensors left in the persistent IPython kernel namespace:
import gc as _gc
import types as _types
import torch as _torch

_keep_names = {"In", "Out", "get_ipython", "exit", "quit", "open"}
for _name, _val in list(globals().items()):
    if _name.startswith("_") or _name in _keep_names:
        continue
    if isinstance(_val, (_types.ModuleType, _types.FunctionType, type)):
        continue
    if (
        isinstance(_val, (_torch.Tensor, _torch.nn.Module))
        or hasattr(_val, "text_model")
        or hasattr(_val, "cond_model")
        or hasattr(_val, "lm_head")
        or _name in ("model", "wrapper", "cache", "out", "ids", "tok", "tokenizer")
    ):
        del globals()[_name]
# Also clear IPython Out history references that may keep tensors alive:
if "Out" in globals() and isinstance(globals()["Out"], dict):
    globals()["Out"].clear()
_gc.collect()
if _torch.cuda.is_available():
    _torch.cuda.empty_cache()
    _torch.cuda.ipc_collect()
    _free_b, _tot_b = _torch.cuda.mem_get_info()
    print(
        f"[Kernel GPU Cleanup] free={_free_b / float(1024**3):.2f} / "
        f"{_tot_b / float(1024**3):.2f} GiB | kernel_alloc="
        f"{_torch.cuda.memory_allocated() / float(1024**3):.3f} GiB",
        flush=True,
    )
"""


def build_notebook_27a_stage_a_ruler(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_override_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb27a-md-00",
            (
                "# Stage A: Continuous Single-Node Multi-Size RULER (16k/32k/64k/128k x 2k..32k)\n\n"
                "Verifies full 12/12 multimodal BF16 weights (including 1.8B ViT-G/14 vision tower), "
                "Phase-2A uploaded checkpoints, smoke parity, and executes the deterministic 13-subtask "
                "RULER matrix across `Full Attention`, `Phase-1 H-NSAR`, `Phase-2A QK-Only`, and `Phase-2A QKV/O`."
            ),
        ),
        _make_code_cell(
            "nb27a-code-01",
            "1. Preflight GPU, Full Multimodal Shards (12/12), Dependencies & Uploaded Checkpoints",
            _KERNEL_GPU_CLEANUP_SRC
            + """\
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_joint_train")
"""
            + env_override_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)

up_h = float(open("/proc/uptime", encoding="utf-8").read().split()[0]) / 3600.0
props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / float(1024**3)
free_disk = shutil.disk_usage("/content").free / float(1024**3)
print(
    f"[Stage A Preflight] GPU={props.name} ({vram_gib:.2f} GiB) | "
    f"uptime={up_h:.2f}h | free_disk={free_disk:.1f} GiB",
    flush=True,
)
assert vram_gib >= 75.0, f"Expected >=75 GiB GPU, got {vram_gib:.2f} GiB"

# Restore/ensure huggingface-hub>=2.4.0,<3.0 (required by transformers 5.x) without touching torch:
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-U",
        "huggingface-hub>=2.4.0,<3.0",
        "Pillow",
        "pyarrow",
    ],
    check=True,
)
try:
    import datasets  # noqa: F401
except Exception:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "datasets"],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "dill",
            "xxhash",
            "multiprocess",
            "fsspec",
            "aiohttp",
            "pyyaml",
        ],
        check=True,
    )
import datasets
import huggingface_hub
import PIL
import pyarrow
import transformers

print(
    f"[Deps Verified] transformers={transformers.__version__} "
    f"huggingface_hub={huggingface_hub.__version__} datasets={datasets.__version__} "
    f"pyarrow={pyarrow.__version__} PIL={PIL.__version__}",
    flush=True,
)

# Verify ALL 12/12 shards (including 1.8B ViT-G/14 vision tower!) exist in MODEL_DIR:
idx_path = MODEL_DIR / "model.safetensors.index.json"
assert idx_path.is_file(), f"Missing model index: {idx_path}"
wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
all_shards = sorted(set(wmap.values()))
missing_shards = [s for s in all_shards if not (MODEL_DIR / s).is_file()]
print(
    f"[Model Shards] total={len(all_shards)} missing={len(missing_shards)} ({missing_shards})",
    flush=True,
)
if missing_shards:
    from huggingface_hub import snapshot_download
    print("[Model Shards] Downloading remaining vision/multimodal shards...", flush=True)
    snapshot_download(
        repo_id="meta-models/Muse-Glimmer-1.5-30B",
        local_dir=str(MODEL_DIR),
        allow_patterns=["*.json", "*.jinja", *missing_shards],
        max_workers=8,
    )
    still_missing = [s for s in all_shards if not (MODEL_DIR / s).is_file()]
    assert not still_missing, f"Failed to fetch shards: {still_missing}"
print(f"[Model Shards] Verified {len(all_shards)}/{len(all_shards)} shards intact!", flush=True)

for rel in (
    "variant_qk_only/global_nope_lora_bf16.safetensors",
    "variant_qk_only/hnsar_joint_routers_bf16.safetensors",
    "variant_qkvo/global_nope_lora_bf16.safetensors",
    "variant_qkvo/hnsar_joint_routers_bf16.safetensors",
    "shared_replay/bf16_self_replay_manifest.json",
):
    fp = WORK_DIR / rel
    assert fp.is_file(), f"Missing uploaded Phase-2A artifact: {fp}"
print("[Stage A Preflight] All Phase-2A checkpoints & shared replay shards verified!", flush=True)
""",
        ),
        _make_code_cell(
            "nb27a-code-02",
            "2. Run Stage A Multi-Size RULER Sweep (16k/32k/64k/128k x 2k..32k)",
            _HEARTBEAT_HELPER_SRC
            + """

OUT_DIR = WORK_DIR / "stageA_ruler_2k_32k"
OUT_DIR.mkdir(parents=True, exist_ok=True)

models_spec = os.environ.get(
    "MUSE_STAGEA_MODELS",
    (
        f"full_attention,phase1_hnsar,"
        f"variant_qk_only={WORK_DIR / 'variant_qk_only'},"
        f"variant_qkvo={WORK_DIR / 'variant_qkvo'}"
    ),
)

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.eval.phase2b_ruler_and_modelcard_eval",
    "ruler-sweep",
    "--model-path",
    str(MODEL_DIR),
    "--output-dir",
    str(OUT_DIR),
    "--baseline-hnsar-path",
    str(REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"),
    "--models",
    models_spec,
    "--seq-lens",
    os.environ.get("MUSE_STAGEA_SEQ_LENS", "16384,32768,65536,131072"),
    "--budgets",
    os.environ.get("MUSE_STAGEA_BUDGETS", "2048,4096,8192,16384,32768"),
    "--anchor-budget",
    os.environ.get("MUSE_STAGEA_ANCHOR_BUDGET", "8192"),
    "--anchor-samples-per-task",
    os.environ.get("MUSE_STAGEA_ANCHOR_SPT", "2"),
    "--elasticity-samples-per-task",
    os.environ.get("MUSE_STAGEA_ELAST_SPT", "1"),
    "--prompt-mode",
    os.environ.get("MUSE_STAGEA_PROMPT_MODE", "hybrid_fast"),
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_EVAL_PREFILL_BACKEND", "auto"),
    "--prefill-chunk-size",
    os.environ.get("MUSE_PREFILL_CHUNK_SIZE", "8192"),
]
hsb_ov = os.environ.get("MUSE_STAGEA_HIGH_SAMPLE_BUDGETS", "").strip()
if hsb_ov:
    cmd_ev.extend(["--high-sample-budgets", hsb_ov])
f16_ov = os.environ.get("MUSE_FINE16_THRESHOLD", "").strip()
if f16_ov:
    cmd.extend(["--fine16-budget-threshold", f16_ov])
pca_ov = os.environ.get("MUSE_PAGE_CONTINUITY_ALPHA", "").strip()
if pca_ov:
    cmd.extend(["--page-continuity-alpha", pca_ov])

run_with_heartbeat(
    cmd,
    label="StageA-RULER-2k-32k",
    env=env,
    cwd=str(REPO_DIR),
    heartbeat_sec=int(os.environ.get("MUSE_HEARTBEAT_SEC", "30")),
)
summary = json.loads((OUT_DIR / "ruler_sweep_summary.json").read_text(encoding="utf-8"))
print("[Stage A Summary]", json.dumps(summary["results"], indent=2)[:4000], flush=True)
""",
        ),
    ]
    return _wrap_notebook("colab_27a_sync_and_stageA_ruler.ipynb", cells)


def build_notebook_27b_stage_b_tuning(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_override_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb27b-md-00",
            (
                "# Stage B: 8,192-Anchored Iterative Joint LoRA + H-NSAR Tuning (100% Self-Replay)\n\n"
                "Generates extended 32k-48k/64k 100% frozen BF16 teacher self-replay trajectories, "
                "runs Differential-LR / Calibrated Non-Anchor Quest P=16 + Block-64 Margin tuning "
                "anchored at `top-k = 8,192`, and re-verifies tuned candidates across the exact Stage A RULER matrix."
            ),
        ),
        _make_code_cell(
            "nb27b-code-01",
            "1. Generate Extended 32k/48k/64k 100% BF16 Self-Replay Shards & Merge Manifest",
            _KERNEL_GPU_CLEANUP_SRC
            + "\n"
            + _HEARTBEAT_HELPER_SRC
            + """
import json
from pathlib import Path
import shutil

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_joint_train")
"""
            + env_override_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
EXT_REPLAY_DIR = WORK_DIR / "extended_replay_phase2b"
MERGED_MANIFEST = EXT_REPLAY_DIR / "merged_bf16_self_replay_manifest.json"

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

if os.environ.get("MUSE_SKIP_EXT_REPLAY", "0") != "1" and not (EXT_REPLAY_DIR / "bf16_self_replay_manifest.json").is_file():
    cmd_gen = [
        sys.executable,
        "-m",
        "muse_sparse.replay.train_bf16_lora_hnsar_joint",
        "generate-replay",
        "--model-path",
        str(MODEL_DIR),
        "--output-dir",
        str(EXT_REPLAY_DIR),
        "--seq-lens",
        os.environ.get("MUSE_STAGEB_EXT_SEQ_LENS", "32768,49152"),
        "--samples-per-family",
        os.environ.get("MUSE_STAGEB_EXT_SPF", "3,2"),
        "--filler-passages",
        os.environ.get("MUSE_STAGEB_FILLER_PASSAGES", "6"),
        "--filler-tokens",
        os.environ.get("MUSE_STAGEB_FILLER_TOKENS", "512"),
        "--attn-impl",
        _resolve_attn_impl(),
        "--seed",
        os.environ.get("MUSE_STAGEB_REPLAY_SEED", "202627"),
    ]
    run_with_heartbeat(cmd_gen, label="StageB-ExtSelfReplay", env=env, cwd=str(REPO_DIR), heartbeat_sec=30)

# Merge base shared_replay (16k + 32k) with extended replay (32k + 48k/64k) cleanly:
EXT_REPLAY_DIR.mkdir(parents=True, exist_ok=True)
base_dir = WORK_DIR / "shared_replay"
base_m = json.loads((base_dir / "bf16_self_replay_manifest.json").read_text(encoding="utf-8"))
merged_shards = []
total_samples = 0
total_tokens = 0
for s in base_m["shards"]:
    src_f = base_dir / s["file"]
    dst_name = f"base_{s['file']}"
    dst_f = EXT_REPLAY_DIR / dst_name
    if not dst_f.exists():
        shutil.copy2(src_f, dst_f)
    merged_shards.append({**s, "file": dst_name})
    total_samples += int(s["num_sequences"])
total_tokens += int(base_m["total_tokens"])

ext_m_path = EXT_REPLAY_DIR / "bf16_self_replay_manifest.json"
if ext_m_path.is_file():
    ext_m = json.loads(ext_m_path.read_text(encoding="utf-8"))
    for s in ext_m["shards"]:
        merged_shards.append(dict(s))
        total_samples += int(s["num_sequences"])
    total_tokens += int(ext_m["total_tokens"])

merged_payload = {
    "schema_version": "1.0",
    "generator": "bf16_dense_teacher_self_replay_merged_phase2b",
    "families": base_m["families"],
    "total_samples": total_samples,
    "total_tokens": total_tokens,
    "shards": merged_shards,
}
MERGED_MANIFEST.write_text(json.dumps(merged_payload, indent=2) + "\\n", encoding="utf-8")
print(
    f"[Stage B Replay Ready] {total_samples} trajectories ({total_tokens:,} tokens) -> {MERGED_MANIFEST}",
    flush=True,
)
""",
        ),
        _make_code_cell(
            "nb27b-code-02",
            "2. Run 8,192-Anchored Differential-LR + Non-Anchor Margin Joint Tuning",
            _HEARTBEAT_HELPER_SRC
            + """
from pathlib import Path
import json

CAND_NAME = os.environ.get("MUSE_STAGEB_CANDIDATE_NAME", "phase2b_diff_hybrid_r24")
CAND_OUT = WORK_DIR / CAND_NAME
CAND_OUT.mkdir(parents=True, exist_ok=True)

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd_tr = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_bf16_lora_hnsar_joint",
    "train-joint",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(MERGED_MANIFEST),
    "--output-dir",
    str(CAND_OUT),
    "--init-hnsar-path",
    os.environ.get(
        "MUSE_STAGEB_INIT_HNSAR",
        str(WORK_DIR / "variant_qk_only" / "hnsar_joint_routers_bf16.safetensors"),
    ),
    "--lora-rank",
    os.environ.get("MUSE_STAGEB_LORA_RANK", "24"),
    "--lora-alpha",
    os.environ.get("MUSE_STAGEB_LORA_ALPHA", "48.0"),
    "--lora-targets",
    os.environ.get("MUSE_STAGEB_LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj"),
    "--budgets",
    os.environ.get("MUSE_STAGEB_BUDGETS", "8192,4096,8192,2048,8192,16384"),
    "--num-steps",
    os.environ.get("MUSE_STAGEB_NUM_STEPS", "48"),
    "--grad-accum-steps",
    os.environ.get("MUSE_STAGEB_GRAD_ACCUM", "2"),
    "--max-seq-len",
    os.environ.get("MUSE_STAGEB_MAX_SEQ_LEN", "49152"),
    "--lora-lr",
    os.environ.get("MUSE_STAGEB_LORA_LR", "1.5e-4"),
    "--qk-lora-lr",
    os.environ.get("MUSE_STAGEB_QK_LR", "1.5e-4"),
    "--vo-lora-lr",
    os.environ.get("MUSE_STAGEB_VO_LR", "1.5e-5"),
    "--attngate-lr",
    os.environ.get("MUSE_STAGEB_ATTNGATE_LR", "2.5e-4"),
    "--hnsar-lr",
    os.environ.get("MUSE_STAGEB_HNSAR_LR", "2.5e-4"),
    "--kl-weight",
    os.environ.get("MUSE_STAGEB_KL_WEIGHT", "1.0"),
    "--layer-out-weight",
    os.environ.get("MUSE_STAGEB_LAYER_OUT_WEIGHT", "0.45"),
    "--router-kl-weight",
    os.environ.get("MUSE_STAGEB_ROUTER_KL_WEIGHT", "0.20"),
    "--key-conc-weight",
    os.environ.get("MUSE_STAGEB_KEY_CONC_WEIGHT", "0.25"),
    "--key-margin-weight",
    os.environ.get("MUSE_STAGEB_KEY_MARGIN_WEIGHT", "0.35"),
    "--key-margin-value",
    os.environ.get("MUSE_STAGEB_KEY_MARGIN_VALUE", "2.0"),
    "--p16-token-conc-weight",
    os.environ.get("MUSE_STAGEB_P16_TOK_WEIGHT", "0.35"),
    "--mlp-token-chunk",
    os.environ.get("MUSE_STAGEB_MLP_CHUNK", "2048"),
    "--offload-teacher-targets-to-cpu",
    "--fine16-budget-threshold",
    os.environ.get("MUSE_STAGEB_FINE16_THRESHOLD", "32768"),
    "--page-continuity-alpha",
    os.environ.get("MUSE_STAGEB_PAGE_CONTINUITY_ALPHA", "0.0"),
    "--save-every",
    os.environ.get("MUSE_STAGEB_SAVE_EVERY", "16"),
    "--vram-limit-gib",
    os.environ.get("MUSE_STAGEB_VRAM_LIMIT_GIB", "93.0"),
    "--max-vm-uptime-hours",
    "22.5",
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_PREFILL_BACKEND", "auto"),
    "--seed",
    os.environ.get("MUSE_STAGEB_SEED", "202627"),
]
init_lora = os.environ.get("MUSE_STAGEB_INIT_LORA", "").strip()
if init_lora:
    cmd_tr.extend(["--init-lora-path", init_lora])
qk_r_ov = os.environ.get("MUSE_STAGEB_QK_LORA_RANK", "").strip()
if qk_r_ov:
    cmd_tr.extend(["--qk-lora-rank", qk_r_ov])
vo_r_ov = os.environ.get("MUSE_STAGEB_VO_LORA_RANK", "").strip()
if vo_r_ov:
    cmd_tr.extend(["--vo-lora-rank", vo_r_ov])

run_with_heartbeat(cmd_tr, label=f"StageB-Train-{CAND_NAME}", env=env, cwd=str(REPO_DIR), heartbeat_sec=30)
""",
        ),
        _make_code_cell(
            "nb27b-code-03",
            "3. Re-Evaluate Tuned Phase-2B Candidate on Stage A RULER Matrix & Held-Out KL",
            _HEARTBEAT_HELPER_SRC
            + """
from pathlib import Path
import json

OUT_RULER = WORK_DIR / "stageA_ruler_2k_32k"
cmd_ev = [
    sys.executable,
    "-m",
    "muse_sparse.eval.phase2b_ruler_and_modelcard_eval",
    "ruler-sweep",
    "--model-path",
    str(MODEL_DIR),
    "--output-dir",
    str(OUT_RULER),
    "--baseline-hnsar-path",
    str(REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"),
    "--models",
    f"{CAND_NAME}={CAND_OUT}",
    "--seq-lens",
    os.environ.get("MUSE_STAGEA_SEQ_LENS", "16384,32768,65536,131072"),
    "--budgets",
    os.environ.get("MUSE_STAGEA_BUDGETS", "2048,4096,8192,16384,32768"),
    "--anchor-budget",
    os.environ.get("MUSE_STAGEA_ANCHOR_BUDGET", "8192"),
    "--anchor-samples-per-task",
    os.environ.get("MUSE_STAGEA_ANCHOR_SPT", "2"),
    "--elasticity-samples-per-task",
    os.environ.get("MUSE_STAGEA_ELAST_SPT", "1"),
    "--prompt-mode",
    os.environ.get("MUSE_STAGEA_PROMPT_MODE", "hybrid_fast"),
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_EVAL_PREFILL_BACKEND", "auto"),
    "--prefill-chunk-size",
    os.environ.get("MUSE_PREFILL_CHUNK_SIZE", "8192"),
]
hsb_ov = os.environ.get("MUSE_STAGEA_HIGH_SAMPLE_BUDGETS", "").strip()
if hsb_ov:
    cmd_ev.extend(["--high-sample-budgets", hsb_ov])
run_with_heartbeat(cmd_ev, label=f"StageB-RULER-{CAND_NAME}", env=env, cwd=str(REPO_DIR), heartbeat_sec=30)

# Also run smoke-eval KL check against shared_replay to confirm reasoning/diffuse preservation:
cmd_kl = [
    sys.executable,
    "-m",
    "muse_sparse.replay.train_bf16_lora_hnsar_joint",
    "smoke-eval",
    "--model-path",
    str(MODEL_DIR),
    "--replay-manifest",
    str(WORK_DIR / "shared_replay" / "bf16_self_replay_manifest.json"),
    "--lora-path",
    str(CAND_OUT / "global_nope_lora_bf16.safetensors"),
    "--hnsar-path",
    str(CAND_OUT / "hnsar_joint_routers_bf16.safetensors"),
    "--baseline-hnsar-path",
    str(REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"),
    "--budgets",
    "16384,8192,4096",
    "--max-samples",
    "8",
    "--max-seq-len",
    "32768",
    "--attn-impl",
    _resolve_attn_impl(),
    "--metrics-out",
    str(CAND_OUT / "smoke_kl_eval.json"),
]
run_with_heartbeat(cmd_kl, label=f"StageB-KL-{CAND_NAME}", env=env, cwd=str(REPO_DIR), heartbeat_sec=30)
""",
        ),
    ]
    return _wrap_notebook("colab_27b_stageB_8k_tuning_and_reeval.ipynb", cells)


def build_notebook_27c_stage_c_modelcard(
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    env_override_src = _format_env_overrides(env_overrides)
    cells: list[dict[str, Any]] = [
        _make_markdown_cell(
            "nb27c-md-00",
            (
                "# Stage C: Official Muse Glimmer 1.5 Model Card Long-Context & Multimodal Head-to-Head\n\n"
                "Loads FULL MULTIMODAL `MuseGlimmerForConditionalGeneration` (including the 1.8B ViT-G/14 "
                "Perception Encoder — NEVER `--language-model-only`) and evaluates `Measured Full Attention` "
                "vs `Measured Winning Joint Sparse (@ 8,192 & @ 16,384)` alongside Published Model Card scores "
                "on `MLCR (AA)`, `MMMU Pro`, `ScreenSpot-Pro (Original)`, and `Chartography (Original)`."
            ),
        ),
        _make_code_cell(
            "nb27c-code-01",
            "1. Run Official Model Card Long-Context (MLCR) & Multimodal (MMMU Pro, ScreenSpot-Pro, Chartography)",
            _KERNEL_GPU_CLEANUP_SRC
            + "\n"
            + _HEARTBEAT_HELPER_SRC
            + """
import json
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MUSE_REPO_DIR", "/content/muse-sparse")
os.environ.setdefault("MUSE_BF16_MODEL_PATH", "/content/models/Muse-Glimmer-1.5-30B")
os.environ.setdefault("MUSE_WORK_DIR", "/content/muse_joint_train")
"""
            + env_override_src
            + """
REPO_DIR = Path(os.environ["MUSE_REPO_DIR"]).resolve()
MODEL_DIR = Path(os.environ["MUSE_BF16_MODEL_PATH"]).resolve()
WORK_DIR = Path(os.environ["MUSE_WORK_DIR"]).resolve()
WINNING_CKPT = Path(
    os.environ.get("MUSE_STAGEC_WINNING_CKPT", str(WORK_DIR / "phase2b_diff_hybrid_r24"))
).resolve()
OUT_MC = WORK_DIR / "stageC_modelcard_eval"
OUT_MC.mkdir(parents=True, exist_ok=True)

assert (WINNING_CKPT / "hnsar_joint_routers_bf16.safetensors").is_file(), f"Missing winner routers in {WINNING_CKPT}"

env = dict(os.environ)
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

cmd = [
    sys.executable,
    "-m",
    "muse_sparse.eval.phase2b_ruler_and_modelcard_eval",
    "modelcard-eval",
    "--model-path",
    str(MODEL_DIR),
    "--winning-ckpt-dir",
    str(WINNING_CKPT),
    "--output-dir",
    str(OUT_MC),
    "--benchmarks",
    os.environ.get("MUSE_STAGEC_BENCHMARKS", "mlcr_aa,mmmu_pro,screenspot_pro,chartography"),
    "--sparse-budgets",
    os.environ.get("MUSE_STAGEC_BUDGETS", "8192,16384"),
    "--mlcr-max-docsets",
    os.environ.get("MUSE_STAGEC_MLCR_DOCSETS", "10"),
    "--mmmu-per-subject",
    os.environ.get("MUSE_STAGEC_MMMU_PER_SUB", "2"),
    "--screenspot-per-group-ui",
    os.environ.get("MUSE_STAGEC_SSPRO_PER_BUCKET", "5"),
    "--attn-impl",
    _resolve_attn_impl(),
    "--prefill-backend",
    os.environ.get("MUSE_EVAL_PREFILL_BACKEND", "auto"),
]
f16_ov = os.environ.get("MUSE_STAGEC_FINE16_THRESHOLD", "").strip()
if f16_ov:
    cmd.extend(["--fine16-budget-threshold", f16_ov])
pca_ov = os.environ.get("MUSE_STAGEC_PAGE_CONTINUITY_ALPHA", "").strip()
if pca_ov:
    cmd.extend(["--page-continuity-alpha", pca_ov])

run_with_heartbeat(cmd, label="StageC-ModelCard-Eval", env=env, cwd=str(REPO_DIR), heartbeat_sec=30)
summary = json.loads((OUT_MC / "modelcard_benchmarks_summary.json").read_text(encoding="utf-8"))
print("[Stage C Summary]", json.dumps(summary["benchmarks"], indent=2), flush=True)
""",
        ),
    ]
    return _wrap_notebook("colab_27c_stageC_modelcard_eval.ipynb", cells)


def generate_phase2b_notebooks(
    out_dir: Path,
    *,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        PHASE2B_NOTEBOOK_FILENAMES[0]: lambda: build_notebook_27a_stage_a_ruler(env_overrides),
        PHASE2B_NOTEBOOK_FILENAMES[1]: lambda: build_notebook_27b_stage_b_tuning(env_overrides),
        PHASE2B_NOTEBOOK_FILENAMES[2]: lambda: build_notebook_27c_stage_c_modelcard(env_overrides),
    }
    written: dict[str, Path] = {}
    for fname, fn in builders.items():
        nb = fn()
        p = out_dir / fname
        p.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        written[fname] = p
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Task 27 Colab .ipynb notebooks.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("notebooks"),
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Optional KEY=VALUE overrides embedded into the generated notebooks.",
    )
    args = parser.parse_args()
    overrides: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v
    written = generate_phase2b_notebooks(args.output_dir, env_overrides=overrides or None)
    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
