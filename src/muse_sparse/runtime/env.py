"""Environment and read-only checkpoint safety helpers for Muse-Glimmer NVFP4 runtime."""

from __future__ import annotations

import os
from pathlib import Path

REQUIRED_BIN_DIRS: tuple[str, ...] = (
    "/home/luoxiao/.miniconda3/envs/py3.14/bin",
    "/usr/local/cuda/bin",
)

DEFAULT_NVFP4_CHECKPOINT = (
    "/home/luoxiao/virtualDisk/models/LLM/meta-models/Muse-Glimmer-1.5-30B-NVFP4"
)
DEFAULT_BF16_CHECKPOINT = (
    "/home/luoxiao/virtualDisk/models/LLM/meta-models/Muse-Glimmer-1.5-30B"
)
READONLY_META_MODELS_PREFIX = "/home/luoxiao/virtualDisk/models/LLM/meta-models"

GLOBAL_NOPE_LAYER_INDICES: tuple[int, ...] = (
    3,
    7,
    11,
    15,
    19,
    23,
    27,
    31,
    35,
    39,
    43,
    47,
    51,
)
SLIDING_ROPE_LAYER_INDICES: tuple[int, ...] = tuple(
    i for i in range(52) if i not in GLOBAL_NOPE_LAYER_INDICES
)


def ensure_runtime_path() -> str:
    """Prepend py3.14/bin (ninja) and /usr/local/cuda/bin (nvcc) to PATH idempotently.

    Must be invoked before importing ``flashinfer``, ``triton``, or JIT CUDA extensions.
    """
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    prepend = [d for d in REQUIRED_BIN_DIRS if d not in parts]
    if prepend:
        os.environ["PATH"] = os.pathsep.join([*prepend, *parts])
    else:
        # Ensure REQUIRED_BIN_DIRS stay ahead of generic system paths in priority order.
        head = [d for d in REQUIRED_BIN_DIRS]
        tail = [p for p in parts if p not in REQUIRED_BIN_DIRS]
        os.environ["PATH"] = os.pathsep.join([*head, *tail])
    return os.environ["PATH"]


def resolve_readonly_checkpoint_dir(checkpoint_dir: str | os.PathLike[str]) -> Path:
    """Validate that a checkpoint directory exists and is readable without mutating it."""
    path = Path(checkpoint_dir).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"Checkpoint directory is not readable: {path}")
    return path


def assert_not_inside_readonly_models(target_path: str | os.PathLike[str]) -> Path:
    """Guard ensuring no output file is ever written inside base model directories."""
    resolved = Path(target_path).resolve()
    ro_root = Path(READONLY_META_MODELS_PREFIX).resolve()
    if resolved == ro_root or ro_root in resolved.parents:
        raise PermissionError(
            f"Refusing to write inside strictly read-only base model directory: {resolved}"
        )
    return resolved


# Execute immediately on import so all downstream modules see ninja and nvcc on PATH.
ensure_runtime_path()
