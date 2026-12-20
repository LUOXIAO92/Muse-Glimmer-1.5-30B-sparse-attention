"""Environment and read-only checkpoint safety helpers for Muse-Glimmer NVFP4 runtime."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
_RAW_BIN_DIRS: tuple[str, ...] = (
    str(Path(sys.executable).resolve().parent),
    os.path.join(_CUDA_HOME, "bin"),
    "/usr/local/cuda/bin",
)
REQUIRED_BIN_DIRS: tuple[str, ...] = tuple(dict.fromkeys(_RAW_BIN_DIRS))

DEFAULT_NVFP4_CHECKPOINT: str = os.environ.get(
    "MUSE_NVFP4_MODEL_PATH", "/models/Muse-Glimmer-1.5-30B-NVFP4"
)
DEFAULT_BF16_MODEL_PATH: str = os.environ.get(
    "MUSE_BF16_MODEL_PATH", "/models/Muse-Glimmer-1.5-30B"
)
DEFAULT_BF16_CHECKPOINT: str = DEFAULT_BF16_MODEL_PATH
READONLY_META_MODELS_PREFIX: str = os.environ.get(
    "MUSE_READONLY_MODELS_ROOT", str(Path(DEFAULT_NVFP4_CHECKPOINT).parent)
)

DEFAULT_SPARSE_CACHE_DIR: Path = Path(
    os.environ.get("MUSE_SPARSE_CACHE_DIR", "./shared_cache")
)
SPARSE_CACHE_PLACEHOLDER: str = "<SPARSE_CACHE_DIR>"

_PACKAGE_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLED_HNSAR_SAFETENSORS: Path = (
    _PACKAGE_REPO_ROOT / "weights" / "hnsar_stage3_routers_bf16.safetensors"
    if (
        _PACKAGE_REPO_ROOT / "weights" / "hnsar_stage3_routers_bf16.safetensors"
    ).is_file()
    else Path("weights/hnsar_stage3_routers_bf16.safetensors")
)
DEFAULT_BUNDLED_HNSAR_MANIFEST: Path = (
    _PACKAGE_REPO_ROOT / "weights" / "router_manifest.json"
    if (_PACKAGE_REPO_ROOT / "weights" / "router_manifest.json").is_file()
    else Path("weights/router_manifest.json")
)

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


def get_sparse_cache_dir() -> Path:
    """Return active sparse cache directory from ``MUSE_SPARSE_CACHE_DIR`` (default ``./shared_cache``)."""
    return Path(os.environ.get("MUSE_SPARSE_CACHE_DIR", str(DEFAULT_SPARSE_CACHE_DIR)))


def resolve_sparse_cache_path(path_or_placeholder: str | os.PathLike[str]) -> Path:
    """Expand portable ``<SPARSE_CACHE_DIR>`` prefix in manifest paths against ``MUSE_SPARSE_CACHE_DIR``."""
    raw = str(path_or_placeholder)
    if raw == SPARSE_CACHE_PLACEHOLDER:
        return get_sparse_cache_dir()
    prefix = SPARSE_CACHE_PLACEHOLDER + "/"
    if raw.startswith(prefix):
        return get_sparse_cache_dir() / raw[len(prefix) :]
    return Path(raw)


def ensure_runtime_path() -> str:
    """Prepend active Python env ``bin`` (ninja) and CUDA ``bin`` (nvcc) to ``PATH`` idempotently.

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
    protected_roots = {
        Path(
            os.environ.get("MUSE_READONLY_MODELS_ROOT", READONLY_META_MODELS_PREFIX)
        ).resolve(),
        Path(
            os.environ.get("MUSE_NVFP4_MODEL_PATH", DEFAULT_NVFP4_CHECKPOINT)
        ).resolve(),
        Path(
            os.environ.get("MUSE_BF16_MODEL_PATH", DEFAULT_BF16_CHECKPOINT)
        ).resolve(),
    }
    for ro_root in protected_roots:
        if resolved == ro_root or ro_root in resolved.parents:
            raise PermissionError(
                f"Refusing to write inside strictly read-only base model directory: {resolved}"
            )
    return resolved


# Execute immediately on import so all downstream modules see ninja and nvcc on PATH.
ensure_runtime_path()
