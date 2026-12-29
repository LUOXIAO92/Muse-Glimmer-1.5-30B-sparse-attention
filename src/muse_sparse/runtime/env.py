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
_CONTAINER_SPARSE_HOME: Path = Path(
    os.environ.get("MUSE_SPARSE_HOME", "/opt/muse-sparse")
)


DEFAULT_NOPE_INDEXER_HF_REPO_ID: str = "LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer"


def _resolve_bundled_asset(rel_path: str) -> Path:
    for base in (_PACKAGE_REPO_ROOT, _CONTAINER_SPARSE_HOME):
        cand = base / rel_path
        if cand.is_file():
            return cand
    return Path(rel_path)


def _resolve_default_local_nope_indexer_safetensors() -> Path:
    bf16_cand = _resolve_bundled_asset("weights/nope_indexer_bf16.safetensors")
    if bf16_cand.is_file():
        return bf16_cand
    return _resolve_bundled_asset("weights/nope_indexer_fp8.safetensors")


DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS: Path = (
    _resolve_default_local_nope_indexer_safetensors()
)
DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST: Path = _resolve_bundled_asset(
    "weights/nope_indexer_manifest.json"
)


def resolve_default_nope_indexer_weights_path(
    *,
    require_safetensors: bool = True,
) -> Path:
    """Resolve local ``weights/nope_indexer_{bf16,fp8}.safetensors`` if present, else auto-download from HF Hub."""
    container_home = Path(
        os.environ.get("MUSE_SPARSE_HOME", str(_CONTAINER_SPARSE_HOME))
    )
    search_roots = (_PACKAGE_REPO_ROOT, container_home, Path.cwd())
    for rel_path in (
        "weights/nope_indexer_bf16.safetensors",
        "weights/nope_indexer_fp8.safetensors",
    ):
        for base in search_roots:
            cand = base / rel_path
            if cand.is_file():
                return cand

    from ..export.merge_bf16_and_gguf import resolve_indexer_source

    return resolve_indexer_source(
        DEFAULT_NOPE_INDEXER_HF_REPO_ID,
        require_safetensors=require_safetensors,
    ).resolved_path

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


def compat_flash_attn_func(
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    causal: bool = True,
    softmax_scale: float | None = None,
) -> Any:
    """Drop-in ``flash_attn_func`` using ``flash_attn`` or ``vllm.vllm_flash_attn`` (`varlen`)."""
    try:
        from flash_attn import flash_attn_func as _fa_func

        return _fa_func(q_bshd, k_bshd, v_bshd, causal=causal, softmax_scale=softmax_scale)
    except ImportError:
        pass

    import torch

    bsz, sq, hq, dim = q_bshd.shape
    _, sk, hkv, _ = k_bshd.shape
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func as _vfa_varlen

        cu_q = torch.arange(0, (bsz + 1) * sq, sq, device=q_bshd.device, dtype=torch.int32)
        cu_k = torch.arange(0, (bsz + 1) * sk, sk, device=k_bshd.device, dtype=torch.int32)
        out_flat = _vfa_varlen(
            q_bshd.reshape(bsz * sq, hq, dim),
            k_bshd.reshape(bsz * sk, hkv, dim),
            v_bshd.reshape(bsz * sk, hkv, dim),
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=sq,
            max_seqlen_k=sk,
            causal=causal,
            softmax_scale=softmax_scale,
        )
        return out_flat.view(bsz, sq, hq, dim)
    except ImportError:
        import torch.nn.functional as F

        q_bhsd = q_bshd.transpose(1, 2)
        k_bhsd = k_bshd.transpose(1, 2)
        v_bhsd = v_bshd.transpose(1, 2)
        if causal and sq != sk:
            q_pos = torch.arange(sk - sq, sk, device=q_bshd.device).unsqueeze(1)
            k_pos = torch.arange(sk, device=k_bshd.device).unsqueeze(0)
            mask = k_pos <= q_pos
            u_bhsd = F.scaled_dot_product_attention(
                q_bhsd, k_bhsd, v_bhsd, attn_mask=mask, scale=softmax_scale, enable_gqa=True
            )
        else:
            u_bhsd = F.scaled_dot_product_attention(
                q_bhsd, k_bhsd, v_bhsd, is_causal=causal, scale=softmax_scale, enable_gqa=True
            )
        return u_bhsd.transpose(1, 2)
