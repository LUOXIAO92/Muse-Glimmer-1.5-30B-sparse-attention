"""Cached deterministic offline 13-layer ``NoPE-Indexer`` test fixtures (`BF16` & `FP8`).

Builds synthetic 13-layer (`GLOBAL_NOPE_LAYER_INDICES`) checkpoints once per test process in an
isolated ``tempfile.TemporaryDirectory`` outside the Git repository and cleans up via ``atexit``:
  * ``get_synthetic_bf16_indexer_safetensors()``: ``195`` tensors (`storage_dtype="bfloat16"`,
    ``enable_cmp="1"``, ``has_cmp_weights="1"``, ``summary_kv_mode="nvfp4"``).
  * ``get_synthetic_fp8_indexer_safetensors()``: ``221`` tensors (`storage_dtype="float8_e4m3fn"`,
    ``enable_cmp="1"``, ``has_cmp_weights="1"``, ``summary_kv_mode="nvfp4"``).
"""

from __future__ import annotations

import atexit
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    NoPEIndexerConfig,
    NoPEIndexerCore,
    build_13_layer_nope_indexer_cores,
    save_nope_indexer_checkpoint,
)
from muse_sparse.runtime import GLOBAL_NOPE_LAYER_INDICES  # noqa: E402

_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_CACHED_FP8_PATH: Path | None = None
_CACHED_BF16_PATH: Path | None = None
_CACHED_CORES: nn.ModuleDict | None = None


def _ensure_fixture_dir() -> Path:
    global _TMP_DIR
    if _TMP_DIR is None:
        _TMP_DIR = tempfile.TemporaryDirectory(prefix="muse_sparse_indexer_fixtures_")
        atexit.register(_TMP_DIR.cleanup)
    return Path(_TMP_DIR.name)


def _get_deterministic_13_layer_cores() -> nn.ModuleDict:
    global _CACHED_CORES
    if _CACHED_CORES is not None:
        return _CACHED_CORES

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202650)
        cfg = NoPEIndexerConfig(
            hidden_size=128,  # divisible by 32 for GGML Q8_0 / Q4_0 / NVFP4
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            subblock_size=4,
            page_size=16,
            q_tile_size=16,
            use_head_proj=True,
            enable_cmp=True,
            include_cmp_modules=True,
            summary_kv_mode="nvfp4",
            prefill_backend="reference",
        )
        cores = build_13_layer_nope_indexer_cores(
            cfg,
            layer_indices=GLOBAL_NOPE_LAYER_INDICES,
            device="cpu",
        )
        with torch.no_grad():
            for l_str, mod in cores.items():
                assert isinstance(mod, NoPEIndexerCore)
                scale = 1.0 + 0.01 * int(l_str)
                mod.indexer.q_norm.weight.uniform_(-0.15, 1.25).mul_(scale)
                mod.indexer.k_norm.weight.uniform_(-0.15, 0.45).mul_(scale)
                if mod.indexer.head_proj is not None:
                    mod.indexer.head_proj.weight.normal_(0.0, 0.05)
                if mod.cmp_branch is not None and mod.fusion is not None:
                    mod.cmp_branch.w_dma.normal_(0.0, 0.08)
                    mod.cmp_branch.w_cmp_k1.normal_(0.0, 0.05)
                    mod.cmp_branch.w_cmp_k2.normal_(0.0, 0.05)
                    mod.cmp_branch.w_cmp_v1.normal_(0.0, 0.05)
                    mod.cmp_branch.w_cmp_v2.normal_(0.0, 0.05)
                    mod.fusion.alpha_cmp.uniform_(0.85, 1.15)
                    mod.fusion.delta_lh.uniform_(-2.2, -1.5)
                    mod.fusion.w_psi.normal_(0.0, 0.04)
                mod.indexer.invalidate_fused_weights()
        cores.eval()
    _CACHED_CORES = cores
    return cores


def get_synthetic_fp8_indexer_safetensors() -> Path:
    """Return cached synthetic 13-layer ``nope_indexer_fp8.safetensors`` (`221` tensors)."""
    global _CACHED_FP8_PATH
    if _CACHED_FP8_PATH is not None and _CACHED_FP8_PATH.is_file():
        return _CACHED_FP8_PATH

    out_path = _ensure_fixture_dir() / "nope_indexer_fp8.safetensors"
    cores = _get_deterministic_13_layer_cores()
    info = save_nope_indexer_checkpoint(
        cores,
        out_path,
        storage_dtype=torch.float8_e4m3fn,
        include_cmp=True,
        extra_metadata={"stage": "stage2_cmp_aligned", "step": "18"},
    )
    assert info["num_tensors"] == 221, f"Expected 221 FP8 tensors, got {info['num_tensors']}"
    _CACHED_FP8_PATH = out_path
    return out_path


def get_synthetic_bf16_indexer_safetensors() -> Path:
    """Return cached synthetic 13-layer ``nope_indexer_bf16.safetensors`` (`195` tensors)."""
    global _CACHED_BF16_PATH
    if _CACHED_BF16_PATH is not None and _CACHED_BF16_PATH.is_file():
        return _CACHED_BF16_PATH

    out_path = _ensure_fixture_dir() / "nope_indexer_bf16.safetensors"
    cores = _get_deterministic_13_layer_cores()
    info = save_nope_indexer_checkpoint(
        cores,
        out_path,
        storage_dtype=torch.bfloat16,
        include_cmp=True,
        extra_metadata={"stage": "stage2_cmp_aligned", "step": "18"},
    )
    assert info["num_tensors"] == 195, f"Expected 195 BF16 tensors, got {info['num_tensors']}"
    _CACHED_BF16_PATH = out_path
    return out_path
