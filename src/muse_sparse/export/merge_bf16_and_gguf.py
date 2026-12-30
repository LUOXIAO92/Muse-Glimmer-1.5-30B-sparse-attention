"""One-click Frozen BF16 `NoPE-Indexer` Packaging, Zero-Dequant Community Quantized GGUF Fusion, & `GGUF v3` Exporter.

Provides three strictly read-only-safe export/fusion workflows (input checkpoints & GGUFs are NEVER modified):

1. ``inject_indexer_into_quantized_gguf(...)`` (`inject-gguf` mode):
   - Zero-dequantization, zero-BF16-intermediate binary streaming fusion of the 13-layer
     ``NoPE-Indexer`` weights directly into ANY pre-quantized community GGUF v3 file (single
     ``.gguf`` or multi-shard split ``*-00001-of-0000N.gguf``, including ``IQ3_S``,
     ``GSQ-RCO-IQ3_S``, Unsloth Dynamic 2.0 ``UD-Q4_K_XL`` / ``IQ4_XS`` / ``IQ2_XXS``,
     ``Q4_K_M``, ``Q6_K``, ``MXFP4``, and custom/unknown fork ``ggml_type`` IDs).
   - Streams every base quantized tensor byte-for-bit identically in ``8 MiB`` chunks while
     preserving all raw metadata KV value types (including typed/nested ``ARRAY``s) and appending
     ``blk.{bid}.indexer.*`` tensors + ``{arch}.attention.indexer.*`` metadata.

2. ``merge_bf16_checkpoint(...)`` (`merge-bf16` mode):
   - Opens the base BF16 HF checkpoint read-only (sharded ``model.safetensors.index.json`` or
     single ``model.safetensors``).
   - Zero-copy hardlinks (falling back to symlinks across filesystems, or full copy with
     ``copy_all_shards=True``) all 100%-frozen base shards (including the 1.8B ViT-G/14 vision tower).
   - Writes the 13-layer ``NoPE-Indexer`` ``self_attn.indexer.*`` tensors (and optional Background
     Summary tensors if ``include_background_summary=True`` / ``include_cmp=True``) into a clean
     companion shard ``model-sparse-indexer.safetensors``, registers every tensor inside
     ``model.safetensors.index.json``, and writes ``sparse_indexer_config`` into ``config.json``.

3. ``export_merged_model_to_gguf(...)`` & ``export_standalone_indexer_gguf(...)`` (`export-gguf` mode):
   - Pure-Python standards-compliant **GGUF v3** binary writer (`magic = b"GGUF"`, `version = 3`,
     `32`-byte alignment, reversed GGML dimension order, zero external repository patches).
   - Supports ``BF16 (30)``, ``F16 (1)``, ``F32 (0)``, and block-32 ``Q8_0 (8)`` tensor encoding,
     plus universal ``read_gguf_v3(...)`` header/metadata inspection across all official ``0..39``
     and custom ``ggml_type`` IDs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
from typing import Any, BinaryIO

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
import torch

from ..kv_cache.summary_quantization import (
    dequantize_fp8_e4m3_per_vector,
    quantize_fp8_e4m3_per_vector,
)
from ..runtime.env import (
    DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    GLOBAL_NOPE_LAYER_INDICES,
    _resolve_bundled_asset,
    assert_not_inside_readonly_models,
    resolve_readonly_checkpoint_dir,
)

GGUF_MAGIC: bytes = b"GGUF"
GGUF_VERSION: int = 3
GGUF_DEFAULT_ALIGNMENT: int = 32
GGUF_MAX_TENSOR_NAME_BYTES: int = 64
INDEXER_COMPANION_SHARD_NAME: str = "model-sparse-indexer.safetensors"
STREAM_COPY_CHUNK_BYTES: int = 8 * 1024 * 1024  # 8 MiB streaming copy chunks


class GGUFValueType(IntEnum):
    """Official GGUF v3 metadata value type enum."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    """Official ``llama.cpp`` ``ggml_type`` enum values (`0..39`) used in GGUF v3 tensor headers."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39


# Exact llama.cpp `ggml_type_traits` table: `type_id -> (type_name, block_size, type_size_bytes)`
GGML_TYPE_TRAITS: dict[int, tuple[str, int, int]] = {
    int(GGMLType.F32): ("F32", 1, 4),
    int(GGMLType.F16): ("F16", 1, 2),
    int(GGMLType.Q4_0): ("Q4_0", 32, 18),
    int(GGMLType.Q4_1): ("Q4_1", 32, 20),
    int(GGMLType.Q5_0): ("Q5_0", 32, 22),
    int(GGMLType.Q5_1): ("Q5_1", 32, 24),
    int(GGMLType.Q8_0): ("Q8_0", 32, 34),
    int(GGMLType.Q8_1): ("Q8_1", 32, 36),
    int(GGMLType.Q2_K): ("Q2_K", 256, 84),
    int(GGMLType.Q3_K): ("Q3_K", 256, 110),
    int(GGMLType.Q4_K): ("Q4_K", 256, 144),
    int(GGMLType.Q5_K): ("Q5_K", 256, 176),
    int(GGMLType.Q6_K): ("Q6_K", 256, 210),
    int(GGMLType.Q8_K): ("Q8_K", 256, 292),
    int(GGMLType.IQ2_XXS): ("IQ2_XXS", 256, 66),
    int(GGMLType.IQ2_XS): ("IQ2_XS", 256, 74),
    int(GGMLType.IQ3_XXS): ("IQ3_XXS", 256, 98),
    int(GGMLType.IQ1_S): ("IQ1_S", 256, 50),
    int(GGMLType.IQ4_NL): ("IQ4_NL", 32, 18),
    int(GGMLType.IQ3_S): ("IQ3_S", 256, 110),
    int(GGMLType.IQ2_S): ("IQ2_S", 256, 82),
    int(GGMLType.IQ4_XS): ("IQ4_XS", 256, 136),
    int(GGMLType.I8): ("I8", 1, 1),
    int(GGMLType.I16): ("I16", 1, 2),
    int(GGMLType.I32): ("I32", 1, 4),
    int(GGMLType.I64): ("I64", 1, 8),
    int(GGMLType.F64): ("F64", 1, 8),
    int(GGMLType.IQ1_M): ("IQ1_M", 256, 56),
    int(GGMLType.BF16): ("BF16", 1, 2),
    int(GGMLType.TQ1_0): ("TQ1_0", 256, 54),
    int(GGMLType.TQ2_0): ("TQ2_0", 256, 66),
    int(GGMLType.MXFP4): ("MXFP4", 32, 17),
}

_KNOWN_GGML_TYPE_IDS: frozenset[int] = frozenset(int(x) for x in GGMLType)


def ggml_type_name(ggml_type: GGMLType | int) -> str:
    """Return human-readable GGML quant name for official (`0..39`) or custom fork IDs."""
    raw_id = int(ggml_type)
    if raw_id in GGML_TYPE_TRAITS:
        return GGML_TYPE_TRAITS[raw_id][0]
    if isinstance(ggml_type, GGMLType):
        return ggml_type.name
    return f"CUSTOM_GGML_TYPE_{raw_id}"


_GGML_TYPE_ALIASES: dict[str, GGMLType] = {
    "f32": GGMLType.F32,
    "fp32": GGMLType.F32,
    "float32": GGMLType.F32,
    "f16": GGMLType.F16,
    "fp16": GGMLType.F16,
    "float16": GGMLType.F16,
    "bf16": GGMLType.BF16,
    "bfloat16": GGMLType.BF16,
    "q8_0": GGMLType.Q8_0,
    "q8": GGMLType.Q8_0,
}

# Standard llama.cpp general.file_type codes:
_GENERAL_FILE_TYPE_BY_GGML: dict[GGMLType, int] = {
    GGMLType.F32: 0,
    GGMLType.F16: 1,
    GGMLType.Q8_0: 7,
    GGMLType.BF16: 32,
}


def parse_ggml_type(name_or_type: str | GGMLType) -> GGMLType:
    if isinstance(name_or_type, GGMLType):
        return name_or_type
    key = str(name_or_type).strip().lower()
    if key not in _GGML_TYPE_ALIASES:
        raise ValueError(
            f"Unsupported GGML dtype {name_or_type!r}; expected one of {sorted(_GGML_TYPE_ALIASES)}."
        )
    return _GGML_TYPE_ALIASES[key]


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _ggml_tensor_nbytes_from_dims(
    ggml_dims: Sequence[int],
    raw_ggml_type: GGMLType | int,
) -> int:
    """Compute exact GGML tensor byte length `(ne[0] // blck_size) * type_size * prod(ne[1:])`."""
    raw_id = int(raw_ggml_type)
    if raw_id not in GGML_TYPE_TRAITS:
        raise ValueError(f"Unsupported or unknown GGML type ID: {raw_id}")
    type_name, block_size, type_size = GGML_TYPE_TRAITS[raw_id]
    if len(ggml_dims) == 0:
        if block_size != 1:
            raise ValueError(
                f"0-D scalar tensor cannot use block-quantized GGML type {type_name}"
            )
        return int(type_size)
    ne0 = int(ggml_dims[0])
    if ne0 % block_size != 0:
        raise ValueError(
            f"GGML type {type_name} requires innermost dim ne[0]={ne0} divisible by {block_size}"
        )
    higher = 1
    for d in ggml_dims[1:]:
        higher *= int(d)
    return (ne0 // block_size) * int(type_size) * higher


def _tensor_nbytes_for_ggml(num_elements: int, ggml_type: GGMLType | int) -> int:
    return _ggml_tensor_nbytes_from_dims((int(num_elements),), int(ggml_type))


def quantize_ggml_q8_0(tensor: torch.Tensor) -> bytes:
    """Block-32 ``GGML_TYPE_Q8_0`` quantization: ``2 B float16 delta + 32 B int8 qs`` per 32 elems."""
    flat = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
    n = int(flat.numel())
    if n % 32 != 0:
        raise ValueError(f"GGML Q8_0 requires numel % 32 == 0, got {n}")
    n_blk = n // 32
    blocks = flat.view(n_blk, 32).numpy()  # float32 [n_blk, 32]
    amax = np.max(np.abs(blocks), axis=1)  # [n_blk]
    d_f16 = (amax / 127.0).astype("<f2")  # [n_blk]
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)  # [n_blk, 32]

    packed = np.empty((n_blk, 34), dtype=np.uint8)
    packed[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    packed[:, 2:] = qs.view(np.uint8)
    return packed.tobytes()


def dequantize_ggml_q8_0(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Dequantize ``GGML_TYPE_Q8_0`` bytes back into ``torch.float32`` of ``shape``."""
    numel = 1
    for s in shape:
        numel *= int(s)
    if numel % 32 != 0:
        raise ValueError(f"GGML Q8_0 requires numel % 32 == 0, got {numel}")
    n_blk = numel // 32
    expected_bytes = n_blk * 34
    if len(raw) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} Q8_0 bytes, got {len(raw)}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    d_f16 = arr[:, :2].copy().view("<f2").reshape(n_blk, 1).astype(np.float32)
    qs = arr[:, 2:].copy().view(np.int8).astype(np.float32)
    out = (qs * d_f16).reshape(shape)
    return torch.from_numpy(out)


def encode_tensor_to_ggml_bytes(
    tensor: torch.Tensor,
    ggml_type: GGMLType,
) -> bytes:
    """Serialize a PyTorch tensor to exact little-endian GGML v3 binary payload bytes."""
    t_cpu = tensor.detach().to(device="cpu").contiguous()
    if ggml_type == GGMLType.F32:
        return np.ascontiguousarray(t_cpu.float().numpy(), dtype="<f4").tobytes()
    if ggml_type == GGMLType.F16:
        return np.ascontiguousarray(t_cpu.to(torch.float16).numpy(), dtype="<f2").tobytes()
    if ggml_type == GGMLType.BF16:
        u16 = t_cpu.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        return np.ascontiguousarray(u16, dtype="<u2").tobytes()
    if ggml_type == GGMLType.Q8_0:
        return quantize_ggml_q8_0(t_cpu)
    raise ValueError(f"Unsupported GGMLType: {ggml_type}")


def decode_ggml_bytes_to_tensor(
    raw: bytes,
    pt_shape: tuple[int, ...],
    ggml_type: GGMLType | int,
) -> torch.Tensor:
    """Decode GGML v3 binary payload bytes back into a PyTorch tensor of ``pt_shape``."""
    raw_id = int(ggml_type)
    if raw_id == int(GGMLType.F32):
        arr = np.frombuffer(raw, dtype="<f4").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.F16):
        arr = np.frombuffer(raw, dtype="<f2").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.BF16):
        arr = np.frombuffer(raw, dtype="<u2").copy().reshape(pt_shape)
        return torch.from_numpy(arr).view(torch.bfloat16)
    if raw_id == int(GGMLType.Q8_0):
        return dequantize_ggml_q8_0(raw, pt_shape)
    if raw_id == int(GGMLType.I8):
        arr = np.frombuffer(raw, dtype=np.int8).copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.I16):
        arr = np.frombuffer(raw, dtype="<i2").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.I32):
        arr = np.frombuffer(raw, dtype="<i4").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.I64):
        arr = np.frombuffer(raw, dtype="<i8").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if raw_id == int(GGMLType.F64):
        arr = np.frombuffer(raw, dtype="<f8").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    raise ValueError(
        f"Direct tensor decoding not supported for quantized GGML type "
        f"{ggml_type_name(ggml_type)} (id={raw_id}); use load_tensors=False or "
        f"tensor_names=[...] for zero-dequant inspection."
    )


# ==============================================================================
# Pure-Python Standards-Compliant GGUF v3 Binary Writer & Reader
# ==============================================================================


def _pack_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_scalar(vtype: GGUFValueType, val: Any) -> bytes:
    if vtype == GGUFValueType.UINT8:
        return struct.pack("<B", int(val))
    if vtype == GGUFValueType.INT8:
        return struct.pack("<b", int(val))
    if vtype == GGUFValueType.UINT16:
        return struct.pack("<H", int(val))
    if vtype == GGUFValueType.INT16:
        return struct.pack("<h", int(val))
    if vtype == GGUFValueType.UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUFValueType.INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUFValueType.FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUFValueType.BOOL:
        return struct.pack("<?", bool(val))
    if vtype == GGUFValueType.STRING:
        return _pack_gguf_string(str(val))
    if vtype == GGUFValueType.UINT64:
        return struct.pack("<Q", int(val))
    if vtype == GGUFValueType.INT64:
        return struct.pack("<q", int(val))
    if vtype == GGUFValueType.FLOAT64:
        return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported scalar GGUFValueType: {vtype}")


def _pack_gguf_kv(key: str, vtype: GGUFValueType, val: Any, elem_type: GGUFValueType | None = None) -> bytes:
    parts = [_pack_gguf_string(key), struct.pack("<I", int(vtype))]
    if vtype == GGUFValueType.ARRAY:
        if elem_type is None:
            raise ValueError(f"ARRAY metadata key {key!r} requires elem_type.")
        seq = list(val)
        parts.append(struct.pack("<IQ", int(elem_type), len(seq)))
        for item in seq:
            parts.append(_pack_gguf_scalar(elem_type, item))
    else:
        parts.append(_pack_gguf_scalar(vtype, val))
    return b"".join(parts)


@dataclass(frozen=True)
class GGUFRawMetadataEntry:
    """Lossless GGUF v3 metadata KV representation preserving exact serialized type+value bytes."""

    key: str
    value_type: GGUFValueType
    value: Any
    raw_type_and_value_bytes: bytes

    def to_gguf_kv_bytes(self) -> bytes:
        return _pack_gguf_string(self.key) + self.raw_type_and_value_bytes


@dataclass(frozen=True)
class GGUFTensorSpec:
    """GGUF v3 tensor descriptor (storing PyTorch row-major shape & GGML reversed dims)."""

    name: str
    pt_shape: tuple[int, ...]
    ggml_type: GGMLType | int
    offset: int = 0
    raw_nbytes: int | None = None

    @property
    def raw_ggml_type(self) -> int:
        return int(self.ggml_type)

    @property
    def ggml_type_name(self) -> str:
        return ggml_type_name(self.ggml_type)

    @property
    def ggml_dims(self) -> tuple[int, ...]:
        """GGUF reverses PyTorch dimensions so ``ne[0]`` is the fastest-varying contiguous dim."""
        return tuple(reversed(self.pt_shape))

    @property
    def num_elements(self) -> int:
        n = 1
        for d in self.pt_shape:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        raw_id = int(self.ggml_type)
        if raw_id in GGML_TYPE_TRAITS:
            return _ggml_tensor_nbytes_from_dims(self.ggml_dims, raw_id)
        if self.raw_nbytes is not None:
            return int(self.raw_nbytes)
        raise ValueError(
            f"Unknown custom GGML type ID {raw_id} for tensor {self.name!r} without raw_nbytes."
        )


class GGUFv3Writer:
    """Streaming two-pass standards-compliant GGUF v3 binary writer (`32`-byte aligned)."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"GGUF alignment must be a positive power of 2, got {alignment}")
        self.alignment = int(alignment)
        self._kv_entries: list[tuple[str, GGUFValueType, Any, GGUFValueType | None]] = []
        self._kv_keys: set[str] = set()
        self._tensors: list[tuple[GGUFTensorSpec, Callable[[], torch.Tensor]]] = []
        self._tensor_names: set[str] = set()

    def add_kv(
        self,
        key: str,
        vtype: GGUFValueType,
        value: Any,
        *,
        elem_type: GGUFValueType | None = None,
    ) -> None:
        if key in self._kv_keys:
            raise ValueError(f"Duplicate GGUF metadata key: {key!r}")
        self._kv_keys.add(key)
        self._kv_entries.append((key, vtype, value, elem_type))

    def add_string(self, key: str, value: str) -> None:
        self.add_kv(key, GGUFValueType.STRING, str(value))

    def add_uint32(self, key: str, value: int) -> None:
        self.add_kv(key, GGUFValueType.UINT32, int(value))

    def add_int32(self, key: str, value: int) -> None:
        self.add_kv(key, GGUFValueType.INT32, int(value))

    def add_float32(self, key: str, value: float) -> None:
        self.add_kv(key, GGUFValueType.FLOAT32, float(value))

    def add_bool(self, key: str, value: bool) -> None:
        self.add_kv(key, GGUFValueType.BOOL, bool(value))

    def add_uint32_array(self, key: str, values: Sequence[int]) -> None:
        self.add_kv(
            key,
            GGUFValueType.ARRAY,
            [int(v) for v in values],
            elem_type=GGUFValueType.UINT32,
        )

    def add_string_array(self, key: str, values: Sequence[str]) -> None:
        self.add_kv(
            key,
            GGUFValueType.ARRAY,
            [str(v) for v in values],
            elem_type=GGUFValueType.STRING,
        )

    def add_tensor(
        self,
        name: str,
        pt_shape: Sequence[int],
        ggml_type: GGMLType,
        loader: Callable[[], torch.Tensor],
    ) -> None:
        name_b = name.encode("utf-8")
        if len(name_b) > GGUF_MAX_TENSOR_NAME_BYTES:
            raise ValueError(
                f"GGUF tensor name exceeds {GGUF_MAX_TENSOR_NAME_BYTES} bytes: {name!r} ({len(name_b)} B)"
            )
        if name in self._tensor_names:
            raise ValueError(f"Duplicate GGUF tensor name: {name!r}")
        self._tensor_names.add(name)
        spec = GGUFTensorSpec(
            name=name,
            pt_shape=tuple(int(d) for d in pt_shape),
            ggml_type=ggml_type,
        )
        self._tensors.append((spec, loader))

    def write(self, output_path: str | Path) -> dict[str, Any]:
        """Write complete aligned GGUF v3 binary atomically via temp file + fsync + replace."""
        out_path = assert_not_inside_readonly_models(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if "general.alignment" not in self._kv_keys:
            self.add_uint32("general.alignment", self.alignment)

        # Compute exact tensor data relative offsets:
        resolved_specs: list[tuple[GGUFTensorSpec, Callable[[], torch.Tensor]]] = []
        rel_offset = 0
        for spec, loader in self._tensors:
            aligned_off = _align_up(rel_offset, self.alignment)
            r_spec = GGUFTensorSpec(
                name=spec.name,
                pt_shape=spec.pt_shape,
                ggml_type=spec.ggml_type,
                offset=aligned_off,
            )
            resolved_specs.append((r_spec, loader))
            rel_offset = aligned_off + r_spec.nbytes

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            # 1. Header: magic + version(3) + tensor_count + kv_count
            f.write(GGUF_MAGIC)
            f.write(
                struct.pack(
                    "<IQQ",
                    GGUF_VERSION,
                    len(resolved_specs),
                    len(self._kv_entries),
                )
            )
            # 2. Metadata KV section
            for k, vt, val, et in self._kv_entries:
                f.write(_pack_gguf_kv(k, vt, val, elem_type=et))
            # 3. Tensor info section
            for spec, _ in resolved_specs:
                f.write(_pack_gguf_string(spec.name))
                dims = spec.ggml_dims
                f.write(struct.pack("<I", len(dims)))
                for d in dims:
                    f.write(struct.pack("<Q", int(d)))
                f.write(struct.pack("<IQ", int(spec.ggml_type), int(spec.offset)))

            # 4. Header-to-data alignment padding
            cur_pos = f.tell()
            data_start = _align_up(cur_pos, self.alignment)
            if data_start > cur_pos:
                f.write(b"\x00" * (data_start - cur_pos))

            # 5. Stream tensor payloads one by one (low peak RAM!)
            for spec, loader in resolved_specs:
                target_abs = data_start + spec.offset
                pos_now = f.tell()
                if target_abs > pos_now:
                    f.write(b"\x00" * (target_abs - pos_now))
                t = loader()
                if tuple(t.shape) != spec.pt_shape:
                    raise ValueError(
                        f"Tensor {spec.name!r} shape mismatch: expected {spec.pt_shape}, got {tuple(t.shape)}"
                    )
                payload = encode_tensor_to_ggml_bytes(t, spec.ggml_type)
                if len(payload) != spec.nbytes:
                    raise RuntimeError(
                        f"Encoded length mismatch for {spec.name!r}: {len(payload)} != {spec.nbytes}"
                    )
                f.write(payload)
                del t, payload

            # Final alignment padding:
            end_pos = f.tell()
            end_aligned = _align_up(end_pos, self.alignment)
            if end_aligned > end_pos:
                f.write(b"\x00" * (end_aligned - end_pos))
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_path, out_path)
        size_bytes = int(out_path.stat().st_size)
        return {
            "file": out_path.name,
            "gguf_version": GGUF_VERSION,
            "alignment": self.alignment,
            "tensor_count": len(resolved_specs),
            "metadata_kv_count": len(self._kv_entries),
            "data_start_offset": data_start,
            "size_bytes": size_bytes,
            "size_mib": round(size_bytes / float(1024**2), 3),
            "sha256": _compute_file_sha256(out_path),
        }


@dataclass
class GGUFParsedFile:
    """Parsed GGUF v3 file representation returned by ``read_gguf_v3``."""

    version: int
    alignment: int
    metadata: dict[str, Any]
    tensor_specs: dict[str, GGUFTensorSpec]
    data_start_offset: int
    tensors: dict[str, torch.Tensor] | None = None
    raw_metadata: dict[str, GGUFRawMetadataEntry] | None = None


_FIXED_SCALAR_FMT: dict[GGUFValueType, tuple[str, int]] = {
    GGUFValueType.UINT8: ("B", 1),
    GGUFValueType.INT8: ("b", 1),
    GGUFValueType.UINT16: ("H", 2),
    GGUFValueType.INT16: ("h", 2),
    GGUFValueType.UINT32: ("I", 4),
    GGUFValueType.INT32: ("i", 4),
    GGUFValueType.FLOAT32: ("f", 4),
    GGUFValueType.BOOL: ("?", 1),
    GGUFValueType.UINT64: ("Q", 8),
    GGUFValueType.INT64: ("q", 8),
    GGUFValueType.FLOAT64: ("d", 8),
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF in GGUF stream: needed {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8")


def _read_gguf_scalar(f: BinaryIO, vtype: GGUFValueType) -> Any:
    if vtype in _FIXED_SCALAR_FMT:
        fmt, nbytes = _FIXED_SCALAR_FMT[vtype]
        return struct.unpack(f"<{fmt}", _read_exact(f, nbytes))[0]
    if vtype == GGUFValueType.STRING:
        return _read_gguf_string(f)
    raise ValueError(f"Unsupported scalar GGUFValueType: {vtype}")


def _read_gguf_value(f: BinaryIO, vtype: GGUFValueType) -> Any:
    """Recursively read any GGUF v3 scalar or arbitrarily nested typed ARRAY value."""
    if vtype == GGUFValueType.ARRAY:
        raw_et, count = struct.unpack("<IQ", _read_exact(f, 12))
        et = GGUFValueType(raw_et)
        if et in _FIXED_SCALAR_FMT:
            fmt, item_bytes = _FIXED_SCALAR_FMT[et]
            if count == 0:
                return []
            raw_arr = _read_exact(f, count * item_bytes)
            return list(struct.unpack(f"<{count}{fmt}", raw_arr))
        return [_read_gguf_value(f, et) for _ in range(count)]
    return _read_gguf_scalar(f, vtype)


def read_gguf_v3(
    path: str | Path,
    *,
    load_tensors: bool = False,
    tensor_names: Sequence[str] | None = None,
) -> GGUFParsedFile:
    """Parse and validate any GGUF v3 file (supporting all official & custom GGML quant IDs)."""
    p = Path(path)
    file_size = int(p.stat().st_size)
    with open(p, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}; expected {GGUF_MAGIC!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Expected GGUF v{GGUF_VERSION}, got v{version}")

        metadata: dict[str, Any] = {}
        raw_metadata: dict[str, GGUFRawMetadataEntry] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            val_start = f.tell()
            (raw_vt,) = struct.unpack("<I", _read_exact(f, 4))
            vt = GGUFValueType(raw_vt)
            val = _read_gguf_value(f, vt)
            val_end = f.tell()
            f.seek(val_start)
            raw_tv = _read_exact(f, val_end - val_start)
            metadata[key] = val
            raw_metadata[key] = GGUFRawMetadataEntry(
                key=key,
                value_type=vt,
                value=val,
                raw_type_and_value_bytes=raw_tv,
            )

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF alignment in metadata: {alignment}")

        raw_tensor_headers: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name = _read_gguf_string(f)
            (ndim,) = struct.unpack("<I", _read_exact(f, 4))
            ggml_dims = tuple(struct.unpack(f"<{ndim}Q", _read_exact(f, 8 * ndim)))
            raw_gt, offset = struct.unpack("<IQ", _read_exact(f, 12))
            raw_tensor_headers.append((name, ggml_dims, int(raw_gt), int(offset)))

        data_start = _align_up(f.tell(), alignment)
        if data_start > file_size and tensor_count > 0:
            raise EOFError(
                f"GGUF data_start_offset ({data_start}) exceeds file size ({file_size})"
            )

        # Build sorted offset-span table so custom/unknown fork GGML quant IDs have exact byte spans:
        unique_offsets = sorted({off for _, _, _, off in raw_tensor_headers})
        span_by_offset: dict[int, int] = {}
        max_data_bytes = max(0, file_size - data_start)
        for idx, off in enumerate(unique_offsets):
            if off > max_data_bytes:
                raise EOFError(
                    f"GGUF tensor offset {off} exceeds data section size {max_data_bytes}"
                )
            next_off = (
                unique_offsets[idx + 1]
                if idx + 1 < len(unique_offsets)
                else max_data_bytes
            )
            span_by_offset[off] = int(next_off - off)

        specs: dict[str, GGUFTensorSpec] = {}
        for name, ggml_dims, raw_gt, offset in raw_tensor_headers:
            pt_shape = tuple(reversed(ggml_dims))
            gt: GGMLType | int = (
                GGMLType(raw_gt) if raw_gt in _KNOWN_GGML_TYPE_IDS else int(raw_gt)
            )
            if raw_gt in GGML_TYPE_TRAITS:
                inferred_nbytes = _ggml_tensor_nbytes_from_dims(ggml_dims, raw_gt)
                if data_start + offset + inferred_nbytes > file_size:
                    raise EOFError(
                        f"Tensor {name!r} ({ggml_type_name(gt)}, {inferred_nbytes} B at "
                        f"offset {offset}) extends past EOF ({file_size} B)"
                    )
            else:
                inferred_nbytes = span_by_offset[offset]
            specs[name] = GGUFTensorSpec(
                name=name,
                pt_shape=pt_shape,
                ggml_type=gt,
                offset=offset,
                raw_nbytes=inferred_nbytes,
            )

        loaded: dict[str, torch.Tensor] | None = None
        if load_tensors or tensor_names is not None:
            wanted = list(specs.keys()) if tensor_names is None else list(tensor_names)
            loaded = {}
            for tname in wanted:
                spec = specs[tname]
                f.seek(data_start + spec.offset)
                raw = _read_exact(f, spec.nbytes)
                loaded[tname] = decode_ggml_bytes_to_tensor(
                    raw, spec.pt_shape, spec.ggml_type
                )

    return GGUFParsedFile(
        version=int(version),
        alignment=alignment,
        metadata=metadata,
        tensor_specs=specs,
        data_start_offset=data_start,
        tensors=loaded,
        raw_metadata=raw_metadata,
    )


# ==============================================================================
# Stage 1: Full BF16 Weight Fusion (`merge-bf16`)
# ==============================================================================


def _detect_hf_weight_map(base_dir: Path) -> tuple[dict[str, str], bool]:
    """Return ``(weight_map, is_sharded)`` from a read-only HF safetensors directory."""
    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        payload = json.loads(idx_path.read_text(encoding="utf-8"))
        return dict(payload["weight_map"]), True
    single_path = base_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            wmap = {k: "model.safetensors" for k in sf.keys()}
        return wmap, False
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {base_dir}"
    )


def _detect_layer_prefix(weight_map: Mapping[str, str]) -> str:
    for k in weight_map:
        if k.startswith("model.language_model.layers."):
            return "model.language_model"
        if k.startswith("model.layers."):
            return "model"
    return "model.language_model"


def _link_or_copy_file(src: Path, dst: Path, *, copy_all_shards: bool) -> str:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_all_shards:
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        os.symlink(src.resolve(), dst)
        return "symlink"


def merge_bf16_checkpoint(
    base_model_dir: str | Path,
    output_dir: str | Path,
    *,
    indexer_path: str | Path | None = None,
    include_cmp: bool = False,
    include_background_summary: bool | None = None,
    copy_all_shards: bool = False,
) -> dict[str, Any]:
    """Package frozen BF16 base shards + 13-layer ``NoPE-Indexer`` companion shard cleanly.

    * Base checkpoint directory is strictly read-only and NEVER mutated.
    * All untouched 100%-frozen base shards (including the 1.8B ViT-G/14 vision tower) are
      zero-copy hardlinked/symlinked (or copied when ``copy_all_shards=True``).
    * Indexer weights are written to ``model-sparse-indexer.safetensors`` and registered in
      ``model.safetensors.index.json`` + ``config.json["sparse_indexer_config"]``.
    """
    base_dir = resolve_readonly_checkpoint_dir(base_model_dir)
    out_dir = assert_not_inside_readonly_models(output_dir)
    if out_dir == base_dir or base_dir in out_dir.parents:
        raise PermissionError(
            f"output_dir ({out_dir}) must be strictly outside base_model_dir ({base_dir})."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    include_bg = bool(include_cmp if include_background_summary is None else include_background_summary)

    base_weight_map, _ = _detect_hf_weight_map(base_dir)
    layer_prefix = _detect_layer_prefix(base_weight_map)

    shard_to_keys: dict[str, list[str]] = {}
    for k, shard_name in base_weight_map.items():
        shard_to_keys.setdefault(shard_name, []).append(k)

    new_weight_map: dict[str, str] = dict(base_weight_map)
    total_size_bytes = 0
    shard_actions: dict[str, str] = {}

    for shard_name, _keys in sorted(shard_to_keys.items()):
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        action = _link_or_copy_file(
            src_shard, dst_shard, copy_all_shards=copy_all_shards
        )
        shard_actions[shard_name] = action
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                numel = 1
                for d in sl.get_shape():
                    numel *= int(d)
                dt_str = str(sl.get_dtype())
                bpe = 4 if "32" in dt_str else (1 if "8" in dt_str else 2)
                total_size_bytes += numel * bpe

    indexer_source_resolved = resolve_indexer_source(indexer_path)
    idx_cfg_loaded, canonical_tensors, norms_folded_gguf, idx_meta, _ = (
        _load_canonical_nope_indexer_tensors(
            indexer_source_resolved, include_background_summary=include_bg
        )
    )
    idx_out_tensors: dict[str, torch.Tensor] = {}
    for k, t in sorted(canonical_tensors.items()):
        is_unit_norm = k.endswith(
            (".self_attn.indexer.q_norm.weight", ".self_attn.indexer.k_norm.weight")
        )
        if is_unit_norm:
            t_hf = (t.float() - 1.0).contiguous() if norms_folded_gguf else t.float().contiguous()
        elif indexer_source_resolved.source_kind == "gguf" and t.is_floating_point():
            t_hf = t.to(torch.bfloat16).contiguous()
        else:
            t_hf = t.contiguous()
        hf_k = f"{layer_prefix}.{k}" if k.startswith("layers.") else k
        idx_out_tensors[hf_k] = t_hf
        new_weight_map[hf_k] = INDEXER_COMPANION_SHARD_NAME
        total_size_bytes += int(t_hf.numel() * t_hf.element_size())

    global_layers = [int(x) for x in idx_cfg_loaded["global_nope_layers"]]
    h_kv = int(idx_cfg_loaded["num_indexer_kv_heads"])
    h_q_per_kv = int(idx_cfg_loaded["num_indexer_q_heads_per_kv"])
    has_bg_loaded = bool(idx_cfg_loaded["background_summary"])

    comp_path = out_dir / INDEXER_COMPANION_SHARD_NAME
    comp_meta = {
        "format": "muse_sparse_nope_indexer_companion",
        "schema_version": str(idx_meta.get("schema_version", "3.0")),
        "global_layer_indices": json.dumps(global_layers),
        "hidden_size": str(idx_cfg_loaded["hidden_size"]),
        "num_kv_heads": str(h_kv),
        "num_indexer_q_heads_per_kv": str(h_q_per_kv),
        "indexer_head_dim": str(idx_cfg_loaded["indexer_head_dim"]),
        "subblock_size": str(idx_cfg_loaded["subblock_size"]),
        "page_size": str(idx_cfg_loaded["page_size"]),
        "q_tile_size": str(idx_cfg_loaded["q_tile_size"]),
        "use_head_proj": "1" if idx_cfg_loaded["use_head_proj"] else "0",
        "use_rope": "0",
        "norm_unit_offset": "1",
        "has_cmp_weights": "1" if has_bg_loaded else "0",
        "include_background_summary": "1" if has_bg_loaded else "0",
        "summary_kv_mode": str(idx_cfg_loaded["index_cache_mode"]),
    }
    tmp_comp = comp_path.with_suffix(comp_path.suffix + ".tmp")
    save_safetensors_file(idx_out_tensors, str(tmp_comp), metadata=comp_meta)
    with open(tmp_comp, "rb") as fs:
        os.fsync(fs.fileno())
    os.replace(tmp_comp, comp_path)
    shard_actions[INDEXER_COMPANION_SHARD_NAME] = (
        f"indexer_companion({len(idx_out_tensors)} tensors)"
    )

    indexer_config_dict: dict[str, Any] = {
        "architecture": "nope_indexer_4x4_p16",
        "schema_version": str(idx_meta.get("schema_version", "3.0")),
        "global_nope_layers": global_layers,
        "hidden_size": int(idx_cfg_loaded["hidden_size"]),
        "num_indexer_kv_heads": h_kv,
        "num_indexer_q_heads_per_kv": h_q_per_kv,
        "num_indexer_q_heads": h_kv * h_q_per_kv,
        "indexer_head_dim": int(idx_cfg_loaded["indexer_head_dim"]),
        "subblock_size": int(idx_cfg_loaded["subblock_size"]),
        "page_size": int(idx_cfg_loaded["page_size"]),
        "q_tile_size": int(idx_cfg_loaded["q_tile_size"]),
        "use_head_proj": bool(idx_cfg_loaded["use_head_proj"]),
        "use_rope": False,
        "norm_unit_offset": True,
        "background_summary": has_bg_loaded,
        "index_cache_mode": str(idx_cfg_loaded["index_cache_mode"]),
        "companion_shard": INDEXER_COMPANION_SHARD_NAME,
    }
    indexer_shard_info: dict[str, Any] = {
        "file": INDEXER_COMPANION_SHARD_NAME,
        "source_kind": indexer_source_resolved.source_kind,
        "source_via": indexer_source_resolved.via,
        "num_tensors": len(idx_out_tensors),
        "size_bytes": int(comp_path.stat().st_size),
        "sha256": _compute_file_sha256(comp_path),
    }

    skip_copy = {
        "config.json",
        "model.safetensors.index.json",
        "merge_manifest.json",
    }
    for item in sorted(base_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name in skip_copy or item.suffix == ".safetensors":
            continue
        shutil.copy2(item, out_dir / item.name)

    cfg_path = base_dir / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    if indexer_config_dict is not None:
        cfg_obj["sparse_indexer_config"] = indexer_config_dict
    (out_dir / "config.json").write_text(
        json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8"
    )

    index_obj = {
        "metadata": {"total_size": int(total_size_bytes)},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "format": "muse_sparse_nope_indexer_bf16_hf",
        "layer_prefix": layer_prefix,
        "total_tensors": len(new_weight_map),
        "total_size_bytes": int(total_size_bytes),
        "indexer_shard": indexer_shard_info,
        "sparse_indexer_config": indexer_config_dict,
        "shard_actions": shard_actions,
    }
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ==============================================================================
# Stage 2: Standards-Compliant GGUF v3 Export (`export-gguf`)
# ==============================================================================

_LAYER_KEY_RE = re.compile(
    r"^(?:model\.language_model\.|model\.)?layers\.(\d+)\.(.+)$"
)

_BASE_LAYER_SUFFIX_TO_GGUF: dict[str, str] = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    # llama.cpp standard DSA/Indexer slots (`blk.{bid}.indexer.*`):
    "self_attn.indexer.attn_q_proj.weight": "indexer.attn_q_b.weight",
    "self_attn.indexer.attn_k_proj.weight": "indexer.attn_k.weight",
    "self_attn.indexer.q_norm.weight": "indexer.q_norm.weight",
    "self_attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "self_attn.indexer.head_proj.weight": "indexer.proj.weight",
}

_BACKGROUND_SUMMARY_SUFFIX_TO_GGUF: dict[str, str] = {
    "self_attn.cmp_branch.e_intra_k": "indexer.bg_summary.e_intra_k",
    "self_attn.cmp_branch.e_intra_v": "indexer.bg_summary.e_intra_v",
    "self_attn.cmp_branch.w_cmp_k1": "indexer.bg_summary.w_cmp_k1",
    "self_attn.cmp_branch.w_cmp_k2": "indexer.bg_summary.w_cmp_k2",
    "self_attn.cmp_branch.w_cmp_v1": "indexer.bg_summary.w_cmp_v1",
    "self_attn.cmp_branch.w_cmp_v2": "indexer.bg_summary.w_cmp_v2",
    "self_attn.cmp_branch.w_dma": "indexer.bg_summary.w_dma",
    "self_attn.fusion.alpha_cmp": "indexer.bg_summary.alpha_cmp",
    "self_attn.fusion.delta_lh": "indexer.bg_summary.delta_lh",
    "self_attn.fusion.w_psi": "indexer.bg_summary.w_psi",
}

_TOP_LEVEL_TO_GGUF: dict[str, str] = {
    "model.language_model.embed_tokens.weight": "token_embd.weight",
    "model.embed_tokens.weight": "token_embd.weight",
    "model.language_model.norm.weight": "output_norm.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}


def map_hf_tensor_name_to_gguf(
    hf_name: str,
    *,
    include_background_summary: bool = False,
) -> tuple[str | None, bool, bool]:
    """Map HF tensor name -> ``(gguf_name, is_indexer, is_unit_offset_norm)``.

    Returns ``gguf_name = None`` for non-language-model tensors (e.g. vision tower) or optional
    Background Summary tensors when ``include_background_summary=False``.
    """
    if hf_name in _TOP_LEVEL_TO_GGUF:
        return _TOP_LEVEL_TO_GGUF[hf_name], False, False

    m = _LAYER_KEY_RE.match(hf_name)
    if m is None:
        return None, False, False

    bid = int(m.group(1))
    suffix = m.group(2)
    gguf_suffix = _BASE_LAYER_SUFFIX_TO_GGUF.get(suffix)
    if gguf_suffix is None and include_background_summary:
        gguf_suffix = _BACKGROUND_SUMMARY_SUFFIX_TO_GGUF.get(suffix)
        if gguf_suffix is None:
            if suffix.startswith("self_attn.cmp_branch."):
                leaf = suffix[len("self_attn.cmp_branch.") :]
                gguf_suffix = f"indexer.bg_summary.{leaf}"
            elif suffix.startswith("self_attn.fusion."):
                leaf = suffix[len("self_attn.fusion.") :]
                gguf_suffix = f"indexer.bg_summary.{leaf}"
    if gguf_suffix is None:
        return None, False, False

    is_indexer = gguf_suffix.startswith("indexer.")
    is_unit_offset_norm = suffix in (
        "self_attn.indexer.q_norm.weight",
        "self_attn.indexer.k_norm.weight",
    )
    return f"blk.{bid}.{gguf_suffix}", is_indexer, is_unit_offset_norm


def _resolve_tensor_ggml_type(
    gguf_name: str,
    pt_shape: tuple[int, ...],
    *,
    is_indexer: bool,
    out_type: GGMLType,
    indexer_type: GGMLType,
) -> GGMLType:
    """Keep all 1D norm vectors in F32 and indexer projections in high-precision ``indexer_type``."""
    if len(pt_shape) <= 1 or "norm" in gguf_name:
        return GGMLType.F32
    chosen = indexer_type if is_indexer else out_type
    if chosen == GGMLType.Q8_0:
        numel = 1
        for d in pt_shape:
            numel *= int(d)
        if numel % 32 != 0:
            return GGMLType.F16
    return chosen


def _build_indexer_metadata_entries(
    arch: str,
    idx_cfg: Mapping[str, Any],
    *,
    default_top_k: int = 4096,
    indexer_type: GGMLType = GGMLType.F16,
) -> list[tuple[str, GGUFValueType, Any, GGUFValueType | None]]:
    """Build standard ``{arch}.attention.indexer.*`` GGUF metadata KV tuples."""
    layers = [
        int(x)
        for x in idx_cfg.get("global_nope_layers", list(GLOBAL_NOPE_LAYER_INDICES))
    ]
    return [
        (
            f"{arch}.attention.indexer.head_count",
            GGUFValueType.UINT32,
            int(idx_cfg.get("num_indexer_q_heads", 8)),
            None,
        ),
        (
            f"{arch}.attention.indexer.head_count_kv",
            GGUFValueType.UINT32,
            int(idx_cfg.get("num_indexer_kv_heads", 2)),
            None,
        ),
        (
            f"{arch}.attention.indexer.key_length",
            GGUFValueType.UINT32,
            int(idx_cfg.get("indexer_head_dim", 128)),
            None,
        ),
        (
            f"{arch}.attention.indexer.top_k",
            GGUFValueType.UINT32,
            int(idx_cfg.get("top_k", default_top_k)),
            None,
        ),
        (
            f"{arch}.attention.indexer.page_size",
            GGUFValueType.UINT32,
            int(idx_cfg.get("page_size", 16)),
            None,
        ),
        (
            f"{arch}.attention.indexer.subblock_size",
            GGUFValueType.UINT32,
            int(idx_cfg.get("subblock_size", 4)),
            None,
        ),
        (
            f"{arch}.attention.indexer.q_tile_size",
            GGUFValueType.UINT32,
            int(idx_cfg.get("q_tile_size", 16)),
            None,
        ),
        (
            f"{arch}.attention.indexer.use_rope",
            GGUFValueType.BOOL,
            bool(idx_cfg.get("use_rope", False)),
            None,
        ),
        (
            f"{arch}.attention.indexer.enable_cmp",
            GGUFValueType.BOOL,
            bool(idx_cfg.get("background_summary", idx_cfg.get("enable_cmp", False))),
            None,
        ),
        (
            f"{arch}.attention.indexer.summary_kv_mode",
            GGUFValueType.STRING,
            str(idx_cfg.get("index_cache_mode", idx_cfg.get("summary_kv_mode", "nvfp4"))),
            None,
        ),
        # Effective `(1 + w)` scale is folded into F32 `blk.{bid}.indexer.{q_norm,k_norm}.weight`:
        (
            f"{arch}.attention.indexer.norm_unit_offset",
            GGUFValueType.BOOL,
            False,
            None,
        ),
        (
            f"{arch}.attention.indexer.precision",
            GGUFValueType.STRING,
            indexer_type.name.lower(),
            None,
        ),
        (
            f"{arch}.attention.indexer.quantize_keep_regex",
            GGUFValueType.STRING,
            r"blk\.\d+\.indexer\.",
            None,
        ),
        (
            f"{arch}.attention.indexer.layer_indices",
            GGUFValueType.ARRAY,
            layers,
            GGUFValueType.UINT32,
        ),
    ]


def _write_indexer_metadata(
    writer: GGUFv3Writer,
    arch: str,
    idx_cfg: Mapping[str, Any],
    *,
    default_top_k: int = 4096,
    indexer_type: GGMLType = GGMLType.F16,
) -> None:
    """Write ``llama.cpp``-standard ``{arch}.attention.indexer.*`` GGUF metadata keys."""
    for key, vtype, val, elem_type in _build_indexer_metadata_entries(
        arch=arch,
        idx_cfg=idx_cfg,
        default_top_k=default_top_k,
        indexer_type=indexer_type,
    ):
        writer.add_kv(key, vtype, val, elem_type=elem_type)


def export_merged_model_to_gguf(
    merged_model_dir: str | Path,
    output_gguf_path: str | Path,
    *,
    arch: str = "muse_glimmer",
    out_type: str | GGMLType = GGMLType.BF16,
    indexer_type: str | GGMLType = GGMLType.F16,
    default_top_k: int = 4096,
    model_name: str = "Muse-Glimmer-1.5-30B-NoPE-Indexer",
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """Export a merged BF16 HF directory (base + embedded `self_attn.indexer.*`) to GGUF v3.

    Streams shard-by-shard without loading the full 30B model into host RAM simultaneously.
    Indexer weights are preserved at high precision (``F32`` norms + ``indexer_type`` projections).
    """
    src_dir = resolve_readonly_checkpoint_dir(merged_model_dir)
    out_gguf = assert_not_inside_readonly_models(output_gguf_path)

    resolved_out_type = parse_ggml_type(out_type)
    resolved_idx_type = parse_ggml_type(indexer_type)

    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    idx_cfg = cfg.get("sparse_indexer_config")

    weight_map, _ = _detect_hf_weight_map(src_dir)
    writer = GGUFv3Writer(alignment=alignment)

    # 1. General & standard LLM architecture metadata:
    writer.add_string("general.architecture", arch)
    writer.add_string("general.type", "model")
    writer.add_string("general.name", model_name)
    writer.add_uint32("general.file_type", _GENERAL_FILE_TYPE_BY_GGML[resolved_out_type])
    writer.add_uint32("general.quantization_version", 2)

    writer.add_uint32(
        f"{arch}.context_length", int(text_cfg.get("max_position_embeddings", 1048576))
    )
    writer.add_uint32(f"{arch}.embedding_length", int(text_cfg.get("hidden_size", 6656)))
    writer.add_uint32(f"{arch}.block_count", int(text_cfg.get("num_hidden_layers", 52)))
    writer.add_uint32(
        f"{arch}.feed_forward_length", int(text_cfg.get("intermediate_size", 19968))
    )
    writer.add_uint32(
        f"{arch}.attention.head_count", int(text_cfg.get("num_attention_heads", 32))
    )
    writer.add_uint32(
        f"{arch}.attention.head_count_kv", int(text_cfg.get("num_key_value_heads", 2))
    )
    writer.add_uint32(f"{arch}.attention.key_length", int(text_cfg.get("head_dim", 128)))
    writer.add_uint32(f"{arch}.attention.value_length", int(text_cfg.get("head_dim", 128)))
    writer.add_float32(
        f"{arch}.attention.layer_norm_rms_epsilon",
        float(text_cfg.get("rms_norm_eps", 1e-5)),
    )
    writer.add_uint32(
        f"{arch}.attention.sliding_window", int(text_cfg.get("sliding_window", 2048))
    )
    writer.add_float32(
        f"{arch}.final_logit_softcapping",
        float(text_cfg.get("final_logit_softcapping", 20.0)),
    )
    writer.add_float32(
        f"{arch}.output_multiplier",
        float(text_cfg.get("output_multiplier", 0.19611613513818404)),
    )
    writer.add_float32(
        f"{arch}.qk_scale_factor",
        float(text_cfg.get("qk_scale_factor", 3.87)),
    )
    rope_base = float(
        (text_cfg.get("rope_parameters") or {}).get("rope_theta", 500000.0)
    )
    writer.add_float32(f"{arch}.rope.freq_base", rope_base)
    writer.add_uint32(f"{arch}.vocab_size", int(text_cfg.get("vocab_size", 202048)))

    if isinstance(idx_cfg, Mapping):
        _write_indexer_metadata(
            writer,
            arch=arch,
            idx_cfg=idx_cfg,
            default_top_k=default_top_k,
            indexer_type=resolved_idx_type,
        )

    # 2. Discover tensor shapes from safetensor headers (zero full payload RAM!) and register streaming loaders:
    by_shard: dict[str, list[str]] = {}
    for hf_k, shard_name in sorted(weight_map.items()):
        by_shard.setdefault(shard_name, []).append(hf_k)

    indexer_tensors_written: list[str] = []
    skipped_tensors: list[str] = []

    include_bg = bool(
        isinstance(idx_cfg, Mapping) and idx_cfg.get("background_summary", False)
    )
    for shard_name, keys in sorted(by_shard.items()):
        shard_path = src_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for hf_k in keys:
                gguf_name, is_indexer, is_unit_offset_norm = map_hf_tensor_name_to_gguf(
                    hf_k, include_background_summary=include_bg
                )
                if gguf_name is None:
                    skipped_tensors.append(hf_k)
                    continue
                pt_shape = tuple(int(d) for d in sf.get_slice(hf_k).get_shape())
                gt = _resolve_tensor_ggml_type(
                    gguf_name,
                    pt_shape,
                    is_indexer=is_indexer,
                    out_type=resolved_out_type,
                    indexer_type=resolved_idx_type,
                )

                def _make_loader(
                    sp: Path = shard_path,
                    key: str = hf_k,
                    fold_one: bool = is_unit_offset_norm,
                ) -> Callable[[], torch.Tensor]:
                    def _load() -> torch.Tensor:
                        with safe_open(str(sp), framework="pt", device="cpu") as s_in:
                            t = s_in.get_tensor(key)
                        if fold_one:
                            return (1.0 + t.float()).contiguous()
                        return t

                    return _load

                writer.add_tensor(gguf_name, pt_shape, gt, _make_loader())
                if is_indexer:
                    indexer_tensors_written.append(gguf_name)

    stats = writer.write(out_gguf)
    stats.update(
        {
            "arch": arch,
            "out_type": resolved_out_type.name.lower(),
            "indexer_type": resolved_idx_type.name.lower(),
            "num_indexer_tensors": len(indexer_tensors_written),
            "num_skipped_non_lm_tensors": len(skipped_tensors),
            "llama_quantize_recommended_flags": (
                f"--leave-output-tensor --tensor-type 'blk\\.\\d+\\.indexer\\.={resolved_idx_type.name.lower()}'"
            ),
        }
    )
    return stats


# ==============================================================================
# Universal 4-Format `NoPE-Indexer` Source Resolver & Canonical Loader
# ==============================================================================

_GGUF_INDEXER_KEY_RE = re.compile(r"^blk\.(\d+)\.(indexer\..+)$")

_GGUF_CORE_INDEXER_SUFFIX_TO_HF: dict[str, str] = {
    "indexer.attn_q_b.weight": "self_attn.indexer.attn_q_proj.weight",
    "indexer.attn_k.weight": "self_attn.indexer.attn_k_proj.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_norm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "indexer.proj.weight": "self_attn.indexer.head_proj.weight",
}

_GGUF_BG_SUMMARY_SUFFIX_TO_HF: dict[str, str] = {
    v: k for k, v in _BACKGROUND_SUMMARY_SUFFIX_TO_GGUF.items()
}

_HF_URL_SPEC_RE = re.compile(
    r"^https?://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"(?:/(?:(?:blob|resolve)/([^/]+)/(.+?)|tree/([^/]+)(?:/(.+?))?))?/?$"
)
_HF_URI_SPEC_RE = re.compile(
    r"^hf://([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:@([^/:]+))?(?:/(.+?))?/?$"
)
_HF_REPO_ID_SPEC_RE = re.compile(
    r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:@([^:]+))?(?::(.+))?$"
)

_HF_DEFAULT_SAFETENSORS_CANDIDATES: tuple[str, ...] = (
    "nope_indexer_bf16.safetensors",
    "nope_indexer_fp8.safetensors",
    "weights/nope_indexer_bf16.safetensors",
    "weights/nope_indexer_fp8.safetensors",
    INDEXER_COMPANION_SHARD_NAME,
)
_HF_DEFAULT_ALL_CANDIDATES: tuple[str, ...] = (
    *_HF_DEFAULT_SAFETENSORS_CANDIDATES,
    "nope_indexer_f16.gguf",
    "nope_indexer_q8_0.gguf",
)


@dataclass(frozen=True)
class ResolvedIndexerSource:
    """Resolved ``NoPE-Indexer`` weight source (`.safetensors` or standalone `.gguf`)."""

    source_kind: str  # "safetensors" | "gguf"
    resolved_path: Path
    origin_spec: str
    via: str  # "file" | "directory" | "hf_hub"


def map_gguf_indexer_tensor_name_to_hf(
    gguf_name: str,
    *,
    include_background_summary: bool = True,
) -> tuple[str | None, bool]:
    """Reverse-map ``blk.{bid}.indexer.*`` -> ``(layers.{bid}.self_attn.*, is_unit_offset_norm)``."""
    m = _GGUF_INDEXER_KEY_RE.match(gguf_name)
    if m is None:
        return None, False
    bid = int(m.group(1))
    suffix = m.group(2)
    hf_suffix = _GGUF_CORE_INDEXER_SUFFIX_TO_HF.get(suffix)
    if hf_suffix is None and include_background_summary:
        hf_suffix = _GGUF_BG_SUMMARY_SUFFIX_TO_HF.get(suffix)
        if hf_suffix is None and suffix.startswith("indexer.bg_summary."):
            leaf = suffix[len("indexer.bg_summary.") :]
            if leaf in ("alpha_cmp", "delta_lh", "w_psi"):
                hf_suffix = f"self_attn.fusion.{leaf}"
            else:
                hf_suffix = f"self_attn.cmp_branch.{leaf}"
    if hf_suffix is None:
        return None, False
    is_norm = suffix in ("indexer.q_norm.weight", "indexer.k_norm.weight")
    return f"layers.{bid}.{hf_suffix}", is_norm


def _is_gguf_file(path: Path) -> bool:
    if path.suffix.lower() == ".gguf":
        return True
    try:
        with open(path, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def _validate_standalone_indexer_gguf(path: Path) -> GGUFParsedFile:
    """Verify ``path`` is a standalone ``NoPE-Indexer`` companion GGUF (rejecting full 30B backbones)."""
    parsed = read_gguf_v3(path, load_tensors=False)
    if not parsed.tensor_specs:
        raise ValueError(f"Standalone NoPE-Indexer GGUF contains 0 tensors: {path}")
    non_indexer = [
        k for k in parsed.tensor_specs if not _EXISTING_INDEXER_TENSOR_RE.match(k)
    ]
    if non_indexer:
        sample = ", ".join(sorted(non_indexer)[:4])
        raise ValueError(
            f"GGUF file {path} contains non-indexer backbone tensors ({sample}); "
            "expected a standalone NoPE-Indexer companion .gguf (e.g. nope_indexer_f16.gguf), "
            ".safetensors, local HF directory, or HuggingFace repo_id."
        )
    return parsed


def _safetensors_has_indexer_keys(path: Path) -> bool:
    try:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            return any(".indexer." in k for k in sf.keys())
    except Exception:  # noqa: BLE001
        return False


def _parse_hf_hub_spec(raw_spec: str) -> tuple[str, str | None, str | None] | None:
    """Parse HF Hub ``repo_id`` / ``hf://`` / ``https://huggingface.co/...`` into ``(repo_id, revision, filename)``."""
    s = raw_spec.strip()
    if not s or s.startswith(("/", "./", "../", "~")):
        return None

    m_url = _HF_URL_SPEC_RE.match(s)
    if m_url is not None:
        repo_id = m_url.group(1)
        if repo_id.lower().endswith(".git"):
            repo_id = repo_id[:-4]
        rev = m_url.group(2) or m_url.group(4)
        fname = m_url.group(3) or m_url.group(5)
        if fname is not None:
            fname = fname.strip("/") or None
        return repo_id, rev, fname

    m_uri = _HF_URI_SPEC_RE.match(s)
    if m_uri is not None:
        repo_id = m_uri.group(1)
        rev = m_uri.group(2)
        fname = m_uri.group(3)
        if fname is not None:
            fname = fname.strip("/") or None
        return repo_id, rev, fname

    m_repo = _HF_REPO_ID_SPEC_RE.match(s)
    if m_repo is not None:
        ns, repo, rev, fname = m_repo.groups()
        if ns in (".", "..") or repo in (".", ".."):
            return None
        # Do not treat a missing 2-segment relative local path like `weights/missing.safetensors` as an HF repo:
        if repo.lower().endswith((".safetensors", ".gguf", ".pt", ".bin", ".json")):
            return None
        if fname is not None:
            fname = fname.strip("/") or None
        return f"{ns}/{repo}", rev, fname

    return None


def _is_hf_entry_not_found_error(exc: BaseException) -> bool:
    cls_name = exc.__class__.__name__
    if cls_name in (
        "EntryNotFoundError",
        "RemoteEntryNotFoundError",
        "LocalEntryNotFoundError",
        "FileNotFoundError",
    ):
        return True
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if status_code == 404 and cls_name not in ("RepositoryNotFoundError", "RevisionNotFoundError"):
        return True
    msg = str(exc)
    if ("Entry Not Found" in msg or "404" in msg) and cls_name not in (
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
    ):
        return True
    return False


def _validate_local_indexer_file(
    file_path: Path,
    *,
    origin_spec: str,
    via: str,
    require_safetensors: bool = False,
) -> ResolvedIndexerSource:
    if _is_gguf_file(file_path):
        if require_safetensors:
            raise ValueError(
                f"Expected a .safetensors NoPE-Indexer checkpoint, but got GGUF file: {file_path}"
            )
        _validate_standalone_indexer_gguf(file_path)
        return ResolvedIndexerSource(
            source_kind="gguf",
            resolved_path=file_path,
            origin_spec=origin_spec,
            via=via,
        )
    if not _safetensors_has_indexer_keys(file_path):
        raise ValueError(
            f"Safetensors file {file_path} does not contain any NoPE-Indexer '*.indexer.*' tensors."
        )
    return ResolvedIndexerSource(
        source_kind="safetensors",
        resolved_path=file_path,
        origin_spec=origin_spec,
        via=via,
    )


def resolve_indexer_source(
    indexer_path: str | Path | ResolvedIndexerSource | None,
    *,
    require_safetensors: bool = False,
) -> ResolvedIndexerSource:
    """Resolve an explicit ``--indexer-path`` across local `.safetensors`, `.gguf`, dir, or HF `repo_id`."""
    if isinstance(indexer_path, ResolvedIndexerSource):
        if require_safetensors and indexer_path.source_kind != "safetensors":
            raise ValueError(
                f"Expected .safetensors indexer source, got {indexer_path.source_kind}: {indexer_path.resolved_path}"
            )
        return indexer_path

    if indexer_path is None or not str(indexer_path).strip():
        raise ValueError(
            "indexer_path is required (pass a local .safetensors, standalone .gguf, "
            "local HuggingFace directory, or HuggingFace repo_id)."
        )

    raw = str(indexer_path).strip()
    candidate_local = Path(raw).expanduser()

    # 1 & 2. Existing local `.safetensors` or standalone `.gguf` file:
    if candidate_local.is_file():
        return _validate_local_indexer_file(
            candidate_local,
            origin_spec=raw,
            via="file",
            require_safetensors=require_safetensors,
        )

    # 3. Existing local directory (e.g. cloned or `hf download --local-dir` HuggingFace folder):
    if candidate_local.is_dir():
        priority_st = (
            candidate_local / "nope_indexer_bf16.safetensors",
            candidate_local / "nope_indexer_fp8.safetensors",
            candidate_local / INDEXER_COMPANION_SHARD_NAME,
            candidate_local / "weights" / "nope_indexer_bf16.safetensors",
            candidate_local / "weights" / "nope_indexer_fp8.safetensors",
        )
        for st_cand in priority_st:
            if st_cand.is_file() and _safetensors_has_indexer_keys(st_cand):
                return ResolvedIndexerSource(
                    source_kind="safetensors",
                    resolved_path=st_cand,
                    origin_spec=raw,
                    via="directory",
                )

        all_st = sorted(p for p in candidate_local.glob("*.safetensors") if p.is_file())
        idx_named_st = [p for p in all_st if "indexer" in p.name.lower()]
        for st_pool in (
            ([all_st[0]] if len(all_st) == 1 else []),
            ([idx_named_st[0]] if len(idx_named_st) == 1 else idx_named_st),
        ):
            for st_cand in st_pool:
                if _safetensors_has_indexer_keys(st_cand):
                    return ResolvedIndexerSource(
                        source_kind="safetensors",
                        resolved_path=st_cand,
                        origin_spec=raw,
                        via="directory",
                    )

        if not require_safetensors:
            for gguf_rel in (
                candidate_local / "nope_indexer_f16.gguf",
                candidate_local / "nope_indexer_q8_0.gguf",
            ):
                if gguf_rel.is_file():
                    _validate_standalone_indexer_gguf(gguf_rel)
                    return ResolvedIndexerSource(
                        source_kind="gguf",
                        resolved_path=gguf_rel,
                        origin_spec=raw,
                        via="directory",
                    )

            all_ggufs = sorted(p for p in candidate_local.glob("*.gguf") if p.is_file())
            nope_ggufs = [p for p in all_ggufs if "nope_indexer" in p.name.lower()]
            idx_ggufs = [p for p in all_ggufs if "indexer" in p.name.lower()]
            gguf_candidates = (
                nope_ggufs
                if len(nope_ggufs) == 1
                else (
                    idx_ggufs
                    if len(idx_ggufs) == 1
                    else (all_ggufs if len(all_ggufs) == 1 else [])
                )
            )
            for g_cand in gguf_candidates:
                _validate_standalone_indexer_gguf(g_cand)
                return ResolvedIndexerSource(
                    source_kind="gguf",
                    resolved_path=g_cand,
                    origin_spec=raw,
                    via="directory",
                )

        raise FileNotFoundError(
            f"No NoPE-Indexer .safetensors"
            f"{'' if require_safetensors else ' or standalone .gguf'} found in directory: {candidate_local}"
        )

    # 4. HuggingFace Hub `repo_id` / `hf://` / `https://huggingface.co/...` auto-download:
    hf_spec = _parse_hf_hub_spec(raw)
    if hf_spec is None:
        raise FileNotFoundError(
            f"NoPE-Indexer path not found locally and does not match a HuggingFace repo_id: {raw!r}"
        )

    repo_id, revision, explicit_filename = hf_spec
    if (
        require_safetensors
        and explicit_filename is not None
        and explicit_filename.lower().endswith(".gguf")
    ):
        raise ValueError(
            f"Expected a .safetensors file from HuggingFace repo {repo_id!r}, "
            f"but explicit GGUF filename was requested: {explicit_filename!r}"
        )

    from huggingface_hub import hf_hub_download

    candidates: Sequence[str] = (
        (explicit_filename,)
        if explicit_filename is not None
        else (
            _HF_DEFAULT_SAFETENSORS_CANDIDATES
            if require_safetensors
            else _HF_DEFAULT_ALL_CANDIDATES
        )
    )
    last_err: BaseException | None = None
    dl_kwargs: dict[str, Any] = {"revision": revision} if revision is not None else {}
    for cand_file in candidates:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=cand_file,
                **dl_kwargs,
            )
            return _validate_local_indexer_file(
                Path(downloaded),
                origin_spec=raw,
                via="hf_hub",
                require_safetensors=require_safetensors,
            )
        except BaseException as exc:  # noqa: BLE001
            if explicit_filename is None and _is_hf_entry_not_found_error(exc):
                last_err = exc
                continue
            raise

    raise FileNotFoundError(
        f"Could not locate NoPE-Indexer weights in HuggingFace repo {repo_id!r} "
        f"(tried {list(candidates)}): {last_err}"
    ) from last_err


def _strip_hf_model_prefix(hf_key: str) -> str:
    if hf_key.startswith("model.language_model."):
        return hf_key[len("model.language_model.") :]
    if hf_key.startswith("model."):
        return hf_key[len("model.") :]
    return hf_key


def _load_canonical_nope_indexer_tensors(
    indexer_path: str | Path | ResolvedIndexerSource | None,
    *,
    include_background_summary: bool = False,
) -> tuple[
    dict[str, Any],
    dict[str, torch.Tensor],
    bool,
    dict[str, str],
    ResolvedIndexerSource,
]:
    """Load any of the 4 ``--indexer-path`` forms into canonical ``layers.{bid}.self_attn.*`` tensors.

    Returns ``(idx_cfg, canonical_tensors, norms_are_folded_gguf, raw_meta_str_dict, resolved_src)``.
    """
    resolved = resolve_indexer_source(indexer_path)
    canonical_tensors: dict[str, torch.Tensor] = {}
    raw_meta: dict[str, str] = {}
    has_bg_tensors = False
    norms_are_folded_gguf = False

    if resolved.source_kind == "safetensors":
        with safe_open(str(resolved.resolved_path), framework="pt", device="cpu") as sf:
            if sf.metadata() is not None:
                raw_meta = dict(sf.metadata())
            all_keys = list(sf.keys())
            key_set = set(all_keys)
            for k in all_keys:
                if k.endswith(".weight_scale"):
                    continue
                canon_k = _strip_hf_model_prefix(k)
                is_bg_key = ".cmp_branch." in canon_k or ".fusion." in canon_k
                if is_bg_key and not include_background_summary:
                    continue
                if ".indexer." in canon_k or (include_background_summary and is_bg_key):
                    t = sf.get_tensor(k)
                    scale_k = f"{k}_scale"
                    if t.dtype == torch.float8_e4m3fn and scale_k in key_set:
                        t = dequantize_fp8_e4m3_per_vector(
                            t, sf.get_tensor(scale_k), out_dtype=torch.bfloat16
                        )
                    canonical_tensors[canon_k] = t.contiguous()
                    if is_bg_key:
                        has_bg_tensors = True

        norms_are_folded_gguf = raw_meta.get("norm_unit_offset", "1") == "0"
    else:
        parsed = read_gguf_v3(resolved.resolved_path, load_tensors=True)
        assert parsed.tensors is not None
        src_arch = str(parsed.metadata.get("general.architecture", "muse_glimmer")).strip() or "muse_glimmer"
        # Detect architecture prefix of `*.attention.indexer.*` in case general.architecture differs:
        idx_arch = src_arch
        for mk in parsed.metadata:
            if ".attention.indexer." in mk:
                idx_arch = mk.split(".attention.indexer.", 1)[0]
                break

        src_norm_unit_offset = bool(
            parsed.metadata.get(f"{idx_arch}.attention.indexer.norm_unit_offset", False)
        )
        norms_are_folded_gguf = not src_norm_unit_offset

        for gguf_k, t in sorted(parsed.tensors.items()):
            hf_k, _is_norm = map_gguf_indexer_tensor_name_to_hf(
                gguf_k, include_background_summary=include_background_summary
            )
            if hf_k is None:
                continue
            is_bg_key = ".cmp_branch." in hf_k or ".fusion." in hf_k
            if is_bg_key and not include_background_summary:
                continue
            canonical_tensors[hf_k] = t.contiguous()
            if is_bg_key:
                has_bg_tensors = True

        h_kv_gguf = int(
            parsed.metadata.get(f"{idx_arch}.attention.indexer.head_count_kv", 2)
        )
        h_q_total_gguf = int(
            parsed.metadata.get(f"{idx_arch}.attention.indexer.head_count", 4)
        )
        h_q_per_kv_gguf = max(1, h_q_total_gguf // max(1, h_kv_gguf))
        raw_layers = parsed.metadata.get(f"{idx_arch}.attention.indexer.layer_indices")
        raw_meta = {
            "schema_version": "3.0",
            "num_kv_heads": str(h_kv_gguf),
            "num_indexer_q_heads_per_kv": str(h_q_per_kv_gguf),
            "indexer_head_dim": str(
                int(parsed.metadata.get(f"{idx_arch}.attention.indexer.key_length", 128))
            ),
            "page_size": str(
                int(parsed.metadata.get(f"{idx_arch}.attention.indexer.page_size", 16))
            ),
            "subblock_size": str(
                int(parsed.metadata.get(f"{idx_arch}.attention.indexer.subblock_size", 4))
            ),
            "q_tile_size": str(
                int(parsed.metadata.get(f"{idx_arch}.attention.indexer.q_tile_size", 16))
            ),
            "summary_kv_mode": str(
                parsed.metadata.get(
                    f"{idx_arch}.attention.indexer.summary_kv_mode", "nvfp4"
                )
            ),
        }
        if raw_layers is not None:
            raw_meta["global_layer_indices"] = json.dumps([int(x) for x in raw_layers])

    # Infer geometry cleanly from loaded tensor shapes whenever metadata keys are absent:
    detected_layers = sorted(
        {
            int(m.group(1))
            for k in canonical_tensors
            if (m := _LAYER_KEY_RE.match(k)) is not None
        }
    )
    first_layer = detected_layers[0] if detected_layers else 3
    q_norm_t = canonical_tensors.get(
        f"layers.{first_layer}.self_attn.indexer.q_norm.weight"
    )
    attn_k_t = canonical_tensors.get(
        f"layers.{first_layer}.self_attn.indexer.attn_k_proj.weight"
    )
    attn_q_t = canonical_tensors.get(
        f"layers.{first_layer}.self_attn.indexer.attn_q_proj.weight"
    )
    inferred_head_dim = int(q_norm_t.shape[0]) if q_norm_t is not None else 128
    inferred_hidden = int(attn_k_t.shape[1]) if attn_k_t is not None else 6656
    inferred_h_kv = (
        max(1, int(attn_k_t.shape[0]) // max(1, inferred_head_dim))
        if attn_k_t is not None
        else 2
    )
    inferred_h_q_total = (
        max(1, int(attn_q_t.shape[0]) // max(1, inferred_head_dim))
        if attn_q_t is not None
        else (inferred_h_kv * 2)
    )
    inferred_h_q_per_kv = max(1, inferred_h_q_total // max(1, inferred_h_kv))
    has_head_proj = any(
        k.endswith(".self_attn.indexer.head_proj.weight") for k in canonical_tensors
    )

    h_kv = int(raw_meta.get("num_kv_heads", inferred_h_kv))
    h_q_per_kv = int(raw_meta.get("num_indexer_q_heads_per_kv", inferred_h_q_per_kv))
    global_layers = (
        [int(x) for x in json.loads(raw_meta["global_layer_indices"])]
        if "global_layer_indices" in raw_meta
        else (detected_layers if detected_layers else list(GLOBAL_NOPE_LAYER_INDICES))
    )

    idx_cfg: dict[str, Any] = {
        "hidden_size": int(raw_meta.get("hidden_size", inferred_hidden)),
        "num_indexer_kv_heads": h_kv,
        "num_indexer_q_heads_per_kv": h_q_per_kv,
        "num_indexer_q_heads": h_kv * h_q_per_kv,
        "indexer_head_dim": int(raw_meta.get("indexer_head_dim", inferred_head_dim)),
        "page_size": int(raw_meta.get("page_size", 16)),
        "subblock_size": int(raw_meta.get("subblock_size", 4)),
        "q_tile_size": int(raw_meta.get("q_tile_size", 16)),
        "use_head_proj": (
            raw_meta["use_head_proj"] == "1"
            if "use_head_proj" in raw_meta
            else has_head_proj
        ),
        "use_rope": False,
        "background_summary": bool(include_background_summary and has_bg_tensors),
        "index_cache_mode": str(raw_meta.get("summary_kv_mode", "nvfp4")),
        "global_nope_layers": global_layers,
    }
    return idx_cfg, canonical_tensors, norms_are_folded_gguf, raw_meta, resolved


def _load_nope_indexer_safetensors_for_gguf(
    indexer_path: str | Path | ResolvedIndexerSource | None,
    *,
    resolved_idx_type: GGMLType,
    include_background_summary: bool = False,
) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], GGMLType, torch.Tensor]]]:
    """Load any supported ``--indexer-path`` source into GGUF-ready tensors & config."""
    idx_cfg, canonical_tensors, norms_are_folded_gguf, _raw_meta, _resolved = (
        _load_canonical_nope_indexer_tensors(
            indexer_path,
            include_background_summary=include_background_summary,
        )
    )

    prepared: list[tuple[str, tuple[int, ...], GGMLType, torch.Tensor]] = []
    for hf_k, t in sorted(canonical_tensors.items()):
        gguf_name, is_indexer, is_unit_offset_norm = map_hf_tensor_name_to_gguf(
            hf_k, include_background_summary=include_background_summary
        )
        if gguf_name is None or not is_indexer:
            continue
        if is_unit_offset_norm:
            # Avoid double `+ 1.0` when loading from a standalone `.gguf` (`norm_unit_offset=False`)!
            t_final = (
                t.float().contiguous()
                if norms_are_folded_gguf
                else (1.0 + t.float()).contiguous()
            )
        else:
            t_final = t.contiguous()
        pt_shape = tuple(int(d) for d in t_final.shape)
        gt = _resolve_tensor_ggml_type(
            gguf_name,
            pt_shape,
            is_indexer=True,
            out_type=resolved_idx_type,
            indexer_type=resolved_idx_type,
        )
        prepared.append((gguf_name, pt_shape, gt, t_final))

    prepared.sort(key=lambda item: item[0])
    return idx_cfg, prepared


def export_standalone_indexer_gguf(
    indexer_path: str | Path,
    output_gguf_path: str | Path,
    *,
    arch: str = "muse_glimmer",
    indexer_type: str | GGMLType = GGMLType.F16,
    default_top_k: int = 4096,
    include_background_summary: bool = False,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """Export a compact standalone ``NoPE-Indexer`` companion GGUF v3 file."""
    out_gguf = assert_not_inside_readonly_models(output_gguf_path)
    resolved_idx_type = parse_ggml_type(indexer_type)
    idx_cfg, prepared_tensors = _load_nope_indexer_safetensors_for_gguf(
        indexer_path,
        resolved_idx_type=resolved_idx_type,
        include_background_summary=include_background_summary,
    )

    writer = GGUFv3Writer(alignment=alignment)
    writer.add_string("general.architecture", arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "sparse_indexer")
    writer.add_string("general.name", "Muse-Glimmer-1.5-30B-NoPE-Indexer")
    writer.add_uint32("general.file_type", _GENERAL_FILE_TYPE_BY_GGML[resolved_idx_type])
    _write_indexer_metadata(
        writer,
        arch=arch,
        idx_cfg=idx_cfg,
        default_top_k=default_top_k,
        indexer_type=resolved_idx_type,
    )

    for gguf_name, pt_shape, gt, t_final in prepared_tensors:
        writer.add_tensor(gguf_name, pt_shape, gt, lambda x=t_final: x)

    stats = writer.write(out_gguf)
    stats.update(
        {
            "arch": arch,
            "indexer_type": resolved_idx_type.name.lower(),
            "include_background_summary": bool(include_background_summary),
        }
    )
    return stats


# ==============================================================================
# Stage 3: Zero-Dequant One-Click Community Quantized GGUF Fusion (`inject-gguf`)
# ==============================================================================

_SPLIT_GGUF_FILENAME_RE = re.compile(r"^(.*)-(\d+)-of-(\d+)(\.gguf)$", re.IGNORECASE)
_SPLIT_METADATA_KEYS: frozenset[str] = frozenset(
    {"split.no", "split.count", "split.tensors.count"}
)
_EXISTING_INDEXER_TENSOR_RE = re.compile(r"^blk\.\d+\.indexer\..+$")
_EXISTING_INDEXER_META_RE = re.compile(r"^[^.]+\.attention\.indexer\..+$")


def resolve_gguf_input_shards(
    input_gguf_path: str | Path | Sequence[str | Path],
) -> list[Path]:
    """Resolve a single `.gguf`, a split `*-00001-of-0000N.gguf` shard, glob, or shard list."""
    if isinstance(input_gguf_path, (str, Path)):
        raw_s = str(input_gguf_path).strip()
        if not raw_s:
            raise ValueError("input_gguf_path must not be empty.")
        if any(ch in raw_s for ch in ("*", "?", "[")):
            matched = sorted(Path(x) for x in glob.glob(raw_s))
            if not matched:
                raise FileNotFoundError(
                    f"No GGUF files matched glob pattern: {raw_s!r}"
                )
            shards = matched
        else:
            p = Path(raw_s)
            m = _SPLIT_GGUF_FILENAME_RE.match(p.name)
            if m is not None:
                prefix, idx_str, count_str, ext = m.groups()
                idx = int(idx_str)
                total = int(count_str)
                width = len(idx_str)
                if idx < 1 or total < 1 or idx > total:
                    raise ValueError(
                        f"Invalid split GGUF shard numbering in filename: {p.name!r}"
                    )
                if total > 1:
                    shards = [
                        p.parent / f"{prefix}-{i:0{width}d}-of-{count_str}{ext}"
                        for i in range(1, total + 1)
                    ]
                else:
                    shards = [p]
            else:
                shards = [p]
    else:
        shards = [Path(x) for x in input_gguf_path]
        if not shards:
            raise ValueError("input_gguf_path sequence must not be empty.")

    for sp in shards:
        if not sp.is_file():
            raise FileNotFoundError(f"Input GGUF shard not found: {sp}")
    return shards


class _HashingBinaryWriter:
    """Single-pass buffered file writer computing SHA-256 on the fly with O(1) offset tracking."""

    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        self._hasher = hashlib.sha256()
        self._pos = 0

    def write(self, data: bytes | memoryview) -> int:
        self._hasher.update(data)
        written = self._f.write(data)
        self._pos += len(data)
        return written

    def tell(self) -> int:
        return self._pos

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


@dataclass(frozen=True)
class _StreamTensorPlan:
    spec: GGUFTensorSpec
    copy_nbytes: int
    src_shard_path: Path | None = None
    src_abs_offset: int = 0
    encoded_payload_fn: Callable[[], bytes] | None = None


def inject_indexer_into_quantized_gguf(
    input_gguf_path: str | Path | Sequence[str | Path],
    output_gguf_path: str | Path,
    *,
    indexer_path: str | Path | None = None,
    arch: str = "auto",
    indexer_type: str | GGMLType = GGMLType.F16,
    default_top_k: int = 4096,
    include_background_summary: bool = False,
    overwrite_indexer: bool = True,
    model_name: str | None = None,
    alignment: int | None = None,
    chunk_bytes: int = STREAM_COPY_CHUNK_BYTES,
) -> dict[str, Any]:
    """Stream-fuse ``NoPE-Indexer`` directly into ANY community quantized GGUF v3 file(s).

    * **Zero BF16 dependency & zero dequantization/re-quantization**: streams every frozen base
      quantized tensor (`IQ3_S`, `GSQ-RCO-IQ3_S`, Unsloth `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`,
      `Q6_K`, `MXFP4`, or custom fork `ggml_type` IDs) byte-for-bit identically in ``8 MiB`` chunks.
    * **Lossless raw metadata preservation**: copies every untouched metadata KV entry with its
      exact original ``GGUFValueType`` and serialized value bytes (including typed/nested ``ARRAY``s).
    * **Single-file & multi-shard split GGUF support**: automatically discovers ``1..N`` shards for
      ``*-00001-of-0000N.gguf`` inputs and strips obsolete ``split.*`` keys on unified output.
    """
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")

    shard_paths = resolve_gguf_input_shards(input_gguf_path)
    out_gguf = assert_not_inside_readonly_models(output_gguf_path)
    out_resolved = out_gguf.resolve(strict=False)
    for sp in shard_paths:
        sp_resolved = sp.resolve(strict=True)
        if out_resolved == sp_resolved or (
            out_gguf.exists() and os.path.samefile(out_gguf, sp)
        ):
            raise ValueError(
                f"Refusing to overwrite input GGUF shard in place ({sp}); "
                f"specify a distinct output_gguf_path."
            )

    resolved_indexer_src = resolve_indexer_source(indexer_path)
    resolved_idx_type = parse_ggml_type(indexer_type)

    # 1. Header-only parse across all input shards (zero base tensor bytes loaded into RAM):
    parsed_shards: list[tuple[Path, GGUFParsedFile]] = [
        (sp, read_gguf_v3(sp, load_tensors=False)) for sp in shard_paths
    ]
    first_parsed = parsed_shards[0][1]
    out_alignment = (
        int(first_parsed.alignment) if alignment is None else int(alignment)
    )
    if out_alignment <= 0 or (out_alignment & (out_alignment - 1)) != 0:
        raise ValueError(
            f"GGUF alignment must be a positive power of 2, got {out_alignment}"
        )

    merged_raw_meta: list[GGUFRawMetadataEntry] = []
    seen_meta_keys: set[str] = set()
    replaced_meta_count = 0
    stripped_split_meta_count = 0

    for _sp, parsed in parsed_shards:
        assert parsed.raw_metadata is not None
        for key, raw_entry in parsed.raw_metadata.items():
            if key in _SPLIT_METADATA_KEYS:
                stripped_split_meta_count += 1
                continue
            if _EXISTING_INDEXER_META_RE.match(key):
                if not overwrite_indexer:
                    raise ValueError(
                        f"Input GGUF already contains indexer metadata key {key!r} "
                        f"and overwrite_indexer=False."
                    )
                replaced_meta_count += 1
                continue
            if key in seen_meta_keys:
                continue
            seen_meta_keys.add(key)
            merged_raw_meta.append(raw_entry)

    meta_value_by_key = {entry.key: entry.value for entry in merged_raw_meta}
    arch_clean = "" if arch is None else str(arch).strip()
    if not arch_clean or arch_clean.lower() == "auto":
        detected_arch = meta_value_by_key.get("general.architecture")
        resolved_arch = (
            str(detected_arch).strip()
            if detected_arch is not None and str(detected_arch).strip()
            else "muse_glimmer"
        )
    else:
        resolved_arch = arch_clean

    # Serialize preserved base metadata KV blobs (applying optional model_name / alignment overrides):
    final_kv_blobs: list[bytes] = []
    final_kv_keys: set[str] = set()
    want_name_override = model_name is not None and bool(str(model_name).strip())
    wrote_name = False
    wrote_alignment = False

    for entry in merged_raw_meta:
        if entry.key == "general.name" and want_name_override:
            final_kv_blobs.append(
                _pack_gguf_kv("general.name", GGUFValueType.STRING, str(model_name))
            )
            final_kv_keys.add("general.name")
            wrote_name = True
        elif entry.key == "general.alignment":
            if alignment is not None and int(entry.value) != out_alignment:
                final_kv_blobs.append(
                    _pack_gguf_kv(
                        "general.alignment", GGUFValueType.UINT32, out_alignment
                    )
                )
            else:
                final_kv_blobs.append(entry.to_gguf_kv_bytes())
            final_kv_keys.add("general.alignment")
            wrote_alignment = True
        else:
            final_kv_blobs.append(entry.to_gguf_kv_bytes())
            final_kv_keys.add(entry.key)

    if "general.architecture" not in final_kv_keys:
        final_kv_blobs.insert(
            0,
            _pack_gguf_kv(
                "general.architecture", GGUFValueType.STRING, resolved_arch
            ),
        )
        final_kv_keys.add("general.architecture")
    if want_name_override and not wrote_name:
        final_kv_blobs.append(
            _pack_gguf_kv("general.name", GGUFValueType.STRING, str(model_name))
        )
        final_kv_keys.add("general.name")
    if (
        not wrote_alignment
        and (alignment is not None or out_alignment != GGUF_DEFAULT_ALIGNMENT)
    ):
        final_kv_blobs.append(
            _pack_gguf_kv("general.alignment", GGUFValueType.UINT32, out_alignment)
        )
        final_kv_keys.add("general.alignment")

    # 2. Load compact 13-layer NoPE-Indexer tensors & append `{resolved_arch}.attention.indexer.*` metadata:
    idx_cfg, prepared_idx_tensors = _load_nope_indexer_safetensors_for_gguf(
        resolved_indexer_src,
        resolved_idx_type=resolved_idx_type,
        include_background_summary=include_background_summary,
    )
    for key, vtype, val, elem_type in _build_indexer_metadata_entries(
        arch=resolved_arch,
        idx_cfg=idx_cfg,
        default_top_k=default_top_k,
        indexer_type=resolved_idx_type,
    ):
        if key in final_kv_keys:
            raise ValueError(f"Unexpected duplicate metadata key during injection: {key!r}")
        final_kv_keys.add(key)
        final_kv_blobs.append(_pack_gguf_kv(key, vtype, val, elem_type=elem_type))

    # 3. Build base streaming tensor plan + fresh NoPE-Indexer tensor plan:
    raw_plans: list[_StreamTensorPlan] = []
    seen_tensor_names: set[str] = set()
    replaced_tensor_count = 0
    backbone_type_counts: dict[str, int] = {}

    for sp, parsed in parsed_shards:
        for tname, spec in parsed.tensor_specs.items():
            if _EXISTING_INDEXER_TENSOR_RE.match(tname):
                if not overwrite_indexer:
                    raise ValueError(
                        f"Input GGUF already contains indexer tensor {tname!r} "
                        f"and overwrite_indexer=False."
                    )
                replaced_tensor_count += 1
                continue
            if tname in seen_tensor_names:
                raise ValueError(
                    f"Duplicate non-indexer base tensor {tname!r} across input GGUF shards."
                )
            seen_tensor_names.add(tname)
            t_type_name = spec.ggml_type_name
            backbone_type_counts[t_type_name] = (
                backbone_type_counts.get(t_type_name, 0) + 1
            )
            copy_nb = int(spec.nbytes)
            raw_plans.append(
                _StreamTensorPlan(
                    spec=spec,
                    copy_nbytes=copy_nb,
                    src_shard_path=sp,
                    src_abs_offset=int(parsed.data_start_offset + spec.offset),
                )
            )

    base_tensor_count = len(raw_plans)
    indexer_payload_bytes = 0

    for gguf_name, pt_shape, gt, t_final in prepared_idx_tensors:
        name_b = gguf_name.encode("utf-8")
        if len(name_b) > GGUF_MAX_TENSOR_NAME_BYTES:
            raise ValueError(
                f"GGUF tensor name exceeds {GGUF_MAX_TENSOR_NAME_BYTES} bytes: {gguf_name!r}"
            )
        if gguf_name in seen_tensor_names:
            raise ValueError(f"Tensor name collision during injection: {gguf_name!r}")
        seen_tensor_names.add(gguf_name)
        idx_spec = GGUFTensorSpec(
            name=gguf_name,
            pt_shape=pt_shape,
            ggml_type=gt,
        )
        nb = int(idx_spec.nbytes)
        indexer_payload_bytes += nb
        raw_plans.append(
            _StreamTensorPlan(
                spec=idx_spec,
                copy_nbytes=nb,
                encoded_payload_fn=lambda tensor=t_final, dtype=gt: encode_tensor_to_ggml_bytes(
                    tensor, dtype
                ),
            )
        )

    # Compute 32-byte (or out_alignment) aligned relative tensor offsets:
    resolved_plans: list[_StreamTensorPlan] = []
    rel_offset = 0
    for plan in raw_plans:
        aligned_off = _align_up(rel_offset, out_alignment)
        r_spec = GGUFTensorSpec(
            name=plan.spec.name,
            pt_shape=plan.spec.pt_shape,
            ggml_type=plan.spec.ggml_type,
            offset=aligned_off,
            raw_nbytes=plan.copy_nbytes,
        )
        resolved_plans.append(
            _StreamTensorPlan(
                spec=r_spec,
                copy_nbytes=plan.copy_nbytes,
                src_shard_path=plan.src_shard_path,
                src_abs_offset=plan.src_abs_offset,
                encoded_payload_fn=plan.encoded_payload_fn,
            )
        )
        rel_offset = aligned_off + plan.copy_nbytes

    # 4. Atomic streaming write (`.tmp` + `8 MiB` chunked copy + `fsync` + `os.replace`):
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as f_raw:
            hw = _HashingBinaryWriter(f_raw)
            hw.write(GGUF_MAGIC)
            hw.write(
                struct.pack(
                    "<IQQ",
                    GGUF_VERSION,
                    len(resolved_plans),
                    len(final_kv_blobs),
                )
            )
            for kv_blob in final_kv_blobs:
                hw.write(kv_blob)

            for plan in resolved_plans:
                spec = plan.spec
                hw.write(_pack_gguf_string(spec.name))
                dims = spec.ggml_dims
                hw.write(struct.pack("<I", len(dims)))
                for d in dims:
                    hw.write(struct.pack("<Q", int(d)))
                hw.write(
                    struct.pack("<IQ", int(spec.raw_ggml_type), int(spec.offset))
                )

            cur_pos = hw.tell()
            out_data_start = _align_up(cur_pos, out_alignment)
            if out_data_start > cur_pos:
                hw.write(b"\x00" * (out_data_start - cur_pos))

            active_shard_path: Path | None = None
            active_shard_fh: BinaryIO | None = None
            try:
                for plan in resolved_plans:
                    target_abs = out_data_start + plan.spec.offset
                    pos_now = hw.tell()
                    if target_abs > pos_now:
                        hw.write(b"\x00" * (target_abs - pos_now))

                    if plan.src_shard_path is not None:
                        if active_shard_path != plan.src_shard_path:
                            if active_shard_fh is not None:
                                active_shard_fh.close()
                            active_shard_path = plan.src_shard_path
                            active_shard_fh = open(active_shard_path, "rb")
                        assert active_shard_fh is not None
                        active_shard_fh.seek(plan.src_abs_offset)
                        remaining = plan.copy_nbytes
                        while remaining > 0:
                            step = min(chunk_bytes, remaining)
                            buf = _read_exact(active_shard_fh, step)
                            hw.write(buf)
                            remaining -= step
                    else:
                        assert plan.encoded_payload_fn is not None
                        payload = plan.encoded_payload_fn()
                        if len(payload) != plan.copy_nbytes:
                            raise RuntimeError(
                                f"Encoded indexer tensor {plan.spec.name!r} byte mismatch: "
                                f"{len(payload)} != {plan.copy_nbytes}"
                            )
                        hw.write(payload)
                        del payload
            finally:
                if active_shard_fh is not None:
                    active_shard_fh.close()

            end_pos = hw.tell()
            end_aligned = _align_up(end_pos, out_alignment)
            if end_aligned > end_pos:
                hw.write(b"\x00" * (end_aligned - end_pos))
            f_raw.flush()
            os.fsync(f_raw.fileno())
            final_sha256 = hw.hexdigest()

        os.replace(tmp_path, out_gguf)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    size_bytes = int(out_gguf.stat().st_size)
    return {
        "file": out_gguf.name,
        "input_shards": [sp.name for sp in shard_paths],
        "num_input_shards": len(shard_paths),
        "gguf_version": GGUF_VERSION,
        "alignment": out_alignment,
        "arch": resolved_arch,
        "indexer_type": resolved_idx_type.name.lower(),
        "top_k": int(default_top_k),
        "include_background_summary": bool(include_background_summary),
        "tensor_count": len(resolved_plans),
        "base_tensor_count": base_tensor_count,
        "num_indexer_tensors": len(prepared_idx_tensors),
        "replaced_existing_indexer_tensors": replaced_tensor_count,
        "replaced_existing_indexer_metadata_keys": replaced_meta_count,
        "stripped_split_metadata_keys": stripped_split_meta_count,
        "backbone_ggml_type_counts": dict(sorted(backbone_type_counts.items())),
        "metadata_kv_count": len(final_kv_blobs),
        "data_start_offset": out_data_start,
        "indexer_added_bytes": int(indexer_payload_bytes),
        "indexer_added_mib": round(indexer_payload_bytes / float(1024**2), 3),
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "sha256": final_sha256,
    }


# ==============================================================================
# Stage 4: Ready-to-Upload HuggingFace Release Bundle (`prepare-hf-release`)
# ==============================================================================

DEFAULT_HF_RELEASE_REPO_ID: str = DEFAULT_NOPE_INDEXER_HF_REPO_ID
DEFAULT_GITHUB_REPO_URL: str = (
    "https://github.com/LUOXIAO92/Muse-Glimmer-1.5-30B-sparse-attention"
)

_HF_BUNDLE_CHART_ASSETS: tuple[str, ...] = (
    "assets/nope_indexer_quantized_hero.png",
    "assets/nope_indexer_e2e_speed_and_breakdown.png",
)


def _is_native_fp8_nope_indexer_safetensors(path: Path) -> bool:
    """Return True if ``path`` is already a canonical ``layers.*`` FP8-packed NoPE-Indexer safetensors."""
    try:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            if not keys:
                return False
            has_fp8_scales = any(k.endswith(".weight_scale") for k in keys)
            all_canonical = all(
                k.startswith("layers.") for k in keys if ".indexer." in k
            )
            return has_fp8_scales and all_canonical
    except Exception:  # noqa: BLE001
        return False


def _is_native_bf16_nope_indexer_safetensors(path: Path) -> bool:
    """Return True if ``path`` is already a canonical ``layers.*`` BF16 NoPE-Indexer safetensors."""
    try:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            if not keys:
                return False
            if any(k.endswith(".weight_scale") for k in keys):
                return False
            if not all(k.startswith("layers.") for k in keys):
                return False
            meta = sf.metadata() or {}
            if meta.get("norm_unit_offset", "1") == "0":
                return False
            for k in keys:
                dt = str(sf.get_slice(k).get_dtype()).upper()
                is_unit_norm = k.endswith(
                    (".self_attn.indexer.q_norm.weight", ".self_attn.indexer.k_norm.weight")
                )
                if is_unit_norm:
                    if dt != "F32":
                        return False
                elif dt != "BF16":
                    return False
            return True
    except Exception:  # noqa: BLE001
        return False


def _save_canonical_bf16_nope_indexer_safetensors(
    output_path: Path,
    *,
    idx_cfg: Mapping[str, Any],
    canonical_tensors: Mapping[str, torch.Tensor],
    norms_are_folded_gguf: bool,
    raw_meta: Mapping[str, str],
) -> dict[str, Any]:
    """Pack canonical ``layers.*`` indexer tensors into ``nope_indexer_bf16.safetensors``."""
    packed: dict[str, torch.Tensor] = {}
    has_cmp = False
    for k, t in sorted(canonical_tensors.items()):
        is_unit_norm = k.endswith(
            (".self_attn.indexer.q_norm.weight", ".self_attn.indexer.k_norm.weight")
        )
        if ".cmp_branch." in k or ".fusion." in k:
            has_cmp = True

        if is_unit_norm:
            t_hf = (
                (t.float() - 1.0).contiguous()
                if norms_are_folded_gguf
                else t.float().contiguous()
            )
            packed[k] = t_hf
        else:
            packed[k] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    stored_scalars = sum(int(v.numel()) for v in packed.values())
    header_meta: dict[str, str] = {
        "schema_version": str(raw_meta.get("schema_version", "3.0")),
        "format": str(raw_meta.get("format", "muse_sparse_hnsar_v3")),
        "storage_dtype": "bfloat16",
        "hidden_size": str(idx_cfg["hidden_size"]),
        "num_qo_heads": str(raw_meta.get("num_qo_heads", "32")),
        "num_kv_heads": str(idx_cfg["num_indexer_kv_heads"]),
        "head_dim": str(raw_meta.get("head_dim", "128")),
        "num_indexer_q_heads_per_kv": str(idx_cfg["num_indexer_q_heads_per_kv"]),
        "indexer_head_dim": str(idx_cfg["indexer_head_dim"]),
        "subblock_size": str(idx_cfg["subblock_size"]),
        "page_size": str(idx_cfg["page_size"]),
        "q_tile_size": str(idx_cfg["q_tile_size"]),
        "use_head_proj": "1" if idx_cfg["use_head_proj"] else "0",
        "use_rope": "0",
        "enable_cmp": "1" if has_cmp else "0",
        "has_cmp_weights": "1" if has_cmp else "0",
        "fusion_mode": "online_lse",
        "summary_kv_mode": str(idx_cfg["index_cache_mode"]),
        "global_layer_indices": json.dumps(
            [int(x) for x in idx_cfg["global_nope_layers"]]
        ),
        "num_parameters": str(stored_scalars),
    }
    for opt_k in ("stage", "step"):
        if opt_k in raw_meta:
            header_meta[opt_k] = str(raw_meta[opt_k])

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    save_safetensors_file(packed, str(tmp_path), metadata=header_meta)
    with open(tmp_path, "rb") as fs:
        os.fsync(fs.fileno())
    os.replace(tmp_path, output_path)

    size_bytes = int(output_path.stat().st_size)
    return {
        "file": output_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "num_tensors": len(packed),
        "stored_scalars": stored_scalars,
        "storage_dtype": "bfloat16",
        "sha256": _compute_file_sha256(output_path),
        "metadata": header_meta,
    }


def _save_canonical_fp8_nope_indexer_safetensors(
    output_path: Path,
    *,
    idx_cfg: Mapping[str, Any],
    canonical_tensors: Mapping[str, torch.Tensor],
    norms_are_folded_gguf: bool,
    raw_meta: Mapping[str, str],
) -> dict[str, Any]:
    """Pack canonical ``layers.*`` indexer tensors into ``nope_indexer_fp8.safetensors``."""
    packed: dict[str, torch.Tensor] = {}
    has_cmp = False
    for k, t in sorted(canonical_tensors.items()):
        is_unit_norm = k.endswith(
            (".self_attn.indexer.q_norm.weight", ".self_attn.indexer.k_norm.weight")
        )
        is_fp8_proj = k.endswith(
            (
                ".self_attn.indexer.attn_q_proj.weight",
                ".self_attn.indexer.attn_k_proj.weight",
            )
        )
        if ".cmp_branch." in k or ".fusion." in k:
            has_cmp = True

        if is_unit_norm:
            t_hf = (
                (t.float() - 1.0).contiguous()
                if norms_are_folded_gguf
                else t.float().contiguous()
            )
            packed[k] = t_hf
        elif is_fp8_proj:
            q_fp8, s_f32 = quantize_fp8_e4m3_per_vector(t.detach().cpu().float())
            packed[k] = q_fp8.contiguous()
            packed[f"{k}_scale"] = s_f32.contiguous()
        else:
            packed[k] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    header_meta: dict[str, str] = {
        "schema_version": str(raw_meta.get("schema_version", "3.0")),
        "format": str(raw_meta.get("format", "muse_sparse_hnsar_v3")),
        "storage_dtype": "float8_e4m3fn",
        "hidden_size": str(idx_cfg["hidden_size"]),
        "num_kv_heads": str(idx_cfg["num_indexer_kv_heads"]),
        "num_indexer_q_heads_per_kv": str(idx_cfg["num_indexer_q_heads_per_kv"]),
        "indexer_head_dim": str(idx_cfg["indexer_head_dim"]),
        "subblock_size": str(idx_cfg["subblock_size"]),
        "page_size": str(idx_cfg["page_size"]),
        "q_tile_size": str(idx_cfg["q_tile_size"]),
        "use_head_proj": "1" if idx_cfg["use_head_proj"] else "0",
        "use_rope": "0",
        "enable_cmp": "1" if has_cmp else "0",
        "has_cmp_weights": "1" if has_cmp else "0",
        "fusion_mode": "online_lse",
        "summary_kv_mode": str(idx_cfg["index_cache_mode"]),
        "global_layer_indices": json.dumps(
            [int(x) for x in idx_cfg["global_nope_layers"]]
        ),
        "num_parameters": str(sum(int(v.numel()) for v in packed.values())),
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    save_safetensors_file(packed, str(tmp_path), metadata=header_meta)
    with open(tmp_path, "rb") as fs:
        os.fsync(fs.fileno())
    os.replace(tmp_path, output_path)

    size_bytes = int(output_path.stat().st_size)
    return {
        "file": output_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "num_tensors": len(packed),
        "stored_scalars_including_fp8_scales": sum(int(v.numel()) for v in packed.values()),
        "storage_dtype": "float8_e4m3fn",
        "sha256": _compute_file_sha256(output_path),
        "metadata": header_meta,
    }


def _render_hf_release_model_card(
    *,
    hf_repo_id: str,
    github_repo_url: str,
    fp8_mib: float,
    f16_gguf_mib: float,
    q8_0_gguf_mib: float,
    default_top_k: int,
    bf16_mib: float | None = None,
) -> str:
    """Render a clean, concise HuggingFace ``README.md`` Model Card (Usage + Benchmark Charts)."""
    bf16_bullet = (
        f"- `nope_indexer_bf16.safetensors` (`{bf16_mib:.2f} MiB`): Lossless uncompressed `BF16` master "
        "13-layer `NoPE-Indexer` + optional `[Experimental]` Background Summary weights (`FP32` RMSNorms; "
        "preferred automatically by `vLLM`, `inject-gguf`, and `merge-bf16`).\n"
        if bf16_mib is not None
        else ""
    )
    return f"""---
license: other
license_name: mitnc-1.0
license_link: LICENSE
library_name: safetensors
pipeline_tag: image-text-to-text
tags:
  - sparse-attention
  - gguf
  - vllm
  - nvfp4
  - long-context
  - muse-glimmer
---

# Muse-Glimmer-1.5-30B — `NoPE-Indexer` Sparse Attention Weights

Drop-in 13-layer **`NoPE-Indexer`** sparse-attention weights for Meta's **`Muse-Glimmer-1.5-30B`**. Routes only the **13 Global NoPE layers** (`[3, 7, ..., 51]`) using a universal **`INT4 (GGML Q4_0, 72 B/vec)`** Index Cache while keeping **100% of the `30.5B` language backbone (`39` local `SWA-2048` layers) and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA, zero short-context drift whenever `seq_len <= budget`), transferring zero-shot (`0` retraining steps) onto **4-bit `NVFP4` (`vLLM 0.36.0`)** and **community quantized `GGUF v3` (`llama.cpp` C++/CUDA & Python+Triton)** models on a single 32 GB GPU.

### Included Files

{bf16_bullet}- `nope_indexer_fp8.safetensors` (`{fp8_mib:.2f} MiB`): Canonical `FP8`-packed 13-layer `NoPE-Indexer` + optional `[Experimental]` Background Summary weights (`vLLM`, `inject-gguf`, and `merge-bf16`).
- `nope_indexer_f16.gguf` (`{f16_gguf_mib:.2f} MiB`): Standalone `F16` (`F32` norms) companion `GGUF v3` file (includes optional Background Summary tensors; also accepted directly as `--indexer-path`).
- `nope_indexer_q8_0.gguf` (`{q8_0_gguf_mib:.2f} MiB`): Ultra-compact standalone `Q8_0` (`F32` norms) companion `GGUF v3` file (includes optional Background Summary tensors).
- `nope_indexer_manifest.json`: Architecture metadata and SHA-256 checksums for all weight files.

---

## 1. Quick Usage

Clone the runtime, Docker serving, native `llama.cpp` CUDA patch bundle, and `GGUF v3` fusion repository from [{github_repo_url}]({github_repo_url}).

### 1.1 One-Click Community Quantized GGUF Fusion (`inject-gguf`) & Native C++/CUDA `llama.cpp` Serving

Stream-fuse `NoPE-Indexer` directly into any pre-quantized single-file `.gguf` or multi-shard split `*-00001-of-0000N.gguf` (`GSQ-RCO-IQ3_S`, Unsloth `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`, `MXFP4`) with **100% bit-exact base tensor preservation** (`< 128 MiB` host RAM), then serve directly via our native C++/CUDA `llama.cpp` patch (`Q4_0 __dp4a` + `WMMA` TensorCores):

```bash
# Option 1: Auto-download directly from HuggingFace via --indexer-path <repo_id>
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \\
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \\
  --indexer-path {hf_repo_id} \\
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# Option 2: Pass a locally downloaded .safetensors, standalone .gguf, or folder
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \\
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \\
  --indexer-path ./nope_indexer_fp8.safetensors \\
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \\
  --indexer-type q8_0 --top-k {default_top_k} --include-background-summary

# Verify backbone quantization histogram + injected NoPE-Indexer tensors & metadata
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \\
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# Build & serve natively in C++/CUDA llama.cpp (INT4 Q4_0 __dp4a + WMMA TensorCores):
bash llama_cpp/apply_and_build_cuda.sh --cuda-arch native -j 16
LLAMA_NOPE_INDEXER_TOPK={default_top_k} \\
  ./shared_cache/llama_cpp_nope_indexer/build/bin/llama-server \\
  -m ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf \\
  -ngl 999 -c 131072 -fa on --port 8080
```

### 1.2 One-Click Multimodal `vLLM` Docker Serving (`NVFP4` + Default `INT4` Index Cache)

```bash
cp .env.example .env
# Default: MUSE_SPARSE_BUDGET=4096, MUSE_SPARSE_INDEX_CACHE=int4 (Q4_0), MUSE_SPARSE_BACKGROUND_SUMMARY=0 (OFF)
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d

# Extreme 1k budget (128x active-KV compression @ 128k):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 MUSE_SPARSE_BUDGET=1024 docker compose up -d

# [Experimental] Opt-in +12.5% additive entropy-gated Background Summary:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \\
  MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 \\
  docker compose up -d

# Verify OpenAI-compatible /v1/chat/completions, long-context needle, and Vision + Text:
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

### 1.3 Frozen `BF16` Packaging & `GGUF v3` Export (`merge-bf16` / `export-gguf`)

```bash
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \\
  --base-model-dir /models/Muse-Glimmer-1.5-30B \\
  --indexer-path {hf_repo_id} \\
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

python3 scripts/export_merged_bf16_and_gguf.py export-gguf \\
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \\
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \\
  --out-type q8_0 --indexer-type f16 --top-k {default_top_k}
```

---

## 2. Benchmarks & `1k–256k` End-to-End Speed (`±1σ` SE)

![Quantized Hero Benchmarks](assets/nope_indexer_quantized_hero.png)

![All-Linear 1k-256k End-to-End Speed & 39-SWA Breakdown](assets/nope_indexer_e2e_speed_and_breakdown.png)

- **`1k–256k` `vLLM 0.36.0 + FULL CUDAGraph` (`NVFP4` + Default `INT4 Q4_0`, Single 32 GB GPU)**: Zero short-context prefill tax at `1k–4k` (`< 0.2%`, overtaking Full Attention from `8k` onward), cutting `256k` TTFT from `67.86 ± 0.08 s` down to **`26.60 ± 0.05 s` (`4k` default, `2.55×`)**, **`25.71 ± 0.06 s` (`1k` extreme, `2.64×`)**, and **`28.70 ± 0.00 s` (`4k [Experimental] BG +12.5%`, `2.36×`)**, while lifting `256k` Decode TPS by **`+13.9%..+15.3%`** (`56.56 -> 64.45–65.19 tok/s`, and `260.6 vs 225.0 tok/s` `+15.8%` at `64k c=4`).
- **`1k–256k` Native C++/CUDA `llama.cpp` (`Q4_K_M` + `INT4 Q4_0 __dp4a` + `WMMA`, `22.07 GiB` Peak @ `256k`) & `GGUF` Engine**: Cuts `256k` TTFT in native `llama.cpp` from `88.68 ± 0.09 s` down to **`66.98 ± 0.00 s` (`4k`, `1.32×`)** and **`63.07 ± 0.03 s` (`1k`, `1.41×`)** while lifting `256k` Decode TPS to **`64.51–65.33 tok/s` (`+4.3%..+5.6%`)** (and `1.40×–1.42×` `256k` TTFT / `+8.9%` Decode TPS on in-repo `GGUF CUDAGraph`).
- **Zero-Shot `INT4` Parity with `BF16 Full Attention` (`4,096` Default Budget, Untruncated) & `[Experimental]` `+12.5%` Background Summary**: Pairing lossless `nope_indexer_bf16.safetensors` with the default `INT4 Q4_0` Index Cache achieves **`100.0% / 100.0% / 100.0% / 99.23 ± 0.77%` (`NVFP4` `4k` `BG OFF`, `100.0%` NIAH across `16k–128k`; `100.0%` across all 4 horizons with `[Experimental] +12.5%`)** and **`100.0% / 100.0% / 100.0% / 100.0%` (`GGUF Q4_K_M` `4k` `BG OFF`)** across `16k / 32k / 64k / 128k` `RULER`, overlapping `BF16 Full Attention` within `±1σ` across untruncated `MLCR 94.4k` (`75.0%` & `78.6%` vs `78.6%`), `MMMU Pro` (`73.3%` & `81.7%` vs `76.7%`), and `ScreenSpot-Pro` (`66.7%` & `68.8%` vs `62.5%`). Opt-in `[Experimental]` Background Summary (`MUSE_SPARSE_BACKGROUND_SUMMARY=1`, additive `+12.5%` `MUSE_SPARSE_BG_BUDGET_RATIO=0.125`) cuts `n = 233` paired softcapped KL (`-4.93%` @ `4k`, Wilcoxon `p = 1.87e-3`, zero needle dilution) and lifts `GGUF Q4_K_M` extreme `1k` `RULER 128k` from `91.54%` to **`97.69%` (`+6.15 pp`)** (`NVFP4` `1k` `RULER 128k`: **`100.0%`** `BG OFF` / **`98.46%`** `[Experimental] +12.5%`).
- **Universal `INT4 (GGML Q4_0, 72 B/vec)` Index Cache**: Requires only **`58.5 MiB` @ `128k`** (`117.0 MiB` @ `256k`) across all 13 Global NoPE layers across SM75–SM120 GPUs and `llama.cpp`, while keeping main attention KV in unmodified `BF16`.

Full code, Docker serving config, `GGUF v3` tools, and benchmark reports: [{github_repo_url}]({github_repo_url}). Released under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LICENSE`).
"""


def prepare_hf_release_bundle(
    indexer_path: str | Path,
    output_dir: str | Path,
    *,
    hf_repo_id: str = DEFAULT_HF_RELEASE_REPO_ID,
    github_repo_url: str = DEFAULT_GITHUB_REPO_URL,
    default_top_k: int = 4096,
    arch: str = "muse_glimmer",
) -> dict[str, Any]:
    """Assemble a self-contained, ready-to-upload HuggingFace repository directory.

    Emits ``nope_indexer_bf16.safetensors`` (when built from a lossless non-FP8 ``.safetensors`` master),
    ``nope_indexer_fp8.safetensors``, ``nope_indexer_f16.gguf``, ``nope_indexer_q8_0.gguf``,
    ``nope_indexer_manifest.json``, ``LICENSE``, ``assets/*.png``, and a concise HuggingFace
    ``README.md`` Model Card (usage commands + benchmark/speed charts).
    """
    resolved_src = resolve_indexer_source(indexer_path)
    out_dir = assert_not_inside_readonly_models(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_out_dir = out_dir / "assets"
    assets_out_dir.mkdir(parents=True, exist_ok=True)

    repo_clean = str(hf_repo_id).strip() or DEFAULT_HF_RELEASE_REPO_ID
    gh_clean = str(github_repo_url).strip() or DEFAULT_GITHUB_REPO_URL

    # 1. Load canonical tensors once and emit `nope_indexer_bf16.safetensors` (when source is lossless non-FP8)
    #    plus `nope_indexer_fp8.safetensors`:
    out_fp8_st = out_dir / "nope_indexer_fp8.safetensors"
    idx_cfg, canonical_tensors, norms_folded_gguf, raw_meta, _ = (
        _load_canonical_nope_indexer_tensors(
            resolved_src, include_background_summary=True
        )
    )
    is_native_fp8_src = (
        resolved_src.source_kind == "safetensors"
        and _is_native_fp8_nope_indexer_safetensors(resolved_src.resolved_path)
    )
    has_bf16_master = (
        resolved_src.source_kind == "safetensors" and not is_native_fp8_src
    )
    bf16_art_info: dict[str, Any] | None = None
    out_bf16_st = out_dir / "nope_indexer_bf16.safetensors"

    if has_bf16_master:
        if _is_native_bf16_nope_indexer_safetensors(resolved_src.resolved_path):
            if resolved_src.resolved_path.resolve() != out_bf16_st.resolve():
                shutil.copy2(resolved_src.resolved_path, out_bf16_st)
            with safe_open(str(out_bf16_st), framework="pt", device="cpu") as sf:
                bf_keys = list(sf.keys())
                bf_meta = dict(sf.metadata() or {})
                bf_scalars = 0
                for bk in bf_keys:
                    n_el = 1
                    for dim_v in sf.get_slice(bk).get_shape():
                        n_el *= int(dim_v)
                    bf_scalars += n_el
            bf16_size = int(out_bf16_st.stat().st_size)
            bf16_art_info = {
                "file": out_bf16_st.name,
                "size_bytes": bf16_size,
                "size_mib": round(bf16_size / float(1024**2), 3),
                "num_tensors": len(bf_keys),
                "stored_scalars": bf_scalars,
                "storage_dtype": "bfloat16",
                "sha256": _compute_file_sha256(out_bf16_st),
                "metadata": bf_meta,
            }
        else:
            bf16_art_info = _save_canonical_bf16_nope_indexer_safetensors(
                out_bf16_st,
                idx_cfg=idx_cfg,
                canonical_tensors=canonical_tensors,
                norms_are_folded_gguf=norms_folded_gguf,
                raw_meta=raw_meta,
            )

    if is_native_fp8_src:
        if resolved_src.resolved_path.resolve() != out_fp8_st.resolve():
            shutil.copy2(resolved_src.resolved_path, out_fp8_st)
        with safe_open(str(out_fp8_st), framework="pt", device="cpu") as sf:
            st_keys = list(sf.keys())
            st_meta = dict(sf.metadata() or {})
            st_scalars = 0
            for sk in st_keys:
                n_el = 1
                for dim_v in sf.get_slice(sk).get_shape():
                    n_el *= int(dim_v)
                st_scalars += n_el
        fp8_size = int(out_fp8_st.stat().st_size)
        fp8_art_info: dict[str, Any] = {
            "file": out_fp8_st.name,
            "size_bytes": fp8_size,
            "size_mib": round(fp8_size / float(1024**2), 3),
            "num_tensors": len(st_keys),
            "stored_scalars_including_fp8_scales": st_scalars,
            "storage_dtype": "float8_e4m3fn",
            "sha256": _compute_file_sha256(out_fp8_st),
            "metadata": st_meta,
        }
    else:
        fp8_art_info = _save_canonical_fp8_nope_indexer_safetensors(
            out_fp8_st,
            idx_cfg=idx_cfg,
            canonical_tensors=canonical_tensors,
            norms_are_folded_gguf=norms_folded_gguf,
            raw_meta=raw_meta,
        )

    # 2. Export standalone companion GGUFs (`f16` and `q8_0`, both including Background Summary)
    #    directly from `nope_indexer_bf16.safetensors` when available (else `nope_indexer_fp8.safetensors`):
    gguf_src_st = out_bf16_st if has_bf16_master else out_fp8_st
    out_f16_gguf = out_dir / "nope_indexer_f16.gguf"
    f16_stats = export_standalone_indexer_gguf(
        indexer_path=gguf_src_st,
        output_gguf_path=out_f16_gguf,
        arch=arch,
        indexer_type="f16",
        default_top_k=int(default_top_k),
        include_background_summary=True,
    )

    out_q8_gguf = out_dir / "nope_indexer_q8_0.gguf"
    q8_stats = export_standalone_indexer_gguf(
        indexer_path=gguf_src_st,
        output_gguf_path=out_q8_gguf,
        arch=arch,
        indexer_type="q8_0",
        default_top_k=int(default_top_k),
        include_background_summary=True,
    )

    # 3. Copy LICENSE and benchmark/speed charts:
    license_src = _resolve_bundled_asset("LICENSE")
    if not license_src.is_file():
        raise FileNotFoundError(f"Repository LICENSE file not found at {license_src}")
    shutil.copy2(license_src, out_dir / "LICENSE")

    copied_charts: list[str] = []
    for rel_chart in _HF_BUNDLE_CHART_ASSETS:
        chart_src = _resolve_bundled_asset(rel_chart)
        if not chart_src.is_file():
            raise FileNotFoundError(f"Required chart asset not found: {chart_src}")
        dst_chart = out_dir / rel_chart
        dst_chart.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chart_src, dst_chart)
        copied_charts.append(rel_chart)

    # 4. Write `nope_indexer_manifest.json` with exact SHA-256 & byte sizes of all emitted weight artifacts:
    if DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST.is_file():
        manifest_obj: dict[str, Any] = json.loads(
            DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST.read_text(encoding="utf-8")
        )
        base_fp8_entry = dict(
            (manifest_obj.get("artifacts") or {}).get("nope_indexer_fp8") or {}
        )
        base_fp8_entry.update(fp8_art_info)
        fp8_art_info = base_fp8_entry
        if bf16_art_info is not None:
            base_bf16_entry = dict(
                (manifest_obj.get("artifacts") or {}).get("nope_indexer_bf16") or {}
            )
            base_bf16_entry.update(bf16_art_info)
            bf16_art_info = base_bf16_entry
    else:
        manifest_obj = {
            "schema_version": "3.0",
            "variant": "nope_indexer_4x4_p16_hq2_d128_frozen96",
            "global_layer_indices": [int(x) for x in idx_cfg["global_nope_layers"]],
            "architecture": {
                "hidden_size": int(idx_cfg["hidden_size"]),
                "num_kv_heads": int(idx_cfg["num_indexer_kv_heads"]),
                "num_indexer_q_heads_per_kv": int(idx_cfg["num_indexer_q_heads_per_kv"]),
                "num_indexer_q_heads": int(idx_cfg["num_indexer_q_heads"]),
                "indexer_head_dim": int(idx_cfg["indexer_head_dim"]),
                "subblock_size": int(idx_cfg["subblock_size"]),
                "page_size": int(idx_cfg["page_size"]),
                "q_tile_size": int(idx_cfg["q_tile_size"]),
                "use_head_proj": bool(idx_cfg["use_head_proj"]),
                "use_rope": False,
                "norm_unit_offset": True,
                "default_summary_kv_mode": str(idx_cfg["index_cache_mode"]),
                "base_weights_frozen": True,
                "lora_required": False,
            },
        }

    manifest_obj["hf_repo_id"] = repo_clean
    artifacts_dict: dict[str, Any] = {}
    if bf16_art_info is not None:
        artifacts_dict["nope_indexer_bf16"] = bf16_art_info
    artifacts_dict["nope_indexer_fp8"] = fp8_art_info
    artifacts_dict["nope_indexer_f16_gguf"] = {
        "file": out_f16_gguf.name,
        "size_bytes": int(f16_stats["size_bytes"]),
        "size_mib": float(f16_stats["size_mib"]),
        "num_tensors": int(f16_stats["tensor_count"]),
        "gguf_version": int(f16_stats["gguf_version"]),
        "indexer_type": "f16",
        "derived_from": gguf_src_st.name,
        "include_background_summary": bool(f16_stats["include_background_summary"]),
        "sha256": str(f16_stats["sha256"]),
    }
    artifacts_dict["nope_indexer_q8_0_gguf"] = {
        "file": out_q8_gguf.name,
        "size_bytes": int(q8_stats["size_bytes"]),
        "size_mib": float(q8_stats["size_mib"]),
        "num_tensors": int(q8_stats["tensor_count"]),
        "gguf_version": int(q8_stats["gguf_version"]),
        "indexer_type": "q8_0",
        "derived_from": gguf_src_st.name,
        "include_background_summary": bool(q8_stats["include_background_summary"]),
        "sha256": str(q8_stats["sha256"]),
    }
    manifest_obj["artifacts"] = artifacts_dict
    manifest_out = out_dir / "nope_indexer_manifest.json"
    manifest_out.write_text(
        json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Write concise HuggingFace `README.md` Model Card:
    card_md = _render_hf_release_model_card(
        hf_repo_id=repo_clean,
        github_repo_url=gh_clean,
        fp8_mib=float(fp8_art_info["size_mib"]),
        f16_gguf_mib=float(f16_stats["size_mib"]),
        q8_0_gguf_mib=float(q8_stats["size_mib"]),
        default_top_k=int(default_top_k),
        bf16_mib=(
            float(bf16_art_info["size_mib"]) if bf16_art_info is not None else None
        ),
    )
    readme_out = out_dir / "README.md"
    readme_out.write_text(card_md, encoding="utf-8")

    return {
        "output_dir": out_dir.name,
        "hf_repo_id": repo_clean,
        "github_repo_url": gh_clean,
        "source_kind": resolved_src.source_kind,
        "source_via": resolved_src.via,
        "files": sorted(
            str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file()
        ),
        "artifacts": manifest_obj["artifacts"],
        "charts": copied_charts,
    }
