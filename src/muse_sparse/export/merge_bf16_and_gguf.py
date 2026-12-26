"""One-click Full BF16 Weight Fusion & `llama.cpp`-Compatible GGUF v3 Binary Exporter.

Provides two strictly read-only-safe export stages (base checkpoints are NEVER modified):

1. ``merge_bf16_checkpoint(...)`` (`merge-bf16` mode):
   - Opens the base BF16 HF checkpoint read-only (sharded ``model.safetensors.index.json`` or
     single ``model.safetensors``).
   - Algebraically fuses optional ``GlobalNoPELoRA`` deltas in FP32 and rounds to BF16:
     ``W_merged = (W_base.float() + (alpha / r) * (B.float() @ A.float())).to(torch.bfloat16)``.
   - Zero-copy hardlinks (falling back to symlinks across filesystems, or full copy with
     ``copy_all_shards=True``) all untouched base shards (including the 1.8B ViT-G/14 vision tower).
   - Writes the 13-layer Phase-3 Pure-NoPE ``self_attn.indexer.*`` tensors (and optional ``cmp``
     tensors if ``include_cmp=True``) into a clean companion shard ``model-sparse-indexer.safetensors``,
     registers every tensor inside ``model.safetensors.index.json``, and writes
     ``sparse_indexer_config`` into ``config.json``.

2. ``export_merged_model_to_gguf(...)`` & ``export_standalone_indexer_gguf(...)`` (`export-gguf` mode):
   - Pure-Python standards-compliant **GGUF v3** binary writer (`magic = b"GGUF"`, `version = 3`,
     `32`-byte alignment, reversed GGML dimension order, zero external repository patches).
   - Supports ``BF16 (30)``, ``F16 (1)``, ``F32 (0)``, and block-32 ``Q8_0 (8)`` tensor encoding.
   - Emits standard ``llama.cpp`` metadata keys (including
     ``{arch}.attention.indexer.{head_count,head_count_kv,key_length,top_k}``) and high-precision
     ``blk.{bid}.indexer.{attn_q_b,attn_k,q_norm,k_norm,proj}.weight`` tensors (1D norms always
     ``F32`` with folded ``(1 + w)`` effective scale; indexer projections kept in ``F16 / F32 / BF16 / Q8_0``
     so downstream ``llama-quantize --leave-output-tensor`` ``Q4_K_M / Q5_K_M`` never degrades recall).
   - Includes pure-Python ``read_gguf_v3(...)`` parser & tensor decoder for exact binary roundtrip verification.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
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

from ..kv_cache.summary_quantization import dequantize_fp8_e4m3_per_vector
from ..runtime.env import (
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    resolve_readonly_checkpoint_dir,
)

GGUF_MAGIC: bytes = b"GGUF"
GGUF_VERSION: int = 3
GGUF_DEFAULT_ALIGNMENT: int = 32
GGUF_MAX_TENSOR_NAME_BYTES: int = 64
INDEXER_COMPANION_SHARD_NAME: str = "model-sparse-indexer.safetensors"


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
    """Official ``ggml_type`` enum values used in GGUF v3 tensor headers."""

    F32 = 0
    F16 = 1
    Q8_0 = 8
    BF16 = 30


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


def _tensor_nbytes_for_ggml(num_elements: int, ggml_type: GGMLType) -> int:
    n = int(num_elements)
    if ggml_type == GGMLType.F32:
        return n * 4
    if ggml_type in (GGMLType.F16, GGMLType.BF16):
        return n * 2
    if ggml_type == GGMLType.Q8_0:
        if n % 32 != 0:
            raise ValueError(f"Q8_0 requires element count divisible by 32, got {n}")
        return (n // 32) * 34
    raise ValueError(f"Unsupported GGMLType: {ggml_type}")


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
    ggml_type: GGMLType,
) -> torch.Tensor:
    """Decode GGML v3 binary payload bytes back into a PyTorch tensor of ``pt_shape``."""
    if ggml_type == GGMLType.F32:
        arr = np.frombuffer(raw, dtype="<f4").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if ggml_type == GGMLType.F16:
        arr = np.frombuffer(raw, dtype="<f2").copy().reshape(pt_shape)
        return torch.from_numpy(arr)
    if ggml_type == GGMLType.BF16:
        arr = np.frombuffer(raw, dtype="<u2").copy().reshape(pt_shape)
        return torch.from_numpy(arr).view(torch.bfloat16)
    if ggml_type == GGMLType.Q8_0:
        return dequantize_ggml_q8_0(raw, pt_shape)
    raise ValueError(f"Unsupported GGMLType: {ggml_type}")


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
class GGUFTensorSpec:
    """GGUF v3 tensor descriptor (storing PyTorch row-major shape & GGML reversed dims)."""

    name: str
    pt_shape: tuple[int, ...]
    ggml_type: GGMLType
    offset: int = 0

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
        return _tensor_nbytes_for_ggml(self.num_elements, self.ggml_type)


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


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF in GGUF stream: needed {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8")


def _read_gguf_scalar(f: BinaryIO, vtype: GGUFValueType) -> Any:
    if vtype == GGUFValueType.UINT8:
        return struct.unpack("<B", _read_exact(f, 1))[0]
    if vtype == GGUFValueType.INT8:
        return struct.unpack("<b", _read_exact(f, 1))[0]
    if vtype == GGUFValueType.UINT16:
        return struct.unpack("<H", _read_exact(f, 2))[0]
    if vtype == GGUFValueType.INT16:
        return struct.unpack("<h", _read_exact(f, 2))[0]
    if vtype == GGUFValueType.UINT32:
        return struct.unpack("<I", _read_exact(f, 4))[0]
    if vtype == GGUFValueType.INT32:
        return struct.unpack("<i", _read_exact(f, 4))[0]
    if vtype == GGUFValueType.FLOAT32:
        return struct.unpack("<f", _read_exact(f, 4))[0]
    if vtype == GGUFValueType.BOOL:
        return struct.unpack("<?", _read_exact(f, 1))[0]
    if vtype == GGUFValueType.STRING:
        return _read_gguf_string(f)
    if vtype == GGUFValueType.UINT64:
        return struct.unpack("<Q", _read_exact(f, 8))[0]
    if vtype == GGUFValueType.INT64:
        return struct.unpack("<q", _read_exact(f, 8))[0]
    if vtype == GGUFValueType.FLOAT64:
        return struct.unpack("<d", _read_exact(f, 8))[0]
    raise ValueError(f"Unsupported scalar GGUFValueType: {vtype}")


def read_gguf_v3(
    path: str | Path,
    *,
    load_tensors: bool = False,
    tensor_names: Sequence[str] | None = None,
) -> GGUFParsedFile:
    """Parse and validate any GGUF v3 file (and optionally decode selected/all tensors)."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}; expected {GGUF_MAGIC!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Expected GGUF v{GGUF_VERSION}, got v{version}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (raw_vt,) = struct.unpack("<I", _read_exact(f, 4))
            vt = GGUFValueType(raw_vt)
            if vt == GGUFValueType.ARRAY:
                raw_et, count = struct.unpack("<IQ", _read_exact(f, 12))
                et = GGUFValueType(raw_et)
                metadata[key] = [_read_gguf_scalar(f, et) for _ in range(count)]
            else:
                metadata[key] = _read_gguf_scalar(f, vt)

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        specs: dict[str, GGUFTensorSpec] = {}
        for _ in range(tensor_count):
            name = _read_gguf_string(f)
            (ndim,) = struct.unpack("<I", _read_exact(f, 4))
            ggml_dims = tuple(struct.unpack(f"<{ndim}Q", _read_exact(f, 8 * ndim)))
            raw_gt, offset = struct.unpack("<IQ", _read_exact(f, 12))
            gt = GGMLType(raw_gt)
            pt_shape = tuple(reversed(ggml_dims))
            specs[name] = GGUFTensorSpec(
                name=name,
                pt_shape=pt_shape,
                ggml_type=gt,
                offset=int(offset),
            )

        data_start = _align_up(f.tell(), alignment)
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


def _load_lora_deltas_spec(
    lora_path: Path,
    layer_prefix: str,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]:
    """Load LoRA ``(lora_A, lora_B, scaling)`` mapped to exact base checkpoint tensor keys."""
    raw: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
        if sf.metadata() is not None:
            meta = dict(sf.metadata())
        for k in sf.keys():
            raw[k] = sf.get_tensor(k)

    rank = int(meta.get("rank", 16))
    alpha = float(meta.get("alpha", float(2 * rank)))
    default_scaling = float(meta.get("scaling", alpha / float(max(1, rank))))
    scaling_by_proj: dict[str, float] = {}
    if "scaling_by_projection" in meta:
        scaling_by_proj = {
            str(k): float(v)
            for k, v in json.loads(meta["scaling_by_projection"]).items()
        }

    grouped: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, t in raw.items():
        parts = key.split(".")
        if len(parts) == 5 and parts[0] == "layers" and parts[2] == "self_attn":
            grouped.setdefault((int(parts[1]), parts[3]), {})[parts[4]] = t

    mapped: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for (l_idx, proj_name), ab in sorted(grouped.items()):
        if "lora_A" not in ab or "lora_B" not in ab:
            continue
        sc = float(scaling_by_proj.get(proj_name, default_scaling))
        base_key = f"{layer_prefix}.layers.{l_idx}.self_attn.{proj_name}.weight"
        mapped[base_key] = (ab["lora_A"], ab["lora_B"], sc)

    return mapped, {
        "rank": rank,
        "alpha": alpha,
        "scaling": default_scaling,
        "scaling_by_projection": scaling_by_proj,
        "num_fused_projections": len(mapped),
    }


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
    lora_path: str | Path | None = None,
    indexer_path: str | Path | None = None,
    include_cmp: bool = False,
    copy_all_shards: bool = False,
) -> dict[str, Any]:
    """Fuse optional ``GlobalNoPELoRA`` into BF16 shards & embed 13-layer ``self_attn.indexer.*`` cleanly.

    * Base checkpoint directory is strictly read-only and NEVER mutated.
    * Untouched shards (including the 1.8B ViT-G/14 vision tower) are zero-copy hardlinked/symlinked
      (or copied when ``copy_all_shards=True``).
    * Modified shards fuse LoRA in FP32 and round to BF16:
      ``W_merged = (W_base.float() + scaling * (B.float() @ A.float())).to(torch.bfloat16)``.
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

    base_weight_map, _ = _detect_hf_weight_map(base_dir)
    layer_prefix = _detect_layer_prefix(base_weight_map)

    lora_map: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    lora_info: dict[str, Any] = {"merged": False}
    if lora_path is not None and str(lora_path).strip():
        lp = Path(lora_path)
        if not lp.is_file():
            raise FileNotFoundError(f"LoRA safetensors not found: {lp}")
        lora_map, l_meta = _load_lora_deltas_spec(lp, layer_prefix=layer_prefix)
        lora_info = {"merged": True, "source_file": lp.name, **l_meta}

    # Group base tensors by shard file:
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard_name in base_weight_map.items():
        shard_to_keys.setdefault(shard_name, []).append(k)

    new_weight_map: dict[str, str] = dict(base_weight_map)
    total_size_bytes = 0
    fused_tensor_count = 0
    max_abs_delta = 0.0
    shard_actions: dict[str, str] = {}

    for shard_name, keys in sorted(shard_to_keys.items()):
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        modified_keys = [k for k in keys if k in lora_map]

        if not modified_keys:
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
                    # Estimate bytes via tensor dtype (only metadata read, zero payload load!):
                    dt_str = str(sl.get_dtype())
                    bpe = 4 if "32" in dt_str else (1 if "8" in dt_str else 2)
                    total_size_bytes += numel * bpe
            continue

        # Stream-load this shard, fuse LoRA deltas in FP32 -> BF16, write atomically:
        out_tensors: dict[str, torch.Tensor] = {}
        shard_meta: dict[str, str] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            if sf.metadata() is not None:
                shard_meta = dict(sf.metadata())
            for k in sf.keys():
                w = sf.get_tensor(k)
                if k in lora_map:
                    a_t, b_t, sc = lora_map[k]
                    delta_f32 = (b_t.float() @ a_t.float()) * float(sc)
                    if tuple(delta_f32.shape) != tuple(w.shape):
                        raise ValueError(
                            f"LoRA merge shape mismatch on {k}: base {tuple(w.shape)} vs delta {tuple(delta_f32.shape)}"
                        )
                    max_abs_delta = max(
                        max_abs_delta, float(delta_f32.abs().max().item())
                    )
                    w = (w.float() + delta_f32).to(torch.bfloat16).contiguous()
                    fused_tensor_count += 1
                out_tensors[k] = w
                total_size_bytes += int(w.numel() * w.element_size())

        shard_meta["muse_sparse_lora_merged"] = "1"
        tmp_shard = dst_shard.with_suffix(dst_shard.suffix + ".tmp")
        save_safetensors_file(out_tensors, str(tmp_shard), metadata=shard_meta)
        with open(tmp_shard, "rb") as fs:
            os.fsync(fs.fileno())
        os.replace(tmp_shard, dst_shard)
        shard_actions[shard_name] = f"fused_bf16({len(modified_keys)} tensors)"
        del out_tensors

    # Embed Phase-3 Pure-NoPE 4x4->P=16 Indexer companion shard if provided:
    indexer_config_dict: dict[str, Any] | None = None
    indexer_shard_info: dict[str, Any] | None = None
    if indexer_path is not None and str(indexer_path).strip():
        ip = Path(indexer_path)
        if not ip.is_file():
            raise FileNotFoundError(f"Phase-3 indexer safetensors not found: {ip}")
        idx_out_tensors: dict[str, torch.Tensor] = {}
        idx_meta: dict[str, str] = {}
        with safe_open(str(ip), framework="pt", device="cpu") as sf:
            if sf.metadata() is not None:
                idx_meta = dict(sf.metadata())
            all_keys = list(sf.keys())
            key_set = set(all_keys)
            for k in all_keys:
                if k.endswith(".weight_scale"):
                    continue
                if (not include_cmp) and (".cmp_branch." in k or ".fusion." in k):
                    continue
                t = sf.get_tensor(k)
                scale_k = f"{k}_scale"
                if t.dtype == torch.float8_e4m3fn and scale_k in key_set:
                    t = dequantize_fp8_e4m3_per_vector(
                        t, sf.get_tensor(scale_k), out_dtype=torch.bfloat16
                    )
                t = t.contiguous()
                # Normalize prefix `layers.{l}.self_attn...` -> `{layer_prefix}.layers.{l}.self_attn...`:
                if k.startswith("layers."):
                    hf_k = f"{layer_prefix}.{k}"
                else:
                    hf_k = k
                idx_out_tensors[hf_k] = t
                new_weight_map[hf_k] = INDEXER_COMPANION_SHARD_NAME
                total_size_bytes += int(t.numel() * t.element_size())

        comp_path = out_dir / INDEXER_COMPANION_SHARD_NAME
        comp_meta = {
            "format": "muse_sparse_hnsar_v3_companion",
            "schema_version": idx_meta.get("schema_version", "3.0"),
            "use_rope": "0",
            "include_cmp": "1" if include_cmp else "0",
        }
        tmp_comp = comp_path.with_suffix(comp_path.suffix + ".tmp")
        save_safetensors_file(idx_out_tensors, str(tmp_comp), metadata=comp_meta)
        with open(tmp_comp, "rb") as fs:
            os.fsync(fs.fileno())
        os.replace(tmp_comp, comp_path)
        shard_actions[INDEXER_COMPANION_SHARD_NAME] = (
            f"indexer_companion({len(idx_out_tensors)} tensors)"
        )

        global_layers = json.loads(
            idx_meta.get("global_layer_indices", json.dumps(list(GLOBAL_NOPE_LAYER_INDICES)))
        )
        h_kv = int(idx_meta.get("num_kv_heads", 2))
        h_q_per_kv = int(idx_meta.get("num_indexer_q_heads_per_kv", 4))
        indexer_config_dict = {
            "architecture": "hnsar_v3_decoupled_nope_4x4_p16",
            "schema_version": idx_meta.get("schema_version", "3.0"),
            "global_nope_layers": [int(x) for x in global_layers],
            "hidden_size": int(idx_meta.get("hidden_size", 6656)),
            "num_indexer_kv_heads": h_kv,
            "num_indexer_q_heads_per_kv": h_q_per_kv,
            "num_indexer_q_heads": h_kv * h_q_per_kv,
            "indexer_head_dim": int(idx_meta.get("indexer_head_dim", 128)),
            "subblock_size": int(idx_meta.get("subblock_size", 4)),
            "page_size": int(idx_meta.get("page_size", 16)),
            "q_tile_size": int(idx_meta.get("q_tile_size", 16)),
            "use_head_proj": idx_meta.get("use_head_proj", "1") == "1",
            "use_rope": False,
            "norm_unit_offset": True,
            "enable_cmp": bool(include_cmp and idx_meta.get("has_cmp_weights", "0") == "1"),
            "summary_kv_mode": str(idx_meta.get("summary_kv_mode", "nvfp4")),
            "lora_merged": bool(lora_info.get("merged", False)),
            "companion_shard": INDEXER_COMPANION_SHARD_NAME,
        }
        indexer_shard_info = {
            "file": INDEXER_COMPANION_SHARD_NAME,
            "num_tensors": len(idx_out_tensors),
            "size_bytes": int(comp_path.stat().st_size),
            "sha256": _compute_file_sha256(comp_path),
        }

    # Copy tokenizer / jinja / generation / processor files (excluding config & index rewritten below):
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

    # Write updated config.json with `sparse_indexer_config`:
    cfg_path = base_dir / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    if indexer_config_dict is not None:
        cfg_obj["sparse_indexer_config"] = indexer_config_dict
    if lora_info.get("merged", False):
        cfg_obj["muse_sparse_lora_merged"] = True
    (out_dir / "config.json").write_text(
        json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8"
    )

    # Always write clean model.safetensors.index.json registering all base + companion tensors:
    index_obj = {
        "metadata": {"total_size": int(total_size_bytes)},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "format": "muse_sparse_merged_bf16_hf",
        "layer_prefix": layer_prefix,
        "total_tensors": len(new_weight_map),
        "total_size_bytes": int(total_size_bytes),
        "fused_lora_tensors": fused_tensor_count,
        "max_abs_lora_delta": round(max_abs_delta, 8),
        "lora": lora_info,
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

_TOP_LEVEL_TO_GGUF: dict[str, str] = {
    "model.language_model.embed_tokens.weight": "token_embd.weight",
    "model.embed_tokens.weight": "token_embd.weight",
    "model.language_model.norm.weight": "output_norm.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}


def map_hf_tensor_name_to_gguf(hf_name: str) -> tuple[str | None, bool, bool]:
    """Map HF tensor name -> ``(gguf_name, is_indexer, is_unit_offset_norm)``.

    Returns ``gguf_name = None`` for non-language-model tensors (e.g. vision tower) or optional
    ``cmp`` tensors excluded from pure GGUF standalone export.
    """
    if hf_name in _TOP_LEVEL_TO_GGUF:
        return _TOP_LEVEL_TO_GGUF[hf_name], False, False

    m = _LAYER_KEY_RE.match(hf_name)
    if m is None:
        return None, False, False

    bid = int(m.group(1))
    suffix = m.group(2)
    gguf_suffix = _BASE_LAYER_SUFFIX_TO_GGUF.get(suffix)
    if gguf_suffix is None:
        return None, False, False

    is_indexer = suffix.startswith("self_attn.indexer.")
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


def _write_indexer_metadata(
    writer: GGUFv3Writer,
    arch: str,
    idx_cfg: Mapping[str, Any],
    *,
    default_top_k: int = 4096,
    indexer_type: GGMLType = GGMLType.F16,
) -> None:
    """Write ``llama.cpp``-standard ``{arch}.attention.indexer.*`` GGUF metadata keys."""
    writer.add_uint32(
        f"{arch}.attention.indexer.head_count",
        int(idx_cfg.get("num_indexer_q_heads", 8)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.head_count_kv",
        int(idx_cfg.get("num_indexer_kv_heads", 2)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.key_length",
        int(idx_cfg.get("indexer_head_dim", 128)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.top_k",
        int(idx_cfg.get("top_k", default_top_k)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.page_size",
        int(idx_cfg.get("page_size", 16)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.subblock_size",
        int(idx_cfg.get("subblock_size", 4)),
    )
    writer.add_uint32(
        f"{arch}.attention.indexer.q_tile_size",
        int(idx_cfg.get("q_tile_size", 16)),
    )
    writer.add_bool(
        f"{arch}.attention.indexer.use_rope",
        bool(idx_cfg.get("use_rope", False)),
    )
    writer.add_bool(
        f"{arch}.attention.indexer.enable_cmp",
        bool(idx_cfg.get("enable_cmp", False)),
    )
    writer.add_string(
        f"{arch}.attention.indexer.summary_kv_mode",
        str(idx_cfg.get("summary_kv_mode", "nvfp4")),
    )
    # Effective `(1 + w)` scale is folded into F32 `blk.{bid}.indexer.{q_norm,k_norm}.weight`:
    writer.add_bool(f"{arch}.attention.indexer.norm_unit_offset", False)
    writer.add_string(
        f"{arch}.attention.indexer.precision",
        indexer_type.name.lower(),
    )
    writer.add_string(
        f"{arch}.attention.indexer.quantize_keep_regex",
        r"blk\.\d+\.indexer\.",
    )
    layers = [
        int(x)
        for x in idx_cfg.get("global_nope_layers", list(GLOBAL_NOPE_LAYER_INDICES))
    ]
    writer.add_uint32_array(f"{arch}.attention.indexer.layer_indices", layers)


def export_merged_model_to_gguf(
    merged_model_dir: str | Path,
    output_gguf_path: str | Path,
    *,
    arch: str = "muse_glimmer",
    out_type: str | GGMLType = GGMLType.BF16,
    indexer_type: str | GGMLType = GGMLType.F16,
    default_top_k: int = 4096,
    model_name: str = "Muse-Glimmer-1.5-30B-HNSAR-v3",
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

    for shard_name, keys in sorted(by_shard.items()):
        shard_path = src_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for hf_k in keys:
                gguf_name, is_indexer, is_unit_offset_norm = map_hf_tensor_name_to_gguf(hf_k)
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


def export_standalone_indexer_gguf(
    indexer_path: str | Path,
    output_gguf_path: str | Path,
    *,
    lora_path: str | Path | None = None,
    arch: str = "muse_glimmer",
    indexer_type: str | GGMLType = GGMLType.F16,
    default_top_k: int = 4096,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """Export a compact standalone Indexer (+ optional LoRA) companion GGUF v3 file."""
    ip = Path(indexer_path)
    if not ip.is_file():
        raise FileNotFoundError(f"Indexer safetensors not found: {ip}")
    out_gguf = assert_not_inside_readonly_models(output_gguf_path)
    resolved_idx_type = parse_ggml_type(indexer_type)

    idx_tensors: dict[str, torch.Tensor] = {}
    idx_meta: dict[str, str] = {}
    with safe_open(str(ip), framework="pt", device="cpu") as sf:
        if sf.metadata() is not None:
            idx_meta = dict(sf.metadata())
        all_keys = list(sf.keys())
        key_set = set(all_keys)
        for k in all_keys:
            if k.endswith(".weight_scale"):
                continue
            if ".indexer." in k:
                t = sf.get_tensor(k)
                scale_k = f"{k}_scale"
                if t.dtype == torch.float8_e4m3fn and scale_k in key_set:
                    t = dequantize_fp8_e4m3_per_vector(
                        t, sf.get_tensor(scale_k), out_dtype=torch.bfloat16
                    )
                idx_tensors[k] = t

    h_kv = int(idx_meta.get("num_kv_heads", 2))
    h_q_per_kv = int(idx_meta.get("num_indexer_q_heads_per_kv", 4))
    idx_cfg = {
        "num_indexer_kv_heads": h_kv,
        "num_indexer_q_heads": h_kv * h_q_per_kv,
        "indexer_head_dim": int(idx_meta.get("indexer_head_dim", 128)),
        "page_size": int(idx_meta.get("page_size", 16)),
        "subblock_size": int(idx_meta.get("subblock_size", 4)),
        "q_tile_size": int(idx_meta.get("q_tile_size", 16)),
        "use_rope": False,
        "enable_cmp": False,
        "summary_kv_mode": str(idx_meta.get("summary_kv_mode", "nvfp4")),
        "global_nope_layers": json.loads(
            idx_meta.get("global_layer_indices", json.dumps(list(GLOBAL_NOPE_LAYER_INDICES)))
        ),
    }

    writer = GGUFv3Writer(alignment=alignment)
    writer.add_string("general.architecture", arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "sparse_indexer")
    writer.add_string("general.name", "Muse-Glimmer-1.5-30B-Phase3-NoPE-Indexer")
    writer.add_uint32("general.file_type", _GENERAL_FILE_TYPE_BY_GGML[resolved_idx_type])
    _write_indexer_metadata(
        writer,
        arch=arch,
        idx_cfg=idx_cfg,
        default_top_k=default_top_k,
        indexer_type=resolved_idx_type,
    )

    for hf_k, t in sorted(idx_tensors.items()):
        gguf_name, is_indexer, is_unit_offset_norm = map_hf_tensor_name_to_gguf(hf_k)
        if gguf_name is None or not is_indexer:
            continue
        gt = _resolve_tensor_ggml_type(
            gguf_name,
            tuple(int(d) for d in t.shape),
            is_indexer=True,
            out_type=resolved_idx_type,
            indexer_type=resolved_idx_type,
        )
        t_final = (1.0 + t.float()).contiguous() if is_unit_offset_norm else t
        writer.add_tensor(gguf_name, t_final.shape, gt, lambda x=t_final: x)

    lora_tensors_count = 0
    if lora_path is not None and str(lora_path).strip():
        lp = Path(lora_path)
        if not lp.is_file():
            raise FileNotFoundError(f"LoRA safetensors not found: {lp}")
        with safe_open(str(lp), framework="pt", device="cpu") as sf:
            lmeta = sf.metadata() or {}
            writer.add_float32("adapter.lora.alpha", float(lmeta.get("alpha", 32.0)))
            writer.add_uint32("adapter.lora.rank", int(lmeta.get("rank", 16)))
            for lk in sorted(sf.keys()):
                parts = lk.split(".")
                if len(parts) == 5 and parts[0] == "layers" and parts[2] == "self_attn":
                    bid = int(parts[1])
                    base_g = _BASE_LAYER_SUFFIX_TO_GGUF.get(f"self_attn.{parts[3]}.weight")
                    if base_g is None:
                        continue
                    ab = "lora_a" if parts[4] == "lora_A" else "lora_b"
                    t_l = sf.get_tensor(lk)
                    g_l_name = f"blk.{bid}.{base_g}.{ab}"
                    writer.add_tensor(
                        g_l_name, t_l.shape, GGMLType.F16, lambda x=t_l: x
                    )
                    lora_tensors_count += 1

    stats = writer.write(out_gguf)
    stats.update(
        {
            "arch": arch,
            "indexer_type": resolved_idx_type.name.lower(),
            "lora_tensors_included": lora_tensors_count,
        }
    )
    return stats
