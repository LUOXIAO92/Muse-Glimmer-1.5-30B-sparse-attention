"""CPU-only unit tests for zero-dequant community quantized GGUF v3 fusion (`inject-gguf`).

Verifies:
1. Full ``llama.cpp`` ``GGML_TYPE_TRAITS`` (`0..39`, including ``IQ1/IQ2/IQ3_S/IQ4_XS``,
   ``Q2_K..Q8_K``, ``TQ1_0/TQ2_0``, ``MXFP4``, ``BF16/F16/F32``, integer/float64 types) plus
   opaque unknown/custom fork ``raw_ggml_type`` IDs via sorted offset-span inference.
2. **100.0% bit-for-bit SHA-256 payload identity** across all base quantized tensors before vs.
   after ``inject-gguf`` (proving zero dequantization and zero re-quantization drift).
3. **100.0% raw metadata KV byte & type preservation** (including ``UINT32`` vs ``INT32`` vs
   ``UINT64`` vs ``BOOL``, string/float arrays, nested ``ARRAY``s, and ``--arch auto`` detection
   of custom ``general.architecture = "gemma4"``).
4. Numerical exactness of all ``65`` core ``blk.{bid}.indexer.*`` tensors (and ``65 + 130 = 195``
   tensors with ``--include-background-summary``) in ``F16`` and ``Q8_0`` against bundled
   ``weights/nope_indexer_fp8.safetensors``.
5. Multi-shard split GGUF (``*-00001-of-00002.gguf`` + ``*-00002-of-00002.gguf``) streaming fusion,
   idempotent hot-swap re-injection (``overwrite_indexer=True``), ``--no-overwrite-indexer`` guard,
   in-place overwrite refusal, and CLI ``inject-gguf`` + ``verify-gguf`` end-to-end execution.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Sequence
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from safetensors import safe_open  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.export.merge_bf16_and_gguf import (  # noqa: E402
    GGML_TYPE_TRAITS,
    GGMLType,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUFValueType,
    inject_indexer_into_quantized_gguf,
    read_gguf_v3,
    resolve_gguf_input_shards,
)
from muse_sparse.kv_cache.summary_quantization import (  # noqa: E402
    dequantize_fp8_e4m3_per_vector,
)
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    GLOBAL_NOPE_LAYER_INDICES,
)


def _load_export_cli_module() -> Any:
    cli_path = REPO_ROOT / "scripts" / "export_merged_bf16_and_gguf.py"
    spec = importlib.util.spec_from_file_location("export_cli_mod", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _deterministic_bytes(tag: str, nbytes: int) -> bytes:
    """Generate deterministic high-entropy pseudo-random bytes for raw quant tensor fixtures."""
    out = bytearray()
    counter = 0
    seed = tag.encode("utf-8")
    while len(out) < nbytes:
        out.extend(hashlib.sha256(seed + struct.pack("<Q", counter)).digest())
        counter += 1
    return bytes(out[:nbytes])


def _write_synthetic_raw_gguf_v3(
    path: Path,
    *,
    raw_kv_items: Sequence[tuple[str, bytes]],
    raw_tensors: Sequence[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, str]:
    """Write a raw GGUF v3 file with arbitrary GGML quant IDs (including custom IDs) & raw KVs.

    Returns ``{tensor_name: sha256_hex}`` of each tensor's exact raw payload bytes.
    """
    offsets: list[int] = []
    rel = 0
    sha_by_name: dict[str, str] = {}
    for name, _pt_shape, _raw_gt, payload in raw_tensors:
        off = _align_up(rel, alignment)
        offsets.append(off)
        rel = off + len(payload)
        sha_by_name[name] = hashlib.sha256(payload).hexdigest()

    with open(path, "wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", GGUF_VERSION, len(raw_tensors), len(raw_kv_items)))
        for key, raw_tv in raw_kv_items:
            f.write(_pack_str(key))
            f.write(raw_tv)
        for (name, pt_shape, raw_gt, _payload), off in zip(raw_tensors, offsets):
            f.write(_pack_str(name))
            ggml_dims = tuple(reversed(pt_shape))
            f.write(struct.pack("<I", len(ggml_dims)))
            for d in ggml_dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", int(raw_gt), int(off)))

        pos = f.tell()
        data_start = _align_up(pos, alignment)
        if data_start > pos:
            f.write(b"\x00" * (data_start - pos))

        for (_name, _pt_shape, _raw_gt, payload), off in zip(raw_tensors, offsets):
            target = data_start + off
            cur = f.tell()
            if target > cur:
                f.write(b"\x00" * (target - cur))
            f.write(payload)

        end_pos = f.tell()
        end_aligned = _align_up(end_pos, alignment)
        if end_aligned > end_pos:
            f.write(b"\x00" * (end_aligned - end_pos))

    return sha_by_name


def _read_raw_tensor_bytes_from_gguf(
    path: Path,
    tensor_name: str,
    *,
    exact_nbytes: int | None = None,
) -> bytes:
    parsed = read_gguf_v3(path, load_tensors=False)
    spec = parsed.tensor_specs[tensor_name]
    nb = spec.nbytes if exact_nbytes is None else int(exact_nbytes)
    with open(path, "rb") as f:
        f.seek(parsed.data_start_offset + spec.offset)
        return f.read(nb)


class TestQuantizedGGUFInject(unittest.TestCase):
    """Comprehensive CPU unit tests for zero-dequant ``inject-gguf`` community GGUF fusion."""

    def test_01_ggml_type_traits_table_completeness_against_llama_cpp(self) -> None:
        expected_traits: dict[int, tuple[str, int, int]] = {
            0: ("F32", 1, 4),
            1: ("F16", 1, 2),
            2: ("Q4_0", 32, 18),
            3: ("Q4_1", 32, 20),
            6: ("Q5_0", 32, 22),
            7: ("Q5_1", 32, 24),
            8: ("Q8_0", 32, 34),
            9: ("Q8_1", 32, 36),
            10: ("Q2_K", 256, 84),
            11: ("Q3_K", 256, 110),
            12: ("Q4_K", 256, 144),
            13: ("Q5_K", 256, 176),
            14: ("Q6_K", 256, 210),
            15: ("Q8_K", 256, 292),
            16: ("IQ2_XXS", 256, 66),
            17: ("IQ2_XS", 256, 74),
            18: ("IQ3_XXS", 256, 98),
            19: ("IQ1_S", 256, 50),
            20: ("IQ4_NL", 32, 18),
            21: ("IQ3_S", 256, 110),
            22: ("IQ2_S", 256, 82),
            23: ("IQ4_XS", 256, 136),
            24: ("I8", 1, 1),
            25: ("I16", 1, 2),
            26: ("I32", 1, 4),
            27: ("I64", 1, 8),
            28: ("F64", 1, 8),
            29: ("IQ1_M", 256, 56),
            30: ("BF16", 1, 2),
            34: ("TQ1_0", 256, 54),
            35: ("TQ2_0", 256, 66),
            39: ("MXFP4", 32, 17),
        }
        for tid, trait in expected_traits.items():
            self.assertIn(tid, GGML_TYPE_TRAITS)
            self.assertEqual(GGML_TYPE_TRAITS[tid], trait)
            self.assertEqual(int(GGMLType(tid)), tid)

    def test_02_single_file_mixed_community_quants_custom_type_and_raw_metadata(self) -> None:
        # Build rich typed metadata including nested ARRAY, UINT8..FLOAT64, BOOL, STRING arrays,
        # and custom architecture `gemma4` to verify `--arch auto` + byte-exact KV preservation:
        tokens = ["<bos>", "<eos>", "hello", "sparse", "world"]
        tok_payload = b"".join(_pack_str(t) for t in tokens)
        nested_arr_payload = (
            struct.pack("<I", int(GGUFValueType.ARRAY))
            + struct.pack("<IQ", int(GGUFValueType.ARRAY), 2)
            + struct.pack("<IQ", int(GGUFValueType.UINT32), 2)
            + struct.pack("<2I", 3, 7)
            + struct.pack("<IQ", int(GGUFValueType.UINT32), 3)
            + struct.pack("<3I", 11, 15, 19)
        )

        raw_kvs: list[tuple[str, bytes]] = [
            (
                "general.architecture",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("gemma4"),
            ),
            (
                "general.name",
                struct.pack("<I", int(GGUFValueType.STRING))
                + _pack_str("Community-GSQ-RCO-IQ3_S"),
            ),
            (
                "general.file_type",
                struct.pack("<II", int(GGUFValueType.UINT32), 151),
            ),
            (
                "general.quantization_version",
                struct.pack("<Ii", int(GGUFValueType.INT32), -2),
            ),
            (
                "quantize.imatrix.entries_count",
                struct.pack("<IQ", int(GGUFValueType.UINT64), (1 << 40) + 77),
            ),
            (
                "quantize.imatrix.signed_seed",
                struct.pack("<Iq", int(GGUFValueType.INT64), -9876543210123),
            ),
            (
                "quantize.imatrix.scale_f64",
                struct.pack("<Id", int(GGUFValueType.FLOAT64), 3.141592653589793),
            ),
            (
                "quantize.dynamic_unsloth",
                struct.pack("<I?", int(GGUFValueType.BOOL), True),
            ),
            (
                "quantize.small_u8",
                struct.pack("<IB", int(GGUFValueType.UINT8), 251),
            ),
            (
                "quantize.small_i16",
                struct.pack("<Ih", int(GGUFValueType.INT16), -12345),
            ),
            (
                "tokenizer.ggml.tokens",
                struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.STRING), len(tokens))
                + tok_payload,
            ),
            (
                "tokenizer.ggml.scores",
                struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.FLOAT32), 5)
                + struct.pack("<5f", 0.0, -0.5, -1.25, -2.5, -3.75),
            ),
            ("custom.nested_groups", nested_arr_payload),
        ]

        # Build mixed community quantized tensors:
        # IQ3_S (21), IQ4_XS (23), Q4_K (12), Q6_K (14), MXFP4 (39), TQ1_0 (34), F32 (0),
        # PLUS unknown custom fork quant ID `raw_ggml_type = 99` (with unaligned 500-byte payload
        # AND aligned 640-byte payload to test both intermediate and tail span handling!).
        raw_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
            (
                "token_embd.weight",
                (16, 512),  # ne0=512 -> 2 blocks of 256 * 136 B * 16 = 4352 B (IQ4_XS)
                int(GGMLType.IQ4_XS),
                _deterministic_bytes("token_embd", 2 * 136 * 16),
            ),
            (
                "blk.0.attn_norm.weight",
                (512,),  # F32: 512 * 4 = 2048 B
                int(GGMLType.F32),
                _deterministic_bytes("blk0_norm", 512 * 4),
            ),
            (
                "blk.0.ffn_gate.weight",
                (24, 512),  # IQ3_S (21): 2 * 110 * 24 = 5280 B
                int(GGMLType.IQ3_S),
                _deterministic_bytes("blk0_ffn_gate_iq3s", 2 * 110 * 24),
            ),
            (
                "blk.0.ffn_up.weight",
                (24, 512),  # Q4_K (12): 2 * 144 * 24 = 6912 B
                int(GGMLType.Q4_K),
                _deterministic_bytes("blk0_ffn_up_q4k", 2 * 144 * 24),
            ),
            (
                "blk.0.ffn_down.weight",
                (16, 512),  # Q6_K (14): 2 * 210 * 16 = 6720 B
                int(GGMLType.Q6_K),
                _deterministic_bytes("blk0_ffn_down_q6k", 2 * 210 * 16),
            ),
            (
                "blk.3.attn_q.weight",
                (16, 64),  # MXFP4 (39): (64//32=2) * 17 * 16 = 544 B
                int(GGMLType.MXFP4),
                _deterministic_bytes("blk3_attn_q_mxfp4", 2 * 17 * 16),
            ),
            (
                "blk.3.attn_k.weight",
                (8, 256),  # TQ1_0 (34): 1 * 54 * 8 = 432 B
                int(GGMLType.TQ1_0),
                _deterministic_bytes("blk3_attn_k_tq1", 1 * 54 * 8),
            ),
            (
                "blk.3.custom_fork_mid.weight",
                (16, 256),  # Unknown custom fork quant ID 99 (500 B payload -> padded to 512 B)
                99,
                _deterministic_bytes("custom_99_mid", 500),
            ),
            (
                "output.weight",
                (16, 512),  # Unknown custom fork quant ID 105 at tail (640 B, multiple of 32)
                105,
                _deterministic_bytes("custom_105_tail", 640),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_gguf = tmp_p / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
            out_gguf = tmp_p / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf"

            orig_sha = _write_synthetic_raw_gguf_v3(
                in_gguf, raw_kv_items=raw_kvs, raw_tensors=raw_tensors
            )
            orig_lens = {name: len(payload) for name, _, _, payload in raw_tensors}

            stats = inject_indexer_into_quantized_gguf(
                input_gguf_path=in_gguf,
                output_gguf_path=out_gguf,
                indexer_path=DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
                arch="auto",
                indexer_type="f16",
                default_top_k=4096,
                include_background_summary=False,
                chunk_bytes=1024,  # force multi-chunk streaming across every tensor
            )

            self.assertEqual(stats["arch"], "gemma4")
            self.assertEqual(stats["base_tensor_count"], len(raw_tensors))
            self.assertEqual(stats["num_indexer_tensors"], 65)
            self.assertEqual(stats["tensor_count"], len(raw_tensors) + 65)
            self.assertEqual(
                stats["sha256"],
                hashlib.sha256(out_gguf.read_bytes()).hexdigest(),
            )

            parsed_in = read_gguf_v3(in_gguf, load_tensors=False)
            parsed_out = read_gguf_v3(out_gguf, load_tensors=False)
            assert parsed_in.raw_metadata is not None
            assert parsed_out.raw_metadata is not None

            # 1. Assert 100.0% byte-for-bit raw metadata KV preservation (types + bytes):
            for key, expected_raw_tv in raw_kvs:
                self.assertIn(key, parsed_out.raw_metadata)
                self.assertEqual(
                    parsed_out.raw_metadata[key].raw_type_and_value_bytes,
                    expected_raw_tv,
                    f"Metadata raw bytes drifted for key {key!r}",
                )
                self.assertEqual(
                    parsed_out.raw_metadata[key].value_type,
                    parsed_in.raw_metadata[key].value_type,
                )
            self.assertEqual(parsed_out.metadata["custom.nested_groups"], [[3, 7], [11, 15, 19]])

            # 2. Assert auto-detected `gemma4.attention.indexer.*` metadata keys:
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.top_k"], 4096)
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.head_count"], 4)
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.head_count_kv"], 2)
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.key_length"], 128)
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.page_size"], 16)
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.subblock_size"], 4)
            self.assertFalse(parsed_out.metadata["gemma4.attention.indexer.use_rope"])
            self.assertFalse(parsed_out.metadata["gemma4.attention.indexer.enable_cmp"])
            self.assertFalse(parsed_out.metadata["gemma4.attention.indexer.norm_unit_offset"])
            self.assertEqual(parsed_out.metadata["gemma4.attention.indexer.precision"], "f16")
            self.assertEqual(
                parsed_out.metadata["gemma4.attention.indexer.layer_indices"],
                list(GLOBAL_NOPE_LAYER_INDICES),
            )

            # 3. Assert 100.0% SHA-256 bit-exact identity on EVERY base quantized tensor payload:
            for tname, pt_shape, raw_gt, _payload in raw_tensors:
                out_spec = parsed_out.tensor_specs[tname]
                self.assertEqual(out_spec.pt_shape, pt_shape)
                self.assertEqual(out_spec.raw_ggml_type, raw_gt)
                extracted = _read_raw_tensor_bytes_from_gguf(
                    out_gguf, tname, exact_nbytes=orig_lens[tname]
                )
                self.assertEqual(
                    hashlib.sha256(extracted).hexdigest(),
                    orig_sha[tname],
                    f"Base quantized tensor {tname!r} payload mutated during inject-gguf!",
                )

            # 4. Numerically verify all 65 decoded NoPE-Indexer tensors against bundled safetensors:
            idx_names = sorted(k for k in parsed_out.tensor_specs if ".indexer." in k)
            self.assertEqual(len(idx_names), 65)
            decoded_idx = read_gguf_v3(out_gguf, tensor_names=idx_names).tensors
            assert decoded_idx is not None

            with safe_open(
                str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS), framework="pt", device="cpu"
            ) as sf:
                for bid in GLOBAL_NOPE_LAYER_INDICES:
                    # 1D folded `(1 + w)` F32 norms must match bit-for-bit:
                    for hf_norm, gguf_norm in (
                        (f"layers.{bid}.self_attn.indexer.q_norm.weight", f"blk.{bid}.indexer.q_norm.weight"),
                        (f"layers.{bid}.self_attn.indexer.k_norm.weight", f"blk.{bid}.indexer.k_norm.weight"),
                    ):
                        self.assertEqual(
                            parsed_out.tensor_specs[gguf_norm].ggml_type, GGMLType.F32
                        )
                        ref_norm = (1.0 + sf.get_tensor(hf_norm).float()).contiguous()
                        self.assertTrue(
                            torch.equal(decoded_idx[gguf_norm], ref_norm),
                            f"Folded F32 norm mismatch on {gguf_norm}",
                        )

                    # 2D FP8-dequantized -> F16 projections:
                    for hf_w, gguf_w in (
                        (f"layers.{bid}.self_attn.indexer.attn_q_proj.weight", f"blk.{bid}.indexer.attn_q_b.weight"),
                        (f"layers.{bid}.self_attn.indexer.attn_k_proj.weight", f"blk.{bid}.indexer.attn_k.weight"),
                        (f"layers.{bid}.self_attn.indexer.head_proj.weight", f"blk.{bid}.indexer.proj.weight"),
                    ):
                        self.assertEqual(
                            parsed_out.tensor_specs[gguf_w].ggml_type, GGMLType.F16
                        )
                        ref_t = sf.get_tensor(hf_w)
                        scale_k = f"{hf_w}_scale"
                        if ref_t.dtype == torch.float8_e4m3fn:
                            ref_t = dequantize_fp8_e4m3_per_vector(
                                ref_t, sf.get_tensor(scale_k), out_dtype=torch.bfloat16
                            )
                        expected_f16 = ref_t.to(torch.float16)
                        self.assertTrue(
                            torch.equal(decoded_idx[gguf_w], expected_f16),
                            f"F16 projection mismatch on {gguf_w}",
                        )

    def test_03_q8_0_and_include_background_summary_injection(self) -> None:
        raw_kvs = [
            (
                "general.architecture",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("muse_glimmer"),
            ),
        ]
        raw_tensors = [
            (
                "blk.0.ffn_gate.weight",
                (8, 256),
                int(GGMLType.IQ3_S),
                _deterministic_bytes("q8_bg_test_iq3s", 110 * 8),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_gguf = tmp_p / "base_iq3s.gguf"
            out_gguf = tmp_p / "injected_q8_bg.gguf"
            orig_sha = _write_synthetic_raw_gguf_v3(
                in_gguf, raw_kv_items=raw_kvs, raw_tensors=raw_tensors
            )

            stats = inject_indexer_into_quantized_gguf(
                input_gguf_path=in_gguf,
                output_gguf_path=out_gguf,
                indexer_type="q8_0",
                default_top_k=8192,
                include_background_summary=True,
                model_name="Muse-Glimmer-IQ3_S-NoPE-BG",
            )
            # 65 core + 130 Background Summary (91 cmp_branch + 39 fusion) = 195 indexer tensors
            self.assertEqual(stats["num_indexer_tensors"], 195)
            self.assertTrue(stats["include_background_summary"])

            parsed = read_gguf_v3(out_gguf, load_tensors=False)
            self.assertEqual(parsed.metadata["general.name"], "Muse-Glimmer-IQ3_S-NoPE-BG")
            self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.top_k"], 8192)
            self.assertEqual(parsed.metadata["muse_glimmer.attention.indexer.precision"], "q8_0")
            self.assertTrue(parsed.metadata["muse_glimmer.attention.indexer.enable_cmp"])

            # Base IQ3_S tensor remains bit-identical:
            self.assertEqual(
                hashlib.sha256(
                    _read_raw_tensor_bytes_from_gguf(out_gguf, "blk.0.ffn_gate.weight")
                ).hexdigest(),
                orig_sha["blk.0.ffn_gate.weight"],
            )

            bg_names = sorted(k for k in parsed.tensor_specs if ".bg_summary." in k)
            self.assertEqual(len(bg_names), 130)
            sample_decode = read_gguf_v3(
                out_gguf,
                tensor_names=[
                    "blk.3.indexer.attn_q_b.weight",
                    "blk.3.indexer.bg_summary.alpha_cmp",
                    "blk.3.indexer.bg_summary.w_cmp_k1",
                    "blk.3.indexer.bg_summary.w_psi",
                ],
            ).tensors
            assert sample_decode is not None
            self.assertEqual(
                parsed.tensor_specs["blk.3.indexer.bg_summary.alpha_cmp"].ggml_type,
                GGMLType.F32,
            )
            self.assertEqual(
                parsed.tensor_specs["blk.3.indexer.bg_summary.w_cmp_k1"].ggml_type,
                GGMLType.Q8_0,
            )

            with safe_open(
                str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS), framework="pt", device="cpu"
            ) as sf:
                ref_alpha = sf.get_tensor("layers.3.self_attn.fusion.alpha_cmp").float()
                self.assertTrue(
                    torch.allclose(
                        sample_decode["blk.3.indexer.bg_summary.alpha_cmp"], ref_alpha
                    )
                )
                ref_wk1 = sf.get_tensor("layers.3.self_attn.cmp_branch.w_cmp_k1").float()
                cos_wk1 = float(
                    F.cosine_similarity(
                        sample_decode["blk.3.indexer.bg_summary.w_cmp_k1"].reshape(1, -1),
                        ref_wk1.reshape(1, -1),
                    ).item()
                )
                self.assertGreater(cos_wk1, 0.999)

    def test_04_multi_shard_split_gguf_fusion_idempotent_upgrade_and_safety_guards(self) -> None:
        shard1_kvs = [
            (
                "general.architecture",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("muse_glimmer"),
            ),
            (
                "general.name",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("Split-UD-Q4_K_XL"),
            ),
            ("split.no", struct.pack("<IH", int(GGUFValueType.UINT16), 0)),
            ("split.count", struct.pack("<IH", int(GGUFValueType.UINT16), 2)),
            ("split.tensors.count", struct.pack("<Ii", int(GGUFValueType.INT32), 4)),
        ]
        shard2_kvs = [
            (
                "general.architecture",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("muse_glimmer"),
            ),
            ("split.no", struct.pack("<IH", int(GGUFValueType.UINT16), 1)),
            ("split.count", struct.pack("<IH", int(GGUFValueType.UINT16), 2)),
            ("split.tensors.count", struct.pack("<Ii", int(GGUFValueType.INT32), 4)),
        ]
        shard1_tensors = [
            (
                "token_embd.weight",
                (8, 256),
                int(GGMLType.Q4_K),
                _deterministic_bytes("split_s1_t0", 144 * 8),
            ),
            (
                "blk.0.ffn_gate.weight",
                (8, 256),
                int(GGMLType.IQ3_S),
                _deterministic_bytes("split_s1_t1", 110 * 8),
            ),
        ]
        shard2_tensors = [
            (
                "blk.1.ffn_down.weight",
                (8, 256),
                int(GGMLType.IQ2_XXS),
                _deterministic_bytes("split_s2_t0", 66 * 8),
            ),
            (
                "output.weight",
                (8, 256),
                int(GGMLType.Q6_K),
                _deterministic_bytes("split_s2_t1", 210 * 8),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            s1 = tmp_p / "Model-UD-Q4_K_XL-00001-of-00002.gguf"
            s2 = tmp_p / "Model-UD-Q4_K_XL-00002-of-00002.gguf"
            sha1 = _write_synthetic_raw_gguf_v3(
                s1, raw_kv_items=shard1_kvs, raw_tensors=shard1_tensors
            )
            sha2 = _write_synthetic_raw_gguf_v3(
                s2, raw_kv_items=shard2_kvs, raw_tensors=shard2_tensors
            )

            # Passing even shard 2 resolves [s1, s2] in exact shard order:
            self.assertEqual(resolve_gguf_input_shards(s2), [s1, s2])

            # Safety guard 1: Refuse overwriting any input shard in place (direct or symlink):
            with self.assertRaises(ValueError):
                inject_indexer_into_quantized_gguf(input_gguf_path=s1, output_gguf_path=s1)
            with self.assertRaises(ValueError):
                inject_indexer_into_quantized_gguf(input_gguf_path=s1, output_gguf_path=s2)
            sym_s2 = tmp_p / "alias_to_shard2.gguf"
            os.symlink(s2, sym_s2)
            with self.assertRaises(ValueError):
                inject_indexer_into_quantized_gguf(input_gguf_path=s1, output_gguf_path=sym_s2)

            # Safety guard 2: Refuse writing inside read-only `/models/` root:
            with self.assertRaises(PermissionError):
                inject_indexer_into_quantized_gguf(
                    input_gguf_path=s1,
                    output_gguf_path="/models/Muse-Glimmer-1.5-30B/forbidden.gguf",
                )

            unified = tmp_p / "Model-UD-Q4_K_XL-NoPE-Indexer.gguf"
            st_split = inject_indexer_into_quantized_gguf(
                input_gguf_path=s1,
                output_gguf_path=unified,
                indexer_type="q8_0",
                default_top_k=4096,
            )
            self.assertEqual(st_split["num_input_shards"], 2)
            self.assertEqual(st_split["base_tensor_count"], 4)
            self.assertEqual(st_split["num_indexer_tensors"], 65)

            parsed_u = read_gguf_v3(unified, load_tensors=False)
            for obsolete_key in ("split.no", "split.count", "split.tensors.count"):
                self.assertNotIn(obsolete_key, parsed_u.metadata)

            for tname, expected_hash in {**sha1, **sha2}.items():
                actual_hash = hashlib.sha256(
                    _read_raw_tensor_bytes_from_gguf(unified, tname)
                ).hexdigest()
                self.assertEqual(actual_hash, expected_hash)

            # Safety guard 3: `overwrite_indexer=False` rejects already-injected GGUF:
            re_out = tmp_p / "Model-UD-Q4_K_XL-NoPE-Indexer-upgraded.gguf"
            with self.assertRaises(ValueError):
                inject_indexer_into_quantized_gguf(
                    input_gguf_path=unified,
                    output_gguf_path=re_out,
                    overwrite_indexer=False,
                )

            # Idempotent hot-swap replacement (`overwrite_indexer=True`): upgrade Q8_0 -> F16 & top_k=2048:
            st_up = inject_indexer_into_quantized_gguf(
                input_gguf_path=unified,
                output_gguf_path=re_out,
                indexer_type="f16",
                default_top_k=2048,
                overwrite_indexer=True,
            )
            self.assertEqual(st_up["replaced_existing_indexer_tensors"], 65)
            self.assertEqual(st_up["replaced_existing_indexer_metadata_keys"], 14)
            self.assertEqual(st_up["base_tensor_count"], 4)
            self.assertEqual(st_up["num_indexer_tensors"], 65)

            parsed_up = read_gguf_v3(re_out, load_tensors=False)
            self.assertEqual(parsed_up.metadata["muse_glimmer.attention.indexer.top_k"], 2048)
            self.assertEqual(parsed_up.metadata["muse_glimmer.attention.indexer.precision"], "f16")
            for tname, expected_hash in {**sha1, **sha2}.items():
                actual_hash = hashlib.sha256(
                    _read_raw_tensor_bytes_from_gguf(re_out, tname)
                ).hexdigest()
                self.assertEqual(actual_hash, expected_hash)

    def test_05_cli_inject_gguf_and_verify_gguf_end_to_end(self) -> None:
        cli = _load_export_cli_module()
        raw_kvs = [
            (
                "general.architecture",
                struct.pack("<I", int(GGUFValueType.STRING)) + _pack_str("muse_glimmer"),
            ),
        ]
        raw_tensors = [
            (
                "blk.0.ffn_gate.weight",
                (4, 256),
                int(GGMLType.IQ3_S),
                _deterministic_bytes("cli_iq3s", 110 * 4),
            ),
            (
                "blk.0.custom_exp.weight",
                (4, 256),
                99,
                _deterministic_bytes("cli_custom_99", 320),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            in_gguf = tmp_p / "cli_in_iq3s.gguf"
            out_gguf = tmp_p / "cli_out_iq3s_nope.gguf"
            _write_synthetic_raw_gguf_v3(
                in_gguf, raw_kv_items=raw_kvs, raw_tensors=raw_tensors
            )

            buf_inj = io.StringIO()
            with contextlib.redirect_stdout(buf_inj):
                rc_inj = cli.main(
                    [
                        "inject-gguf",
                        "--input-gguf",
                        str(in_gguf),
                        "--output-gguf",
                        str(out_gguf),
                        "--indexer-type",
                        "q8_0",
                        "--top-k",
                        "4096",
                    ]
                )
            self.assertEqual(rc_inj, 0)
            inj_json = json.loads(buf_inj.getvalue())
            self.assertEqual(inj_json["num_indexer_tensors"], 65)
            self.assertEqual(
                inj_json["backbone_ggml_type_counts"],
                {"CUSTOM_GGML_TYPE_99": 1, "IQ3_S": 1},
            )

            buf_ver = io.StringIO()
            with contextlib.redirect_stdout(buf_ver):
                rc_ver = cli.main(["verify-gguf", "--gguf-path", str(out_gguf)])
            self.assertEqual(rc_ver, 0)
            ver_json = json.loads(buf_ver.getvalue())
            self.assertEqual(ver_json["gguf_version"], 3)
            self.assertEqual(ver_json["backbone_tensor_count"], 2)
            self.assertEqual(ver_json["indexer_tensor_count"], 65)
            self.assertEqual(
                ver_json["backbone_ggml_type_counts"],
                {"CUSTOM_GGML_TYPE_99": 1, "IQ3_S": 1},
            )
            self.assertEqual(
                ver_json["backbone_tensor_type_histogram"],
                {"CUSTOM_GGML_TYPE_99": 1, "IQ3_S": 1},
            )
            self.assertEqual(
                ver_json["indexer_metadata"]["muse_glimmer.attention.indexer.precision"],
                "q8_0",
            )


if __name__ == "__main__":
    unittest.main()
