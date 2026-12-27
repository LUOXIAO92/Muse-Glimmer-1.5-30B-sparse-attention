#!/usr/bin/env python3
"""One-click CLI for Frozen BF16 `NoPE-Indexer` Packaging & `llama.cpp`-Compatible GGUF v3 Export.

Subcommands:
  * ``merge-bf16``: Zero-copy links frozen BF16 base shards (strictly read-only!), embeds the
    13-layer ``NoPE-Indexer`` ``self_attn.indexer.*`` tensors into ``model-sparse-indexer.safetensors``,
    updates ``model.safetensors.index.json``, and writes ``sparse_indexer_config`` into ``config.json``.
  * ``export-gguf``: Streams a packaged BF16 HF directory into a standards-compliant GGUF v3 binary
    with ``{arch}.attention.indexer.*`` metadata and high-precision ``blk.{bid}.indexer.*`` tensors.
  * ``export-standalone-gguf``: Packs a compact standalone ``NoPE-Indexer`` companion GGUF v3 file.
  * ``verify-gguf``: Parses and verifies GGUF v3 header, metadata keys, and tensor specs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.export.merge_bf16_and_gguf import (  # noqa: E402
    export_merged_model_to_gguf,
    export_standalone_indexer_gguf,
    merge_bf16_checkpoint,
    read_gguf_v3,
)
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click BF16 NoPE-Indexer packaging and GGUF v3 exporter."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser(
        "merge-bf16",
        help="Bundle frozen BF16 base shards with the 13-layer NoPE-Indexer companion shard.",
    )
    p_merge.add_argument("--base-model-dir", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_merge.add_argument("--output-dir", type=str, required=True)
    p_merge.add_argument(
        "--indexer-path", type=str, default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)
    )
    p_merge.add_argument(
        "--include-background-summary",
        action="store_true",
        help="Include optional Background Summary branch tensors in the companion shard.",
    )
    p_merge.add_argument("--copy-all-shards", action="store_true")

    p_gguf = sub.add_parser("export-gguf", help="Export packaged BF16 HF dir to GGUF v3.")
    p_gguf.add_argument("--merged-model-dir", type=str, required=True)
    p_gguf.add_argument("--output-gguf", type=str, required=True)
    p_gguf.add_argument("--arch", type=str, default="muse_glimmer")
    p_gguf.add_argument(
        "--out-type", type=str, default="bf16", choices=("bf16", "f16", "f32", "q8_0")
    )
    p_gguf.add_argument(
        "--indexer-type", type=str, default="f16", choices=("f16", "f32", "bf16", "q8_0")
    )
    p_gguf.add_argument("--top-k", type=int, default=4096)
    p_gguf.add_argument("--model-name", type=str, default="Muse-Glimmer-1.5-30B-NoPE-Indexer")

    p_comp = sub.add_parser(
        "export-standalone-gguf",
        help="Export compact standalone NoPE-Indexer companion GGUF v3.",
    )
    p_comp.add_argument(
        "--indexer-path", type=str, default=str(DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS)
    )
    p_comp.add_argument("--output-gguf", type=str, required=True)
    p_comp.add_argument("--arch", type=str, default="muse_glimmer")
    p_comp.add_argument(
        "--indexer-type", type=str, default="f16", choices=("f16", "f32", "bf16", "q8_0")
    )
    p_comp.add_argument("--top-k", type=int, default=4096)

    p_ver = sub.add_parser("verify-gguf", help="Inspect & validate a GGUF v3 file.")
    p_ver.add_argument("--gguf-path", type=str, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "merge-bf16":
        res = merge_bf16_checkpoint(
            base_model_dir=args.base_model_dir,
            output_dir=args.output_dir,
            indexer_path=args.indexer_path or None,
            include_background_summary=bool(args.include_background_summary),
            copy_all_shards=bool(args.copy_all_shards),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export-gguf":
        res = export_merged_model_to_gguf(
            merged_model_dir=args.merged_model_dir,
            output_gguf_path=args.output_gguf,
            arch=args.arch,
            out_type=args.out_type,
            indexer_type=args.indexer_type,
            default_top_k=int(args.top_k),
            model_name=args.model_name,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export-standalone-gguf":
        res = export_standalone_indexer_gguf(
            indexer_path=args.indexer_path,
            output_gguf_path=args.output_gguf,
            arch=args.arch,
            indexer_type=args.indexer_type,
            default_top_k=int(args.top_k),
        )
        print(json.dumps(res, indent=2))
        return 0

    parsed = read_gguf_v3(args.gguf_path, load_tensors=False)
    idx_tensors = sorted(k for k in parsed.tensor_specs if ".indexer." in k)
    summary = {
        "gguf_version": parsed.version,
        "alignment": parsed.alignment,
        "tensor_count": len(parsed.tensor_specs),
        "metadata_kv_count": len(parsed.metadata),
        "indexer_tensor_count": len(idx_tensors),
        "indexer_metadata": {
            k: v for k, v in sorted(parsed.metadata.items()) if "indexer" in k
        },
        "sample_indexer_tensors": {
            k: {
                "shape": list(parsed.tensor_specs[k].pt_shape),
                "ggml_type": parsed.tensor_specs[k].ggml_type.name,
            }
            for k in idx_tensors[:10]
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
