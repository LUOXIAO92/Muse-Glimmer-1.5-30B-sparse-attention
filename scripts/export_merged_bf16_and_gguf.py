#!/usr/bin/env python3
"""One-click CLI for Community Quantized GGUF Fusion, Frozen BF16 Packaging, & GGUF v3 Export.

Subcommands:
  * ``inject-gguf``: Zero-dequantization, zero-BF16-intermediate binary streaming fusion of the
    13-layer ``NoPE-Indexer`` directly into ANY pre-quantized community GGUF v3 file (single
    ``.gguf`` or multi-shard split ``*-00001-of-0000N.gguf``, e.g. ``GSQ-RCO-IQ3_S``, Unsloth
    ``UD-Q4_K_XL`` / ``IQ4_XS``, ``Q4_K_M``, ``MXFP4``, or custom quant IDs).
  * ``merge-bf16``: Zero-copy links frozen BF16 base shards (strictly read-only!), embeds the
    13-layer ``NoPE-Indexer`` ``self_attn.indexer.*`` tensors into ``model-sparse-indexer.safetensors``,
    updates ``model.safetensors.index.json``, and writes ``sparse_indexer_config`` into ``config.json``.
  * ``export-gguf``: Streams a packaged BF16 HF directory into a standards-compliant GGUF v3 binary
    with ``{arch}.attention.indexer.*`` metadata and high-precision ``blk.{bid}.indexer.*`` tensors.
  * ``export-standalone-gguf``: Packs a compact standalone ``NoPE-Indexer`` companion GGUF v3 file.
  * ``verify-gguf``: Parses and verifies GGUF v3 header, metadata keys, backbone quant histogram,
    and ``NoPE-Indexer`` tensor specs across all official (`0..39`) and custom GGML quant IDs.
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
    DEFAULT_GITHUB_REPO_URL,
    DEFAULT_HF_RELEASE_REPO_ID,
    export_merged_model_to_gguf,
    export_standalone_indexer_gguf,
    inject_indexer_into_quantized_gguf,
    merge_bf16_checkpoint,
    prepare_hf_release_bundle,
    read_gguf_v3,
)
from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BF16_MODEL_PATH,
)

_INDEXER_PATH_HELP = (
    "Explicit NoPE-Indexer weight source (required): HuggingFace repo_id "
    f"(e.g. {DEFAULT_HF_RELEASE_REPO_ID}, auto-resolving nope_indexer_bf16.safetensors first), "
    "local .safetensors (e.g. ./nope_indexer_bf16.safetensors or ./nope_indexer_fp8.safetensors), "
    "standalone companion .gguf (e.g. ./nope_indexer_f16.gguf), or local HuggingFace directory."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click community quantized GGUF fusion, BF16 packaging, GGUF v3 & HuggingFace release exporter."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inj = sub.add_parser(
        "inject-gguf",
        help=(
            "Zero-dequant one-click streaming fusion of NoPE-Indexer directly into any "
            "community quantized GGUF v3 (single file or *-00001-of-0000N.gguf split shards)."
        ),
    )
    p_inj.add_argument(
        "--input-gguf",
        type=str,
        required=True,
        help="Input community quantized .gguf path (or shard 1 / glob of a split GGUF).",
    )
    p_inj.add_argument(
        "--output-gguf",
        type=str,
        required=True,
        help="Output unified .gguf path with embedded NoPE-Indexer tensors & metadata.",
    )
    p_inj.add_argument(
        "--indexer-path",
        type=str,
        required=True,
        help=_INDEXER_PATH_HELP,
    )
    p_inj.add_argument(
        "--arch",
        type=str,
        default="auto",
        help="Architecture prefix for {arch}.attention.indexer.* ('auto' reads general.architecture).",
    )
    p_inj.add_argument(
        "--indexer-type",
        type=str,
        default="f16",
        choices=("f16", "q8_0", "bf16", "f32"),
        help="GGML precision for 2D/3D NoPE-Indexer weights (1D norms always F32; default: f16).",
    )
    p_inj.add_argument(
        "--top-k",
        type=int,
        default=4096,
        help="Default active sparse token budget recorded in GGUF metadata (default: 4096).",
    )
    p_inj.add_argument(
        "--include-background-summary",
        action="store_true",
        help="Also embed 13-layer Background Summary tensors under blk.{bid}.indexer.bg_summary.*.",
    )
    p_inj.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional general.name override (defaults to preserving the input GGUF general.name).",
    )
    p_inj.add_argument(
        "--no-overwrite-indexer",
        action="store_true",
        help="Refuse injection if the input GGUF already contains blk.*.indexer.* tensors.",
    )

    p_merge = sub.add_parser(
        "merge-bf16",
        help="Bundle frozen BF16 base shards with the 13-layer NoPE-Indexer companion shard.",
    )
    p_merge.add_argument("--base-model-dir", type=str, default=DEFAULT_BF16_MODEL_PATH)
    p_merge.add_argument("--output-dir", type=str, required=True)
    p_merge.add_argument(
        "--indexer-path",
        type=str,
        required=True,
        help=_INDEXER_PATH_HELP,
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
        "--indexer-type", type=str, default="f16", choices=("f16", "q8_0", "bf16", "f32")
    )
    p_gguf.add_argument("--top-k", type=int, default=4096)
    p_gguf.add_argument("--model-name", type=str, default="Muse-Glimmer-1.5-30B-NoPE-Indexer")

    p_comp = sub.add_parser(
        "export-standalone-gguf",
        help="Export compact standalone NoPE-Indexer companion GGUF v3.",
    )
    p_comp.add_argument(
        "--indexer-path",
        type=str,
        required=True,
        help=_INDEXER_PATH_HELP,
    )
    p_comp.add_argument("--output-gguf", type=str, required=True)
    p_comp.add_argument("--arch", type=str, default="muse_glimmer")
    p_comp.add_argument(
        "--indexer-type", type=str, default="f16", choices=("f16", "q8_0", "bf16", "f32")
    )
    p_comp.add_argument("--top-k", type=int, default=4096)
    p_comp.add_argument(
        "--include-background-summary",
        action="store_true",
        help="Also include 13-layer Background Summary tensors in the companion GGUF.",
    )

    p_hf = sub.add_parser(
        "prepare-hf-release",
        help=(
            "Build a ready-to-upload HuggingFace repository bundle "
            "(safetensors + f16/q8_0 standalone GGUFs + benchmark charts + LICENSE + Model Card)."
        ),
    )
    p_hf.add_argument(
        "--indexer-path",
        type=str,
        required=True,
        help=_INDEXER_PATH_HELP,
    )
    p_hf.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Target directory for the HuggingFace release bundle (e.g. ./exports/hf-nope-indexer).",
    )
    p_hf.add_argument(
        "--hf-repo-id",
        type=str,
        default=DEFAULT_HF_RELEASE_REPO_ID,
        help=f"HuggingFace repo_id shown in Model Card usage examples (default: {DEFAULT_HF_RELEASE_REPO_ID}).",
    )
    p_hf.add_argument(
        "--github-repo-url",
        type=str,
        default=DEFAULT_GITHUB_REPO_URL,
        help="GitHub repository URL linked in the generated HuggingFace Model Card.",
    )
    p_hf.add_argument("--arch", type=str, default="muse_glimmer")
    p_hf.add_argument("--top-k", type=int, default=4096)

    p_ver = sub.add_parser("verify-gguf", help="Inspect & validate any GGUF v3 file.")
    p_ver.add_argument("--gguf-path", type=str, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inject-gguf":
        res = inject_indexer_into_quantized_gguf(
            input_gguf_path=args.input_gguf,
            output_gguf_path=args.output_gguf,
            indexer_path=args.indexer_path,
            arch=args.arch,
            indexer_type=args.indexer_type,
            default_top_k=int(args.top_k),
            include_background_summary=bool(args.include_background_summary),
            overwrite_indexer=not bool(args.no_overwrite_indexer),
            model_name=args.model_name,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "merge-bf16":
        res = merge_bf16_checkpoint(
            base_model_dir=args.base_model_dir,
            output_dir=args.output_dir,
            indexer_path=args.indexer_path,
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
            include_background_summary=bool(args.include_background_summary),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "prepare-hf-release":
        res = prepare_hf_release_bundle(
            indexer_path=args.indexer_path,
            output_dir=args.output_dir,
            hf_repo_id=args.hf_repo_id,
            github_repo_url=args.github_repo_url,
            default_top_k=int(args.top_k),
            arch=args.arch,
        )
        print(json.dumps(res, indent=2))
        return 0

    parsed = read_gguf_v3(args.gguf_path, load_tensors=False)
    idx_tensors = sorted(k for k in parsed.tensor_specs if ".indexer." in k)
    backbone_hist: dict[str, int] = {}
    for k, spec in parsed.tensor_specs.items():
        if ".indexer." in k:
            continue
        tname = spec.ggml_type_name
        backbone_hist[tname] = backbone_hist.get(tname, 0) + 1
    backbone_hist_sorted = dict(sorted(backbone_hist.items()))

    summary = {
        "gguf_version": parsed.version,
        "alignment": parsed.alignment,
        "general_architecture": parsed.metadata.get("general.architecture"),
        "tensor_count": len(parsed.tensor_specs),
        "backbone_tensor_count": len(parsed.tensor_specs) - len(idx_tensors),
        "metadata_kv_count": len(parsed.metadata),
        "backbone_ggml_type_counts": backbone_hist_sorted,
        "backbone_tensor_type_histogram": backbone_hist_sorted,
        "indexer_tensor_count": len(idx_tensors),
        "indexer_metadata": {
            k: v for k, v in sorted(parsed.metadata.items()) if "indexer" in k
        },
        "sample_indexer_tensors": {
            k: {
                "shape": list(parsed.tensor_specs[k].pt_shape),
                "ggml_type": parsed.tensor_specs[k].ggml_type_name,
            }
            for k in idx_tensors[:10]
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
