# `NoPE-Indexer` Configuration, vLLM Docker Serving, Native `llama.cpp`, & `BF16 / GGUF v3` Export Reference

This reference covers all runtime controls for serving **`Muse-Glimmer-1.5-30B`** with **`NoPE-Indexer`** in Dockerized `vLLM 0.36.0`, native C++/CUDA `llama.cpp` (`Q4_0 __dp4a` + WMMA TensorCores), one-click zero-dequantization fusion directly into community quantized **`GGUF v3`** models (`inject-gguf`), packaging frozen `BF16` checkpoints, and running our bit-exact PyTorch+Triton `GGML` `Q4_K_M` evaluation engine.

---

## 1. vLLM Docker Serving Environment Variable Reference

Copy [`.env.example`](../.env.example) to `.env`, set `MODEL_PATH` to your strictly read-only `Muse-Glimmer-1.5-30B-NVFP4` directory, and launch via `docker compose up -d`.

| Variable | Default | Supported Values / Notes |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required)* | Host path to strictly read-only `Muse-Glimmer-1.5-30B-NVFP4` directory (mounted `:ro` at `/models/Muse-Glimmer-1.5-30B-NVFP4`). |
| `MUSE_SPARSE_ENABLE` | `1` | `1` activates `NoPE-Indexer` across the 13 Global NoPE layers `[3, 7, ..., 51]`; `0` falls back to vanilla dense `vLLM`. |
| `MUSE_SPARSE_MODE` | `nope_indexer` | Active sparse mode (`nope_indexer`). Automatically resolves `nope_indexer_bf16.safetensors` (`131.72 MiB` lossless `BF16` master; `68.38 MiB` `nope_indexer_fp8.safetensors` fallback) from [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) into `~/.cache/huggingface` (`HF_HOME` persisted across restarts in `docker-compose.yml`). |
| `MUSE_SPARSE_BUDGET` | `4096` | Active exact token budget per Global NoPE layer: `4096` (recommended default), `1024` (extreme), `2048`, `8192`, `16384`, `top_2pct`, `top_1pct`, or `full`. Prompts with `seq_len <= budget` execute unmodified Full Attention with zero drift (and skip query/head indexer projections during prefill). |
| `MUSE_SPARSE_INDEX_CACHE` | `int4` | Universal default 4-bit precision of the `4-token` sub-block `NoPE-Indexer` key cache: `int4` (`GGML Q4_0`, `72 B/vec`, `58.5 MiB @ 128k` across all 13 Global layers), `fp4` (`NVFP4 E2M1`, `72 B/vec`), `fp8` (`132 B/vec`), or `bf16` (`256 B/vec`). Main attention KV remains uncompressed `BF16` (`1,664 MiB @ 128k`). |
| `MUSE_SPARSE_BACKGROUND_SUMMARY` | `0` | **`[Experimental]`** Background Summary toggle (`0` = default **OFF**, devoting `100%` of the active budget to exact `16`-token pages for fastest prefill/decode and zero needle dilution; `1` = opt-in **ON**, enabling additive entropy-gated Background Summary). |
| `MUSE_SPARSE_BG_VERSION` | `v2` | Active `[Experimental]` Background Summary engine when `MUSE_SPARSE_BACKGROUND_SUMMARY=1`: `v2` (default — zero-MLP `block64` mean + `4 B/block64` key-energy `e_K` second-moment log-partition correction + `p_max` concentration hard gate) or `v1` (legacy `SiLU` slot-residual MLP retained for backward compatibility). |
| `MUSE_SPARSE_BG_BUDGET_RATIO` | `0.125` | Additive extra background summary slot ratio (`+12.5%` default = `+512` extra summary slots on top of `256` exact `P = 16` pages at `B = 4096`, `0%` deduction from exact pages; `0.0` disables Background Summary identically to `MUSE_SPARSE_BACKGROUND_SUMMARY=0`). |
| `MUSE_SPARSE_BG_TAU_SHARP` / `MUSE_SPARSE_BG_MARGIN_SHARP` | `0.25` / `0.15` | Selected-branch peak probability (`p_max`) concentration hard-gate thresholds for `BG v2`: query heads with `p_max >= 0.25` force exact `g_ent = 0.0` (`u_fused == u_slc`, zero needle dilution) and trigger Triton CTA early exit. |
| `MUSE_SPARSE_BG_VARIANCE_SCALE` / `MUSE_SPARSE_BG_MERGE_BIAS` | `0.35` / `-1.25` | 30B-calibrated upper-tail-truncated anisotropic second-moment variance scale and Online-LSE log-partition merge bias for `Muse-Glimmer-1.5-30B`'s `qk_scale_factor = 3.87` Global NoPE heads. |
| `MUSE_SPARSE_Q_TILE_SIZE` | `16` | Exact-Q prefill query coalescing tile size (`16` default; causal tile-max strictly *after* single-token dot products). |
| `MUSE_SPARSE_INDEXER_WEIGHTS_PATH` | *(auto-HF)* | Optional custom `NoPE-Indexer` source overriding automatic `BF16`-first resolution from `LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer` (accepts a local `.safetensors` file, a downloaded HuggingFace directory, or any HuggingFace `repo_id`). |
| `MUSE_SPARSE_LOG_EVERY` | `64` | Sparse telemetry logging cadence (steps). |
| `LANGUAGE_MODEL_ONLY` | `0` | `0` enables full **Vision + Text multimodal serving** (streaming `MXFP8` + `W4A16_NVFP4` vision-tower dequantization to `BF16`); set `1` for text-only serving. |
| `LIMIT_MM_PER_PROMPT` | `{"image":8,"video":0}` | Per-prompt multimodal item limits passed to `vllm serve --limit-mm-per-prompt` when `LANGUAGE_MODEL_ONLY=0`. |
| `QUANTIZATION` | `modelopt_mixed` | Official `NVFP4` mixed-precision config (`W4A4` MLP + `W4A16` attention/embeddings/`lm_head`). |
| `DTYPE` | `bfloat16` | Backbone compute dtype. |
| `BLOCK_SIZE` | `16` | Physical vLLM paged KV block size (must be `16` for `P = 16` `NoPE-Indexer` alignment). |
| `MAX_MODEL_LEN` | `65536` | Maximum context length (`65536` default for single 32 GB GPU; supports up to `131072+` depending on `MAX_NUM_SEQS`). |
| `MAX_NUM_SEQS` | `16` | Maximum concurrent sequences in `vLLM`. |
| `GPU_MEMORY_UTILIZATION` | `0.88` | Fraction of GPU VRAM allocated to `vLLM`. |
| `ENFORCE_EAGER` | `0` | `0` keeps `torch.compile` + CUDAGraphs active; set `1` to disable CUDAGraphs for debugging. |
| `PORT` / `SERVED_MODEL_NAME` / `VLLM_API_KEY` | `8000` / `muse-glimmer-1.5-30b-sparse` / *(empty)* | OpenAI-compatible HTTP endpoint settings (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`). |

### Verification Commands

```bash
# 1. Start the multimodal OpenAI-compatible server (default 4k budget, default INT4 Q4_0 Index Cache, BG OFF):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d

# 2. Extreme 1k budget (default INT4 Q4_0 Index Cache, BG OFF):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_BUDGET=1024 \
  docker compose up -d

# 3. Opt-in [Experimental] Background Summary (+12.5% additive summaries, 0% exact-page deduction):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_BACKGROUND_SUMMARY=1 \
  MUSE_SPARSE_BG_BUDGET_RATIO=0.125 \
  docker compose up -d

# 4. Verify health, chat completions, long-context needle recall, and Vision + Text understanding:
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

---

## 2. One-Click Community Quantized `GGUF v3` Fusion (`inject-gguf`) & `BF16` Packaging

### 2.1 Zero-Dequantization One-Click Community Quantized GGUF Fusion (`inject-gguf`, Recommended)

Because `NoPE-Indexer` keeps **100% of the `30.5B` language backbone strictly frozen** (zero LoRA or base-weight deltas), you do **not** need the `61 GB` `BF16` checkpoint—and you never need to merge in `BF16` and re-quantize—to use `NoPE-Indexer` with high-craft community quantizations (such as `GSQ-RCO-IQ3_S`, Unsloth Dynamic 2.0 `UD-Q4_K_XL` / `IQ4_XS` / `IQ2_XXS`, imatrix `IQ3_M` / `Q4_K_M`, `Q6_K`, or `MXFP4`).

The `inject-gguf` subcommand in [`scripts/export_merged_bf16_and_gguf.py`](../scripts/export_merged_bf16_and_gguf.py) streams every base quantized tensor **byte-for-bit identically** (`0` dequantization, `0` re-quantization, `< 128 MiB` host RAM via `8 MiB` binary chunks), preserves every raw GGUF v3 metadata KV entry (`tokenizer.ggml.*` arrays, `quantize.imatrix.*`, integer/float value types, and custom fork `ggml_type` IDs), auto-detects `general.architecture` (`--arch auto`), and appends the high-precision 13-layer `NoPE-Indexer` tensors and metadata in seconds.

`--indexer-path` is explicitly required across `inject-gguf`, `merge-bf16`, `export-standalone-gguf`, and `prepare-hf-release` (no hidden repo default) and resolves any of four sources automatically:

1. **HuggingFace Hub `repo_id` or URL**: `LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer` (prefers `nope_indexer_bf16.safetensors` first, then `nope_indexer_fp8.safetensors`; also accepts `<org>/<repo>@<rev>`, `<org>/<repo>:nope_indexer_f16.gguf`, `hf://...`, or `https://huggingface.co/...`, downloaded via `huggingface_hub.hf_hub_download`).
2. **Local `.safetensors` file**: `./nope_indexer_bf16.safetensors`, `./nope_indexer_fp8.safetensors`, or `model-sparse-indexer.safetensors`.
3. **Local standalone companion `.gguf` file**: `./nope_indexer_f16.gguf` or `./nope_indexer_q8_0.gguf` downloaded from HuggingFace (preserving folded `(1 + w)` `F32` norms without double-applying `+ 1.0`).
4. **Local directory**: any cloned or `hf download --local-dir` folder containing `NoPE-Indexer` `.safetensors` or standalone `.gguf` files.

```bash
# 1. Fuse NoPE-Indexer directly from HuggingFace Hub into a single-file community quantized GGUF:
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. Fuse into a multi-shard split community GGUF using a local .safetensors (auto-discovers shards 1..N):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf

# 3. Ultra-compact Q8_0 indexer projections (+67.7 MiB instead of +127.4 MiB F16) + Background Summary (+4.3 MiB), even from a standalone .gguf:
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-IQ4_XS.gguf \
  --indexer-path ./nope_indexer_f16.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-IQ4_XS-NoPE-Indexer-q8_0.gguf \
  --indexer-type q8_0 \
  --include-background-summary

# 4. Inspect any community or injected GGUF v3 (reports backbone quant histogram + NoPE-Indexer tensors & metadata):
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

Key `inject-gguf` guarantees:

- **Bit-Exact Backbone Preservation**: Supports all official `llama.cpp` `ggml_type` formats (`0..39`, including `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_K`–`Q8_K`, `TQ1_0`, `TQ2_0`, `MXFP4`, `BF16`, `F16`, `F32`) plus opaque custom fork `ggml_type` IDs via sorted offset-span preservation. Every base tensor's raw payload SHA-256 is `100.0%` identical before and after fusion.
- **Architecture Auto-Detection (`--arch auto`)**: Automatically reads `general.architecture` from the input GGUF (for example `muse_glimmer` or `gemma4`) so `{arch}.attention.indexer.*` keys match the community GGUF header without manual flags.
- **Idempotent Upgrades & Read-Only Input Safety**: Re-running `inject-gguf` on an already-injected GGUF cleanly replaces `blk.{bid}.indexer.*` tensors and `*.attention.indexer.*` metadata (`--no-overwrite-indexer` disables replacement). In-place overwriting (`--output-gguf == --input-gguf`) is strictly rejected, and output files are written atomically via `.tmp` + `fsync` + `os.replace`.

### 2.2 Full `BF16` Packaging (`merge-bf16`) & Direct `BF16 -> GGUF v3` Export (`export-gguf`)

When starting from an unquantized HuggingFace `BF16` checkpoint directory instead of an existing community GGUF, untouched base shards (including the `1.8B ViT-G/14` vision encoder) are zero-copy hardlinked from the strictly read-only source directory while the 13-layer `NoPE-Indexer` tensors are resolved (`BF16`-first from `LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer` or a local `.safetensors`) into `model-sparse-indexer.safetensors` and registered in `model.safetensors.index.json` and `config.json["sparse_indexer_config"]`:

```bash
# 1. Package frozen BF16 HF directory + 13-layer NoPE-Indexer companion shard (strictly read-only base):
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. Export full standards-compliant GGUF v3 binary from a packaged BF16 HF directory:
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 \
  --indexer-type f16 \
  --top-k 4096

# 3. Export compact standalone NoPE-Indexer companion GGUF v3 (65 core tensors across 13 Global layers):
python3 scripts/export_merged_bf16_and_gguf.py export-standalone-gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-only-f16.gguf \
  --indexer-type f16 \
  --top-k 4096
```

### 2.3 GGUF v3 Tensor & Metadata Layout

- **Standard Header & Alignment**: `magic = b"GGUF"`, `version = 3`, `32`-byte tensor data alignment (or input `general.alignment`), reversed GGML dimension order, `1D` RMSNorm vectors always stored in `F32` with folded `(1 + w)` scale (`norm_unit_offset = false`).
- **Indexer Metadata Keys**: Emits `{arch}.attention.indexer.{head_count, head_count_kv, key_length, top_k, page_size, subblock_size, q_tile_size, use_rope, enable_cmp, summary_kv_mode, norm_unit_offset, precision, quantize_keep_regex, layer_indices}`.
- **Core Indexer Tensor Slots (`13` Global Layers × `5` Tensors = `65` Tensors)**: `blk.{bid}.indexer.{attn_q_b, attn_k, q_norm, k_norm, proj}.weight` (`+127.4 MiB` in default `F16`, or `+67.7 MiB` in `Q8_0`).
- **Optional Background Summary Slots (`--include-background-summary`, `+130` Tensors, `+4.3 MiB` in `F16`)**: Packs `13` Global Layers × `10` Online-LSE Background Summary tensors (`7` compression + `3` Online-LSE fusion parameters) under `blk.{bid}.indexer.bg_summary.*` (`1D` vectors in `F32`, `2D/3D` weights in `--indexer-type`) and sets `{arch}.attention.indexer.enable_cmp = true`.

### 2.4 One-Click HuggingFace Release Bundle (`prepare-hf-release`)

To stage a self-contained, ready-to-upload HuggingFace repository directory (without touching tracked `weights/` in Git; `exports/` is gitignored):

```bash
python3 scripts/export_merged_bf16_and_gguf.py prepare-hf-release \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-dir ./exports/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --hf-repo-id LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer
```

This writes `nope_indexer_bf16.safetensors` (`131.72 MiB` lossless `BF16` master when built from a `BF16` source), `nope_indexer_fp8.safetensors` (`68.38 MiB` `FP8`-packed), `BF16`-derived standalone `nope_indexer_f16.gguf` and `nope_indexer_q8_0.gguf` (both including Background Summary tensors so `BG ON` and `BG OFF` work from a single companion file), `nope_indexer_manifest.json` (with SHA-256 checksums for all weight files, matching tracked [`weights/nope_indexer_manifest.json`](../weights/nope_indexer_manifest.json)), `LICENSE` (`MITNC-1.0`), `assets/nope_indexer_quantized_hero.png`, `assets/nope_indexer_e2e_speed_and_breakdown.png`, and a concise HuggingFace `README.md` Model Card ready for `hf upload`.

---

## 3. Native C++/CUDA `llama.cpp` & In-Repo `GGUF Q4_K_M` Runtime Execution

- **Native C++/CUDA `llama.cpp` (`Q4_0 __dp4a` + WMMA TensorCores, `1k -> 256k`)**: [`llama_cpp/`](../llama_cpp/README.md) provides a verified, reproducible patch bundle (`llama_cpp/nope_indexer_llama_cpp.patch`, `llama_cpp/apply_and_build_cuda.sh`, and `llama_cpp/Dockerfile`) against upstream `ggml-org/llama.cpp` (`src/models/muse-glimmer.cpp` + `ggml-cuda`). It loads any injected `Muse-Glimmer-1.5-30B` GGUF (`Q4_K_M`, `IQ3_S`, `UD-Q4_K_XL`, etc.) directly onto GPU (`-ngl 999 -fa on`), maintains the `72 B/vec` `GGML_TYPE_Q4_0` 4-token sub-block Index Cache inside `llama_kv_cache_iswa`, scores pages via hardware `__dp4a` + 4-pass IEEE-754 Radix Top-K, and runs `nvcuda::wmma` TensorCore `P = 16` GQA Flash-Prefill and Split-K Decode (`LLAMA_NOPE_INDEXER_TOPK=4096` default, `1024` extreme, `0` dense passthrough; `66.98 s` `4k` / `63.07 s` `1k` vs `88.68 s` Full at `256k`, `64.51–65.33 tok/s` decode, `22.07 GiB` peak VRAM). When quantizing from an unquantized F16/BF16 GGUF with `llama-quantize`, pass `--leave-output-tensor --tensor-type 'blk\.\d+\.indexer\.=f16'` so the `65` lightweight indexer tensors remain in `F16`.
- **In-Repo Bit-Exact PyTorch+Triton `GGUF Q4_K_M` Engine**: Alongside native C++/CUDA `llama.cpp`, [`src/muse_sparse/runtime/q4_gguf_model.py`](../src/muse_sparse/runtime/q4_gguf_model.py) (`GGUFQ4StaticCUDAGraphRunner`) executes the exact `llama.cpp` `Q4_K_M` tensor assignment (`340` `GGML_TYPE_Q4_K` + `78` `GGML_TYPE_Q6_K` tensors, `15.74 GiB` packed weights) with a single captured 52-layer `torch.cuda.CUDAGraph`, fused zero-sync Triton `INT4 Q4_0` kernels (`76.74 s` `4k BG OFF` / `75.29 s` `1k BG OFF` vs `107.28 s` Full at `256k`, `53.41 tok/s` decode), and optional `[Experimental] Background Summary` support for direct controlled comparisons with `NVFP4` and `BF16`.
