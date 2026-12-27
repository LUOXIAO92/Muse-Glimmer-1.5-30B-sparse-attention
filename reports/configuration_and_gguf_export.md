# `NoPE-Indexer` Configuration, vLLM Docker Serving, & `BF16 / GGUF v3` Export Reference

This reference covers all runtime controls for serving **`Muse-Glimmer-1.5-30B`** with **`NoPE-Indexer`** in Dockerized `vLLM`, packaging frozen `BF16` checkpoints with the companion indexer shard, exporting standards-compliant **`GGUF v3`** binaries, and running our bit-exact PyTorch+Triton `GGML` `Q4_K_M` evaluation engine.

---

## 1. vLLM Docker Serving Environment Variable Reference

Copy [`.env.example`](../.env.example) to `.env`, set `MODEL_PATH` to your strictly read-only `Muse-Glimmer-1.5-30B-NVFP4` directory, and launch via `docker compose up -d`.

| Variable | Default | Supported Values / Notes |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required)* | Host path to strictly read-only `Muse-Glimmer-1.5-30B-NVFP4` directory (mounted `:ro` at `/models/Muse-Glimmer-1.5-30B-NVFP4`). |
| `MUSE_SPARSE_ENABLE` | `1` | `1` activates `NoPE-Indexer` across the 13 Global NoPE layers `[3, 7, ..., 51]`; `0` falls back to vanilla dense `vLLM`. |
| `MUSE_SPARSE_MODE` | `nope_indexer` | Active sparse mode (`nope_indexer`). Automatically loads bundled `weights/nope_indexer_fp8.safetensors` (`68.38 MiB`). |
| `MUSE_SPARSE_BUDGET` | `4096` | Active token budget per Global NoPE layer: `4096` (recommended default), `1024` (extreme), `2048`, `8192`, `16384`, `top_2pct`, `top_1pct`, or `full`. Prompts with `seq_len <= budget` execute unmodified Full Attention with zero drift. |
| `MUSE_SPARSE_BACKGROUND_SUMMARY` | `1` | `1` enables the adaptive Online-LSE Background Summary branch (recommended for general & diffuse-document workloads); `0` devotes `100%` of the token budget to exact `16`-token pages (fastest prefill & sharpest localized grounding at `1k`). |
| `MUSE_SPARSE_INDEX_CACHE` | `fp4` | Precision of the `4-token` sub-block `NoPE-Indexer` key cache: `fp4` (`72 B/vec`, `58.5 MiB @ 128k`), `int4` (`72 B/vec`, `GGML Q4_0`), `fp8` (`132 B/vec`), or `bf16` (`256 B/vec`). Note: main attention KV remains uncompressed `BF16` (`1,664 MiB @ 128k`). |
| `MUSE_SPARSE_Q_TILE_SIZE` | `16` | Exact-Q prefill query coalescing tile size (`16` default; causal tile-max strictly *after* single-token dot products). |
| `MUSE_SPARSE_INDEXER_WEIGHTS_PATH` | *(auto-bundled)* | Optional custom path overriding bundled `weights/nope_indexer_fp8.safetensors`. |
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
# 1. Start the multimodal OpenAI-compatible server (default 4k budget, Background Summary ON, 4-bit FP4 Index Cache):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d

# 2. Extreme 1k budget with Background Summary OFF:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_BUDGET=1024 \
  MUSE_SPARSE_BACKGROUND_SUMMARY=0 \
  docker compose up -d

# 3. Verify health, chat completions, long-context needle recall, and Vision + Text understanding:
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

---

## 2. One-Click `BF16` Packaging & Standards-Compliant `GGUF v3` Binary Export

Because `NoPE-Indexer` leaves **100% of the `30.5B` language backbone and `1.8B ViT-G/14` vision encoder frozen**, packaging a HuggingFace `BF16` release directory requires zero weight merging or LoRA fusion — untouched base shards are zero-copy hardlinked (leaving the source checkpoint directory strictly read-only) while the 13-layer `NoPE-Indexer` tensors are unpacked from `weights/nope_indexer_fp8.safetensors` into a clean companion shard (`model-sparse-indexer.safetensors`) registered in `model.safetensors.index.json` and `config.json["sparse_indexer_config"]`.

### CLI Subcommands ([`scripts/export_merged_bf16_and_gguf.py`](../scripts/export_merged_bf16_and_gguf.py))

```bash
# 1. Package frozen BF16 HF directory + 13-layer NoPE-Indexer companion shard (strictly read-only base):
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. Export full standards-compliant GGUF v3 binary (streaming shard-by-shard, low host RAM):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 \
  --indexer-type f16 \
  --top-k 4096

# 3. Export compact standalone NoPE-Indexer companion GGUF v3 (65 tensors across 13 Global layers):
python3 scripts/export_merged_bf16_and_gguf.py export-standalone-gguf \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-only-f16.gguf \
  --indexer-type f16 \
  --top-k 4096

# 4. Verify GGUF v3 magic, alignment, metadata keys, and tensor specs:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-only-f16.gguf
```

### GGUF v3 Tensor & Metadata Layout

- **Standard Header & Alignment**: `magic = b"GGUF"`, `version = 3`, `32`-byte tensor data alignment, reversed GGML dimension order, `1D` RMSNorm vectors always stored in `F32` with folded `(1 + w)` scale.
- **Indexer Metadata Keys**: Emits `muse_glimmer.attention.indexer.{head_count, head_count_kv, key_length, top_k, page_size, subblock_size, q_tile_size, use_rope, enable_cmp, summary_kv_mode, layer_indices, precision, quantize_keep_regex}`.
- **Indexer Tensor Slots (`13` Global Layers × `5` Tensors = `65` Tensors)**: `blk.{bid}.indexer.{attn_q_b, attn_k, q_norm, k_norm, proj}.weight` preserved in `F16` / `F32` / `BF16` / `Q8_0`.

---

## 3. `GGUF Q4_K_M` + `INT4 Index Cache` Runtime Clarification

- **How Our `GGUF Q4_K_M` Benchmarks Execute**: All `GGUF Q4_K_M + INT4 (Q4_0) Index Cache` latency, `RULER`, `32k` KL, and Model Card results in [`reports/nope_indexer_benchmarks_and_prefill.md`](nope_indexer_benchmarks_and_prefill.md) were executed directly on our bit-exact PyTorch+Triton **`GGML` `Q4_K` / `Q6_K` / `Q4_0`** runtime engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](../src/muse_sparse/runtime/q4_gguf_model.py)), implementing the exact `llama.cpp` `Q4_K_M` tensor assignment (`340` `GGML_TYPE_Q4_K` + `78` `GGML_TYPE_Q6_K` tensors, `FP32` norms, `15.74 GiB` packed VRAM) plus `72 B/vec` `GGML_TYPE_Q4_0` 4-bit Index Cache and `BoundedSlidingWindowDynamicCache(window=2048)` (`<= 78 MiB` SWA KV).
- **Upstream `llama.cpp` Status**: Our exporter emits verified, standards-compliant `GGUF v3` binaries ready for downstream C++ integration, **without** claiming that upstream `llama.cpp` C++ already implements `Muse-Glimmer-1.5`'s gated hybrid NoPE architecture out of the box.
