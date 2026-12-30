# Muse-Glimmer-1.5-30B Sparse Attention (`NoPE-Indexer`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** is a drop-in sparse-attention module, zero-sync fused Triton prefill/decode runtime (`vLLM 0.36.0` + `GGUF Q4_K_M`), native C++/CUDA `llama.cpp` backend (`Q4_0 __dp4a` + FP16 `WMMA` TensorCores), one-click multimodal Docker server, and zero-dequantization `GGUF v3` injector/exporter for Meta's **`Muse-Glimmer-1.5-30B`**. It routes only the **13 Global NoPE layers** while keeping **100% of the `30.5B` language backbone (`39` local `SWA-2048` layers, `78 MiB` fixed KV) and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA, zero short-context drift whenever `seq_len <= budget`), transferring zero-shot (`0` retraining steps) from a single **`68.38 MiB` `FP8` checkpoint** directly onto **4-bit `NVFP4` and `GGUF Q4_K_M`** with a universal default **`INT4` (`GGML Q4_0`, `72 B/vec`) `4-Bit Index Cache`** on one 32 GB GPU.

- **HuggingFace Weights (`BF16` Master, `FP8`, & Companion `GGUF v3`)**: [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) (`nope_indexer_bf16.safetensors` `131.72 MiB`, `nope_indexer_fp8.safetensors` `68.38 MiB`, `nope_indexer_f16.gguf`, `nope_indexer_q8_0.gguf`; auto-resolved `BF16`-first on first run)
- **Full End-to-End Speed (`1k–256k`), Native `llama.cpp`, `n=233` Paired `bg_ratio` Sweep, & Quantized Benchmarks (`±1σ` SE)**: [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) ([`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json), [`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json))
- **Serving Configuration, `BF16 / GGUF v3` Export, & Native C++/CUDA `llama.cpp` Guide**: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) and [`llama_cpp/README.md`](llama_cpp/README.md)

---

## Table of Contents

- [1. Benchmarks & End-to-End Speed (1k–256k)](#1-benchmarks--end-to-end-speed-1k256k)
- [2. Quickstart: One-Click Multimodal vLLM Docker Serving](#2-quickstart-one-click-multimodal-vllm-docker-serving)
- [3. Community Quantized GGUF Fusion, GGUF v3 Export & Native C++/CUDA llama.cpp](#3-community-quantized-gguf-fusion-gguf-v3-export--native-ccuda-llamacpp)
- [4. Technical Reference: Architecture, Background Summary Math & Paper Provenance](#4-technical-reference-architecture-background-summary-math--paper-provenance)
  - [4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer](#41-decoupled-pure-nope-44--p16-page-indexer)
  - [4.2 Experimental Background Summary & Zero-Double-Counting Online-LSE Merge](#42-experimental-background-summary--zero-double-counting-online-lse-merge)
  - [4.3 Literature & Theoretical Provenance](#43-literature--theoretical-provenance)
- [5. Repository Layout & HuggingFace Weights](#5-repository-layout--huggingface-weights)
- [6. License](#6-license)

---

## 1. Benchmarks & End-to-End Speed (1k–256k)

![NoPE-Indexer Quantized Hero Benchmarks with ±1σ Error Bars](assets/nope_indexer_quantized_hero.png)

![All-Linear 1k-256k End-to-End Speed and 39-SWA Breakdown with ±1σ Error Bars](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **Proportional Linear-X (`0→256k` / `0→128k`) Visual Comparison**: [`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) — companion all-linear X & Y view showing `≥64k` spans `75%` of the `0–256k` token axis (`O(N)` rays vs. `O(N²)` parabolas).

- **Universal Default `INT4` `4-Bit Index Cache` (`72 B/vec`) & Strict Production Defaults**: All three runtimes (`vLLM 0.36.0 NVFP4`, native C++/CUDA `llama.cpp Q4_K_M`, and in-repo `GGUF Q4_K_M`) load the **identical 13-layer `NoPE-Indexer` weights** hosted on [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) (lossless `131.72 MiB` `nope_indexer_bf16.safetensors` master & compact `68.38 MiB` `nope_indexer_fp8.safetensors`, SHA-256 manifest in [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json), `0` retraining steps), **identical uncompressed `BF16` / `F16` Main Attention KV Caches** (`1,664 MiB` @ `128k`, `3,328 MiB` @ `256k` across 13 Global layers, plus **`78 MiB`** bounded `SWA-2048` across 39 local layers), and **identical default `INT4` (`GGML Q4_0`, `72 B/vec`) `4-Bit Index Cache`** (**`58.5 MiB`** @ `128k`, `117.0 MiB` @ `256k`, `3.56×` smaller than `BF16`; `MUSE_SPARSE_INDEX_CACHE=int4`, `MUSE_SPARSE_BACKGROUND_SUMMARY=0` default `OFF`). Every speed and layer-breakdown panel uses a **strictly linear Y-axis** with **`±1σ`** standard error (SE) bars.
- **All-Linear `1k → 256k` End-to-End `TTFT` & `Prefilling Throughput` (Single 32 GB RTX 5090, Sequential Zero-Contention)**:
  - **Production `vLLM 0.36.0` + Fused Zero-Sync Triton (`NVFP4` + Default `INT4`, `0%` prefix cache)**: `Full Attention` (`MUSE_SPARSE_ENABLE=0`) collapses **`-64.9%`** (`11,003 → 3,863 tok/s`), pushing `256k` TTFT to **`67.9 ± 0.08 s`**. Fused zero-sync `NoPE-Indexer` eliminates `98%+` of short-context prefill tax (`1k`: `0.0939 s` vs. `0.0941 s` Full, `-0.21%`; `4k`: `0.3730 s` vs. `0.3723 s`, `+0.19%`) and holds a flat **`9,136–10,197 tok/s`** plateau to `256k`, cutting `256k` TTFT to **`26.6 ± 0.05 s` (`4k` Default `INT4, BG OFF`, `2.55×`, saving `41.3 s`)**, **`25.7 ± 0.06 s` (`1k` Extreme `INT4, BG OFF`, `2.64×`, saving `42.1 s`)**, and **`28.7 ± 0.00 s` (`4k` `[Experimental]` `BG +12.5%`, `2.36×`)**.
  - **Native C++/CUDA `llama.cpp` (`Q4_K_M`, `17.37 GiB` GGUF, `Q4_0 __dp4a` + FP16 `WMMA` TensorCores, Peak `22.07 GiB` @ `256k`)**: `Full Attention` (`LLAMA_NOPE_INDEXER_TOPK=0`) drops from `4,904` to `2,956 tok/s`, reaching **`88.7 ± 0.09 s`** TTFT at `256k`. Native C++/CUDA `NoPE-Indexer` crosses over by `32k–64k` and holds `3,914–4,156 tok/s` at `256k`, cutting `256k` TTFT to **`67.0 ± 0.00 s` (`4k` Default `INT4`, `1.32×`, saving `21.7 s`)** and **`63.1 ± 0.03 s` (`1k` Extreme `INT4`, `1.41×`, saving `25.6 s`)**.
  - **In-Repo `GGUF Q4_K_M` Static-KV + 52-Layer `CUDAGraph` (`15.74 GiB` weights, Peak `21.27 GiB` @ `256k`)**: `Full Attention` drops `-31.5%` (`3,567 → 2,444 tok/s`, **`107.3 ± 0.03 s`** TTFT @ `256k`), while fused `INT4` `NoPE-Indexer` holds `3,382–3,459 tok/s`, cutting `256k` TTFT to **`76.7 ± 0.00 s` (`4k` Default `INT4, BG OFF`, `1.40×`)**, **`75.8 ± 0.01 s` (`1k` Extreme `INT4, BG OFF`, `1.42×`)**, and **`77.5 ± 0.01 s` (`4k` `[Experimental]` `BG +12.5%`, `1.38×`)**.
- **`1k → 256k` `Decode TPS` (Single-Stream & Concurrent)**: After the `1k → 2k` step where all 39 `SWA-2048` layers fill their `2,048`-token window, fused `INT4` `NoPE-Indexer` overtakes `Full Attention` from `16k` onward on `vLLM 0.36.0` — lifting `256k` `c=1` Decode TPS from `56.6` to **`64.5 ± 0.07 tok/s` (`4k` Default, `+13.9%`)** and **`65.2 ± 0.00 tok/s` (`1k` Extreme, `+15.3%`)** (`64.0 tok/s` `+13.1%` with `4k BG +12.5%`), lifting concurrent `vLLM` Decode TPS to **`260.6 vs. 225.0 tok/s` (`+15.8%`) at `64k (c=4)`** and **`130.1 vs. 115.0 tok/s` (`+13.2%`) at `128k (c=2)`**, lifting native C++/CUDA `llama.cpp` `256k` Decode TPS from `61.9` to **`64.5–65.3 tok/s` (`+4.3%..+5.6%`)**, and lifting in-repo `GGUF Q4_K_M` `256k` Decode TPS from `49.1` to **`53.4 tok/s` (`+8.8%..+8.9%`)**.
- **`39-Layer SWA-2048` vs. `13-Layer Global` vs. `52-Layer MLP` Breakdown (`1k → 128k`)**: All 39 `SWA-2048` layers scale strictly linearly (`86.7 ms → 5.68 s`), whereas just 13 Global Full-Attention layers tie all 39 SWA layers at `64k` (`2.83 s` each, `26.8%`) and overtake both `39-SWA` (`22.4%`) and `52-MLP` (`38.5%`) as the `#1` bottleneck at `128k` (`9.95 s`, **`39.2%`** on `NVFP4`). `NoPE-Indexer` shrinks `13-Global` by **`2.63×–3.63×` (`NVFP4`)** and **`2.69×–3.57×` (`GGUF Q4_K_M`)**, pulling them back below `39-SWA` (while Amdahl's Law explains the E2E ratio: hardware `W4A4` `NVFP4` spends `38.5%` in `52-MLP` vs. `65.0%` in software-dequantized `GGUF Q4_K_M`).
- **Zero-Shot `INT4` Accuracy & Statistical Parity with `BF16 Full Attention` (`±1σ` SE, Untruncated)**: Pairing lossless `nope_indexer_bf16.safetensors` with the universal default **`INT4` (`Q4_0`, `72 B/vec`) `4-Bit Index Cache`** across per-horizon `RULER` (`16k / 32k / 64k / 128k`, `n=13` subtasks per horizon, `max_new_tokens=8192`) achieves **`100.0% / 100.0% / 100.0% / 99.23 ± 0.77%`** on `NVFP4` (`4k` Default `BG OFF`, **`100.0%` NIAH at all 4 horizons**; **`100.0%` across all 4 horizons `16k–128k`** with `4k` `[Experimental]` `BG +12.5%` — zero needle dilution!) and **`100.0% / 100.0% / 100.0% / 100.0%`** on `GGUF Q4_K_M` (`4k` Default `BG OFF`), matching **`BF16 Full Attention`** (`100.0%` at every horizon). At extreme `1,024` (`1k`) budget on `RULER 128k` (`n=13`), `NVFP4` reaches **`100.0%` (`1k BG OFF`) / `98.46 ± 1.54%` (`1k [Experimental] BG +12.5%`)** while `[Experimental] Background Summary` (`+12.5%`) lifts `GGUF Q4_K_M` `RULER 128k` from `91.54 ± 7.67%` (`1k BG OFF`) to **`97.69 ± 2.31%`** (`+6.15 pp`, `100.0%` NIAH). Across untruncated `MLCR 94.4k` (`n=28`: `75.0 ± 8.2%` & `78.6 ± 7.8%` vs. `78.6 ± 7.8%`), `MMMU Pro` (`n=60`: `73.3 ± 5.7%` & `81.7 ± 5.0%` vs. `76.7 ± 5.5%`), and `ScreenSpot-Pro` (`n=48`: `66.7 ± 6.8%` & `68.8 ± 6.7%` vs. `62.5 ± 7.0%`), both `4k` Default (`BG OFF`) 4-bit engines overlap **`BF16 Full Attention`** within `±1σ` binomial variance.
- **`262,144`-Token `32k` KL & `n = 233` Paired `[Experimental]` `bg_budget_ratio` Sweep**: Over `n=8` held-out `32k` trajectories (`262,144` tokens), `GGUF Q4_K_M`'s dense quantization floor vs. `BF16 Full` is **`0.0556 ± 0.0290`** — **`3.10×` lower** than `NVFP4`'s **`0.1724 ± 0.1490`**, isolating **`W4A16 + Q6_K`** smooth activations vs. **`W4A4`** dynamic 4-bit MLP quantization. On `NVFP4` (`INT4` cache), `[Experimental] Background Summary` (`+12.5%`, `MUSE_SPARSE_BG_BUDGET_RATIO=0.125`) lowers intra-backbone `32k` KL across **every** budget (`4k`: `0.0452 → 0.0427`, `-5.7%`; `1k`: `0.0920 → 0.0843`, `-8.4%`). In a high-power **`n = 233` paired sweep** (`168` diffuse `32k` windows + `65` `RULER` items across `r_bg` in `{0%, +3.125%, +6.25%, +12.5%, +25%}`, `10,000` bootstrap resamples), `4k` softcapped KL decreases strictly monotonically (`0.03500 → 0.03476 → 0.03432 → 0.03328 → 0.03291`), hitting its optimal knee at **`+12.5%` (`Δ = -0.00173 ± 0.00074`, `95%` CI `[-0.00327, -0.00037]`, Wilcoxon `p = 1.87e-3`, `138` wins / `95` losses, zero needle regression: `RULER` KL `0.00130 → 0.00094`)** and `-15.5%..−29.6%` KL reduction at `1k` (`0.1168 → 0.0823..0.0987`). We keep `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (`OFF`) as the production default because it delivers `26.6 s` vs. `28.7 s` `256k` `vLLM` TTFT (`0%` `1k` tax) and avoids tail-smoothing NLL shifts on unguessable random hex-UUID token continuations (`2.295 vs. 2.323` nats at `4k`).

---

## 2. Quickstart: One-Click Multimodal vLLM Docker Serving

Deploy Meta's read-only `Muse-Glimmer-1.5-30B-NVFP4` checkpoint with `NoPE-Indexer` (`vLLM 0.36.0` + fused zero-sync `INT4` Triton kernels) across both **Vision + Text** (`LANGUAGE_MODEL_ONLY=0` default) via Docker Compose:

```bash
cp .env.example .env
# Set MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 in .env, then launch:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **Production Default Settings**: `MUSE_SPARSE_MODE=nope_indexer`, `MUSE_SPARSE_BUDGET=4096`, `MUSE_SPARSE_INDEX_CACHE=int4`, `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (`OFF`), `LANGUAGE_MODEL_ONLY=0`, `LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`.
- **Extreme `1k` Budget (`25.7 s` `256k` TTFT, `2.64×`)**: Override `MUSE_SPARSE_BUDGET=1024 docker compose up -d`.
- **`[Experimental]` Background Summary (`+12.5%` Additive Extra Summaries, Zero Exact-Page Deduction)**: Opt in via `MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d` (supports any additive ratio in `0.03125..0.25`).
- **Optional Text-Only Mode**: Set `LANGUAGE_MODEL_ONLY=1` to skip loading the `1.8B ViT-G/14` vision tower.
- **Verify Live Endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, Needle & Multimodal)**:

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

Full serving & environment variable reference: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md).

---

## 3. Community Quantized GGUF Fusion, GGUF v3 Export & Native C++/CUDA llama.cpp

### Option A: One-Click Fusion with Pre-Quantized Community GGUFs (`inject-gguf` — Zero BF16 Required, Zero Re-Quantization)

Because `NoPE-Indexer` keeps **100% of the `30.5B` language backbone strictly frozen**, you do **not** need the `61 GB` `BF16` checkpoint—and never need to dequantize or re-quantize—to pair `NoPE-Indexer` with community quantizations (`GSQ-RCO-IQ3_S`, Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`, `MXFP4`, single `.gguf` or multi-shard split `*-00001-of-0000N.gguf`). The `inject-gguf` subcommand in [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) streams every base quantized tensor **100% bit-for-bit identically** (`< 128 MiB` host RAM, preserving all official `0..39` and custom `ggml_type` blocks, `imatrix` / tokenizer metadata, and auto-detected `general.architecture`) while appending the 13-layer `NoPE-Indexer` tensors (`+127.4 MiB` in default `f16`, `+67.7 MiB` with `--indexer-type q8_0`, plus optional `+4.3 MiB` `--include-background-summary`). Pass `--indexer-path` explicitly as a HuggingFace `repo_id` (auto-download), local `.safetensors`, standalone companion `.gguf` (`./nope_indexer_f16.gguf`), or downloaded HuggingFace folder:

```bash
# 1. Fuse directly from HuggingFace Hub (BF16-first; or pass --indexer-path ./nope_indexer_bf16.safetensors / ./nope_indexer_f16.gguf):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. Fuse into a multi-shard split community GGUF using locally downloaded BF16 weights (auto-discovers shards 1..N; Q8_0):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. Inspect backbone quantization histogram + injected NoPE-Indexer metadata & tensors:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### Option B: Frozen BF16 Packaging & Direct GGUF v3 Export (`merge-bf16` / `export-gguf`)

When starting from a HuggingFace `BF16` directory, zero-copy link the strictly read-only base shards alongside the 13-layer `NoPE-Indexer` companion shard (`model-sparse-indexer.safetensors`), stream standards-compliant **`GGUF v3`** binaries (`blk.{bid}.indexer.*` + `{arch}.attention.indexer.*` metadata), and optionally quantize to `Q4_K_M` while keeping the `127.4 MiB` indexer weights in `F16` (see [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)):

```bash
# 1. Zero-copy package frozen BF16 base shards + NoPE-Indexer companion shard:
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. Export streaming GGUF v3 binary (or export --out-type f16 and run llama-quantize to Q4_K_M):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. Validate GGUF v3 header, alignment, metadata, and indexer tensor specs:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

### Option C: Native C++/CUDA `llama.cpp` Execution (`Q4_0 __dp4a` + FP16 `WMMA` TensorCores) & In-Repo PyTorch+Triton GGUF Engine

Both **native C++/CUDA `llama.cpp`** ([`llama_cpp/README.md`](llama_cpp/README.md)) and our **in-repo PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` `CUDAGraph` engine** ([`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)) execute `NoPE-Indexer` GGUF models end-to-end up to `256k` on a single 32 GB GPU:

```bash
# 1. Build patched native C++/CUDA llama.cpp (one command; auto-detects GPU SM arch):
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. Quantize an F16 NoPE-Indexer GGUF to Q4_K_M while keeping blk.*.indexer.* in F16:
./build_llama_cpp/build/bin/llama-quantize --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./Muse-Glimmer-1.5-30B-F16-NoPE-Indexer.gguf \
  ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf Q4_K_M

# 3. Serve 256k context in native C++/CUDA llama.cpp (67.0 s vs. 88.7 s Full 256k TTFT, 22.07 GiB peak VRAM):
LLAMA_NOPE_INDEXER_TOPK=4096 ./build_llama_cpp/build/bin/llama-server \
  -m ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf -ngl 999 -fa on -c 262144 -ub 2048 -b 2048
```

---

## 4. Technical Reference: Architecture, Background Summary Math & Paper Provenance

### 4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer

![NoPE-Indexer Architecture](assets/nope_indexer_architecture.png)

- **Decoupled From `k_proj`, Direct From Full `6,656`-Dim Hidden States**: `Muse-Glimmer-1.5-30B`'s 13 Global NoPE layers use `16:1` GQA (`32 Q : 2 KV`, `head_dim = 128`), compressing base keys down to `256` dimensions. `NoPE-Indexer` bypasses that bottleneck by projecting directly from the post-norm `6,656`-dim hidden state $h _ t \in \mathbb{R}^{6656}$ into dedicated Pure-NoPE (`rope_theta = 0`) indexer heads (`2 Q : 1 KV` per KV group, $d = 128$).
- **Exact-Q `4×4 → P=16` Scoring (Zero Query Averaging, Zero Bounding-Box False Positives)**: Every token scores its own exact single-token query against `4`-token linear-mean, unit-RMS normalized key summaries (`4` sub-blocks per `16`-token physical KV page):

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

Prefill coalesces `16`-token query tiles strictly *after* dot-product scoring via causal **tile-max**, eliminating query dilution and phantom distractor collisions.
- **Universal Default `INT4` `4-Bit Index Cache` (`GGML Q4_0`, `72 B/vec`) with Unmodified `BF16` Main KV**: Storing `4`-token sub-block keys $\bar{k} _ {s,g}^{\text{idx}}$ in `INT4` (`1` `FP16` scale + `16` nibbles per `32` dims = `72 B/vec`, with hardware `__dp4a` in C++/CUDA `llama.cpp` and fused zero-sync Split-K Triton kernels in `vLLM` / `GGUF`) takes **`58.5 MiB`** total across all 13 Global layers at `128k` (`117.0 MiB` at `256k`), while `Top-K Page Select` sends selected `Page IDs` $\mathcal{S} _ {t,g}$ into `BF16 KV Cache` to gather unmodified `BF16` / `F16` `Selected K, V` pages for `Block-Sparse Attention` (`FP4` remains selectable via `MUSE_SPARSE_INDEX_CACHE=fp4`).
- **Notation & Subscripts (`NoPE-Indexer`)**:
  - $t, j \in [0, N - 1]$ and $N$: current query token position $t$ and cached key/value token position $j \le t$ across sequence length $N$, with post-norm hidden state $h _ t \in \mathbb{R}^{6656}$ and head dimension $d = 128$.
  - $h \in [0, 31]$, $g = \lfloor h / 16 \rfloor \in [0, 1]$, and $r \in [0, 1]$: main attention query head index $h$ (`32` Q heads), `16:1` GQA KV group index $g$ (`2` KV heads), and decoupled indexer query sub-head index $r$ (`2` indexer Q sub-heads per KV group, weighted by positive softplus weight $w _ {t,g,r}^{\text{idx}}$).
  - $s \in [0, \lceil N / 4 \rceil - 1]$, $p \in [0, \lceil N / 16 \rceil - 1]$, and $v _ p \in [1, 16]$: `4`-token sub-block index $s$ (covering token span $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$ of size $|\mathcal{I} _ s| \in [1, 4]$) and `16`-token physical KV page index $p$ holding $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ valid tokens (`4` sub-blocks $4p + u$ for intra-page offset $u \in \lbrace 0, 1, 2, 3 \rbrace$).
  - $B _ {\text{exact}}$, $P _ {\text{exact}}$, and $\mathcal{S} _ {t,g}$: active exact token budget $B _ {\text{exact}}$ (`4,096` default, `1,024` extreme), exact page budget $P _ {\text{exact}}$ (equal to $\lfloor B _ {\text{exact}} / 16 \rfloor$, i.e. `256` pages at `4k`, `64` pages at `1k`), and selected causal `P = 16` page set $\mathcal{S} _ {t,g}$ (union of deterministic initial sink + local tail anchor pages $\mathcal{S} _ {\text{anc}}(t)$ and dynamic Top-K pages scored by $S _ {t,p}^{(g)}$).

### 4.2 Experimental Background Summary & Zero-Double-Counting Online-LSE Merge

![Global NoPE Layer Block Architecture with Switchable Background Summary](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` Feature Status**: Background Summary defaults to **`OFF` (`MUSE_SPARSE_BACKGROUND_SUMMARY=0`)** in production so `100%` of the active budget routes to exact `P = 16` pages at maximum throughput (`26.6 s` `256k` `vLLM` TTFT). Setting `MUSE_SPARSE_BACKGROUND_SUMMARY=1` enables **`[Experimental] Background Summary`** (default `MUSE_SPARSE_BG_BUDGET_RATIO=0.125` = `+12.5%` additive extra summaries on top of full exact page selection).

Across each of the 13 Global NoPE layers (`[3, 7, 11, ..., 51]`, `32 Q : 2 KV` with GQA group $g = \lfloor h / 16 \rfloor$, head dimension $d = 128$, and `rope_theta = 0`), the frozen backbone maps post-norm hidden states $h _ t \in \mathbb{R}^{6656}$ to scaled `qk_norm` queries and keys, values, and pre-output sigmoid gates (`gate_proj`), while `Block-Sparse Attention` over causal tokens $\mathcal{T}(\mathcal{S} _ {t,g})$ gathered from `BF16 KV Cache` produces running maximum logit $s _ {\max,\text{slc},t}^{(h)}$, log-sum-exp denominator $L _ {\text{slc},t}^{(h)}$, and exact branch output $u _ {\text{slc},t}^{(h)}$:

$$
\begin{aligned}
\tilde{q}_{t,h} &= 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right) \cr
\tilde{k}_{j,g} &= \mathrm{QKNorm}\left(W_K^{(g)} h_j\right) \cr
v_{j,g} &= W_V^{(g)} h_j \cr
g_{t,h} &= \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
\end{aligned}
$$

$$
\begin{aligned}
s_{\max,\text{slc},t}^{(h)} &= \max_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} \cr
L_{\text{slc},t}^{(h)} &= \ln \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}}\right) \cr
u_{\text{slc},t}^{(h)} &= \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} - L_{\text{slc},t}^{(h)}\right) v_{j,g}
\end{aligned}
$$

Whenever sequence length $N > B _ {\text{exact}}$ and `MUSE_SPARSE_BACKGROUND_SUMMARY=1` with additive ratio $r _ {\text{bg}} > 0$ (`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`), `[Experimental] Background Summary` summarizes unselected past tokens in four parameter-free stages without deducting exact `P = 16` pages or diluting sharp retrieval heads:

#### Stage 1 — Additive `+r_bg` Summary Budget (Zero Exact-Page Deduction)

Exact `P = 16` page selection $\mathcal{S} _ {t,g}$ keeps its full budget $P _ {\text{exact}}$ (`256` exact pages at `4,096`; `64` exact pages at `1,024`) completely invariant to $r _ {\text{bg}}$, while unselected background tokens receive an **additive** cap $C _ {\text{bg}}$ (`+512` summaries at `4k` with `r_bg = 0.125`) and minimal integer dyadic level $m \ge 0$ (`B_bg = 64` at `32k`, `128` at `64k`, `256` at `128k`, `512` at `256k`):

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### Stage 2 — Parameter-Free 64-Token Moments & Exact Dyadic Second-Moment Closure

With zero extra trainable parameters, a single-pass streaming Triton kernel extracts per-`block64` mean key, mean value, and scalar squared key energy (`4 B` per `block64` per KV head = `208 KB` total across 13 layers at `128k`), which close **without approximation** under valid-count-weighted ($C _ b$) dyadic pooling over $\mathcal{G} _ b$ by the Law of Total Variance:

$$
\begin{aligned}
\bar{k}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \tilde{k}_{j,g} \cr
\bar{v}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} v_{j,g} \cr
e_{K,u}^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \left\lVert \tilde{k}_{j,g} \right\rVert_2^2
\end{aligned}
$$

$$
\begin{aligned}
\bar{k}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{k}_u^{(0),(g)} \cr
\bar{v}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{v}_u^{(0),(g)} \cr
e_{K,b}^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u e_{K,u}^{(0),(g)}
\end{aligned}
$$

#### Stage 3 — Disjoint Remainder Count & Second-Moment REM-Capped Log-Partition Score

Excluding already-selected exact pages $\mathcal{S} _ {t,g}$ from super-block $\mathcal{P} _ b$ (`Complement Mask`, zero double-counting) and masking any block overlapping or succeeding the active prefill tile start $t _ {\text{start}}$ (zero future leakage) yields disjoint remainder count $n _ {\text{rem},t,b}^{(g)}$. Because averaging unit-RMS keys shrinks $\lVert \bar{k} _ b^{(m),(g)} \rVert ^ 2$ below $e _ {K,b}^{(m),(g)}$, adding the trace-matched within-block logit variance $v _ {t,h,b}$ (`beta_var = 0.35` on 30B activations) under a smooth Random Energy Model (REM) upper envelope corrects Jensen log-partition collapse (`9.2×–43.3×` lower log-mass bias):

$$
\begin{aligned}
n_{\text{rem},t,b}^{(g)} &= \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p \cr
\mu_{t,h,b} &= \frac{\left\langle \tilde{q}_{t,h}, \bar{k}_b^{(m),(g)} \right\rangle}{\sqrt{d}} \cr
v_{t,h,b} &= \beta_{\text{var}} \frac{\left\lVert \tilde{q}_{t,h} \right\rVert_2^2}{d^2} \max\left(0, e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2\right)
\end{aligned}
$$

$$
s_{t,h,b}^{\text{bg}} = \begin{cases}
\mu_{t,h,b} + \ln n_{\text{rem},t,b}^{(g)} + \frac{1}{2} v_{t,h,b}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} \le 2 \ln n_{\text{rem},t,b}^{(g)} \cr
\mu_{t,h,b} + \sqrt{2 \ln\left(n_{\text{rem},t,b}^{(g)}\right) \cdot v_{t,h,b}}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} > 2 \ln n_{\text{rem},t,b}^{(g)} \cr
-\infty, & n_{\text{rem},t,b}^{(g)} = 0
\end{cases}
$$

$$
\begin{aligned}
L_{\text{bg},t}^{(h)} &= \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right) \cr
u_{\text{bg},t}^{(h)} &= \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{v}_b^{(m),(g)}
\end{aligned}
$$

#### Stage 4 — Selected-Page Concentration Hard Gate (`p_max`) & Pre-Gate Online-LSE Merge

Exporting the running selected-page maximum logit $s _ {\max,\text{slc},t}^{(h)}$ alongside $L _ {\text{slc},t}^{(h)}$ from `Block-Sparse Attention` yields peak selected probability mass $p _ {\max,t}^{(h)}$ in $O(1)$ registers. A piecewise-linear ReLU concentration gate (`tau_sharp = 0.25`, `m_sharp = 0.15`, `delta_bg = -1.25`) forces **exact IEEE-754 zero** ($\lambda _ {\text{bg},t}^{(h)} = 0$, plus immediate Triton CTA early-exit before HBM summary loads) on sharp needle/copy heads ($p _ {\max,t}^{(h)} \ge 0.25$), while fusing diffuse aggregation heads strictly before `gate_proj` and `o_proj`:

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

Setting `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (default) or `MUSE_SPARSE_BG_BUDGET_RATIO=0` sets $N _ {\text{bg}} = 0$ and $\lambda _ {\text{bg},t}^{(h)} = 0$, returning bit-exact $u _ {\text{slc},t}^{(h)}$.

- **Notation & Subscripts (`[Experimental] Background Summary`)**:
  - $\tilde{q} _ {t,h}$, $\tilde{k} _ {j,g}$, $v _ {j,g}$, and $g _ {t,h} \in \mathbb{R}^{d}$: scaled `qk_norm` query (`3.87` factor), unit-RMS `qk_norm` key, value vector, and pre-output sigmoid gate (`gate_proj`) at head dimension $d = 128$ for query head $h \in [0, 31]$ and KV group $g = \lfloor h / 16 \rfloor \in [0, 1]$.
  - $r _ {\text{bg}}$, $C _ {\text{bg}}$, $m \ge 0$, $B _ {\text{bg}}$, and $N _ {\text{bg}}$: additive summary budget ratio $r _ {\text{bg}}$ (`0.125` default), summary slot cap $C _ {\text{bg}}$, minimal integer dyadic pyramid level $m$ such that $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$, super-block token span $B _ {\text{bg}} = 64 \cdot 2^m$, and active summary block count $N _ {\text{bg}}$.
  - $u$, $\mathcal{B} _ u$, $c _ u$, $b \in [0, N _ {\text{bg}} - 1]$, $\mathcal{G} _ b$, $C _ b$, and $\mathcal{P} _ b$: base `64`-token block index $u$ (token set $\mathcal{B} _ u$, valid count $c _ u = \min(64, N - 64u) \in [1, 64]$) and dyadic super-block index $b$ grouping $2^m$ base blocks $\mathcal{G} _ b = [b \cdot 2^m, \min(\lceil N / 64 \rceil, (b + 1) 2^m) - 1]$ with total valid token count $C _ b$ (summing $c _ u$ across $\mathcal{G} _ b$), covering up to $4 \cdot 2^m$ physical `P = 16` pages $\mathcal{P} _ b$.
  - $\bar{k} _ b^{(m),(g)}$, $\bar{v} _ b^{(m),(g)}$, and $e _ {K,b}^{(m),(g)}$: super-block mean key, mean value, and mean squared Euclidean key energy $e _ K$ at dyadic level $m$ (`m = 0` denotes base `64`-token moments $\bar{k} _ u^{(0),(g)}$, $\bar{v} _ u^{(0),(g)}$, $e _ {K,u}^{(0),(g)}$).
  - $t _ {\text{start}}$, $n _ {\text{rem},t,b}^{(g)}$, $\mu _ {t,h,b}$, $v _ {t,h,b}$, and $s _ {t,h,b}^{\text{bg}}$: active `16`-token prefill query tile start $t _ {\text{start}}$ (or $t$ during single-token decode), disjoint unselected valid token count $n _ {\text{rem},t,b}^{(g)}$ outside $\mathcal{S} _ {t,g}$, mean dot-product logit $\mu _ {t,h,b}$, scaled within-block logit variance $v _ {t,h,b}$ ($\beta _ {\text{var}} = 0.35$), and REM-capped background log-mass score $s _ {t,h,b}^{\text{bg}}$.
  - $s _ {\max,\text{slc},t}^{(h)}$, $L _ {\text{slc},t}^{(h)}$, $u _ {\text{slc},t}^{(h)}$, $L _ {\text{bg},t}^{(h)}$, and $u _ {\text{bg},t}^{(h)}$: selected `Block-Sparse Attention` peak logit, natural log-sum-exp denominator, and output vector over causal selected tokens $\mathcal{T}(\mathcal{S} _ {t,g})$, paired with background branch log-sum-exp $L _ {\text{bg},t}^{(h)}$ and output $u _ {\text{bg},t}^{(h)}$.
  - $p _ {\max,t}^{(h)}$, $g _ {\text{ent},t}^{(h)}$, $\lambda _ {\text{bg},t}^{(h)}$, $u _ {\text{fused},t}^{(h)}$, and $y _ t$: peak selected probability mass $p _ {\max,t}^{(h)} \in (0, 1]$, concentration hard gate $g _ {\text{ent},t}^{(h)} \in [0, 1]$ ($\tau _ {\text{sharp}} = 0.25$, $m _ {\text{sharp}} = 0.15$), Online-LSE background mixing weight $\lambda _ {\text{bg},t}^{(h)}$ ($\delta _ {\text{bg}} = -1.25$), fused pre-gate attention output $u _ {\text{fused},t}^{(h)}$, and final output-projected layer output $y _ t$.

### 4.3 Literature & Theoretical Provenance

`NoPE-Indexer` and `[Experimental] Background Summary` synthesize established sparse-attention and exact softmax-partition principles, adapted specifically to `Muse-Glimmer-1.5-30B`'s frozen Global NoPE (`rope_theta = 0`) gated architecture:

- **Coarse-Compression + Fine-Selection Branch Decomposition**: Builds on **DeepSeek Native Sparse Attention (NSA)** (Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025) and **InfLLM-v2** (2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)) — simplified from three branches to two on Global NoPE layers (because `39/52` layers already execute hardware `SWA-2048` local attention) and paired with an additive `+r_bg` summary budget that never deducts exact `P = 16` pages.
- **Unnormalized Key Cumulant Bound, Second-Moment Partition Correction, & Parameter-Free Dyadic Pyramid**: Builds on **Dynamic Mask Attention (DMA)** (2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)) and **Dynamic Memory Compression (DMC)** (Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024), keeping compressed keys unnormalized while compensating unit-RMS key-mean norm collapse via exact dyadic key-energy $e _ K$ second-moment cumulants across our parameter-free $64 \cdot 2^m$ pyramid.
- **Disjoint Complement Masking, $+\ln n _ {\text{rem}}$ Multiplicity Bias, & Pre-Gate `Online-LSE` Partition Merge**: Exact two-partition log-sum-exp rescaling follows **Online Softmax** (Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)) and **FlashAttention** (Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022), combined with cluster-cardinality log-mass compensation $+\ln n _ {\text{rem}}$ from **Clustered / Multipole Attention** (Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825); Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)) — adding strict complement masking to exclude selected pages $\mathcal{S} _ {t,g}$ from super-block $\mathcal{P} _ b$ (zero double-counting), $p _ {\max}$ concentration hard-gating (zero needle dilution), and pre-`gate_proj` fusion.

---

## 5. Repository Layout & HuggingFace Weights

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) & [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json): Official HuggingFace release weights (lossless `131.72 MiB` `nope_indexer_bf16.safetensors` master, compact `68.38 MiB` `nope_indexer_fp8.safetensors`, and `BF16`-derived `nope_indexer_f16.gguf` / `nope_indexer_q8_0.gguf`, auto-resolved `BF16`-first into `~/.cache/huggingface`; zero binary weights tracked in Git) & tracked SHA-256 manifest.
- `src/muse_sparse/`: Core `NoPE-Indexer` package (`attention/nope_indexer.py`, `attention/experimental_bg_summary_v2.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `eval/paired_bg_ratio_eval.py`, `eval/nope_indexer_quantized_suite.py`).
- `llama_cpp/`: Native C++/CUDA `llama.cpp` `NoPE-Indexer` backend (`Q4_0 __dp4a` + FP16 `WMMA` TensorCores), patch, one-command CUDA builder, and usage guide ([`llama_cpp/README.md`](llama_cpp/README.md)).
- `scripts/` & `docker/`: Chart renderer ([`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)), `BF16 / GGUF v3` exporter ([`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)), `llama.cpp` & paired `bg_ratio` benchmark scripts ([`scripts/benchmark_llama_cpp_e2e.py`](scripts/benchmark_llama_cpp_e2e.py), [`scripts/run_int4_quality_and_paired_bg_sweep.py`](scripts/run_int4_quality_and_paired_bg_sweep.py)), Docker launcher ([`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)), and OpenAI API verifier ([`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)).
- `reports/` & `results/`: Complete quantitative reports ([`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md), [`reports/experimental_background_summary_v2_design.md`](reports/experimental_background_summary_v2_design.md)) and raw benchmark JSONs ([`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json), [`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)).
- `tests/`: Automated unit, fused-kernel, native `llama.cpp`, background-summary, serving/Docker, hygiene/zero-leak, and multilingual README verification tests (`python3 -m unittest discover -s tests -p "test_*.py"`).
- *Historical note*: Earlier exploratory sparse-attention prototypes and negative-result analyses are preserved for reference in [`archive/README.md`](archive/README.md).

---

## 6. License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`; upstream specification at [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)) — see [`LICENSE`](LICENSE) for full terms. Meta's base `Muse-Glimmer-1.5-30B` checkpoints remain strictly read-only and governed by Meta's upstream model license.
