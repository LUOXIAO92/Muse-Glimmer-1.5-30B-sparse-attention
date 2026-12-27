# Muse-Glimmer-1.5-30B Sparse Attention (`NoPE-Indexer`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** is a drop-in sparse-attention module, fused Triton prefill/decode runtime, one-click multimodal `vLLM` Docker server, and `BF16 / GGUF v3` exporter for Meta's **`Muse-Glimmer-1.5-30B`**. It compresses only the **13 Global NoPE layers** while keeping **100% of the `30.5B` language backbone and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA, zero short-context drift), transferring zero-shot (`0` retraining steps) from `BF16` directly onto **4-bit `NVFP4` and `GGUF Q4_K_M`** on a single 32 GB GPU.

- **Full Quantized Benchmarks & `1k–128k` Prefill Tables (`±1σ` SE)**: [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) ([`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json))
- **Complete Serving Configuration & `BF16 / GGUF v3` Export Reference**: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## Highlights

- **100% Frozen Backbone & Zero Short-Context Drift**: Leaves all **39 local sliding-window layers (`SWA-2048`, `78 MiB` fixed KV)** and the **`1.8B ViT-G/14` vision encoder** untouched, routing only the **13 Global NoPE layers (`[3, 7, 11, ..., 51]`)**. Whenever `seq_len <= budget`, attention falls through to exact unmodified Full Attention.
- **Single `68.38 MiB` `FP8` Indexer Across `BF16`, `NVFP4`, & `GGUF Q4_K_M` (`0` Retraining)**: The bundled [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) checkpoint (`67.76M` parameters, unpacked to `FP32` compute) transfers zero-shot across both official Meta **`NVFP4`** (`14.59 GiB`, peak `20.36 GiB` @ `128k`) and **`GGUF Q4_K_M`** (`15.74 GiB`, peak `21.46 GiB` @ `128k`) on a single 32 GB GPU.
- **Tiny `4-Bit Index Cache` (`72 B/vec`) with Uncompressed `BF16` Main KV**: Both quantized engines keep the main attention KV cache uncompressed in `BF16` (`1,664 MiB @ 128k` across 13 Global layers) and compress only the `4`-token indexer keys to **`4.5-bit` (`72 B/vec`: `FP4` on `NVFP4`, `INT4` on `GGUF Q4_K_M`)** — occupying just **`58.5 MiB` at `128k`** (`468 MiB` at `1M`, `3.56×` smaller than `BF16`).
- **Linear `O(N)` `1k–128k` Prefill (`2.66×–3.71×` Global-13 Speedup)**: Fused Triton `Exact-Q 4×4 → P=16` block-sparse prefill holds flat `6,558–6,927 tok/s` (`NVFP4`) and `3,102–3,161 tok/s` (`GGUF Q4_K_M`) all the way to `128k`, cutting `128k` end-to-end TTFT from `26.5 s` to **`20.0 s` (`4k` default) / `18.9 s` (`1k` extreme)** on `NVFP4` and from `48.8 s` to **`42.3 s` / `41.5 s`** on `GGUF Q4_K_M`.
- **Statistical Parity with `BF16 Full Attention` & Same-Checkpoint `Background Summary` Toggle**: At the recommended **`4,096` default budget (`32×` compression @ `128k`)**, both `NVFP4` and `GGUF Q4_K_M` achieve **`98.5%–99.4%` 4-horizon `RULER` (`16k–128k`, `n=52`)** and sit within `±1–1.5σ` of `BF16 Full Attention` across `MLCR 94.4k` (`n=28`), `MMMU Pro` (`n=60`), and `ScreenSpot-Pro` (`n=48`). Toggle `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` on the same checkpoint to trade diffuse-document smoothness (`ON`) against peak speed and exact localized grounding (`OFF`) at extreme **`1,024` (`1k`)** budgets.

---

## 1. How NoPE-Indexer Works

![NoPE-Indexer Architecture](assets/nope_indexer_architecture.png)

- **Decoupled From `k_proj`, Direct From Full `6,656`-Dim Hidden States**: `Muse-Glimmer-1.5-30B`'s 13 Global NoPE layers use aggressive `16:1` GQA (`32 Q : 2 KV`, `head_dim = 128`), compressing base keys down to `256` dimensions. `NoPE-Indexer` bypasses that bottleneck by projecting directly from the post-norm `6,656`-dim hidden state into dedicated Pure-NoPE (`rope_theta = 0`) indexer heads (`2 Q : 1 KV` per KV group, `d = 128`).
- **Exact-Q `4×4 → P=16` Scoring (Zero Query Averaging, Zero Bounding-Box False Positives)**: Every token scores its own exact single-token query `q_t` against `4`-token linear-mean, unit-RMS normalized key summaries (`4` sub-blocks per `16`-token physical KV page). Page importance is the maximum across its `4` sub-blocks, and prefill coalesces `16`-token query tiles strictly *after* dot-product scoring via causal **tile-max** — eliminating query dilution and phantom distractor collisions.
- **4-Bit Index Cache (`FP4` / `INT4`) + Optional `Background Summary` Online-LSE Merge**: Storing `4`-token sub-block keys in `4.5-bit` (`72 B/vec`) takes `58.5 MiB` total across all 13 Global layers at `128k` while main attention attends to unmodified `BF16` KV pages. When `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, unselected pages are folded into dyadic `64 × 2^m` coarse summaries and merged via zero-double-counting `Online-LSE`; setting `0` allocates `100%` of the budget to exact `16`-token pages.

---

## 2. Quantized Benchmarks & 1k–128k Prefill Speed

![NoPE-Indexer Quantized Hero Benchmarks with ±1σ Error Bars](assets/nope_indexer_quantized_hero.png)

**Controlled Comparison & Fairness**: Both 4-bit engines loaded the **identical `68.38 MiB` `FP8` `NoPE-Indexer` checkpoint** (`0` retraining steps, identical unpacked `FP32` compute), **identical uncompressed `BF16` Main Attention KV Caches** (`1,664 MiB @ 128k`, `78 MiB` bounded `SWA-2048`), and **identical `72 B/vec` (`58.5 MiB @ 128k`) `4-Bit Index Caches`** (`FP4` on `NVFP4` vs. `INT4` on `GGUF Q4_K_M`). Every empirical metric above plots **`±1σ` standard error (SE)** bars alongside exact sample sizes (`n=...`).

- **`1k → 128k` Prefill Wall-Clock Time (`TTFT`, Panel A)**: Full Attention's 13 Global layers grow quadratically from `30.8 ms` (`1k`) to `9,925 ms` (`128k`, `37.4%` of `NVFP4` TTFT). `NoPE-Indexer` has zero short-context tax at `1k–4k` and turns `128k` Global-13 attention **`2.66×–3.71×` faster on `NVFP4`** (`26.5 s → 20.0 s` at `4k` default / `18.9 s` at `1k` extreme, `1.32×–1.40×` end-to-end) and **`2.72×–3.63×` faster on `GGUF Q4_K_M`** (`48.8 s → 42.3 s` / `41.5 s`, `1.15×–1.18×` end-to-end), with `<= 20.36 GiB` (`NVFP4`) and `<= 21.46 GiB` (`GGUF Q4_K_M`) peak VRAM on a single 32 GB GPU.
- **Horizontal Accuracy Parity vs. `BF16 Full Attention` Reference (Panel B, `±1σ` SE)**:
  - **`MLCR 94.4k` (`n=28`, binomial `SE ≈ ±7.8%–8.5%`)**: `BF16 Full` `78.6 ± 7.8%` vs. `NVFP4 4k` **`75.0 ± 8.2%`** (`Full 71.4 ± 8.5%`) and `GGUF Q4_K_M 4k` **`71.4 ± 8.5%`** (`Full 71.4 ± 8.5%`).
  - **`MMMU Pro` (`n=60`, binomial `SE ≈ ±5.8%–6.3%`)**: `BF16 Full` `61.7 ± 6.3%` vs. `NVFP4 4k` **`63.3 ± 6.2%`** (`Full 65.0 ± 6.2%`) and `GGUF Q4_K_M 4k` **`71.7 ± 5.8%`** (`Full 71.7 ± 5.8%`).
  - **`ScreenSpot-Pro` (`n=48`, binomial `SE ≈ ±6.7%–7.0%`)**: `BF16 Full` `62.5 ± 7.0%` vs. `NVFP4 4k` **`64.6 ± 6.9%`** (`66.7 ± 6.8%` `BG OFF`) and `GGUF Q4_K_M 4k` **`66.7 ± 6.8%`** (`68.8 ± 6.7%` `BG OFF`).
  - **`RULER 128k` (`n=13` subtasks, `±1σ` subtask SEM)**: `BF16 Full` `100.0%` vs. `NVFP4 4k` **`99.2 ± 0.8%`** and `GGUF Q4_K_M 4k` **`96.2 ± 3.9%`** (`100.0%` `BG OFF`), with 4-horizon (`16k–128k`, `n=52`) averages of **`99.0 ± 0.8%`** (`NVFP4 4k`) and **`98.5 ± 1.1%`** (`GGUF Q4_K_M 4k`; `99.4 ± 0.6%` `BG OFF`).
  - **Honest Finite-Sample Variance Interpretation**: On `MMMU Pro` (`n=60`), `ScreenSpot-Pro` (`n=48`), and `MLCR` (`n=28`), every 4-bit quantized and `NoPE-Indexer 4k` score overlaps the `BF16 Full Attention` reference within `±1–1.5σ` (binomial sampling variance + greedy Chain-of-Thought trajectory bifurcation). Rather than claiming 4-bit quantization exceeds `BF16` intelligence, these overlapping `±1σ` intervals establish **statistically indistinguishable parity with `BF16 Full Attention`**.
- **Large-Sample `262,144`-Token `32k` KL Isolates Backbone Quantization Physics (Panel C2)**: Measured over `n=8` held-out `32k` trajectories (`262,144` token positions across 4 families), `GGUF Q4_K_M`'s dense quantization floor against `BF16 Full` is **`0.0556 ± 0.0290`** — **`3.10×` lower** than `NVFP4`'s **`0.1724 ± 0.1490`**, and its intra-backbone `NoPE-Indexer` KL stays **`0.0174` at `4k` / `0.0538` at `1k`** (`2.0×–5.2×` lower than `NVFP4`'s `0.0425` / `0.0896`). Because both backbones share identical `BF16` main KV, identical `72 B/vec` 4-bit index caches, and the identical indexer checkpoint, this gap cleanly isolates **`W4A16 + Q6_K`** smooth activations vs. **`W4A4`** dynamic 4-bit MLP activation quantization.
- **Extreme `1k` (`1,024` Budget) — `Background Summary ON` vs. `OFF` (Panel D)**: Toggling `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` on the same checkpoint reveals a clear operating tradeoff at `128×` compression (`1,024` tokens): **`ON`** cuts `32k` diffuse-document aggregation KL by **`-3.1%` on `NVFP4` (`0.1214` vs. `0.1253`)** and **`-8.7%` on `GGUF Q4_K_M` (`0.0772` vs. `0.0846`)** while aiding holistic reasoning (`MMMU Pro @ 1k`: `65.0%` vs. `61.7%` on `NVFP4`; `66.7%` vs. `65.0%` on `GGUF Q4_K_M`), whereas **`OFF`** hands `100%` of the `1,024` budget to exact `16`-token pages — accelerating `128k` Global-13 prefill to **`3.71×`** and lifting sharp UI/retrieval grounding (`ScreenSpot-Pro @ 1k`: `64.6%` vs. `60.4%` on both backbones; `RULER 4-Len`: `93.7 ± 3.0%` vs. `91.5 ± 3.5%` on `NVFP4`).

---

## 3. Quickstart: One-Click Multimodal vLLM Docker Serving

Deploy Meta's read-only `Muse-Glimmer-1.5-30B-NVFP4` checkpoint with `NoPE-Indexer` enabled across both **Vision + Text** (`LANGUAGE_MODEL_ONLY=0` default) via Docker Compose:

```bash
cp .env.example .env
# Edit MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 in .env, then launch:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **Default Settings**: `MUSE_SPARSE_MODE=nope_indexer`, `MUSE_SPARSE_BUDGET=4096`, `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, `MUSE_SPARSE_INDEX_CACHE=fp4`, `LANGUAGE_MODEL_ONLY=0`, `LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`.
- **Extreme `1k` Budget (`Background Summary OFF`)**: Override `MUSE_SPARSE_BUDGET=1024 MUSE_SPARSE_BACKGROUND_SUMMARY=0 docker compose up -d`.
- **Optional Text-Only Mode**: Set `LANGUAGE_MODEL_ONLY=1` to skip loading the `1.8B ViT-G/14` vision tower.
- **Verify Live Endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, Needle & Multimodal)**:

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

Full 19-variable Docker & serving reference: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md).

---

## 4. One-Click BF16 Packaging & GGUF v3 Export

Package a HuggingFace `BF16` directory with the 13-layer `NoPE-Indexer` companion shard (`model-sparse-indexer.safetensors`, zero base checkpoint modification) and export standards-compliant **`GGUF v3`** binaries (`blk.{bid}.indexer.*` + `{arch}.attention.indexer.*` metadata) via [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py):

```bash
# 1. Zero-copy package frozen BF16 base shards + NoPE-Indexer companion shard:
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. Export full streaming GGUF v3 binary (or compact standalone indexer GGUF v3):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. Validate GGUF v3 header, alignment, metadata, and indexer tensor specs:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

- **GGUF Runtime Note**: All `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` benchmarks reported above were executed on our bit-exact PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)), constructed in-memory from the read-only official Meta `BF16` checkpoint (since Meta published only `BF16` and `NVFP4`), alongside our verified `GGUF v3` binary exporter above; upstream `llama.cpp` C++ does not yet include native `Muse-Glimmer-1.5` architecture support.

---

## 5. Repository Layout & Bundled Weights

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) & [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json): Bundled `68.38 MiB` `FP8`-packed 13-layer `NoPE-Indexer` weights & SHA-256 manifest.
- `src/muse_sparse/`: Active `NoPE-Indexer` package (`attention/nope_indexer.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `replay/train_nope_indexer.py`, `eval/nope_indexer_quantized_suite.py`).
- `scripts/` & `docker/`: Chart renderer ([`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)), `BF16 / GGUF v3` exporter ([`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)), Docker launcher ([`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)), and OpenAI API verifier ([`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)).
- `reports/` & `results/`: Complete quantitative reports ([`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)) and raw benchmark JSON ([`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)).
- `tests/`: Automated CPU-safe unit, serving/Docker, hygiene/zero-leak, and multilingual README verification tests (`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`).
- *Historical note*: Earlier exploratory sparse-attention prototypes and negative-result analyses are preserved for reference in [`archive/README.md`](archive/README.md).

---

## 6. License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`; upstream specification at [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)) — see [`LICENSE`](LICENSE) for full terms. Meta's base `Muse-Glimmer-1.5-30B` checkpoints remain strictly read-only and governed by Meta's upstream model license.
