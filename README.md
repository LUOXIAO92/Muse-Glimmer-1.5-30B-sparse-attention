# Muse-Glimmer-1.5-30B Sparse Attention (`NoPE-Indexer`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** is a drop-in sparse-attention module, fused Triton prefill/decode runtime, one-click multimodal `vLLM` Docker server, and zero-dequantization `GGUF v3` injector/exporter for Meta's **`Muse-Glimmer-1.5-30B`**. It routes only the **13 Global NoPE layers** while keeping **100% of the `30.5B` language backbone (`39` local `SWA-2048` layers, `78 MiB` fixed KV) and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA, zero short-context drift whenever `seq_len <= budget`), transferring zero-shot (`0` retraining steps) from a single **`68.38 MiB` `FP8` checkpoint** directly onto **4-bit `NVFP4` and `GGUF Q4_K_M`** on one 32 GB GPU.

- **HuggingFace Weights (`safetensors` & Companion `GGUF v3`)**: [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)
- **Full End-to-End Speed (`1k–256k`), `39-SWA` Breakdown, & Quantized Benchmarks (`±1σ` SE)**: [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) ([`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json))
- **Complete Serving Configuration & `BF16 / GGUF v3` Export Reference**: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## Table of Contents

- [1. Benchmarks & End-to-End Speed (1k–256k)](#1-benchmarks--end-to-end-speed-1k256k)
- [2. Quickstart: One-Click Multimodal vLLM Docker Serving](#2-quickstart-one-click-multimodal-vllm-docker-serving)
- [3. One-Click Community Quantized GGUF Fusion & GGUF v3 Export](#3-one-click-community-quantized-gguf-fusion--gguf-v3-export)
- [4. Technical Reference: Architecture, Background Summary Math & Paper Provenance](#4-technical-reference-architecture-background-summary-math--paper-provenance)
  - [4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer](#41-decoupled-pure-nope-44--p16-page-indexer)
  - [4.2 Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge](#42-adaptive-background-summary--zero-double-counting-online-lse-merge)
  - [4.3 Literature & Theoretical Provenance](#43-literature--theoretical-provenance)
- [5. Repository Layout & Bundled Weights](#5-repository-layout--bundled-weights)
- [6. License](#6-license)

---

## 1. Benchmarks & End-to-End Speed (1k–256k)

![NoPE-Indexer Quantized Hero Benchmarks with ±1σ Error Bars](assets/nope_indexer_quantized_hero.png)

![All-Linear 1k-256k End-to-End Speed and 39-SWA Breakdown with ±1σ Error Bars](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **Proportional Linear-X (`0→256k` / `0→128k`) Visual Comparison**: [`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) — companion all-linear X & Y view showing `≥64k` spans `75%` of the `0–256k` token axis (`O(N)` rays vs. `O(N²)` parabolas).

- **Controlled Zero-Shot Setup & `4-Bit Index Cache` (`72 B/vec`)**: Both 4-bit engines load the **identical `68.38 MiB` `FP8` `NoPE-Indexer` checkpoint** ([`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors), `0` retraining steps, unpacked to `FP32` compute), **identical uncompressed `BF16` Main Attention KV Caches** (`1,664 MiB` @ `128k`, `3,328 MiB` @ `256k` across 13 Global layers, plus **`78 MiB`** bounded `SWA-2048` across 39 local layers), and **identical `72 B/vec` `4-Bit Index Cache`** (**`58.5 MiB`** @ `128k`, `117.0 MiB` @ `256k`, `3.56×` smaller than `BF16`: `FP4` on `NVFP4`, `INT4` on `GGUF Q4_K_M`). Every speed and layer-breakdown panel uses a **strictly linear Y-axis** with **`±1σ`** standard error (SE) bars.
- **All-Linear `1k → 256k` End-to-End `TTFT` & `Prefilling Throughput` (Single 32 GB GPU)**:
  - **Production `vLLM V1 + FULL CUDAGraph` (`NVFP4`, `14.59 GiB` weights, `0%` prefix cache)**: `Full Attention` prefill collapses **`-64.6%`** (`11,238 → 3,977 tok/s`), pushing `256k` TTFT to **`65.9 ± 0.10 s`**. `NoPE-Indexer` holds a flat `7,765–8,757 tok/s` plateau at `256k`, cutting TTFT to **`33.8 ± 0.08 s` (`4k` default, `1.95×`)**, **`30.9 ± 0.06 s` (`4k BG OFF`, `2.13×`)**, and **`29.9 ± 0.13 s` (`1k BG OFF`, `2.20×`)** — saving **`32.2–36.0 s`** per request.
  - **`GGUF Q4_K_M` Static-KV + 52-Layer `CUDAGraph` (`15.74 GiB` weights, Peak `21.66 GiB` @ `256k`)**: `Full Attention` drops **`-31.5%`** (`3,567 → 2,444 tok/s`, **`107.2 ± 0.06 s`** TTFT @ `256k`). `NoPE-Indexer` holds flat at **`3,298–3,369 tok/s`**, cutting `256k` TTFT to **`79.5 ± 0.02 s` (`4k` default, `1.35×`)**, **`78.9 ± 0.00 s` (`4k BG OFF`, `1.36×`)**, and **`77.8 ± 0.01 s` (`1k BG OFF`, `1.38×`)**.
- **`1k → 256k` `CUDAGraph Decode TPS` (Single-Stream & Concurrent)**: After the `1k → 2k` step where all 39 `SWA-2048` layers saturate their `2,048`-token window (`75.1 → 68.8 tok/s` on `vLLM`; `56.1 → 55.0 tok/s` on `GGUF Q4_K_M`), fused 4-bit `NoPE-Indexer` overtakes `Full Attention` at long horizons — raising `256k` `c=1` Decode TPS from `58.3` to **`63.8–64.8 tok/s` (`+9.4%..+11.1%`) on `vLLM`** and from `49.1` to **`51.8–52.2 tok/s` (`+5.5%..+6.3%`) on `GGUF Q4_K_M`**, plus **`+3.7%..+5.5%` at `64k (c=4)`** (`243.2–247.4 vs. 234.4 tok/s`) and **`+4.5%..+6.5%` at `128k (c=2)`** (`123.4–125.8 vs. 118.1 tok/s`).
- **`39-Layer SWA-2048` vs. `13-Layer Global` vs. `52-Layer MLP` Breakdown (`1k → 128k`)**: All 39 `SWA-2048` layers scale strictly linearly (`86.7 ms → 5.68 s`), whereas just 13 Global Full-Attention layers tie all 39 SWA layers at `64k` (`2.83 s` each, `26.8%`) and overtake both `39-SWA` (`22.4%`) and `52-MLP` (`38.5%`) as the `#1` bottleneck at `128k` (`9.95 s`, **`39.2%`** on `NVFP4`). `NoPE-Indexer` shrinks `13-Global` by **`2.63×–3.63×` (`NVFP4`)** and **`2.69×–3.57×` (`GGUF Q4_K_M`)**, pulling them back below `39-SWA` (while Amdahl's Law explains the E2E ratio: hardware `W4A4` `NVFP4` spends `38.5%` in `52-MLP` vs. `65.0%` in software-dequantized `GGUF Q4_K_M`).
- **Statistical Parity with `BF16 Full Attention` (`±1σ` SE)**: At the **`4,096` default budget** (`32×` compression @ `128k`), `NVFP4` and `GGUF Q4_K_M` achieve **`99.0 ± 0.8%`** and **`98.5 ± 1.1%`** (`99.4 ± 0.6%` `BG OFF`) across 4-horizon `RULER` (`16k–128k`, `n=52`; `128k`: `99.2 ± 0.8%` & `96.2 ± 3.9%` vs. `BF16 Full` `100.0%`), and overlap **`BF16 Full Attention`** within `±1–1.5σ` across `MLCR 94.4k` (`n=28`: `75.0 ± 8.2%` & `71.4 ± 8.5%` vs. `78.6 ± 7.8%`), `MMMU Pro` (`n=60`: `63.3 ± 6.2%` & `71.7 ± 5.8%` vs. `61.7 ± 6.3%`), and `ScreenSpot-Pro` (`n=48`: `64.6 ± 6.9%` & `66.7 ± 6.8%` vs. `62.5 ± 7.0%`) — establishing **statistically indistinguishable parity** under finite-sample binomial variance rather than claiming 4-bit quantization exceeds `BF16`.
- **`262,144`-Token `32k` KL & Extreme `1k` `Background Summary ON` vs. `OFF`**: Over `n=8` held-out `32k` trajectories (`262,144` tokens), `GGUF Q4_K_M`'s dense quantization floor vs. `BF16 Full` is **`0.0556 ± 0.0290`** — **`3.10×` lower** than `NVFP4`'s **`0.1724 ± 0.1490`** (`4k`/`1k` intra-backbone sparse KL `0.0174`/`0.0538` vs. `0.0425`/`0.0896`), isolating **`W4A16 + Q6_K`** smooth activations vs. **`W4A4`** dynamic 4-bit MLP quantization. At extreme `1,024` (`1k`) budget, `MUSE_SPARSE_BACKGROUND_SUMMARY=1` (`ON`) cuts `32k` diffuse-document KL by **`-3.1%` (`NVFP4`) / `-8.7%` (`GGUF Q4_K_M`)** and aids `MMMU Pro @ 1k` (`65.0%` / `66.7%`), whereas `=0` (`OFF`) routes `100%` of the `1,024` tokens to exact `16`-token pages for `2.20×` `256k` TTFT and sharper localized grounding (`ScreenSpot-Pro @ 1k`: `64.6%` vs. `60.4%`).

---

## 2. Quickstart: One-Click Multimodal vLLM Docker Serving

Deploy Meta's read-only `Muse-Glimmer-1.5-30B-NVFP4` checkpoint with `NoPE-Indexer` enabled across both **Vision + Text** (`LANGUAGE_MODEL_ONLY=0` default) via Docker Compose:

```bash
cp .env.example .env
# Set MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 in .env, then launch:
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

## 3. One-Click Community Quantized GGUF Fusion & GGUF v3 Export

### Option A: One-Click Fusion with Pre-Quantized Community GGUFs (`inject-gguf` — Zero BF16 Required, Zero Re-Quantization)

Because `NoPE-Indexer` keeps **100% of the `30.5B` language backbone strictly frozen**, you do **not** need the `61 GB` `BF16` checkpoint—and never need to dequantize or re-quantize—to pair `NoPE-Indexer` with community quantizations (`GSQ-RCO-IQ3_S`, Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`, `MXFP4`, single `.gguf` or multi-shard split `*-00001-of-0000N.gguf`). The `inject-gguf` subcommand in [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) streams every base quantized tensor **100% bit-for-bit identically** (`< 128 MiB` host RAM, preserving all official `0..39` and custom `ggml_type` blocks, `imatrix` / tokenizer metadata, and auto-detected `general.architecture`) while appending the 13-layer `NoPE-Indexer` tensors (`+127.4 MiB` in default `f16`, `+67.7 MiB` with `--indexer-type q8_0`, plus optional `+4.3 MiB` `--include-background-summary`). Pass `--indexer-path` explicitly as a HuggingFace `repo_id` (auto-download), local `.safetensors`, standalone companion `.gguf` (`./nope_indexer_f16.gguf`), or downloaded HuggingFace folder:

```bash
# 1. Fuse directly from HuggingFace Hub (or pass --indexer-path ./nope_indexer_fp8.safetensors / ./nope_indexer_f16.gguf):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. Fuse into a multi-shard split community GGUF using local weights (auto-discovers shards 1..N; Q8_0 + Background Summary):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. Inspect backbone quantization histogram + injected NoPE-Indexer metadata & tensors:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### Option B: Frozen BF16 Packaging & Direct GGUF v3 Export (`merge-bf16` / `export-gguf`)

When starting from a HuggingFace `BF16` directory, zero-copy link the strictly read-only base shards alongside the 13-layer `NoPE-Indexer` companion shard (`model-sparse-indexer.safetensors`) and stream standards-compliant **`GGUF v3`** binaries (`blk.{bid}.indexer.*` + `{arch}.attention.indexer.*` metadata; see [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) for `export-standalone-gguf` and `prepare-hf-release`):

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

- **GGUF Runtime Note**: All `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` benchmarks in Section 1 were executed on our bit-exact PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)), constructed in-memory from the read-only official Meta `BF16` checkpoint alongside our verified `GGUF v3` binary exporter above; upstream latest `llama.cpp` natively supports dense `muse-glimmer` and defines matching `blk.{bid}.indexer.*` / `{arch}.attention.indexer.*` GGUF slots, while `NoPE-Indexer` sparse routing kernels are not yet wired into upstream `muse-glimmer.cpp`.

---

## 4. Technical Reference: Architecture, Background Summary Math & Paper Provenance

### 4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer

![NoPE-Indexer Architecture](assets/nope_indexer_architecture.png)

- **Decoupled From `k_proj`, Direct From Full `6,656`-Dim Hidden States**: `Muse-Glimmer-1.5-30B`'s 13 Global NoPE layers use `16:1` GQA (`32 Q : 2 KV`, `head_dim = 128`), compressing base keys down to `256` dimensions. `NoPE-Indexer` bypasses that bottleneck by projecting directly from the post-norm `6,656`-dim hidden state into dedicated Pure-NoPE (`rope_theta = 0`) indexer heads (`2 Q : 1 KV` per KV group, `d = 128`).
- **Exact-Q `4×4 → P=16` Scoring (Zero Query Averaging, Zero Bounding-Box False Positives)**: Every token scores its own exact single-token query `q_t` against `4`-token linear-mean, unit-RMS normalized key summaries (`4` sub-blocks per `16`-token physical KV page). Page importance is the maximum across its `4` sub-blocks, and prefill coalesces `16`-token query tiles strictly *after* dot-product scoring via causal **tile-max** — eliminating query dilution and phantom distractor collisions.
- **`4-Bit Index Cache` (`FP4` / `INT4`) with Unmodified `BF16` Main KV**: Storing `4`-token sub-block keys at `72 B/vec` takes `58.5 MiB` total across all 13 Global layers at `128k`, while main attention reads unmodified `BF16` physical KV pages.

### 4.2 Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge

![Global NoPE Layer Block Architecture with Switchable Background Summary](assets/nope_indexer_background_summary.svg)

Across each of the 13 Global NoPE layers (`[3, 7, 11, ..., 51]`, `32 Q : 2 KV` with GQA group $g = \lfloor h / 16 \rfloor$, head dimension $d = 128$, and `rope_theta = 0`), the frozen backbone maps post-norm hidden states $h _ t \in \mathbb{R}^{6656}$ to scaled `qk_norm` queries and keys, values, and pre-output sigmoid gates (`gate_proj`):

$$
\tilde{q}_{t,h} = 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right), \qquad \tilde{k}_{j,g} = \mathrm{QKNorm}\left(W_K^{(g)} h_j\right), \qquad v_{j,g} = W_V^{(g)} h_j, \qquad g_{t,h} = \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
$$

Whenever sequence length $N > B _ {\text{eff}}$ and `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, `NoPE-Indexer` selects exact `P = 16` pages $\mathcal{S} _ {t,g}$ (combining fixed sink/tail anchors $\mathcal{S} _ {\text{anc}}$ and top-K retrieved pages $\mathcal{S} _ {\text{topk}}$), while unselected past tokens are compressed and merged in four stages:

#### Stage 1 — 64-Token Value-Salience & Intra-Block Slot-Residual Pooling

Every contiguous `64`-token block (`4` physical `P = 16` pages, valid token count $c _ n = \min(64, N - 64n)$) is pooled per KV head $g$ using value-salience weights $\pi _ {n,i}^{(g)}$ (masked to $-\infty$ for padded slots $i \ge c _ n$) and zero-initialized `SiLU` slot-residual MLPs with learnable intra-block slot embeddings $E _ K$ and $E _ V$ in $\mathbb{R}^{64 \times 128}$:

$$
\pi_{n,i}^{(g)} = \frac{\exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,i}^{(g)} \rangle\right)}{\sum_{j=0}^{c_n - 1} \exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,j}^{(g)} \rangle\right)}, \qquad \phi_K^{(g)}(z) = W_{\text{bg},K2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},K1}^{(g)} z\right), \qquad \phi_V^{(g)}(z) = W_{\text{bg},V2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},V1}^{(g)} z\right)
$$

$$
\bar{K}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\left(\tilde{K}_{n,i}^{(g)} + E_{K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(V_{n,i}^{(g)} + \phi_V^{(g)}\left(V_{n,i}^{(g)} + E_{V,i}^{(g)}\right)\right)
$$

#### Stage 2 — Parameter-Free Dyadic Pyramid & Active-Budget Conservation

Bounded by the adaptive summary cap $C _ {\max}$ (`64` at `1k`, `128` at `2k`, `512` at `4k`, `1,024` at `8k+`), base summaries merge with **zero extra learned parameters** into dyadic super-blocks of span $B _ {\text{bg}} = 64 \cdot 2^m$ over group $\mathcal{G} _ b$, preventing summary slots $N _ {\text{bg}}$ from ever starving exact `P = 16` pages:

$$
C_{\text{eff}} = \min\left(\lceil N / 64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}}\right), \qquad m = \max\left(0, \left\lceil \log_2\left(\frac{N}{64 \cdot C_{\text{eff}}}\right) \right\rceil\right), \qquad N_{\text{bg}} = \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{eff}}
$$

$$
\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{K}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{V}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{dyn}} + N_{\text{bg}} \le B_{\text{eff}}
$$

#### Stage 3 — Disjoint Remainder Count & Zero-Double-Counting Log-Mass Bias

Over the physical `P = 16` pages $\mathcal{P} _ b$ inside super-block $b$ (each holding $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ valid tokens), pages already selected in $\mathcal{S} _ {t,g}$ are excluded from the remainder count $n _ {\text{rem},t,b}^{(g)}$ (zero double-counting), and any block overlapping or succeeding the active prefill query tile start $t _ {\text{start}}$ is masked out (zero future leakage), adding exact log-mass bias $+\ln n _ {\text{rem},t,b}^{(g)}$ only where $n _ {\text{rem},t,b}^{(g)} > 0$:

$$
n_{\text{rem},t,b}^{(g)} = \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p, \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \frac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}
$$

$$
L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}
$$

#### Stage 4 — Calibrated Pre-Gate Online-LSE Partition Merge & Runtime Switch

Combining exact selected-page attention output $u _ {\text{slc},t}^{(h)}$ and log-sum-exp $L _ {\text{slc},t}^{(h)}$ with horizon-remainder scaling $\gamma _ {\text{rem},t}^{(g)}$ (over total unselected tokens $N _ {\text{rem},t}^{(g)}$) and per-head query-gate calibration $\psi _ {t,h}$ fuses both partitions in $O(1)$ register space **strictly before** frozen multiplicative gating (`gate_proj`) and output projection (`o_proj`):

$$
\gamma_{\text{rem},t}^{(g)} = \min\left(1, \frac{B_{\text{slc}}}{\max\left(1, N_{\text{rem},t}^{(g)}\right)}\right), \qquad \psi_{t,h} = \delta_h + \left\langle w_{\psi,h}, [\tilde{q}_{t,h} ; g_{t,h}] \right\rangle, \qquad \lambda_{\text{bg},t}^{(h)} = \sigma\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right)
$$

$$
u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)}, \qquad y_t = W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
$$

Setting `MUSE_SPARSE_BACKGROUND_SUMMARY=0` on the identical `68.38 MiB` checkpoint forces $N _ {\text{bg}} = 0$ and $\lambda _ {\text{bg},t}^{(h)} = 0$ (so $u _ {\text{fused},t}^{(h)}$ equals $u _ {\text{slc},t}^{(h)}$), routing `100%` of $B _ {\text{eff}}$ to exact `P = 16` pages.

### 4.3 Literature & Theoretical Provenance

`Background Summary` synthesizes three established sparse-attention and exact softmax-partition principles, adapted specifically to `Muse-Glimmer-1.5-30B`'s frozen Global NoPE (`rope_theta = 0`) gated architecture:

- **Coarse-Compression + Fine-Selection Branch Decomposition & Intra-Block Slot MLP**: Builds on **DeepSeek Native Sparse Attention (NSA)** (Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025) and **InfLLM-v2** (2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)) — simplified from three branches to two on Global NoPE layers (because `39/52` layers already execute hardware `SWA-2048` local attention) and augmented with learnable `64`-slot intra-block positional embeddings $E _ K$ and $E _ V$ to preserve sub-block token order under NoPE (`rope_theta = 0`).
- **Value-Driven Salience Pooling, Unnormalized Key Cumulant Bound, & Parameter-Free Dyadic Pyramid**: Value-salience weighting draws on **Dynamic Mask Attention (DMA)** (2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)) and **Dynamic Memory Compression (DMC)** (Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024), keeping compressed keys unnormalized to satisfy Jensen's log-sum-exp cumulant bound without post-pooling `qk_norm` distortion, and scaling fixed `64`-token pooling to `128k–1M` contexts via our parameter-free dyadic $64 \cdot 2^m$ pyramid.
- **Disjoint Complement Masking, $+\ln n _ {\text{rem}}$ Multiplicity Bias, & Pre-Gate `Online-LSE` Partition Merge**: Exact two-partition log-sum-exp rescaling follows **Online Softmax** (Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)) and **FlashAttention** (Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022), combined with cluster-cardinality log-mass compensation $+\ln n _ {\text{rem}}$ from **Clustered / Multipole Attention** (Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825); Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)) — adding strict complement masking to exclude selected pages $\mathcal{S} _ {t,g}$ from super-block $\mathcal{P} _ b$ (zero double-counting) and fusing strictly before frozen multiplicative `gate_proj`.

---

## 5. Repository Layout & Bundled Weights

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) & [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json): Bundled `68.38 MiB` `FP8`-packed 13-layer `NoPE-Indexer` weights & SHA-256 manifest.
- `src/muse_sparse/`: Active `NoPE-Indexer` package (`attention/nope_indexer.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `replay/train_nope_indexer.py`, `eval/nope_indexer_quantized_suite.py`).
- `scripts/` & `docker/`: Chart renderer ([`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)), `BF16 / GGUF v3` exporter ([`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)), Docker launcher ([`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)), and OpenAI API verifier ([`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)).
- `reports/` & `results/`: Complete quantitative reports ([`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)) and raw benchmark JSONs ([`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)).
- `tests/`: Automated CPU-safe unit, serving/Docker, hygiene/zero-leak, and multilingual README verification tests (`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`).
- *Historical note*: Earlier exploratory sparse-attention prototypes and negative-result analyses are preserved for reference in [`archive/README.md`](archive/README.md).

---

## 6. License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`; upstream specification at [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)) — see [`LICENSE`](LICENSE) for full terms. Meta's base `Muse-Glimmer-1.5-30B` checkpoints remain strictly read-only and governed by Meta's upstream model license.
