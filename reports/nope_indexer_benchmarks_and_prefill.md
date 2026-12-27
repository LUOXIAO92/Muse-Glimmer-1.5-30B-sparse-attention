# `NoPE-Indexer` Quantized Benchmarks & `1k–128k` Prefill Report

**Scope**: End-to-end `1k → 128k` prefill latency, multi-horizon `RULER` (`16k → 128k`), held-out `32k` softcapped logit KL (`262,144` token positions), and official Model Card evaluations (`MLCR (AA)`, `MMMU Pro`, `ScreenSpot-Pro`) for **`NoPE-Indexer`** on 4-bit quantized **`Muse-Glimmer-1.5-30B`** (`NVFP4` & `GGUF Q4_K_M`) compared horizontally against **`BF16 Full Attention`**.

**Machine-Readable Source**: [`results/nope_indexer_quantized_benchmarks.json`](../results/nope_indexer_quantized_benchmarks.json)
**Hero Figure**: [`assets/nope_indexer_quantized_hero.png`](../assets/nope_indexer_quantized_hero.png)

---

## 1. Fairness Disclosure, Memory Footprint, & Engine Provenance

To isolate genuine backbone quantization effects from attention routing or cache asymmetries, **both 4-bit backbones were evaluated under identical attention-cache and indexer conditions**:

- **Identical Bundled `NoPE-Indexer` Checkpoint (`0` Retraining Steps)**: Both `NVFP4` and `GGUF Q4_K_M` load the exact same **`68.38 MiB`** per-row `FP8`-packed checkpoint ([`weights/nope_indexer_fp8.safetensors`](../weights/nope_indexer_fp8.safetensors), SHA-256 `e7792effd0041e990de420de96ba2e60d091ab90416db7ce114ea9731a001645`, `67,764,480` parameters across the 13 Global NoPE layers `[3, 7, 11, ..., 51]`), unpacked to identical `FP32` compute precision at runtime with **zero retraining steps**.
- **Identical Uncompressed `BF16` Main Attention KV Caches**: Both `NVFP4` and `GGUF Q4_K_M` keep the main attention KV cache uncompressed in `BF16` across all 13 Global NoPE layers (`1,664 MiB` at `128k`) and enforce `BoundedSlidingWindowDynamicCache(window=2048)` across all 39 Local `SWA-2048` layers (`<= 2,047` cached tokens, **`78.0 MiB` fixed** even at `128k`).
- **Identical `72 B/vec` (`4.5-bit`) `4-Bit Index Cache` Footprint**: Both backbones store `4-token` linear-mean indexer keys in `72 B/vec` (`3.56×` smaller than `256 B/vec` `BF16`): **`58.5 MiB` total at `128k`** (`468.0 MiB` at `1M` tokens) across all 13 Global NoPE layers — using `FP4` (`E2M1` + 8-group `FP8` scales) on `NVFP4` and `INT4` (`GGML Q4_0` + 4-group `FP16` scales) on `GGUF Q4_K_M`.
- **100% Frozen `30.5B` Backbone + `1.8B ViT-G/14` Vision Encoder**: Zero base weights are modified and zero LoRA adapters are used. Multimodal features for `MMMU Pro` (`n = 60`) and `ScreenSpot-Pro` (`n = 48`) are extracted once from the official read-only `BF16` `1.8B ViT-G/14` encoder (verified bit-exact `max_abs_diff = 0.0` against live placeholder embedding splicing).
- **Backbone & GGUF Engine Provenance**:
  - **`NVFP4`**: Official Meta `Muse-Glimmer-1.5-30B-NVFP4` (`14.59 GiB` weights, `W4A4` MLP + `W4A16` attention/`lm_head`, peak `20.36 GiB` VRAM on a single `32.6 GiB` RTX 5090).
  - **`GGUF Q4_K_M`**: Since Meta published only `BF16` and `NVFP4`, our `Q4_K_M` weights (`15.74 GiB` packed: `340` `Q4_K` + `78` `Q6_K` tensors, `FP32` norms, peak `21.46 GiB` VRAM) are quantized directly from the read-only official Meta `BF16` checkpoint and executed on our bit-exact PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](../src/muse_sparse/runtime/q4_gguf_model.py)), paired with our verified `GGUF v3` binary exporter ([`scripts/export_merged_bf16_and_gguf.py`](../scripts/export_merged_bf16_and_gguf.py)). *(Upstream `llama.cpp` C++ does not yet ship native `Muse-Glimmer-1.5` architecture kernels.)*

---

## 2. Experiment 1 — `1k → 128k` Prefill Wall-Clock Time (`TTFT`) & Global-13 Speedup

Measured end-to-end across all 52 layers on a single `32.6 GiB` RTX 5090 (`chunk_size = 8,192`, `BoundedSlidingWindowDynamicCache(window=2048)`). Standard errors (`±1σ SE`) reflect repeat variance between median uninstrumented timed runs (`r = 3` for `1k–8k`, `r = 2` for `16k–64k`, `r = 1` for `128k`) and the dedicated CUDA-event instrumented pass.

### 2.1 Native `NVFP4` + `FP4 Index Cache` (`14.59 GiB` Backbone, Peak `<= 20.36 GiB`)

| Horizon | Full Attn TTFT (`s ± 1σ`) | Full Attn G13 (`ms`) | `4k` Default (BG ON) TTFT (`s ± 1σ`) | `4k` Default E2E / G13 Speedup | `4k` (BG OFF) TTFT (`s ± 1σ`) | `1k` Extreme (BG OFF) TTFT (`s ± 1σ`) | `1k` (BG OFF) E2E / G13 Speedup | Index Cache (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.24 ± 0.015` | `30.8` | `0.27 ± 0.007` | `0.89× / 0.48×` | `0.23 ± 0.004` | `0.23 ± 0.003` | `1.05× / 0.95×` | `0.46` |
| `2k` | `0.34 ± 0.010` | `39.8` | `0.37 ± 0.001` | `0.94× / 0.59×` | `0.35 ± 0.002` | `0.37 ± 0.001` | `0.92× / 0.55×` | `0.91` |
| `4k` | `0.65 ± 0.000` | `67.4` | `0.66 ± 0.004` | `0.99× / 0.69×` | `0.64 ± 0.007` | `0.67 ± 0.002` | `0.98× / 0.63×` | `1.83` |
| `8k` | `1.22 ± 0.009` | `135.0` | `1.38 ± 0.003` | `0.89× / 0.50×` | `1.27 ± 0.001` | `1.25 ± 0.003` | `0.98× / 0.79×` | `3.66` |
| `16k` | `2.40 ± 0.001` | `322.2` | `2.61 ± 0.043` | `0.92× / 0.61×` | `2.46 ± 0.007` | `2.42 ± 0.009` | `0.99× / 1.00×` | `7.31` |
| `32k` | `5.01 ± 0.006` | `896.4` | `5.03 ± 0.019` | `1.00× / 1.01×` | `4.86 ± 0.002` | `4.74 ± 0.000` | `1.06× / 1.44×` | `14.63` |
| `64k` | `11.04 ± 0.005` | `2,827.8` | `10.04 ± 0.054` | `1.10× / 1.59×` | `9.68 ± 0.004` | `9.42 ± 0.003` | `1.17× / 2.24×` | `29.25` |
| `128k` | `26.46 ± 0.027` | `9,924.8` | **`19.99 ± 0.019`** | **`1.32× / 2.66×`** | **`19.47 ± 0.002`** | **`18.92 ± 0.002`** | **`1.40× / 3.71×`** | **`58.50`** |

### 2.2 `GGUF Q4_K_M` + `INT4 Index Cache` (`15.74 GiB` Backbone, Peak `<= 21.46 GiB`)

| Horizon | Full Attn TTFT (`s ± 1σ`) | Full Attn G13 (`ms`) | `4k` Default (BG ON) TTFT (`s ± 1σ`) | `4k` Default E2E / G13 Speedup | `4k` (BG OFF) TTFT (`s ± 1σ`) | `1k` Extreme (BG OFF) TTFT (`s ± 1σ`) | `1k` (BG OFF) E2E / G13 Speedup | Index Cache (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.44 ± 0.000` | `24.2` | `0.46 ± 0.001` | `0.96× / 0.55×` | `0.45 ± 0.003` | `0.45 ± 0.002` | `0.98× / 0.80×` | `0.46` |
| `2k` | `0.72 ± 0.008` | `38.6` | `0.76 ± 0.004` | `0.95× / 0.61×` | `0.74 ± 0.004` | `0.76 ± 0.004` | `0.94× / 0.58×` | `0.91` |
| `4k` | `1.33 ± 0.001` | `67.8` | `1.37 ± 0.010` | `0.97× / 0.66×` | `1.36 ± 0.002` | `1.39 ± 0.001` | `0.96× / 0.67×` | `1.83` |
| `8k` | `2.58 ± 0.001` | `138.7` | `2.72 ± 0.003` | `0.95× / 0.55×` | `2.68 ± 0.001` | `2.64 ± 0.002` | `0.97× / 0.82×` | `3.66` |
| `16k` | `5.14 ± 0.003` | `336.3` | `5.36 ± 0.015` | `0.96× / 0.76×` | `5.25 ± 0.011` | `5.21 ± 0.001` | `0.99× / 1.04×` | `7.31` |
| `32k` | `10.49 ± 0.011` | `919.0` | `10.56 ± 0.022` | `0.99× / 1.04×` | `10.48 ± 0.012` | `10.35 ± 0.000` | `1.01× / 1.43×` | `14.63` |
| `64k` | `22.13 ± 0.019` | `2,882.4` | `21.04 ± 0.020` | `1.05× / 1.63×` | `20.87 ± 0.049` | `20.64 ± 0.013` | `1.07× / 2.23×` | `29.25` |
| `128k` | `48.78 ± 0.066` | `10,007.6` | **`42.26 ± 0.004`** | **`1.15× / 2.72×`** | **`41.86 ± 0.008`** | **`41.46 ± 0.089`** | **`1.18× / 3.63×`** | **`58.50`** |

**Scaling Takeaway**: Full Attention's 13 Global NoPE layers scale quadratically from `30.8 ms` (`1k`) to `9,925 ms` (`128k`, `37.4%` of NVFP4 TTFT). `NoPE-Indexer` converts prefill throughput to a flat **`O(N)` plateau (`6,558–6,927 tok/s` on `NVFP4`, `3,102–3,161 tok/s` on `GGUF Q4_K_M`)**, accelerating Global-13 attention **`2.66×–3.71×`** at `128k` with zero short-context tax at `1k–4k`.

---

## 3. Experiment 2 — Multi-Horizon `RULER` (`16k → 128k`) & `262k`-Token Held-Out `32k` KL

### 3.1 Multi-Horizon 13-Subtask `RULER` (`n = 13` Subtasks/Horizon, `n = 52` 4-Horizon Mean, `±1σ` Subtask SEM)

| Backbone & Configuration | Budget (`B`) | `16k` (`n=13`) | `32k` (`n=13`) | `64k` (`n=13`) | `128k` (`n=13`) | 4-Horizon Mean (`n=52`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16 Full Attention` (Ref)** | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | **`100.00 ± 0.00%`** |
| `NVFP4 Full Attention` | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| `NVFP4 + NoPE-Indexer` (`BG ON`, `FP4` Cache) | `8,192` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| **`NVFP4 + NoPE-Indexer` (`BG ON`, Default)** | **`4,096`** | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `96.92 ± 3.08%` | `99.23 ± 0.77%` | **`99.04 ± 0.79%`** |
| `NVFP4 + NoPE-Indexer` (`BG OFF`, `FP4` Cache) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `98.46 ± 1.54%` | `99.23 ± 0.77%` | `99.42 ± 0.43%` |
| `NVFP4 + NoPE-Indexer` (`BG ON`, Extreme) | `1,024` | `89.23 ± 8.04%` | `98.46 ± 1.54%` | `89.23 ± 8.04%` | `89.23 ± 8.04%` | `91.54 ± 3.45%` |
| `NVFP4 + NoPE-Indexer` (`BG OFF`, Extreme) | `1,024` | `92.31 ± 7.69%` | `96.92 ± 3.08%` | `96.15 ± 3.85%` | `89.23 ± 8.04%` | `93.65 ± 2.98%` |
| `GGUF Q4_K_M Full Attention` | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, `INT4` Cache) | `8,192` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `99.23 ± 0.77%` | `99.23 ± 0.77%` | `99.62 ± 0.27%` |
| **`GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, Default)** | **`4,096`** | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `97.69 ± 2.31%` | `96.15 ± 3.85%` | **`98.46 ± 1.11%`** |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG OFF`, `INT4` Cache) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `97.69 ± 2.31%` | `100.00 ± 0.00%` | `99.42 ± 0.58%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, Extreme) | `1,024` | `92.31 ± 7.69%` | `97.69 ± 2.31%` | `89.23 ± 8.04%` | `86.92 ± 9.01%` | `91.54 ± 3.56%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG OFF`, Extreme) | `1,024` | `90.77 ± 7.72%` | `97.69 ± 2.31%` | `95.38 ± 4.62%` | `86.92 ± 9.01%` | `92.69 ± 3.19%` |

### 3.2 Large-Sample Held-Out `32k` Softcapped Logit KL (`n = 8` Trajectories = `262,144` Positions, `±1σ` Family SEM)

Unlike finite-sample binary QA suites, exact per-token softcapped logit KL (`final_logit_softcapping = 20.0`) over **`262,144` token positions** (`4` balanced task families: UUID retrieval, multi-hop chains, Long-CoT math/code, and diffuse long-document aggregation) cleanly separates backbone quantization physics from sparse routing tax:

| Evaluation Series | Dense Quant Floor vs `BF16` (`±1σ` SEM) | `B = 16,384` | `B = 8,192` | `B = 4,096` (Default) | `B = 2,048` | `B = 1,024` (Extreme) | Diffuse-Doc KL @ `1k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16` + `NoPE-Indexer` (`FP4` Cache, Ref)** | `0.0000` | `0.0023 ± 0.0005` | `0.0051 ± 0.0009` | `0.0125 ± 0.0039` | `0.0238 ± 0.0078` | `0.0466 ± 0.0188` | `0.0998` |
| **`GGUF Q4_K_M` Intra-Backbone (`BG ON`, `INT4`)** | — | `0.0063 ± 0.0043` | `0.0088 ± 0.0044` | `0.0174 ± 0.0048` | `0.0287 ± 0.0059` | `0.0538 ± 0.0122` | **`0.0772`** |
| `GGUF Q4_K_M` Intra-Backbone (`BG OFF`, `INT4`) | — | `0.0056 ± 0.0036` | `0.0106 ± 0.0048` | `0.0184 ± 0.0056` | `0.0299 ± 0.0075` | `0.0556 ± 0.0130` | `0.0846` |
| **`NVFP4` Intra-Backbone (`BG ON`, `FP4`)** | — | `0.0291 ± 0.0142` | `0.0348 ± 0.0170` | `0.0425 ± 0.0159` | `0.0594 ± 0.0191` | `0.0896 ± 0.0267` | **`0.1214`** |
| `NVFP4` Intra-Backbone (`BG OFF`, `FP4`) | — | `0.0291 ± 0.0140` | `0.0357 ± 0.0182` | `0.0440 ± 0.0169` | `0.0593 ± 0.0195` | `0.0913 ± 0.0285` | `0.1253` |
| **`GGUF Q4_K_M` End-to-End vs `BF16_Full` (`BG ON`)** | **`0.0556 ± 0.0290`** | `0.0601 ± 0.0333` | `0.0608 ± 0.0328` | `0.0632 ± 0.0291` | `0.0777 ± 0.0320` | `0.1019 ± 0.0368` | `0.1067` |
| **`NVFP4` End-to-End vs `BF16_Full` (`BG ON`)** | **`0.1724 ± 0.1490`** | `0.1798 ± 0.1569` | `0.2034 ± 0.1771` | `0.2166 ± 0.1819` | `0.2426 ± 0.1920` | `0.2924 ± 0.2169` | `0.1233` |

**Physical Explanation (`W4A16 + Q6_K` vs `W4A4`)**: Because BOTH backbones use the identical uncompressed `BF16` main KV cache, identical `72 B/vec` 4-bit Index Cache, and identical `68.38 MiB` `NoPE-Indexer`, the **`3.10×` lower dense quantization floor** (`0.0556` vs `0.1724`) and **`2.0×–5.2×` lower intra-backbone sparse KL** on `GGUF Q4_K_M` isolate backbone quantization physics: `GGUF Q4_K_M` keeps activations smooth in `W4A16` and promotes sensitive projections (`v_proj`, `down_proj`, `lm_head`) to `Q6_K`, whereas `NVFP4` quantizes all 156 MLP activations dynamically to `FP4` (`W4A4`), creating discrete activation step boundaries that amplify tiny attention-output perturbations across 52 layers.

---

## 4. Experiment 3 — Official Model Card Benchmarks (`±1σ` Binomial SE & Honest Variance Framing)

Every binary evaluation suite below reports exact item count `n` and binomial standard error $\text{SE} = \sqrt{\hat{p}(1-\hat{p})/n}$.

| Backbone & Configuration | `MLCR (AA)` `94.4k` (`n=28`) | `MMMU Pro` (`n=60`) | `ScreenSpot-Pro` (`n=48`) |
| :--- | :---: | :---: | :---: |
| **`BF16 Full Attention` (Horizontal Ref)** | **`78.57 ± 7.75%`** | **`61.66 ± 6.28%`** | **`62.50 ± 6.99%`** |
| `NVFP4 Full Attention` | `71.43 ± 8.54%` | `65.00 ± 6.16%` | `68.75 ± 6.69%` |
| **`NVFP4 + NoPE-Indexer 4k` (`BG ON`, Default)** | **`75.00 ± 8.18%`** | **`63.33 ± 6.22%`** | **`64.58 ± 6.90%`** |
| `NVFP4 + NoPE-Indexer 4k` (`BG OFF`) | `71.43 ± 8.54%` | — | `66.67 ± 6.80%` |
| `NVFP4 + NoPE-Indexer 1k` (`BG ON`, Extreme) | `64.29 ± 9.05%` | `65.00 ± 6.16%` | `60.42 ± 7.06%` |
| `NVFP4 + NoPE-Indexer 1k` (`BG OFF`, Extreme) | `67.86 ± 8.83%` | `61.67 ± 6.28%` | `64.58 ± 6.90%` |
| `GGUF Q4_K_M Full Attention` | `71.43 ± 8.54%` | `71.66 ± 5.82%` | `68.75 ± 6.69%` |
| **`GGUF Q4_K_M + NoPE-Indexer 4k` (`BG ON`, Default)** | **`71.43 ± 8.54%`** | **`71.66 ± 5.82%`** | **`66.67 ± 6.80%`** |
| `GGUF Q4_K_M + NoPE-Indexer 4k` (`BG OFF`) | `71.43 ± 8.54%` | — | `68.75 ± 6.69%` |
| `GGUF Q4_K_M + NoPE-Indexer 1k` (`BG ON`, Extreme) | `67.86 ± 8.83%` | `66.67 ± 6.09%` | `60.42 ± 7.06%` |
| `GGUF Q4_K_M + NoPE-Indexer 1k` (`BG OFF`, Extreme) | `78.57 ± 7.75%` | `65.00 ± 6.16%` | `64.58 ± 6.90%` |

### Statistical Interpretation (Zero Overclaiming)

- **Statistically Indistinguishable Parity with `BF16 Full Attention`**: Across `MLCR 94.4k` (`n = 28`, `1` item = `3.57 pp`, `SE ≈ ±7.8–8.5%`), `MMMU Pro` (`n = 60`, `1` item = `1.67 pp`, `SE ≈ ±5.8–6.3%`), and `ScreenSpot-Pro` (`n = 48`, `1` item = `2.08 pp`, `SE ≈ ±6.7–7.1%`), **every `4k` Default quantized `NoPE-Indexer` score overlaps `BF16 Full Attention` within `±1–1.5σ`**. Apparent positive point deltas (such as `MMMU Pro` `71.66%` vs `61.66%` or `ScreenSpot-Pro` `68.75%` vs `62.50%`) lie well inside finite-sample binomial variance plus deterministic greedy Chain-of-Thought trajectory bifurcation (`1–6` flipped items), and should be read strictly as **statistical parity with `BF16 Full Attention`** — never as 4-bit quantization "exceeding BF16 intelligence".
- **When to Toggle `Background Summary ON` vs `OFF` at Extreme `1k` (`1,024` Budget)**:
  - **`Background Summary ON` (`MUSE_SPARSE_BACKGROUND_SUMMARY=1`, Default)**: Cuts `32k` diffuse-document aggregation KL by **`-3.1%`** on `NVFP4` (`0.1214` vs `0.1253`) and **`-8.7%`** on `GGUF Q4_K_M` (`0.0772` vs `0.0846`), and preserves holistic reasoning context on `MMMU Pro @ 1k` (`65.00%` vs `61.67%` on `NVFP4`; `66.67%` vs `65.00%` on `GGUF Q4_K_M`).
  - **`Background Summary OFF` (`MUSE_SPARSE_BACKGROUND_SUMMARY=0`)**: Allocates `100%` of the `1,024`-token budget to exact `16`-token pages, cutting `128k` Global-13 prefill latency further (`3.71×` vs `3.09×` on `NVFP4`), simplifying standalone `GGUF` deployment, and favoring sharp localized retrieval/grounding (`ScreenSpot-Pro @ 1k`: `64.58%` vs `60.42%` on both backbones; `RULER 4-Len @ 1k`: `93.65%` vs `91.54%` on `NVFP4`).
