# `NoPE-Indexer` End-to-End Speed (`1k–256k`), 3-Way Layer Breakdown, & Quantized Benchmarks Report

**Scope**: Production `vLLM 0.36.0` (`FROM vllm/vllm-openai:latest`, `FULL CUDAGraph`, `NVFP4` + universal default `INT4 Q4_0` Index Cache + fused zero-sync Triton kernels), Native C++/CUDA `llama.cpp` (`Q4_K_M` + `INT4 Q4_0 __dp4a` + `nvcuda::wmma` TensorCores), and Static-KV 52-Layer `CUDAGraph` (`GGUF Q4_K_M`) end-to-end `1k → 256k` speed (`TTFT`, `Prefilling Throughput`, single-stream `c=1` & multi-stream `c=4`/`c=2` `Decode TPS`), dual-engine (`NVFP4` & `GGUF Q4_K_M`) fused `1k → 128k` speed and **3-way `39-Layer SWA-2048` vs `13-Layer Global Attention` vs `52-Layer Dense MLP` breakdown**, multi-horizon `RULER` (`16k → 128k`, including zero-shot `INT4` parity), held-out `32k` softcapped logit KL (`262,144` token positions), **`n = 233` (`>= 200`) paired `[Experimental]` `bg_budget_ratio` (`0% .. +25%`) sweep**, and official Model Card evaluations (`MLCR (AA)`, `MMMU Pro`, `ScreenSpot-Pro`) compared horizontally against **`BF16 Full Attention`**.

**Machine-Readable Sources**:
- [`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](../results/int4_operator_fusion_and_bg_ratio_benchmarks.json) (`vLLM 0.36.0 INT4` fused speed + before/after prefill tax comparison, native C++/CUDA `llama.cpp` `1k–256k`, `INT4` `RULER 16k–128k` & 5-budget `32k` KL, and `n = 233` paired `bg_budget_ratio` sweep)
- [`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](../results/nope_indexer_e2e_speed_and_swa_breakdown.json) (`vLLM 0.36.0 NVFP4 1k–256k` + `GGUF Q4_K_M CUDAGraph 1k–256k` E2E speed + dual-engine 3-way `SWA-39 / Global-13 / MLP-52` breakdown)
- [`results/nope_indexer_quantized_benchmarks.json`](../results/nope_indexer_quantized_benchmarks.json) (`RULER 16k–128k`, `32k` softcapped KL, `MLCR 94.4k`, `MMMU Pro`, `ScreenSpot-Pro`)

**Figures**:
- [`assets/nope_indexer_e2e_speed_and_breakdown.png`](../assets/nope_indexer_e2e_speed_and_breakdown.png) (4-panel all-linear-Y End-to-End `1k–256k` `TTFT`, `Prefilling tok/s`, `CUDAGraph Decode TPS` across `NVFP4` & `GGUF Q4_K_M`, and `39-SWA / 13-Global / 52-MLP` breakdown with `±1σ` SE error bars)
- [`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](../assets/nope_indexer_e2e_speed_linear_x_comparison.png) (Companion all-linear X & Y `0→256k` / `0→128k` proportional token-axis view showing `≥64k` spans `75%` of the context window and `O(N)` rays vs `O(N²)` parabolas)
- [`assets/nope_indexer_quantized_hero.png`](../assets/nope_indexer_quantized_hero.png) (All-linear Panel A `1k–256k` `NVFP4 vLLM` & `GGUF Q4_K_M CUDAGraph` speed + horizontal accuracy parity, `RULER`, `32k` KL, and `1k` `Background Summary ON/OFF`)
- [`assets/nope_indexer_background_summary.svg`](../assets/nope_indexer_background_summary.svg) (Formula-free Vaswani-style vector block-flow schematic of the 13 Global NoPE layers with Routing, Exact KV, Switchable Background Summary, Gate Bypass, and Pre-Gate `Online-LSE` partition merge)

---

## 1. Fairness Disclosure, Memory Footprint, & Engine Provenance

To isolate genuine backbone quantization and attention-routing effects from cache or checkpoint asymmetries, **all engines were evaluated under strictly controlled conditions**:

- **Identical `NoPE-Indexer` Checkpoint (`0` Retraining Steps)**: Both `NVFP4` (`vLLM` & PyTorch/Triton) and `GGUF Q4_K_M` load the exact same **`68.38 MiB`** per-row `FP8`-packed checkpoint (`nope_indexer_fp8.safetensors`, SHA-256 `e7792effd0041e990de420de96ba2e60d091ab90416db7ce114ea9731a001645`, hosted alongside the lossless `131.72 MiB` `nope_indexer_bf16.safetensors` master and `BF16`-derived `F16`/`Q8_0` companion GGUFs on [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer), with SHA-256 manifest tracked in [`weights/nope_indexer_manifest.json`](../weights/nope_indexer_manifest.json); `67,764,480` trainable parameters across the 13 Global NoPE layers `[3, 7, 11, ..., 51]`), unpacked to identical `FP32` compute precision at runtime with **zero retraining steps**.
- **Identical Uncompressed `BF16` Main Attention KV Caches**: Both `NVFP4` and `GGUF Q4_K_M` keep the main attention KV cache uncompressed in `BF16` across all 13 Global NoPE layers (`1,664 MiB` at `128k`; `3,328 MiB` at `256k`) and enforce bounded sliding-window caching across all 39 Local `SWA-2048` layers (`<= 2,047` cached tokens, **`78.0 MiB` fixed** regardless of sequence length).
- **Universal Default `INT4 (GGML Q4_0, 72 B/vec)` `4-Bit Index Cache` & Default `BG OFF`**: Across `vLLM 0.36.0`, Native C++/CUDA `llama.cpp`, and `GGUF Q4_K_M`, **`INT4`** (`GGML Q4_0`: `4` sub-groups of `32` int4 weights + `FP16` scale = `72 B/vec`, `3.56×` smaller than `256 B/vec` `BF16`, **`58.5 MiB` total at `128k`**, `117.0 MiB` at `256k`) is the universal production default (`MUSE_SPARSE_INDEX_CACHE=int4`, with `fp4`, `fp8`, and `bf16` remaining selectable), and `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (`OFF`) is the production default (`[Experimental]` Background Summary `v2` `+12.5%` is opt-in via `MUSE_SPARSE_BACKGROUND_SUMMARY=1`).
- **100% Frozen `30.5B` Backbone + `1.8B ViT-G/14` Vision Encoder**: Zero base weights are modified and zero LoRA adapters are used. Multimodal features for `MMMU Pro` (`n = 60`) and `ScreenSpot-Pro` (`n = 48`) are extracted once from the official read-only `BF16` `1.8B ViT-G/14` encoder (verified bit-exact `max_abs_diff = 0.0` against live placeholder embedding splicing).
- **Backbone & Serving Provenance (Strictly Sequential Zero-Contention Execution on `1×` `32.6 GiB` RTX 5090)**:
  - **Production `vLLM 0.36.0` + `FULL CUDAGraph` (`NVFP4` + Default `INT4 Q4_0` + Fused Zero-Sync Triton)**: Live OpenAI-compatible multimodal server (`muse-glimmer-sparse-vllm:latest` built `FROM vllm/vllm-openai:latest`, `max_model_len = 266,240`, `gpu_memory_utilization = 0.92`, `language_model_only = false`, `enforce_eager = false`, `FULL_AND_PIECEWISE` CUDAGraph verified across all 5 configs including `[Experimental]` `BG v2 +12.5%`, `519k–611k` KV-cache token capacity). Fuses `(q_idx, k_idx, head_w)` into one `[N, 6656] × [6656, 772]` GEMM, skips `q_idx`/`head_w` projections entirely on `seq_len <= budget` dense passthrough chunks, and runs mask-free sorted Triton Top-K + `INT4` `Q4_0` tile-max scoring with zero host-device syncs. Cold prefill enforced via unique token-0 nonces per request (`0%` prefix-cache hit rate), `stream=True`, `ignore_eos=True`, `128` completion tokens.
  - **Native C++/CUDA `llama.cpp` (`Q4_K_M` + `INT4 Q4_0 __dp4a` + `nvcuda::wmma` TensorCores, `1k → 256k`)**: Compiled C++/CUDA `llama.cpp` binaries patched via [`llama_cpp/nope_indexer_llama_cpp.patch`](../llama_cpp/README.md) executing real `17.37 GiB` `Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf` (`731` `Q4_K_M` backbone tensors + `65` `F16`/`F32` `NoPE-Indexer` tensors; `ngl = 999`, `flash_attn = on`, `swa_full = false`, peak `22.07 GiB` VRAM at `256k`, `128` greedy decode tokens per repeat).
  - **Static-KV 52-Layer `CUDAGraph` `GGUF Q4_K_M` Runner (`1k → 256k`) & Dual-Engine 3-Way Profiler**: In-repo bit-exact PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](../src/muse_sparse/runtime/q4_gguf_model.py)) pairing `1,237–1,586 GB/s` `Q4_K`/`Q6_K` GEMV kernels with a pre-allocated Static KV Cache (`78 MiB` ring `SWA-2048` + `3.25 GiB` Global `BF16` KV + `72 B/vec` `Q4_0` Index Cache; peak `21.27–21.70 GiB` VRAM at `256k`) and a single captured 52-layer `torch.cuda.CUDAGraph`.

---

## 2. Production `vLLM 0.36.0 + FULL CUDAGraph` End-to-End Speed (`1k → 256k`, Default `INT4`, `±1σ` SE)

Measured sequentially with zero GPU contention (`0 MiB` idle verified between containers) over HTTP SSE on a single `32.6 GiB` RTX 5090 (`r = 3` repeats at `1k–32k`, `r = 2` at `64k–256k` and concurrent sweeps; `±1σ` empirical repeat SE). All sparse configurations use the universal default `INT4 (GGML Q4_0, 72 B/vec)` Index Cache inside `FULL_AND_PIECEWISE` CUDAGraphs (`0` host-device syncs).

### 2.1 Single-Stream (`c=1`) End-to-End `TTFT` & `Prefilling Throughput` (`1k → 256k`)

| Horizon | Full Attn TTFT (`s ± 1σ`) | Full Attn Prefill (`tok/s ± 1σ`) | **`4k` Default (`INT4, BG OFF`) TTFT (`s ± 1σ`, vs Full)** | **`4k` (`BG OFF`) Prefill (`tok/s ± 1σ`)** | `1k` Extreme (`INT4, BG OFF`) TTFT (`s ± 1σ`, vs Full) | `1k` (`BG OFF`) Prefill (`tok/s ± 1σ`) | `4k` (`[Exp] BG v2 +12.5%`) TTFT (`s ± 1σ`, vs Full) | `4k` (`BG v2`) Prefill (`tok/s ± 1σ`) | `1k` (`[Exp] BG v2 +12.5%`) TTFT (`s ± 1σ`, vs Full) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.094 ± 0.000` | `10,881 ± 35` | **`0.094 ± 0.000` (`1.00×`, `-0.2%` tax)** | **`10,910 ± 15`** | `0.096 ± 0.001` (`0.98×`) | `10,681 ± 76` | `0.096 ± 0.000` (`0.98×`, `+1.7%`) | `10,705 ± 26` | `0.097 ± 0.001` (`0.97×`) |
| `2k` | `0.182 ± 0.000` | `11,228 ± 13` | `0.184 ± 0.000` (`0.99×`, `+0.7%` tax) | `11,146 ± 25` | `0.186 ± 0.001` (`0.98×`) | `11,003 ± 27` | `0.185 ± 0.000` (`0.99×`, `+1.4%`) | `11,072 ± 5` | `0.197 ± 0.000` (`0.92×`) |
| `4k` | `0.372 ± 0.000` | `11,003 ± 9` | **`0.373 ± 0.001` (`1.00×`, `+0.2%` tax)** | **`10,982 ± 33`** | `0.376 ± 0.000` (`0.99×`) | `10,898 ± 8` | `0.377 ± 0.000` (`0.99×`, `+1.3%`) | `10,858 ± 5` | `0.406 ± 0.002` (`0.92×`) |
| `8k` | `0.770 ± 0.001` | `10,645 ± 9` | **`0.769 ± 0.001` (`1.00×`)** | **`10,648 ± 9`** | **`0.757 ± 0.000` (`1.02×`)** | **`10,827 ± 4`** | `0.805 ± 0.001` (`0.96×`) | `10,178 ± 8` | `0.811 ± 0.002` (`0.95×`) |
| `16k` | `1.623 ± 0.002` | `10,093 ± 11` | **`1.569 ± 0.001` (`1.04×`)** | **`10,445 ± 4`** | **`1.523 ± 0.000` (`1.07×`)** | **`10,757 ± 1`** | `1.673 ± 0.002` (`0.97×`) | `9,793 ± 12` | `1.780 ± 0.145` (`0.91×`) |
| `32k` | `3.582 ± 0.001` | `9,148 ± 2` | **`3.171 ± 0.000` (`1.13×`)** | **`10,335 ± 1`** | **`3.067 ± 0.003` (`1.17×`)** | **`10,686 ± 10`** | **`3.411 ± 0.011` (`1.05×`)** | **`9,607 ± 32`** | `4.083 ± 0.774` (`0.88×`) |
| `64k` | `8.528 ± 0.008` | `7,685 ± 7` | **`6.400 ± 0.008` (`1.33×`)** | **`10,240 ± 13`** | **`6.186 ± 0.005` (`1.38×`)** | **`10,595 ± 8`** | **`7.158 ± 0.205` (`1.19×`)** | **`9,163 ± 262`** | **`6.639 ± 0.013` (`1.28×`)** |
| `128k` | `22.595 ± 0.011` | `5,801 ± 3` | **`13.157 ± 0.171` (`1.72×`)** | **`9,964 ± 129`** | **`12.714 ± 0.153` (`1.78×`)** | **`10,311 ± 124`** | **`15.228 ± 1.151` (`1.48×`)** | **`8,657 ± 654`** | **`13.838 ± 0.431` (`1.63×`)** |
| `256k` | `67.856 ± 0.083` | `3,863 ± 5` | **`26.596 ± 0.054` (`2.55×`)** | **`9,857 ± 20`** | **`25.708 ± 0.057` (`2.64×`)** | **`10,197 ± 23`** | **`28.695 ± 0.002` (`2.36×`)** | **`9,136 ± 1`** | **`27.285 ± 0.072` (`2.49×`)** |

#### Exact Operator-Fusion Prefill Overhead Reduction vs. Prior `vLLM` Baseline

Fusing `(q_idx, k_idx, head_w)` into a single `[N, 6656] × [6656, 772]` GEMM, skipping `q_idx`/`head_w` projections during `seq_len <= budget` dense passthrough, hoisting step metadata to Layer 3 (`1×` instead of `13×`), replacing dense boolean page masks with mask-free sorted Triton Top-K, and replacing the `6×` `128×128` FP32 `v1` MLP with zero-MLP `BG v2` eliminated **`96%–100%`** of short-context prefill tax and accelerated `256k` sparse prefill by **`+16.1%` to `+17.6%`**:

| Horizon | Prior `4k BG OFF` Overhead vs Full | **Fused `INT4 4k BG OFF` Overhead vs Full** | Prior `4k BG v1 ON` Overhead vs Full | **Fused `INT4 4k BG v2 ON` Overhead vs Full** | `256k` Sparse TTFT Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1k` | `+16.09%` (`0.1075 s`) | **`-0.21%` (`0.0939 s` vs `0.0941 s`)** | `+41.14%` (`0.1307 s`) | **`+1.70%` (`0.0957 s` — `96%` tax eliminated)** | — |
| `4k` | `+9.27%` (`0.3983 s`) | **`+0.19%` (`0.3730 s` vs `0.3723 s` — `98%` eliminated)** | `+19.97%` (`0.4373 s`) | **`+1.32%` (`0.3772 s` — `93%` tax eliminated)** | — |
| `16k` | `+11.28%` (`1.7657 s`) | **`-3.38%` (`1.5685 s`, `1.035×` faster than Full!)** | `+22.92%` (`1.9503 s`) | **`+3.06%` (`1.6730 s`)** | — |
| `32k` | `+1.40%` (`3.5523 s`) | **`-11.49%` (`3.1707 s`, `1.130×` faster than Full!)** | `+13.70%` (`3.9829 s`) | **`-4.78%` (`3.4111 s`, `1.050×` faster than Full!)** | — |
| `256k` | `-53.16%` (`30.8742 s`, `2.13×`) | **`-60.81%` (`26.5955 s`, `2.55×`, saving `41.26 s`!)** | `-48.79%` (`33.7585 s`, `1.95×`) | **`-57.71%` (`28.6948 s`, `2.36×`, saving `39.16 s`!)** | **`4.28 s` (`BG OFF`) / `5.06 s` (`BG v2`) faster** |

### 2.2 Single-Stream (`c=1`) End-to-End `Decode TPS` & `TPOT` (`1k → 256k`, `FULL CUDAGraph`)

| Horizon | Full Attn Decode TPS (`tok/s ± 1σ`, TPOT) | **`4k` Default (`INT4, BG OFF`) Decode TPS (`± 1σ`, vs Full)** | `1k` Extreme (`INT4, BG OFF`) Decode TPS (`± 1σ`, vs Full) | `4k` (`[Exp] BG v2 +12.5%`) Decode TPS (`± 1σ`, vs Full) | `1k` (`[Exp] BG v2 +12.5%`) Decode TPS (`± 1σ`, vs Full) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1k` | `72.35 ± 0.03` (`13.82 ms`) | **`72.65 ± 0.01` (`+0.4%`)** | **`72.77 ± 0.02` (`+0.6%`)** | **`73.21 ± 0.02` (`+1.2%`)** | `71.87 ± 0.02` (`-0.7%`) |
| `2k` | `66.63 ± 0.00` (`15.01 ms`) | `66.12 ± 0.03` (`-0.8%`) | **`66.76 ± 0.00` (`+0.2%`)** | **`67.10 ± 0.01` (`+0.7%`)** | `66.05 ± 0.01` (`-0.9%`) |
| `4k` | `66.38 ± 0.06` (`15.06 ms`) | `65.89 ± 0.23` (`-0.7%`) | **`66.79 ± 0.02` (`+0.6%`)** | `66.26 ± 0.01` (`-0.2%`) | `66.05 ± 0.00` (`-0.5%`) |
| `8k` | `66.11 ± 0.04` (`15.13 ms`) | `66.07 ± 0.04` (`-0.1%`) | **`66.82 ± 0.01` (`+1.1%`)** | **`66.23 ± 0.02` (`+0.2%`)** | `66.01 ± 0.01` (`-0.2%`) |
| `16k` | `65.92 ± 0.05` (`15.17 ms`) | **`65.96 ± 0.02` (`+0.1%`)** | **`66.75 ± 0.01` (`+1.3%`)** | **`66.22 ± 0.01` (`+0.5%`)** | `65.92 ± 0.02` (`+0.0%`) |
| `32k` | `64.99 ± 0.01` (`15.39 ms`) | **`65.93 ± 0.03` (`+1.4%`)** | **`66.70 ± 0.02` (`+2.6%`)** | **`66.05 ± 0.08` (`+1.6%`)** | **`65.62 ± 0.02` (`+1.0%`)** |
| `64k` | `63.72 ± 0.01` (`15.70 ms`) | **`65.74 ± 0.02` (`+3.2%`)** | **`66.52 ± 0.01` (`+4.4%`)** | **`65.94 ± 0.07` (`+3.5%`)** | **`65.28 ± 0.01` (`+2.4%`)** |
| `128k` | `60.90 ± 0.07` (`16.42 ms`) | **`65.27 ± 0.05` (`+7.2%`)** | **`66.08 ± 0.07` (`+8.5%`)** | **`65.06 ± 0.12` (`+6.8%`)** | **`64.19 ± 0.02` (`+5.4%`)** |
| `256k` | `56.56 ± 0.01` (`17.68 ms`) | **`64.45 ± 0.07` (`+13.9%`)** | **`65.19 ± 0.00` (`+15.3%`)** | **`63.99 ± 0.02` (`+13.1%`)** | **`62.34 ± 0.02` (`+10.2%`)** |

**Architectural Decode Signature**: Every configuration shares the sharp **`1k → 2k` step (`72.35 → 66.63 tok/s`, `+1.19 ms` TPOT)** where all **39 local `SWA-2048` layers** saturate their `2,048`-token window (`78 MiB` bounded KV). With single-GEMV `772 × 6656` projection fusion and `INT4` Split-K decode inside `FULL CUDAGraph`, short-context decode overhead drops from `-3.2%` in the prior baseline to **`< 0.8%`**, so `NoPE-Indexer` overtakes `Full Attention` decode starting at **`16k` (`94%` of the `0–256k` range)** and delivers **`64.45–65.19 tok/s` (`+13.9%..+15.3%`)** at `256k`.

### 2.3 Multi-Stream Concurrent (`c=4` & `c=2`) End-to-End `TTFT` & Aggregate `Decode TPS`

| Regime (Total Active KV) | Full Attn TTFT (`s ± 1σ`) | Full Attn Agg. TPS (`tok/s ± 1σ`) | **`4k` Default (`BG OFF`) TTFT (`s`)** | **`4k` (`BG OFF`) Agg. TPS (`vs Full`)** | `1k` (`BG OFF`) TTFT (`s`) | `1k` (`BG OFF`) Agg. TPS (`vs Full`) | `4k` (`BG v2`) Agg. TPS (`vs Full`) | `1k` (`BG v2`) Agg. TPS (`vs Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4k` (`c=4`, `16k` KV) | `1.05 ± 0.001` | `264.6 ± 0.5` | `1.23 ± 0.00` | `261.6 ± 0.1` (`-1.1%`) | `1.23 ± 0.00` | `263.6 ± 0.0` (`-0.4%`) | `261.5 ± 0.0` (`-1.1%`) | `261.2 ± 0.3` (`-1.3%`) |
| `16k` (`c=4`, `64k` KV) | `4.30 ± 0.000` | `256.4 ± 0.6` | `5.78 ± 1.46` | **`261.3 ± 0.1` (`+1.9%`)** | `5.19 ± 0.97` | **`264.5 ± 0.9` (`+3.2%`)** | **`260.6 ± 0.5` (`+1.6%`)** | **`261.2 ± 0.7` (`+1.9%`)** |
| `32k` (`c=4`, `128k` KV) | `9.40 ± 0.009` | `247.6 ± 0.4` | **`9.29 ± 0.83`** | **`261.5 ± 1.2` (`+5.6%`)** | **`9.07 ± 0.87`** | **`261.7 ± 0.1` (`+5.7%`)** | **`260.6 ± 2.1` (`+5.2%`)** | **`260.1 ± 0.5` (`+5.0%`)** |
| `64k` (`c=4`, `256k` KV) | `22.39 ± 0.021` | `225.0 ± 0.3` | **`17.29 ± 0.46`** | **`260.6 ± 0.1` (`+15.8%`)** | **`16.78 ± 0.43`** | **`257.3 ± 0.7` (`+14.3%`)** | **`257.3 ± 3.0` (`+14.3%`)** | **`257.4 ± 0.0` (`+14.4%`)** |
| `128k` (`c=2`, `256k` KV) | `34.94 ± 0.037` | `115.0 ± 0.1` | **`20.39 ± 0.36`** | **`130.1 ± 0.5` (`+13.2%`)** | **`19.71 ± 0.36`** | **`130.0 ± 0.0` (`+13.1%`)** | **`128.9 ± 0.7` (`+12.1%`)** | **`127.1 ± 0.6` (`+10.6%`)** |

---

## 2B. Native C++/CUDA `llama.cpp` (`Q4_0 __dp4a` + WMMA) & In-Repo `GGUF Q4_K_M` Speed (`1k → 256k`, `±1σ` SE)

### 2B.0 Native C++/CUDA `llama.cpp` (`Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf`, `17.37 GiB`, `1k → 256k`)

Executed directly on compiled C++/CUDA `llama.cpp` ([`llama_cpp/`](../llama_cpp/README.md), `ngl = 999`, `flash_attn = on`, `swa_full = false`, `n_ubatch = 2048` at `1k–128k` and `1024` at `256k`, `128` greedy completion tokens per repeat; `r = 3` at `1k–32k`, `r = 2` at `64k–256k`):

| Horizon | `llama.cpp` Full (`TOPK=0`) TTFT (`s ± 1σ`) | Full Prefill (`tok/s ± 1σ`) | Full Decode (`tok/s ± 1σ`) | **`llama.cpp` `4k` (`INT4`) TTFT (`s ± 1σ`, vs Full)** | **`4k` Prefill (`tok/s`)** | **`4k` Decode (`tok/s ± 1σ`)** | `llama.cpp` `1k` (`INT4`) TTFT (`s ± 1σ`, vs Full) | `1k` Prefill (`tok/s`) | `1k` Decode (`tok/s ± 1σ`) | Peak VRAM Full / Sparse (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.209 ± 0.000` | `4,904 ± 2` | `75.39 ± 0.01` | `0.215 ± 0.000` (`0.97×`) | `4,766` | `74.56 ± 0.06` | `0.216 ± 0.000` (`0.97×`) | `4,747` | `71.13 ± 0.04` | `18.25` / `18.30` |
| `2k` | `0.416 ± 0.000` | `4,929 ± 2` | `74.18 ± 0.02` | `0.426 ± 0.000` (`0.98×`) | `4,806` | `73.38 ± 0.02` | `0.432 ± 0.001` (`0.96×`) | `4,745` | `70.26 ± 0.02` | `18.96` / `19.02` |
| `4k` | `0.840 ± 0.001` | `4,877 ± 7` | `72.57 ± 0.01` | `0.868 ± 0.004` (`0.97×`) | `4,720` | `68.32 ± 0.03` | `0.880 ± 0.002` (`0.95×`) | `4,653` | `69.14 ± 0.04` | `19.05` / `19.12` |
| `8k` | `1.703 ± 0.001` | `4,809 ± 3` | `72.66 ± 0.02` | `1.838 ± 0.003` (`0.93×`) | `4,457` | `68.18 ± 0.08` | `1.771 ± 0.003` (`0.96×`) | `4,626` | `68.98 ± 0.20` | `19.10` / `19.19` |
| `16k` | `3.481 ± 0.003` | `4,707 ± 3` | `72.25 ± 0.02` | `3.746 ± 0.005` (`0.93×`) | `4,374` | `67.82 ± 0.08` | `3.548 ± 0.009` (`0.98×`) | `4,618` | `68.77 ± 0.09` | `19.21` / `19.33` |
| `32k` | `7.242 ± 0.007` | `4,525 ± 4` | `71.35 ± 0.05` | `7.561 ± 0.014` (`0.96×`) | `4,334` | `67.61 ± 0.04` | **`7.093 ± 0.006` (`1.02×`)** | **`4,620`** | `68.78 ± 0.09` | `19.42` / `19.60` |
| `64k` | `15.550 ± 0.013` | `4,215 ± 4` | `69.79 ± 0.00` | **`15.324 ± 0.024` (`1.02×`)** | **`4,277`** | `67.04 ± 0.04` | **`14.318 ± 0.001` (`1.09×`)** | **`4,577`** | `68.23 ± 0.02` | `19.84` / `20.15` |
| `128k` | `35.210 ± 0.031` | `3,723 ± 3` | `66.84 ± 0.05` | **`31.454 ± 0.005` (`1.12×`)** | **`4,167`** | `65.92 ± 0.05` | **`29.404 ± 0.012` (`1.20×`)** | **`4,458`** | **`67.44 ± 0.07` (`+0.9%`)** | `20.68` / `21.24` |
| `256k` | `88.681 ± 0.087` | `2,956 ± 3` | `61.86 ± 0.31` | **`66.982 ± 0.003` (`1.32×`)** | **`3,914`** | **`64.51 ± 0.00` (`+4.3%`)** | **`63.069 ± 0.032` (`1.41×`)** | **`4,156`** | **`65.33 ± 0.01` (`+5.6%`)** | `21.52` / `22.07` |

*Native `llama.cpp` Engineering Highlights*: Replacing scalar `P = 16` GQA inner loops in `nope-indexer.cu` with `nvcuda::wmma` FP16 TensorCore `16×16×16` fragments + 128-bit `uint4` vectorized global loads (`TOK_STEP = 4`, odd-stride bank-conflict-free shared memory `< 48 KiB`), single-warp Split-K (`64` splits) decode, and dynamic `ub_seq_info` chunk offsets (`0` `sched_graph_realloc` mid-prefill rebuilds) accelerated `32k` sparse prefill by **`2.16×` (`2,020 → 4,334–4,620 tok/s`)**, saving **`21.70 s` (`4k`) to `25.61 s` (`1k`)** per `256k` prompt while keeping total VRAM at **`22.07 GiB`** (`swa_full = false`).

### 2B.1 In-Repo `GGUF Q4_K_M` Static-KV + 52-Layer `CUDAGraph` End-to-End `TTFT` & `Prefill` (`1k → 256k`)

Executed on `GGUFQ4StaticCUDAGraphRunner` (`15.74 GiB` `Q4_K`/`Q6_K` weights, `78 MiB` ring `SWA-2048` + `3.25 GiB` Global `BF16` KV + `72 B/vec` `INT4 Q4_0` Index Cache, single captured 52-layer `torch.cuda.CUDAGraph`, `prefill_chunk_size = 8,192`, `3` warmup + `32` timed decode tokens, `r = 2` empirical `±1σ` SE):

| Horizon | Full Attn TTFT (`s ± 1σ`) | Full Attn Prefill (`tok/s ± 1σ`) | **`4k` Default (`INT4, BG OFF`) TTFT (`s ± 1σ`, vs Full)** | **`4k` (`BG OFF`) Prefill (`tok/s ± 1σ`)** | `1k` (`BG OFF`) TTFT (`s ± 1σ`, vs Full) | `1k` (`BG OFF`) Prefill (`tok/s ± 1σ`) | `4k` (`[Exp] BG v2`) TTFT (`s ± 1σ`, vs Full) | `1k` (`[Exp] BG v2`) TTFT (`s ± 1σ`, vs Full) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.327 ± 0.001` | `3,134 ± 11` | `0.332 ± 0.001` (`0.99×`) | `3,088 ± 8` | `0.334 ± 0.002` (`0.98×`) | `3,067 ± 15` | `0.334 ± 0.001` (`0.98×`) | `0.333 ± 0.002` (`0.98×`) |
| `2k` | `0.602 ± 0.019` | `3,408 ± 107` | **`0.592 ± 0.000` (`1.02×`)** | `3,461 ± 1` | **`0.592 ± 0.002` (`1.02×`)** | `3,457 ± 11` | **`0.592 ± 0.002` (`1.02×`)** | `1.037 ± 0.431` (`0.58×`) |
| `4k` | `1.155 ± 0.000` | `3,548 ± 1` | `1.171 ± 0.000` (`0.99×`) | `3,499 ± 1` | `1.170 ± 0.001` (`0.99×`) | `3,500 ± 3` | `1.172 ± 0.000` (`0.98×`) | `1.183 ± 0.001` (`0.98×`) |
| `8k` | `2.303 ± 0.002` | `3,557 ± 3` | `2.357 ± 0.000` (`0.98×`) | `3,476 ± 0` | `2.336 ± 0.001` (`0.99×`) | `3,506 ± 1` | `2.371 ± 0.000` (`0.97×`) | `2.350 ± 0.001` (`0.98×`) |
| `16k` | `4.683 ± 0.001` | `3,499 ± 1` | `4.732 ± 0.001` (`0.99×`) | `3,463 ± 1` | **`4.681 ± 0.000` (`1.00×`)** | `3,500 ± 0` | `4.765 ± 0.001` (`0.98×`) | `4.911 ± 0.199` (`0.95×`) |
| `32k` | `9.642 ± 0.007` | `3,399 ± 2` | **`9.489 ± 0.005` (`1.02×`)** | `3,453 ± 2` | **`9.377 ± 0.002` (`1.03×`)** | `3,494 ± 1` | **`9.566 ± 0.003` (`1.01×`)** | **`9.634 ± 0.195` (`1.00×`)** |
| `64k` | `20.402 ± 0.030` | `3,212 ± 5` | **`19.030 ± 0.003` (`1.07×`)** | `3,444 ± 1` | **`18.788 ± 0.001` (`1.09×`)** | `3,488 ± 0` | **`19.408 ± 0.210` (`1.05×`)** | **`18.915 ± 0.005` (`1.08×`)** |
| `128k` | `45.198 ± 0.056` | `2,900 ± 4` | **`38.163 ± 0.006` (`1.18×`)** | `3,435 ± 1` | **`37.708 ± 0.014` (`1.20×`)** | `3,476 ± 1` | **`38.738 ± 0.204` (`1.17×`)** | **`39.004 ± 1.081` (`1.16×`)** |
| `256k` | `107.277 ± 0.031` | `2,444 ± 1` | **`76.741 ± 0.002` (`1.40×`)** | **`3,416 ± 0`** | **`75.791 ± 0.008` (`1.42×`)** | **`3,459 ± 0`** | **`77.522 ± 0.007` (`1.38×`)** | **`76.291 ± 0.010` (`1.41×`)** |

### 2B.2 In-Repo `GGUF Q4_K_M` 52-Layer `CUDAGraph` `Decode TPS`, `TPOT`, & Peak VRAM (`1k → 256k`)

| Horizon | Full Attn Decode TPS (`tok/s ± 1σ`, TPOT) | **`4k` Default (`INT4, BG OFF`) Decode TPS (`± 1σ`, vs Full)** | `1k` (`BG OFF`) Decode TPS (`± 1σ`, vs Full) | `4k` (`[Exp] BG v2`) Decode TPS (`± 1σ`, vs Full) | `1k` (`[Exp] BG v2`) Decode TPS (`± 1σ`, vs Full) | Peak VRAM Full / Sparse (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `55.74 ± 0.07` (`17.94 ms`) | `55.47 ± 0.06` (`-0.5%`) | `54.98 ± 0.05` (`-1.4%`) | `55.48 ± 0.07` (`-0.5%`) | `54.91 ± 0.06` (`-1.5%`) | `20.00` / `20.18` |
| `2k` | `54.59 ± 0.02` (`18.32 ms`) | **`55.22 ± 0.01` (`+1.2%`)** | **`54.75 ± 0.01` (`+0.3%`)** | **`55.22 ± 0.01` (`+1.2%`)** | **`54.80 ± 0.01` (`+0.4%`)** | `20.16` / `20.40` |
| `4k` | `54.29 ± 0.04` (`18.42 ms`) | **`54.76 ± 0.01` (`+0.9%`)** | **`54.76 ± 0.04` (`+0.9%`)** | **`54.66 ± 0.02` (`+0.7%`)** | **`54.73 ± 0.02` (`+0.8%`)** | `20.49` / `20.79` |
| `8k` | `54.15 ± 0.01` (`18.47 ms`) | **`54.71 ± 0.00` (`+1.0%`)** | **`54.73 ± 0.03` (`+1.1%`)** | **`54.60 ± 0.03` (`+0.8%`)** | **`54.66 ± 0.01` (`+0.9%`)** | `21.21` / `21.63` |
| `16k` | `54.25 ± 0.02` (`18.43 ms`) | **`54.68 ± 0.02` (`+0.8%`)** | **`54.74 ± 0.01` (`+0.9%`)** | **`54.60 ± 0.03` (`+0.6%`)** | **`54.65 ± 0.04` (`+0.7%`)** | `21.27` / `21.69` |
| `32k` | `53.92 ± 0.05` (`18.55 ms`) | **`54.63 ± 0.01` (`+1.3%`)** | **`54.68 ± 0.00` (`+1.4%`)** | **`54.54 ± 0.01` (`+1.1%`)** | **`54.57 ± 0.02` (`+1.2%`)** | `21.27` / `21.69` |
| `64k` | `53.48 ± 0.06` (`18.70 ms`) | **`54.43 ± 0.03` (`+1.8%`)** | **`54.52 ± 0.05` (`+1.9%`)** | **`54.31 ± 0.02` (`+1.6%`)** | **`54.21 ± 0.02` (`+1.4%`)** | `21.27` / `21.70` |
| `128k` | `51.97 ± 0.04` (`19.24 ms`) | **`54.11 ± 0.04` (`+4.1%`)** | **`54.12 ± 0.01` (`+4.1%`)** | **`53.91 ± 0.01` (`+3.7%`)** | **`53.61 ± 0.01` (`+3.2%`)** | `21.27` / `21.70` |
| `256k` | `49.07 ± 0.03` (`20.38 ms`) | **`53.41 ± 0.00` (`+8.8%`)** | **`53.44 ± 0.01` (`+8.9%`)** | **`53.05 ± 0.02` (`+8.1%`)** | **`52.38 ± 0.03` (`+6.7%`)** | `21.27` / `21.70` |

---

## 3. Dual-Engine (`NVFP4` & `GGUF Q4_K_M`) `1k → 128k` Fused Speed & 3-Way Layer Breakdown (`±1σ` SE)

Executed on a single `32.6 GiB` RTX 5090 (`chunk_size = 8,192`, `BoundedSlidingWindowDynamicCache(window=2048)`), pairing clean uninstrumented wall-clock runs (`r >= 2` empirical `±1σ` SE) with a dedicated 3-way CUDA-event profiler partitioning all 52 layers into:
1. **`39-Layer SWA-2048`** (local sliding-window `self_attn`, bounded `78 MiB` KV),
2. **`13-Layer Global NoPE`** (`self_attn`, Full Attention vs `NoPE-Indexer`), and
3. **`52-Layer Dense MLP / Norm / Embed / LM-Head`** (non-attention dense compute floor).

### 3.1 Native `NVFP4` + `FP4 Index Cache` (`14.59 GiB` Backbone, Peak `<= 20.36 GiB`) — Prefill Breakdown

| Horizon | Full Attn TTFT (`s ± 1σ`, `tok/s`) | Full `39-SWA` (`ms`, `%`) | Full `13-Global` (`ms`, `%`) | Full `52-MLP+` (`ms`, `%`) | `4k` (`BG ON`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) | `4k` (`BG OFF`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) | `1k` (`BG OFF`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.21 ± 0.003` (`4,850`) | `86.7` (`41.8%`) | `24.1` (`11.7%`) | `96.3` (`46.5%`) | `0.24 ± 0.004` (`58.5 ms`, `0.41×`) | `0.21 ± 0.004` (`33.6 ms`, `0.72×`) | `0.22 ± 0.003` (`34.1 ms`, `0.71×`) |
| `2k` | `0.33 ± 0.005` (`6,286`) | `130.8` (`39.5%`) | `35.4` (`10.7%`) | `165.0` (`49.8%`) | `0.36 ± 0.004` (`64.9 ms`, `0.55×`) | `0.34 ± 0.003` (`49.2 ms`, `0.72×`) | `0.37 ± 0.003` (`64.6 ms`, `0.55×`) |
| `4k` | `0.62 ± 0.010` (`6,568`) | `204.7` (`33.5%`) | `64.2` (`10.5%`) | `342.3` (`56.0%`) | `0.65 ± 0.003` (`106.8 ms`, `0.60×`) | `0.63 ± 0.003` (`78.9 ms`, `0.81×`) | `0.65 ± 0.001` (`92.6 ms`, `0.69×`) |
| `8k` | `1.18 ± 0.002` (`6,936`) | `374.9` (`32.5%`) | `133.6` (`11.6%`) | `644.6` (`55.9%`) | `1.31 ± 0.016` (`233.8 ms`, `0.57×`) | `1.24 ± 0.002` (`182.3 ms`, `0.73×`) | `1.21 ± 0.001` (`160.1 ms`, `0.83×`) |
| `16k` | `2.35 ± 0.000` (`6,969`) | `728.7` (`31.5%`) | `324.0` (`14.0%`) | `1,260.4` (`54.5%`) | `2.48 ± 0.012` (`436.6 ms`, `0.74×`) | `2.41 ± 0.010` (`363.5 ms`, `0.89×`) | `2.35 ± 0.004` (`304.8 ms`, `1.06×`) |
| `32k` | `4.90 ± 0.030` (`6,691`) | `1,433.2` (`29.9%`) | `897.6` (`18.7%`) | `2,466.6` (`51.4%`) | `4.88 ± 0.007` (`875.2 ms`, `1.03×`) | `4.75 ± 0.013` (`728.4 ms`, `1.23×`) | `4.62 ± 0.009` (`607.6 ms`, `1.48×`) |
| `64k` | `10.77 ± 0.036` (`6,085`) | **`2,833.5` (`26.8%`)** | **`2,832.1` (`26.8%`)** | `4,892.2` (`46.3%`) | `9.75 ± 0.020` (`1,778.2 ms`, `1.59×`) | `9.48 ± 0.005` (`1,513.2 ms`, `1.87×`) | `9.19 ± 0.004` (`1,263.7 ms`, `2.24×`) |
| `128k` | `25.99 ± 0.028` (`5,043`) | `5,681.1` (`22.4%`) | **`9,951.7` (`39.2%`)** | `9,769.7` (`38.5%`) | **`19.65 ± 0.022` (`3,787.7 ms`, `2.63×`)** | **`19.13 ± 0.021` (`3,269.5 ms`, `3.04×`)** | **`18.58 ± 0.004` (`2,744.0 ms`, `3.63×`)** |

### 3.2 `GGUF Q4_K_M` + `INT4 Index Cache` (`15.74 GiB` Backbone, Peak `<= 21.46 GiB`) — Prefill Breakdown

| Horizon | Full Attn TTFT (`s ± 1σ`, `tok/s`) | Full `39-SWA` (`ms`, `%`) | Full `13-Global` (`ms`, `%`) | Full `52-MLP+` (`ms`, `%`) | `4k` (`BG ON`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) | `4k` (`BG OFF`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) | `1k` (`BG OFF`) TTFT (`s ± 1σ`, `G13 ms`, G13 Spd) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.43 ± 0.003` (`2,362`) | `85.0` (`20.7%`) | `24.1` (`5.9%`) | `302.0` (`73.5%`) | `0.44 ± 0.005` (`46.3 ms`, `0.52×`) | `0.43 ± 0.001` (`32.4 ms`, `0.74×`) | `0.43 ± 0.002` (`31.7 ms`, `0.76×`) |
| `2k` | `0.70 ± 0.003` (`2,944`) | `134.5` (`19.7%`) | `38.6` (`5.7%`) | `509.9` (`74.7%`) | `0.73 ± 0.002` (`65.5 ms`, `0.59×`) | `0.71 ± 0.002` (`45.6 ms`, `0.85×`) | `0.73 ± 0.005` (`62.1 ms`, `0.62×`) |
| `4k` | `1.29 ± 0.005` (`3,177`) | `213.5` (`16.9%`) | `66.9` (`5.3%`) | `980.9` (`77.8%`) | `1.32 ± 0.003` (`97.0 ms`, `0.69×`) | `1.30 ± 0.002` (`75.8 ms`, `0.88×`) | `1.32 ± 0.002` (`92.0 ms`, `0.73×`) |
| `8k` | `2.48 ± 0.002` (`3,306`) | `395.1` (`16.3%`) | `139.3` (`5.7%`) | `1,894.9` (`78.0%`) | `2.58 ± 0.005` (`230.3 ms`, `0.60×`) | `2.54 ± 0.001` (`182.0 ms`, `0.77×`) | `2.55 ± 0.014` (`157.1 ms`, `0.89×`) |
| `16k` | `4.96 ± 0.001` (`3,303`) | `767.1` (`15.8%`) | `336.3` (`6.9%`) | `3,754.5` (`77.3%`) | `5.08 ± 0.005` (`433.0 ms`, `0.78×`) | `5.03 ± 0.004` (`371.3 ms`, `0.91×`) | `4.99 ± 0.021` (`308.3 ms`, `1.09×`) |
| `32k` | `10.15 ± 0.028` (`3,227`) | `1,508.4` (`15.2%`) | `923.9` (`9.3%`) | `7,490.4` (`75.5%`) | `10.10 ± 0.004` (`852.6 ms`, `1.08×`) | `10.01 ± 0.004` (`750.2 ms`, `1.23×`) | `9.88 ± 0.007` (`625.9 ms`, `1.48×`) |
| `64k` | `21.31 ± 0.058` (`3,076`) | `3,000.8` (`14.4%`) | `2,892.3` (`13.9%`) | `14,964.7` (`71.8%`) | `20.20 ± 0.011` (`1,765.9 ms`, `1.64×`) | `20.01 ± 0.010` (`1,550.2 ms`, `1.87×`) | `19.77 ± 0.002` (`1,293.6 ms`, `2.24×`) |
| `128k` | `46.88 ± 0.004` (`2,796`) | `5,972.5` (`13.0%`) | `10,039.5` (`21.9%`) | **`29,807.4` (`65.0%`)** | **`40.62 ± 0.003` (`3,735.2 ms`, `2.69×`)** | **`40.27 ± 0.019` (`3,327.8 ms`, `3.02×`)** | **`39.72 ± 0.012` (`2,808.8 ms`, `3.57×`)** |

### 3.3 `128k` 3-Way Decode Breakdown (`NVFP4` & `GGUF Q4_K_M`, Eager PyTorch+Triton, `±1σ` SE)

| Backbone | Mode | Eager Decode TPS (`tok/s ± 1σ`) | TPOT (`ms ± 1σ`) | `39-SWA` (`ms`, `%`) | `13-Global` (`ms`, `%`) | `52-MLP / Other` (`ms`, `%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `NVFP4` | Full Attention | `13.13 ± 0.08` | `76.14 ± 0.48` | `33.8` (`38.2%`) | `9.7` (`11.0%`) | `44.9` (`50.8%`) |
| `NVFP4` | NoPE `4k` (`BG ON`) | `12.36 ± 0.63` | `81.12 ± 4.12` | `22.4` (`34.2%`) | `11.0` (`16.8%`) | `32.1` (`49.0%`) |
| `NVFP4` | NoPE `4k` (`BG OFF`) | `12.04 ± 1.07` | `83.69 ± 7.46` | `29.1` (`37.0%`) | `13.3` (`16.9%`) | `36.3` (`46.1%`) |
| `NVFP4` | NoPE `1k` (`BG ON`) | `13.62 ± 0.63` | `73.56 ± 3.43` | `27.4` (`35.6%`) | `14.2` (`18.5%`) | `35.2` (`45.9%`) |
| `NVFP4` | NoPE `1k` (`BG OFF`) | `12.61 ± 0.80` | `79.60 ± 5.04` | `24.3` (`35.6%`) | `10.9` (`15.9%`) | `33.2` (`48.5%`) |
| `GGUF Q4_K_M` | Full Attention | `13.33 ± 0.43` | `75.08 ± 2.43` | `24.6` (`33.1%`) | `9.1` (`12.3%`) | `40.5` (`54.6%`) |
| `GGUF Q4_K_M` | NoPE `4k` (`BG ON`) | `13.52 ± 0.06` | `73.96 ± 0.32` | `24.6` (`31.7%`) | `11.6` (`14.9%`) | `41.2` (`53.3%`) |
| `GGUF Q4_K_M` | NoPE `4k` (`BG OFF`) | `13.63 ± 0.25` | `73.39 ± 1.35` | `24.2` (`33.0%`) | `9.8` (`13.4%`) | `39.3` (`53.7%`) |
| `GGUF Q4_K_M` | NoPE `1k` (`BG ON`) | `12.77 ± 0.40` | `78.39 ± 2.44` | `23.5` (`32.7%`) | `9.5` (`13.3%`) | `38.8` (`54.0%`) |
| `GGUF Q4_K_M` | NoPE `1k` (`BG OFF`) | `14.04 ± 0.12` | `71.22 ± 0.60` | `26.9` (`32.2%`) | `12.0` (`14.3%`) | `44.8` (`53.5%`) |

### Key 3-Way Architectural Findings (`39-SWA` vs `13-Global` vs `52-MLP`)

1. **`39-Layer SWA-2048` Scales Strictly Linearly (`O(N)`) with `78 MiB` Fixed KV**: Across `1k → 128k`, all 39 SWA layers grow strictly linearly (`86.7 ms → 5.62–5.68 s` on `NVFP4`, `85.0 ms → 5.97–6.01 s` on `GGUF Q4_K_M`), never becoming quadratic.
2. **Just `13` Global Full-Attention Layers Tie All `39` SWA Layers at `64k` and Become `#1` at `128k`**: At `1k`, the 13 Global layers cost `< 1/3` of the 39 SWA layers (`24.1 ms` / `11.7%` vs `86.7 ms` / `41.8%`). By **`64k`**, those 13 quadratic layers **tie all 39 SWA layers (`2.83 s` vs `2.83 s`, `26.8%` each)**; by **`128k`**, they overtake **BOTH `39-SWA` (`22.4%`) and `52-MLP` (`38.5%`)** to become the `#1` runtime bottleneck (`9.95 s`, **`39.2%`** of `NVFP4` TTFT) — and at `256k` (`vLLM`), they drive TTFT to `65.92 s`.
3. **`NoPE-Indexer` Restores `13-Global` Below `39-SWA`**: At `128k`, `NoPE-Indexer` shrinks `13-Global` by **`2.63×–3.63×`** on `NVFP4` (`9.95 s → 3.79 s` `4k ON` / `3.27 s` `4k OFF` / `2.74 s` `1k OFF`, `15.1%–19.8%` share) and **`2.69×–3.57×`** on `GGUF Q4_K_M` (`10.04 s → 3.74 s / 3.33 s / 2.81 s`, `7.2%–9.4%` share), bringing all 13 Global layers cleanly back below the 39 SWA layers (`5.62–6.01 s`) and locking prefill throughput flat (`6,669–7,055 tok/s` eager `NVFP4`, `7,765–8,757 tok/s` `vLLM`, `3,227–3,300 tok/s` `GGUF Q4_K_M`).
4. **Why `NVFP4` Sees Larger End-to-End Speedup Than `GGUF Q4_K_M` (Amdahl's Law)**: Blackwell hardware `W4A4` FP4 Tensor Cores keep `52-MLP+` down to `9.77 s` (`38.5%` of `128k` Full TTFT), whereas software-dequantized `GGUF Q4_K_M` spends `29.81 s` (`65.0%` of Full TTFT, rising to `75.5%–77.3%` under sparse attention) in `52-MLP+`. Consequently, the exact same `~6.3–7.2 s` Global-13 savings yields **`1.32×–1.40×` E2E (`1.30×–1.52×` in `vLLM`, `1.95×–2.20×` at `256k`)** on `NVFP4` vs **`1.15×–1.18×` E2E** on `GGUF Q4_K_M` at `128k`.
5. **Eager vs `CUDAGraph` Decode (`vLLM NVFP4` & `GGUF Q4_K_M`)**: In uncompiled Python eager mode, host kernel-launch overhead dominates (`32–38%` `SWA-39`, `46–55%` `MLP-52`, `11–18%` `Global-13`), holding both Full and fused 4-bit `NoPE-Indexer` around `12.4–14.0 tok/s`. Eliminating Python dispatch via `FULL CUDAGraph` raises Decode TPS by **`~5×` on `vLLM NVFP4` (`63.82–64.81 tok/s` at `256k`, `+9.4%..+11.1%` vs Full; `+5.5%` at `64k c=4`, `+6.5%` at `128k c=2`)** and **`~4.2×` on `GGUF Q4_K_M` (`51.77–52.18 tok/s` at `256k`, `+5.5%..+6.3%` vs Full)**, exposing Global-13 HBM bandwidth savings cleanly on both 4-bit architectures.

---

## 4. Multi-Horizon `RULER` (`16k → 128k`) & `262k`-Token Held-Out `32k` KL

### 4.1 Multi-Horizon 13-Subtask `RULER` (`n = 13` Subtasks/Horizon, `n = 52` 4-Horizon Mean, `±1σ` Subtask SEM)

| Backbone & Configuration | Budget (`B`) | `16k` (`n=13`) | `32k` (`n=13`) | `64k` (`n=13`) | `128k` (`n=13`) | 4-Horizon Mean (`n=52`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16 Full Attention` (Ref)** | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | **`100.00 ± 0.00%`** |
| `NVFP4 Full Attention` | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| `NVFP4 + NoPE-Indexer` (`BG ON`, `FP4` Cache) | `8,192` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| **`NVFP4 + NoPE-Indexer` (`INT4 Q4_0` Cache, `BG OFF` Default)** | **`4,096`** | **`100.00 ± 0.00%`** | **`100.00 ± 0.00%`** | **`100.00 ± 0.00%`** | **`98.46 ± 1.54%`** | **`99.62 ± 0.38%`** |
| `NVFP4 + NoPE-Indexer` (`INT4 Q4_0` Cache, `[Exp] BG v2 +12.5%`) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `98.46 ± 1.54%` | `99.23 ± 0.77%` | **`99.42 ± 0.43%`** |
| `NVFP4 + NoPE-Indexer` (`INT4 Q4_0` Cache, `[Exp] BG v2 +12.5%`) | `1,024` | `92.31 ± 7.69%` | `97.69 ± 2.31%` | `96.15 ± 3.85%` | **`96.92 ± 3.08%`** | **`95.77 ± 2.30%`** |
| `NVFP4 + NoPE-Indexer` (`INT4 Q4_0` Cache, `BG OFF` Extreme) | `1,024` | `92.31 ± 7.69%` | `98.46 ± 1.54%` | `88.46 ± 8.31%` | `88.46 ± 8.31%` | `91.92 ± 3.47%` |
| `NVFP4 + NoPE-Indexer` (`FP4` Cache, Legacy `BG v1`) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `96.92 ± 3.08%` | `99.23 ± 0.77%` | `99.04 ± 0.79%` |
| `NVFP4 + NoPE-Indexer` (`FP4` Cache, `BG OFF`) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `98.46 ± 1.54%` | `99.23 ± 0.77%` | `99.42 ± 0.43%` |
| `NVFP4 + NoPE-Indexer` (`FP4` Cache, Legacy `BG v1`) | `1,024` | `89.23 ± 8.04%` | `98.46 ± 1.54%` | `89.23 ± 8.04%` | `89.23 ± 8.04%` | `91.54 ± 3.45%` |
| `NVFP4 + NoPE-Indexer` (`FP4` Cache, `BG OFF`) | `1,024` | `92.31 ± 7.69%` | `96.92 ± 3.08%` | `96.15 ± 3.85%` | `89.23 ± 8.04%` | `93.65 ± 2.98%` |
| `GGUF Q4_K_M Full Attention` | Full | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `100.00 ± 0.00%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, `INT4` Cache) | `8,192` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `99.23 ± 0.77%` | `99.23 ± 0.77%` | `99.62 ± 0.27%` |
| **`GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, Default)** | **`4,096`** | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `97.69 ± 2.31%` | `96.15 ± 3.85%` | **`98.46 ± 1.11%`** |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG OFF`, `INT4` Cache) | `4,096` | `100.00 ± 0.00%` | `100.00 ± 0.00%` | `97.69 ± 2.31%` | `100.00 ± 0.00%` | `99.42 ± 0.58%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG ON`, Extreme) | `1,024` | `92.31 ± 7.69%` | `97.69 ± 2.31%` | `89.23 ± 8.04%` | `86.92 ± 9.01%` | `91.54 ± 3.56%` |
| `GGUF Q4_K_M + NoPE-Indexer` (`BG OFF`, Extreme) | `1,024` | `90.77 ± 7.72%` | `97.69 ± 2.31%` | `95.38 ± 4.62%` | `86.92 ± 9.01%` | `92.69 ± 3.19%` |

### 4.2 Large-Sample Held-Out `32k` Softcapped Logit KL (`n = 8` Trajectories = `262,144` Positions, `±1σ` Family SEM)

Unlike finite-sample binary QA suites, exact per-token softcapped logit KL (`final_logit_softcapping = 20.0`) over **`262,144` token positions** (`4` balanced task families: UUID retrieval, multi-hop chains, Long-CoT math/code, and diffuse long-document aggregation) cleanly separates backbone quantization physics from sparse routing tax:

| Evaluation Series | Dense Quant Floor vs `BF16` (`±1σ` SEM) | `B = 16,384` | `B = 8,192` | `B = 4,096` (Default) | `B = 2,048` | `B = 1,024` (Extreme) | Diffuse-Doc KL @ `1k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16` + `NoPE-Indexer` (`FP4` Cache, Ref)** | `0.0000` | `0.0023 ± 0.0005` | `0.0051 ± 0.0009` | `0.0125 ± 0.0039` | `0.0238 ± 0.0078` | `0.0466 ± 0.0188` | `0.0998` |
| **`GGUF Q4_K_M` Intra-Backbone (`BG ON`, `INT4`)** | — | `0.0063 ± 0.0043` | `0.0088 ± 0.0044` | `0.0174 ± 0.0048` | `0.0287 ± 0.0059` | `0.0538 ± 0.0122` | **`0.0772`** |
| `GGUF Q4_K_M` Intra-Backbone (`BG OFF`, `INT4`) | — | `0.0056 ± 0.0036` | `0.0106 ± 0.0048` | `0.0184 ± 0.0056` | `0.0299 ± 0.0075` | `0.0556 ± 0.0130` | `0.0846` |
| **`NVFP4` Intra-Backbone (`INT4 Q4_0` Default, `BG OFF`)** | — | `0.0282 ± 0.0138` | `0.0359 ± 0.0173` | **`0.0452 ± 0.0177`** | `0.0641 ± 0.0242` | `0.0920 ± 0.0303` | `0.1122` |
| **`NVFP4` Intra-Backbone (`INT4 Q4_0`, `[Exp] BG v2 +12.5%`)** | — | **`0.0282 ± 0.0140`** | **`0.0327 ± 0.0140`** | **`0.0427 ± 0.0169`** | **`0.0606 ± 0.0217`** | **`0.0843 ± 0.0253`** | `0.1123` |
| `NVFP4` Intra-Backbone (`FP4`, Legacy `BG v1`) | — | `0.0291 ± 0.0142` | `0.0348 ± 0.0170` | `0.0425 ± 0.0159` | `0.0594 ± 0.0191` | `0.0896 ± 0.0267` | `0.1214` |
| `NVFP4` Intra-Backbone (`FP4`, `BG OFF`) | — | `0.0291 ± 0.0140` | `0.0357 ± 0.0182` | `0.0440 ± 0.0169` | `0.0593 ± 0.0195` | `0.0913 ± 0.0285` | `0.1253` |
| **`GGUF Q4_K_M` End-to-End vs `BF16_Full` (`BG ON`)** | **`0.0556 ± 0.0290`** | `0.0601 ± 0.0333` | `0.0608 ± 0.0328` | `0.0632 ± 0.0291` | `0.0777 ± 0.0320` | `0.1019 ± 0.0368` | `0.1067` |
| **`NVFP4` End-to-End vs `BF16_Full` (`BG ON`)** | **`0.1724 ± 0.1490`** | `0.1798 ± 0.1569` | `0.2034 ± 0.1771` | `0.2166 ± 0.1819` | `0.2426 ± 0.1920` | `0.2924 ± 0.2169` | `0.1233` |

**Physical Explanation (`W4A16 + Q6_K` vs `W4A4`)**: Because BOTH backbones use the identical uncompressed `BF16` main KV cache, identical `72 B/vec` 4-bit Index Cache, and identical `68.38 MiB` `NoPE-Indexer`, the **`3.10×` lower dense quantization floor** (`0.0556` vs `0.1724`) and **`2.0×–5.2×` lower intra-backbone sparse KL** on `GGUF Q4_K_M` isolate backbone quantization physics: `GGUF Q4_K_M` keeps activations smooth in `W4A16` and promotes sensitive projections (`v_proj`, `down_proj`, `lm_head`) to `Q6_K`, whereas `NVFP4` quantizes all 156 MLP activations dynamically to `FP4` (`W4A4`), creating discrete activation step boundaries that amplify tiny attention-output perturbations across 52 layers.

### 4.3 High-Power `n = 233` (`>= 200`) Paired `[Experimental]` `bg_budget_ratio` Sweep on 30.5B `NVFP4` (`INT4 Q4_0`)

To eliminate between-item variance masking (`±6–9%` unpaired binomial SE on `n = 28..60` QA sets), [`scripts/run_int4_quality_and_paired_bg_sweep.py`](../scripts/run_int4_quality_and_paired_bg_sweep.py) evaluated `PairedBGRatioSweepEvaluator` (`10,000` paired bootstrap resamples, tie-corrected Wilcoxon signed-rank test, exact log-space binomial sign test) across **`n = 233` strictly paired items** on `Muse-Glimmer-1.5-30B-NVFP4` (`INT4 Q4_0` Index Cache, 30B-calibrated upper-tail-truncated anisotropic parameters `tau_sharp = 0.25`, `margin_sharp = 0.15`, `variance_scale = 0.35`, `merge_logit_bias = -1.25`):
- **`168` diffuse long-context `32k` windows** (`14` held-out `32k` sequences × `12` non-overlapping `64`-token suffix windows = `10,752` tokens across `long_context_eval_32k`, `diffuse_long_doc_aggregation`, `long_cot_math_code_reasoning`, `multihop_variable_chain`, and `uuid_multikey_retrieval`), plus
- **`65` multi-horizon `RULER` items** (`13` subtasks × `5` strata across `16k, 32k, 64k`: `55` `ruler_sharp_needle` + `10` `ruler_freq_aggregation` `cwe`/`fwe` items).

| Exact Budget | `bg_budget_ratio` (`+r_bg`) | Exact `P=16` Pages (`dyn`) | Additive `C_bg` | Mean Softcapped KL (`n=233`) | Paired `Δ_KL ± 1σ_paired` | `95%` Bootstrap CI (`Δ_KL`) | Wilcoxon `p` (2-sided / 1-sided) | Sign Test (`+ / -`, `p`) | `ruler_sharp_needle` `Δ_KL` (`n=55`) | `long_context_eval_32k` `Δ_KL` (`n=72`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,096` | `0.0` (`BG OFF` Default) | `256` (`224`) | `+0` | `0.035004` | `+0.000000 ± 0.000000` | `[+0.000000, +0.000000]` | `1.00e+00` | `0 / 0` (`1.00`) | `+0.00000` | `+0.00000` |
| `4,096` | `0.03125` (`+3.125%`) | `256` (`224`) | `+128` | `0.034762` | `-0.000242 ± 0.000713` | `[-0.001646, +0.001117]` | `8.80e-01` / `5.61e-01` | `120 / 113` (`0.694`) | `-0.00020` | `-0.00178` |
| `4,096` | `0.0625` (`+6.25%`) | `256` (`224`) | `+256` | `0.034316` | `-0.000688 ± 0.000787` | `[-0.002221, +0.000853]` | **`4.42e-02` / `2.21e-02`** | **`98 / 135` (`0.0182`)** | **`-0.00029`** | `-0.00124` |
| **`4,096`** | **`0.125` (`+12.5%`, Default `BG=1`)** | **`256` (`224`)** | **`+512`** | **`0.033279` (`-4.9%`)** | **`-0.001725 ± 0.000740`** | **`[-0.003266, -0.000370]`** | **`1.87e-03` / `9.33e-04`** | **`95 / 138` (`5.82e-03`)** | **`-0.00036`** | **`-0.00253` (`p=0.023`)** |
| `4,096` | `0.25` (`+25.0%`) | `256` (`224`) | `+1,024` | `0.032905` (`-6.0%`) | `-0.002099 ± 0.000959` | `[-0.004100, -0.000392]` | **`1.81e-03` / `9.06e-04`** | **`95 / 138` (`5.82e-03`)** | `-0.00035` | `-0.00253` (`p=0.023`) |
| `1,024` | `0.0` (`BG OFF` Extreme) | `64` (`48`) | `+0` | `0.116823` | `+0.000000 ± 0.000000` | `[+0.000000, +0.000000]` | `1.00e+00` | `0 / 0` (`1.00`) | `+0.00000` | `+0.00000` |
| `1,024` | `0.03125` (`+3.125%`) | `64` (`48`) | `+32` | **`0.082287` (`-29.6%`)** | `-0.034536 ± 0.023680` | `[-0.086386, +0.000544]` | **`3.20e-02` / `1.60e-02`** | `105 / 128` (`0.149`) | `-0.14017` | `+0.00380` |
| `1,024` | `0.0625` (`+6.25%`) | `64` (`48`) | `+64` | `0.097244` (`-16.8%`) | `-0.019578 ± 0.016564` | `[-0.056791, +0.002118]` | `7.66e-01` / `3.83e-01` | `114 / 119` (`0.793`) | `-0.08409` | `+0.00727` |
| `1,024` | `0.125` (`+12.5%`) | `64` (`48`) | `+128` | `0.098691` (`-15.5%`) | `-0.018131 ± 0.016245` | `[-0.054143, +0.002060]` | `9.87e-01` / `5.07e-01` | `114 / 119` (`0.793`) | `-0.07726` | `+0.00392` |
| `1,024` | `0.25` (`+25.0%`) | `64` (`48`) | `+256` | `0.086697` (`-25.8%`) | `-0.030126 ± 0.021010` | `[-0.075932, +0.001178]` | `4.79e-01` / `2.39e-01` | `109 / 124` (`0.359`) | `-0.12557` | `+0.00519` |

**Honest Empirical Synthesis (`BG OFF` Default vs. `[Experimental]` `BG v2 +12.5%`)**:
1. **`+12.5%` (`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`) Is the Exact Statistical & Granularity Knee When `BG=1`**: At `B = 4,096`, `softcapped_kl` decreases strictly monotonically across `0% → 3.125% → 6.25% → 12.5% → 25%`, reaching **`p = 1.87 × 10^-3`** (`95% CI = [-0.00327, -0.00037]`, `138` wins vs `95` losses) at `+12.5%` (`m = 0`, `B_bg = 64` at `32k`), with **zero sharp-needle KL loss** (`ruler_sharp_needle` `0.00130 → 0.00094`) and **improved greedy `RULER 16k–128k` at `1k` (`91.92% → 95.77%`, `100.00%` NIAH at `32k–128k`)**.
2. **Why `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (`OFF`) Remains the Strict Production Default**: At `B = 4,096`, `BG OFF` already achieves **`99.62 ± 0.38%`** on `RULER 16k–128k`, runs **`2.10 s` faster at `256k` `vLLM` (`26.60 s` vs `28.69 s`, `0.0%` `1k` prefill tax)**, matches native C++/CUDA `llama.cpp` directly, and avoids smoothing extreme high-entropy random-UUID token continuations (`uuid_multikey_retrieval` ground-truth `token_nll` `18.95 → 19.22 nats`, whereas `ruler_freq_aggregation` NLL improves `0.432 → 0.399..0.376 nats`, `p = 0.0195`). Keeping Background Summary `[Experimental]` (default `OFF`) gives production users maximum speed out-of-the-box while preserving an empirically validated `+12.5%` opt-in for diffuse aggregation and teacher-KL alignment.

---

## 5. Official Model Card Benchmarks (`±1σ` Binomial SE & Honest Variance Framing)

Every binary evaluation suite below reports exact item count `n` and binomial standard error $\mathrm{SE} = \sqrt{\hat{p}(1 - \hat{p}) / n}$.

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
  - **`Background Summary OFF` (`MUSE_SPARSE_BACKGROUND_SUMMARY=0`)**: Allocates `100%` of the `1,024`-token budget to exact `16`-token pages, cutting `256k` `vLLM` TTFT further (`29.94 s` vs `33.13 s`, `2.20×` vs `1.99×`) and lifting `256k` `vLLM` Decode TPS to **`64.81 tok/s` (`+11.1%`)**, while favoring sharp localized retrieval/grounding (`ScreenSpot-Pro @ 1k`: `64.58%` vs `60.42%` on both backbones; `RULER 4-Len @ 1k`: `93.65%` vs `91.54%` on `NVFP4`).

### 5.1 How Adaptive Background Summary & Zero-Double-Counting Online-LSE Work

![Global NoPE Layer Block Architecture with Switchable Background Summary](../assets/nope_indexer_background_summary.svg)

Across each of the 13 Global NoPE layers (`[3, 7, 11, ..., 51]`, `32 Q : 2 KV` with 16:1 GQA group $g = \lfloor h / 16 \rfloor$, head dimension $d = 128$, and `rope_theta = 0`), the frozen `30.5B` backbone maps post-norm hidden states $h _ t \in \mathbb{R}^{6656}$ to scaled `qk_norm` queries and keys, values, and pre-output sigmoid gates (`gate_proj`):

$$
\tilde{q}_{t,h} = 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right), \qquad \tilde{k}_{j,g} = \mathrm{QKNorm}\left(W_K^{(g)} h_j\right), \qquad v_{j,g} = W_V^{(g)} h_j, \qquad g_{t,h} = \sigma\left(W_{\text{gate}}^{(h)} h_t\right) \in (0, 1)^d
$$

Whenever $N \le B _ {\text{eff}}$, `NoPE-Indexer` executes unmodified causal dense attention (`is_dense_passthrough = True`, zero short-context drift). In the sparse regime ($N > B _ {\text{eff}}$), the decoupled Pure-NoPE `4×4 → P=16` indexer selects physical `16`-token pages $\mathcal{S} _ {t,g}$ (combining fixed sink/tail anchors $\mathcal{S} _ {\text{anc}}$ of `512` tokens for budgets $\ge 4096$ or `256` tokens for `1024..2048` with retrieved top-K pages $\mathcal{S} _ {\text{topk}}$), while the optional Background Summary branch ([`src/muse_sparse/attention/background_summary.py`](../src/muse_sparse/attention/background_summary.py)) summarizes unselected completed-past tokens in four stages:

#### Stage 1 — Base 64-Token Value-Salience Pooling (`BackgroundSummaryBranch.compress_base_blocks64`)

Every contiguous `64`-token KV block (`4` physical `P = 16` pages, block index $n$, valid token count $c _ n = \min(64, N - 64n)$) is pooled per KV head $g$ using value-driven salience weights $\pi _ {n,i}^{(g)}$ and intra-block slot-embedding residual MLPs (`SiLU`):

$$
a_{n,i}^{(g)} = \begin{cases} \langle w_{\text{sal}}^{(g)}, V_{n,i}^{(g)} \rangle, & 0 \le i < c_n \\ -\infty, & c_n \le i < 64 \end{cases}, \qquad \pi_{n,i}^{(g)} = \frac{\exp\left(a_{n,i}^{(g)}\right)}{\sum_{j=0}^{c_n - 1} \exp\left(a_{n,j}^{(g)}\right)}
$$

$$
\phi_K^{(g)}(z) = W_{\text{bg},K2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},K1}^{(g)} z\right), \qquad \phi_V^{(g)}(z) = W_{\text{bg},V2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},V1}^{(g)} z\right)
$$

$$
\bar{K}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\left(\tilde{K}_{n,i}^{(g)} + E_{K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(V_{n,i}^{(g)} + \phi_V^{(g)}\left(V_{n,i}^{(g)} + E_{V,i}^{(g)}\right)\right)
$$

Here $E _ K$ and $E _ V$ in $\mathbb{R}^{2 \times 64 \times 128}$ provide learnable intra-block slot embeddings, $w _ {\text{sal}} \in \mathbb{R}^{2 \times 128}$ is zero-initialized (so $\pi _ {n,i}^{(g)}$ equals $1 / c _ n$ at initialization), and the output projections of $\phi _ K$ and $\phi _ V$ are zero-initialized identity-preserving residuals. Committed base summaries $\bar{K} _ n^{(0)}$ and $\bar{V} _ n^{(0)}$ are cached incrementally in the active summary cache format (`72 B/vec` 4-bit `FP4`/`INT4`, `FP8`, or `BF16`).

#### Stage 2 — Parameter-Free Dyadic Pyramid & Budget Conservation (`adaptive_cmp_cap_for_budget`, `pool_dyadic_pyramid`)

To prevent long-horizon summary slots from starving exact `P = 16` pages at tight budgets (`1k–4k`) or ultra-long contexts (`128k–256k+`), an adaptive slot cap $C _ {\max}$ bounds summary allocation:

$$
C_{\max}(B_{\text{eff}}) = \begin{cases} \min\left(64, \max\left(16, \lfloor (B_{\text{eff}} - B_{\text{anc}}) / 4 \rfloor\right)\right), & B_{\text{eff}} \le 1024 \\ 128, & 1024 < B_{\text{eff}} \le 2048 \\ 512, & 2048 < B_{\text{eff}} \le 4096 \\ 1024, & B_{\text{eff}} > 4096 \end{cases}, \qquad C_{\text{eff}} = \min\left(\left\lceil \frac{N}{64} \right\rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}}\right)
$$

The dyadic level $m \ge 0$ and coarse super-block span $B _ {\text{bg}}$ scale automatically with **zero extra learned parameters**:

$$
m = \max\left(0, \left\lceil \log_2\left(\frac{N}{64 \cdot C_{\text{eff}}}\right) \right\rceil\right), \qquad B_{\text{bg}} = 64 \cdot 2^m, \qquad N_{\text{bg}} = \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{eff}}
$$

Pooling each dyadic group $\mathcal{G} _ b$ of $2^m$ base summaries weighted by valid token counts $c _ u$ produces super-block summaries:

$$
\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{K}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{V}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{dyn}} + N_{\text{bg}} \le B_{\text{eff}}
$$

where the dynamic page budget $B _ {\text{dyn}}$ rounds remaining token capacity down to `16`-token page multiples, enforcing strict per-KV-head active-budget conservation.

#### Stage 3 — Disjoint Unselected Remainder & Zero-Double-Counting Mass Bias (`_compute_prefill_n_rem_from_tile_p16_mask`)

Let $\mathcal{P} _ b$ denote the `4 * 2^m` physical `P = 16` pages inside super-block $b$, where page $p$ holds $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ valid tokens. Pages already selected in $\mathcal{S} _ {t,g}$ are **excluded** from the remainder count $n _ {\text{rem},t,b}^{(g)}$ (zero double-counting), and any super-block overlapping or succeeding the active prefill query tile start $t _ {\text{start}}$ is masked to zero (zero future-token leakage):

$$
n_{\text{rem},t,b}^{(g)} = \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p
$$

During single-token decode at $t = N - 1$, the active trailing block is covered by the exact tail anchor $\mathcal{S} _ {\text{anc}}$, so counting unselected tokens outside $\mathcal{S} _ {t,g}$ inside $\mathcal{P} _ b$ is identically causal. Each query head $h$ in GQA group $g$ scores only super-blocks with $n _ {\text{rem},t,b}^{(g)} > 0$, adding exact log-cardinality bias $+\ln n _ {\text{rem},t,b}^{(g)}$:

$$
s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \frac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}
$$

$$
L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}
$$

#### Stage 4 — Calibrated Pre-Gate Online-LSE Partition Merge & ON/OFF Switch (`OnlineLSEBranchFusion`)

In parallel, exact `BF16` block-sparse attention over selected tokens $\mathcal{T} _ t$ (causal tokens whose page belongs to $\mathcal{S} _ {t,g}$) yields exact branch output $u _ {\text{slc},t}^{(h)}$ and natural log-sum-exp $L _ {\text{slc},t}^{(h)}$:

$$
L_{\text{slc},t}^{(h)} = \ln \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \rangle}{\sqrt{d}}\right), \qquad u_{\text{slc},t}^{(h)} = \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \rangle}{\sqrt{d}} - L_{\text{slc},t}^{(h)}\right) v_{j,g}
$$

Summing unselected tokens $N _ {\text{rem},t}^{(g)}$ across all super-blocks and letting $B _ {\text{slc}}$ denote the selected-token budget, horizon-remainder scaling $\gamma _ {\text{rem},t}^{(g)}$ prevents unbounded $O(N)$ unselected tail mass at `128k–256k+` from diluting sharp needle retrieval, while per-head query-gate calibration $\psi _ {t,h}$ (`FP32`, initialized at $\delta _ h = -2.0$ and $w _ {\psi,h} = 0$) compensates for intra-block compression variance:

$$
\gamma_{\text{rem},t}^{(g)} = \min\left(1, \frac{B_{\text{slc}}}{\max\left(1, N_{\text{rem},t}^{(g)}\right)}\right), \qquad \psi_{t,h} = \delta_h + \left\langle w_{\psi,h}, [\tilde{q}_{t,h} ; g_{t,h}] \right\rangle
$$

$$
\lambda_{\text{bg},t}^{(h)} = \begin{cases} \sigma\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right), & N_{\text{rem},t}^{(g)} > 0 \land \mathrm{BG} = 1 \\ 0, & N_{\text{rem},t}^{(g)} = 0 \lor \mathrm{BG} = 0 \end{cases}
$$

$$
u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)}, \qquad y_t = W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
$$

- **Exact Partition-Merge Limit & Pre-Gate Placement**: When $\alpha _ h = 1$, $\gamma _ {\text{rem},t}^{(g)} = 1$, and $\psi _ {t,h} = 0$, the exact branch weight $1 - \lambda _ {\text{bg},t}^{(h)}$ recovers the exact two-partition softmax `Online-LSE` denominator identity in $O(1)$ register operations without re-scanning KV tokens:

$$
1 - \lambda_{\text{bg},t}^{(h)} = \frac{\exp\left(L_{\text{slc},t}^{(h)}\right)}{\exp\left(L_{\text{slc},t}^{(h)}\right) + \exp\left(L_{\text{bg},t}^{(h)}\right)}
$$

Fusing $u _ {\text{slc},t}^{(h)}$ and $u _ {\text{bg},t}^{(h)}$ **strictly before** frozen multiplicative gating (`gate_proj`) and output projection $W _ O$ (`o_proj`) preserves the base `30.5B` layer's output subspace.

- **Zero-Retraining `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` Switch**: Toggling `MUSE_SPARSE_BACKGROUND_SUMMARY=0` on the identical `NoPE-Indexer` checkpoint (`nope_indexer_bf16.safetensors` / `nope_indexer_fp8.safetensors` on [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)) sets $N _ {\text{bg}} = 0$ and $\lambda _ {\text{bg},t}^{(h)} = 0$ (so $u _ {\text{fused},t}^{(h)}$ equals $u _ {\text{slc},t}^{(h)}$), routing `100%` of the dynamic page budget to exact `P = 16` pages and bypassing summary cache allocation and fusion kernels altogether.

### 5.2 Literature & Theoretical Provenance

`Background Summary` synthesizes three established sparse-attention and exact softmax-partition principles, adapted specifically to `Muse-Glimmer-1.5-30B`'s frozen Global NoPE (`rope_theta = 0`) gated architecture:

- **Coarse-Compression + Fine-Selection Branch Decomposition & Intra-Block Slot MLP**: Builds on **DeepSeek Native Sparse Attention (NSA)** (Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025) and **InfLLM-v2** (2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)) — simplified from three branches to two on Global NoPE layers (since `39/52` layers already run hardware `SWA-2048` local attention) and augmented with learnable `64`-slot intra-block positional embeddings $E _ K$ and $E _ V$ to preserve token order under NoPE (`rope_theta = 0`).
- **Value-Driven Salience Pooling, Unnormalized Key Cumulant Bound, & Parameter-Free Dyadic Pyramid**: Value-salience weighting draws on **Dynamic Mask Attention (DMA)** (2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)) and **Dynamic Memory Compression (DMC)** (Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024), keeping compressed keys unnormalized to satisfy Jensen's log-sum-exp cumulant bound without post-pooling `qk_norm` distortion, and extending fixed `64`-token pooling to `128k–1M` contexts via a parameter-free dyadic $64 \cdot 2^m$ pyramid.
- **Disjoint Complement Masking, $+\ln n _ {\text{rem}}$ Multiplicity Bias, & Pre-Gate `Online-LSE` Partition Merge**: Two-partition log-sum-exp rescaling follows **Online Softmax** (Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)) and **FlashAttention** (Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022), combined with cluster-cardinality log-mass compensation $+\ln n _ {\text{rem}}$ from **Clustered / Multipole Attention** (Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825); Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)) — adding strict complement masking to exclude selected pages $\mathcal{S} _ {t,g}$ from super-block $\mathcal{P} _ b$ (zero double-counting) and fusing strictly before frozen multiplicative `gate_proj`.
