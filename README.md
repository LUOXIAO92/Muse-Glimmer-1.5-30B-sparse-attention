# Muse-Glimmer-1.5-30B Sparse Attention (`H-NSAR` & `Quest` Modes + One-Click `vLLM` Docker)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

High-efficiency sparse-attention runtime, **100% self-replay alignment pipeline**, bundled `12.01 MiB` `BF16` `H-NSAR` routers (`6,287,840` parameters across the **13 Global NoPE `32Q:2KV` layers**), and **one-click full Vision + Text multimodal OpenAI-compatible `vLLM` Docker serving** (`LANGUAGE_MODEL_ONLY=0` default) for Meta's **`Muse-Glimmer-1.5-30B-NVFP4`**.

- **Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE `4×4 → P=16` Indexer, `cmp=ON/OFF` & `NVFP4` Ablations, Official Model Card, `BF16 → GGUF v3` Export, & Zero-Shot `NVFP4` / `GGUF Q4` Transfer Report**: [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) ([`results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`](results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json), [`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json))
- **Phase-2B Ultra-Low-Budget RULER (`512–32k`), 6-Variant Ablations, SVD Spectrum, & Official Model Card Report**: [`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md) ([`results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`](results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json))
- **Live Multimodal Head-to-Head & `2k–256k` `FULL CUDAGraph` Speed Report**: [`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md) ([`results/head_to_head_benchmarks.json`](results/head_to_head_benchmarks.json))
- **Full Quantitative Tables & 19-Variable Serving Config Reference**: [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md)
- **Full Research, Ablations, & Systems Report**: [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md)
- **Raw Pareto & `1M`-Token Scaling Metrics**: [`results/t10_final_pareto_metrics.json`](results/t10_final_pareto_metrics.json)

---

## Highlights

- **Targeted Hybrid Sparsity (`13` Global NoPE Layers Only)**: Leaves all **39 `sliding_attention` (`window = 2048`, RoPE)** layers 100% untouched (`78.0 MiB` fixed BF16 KV footprint at any context length) and compresses only the **13 Global NoPE (`rope_theta = 0`, `32Q:2KV` `16:1` GQA, `head_dim = 128`, `qk_norm = 3.87`, `output_gate_proj`)** layers (`3, 7, 11, ..., 51`).
- **One-Click Multimodal `vLLM` OpenAI Server with Zero-Copy Triton Prefill & Fused `FULL CUDAGraph` Sparse Decode (`docker compose up -d`, `LANGUAGE_MODEL_ONLY=0` Default)**: Native `vllm.general_plugins` integration (`muse_sparse`) pairing a **zero-copy Triton paged block-sparse Flash-Prefill + `O(chunk)` summary pipeline** (**`29.1–30.4 s` `256k` cold TTFT, `2.23×–2.33×` faster than `Full Attention NVFP4`'s `67.7 s`**) with **all 52 layers (including all 13 Global NoPE sparse layers) captured inside `vLLM V1` `FULL` CUDA Graphs** via `<= 5` fused `Block64`-cached active-range radix top-k Triton kernels (`block_size = 16`, streaming `MXFP8` + `W4A16_NVFP4` vision-tower dequantization to `BF16` for full Vision + Text serving, zero-tax short-context decode at **`65.2–65.8 tok/s`** at `2k`, scaling to **`60.7–63.1 tok/s` at `256k` (`+8.0%–12.3%` faster than `Full Attention NVFP4`)**, and batched decode up to **`434.6 tok/s` (`c=8`)** / **`248.9 tok/s` at `96k c=4` (`+17.0%`)**) exposing `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`. Set `LANGUAGE_MODEL_ONLY=1` for optional text-only mode.
- **Multi-Mode Serving Architecture (Bundled Out-of-the-Box)**:
  1. **`H-NSAR v3` (`MUSE_SPARSE_MODE=hnsar_v3`, Phase-3 Overall Champion — `100%` Frozen Backbone, Zero LoRA)**: Decoupled Pure-NoPE `4×4-Token → P=16` Page Indexer + optional Stage-2 adaptive `Online-LSE` coarse `cmp` (`67.76M` params bundled at `68.38 MiB` in per-row `FP8_E4M3` at [`weights/hnsar_v3_nope_indexer_fp8.safetensors`](weights/hnsar_v3_nope_indexer_fp8.safetensors)) with unit-scale `NVFP4` summary cache (`72 B/vec`, `3.56×` smaller HBM) and same-checkpoint `cmp=ON` vs. `cmp=OFF` toggling. Reaches **`100.0%` `128k` RULER at `4,096–32,768` (`98.5% @ 2k`, `96.9% @ 1k`, `78.5% @ 512`, `100.0%` NIAH from `B=1,024` onward)**, cuts held-out `32k` Full-KL **`1.9×–11.7×`** below Landmark-1, delivers **`75.00%` `MLCR (AA)` at `@ 2,048` (`46.1×` compression, `cmp=OFF`)**, **`66.67%` `ScreenSpot-Pro @ 2k` (`+4.17 pp` > Full BF16)**, and **`61.66%` (`0.00 pp` zero-drift) `MMMU Pro @ 8k` → `65.00% @ 2k` → `68.33% @ 1k`**, plus one-click **`BF16 → GGUF v3`** export.
  2. **`H-NSAR` (`MUSE_SPARSE_MODE=hnsar`, Compact Default)**: Lightweight `6,287,840`-param learned sparse router + coarse-summary merge (`0.0206%` of the frozen `30.5B` backbone, bundled in zero-pickle `BF16` format at [`weights/hnsar_stage3_routers_bf16.safetensors`](weights/hnsar_stage3_routers_bf16.safetensors)).
  3. **`H-NSAR + Pure QK LoRA` (`MUSE_SPARSE_MODE=hnsar_lora`, Phase-2B Landmark-1)**: Self-replay-aligned **Pure `QK-Only` LoRA (`r=32`, `v_proj/o_proj` 100% frozen)** + `H-NSAR` routers (`13,636,064` params / `26.03 MiB` total, auto-bundled at [`weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors`](weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors) and [`weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors`](weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors)).
  4. **`Quest-Calibrated` (`MUSE_SPARSE_MODE=quest_calibrated`)**: Router-free head-calibrated NoPE Gate-Weighted `Quest/LServe P=16` + `XAttention B=64` mode (`832` static head weights, `0` neural router layers; [`configs/calibrated_qhead_weights.json`](configs/calibrated_qhead_weights.json)), alongside zero-parameter **`Quest-Free`** (`MUSE_SPARSE_MODE=quest_free`).

---

## 1. Architecture & `H-NSAR` Design Lineage

![Architecture Overview](assets/architecture_overview.png)

- **39 Untouched Local Layers + 13 Sparse Global NoPE Layers**: `Muse-Glimmer-1.5-30B-NVFP4` (`30.5B` parameters, `14.59 GiB` frozen text-only GPU footprint) stacks 52 decoder layers as `[Local, Local, Local, Global] × 13`. Empirical profiling over `262,144` self-replay tokens shows the 13 Global NoPE layers carry `42.94%` of attention probability mass strictly beyond `2,048` tokens with strong `KV0` vs `KV1` head specialization (`0.507` page Jaccard), motivating independent `2 × B` (`16Q:1KV`) page tables per Global layer.
- **Zero Short-Context Tax**: Whenever `seq_len <= B_eff`, `muse_sparse` delegates directly to `vLLM`'s native FlashAttention kernel with zero routing overhead.
- **Unified `P = 16` Paged KV & Incremental Summaries**: Supports both `BF16` (`1,024 B/tok/layer`) and QAT Unit-Scale `NVFP4` (`288 B/tok/layer`, `3.56×` smaller physical HBM) Global KV pages with `O(1)` slot-mapped `(k_min, k_max)`, `AttnGate`, and dyadic `cmp` summaries.

### What is `H-NSAR`? (Design Lineage & Attribution)

**`H-NSAR` (*Hybrid NoPE Sparse Attention Retrofit*)** is this project's composite engineering architecture for retrofitting frozen hybrid `SWA + Global NoPE` models without full-backbone retraining. Rather than claiming a new standalone attention primitive, `H-NSAR` systematically combines four mature published sparse-attention mechanisms with two project-specific adaptations tailored to frozen `Muse-Glimmer-1.5-30B`:

- **Reused Mature Foundations**:
  - **Quest / LServe**: `P = 16` physical page channelwise `(k_min, k_max)` bounding-box upper-bound scoring over paged KV caches.
  - **XAttention**: `B = 64` antidiagonal strided block-importance prefill scoring.
  - **SeerAttention-R**: Post-training self-distilled `AttnGate` (`d_g = 64`) learned key-summary routing gates.
  - **NSA / InfLLM-v2**: Multi-branch decomposition pairing fine token/page selection (`slc`) with a coarse block-compression summary branch (`cmp`, omitting NSA's 3rd sliding-window branch since 39 dedicated SWA-2048 layers already exist).
- **Project-Specific Frozen-Backbone Adaptations**:
  - **Convex Online-LSE Disjoint Partition Merging**: Replaces pretraining-style independent sigmoid branch gates (`nsa_sigmoid`, which double-count selected tokens and shift pre-`o_proj` norms on a frozen backbone) with an exact disjoint `Online-LSE` log-partition merge (`0` double-counting via remainder masks `n_rem = 0 -> -inf`, plus `scale_rem` horizon-remainder length-extrapolation stabilization), cutting 13-layer reconstruction error by `-11.1%` to `-38.9%` in controlled ablations.
  - **`output_gate_proj`-Weighted `16:1` Per-KV-Head `16-Token Sub-Page Routing` (`P = 16`)**: Uses the frozen backbone's own pre-`o_proj` sigmoid gate magnitudes (`r = +0.672` mean, `+0.940` at Layer 51 with true retrieval heads) to weight 16-query-head GQA page votes independently for `KV0` and `KV1`, dropping held-out `8,192`-budget Forward KL by `-62.7%` relative to `64-token block routing` (`B = 64`).

---

## 2. Visual Benchmark Results (Live Multimodal Head-to-Head, `16k → 2k` Pareto, & `64k → 1M` Scaling)

### 2.1 Live Multimodal `vLLM` Head-to-Head Accuracy & `2k–256k` `FULL CUDAGraph` Streaming Speed

![Head-to-Head Benchmarks and 2k-to-256k FULL CUDAGraph Streaming Speed](assets/head_to_head_benchmarks.png)

- **Complete `11/11` Head-to-Head Reasoning, Instruction, & Multimodal Parity (`1,699` Items Each, Zero Short-Context Tax)**: On the identical multimodal `vLLM` server, **`H-NSAR @ 8,192`** ties `Full Attention NVFP4` on **`AIME 2025` (`93.33%` vs. `93.33%`, `30%` sparse-active on `>8k` Long-CoT)**, leads on **`GPQA Diamond` (`85.86%` vs. `83.33%`, `+2.53%`, Physics `95.35%`)**, **`IFEval` (`89.46%` vs. `88.35%`, `+1.11%`)**, **`>8k` Multi-Image VQA (`88.33%` vs. `86.67%`, `+1.66%`, `100%` sparse-active at `14.7k` avg tokens)**, and **`OCRBench` (`85.00%` vs. `83.00%`, `+2.00%`)**, averaging **`+0.61%` above `Full Attention NVFP4`** across all 7 non-RULER suites (`+0.03%` across the 4 short-context suites, empirically proving 0% short-context quality tax).
- **Long-Context `RULER 16k → 128k` & `16,384` Budget-Cap Scaling (`100%` Active Sparse Routing)**: Ties `Full Attention NVFP4` identically on **`RULER 16k` (`97.69%` vs. `97.69%`, `+0.00%`)**. Across extreme horizons (`32k / 64k / 128k`), **`H-NSAR @ 8,192`** retains **`96%–100%`** on real-world semantic, multi-hop QA, and variable-tracking tasks (`qa_1`, `qa_2`, `vt`, `fwe`, `niah_single_1`) even at `128k` (`16×` Global KV compression; overall `88.85% / 68.46% / 51.38%`), while lifting the budget to the **`16,384` cap (`H-NSAR @ 16,384`)** boosts `RULER 64k` by **`+10.58%` (`79.04%`, `10/13` tasks `>= 90%`)** and `RULER 128k` by **`+22.08%` (`73.46%`, `100%` on `niah_single_1/2`, `vt`, `fwe`, `qa_1`, `qa_2`, `97.5%` on `niah_multiquery`, `90%` on `niah_multikey_1`)** vs. `Full Attention NVFP4`'s `99.23% / 96.15% / 95.23%` — with remaining deltas isolated to adversarial dense-KV UUID distractors (`niah_multikey_2/3`) and corpus-wide counting (`cwe`).
- **Both Live `vLLM` Cold Prefill (`2.23×–2.33×` Faster) & `FULL CUDAGraph` Sparse Decode (`+8.0%–12.3%` Faster) Beat `Full Attention NVFP4` Across `64k → 256k`**: On a single `32 GB` Blackwell GPU (`LANGUAGE_MODEL_ONLY=0`, `MAX_MODEL_LEN=266240`), our zero-copy Triton paged block-sparse Flash-Prefill + `O(chunk)` summary pipeline holds linear `O(N)` **`8,580–8,968 tok/s`** prefill all the way to `256k`, slashing `256k` cold TTFT from `67.69 s` (`Full Attention NVFP4`) down to **`29.06 s` (`H-NSAR @ 4,096`, `2.33×` faster)**, **`29.98 s` (`H-NSAR @ 8,192`, `2.26×` faster)**, and **`30.37 s` (`Quest-Calibrated @ 2,048`, `2.23×` faster)** — beating `Full Attention` at every horizon from `64k` onward. Simultaneously, our fused `<= 5`-kernel `Block64`-cached active-range radix top-k `FULL CUDAGraph` decode eliminates short-context tax (**`65.2–65.8 tok/s` at `2k`** vs `66.3 tok/s` `Full Attention`) and delivers **`+8.0%–12.3%` faster `256k c=1` decode** (**`63.1` / `60.8` / `60.7` vs `56.2 tok/s`**, `3.3×` faster than eager sparse) and **`+13.2%–17.0%` faster batched `96k c=4` decode** (**`248.9` / `242.2` / `240.6` vs `212.6 tok/s`**; all 3 configs beat `Full Attention` from `32k` batched onward).
- **`SM120` `NVFP4` Backend Audit & Official Model Card Audit**: Container profiling confirms all 156 `W4A4` MLPs already run native `SM120` `FP4` TensorCores (`FlashInferCutlass`) while `Marlin` (`W4A16` attention + `lm_head`) delivers `1.89×` faster `M=1` decode than `FlashInferCuteDslW4A16` (`5.26 ms` vs `9.51 ms`, `cos = 1.000000`). Meta's `NVFP4` model card copies `BF16` scores verbatim (`MMMU-Pro = 80.0%`) while disclosing `-1.3%` average `NVFP4` quantization loss; full 12-point `2k → 256k` decode/prefill tables and backend benchmarks are in [`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md).

### 2.2 Quality-vs-Sparsity Pareto Frontier (`16,384 → 8,192 → 4,096 → 2,048`)

![Quality vs Sparsity Pareto Frontier](assets/pareto_quality_vs_budget.png)

- **Near-Lossless `8,192` Default (`16×` BF16 / `56.9×` NVFP4 KV Compression @ `128k`)**: `H-NSAR` achieves Forward Softcapped KL **`0.0233`** (`BF16`) / **`0.0281`** (`NVFP4`) — **`-55.2%` lower KL** than `Quest-Free` (`0.0520`) — while retaining **`96.81%` (`BF16`) / `96.75%` (`NVFP4`)** next-token Top-1 agreement with the dense model (`vs 97.01%` Dense reference).
- **Aggressive `4,096` Budget (`32×` BF16 / `113.8×` NVFP4 KV Compression @ `128k`)**: `H-NSAR` maintains **`96.09%` (`BF16`) / `96.03%` (`NVFP4`)** Top-1 agreement, **`0.0487` NVFP4 KL**, and **`100%` `8-needle` + `100%` `3-hop` exact retrieval** (`BF16`; `87.5%` / `100%` `NVFP4`) while reading only `14.6 MiB` of Global KV per step at `128k` (vs `1,664 MiB` Dense BF16).
- **Extreme `2,048` / `top 1%–2%` Knee (`64×` BF16 / `227.6×` NVFP4 KV Compression @ `128k`)**: `Quest-Calibrated` (`832` static head weights, `NVFP4` KV) reaches **`0.0788` KL**, **`94.86%` Top-1 agreement**, and **`100%` `8-needle` & `100%` `3-hop` recall** at just `7.31 MiB` Global KV read per step.
- **Full Numerical Pareto Tables**: See Section 1 of [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) and [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md).

### 2.3 Long-Context Prefill Speedup & Single-32 GB-GPU `1M`-Token VRAM Scaling

![Long-Context Speed & 1M VRAM Scaling](assets/scaling_speed_and_vram.png)

- **`1.52×` Faster 52-Layer `256k` Prefill TTFT (`1.53×` in BF16)**: `H-NSAR @ 4,096` cuts end-to-end 52-layer `256k` Time-To-First-Token from **`70.1 s` to `46.0 s`** (`NVFP4` KV; `45.7 s` `BF16` KV) and `128k` TTFT from **`26.1 s` to `22.6 s` (`1.15×`)**.
- **Flat `O(1)` Tail `4k`-Chunk Latency (`2.13×` Faster at `256k`)**: While Dense FlashAttention-2 climbs quadratically across `64k → 128k → 256k` (`784 ms → 1,086 ms → 1,659 ms` per `4k` chunk), `H-NSAR @ 4,096` holds 52-layer tail-chunk latency flat at **`733 ms → 763 ms → 778 ms`**.
- **Live `1,048,576` (`1M`) Tokens in `19.97 GiB` on a Single 32 GB GPU**: Allocating all 13 Global `NVFP4` paged KV sessions at `1,048,576` tokens alongside the loaded 52-layer `30.5B` backbone consumes **`19.97 GiB` resident VRAM (`20.53 GiB` peak decode)** — leaving **`12.0 GiB` headroom** below a `32.0 GiB` single-GPU ceiling while compressing Global KV traffic by **`910×` (`4,096`) to `1,820×` (`2,048`)** (`2.43 ms` 13-layer `CUDAGraph` decode with `Quest-Calibrated @ 2,048`, `1.32×` faster than Dense `NVFP4`!).
- **Full Scaling & Latency Tables (`32k → 1M`)**: See Section 2 of [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md).

### 2.4 Phase-2B Ultra-Low-Budget RULER (`512 → 32k`), 13-Layer SVD Spectrum, & Official Model Card Benchmarks

![Phase-2B Ultra-Low-Budget RULER, 13-Layer LoRA SVD Spectrum, and Official Model Card Head-to-Head](assets/phase2_ruler_2k_32k_and_modelcard.png)

- **`Pure QK-Only LoRA (r=32)` Beats All Tested Variants on `128k` Extrapolation (`512 → 32,768` Budgets)**: Trained on `1.57M` tokens of `100%` native `BF16` self-replay (`16k–64k`, zero external data) with an ultra-low-budget curriculum (`8k → 1k`), **`phase2b_pure_qk_r32_ultralow`** leads every variant in 4-horizon `@ 8,192` average (**`89.91%`: `100% / 100% / 81.5% / 78.1%`**), leads at extreme `@ 1,024` (**`42.89%`** vs. `30.48%` baseline `H-NSAR`, lowest `32k` KL `0.0755`), and strictly dominates `128k` RULER across `2k → 32k` (**`55.4% / 61.9% / 78.1% / 88.9% / 100.0%`**, `+6.5 to +16.9 pp` over baselines).
- **Why Freezing `v_proj / o_proj` Outperforms Asymmetric `QK32+VO4` & Saturates Spectral Energy at `r=32`**: In matched-seed ablations, keeping `v_proj/o_proj` `100%` frozen forces all optimization into pure `Q/K` addressing (`+10.4 pp` over `Asym QK32+VO4` at `128k @ 8k`). 13-layer SVD analysis confirms stable rank saturates by `r=24–32` (`k_proj: 2.94 → 3.25 → 3.27`, `q_proj: 2.16 → 2.08 → 2.10`) with power-law decay (`p ≈ 0.69–0.74`) capturing `~87.2%` of full-rank `k_proj` spectral energy at `r=32`.
- **Direct Official `Muse Glimmer 1.5` Model Card Long-Context & Multimodal Head-to-Head (`1.8B ViT-G/14` Intact)**:
  - **`MLCR (AA)` (`94.4k` avg prompt tokens, Published `23.3%`)**: `Full Attention BF16` `78.57%` vs. Champion **`67.86%` (`86.4%` retention)** at **`@ 8,192` (`11.5×`)** with **zero additional drop down to `@ 4,096` (`23.0×`, `67.86%`)**.
  - **`ScreenSpot-Pro (Original)` (`4.3k` visual+text tokens, Published `72.6%`)**: Exact parity at **`@ 8,192` (`62.50%` vs. `Full 62.50%`)** and **`+2.08 pp` ABOVE Full Attention at `100%` sparse-active `@ 2,048` (`64.58%`)**.
  - **`MMMU Pro` (`30/30` subjects × `standard_10` + `vision`, Published `80.0%`)**: `Full Attention BF16` `61.66%` vs. Champion `58.34%` at `@ 8,192` (exact `60.0%` `vision` parity) and **`63.34%` (`+1.68 pp` ABOVE Full Attention, `vision 66.67%`)** at **`@ 2,048`**.
  - **`Chartography (Original)` (public split, no Python tool, Published `29.8%`)**: Exact parity (`0/2`) across `Full`, `@ 8,192`, and `@ 2,048`.
- **Complete 6-Variant Hyperparameter Matrix, SVD Tables, & Model Card Breakdowns**: See [`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md) and Section 5 of [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md).

### 2.5 Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE `4×4 → P=16` Indexer, `cmp=ON/OFF` & `NVFP4` Ablations, Official Model Card, & `BF16 → GGUF v3` Export

![Phase-3 Decoupled Pure-NoPE Indexer, cmp/NVFP4 Ablations, and Official Model Card Head-to-Head](assets/phase3_indexer_cmp_ablation_and_modelcard.png)

- **Near-Lossless `16k–128k` RULER (`100.0%` NIAH from `B=1,024` Onward) on a `100%` Frozen Backbone**: Trained strictly on `1.97M` tokens of native `BF16` self-replay (`16k–128k`, zero external tokens, zero LoRA), our 13-layer decoupled Pure-NoPE `4×4 → P=16` indexer (`Exact-Q Tile-Max` + `4`-token sub-block linear-mean keys) eliminates all four Phase-2B retrieval blind spots, jumping **`128k` RULER** over Landmark-1 by **`+69.2 pp` at `B=512`** (`78.5%` vs. `9.2%`), **`+61.1 pp` at `B=1,024`** (`96.9%` `cmp=OFF` / `94.6%` `cmp=ON` vs. `35.8%`), **`+43.1 pp` at `B=2,048`** (`98.5%` `NVFP4` / `96.9%` `BF16` vs. `55.4%`), and hitting **`100.0%` exact match across `4,096–32,768`** (`4`-horizon mean: **`87.3% @ 512`**, **`98.1% @ 1k`**, **`98.3% @ 2k`**, **`99.5% @ 4k`**, **`99.9% @ 8k`**, **`100.0% @ 16k–32k`**), while slashing strictly held-out `32k` 5-budget Full-KL **`1.9×–11.7×`** below Landmark-1 (`0.0019–0.0435` vs. `0.0220–0.0816`).
- **Same-Checkpoint `cmp=ON` vs. `cmp=OFF` & Unit-Scale `NVFP4` Summary Cache (`3.56×` Smaller HBM)**:
  - **`cmp=OFF` (Pure GGUF-Ready Indexer, `100%` Non-Anchor Budget to Exact `P=16` Pages)**: Leads ultra-low `B=1,024` 4-horizon RULER (`98.1%` vs. `97.5%`), achieves the best sparse **`MLCR (AA)` score (`75.00%` at `@ 2,048` = `46.1×` compression, `+7.14 pp` over Landmark-1, within 1 item of Full BF16)**, ties `cmp=ON` on `ScreenSpot-Pro` (`66.67% @ 2k`, `62.50% @ 1k`), runs `~7–8%` faster, and exports cleanly to GGUF v3.
  - **`cmp=ON` (Stage-2 Adaptive `Online-LSE` Coarse Summaries)**: Cuts `diffuse_long_doc_aggregation` KL by **`-5.6%` to `-27.5%`** on held-out `32k` sequences, stabilizes `128k` `cwe` at `4k–8k` (`100.0%`), and lifts **`MMMU Pro @ 1,024` (`95%` sparse active) by `+4.99 pp`** over `cmp=OFF` (**`68.33%`** vs. `63.34%`, `vision: 73.33%`).
  - **Unit-Scale `NVFP4` Summary Cache (`72 B/vec`) & `68.38 MiB` Bundled FP8-Pack**: Compresses 13-layer indexer cache **`3.56×`** (`208.0 MiB → 58.5 MiB` @ `128k`; `1.625 GiB → 0.457 GiB` @ `1M`) with `< 0.0006` KL delta and exact `0.00 pp` ties on RULER `2,048` (`98.3%`), `MLCR @ 4k` (`71.43%`), and `ScreenSpot-Pro @ 2k` (`66.67%`); the bundled `68.38 MiB` FP8-packed checkpoint + `NVFP4` cache scores **`98.46%` at `128k @ 2,048`** and **`99.23%` at `128k @ 8,192`**.
- **Direct Official `Muse Glimmer 1.5` Model Card (`1.8B ViT-G/14` Intact) & Live 30B `BF16 → GGUF v3` Verification**: Leaving the 30.5B backbone + 1.8B ViT-G/14 frozen guarantees **`0.00 pp` zero-drift identity on `MMMU Pro @ 8,192` (`61.66%` vs. `Full BF16 61.66%`)** while climbing to **`65.00% @ 2,048` (`+3.34 pp`)** and **`68.33% @ 1,024` (`+6.67 pp`, `vision 73.33%`)**, with **`ScreenSpot-Pro`** holding **`66.67% @ 2,048` (`+4.17 pp` vs. Full BF16 across `cmp=ON`, `cmp=OFF`, & `NVFP4`)** and **`62.50% @ 1,024` (exact parity)**. Live 30B `BF16` fusion verified **`0.0` `max_abs_logit_diff` (`100.0%` top-1 agreement)** plus verified `127.4 MiB` standalone `F16` GGUF v3 (`65/65` tensors) and `27.69 GiB` full 30B `Q8_0` + `F16` indexer GGUF v3 exports (`692` tensors). Full tables in [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) and Section 6 of [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md).

### 2.6 Zero-Shot Cross-Quantization Transfer (`BF16 → Native NVFP4 & GGUF Q4_K_M + Q4_0 Summary Cache`)

![Phase-3 Zero-Shot Cross-Quantization Transfer to Native NVFP4 and GGUF Q4](assets/phase3_nvfp4_and_q4_transfer.png)

- **`100%` Zero-Shot Transfer (`0` Retraining Steps) with the Identical `68.38 MiB` FP8-Packed Indexer on a Single `32.6 GiB` RTX 5090**: Both 4-bit backbones loaded the **100% identical `68.38 MiB` FP8-packed `BF16`-trained Phase-3 Indexer file** (`weights/hnsar_v3_nope_indexer_fp8.safetensors`, identical unpacked `FP32` compute) directly onto **official Meta Native `Muse-Glimmer-1.5-30B-NVFP4`** (`14.59 GiB`, `W4A4` MLP + `W4A16` Attn/LM-Head, `72 B/vec` `nvfp4` summaries) and **our own `llama.cpp`-spec `GGUF Q4_K_M`** (`15.74 GiB`, `340 Q4_K + 78 Q6_K`, FP32 norms, genuine **`72 B/vec` `GGML Q4_0`** summaries, quantized in-memory from the official Meta `BF16` checkpoint since Meta published only `BF16` and `NVFP4`); bounded `SWA-2048` KV eviction (`2,047` cached tokens, `77.96 MiB` total SWA KV at `128k`) keeps peak VRAM strictly **`<= 20.66 GiB`** (`19.57 GiB` `NVFP4`, `20.66 GiB` `GGUF Q4`).
- **Near-Lossless `16k–128k` RULER Parity Across Both 4-Bit Ecosystems (`Full Attention = 100.00%` on Both)**:
  - **Native `NVFP4 + Phase-3`**: **`cmp=ON`** reaches **`100.00%`** 4-horizon mean at `B=8,192` (`100%` at `16k/32k/64k/128k`), **`96.92%` at `B=2,048` (`99.23%` at `128k @ 2k`, `100.0%` NIAH)**, and **`91.54%` at `B=1,024`**; **`cmp=OFF`** matches `BF16 NVFP4` identically at **`93.65%` 4-horizon mean @ `1,024`** (`96.15%` at `64k @ 1k`) and reaches **`99.81%` @ `8,192`**.
  - **`GGUF Q4_K_M + Phase-3` (`GGML Q4_0` `72 B/vec` Summaries)**: Pure-GGUF **`cmp=OFF`** achieves **`99.62%` 4-horizon mean @ `8,192`**, **`95.58%` @ `2,048` (`96.15%` at `128k`, `100.0%` NIAH)**, and **`92.69%` @ `1,024`**; **`cmp=ON`** lifts 4-horizon `@ 2,048` to **`98.08%`** and ties `BF16` identically at **`128k @ 2,048` (`98.46%`, `100.0%` NIAH)**!
- **Quantization Floor vs. Sparse Routing KL (`32k`, `n=8`, 4 Families)**: Under smooth-activation `W4A16` **`GGUF Q4_K_M`**, dense quantization floor is `3.10×` lower than `W4A4` `NVFP4` (`0.0556` vs. `0.1725` vs. `BF16_Full`), intra-backbone sparse KL hugs `BF16` at **`0.0056` (`16k`, `98.4%` top-1) / `0.0088` (`8k`, `cmp=ON`) / `0.0538` (`1k`)** (`2.0×–5.2×` below `W4A4` `NVFP4`'s activation-step Lyapunov floor `0.0291–0.0896`), and even at **`32×` compression (`B=1,024`)**, `GGUF Q4 + Phase-3` (`0.1019` E2E KL) remains **`1.69×` closer to `BF16_Full` than dense `Full Attention NVFP4` (`0.1725`)**. Full tables in Section 6 of [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) and [`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json).

---

## 3. Quickstart: One-Click `vLLM` Docker Serving

### Prerequisites

- Linux host with Docker (`>= 24.0`), Docker Compose v2, and NVIDIA Container Toolkit (`--gpus all`).
- Single **32 GB+ NVIDIA GPU** (Blackwell `sm_120` recommended for native `W4A4` / `W4A16` `NVFP4` TensorCore execution).
- Local read-only **`Muse-Glimmer-1.5-30B-NVFP4`** checkpoint directory (~17.4 GB across 5 safetensor shards; mounted strictly `:ro` into `/models/Muse-Glimmer-1.5-30B-NVFP4`).

### Launch in One Command

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

Or use the convenience CLI wrapper:

```bash
# Build (if needed) and start the detached OpenAI server on port 8000:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 ./scripts/run_vllm_docker.sh up

# Stream startup & sparse Global NoPE telemetry logs:
./scripts/run_vllm_docker.sh logs

# Run automated /health, /v1/models, /v1/chat/completions, >2.5k-token needle, and Vision + Text multimodal checks:
./scripts/run_vllm_docker.sh verify

# Stop and remove the container cleanly:
./scripts/run_vllm_docker.sh down
```

Alternatively, copy [`.env.example`](.env.example) to `.env`, set `MODEL_PATH`, and run `docker compose up -d`.

---

## 4. Serving Presets & Configuration

Pass any preset inline to `docker compose up -d` or set variables in `.env` (full 19-variable specification table in [`reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference`](reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference)):

- **Preset A — Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE Indexer + `NVFP4` Summary Cache (Recommended Highest-Accuracy `16k–128k` & Zero-Drift Multimodal)**:
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_v3 \
  MUSE_SPARSE_BUDGET=4096 \
  MUSE_SPARSE_ENABLE_CMP=1 \
  MUSE_SPARSE_SUMMARY_KV_MODE=nvfp4 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
  *(Set `MUSE_SPARSE_ENABLE_CMP=0` for the pure GGUF-ready `100%`-`slc` indexer mode — `75.0%` `MLCR @ 2,048` & `98.1%` 4-horizon RULER `@ 1,024`.)*
- **Preset B — Compact Near-Lossless General & Multi-File Reasoning (`8,192` Default)**:
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=65536 \
  docker compose up -d
  ```
- **Preset C — Phase-2B Landmark-1 Joint Pure `QK-Only` LoRA (`r=32`) + `H-NSAR` (`26.03 MiB` Total)**:
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_lora \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **Preset D — Extreme Bandwidth Knee (`2,048` or `top_1pct`, Router-Free `Quest-Calibrated`)**:
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=quest_calibrated \
  MUSE_SPARSE_BUDGET=2048 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **Preset E — Unmodified Dense `vLLM` Baseline (A/B Comparison Toggle)**:
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_ENABLE=0 \
  docker compose up -d
  ```

Key controls: `MUSE_SPARSE_MODE` (`hnsar`, `hnsar_v3`, `hnsar_lora`, `quest_calibrated`, `quest_free`), `MUSE_SPARSE_BUDGET` (`16384`, `8192`, `4096`, `2048`, `1024`, `512`, `top_2pct`, `top_1pct`), `MUSE_SPARSE_ENABLE_CMP` (`1` or `0` for `hnsar_v3`), `MUSE_SPARSE_SUMMARY_KV_MODE` (`nvfp4`, `fp8_e4m3`, `bfloat16`), `MUSE_SPARSE_ENABLE` (`1` or `0`), `MUSE_SPARSE_LORA_PATH` (auto-bundled for `hnsar_lora`), `LANGUAGE_MODEL_ONLY` (`0` default for full Vision + Text multimodal serving; `1` for optional text-only), `LIMIT_MM_PER_PROMPT` (default `{"image":8,"video":0}`), `MAX_MODEL_LEN` (default `65536`), `GPU_MEMORY_UTILIZATION` (default `0.88`), and `PORT` (default `8000`). See [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) for the complete environment variable specification.

---

## 5. Querying the OpenAI-Compatible API

### `curl`

```bash
curl -fsS http://localhost:8000/health
curl -s http://localhost:8000/v1/models | python3 -m json.tool

curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b-sparse",
    "messages": [
      {"role": "user", "content": "Explain why hybrid SWA + NoPE architectures benefit from per-KV-head sparse page routing."}
    ],
    "temperature": 0.2,
    "max_tokens": 256
  }' | python3 -m json.tool
```

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-sparse",
    messages=[
        {"role": "system", "content": "You are a concise systems engineering assistant."},
        {"role": "user", "content": "Summarize how Online-LSE partition merging avoids double-counting selected tokens."},
    ],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### Automated API, Long-Context Needle, & Multimodal Vision Verification

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

---

## 6. Standalone Python Usage & Research Reproduction

### Load Bundled `H-NSAR` Routers in PyTorch

```python
from muse_sparse.attention import DEFAULT_BUNDLED_HNSAR_SAFETENSORS
from muse_sparse.replay import load_hnsar_router_checkpoint

cores, metadata = load_hnsar_router_checkpoint(
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    config_overrides={"budget_cap": 8192},
    device="cuda",
)
print(metadata["num_parameters"], metadata["fusion_mode"])  # 6287840 online_lse
```

### One-Click Full `BF16` Fusion & `GGUF v3` / `llama-quantize` Export

```bash
# 1. Create a clean BF16 HF directory with companion `model-sparse-indexer.safetensors` (base model stays 100% read-only):
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/hnsar_v3_nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16

# 2. Export standalone F16 GGUF v3 indexer (127.4 MiB) or full merged 30B GGUF v3 (27.69 GiB Q8_0 + F16 indexer):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16 \
  --out-type q8_0 --indexer-type f16 --top-k 4096 \
  --output-gguf ./exports/muse_glimmer_1_5_30b_hnsar_v3_q8_0.gguf

# 3. Quantize BF16 GGUF via llama.cpp while pinning all 65 indexer tensors to F16:
llama-quantize --leave-output-tensor --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_bf16.gguf \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_Q4_K_M.gguf Q4_K_M
```

### Run Unit, Docker-Asset, & Public-Hygiene Tests (`< 30 s`, `<= 2.0 GiB` VRAM, Strictly Read-Only)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

### Regenerate Visual README Charts & Reproduce Full Self-Replay Benchmarks

```bash
# Regenerate assets/*.png directly from results/t10_final_pareto_metrics.json:
python3 scripts/generate_readme_charts.py

# Full self-replay alignment (trajectory generation, router warmup, coarse-summary merge, & end-to-end logit distillation) and Pareto evaluation suite:
export MUSE_NVFP4_MODEL_PATH="/models/Muse-Glimmer-1.5-30B-NVFP4"
export MUSE_BF16_MODEL_PATH="/models/Muse-Glimmer-1.5-30B"
export MUSE_SPARSE_CACHE_DIR="./shared_cache"

PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite --verify-readonly-only
PYTHONPATH=src python3 -m muse_sparse.replay.generate_trajectories
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage12_hnsar
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage3_e2e_gkd
PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite
```

---

## 7. Repository Structure

```text
├── Dockerfile                             # Layered on vllm/vllm-openai:nightly with muse_sparse plugin
├── docker-compose.yml                     # One-click GPU OpenAI API deployment (read-only :ro model mount)
├── .env.example                           # Environment variable template for Docker Compose
├── assets/                                # High-DPI architecture, head-to-head + streaming speed, Pareto, & 1M charts
├── scripts/
│   ├── export_merged_bf16_and_gguf.py     # One-click BF16 LoRA/Indexer fusion & llama.cpp GGUF v3 exporter/verifier
│   ├── generate_readme_charts.py          # Reproducible chart generator reading results/*.json
│   ├── plot_phase3_indexer_and_cmp_ablation.py # Phase-3 RULER/cmp/NVFP4/ModelCard 4-panel figure renderer
│   ├── run_head_to_head_benchmarks.py     # Resumable 11-suite accuracy (RULER 16k-128k) + 2k-256k speed harness
│   ├── run_vllm_docker.sh                 # Helper CLI (up / build / down / logs / status / verify)
│   └── verify_openai_api.py               # Zero-dependency /health, /v1/models, chat, needle, & multimodal verifier
├── weights/
│   ├── hnsar_v3_nope_indexer_fp8.safetensors                # Phase-3 Champion 68.38 MiB FP8-packed Pure-NoPE Indexer + cmp (67.76M params)
│   ├── phase3_nope_indexer_manifest.json                    # Phase-3 SHA-256 & self-replay curriculum manifest
│   ├── hnsar_stage3_routers_bf16.safetensors                # Bundled 12.01 MiB BF16 H-NSAR routers (6.29M params)
│   ├── hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors   # Phase-2B Landmark-1 BF16 H-NSAR routers (6.29M params)
│   ├── global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors # Phase-2B Pure QK-Only LoRA r=32 (7.35M params)
│   ├── phase2b_joint_manifest.json                          # Phase-2B SHA-256 & hyperparameter manifest
│   └── router_manifest.json                                 # Phase-1 router checksum & hyperparameter manifest
├── configs/
│   ├── calibrated_qhead_weights.json      # 832 self-replay-calibrated Quest-Calibrated Q-head weights & offsets
│   └── selected_architecture_spec.json    # Complete H-NSAR & Quest-Calibrated architectural specification
├── src/muse_sparse/                       # vLLM V1 paged plugin, multimodal vision dequant, H-NSAR v3/v1 & Quest kernels
├── results/                               # Phase-3, Phase-2B, head-to-head, Pareto, & scaling benchmark JSONs
├── reports/
│   ├── phase3_decoupled_nope_indexer_and_cmp_ablation_report.md # Phase-3 Pure-NoPE Indexer, cmp/NVFP4 ablations, Model Card, & GGUF report
│   ├── phase2_ruler_tuning_and_modelcard_report.md # Phase-2B 512-32k RULER, 6-variant matrix, SVD, & Model Card report
│   ├── head_to_head_benchmarks.md         # Live multimodal 11-suite head-to-head & 2k-256k FULL CUDAGraph report
│   ├── benchmarks_and_configuration.md    # Complete numerical Pareto/scaling/Phase-2B/Phase-3 tables & env var specs
│   └── final_sparse_attention_report.md   # Full research survey, ablations, & technical report
└── tests/                                 # Read-only unit, parity, Docker-asset, & zero-leak hygiene tests
```

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`; see [`https://github.com/LUOXIAO92/mitnc`](https://github.com/LUOXIAO92/mitnc)). Base `Muse-Glimmer-1.5-30B` weights remain subject to their upstream model license.
