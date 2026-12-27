# Benchmarks & Serving Configuration Reference

This document provides the full numerical tables behind the visual charts in [`../README.md`](../README.md), along with the complete environment-variable reference for one-click `vLLM` Docker serving.

- **Raw Machine-Readable Metrics**: [`../results/t10_final_pareto_metrics.json`](../results/t10_final_pareto_metrics.json), [`../results/head_to_head_benchmarks.json`](../results/head_to_head_benchmarks.json), [`../results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`](../results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json), [`../results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`](../results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json), & [`../results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](../results/phase3_nvfp4_and_q4_transfer_benchmarks.json)
- **Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE Indexer, `cmp=ON/OFF` & `NVFP4` Ablations, Official Model Card, `BF16 → GGUF v3` Export, & Zero-Shot `NVFP4` / `GGUF Q4` Transfer Report**: [`./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md)
- **Phase-2B Ultra-Low-Budget RULER (`512–32k`), 6-Variant Hyperparameter Matrix, SVD Analysis, & Official Model Card Report**: [`./phase2_ruler_tuning_and_modelcard_report.md`](./phase2_ruler_tuning_and_modelcard_report.md)
- **Live Multimodal Head-to-Head & `2k–256k` `FULL CUDAGraph` Speed Report**: [`./head_to_head_benchmarks.md`](./head_to_head_benchmarks.md)
- **Full Research & Ablation Report**: [`./final_sparse_attention_report.md`](./final_sparse_attention_report.md)
- **Reproducible Chart Generators**: [`../scripts/generate_readme_charts.py`](../scripts/generate_readme_charts.py), [`../scripts/plot_phase2b_ruler_and_modelcard.py`](../scripts/plot_phase2b_ruler_and_modelcard.py), [`../scripts/plot_phase3_indexer_and_cmp_ablation.py`](../scripts/plot_phase3_indexer_and_cmp_ablation.py), & [`../scripts/plot_phase3_nvfp4_and_q4_transfer.py`](../scripts/plot_phase3_nvfp4_and_q4_transfer.py)

---

## 1. Quality-vs-Sparsity Pareto Frontier (`16k → 8k → 4k → 2k` & `top 1%–2%`, `BF16` & `NVFP4` Global KV)

All quality metrics are evaluated on the 12-case held-out self-replay benchmark (`16k..128k` across Math CoT, Multi-File Code, Diffuse Synthesis, and Multi-Needle / Multi-Hop QA; `0` sequence overlap with the `2.29M`-token self-replay alignment set; softcapped logit forward KL computed with `final_logit_softcapping = 20.0`).

| Active Global Budget | Method | `BF16 KV` Forward Softcap KL ↓ | `NVFP4 KV` Forward Softcap KL ↓ | `BF16` / `NVFP4` Top-1 Agree ↑ | `BF16` / `NVFP4` Mean NLL Drift ↓ | `BF16` `8-Needle` / `3-Hop` ↑ | `NVFP4` `8-Needle` / `3-Hop` ↑ | Global KV Read @ `128k` (`BF16` / `NVFP4` vs Dense BF16) |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`Full` (`100%`)** | **Dense Reference** | **`0.011705`** | **`0.015818`** | **`97.01%` / `96.68%`** | `-0.00405` / `+0.00030` | **`100.0%` / `100.0%`** | `81.25%` / **`100.0%`** | `1,664.0 MiB` (`1.0×`) / `468.0 MiB` (`3.56×`) |
| **`16,384` (`12.5%`)** | `Quest-Free` (`quest_free`) | `0.037911` | — | `95.51%` / — | `+0.02227` / — | `50.0%` / `100.0%` | — | `208.0 MiB` (`8.0×`) / — |
| **`16,384` (`12.5%`)** | `Quest-Calibrated` (`quest_calibrated`, `832` weights) | `0.037684` | **`0.018707`** | `95.25%` / **`96.48%`** | `+0.02408` / **`+0.00386`** | `50.0%` / `100.0%` | `81.25%` / **`100.0%`** | `208.0 MiB` (`8.0×`) / **`58.5 MiB` (`28.44×`)** |
| **`16,384` (`12.5%`)** | **`H-NSAR` (`hnsar`, `B=64` block routing)** | **`0.021975`** | `0.023461` | **`96.35%`** / `96.16%` | **`+0.00475`** / `+0.00762` | **`100.0%` / `100.0%`** | `81.25%` / **`100.0%`** | `208.0 MiB` (`8.0×`) / **`58.5 MiB` (`28.44×`)** |
| **`8,192` (`6.25%`)** | `Quest-Free` (`quest_free`) | `0.052040` | — | `94.60%` / — | `+0.03584` / — | `43.75%` / `100.0%` | — | `104.0 MiB` (`16.0×`) / — |
| **`8,192` (`6.25%`)** | `Quest-Calibrated` (`quest_calibrated`, `832` weights) | `0.055825` | **`0.027579`** | `94.40%` / **`96.88%`** | `+0.03779` / **`+0.00957`** | `43.75%` / `100.0%` | `81.25%` / **`100.0%`** | `104.0 MiB` (`16.0×`) / **`29.25 MiB` (`56.89×`)** |
| **`8,192` (`6.25%`)** | **`H-NSAR` (`hnsar`, `P=16` sub-page routing)** | **`0.023301`** | `0.028083` | **`96.81%`** / `96.75%` | **`+0.00724`** / `+0.01195` | `81.25%` / **`100.0%`** | `81.25%` / **`100.0%`** | `104.0 MiB` (`16.0×`) / **`29.25 MiB` (`56.89×`)** |
| **`4,096` (`3.13%`)** | `Quest-Free` (`quest_free`) | `0.061634` | — | `94.27%` / — | `+0.04900` / — | **`100.0%` / `100.0%`** | — | `52.0 MiB` (`32.0×`) / — |
| **`4,096` (`3.13%`)** | `Quest-Calibrated` (`quest_calibrated`, `832` weights) | `0.066028` | **`0.047829`** | `94.60%` / `95.77%` | `+0.05602` / **`+0.02768`** | **`100.0%` / `100.0%`** | `81.25%` / **`100.0%`** | `52.0 MiB` (`32.0×`) / **`14.62 MiB` (`113.78×`)** |
| **`4,096` (`3.13%`)** | **`H-NSAR` (`hnsar`, `P=16` sub-page routing)** | **`0.052981`** | `0.048664` | **`96.09%` / `96.03%`** | **`+0.03976`** / `+0.03352` | **`100.0%` / `100.0%`** | **`87.50%` / `100.0%`** | `52.0 MiB` (`32.0×`) / **`14.62 MiB` (`113.78×`)** |
| **`2,048` (`1.56%`)** | `Quest-Free` (`quest_free`) | `0.089933` | — | `94.21%` / — | `+0.07473` / — | `81.25%` / `100.0%` | — | `26.0 MiB` (`64.0×`) / — |
| **`2,048` (`1.56%`)** | **`Quest-Calibrated` (`quest_calibrated`, `832` weights)** | **`0.085757`** | **`0.078750`** | **`94.79%` / `94.86%`** | **`+0.06795` / `+0.06030`** | `81.25%` / **`100.0%`** | **`100.0%` / `100.0%`** | `26.0 MiB` (`64.0×`) / **`7.31 MiB` (`227.56×`)** |
| **`2,048` (`1.56%`)** | `H-NSAR` (`hnsar`, `P=16` sub-page routing) | `0.092995` | `0.099783` | `93.69%` / `93.36%` | `+0.08111` / `+0.08622` | `81.25%` / **`100.0%`** | `81.25%` / **`100.0%`** | `26.0 MiB` (`64.0×`) / **`7.31 MiB` (`227.56×`)** |
| **`top 2%` (`min=2k`)** | `quest_calibrated` / `hnsar` | **`0.085516`** / `0.092166` | **`0.081628`** / `0.097072` | **`94.79%`** / `93.69%` (`NVFP4:` **`94.86%`** / `93.49%`) | **`+0.06784`** / `+0.08041` (`NVFP4:` **`+0.06419`** / `+0.08384`) | `81.25%` / **`100.0%`** | **`100.0%`** (`quest_calibrated`) / `81.25%` (`hnsar`) | `33.1–33.3 MiB` (`50.3×`) / **`9.31–9.37 MiB` (`178×`)** |
| **`top 1%` (`min=2k`)** | `quest_calibrated` / `hnsar` | **`0.085757`** / `0.092995` | **`0.078750`** / `0.099783` | **`94.79%`** / `93.69%` (`NVFP4:` **`94.86%`** / `93.36%`) | **`+0.06795`** / `+0.08111` (`NVFP4:` **`+0.06030`** / `+0.08622`) | `81.25%` / **`100.0%`** | **`100.0%`** (`quest_calibrated`) / `81.25%` (`hnsar`) | `26.0 MiB` (`64.0×`) / **`7.31 MiB` (`227.56×`)** |

---

## 2. Long-Context Wall-Clock Latency & Single-32 GB-GPU VRAM Scaling (`32k → 64k → 128k → 256k → 1M`)

Measured on a single `32 GB` Blackwell GPU (`sm_120`, `14.59 GiB` frozen `Muse-Glimmer-1.5-30B-NVFP4` backbone + `78.0 MiB` fixed 39-layer SWA-2048 BF16 cache + 13-layer Global paged KV cache, `4,096`-token prefill chunks).

| Context Length | Configuration | 52-Layer Prefill TTFT | Tail `4k`-Chunk Latency | 13-Global-Layer `CUDAGraph` Decode | Resident VRAM (`30.5B` + KV) | Peak Allocated VRAM | Global KV Read Compression (vs Dense BF16) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`32k` (`32,768`)** | Dense (`BF16 KV` / `NVFP4 KV`) | `5.23 s` / `4.90 s` | `648.5 ms` / `661.5 ms` | `0.27 ms` / `0.30 ms` | `15.47 GiB` / `15.67 GiB` | `16.13 GiB` / `16.33 GiB` | `1.0×` / `3.56×` |
| **`32k` (`32,768`)** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | `5.24 s` | `688.9 ms` | `3.84 ms` (`1.60 ms` `Quest-Calibrated`) | **`16.95 GiB`** | `17.80 GiB` | **`28.44×`** (`56.89×` @ `2k`) |
| **`64k` (`65,536`)** | Dense (`BF16 KV` / `NVFP4 KV`) | `11.02 s` / `10.82 s` | `784.1 ms` / `803.6 ms` | `0.32 ms` / `0.38 ms` | `15.87 GiB` / `15.82 GiB` | `16.53 GiB` / `16.48 GiB` | `1.0×` / `3.56×` |
| **`64k` (`65,536`)** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | **`11.01 s` (`10.98 s` BF16)** | **`733.3 ms` (`1.07×`)** | `4.10 ms` (`1.63 ms` `Quest-Calibrated`) | **`17.11 GiB`** | `18.35 GiB` | **`56.89×`** (`113.78×` @ `2k`) |
| **`128k` (`131,072`)** | Dense (`BF16 KV` / `NVFP4 KV`) | `26.09 s` / `26.11 s` | `1,085.7 ms` / `1,088.3 ms` | `1.22 ms` / `0.56 ms` | `16.68 GiB` / `16.09 GiB` | `17.35 GiB` / `16.75 GiB` | `1.0×` / `3.56×` |
| **`128k` (`131,072`)** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | **`22.60 s` (`1.15×`; `22.47 s` BF16)** | **`763.1 ms` (`1.42×`)** | `4.68 ms` (`1.68 ms` `Quest-Calibrated`) | **`17.40 GiB`** | `18.77 GiB` | **`113.78×`** (`227.56×` @ `2k`) |
| **`256k` (`262,144`)** | Dense (`BF16 KV` / `NVFP4 KV`) | `70.08 s` / `70.66 s` | `1,659.3 ms` / `1,678.6 ms` | `2.26 ms` / `0.93 ms` | `18.31 GiB` / `16.65 GiB` | `18.97 GiB` / `17.46 GiB` | `1.0×` / `3.56×` |
| **`256k` (`262,144`)** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | **`46.00 s` (`1.52×`; `45.67 s = 1.53×` BF16)** | **`778.1 ms` (`2.13×`; `763.2 ms = 2.17×` BF16)** | `5.73 ms` (`1.74 ms` `Quest-Calibrated`) | **`17.99 GiB` (`-2.34 GiB` vs BF16)** | `19.63 GiB` | **`227.56×`** (`455.11×` @ `2k`) |
| **`512k` (`524,288`)** | **`Quest-Calibrated @ 2k` / `H-NSAR @ 4k` (`NVFP4 KV`)** | — | — | **`1.76 ms` (`2.50×` > Dense BF16)** / `7.29 ms` | **`17.19 GiB`** *(projected 52L + 13L KV)* | — | **`910.22×` / `455.11×`** |
| **`1M` (`1,048,576`)** | **Dense `BF16 KV` (Projected)** | *(Workspace OOM on 32 GB)* | *(Workspace OOM on 32 GB)* | *(OOM w/ 30.5B weights)* | `~28.1 GiB` *(weights + KV alone)* | `> 32.0 GiB (OOM)` | `1.0×` |
| **`1M` (`1,048,576`)** | **`Quest-Calibrated @ 2k` / `H-NSAR @ 4k` (`NVFP4 KV`)** | — | — | **`2.43 ms` (`1.32×` > Dense NVFP4)** / `11.14 ms` | **`19.97 GiB`** *(live 52L + 13L 1M proof)* | **`20.53 GiB`** *(fits 32 GB GPU)* | **`1,820.44×` / `910.22×`** |

---

## 3. Complete `vLLM` Docker Serving Environment Variable Reference

All 19 environment variables supported by [`../docker-compose.yml`](../docker-compose.yml), [`../.env.example`](../.env.example), and [`../docker/entrypoint.sh`](../docker/entrypoint.sh):

| Variable | Default | Supported Values & Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required on host)* | Host path to read-only `Muse-Glimmer-1.5-30B-NVFP4` directory (mounted `:ro` into `/models/Muse-Glimmer-1.5-30B-NVFP4`) |
| `MUSE_SPARSE_ENABLE` | `1` | `1` activates the 13-layer Global NoPE sparse plugin; `0` runs unmodified dense `vLLM` |
| `MUSE_SPARSE_MODE` | `hnsar` | `hnsar` (`H-NSAR` `6.29M`-param learned sparse router + coarse-summary merge), `hnsar_v3` (**Phase-3 Champion**: Decoupled Pure-NoPE `4×4 → P=16` Page Indexer, `68.38 MiB` FP8-packed, `100%` frozen backbone + zero LoRA, auto-bundled in `weights/hnsar_v3_nope_indexer_fp8.safetensors`), `hnsar_lora` (Phase-2B `13.64M`-param Pure `QK-Only` LoRA `r=32` + `H-NSAR` routers), `quest_calibrated` (`832` static head weights, router-free), `quest_free` (zero-parameter training-free baseline) |
| `MUSE_SPARSE_BUDGET` | `8192` | `16384`, `8192`, `4096`, `2048`, `1024`, `512` (or any integer `>= 16`), `top_2pct`, `top_1pct` (`min = 2048`, `cap = 16384`) |
| `MUSE_SPARSE_ENABLE_CMP` | *(auto)* | (`hnsar_v3` only) `1` enables Stage-2 adaptive `Online-LSE` coarse summaries (default from bundled metadata; best for diffuse long-doc synthesis & extreme multimodal); `0` gives `100%` of non-anchor budget to exact `P=16` pages (pure GGUF-ready indexer; fastest & `75.0%` `MLCR @ 2k`) |
| `MUSE_SPARSE_SUMMARY_KV_MODE` | *(auto)* | (`hnsar_v3` only) `nvfp4` (auto-default for bundled `hnsar_v3`: unit-scale `72 B/vec`, `3.56×` smaller summary HBM), `q4_0` (`GGML_TYPE_Q4_0` block-32, identical `72 B/vec` / `3.56×` smaller for GGUF deployment), `fp8_e4m3` (`132 B/vec`, `1.94×`), `bfloat16` (`256 B/vec`) |
| `MUSE_SPARSE_Q_TILE_SIZE` | `16` | (`hnsar_v3` only) Query tile size for exact single-token `q_t` tile-max prefill coalescing |
| `MUSE_SPARSE_WEIGHTS_PATH` | *(auto)* | Optional override for `H-NSAR` router `.safetensors` (auto-selects bundled Phase-1 `weights/hnsar_stage3_routers_bf16.safetensors` for `hnsar` or Phase-2B `weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors` for `hnsar_lora`) |
| `MUSE_SPARSE_V3_WEIGHTS_PATH` | *(auto)* | Optional override for `hnsar_v3` Phase-3 indexer `.safetensors` (auto-selects bundled `weights/hnsar_v3_nope_indexer_fp8.safetensors`) |
| `MUSE_SPARSE_LORA_PATH` | *(auto)* | Optional override for Global-NoPE LoRA `.safetensors` (alias `MUSE_GLOBAL_NOPE_LORA_PATH`; auto-selects bundled `weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors` when `MUSE_SPARSE_MODE=hnsar_lora`, or `none` for `hnsar` / `hnsar_v3`) |
| `MUSE_SPARSE_LOG_EVERY` | `64` | Interval (in sparse Layer-51 steps) for `[muse_sparse]` active KV ratio telemetry logs |
| `SERVED_MODEL_NAME` | `muse-glimmer-1.5-30b-sparse` | OpenAI model ID exposed on `/v1/models`, `/v1/chat/completions`, and `/v1/completions` |
| `MAX_MODEL_LEN` | `65536` | Maximum context length allocated by `vLLM` (`65536`–`131072` fits comfortably on 1× 32 GB GPU) |
| `GPU_MEMORY_UTILIZATION` | `0.88` | Fraction of GPU VRAM allocated by `vLLM` (reserves ~3.5 GB headroom for sparse page summaries & workspace) |
| `MAX_NUM_SEQS` | `16` | Maximum concurrent sequences per batch |
| `BLOCK_SIZE` | `16` | Paged KV block size (`16` tokens, matching `P=16` sub-page routing in `H-NSAR` and `Quest`) |
| `LANGUAGE_MODEL_ONLY` | `0` | `0` enables full Vision + Text multimodal serving by default (streaming `MXFP8` + `W4A16_NVFP4` vision tower dequantization to `BF16`); set `1` for optional text-only serving |
| `LIMIT_MM_PER_PROMPT` | `{"image":8,"video":0}` | Per-prompt multimodal item limits when `LANGUAGE_MODEL_ONLY=0` (prevents 65k-token dummy video profiling on 32 GB GPUs; override to enable video) |
| `PORT` | `8000` | HTTP listen port on host and container |
| `VLLM_API_KEY` | *(empty)* | Optional Bearer token authentication key for OpenAI endpoints |
| `VLLM_EXTRA_ARGS` | *(empty)* | Additional CLI flags forwarded directly to `vllm serve` |

---

## 4. Live Multimodal `vLLM` Head-to-Head Accuracy & `2k–256k` `FULL CUDAGraph` Streaming Speed Snapshot

Full per-subtask tables (13-task `RULER`, `IFEval` strict/loose, `AIME 2025` & `GPQA Diamond` trace stratification, `>8k` Multi-Image VQA, `SM120` `NVFP4` vs. `Marlin W4A16` backend audit, and complete 12-point `2k → 256k` single-stream + batched tables across all 4 configurations) are published in [`./head_to_head_benchmarks.md`](./head_to_head_benchmarks.md) and [`../results/head_to_head_benchmarks.json`](../results/head_to_head_benchmarks.json).

### 4.1 11-Suite Accuracy Summary (`H-NSAR @ 8,192` & `16,384` vs. `Full Attention NVFP4`, `LANGUAGE_MODEL_ONLY=0`)

| Suite | `N` | `H-NSAR @ 8,192` | `H-NSAR @ 16,384` | `Full Attention NVFP4` | Delta (`8k − Full`) | Sparse-Active (`>8k`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`AIME 2025`** (`xhigh` CoT) | `30` | **`93.33%`** | — | **`93.33%`** | **`+0.00%`** | `30.0%` |
| **`GPQA Diamond`** (`high` CoT) | `198` | **`85.86%`** | — | `83.33%` | **`+2.53%`** | `17.2%` |
| **`IFEval`** *(Prompt-Strict / Loose)* | `541` | **`89.46%`** (`90.94%`) | — | `88.35%` (`89.83%`) | **`+1.11%`** | `0.0%` |
| **`RULER 16k`** *(13 tasks)* | `130` | **`97.69%`** | — | **`97.69%`** | **`+0.00%`** | **`100.0%`** |
| **`RULER 32k`** *(13 tasks)* | `130` | `88.85%` | `87.69%` | **`99.23%`** | `-10.38%` | **`100.0%`** |
| **`RULER 64k`** *(13 tasks)* | `130` | `68.46%` | **`79.04%`** (`+10.58%`) | **`96.15%`** | `-27.69%` (`-17.11%` @ `16k`) | **`100.0%`** |
| **`RULER 128k`** *(13 tasks)* | `130` | `51.38%` | **`73.46%`** (`+22.08%`) | **`95.23%`** | `-43.85%` (`-21.77%` @ `16k`) | **`100.0%`** |
| **`>8k Multi-Image VQA`** | `60` | **`88.33%`** | — | `86.67%` | **`+1.66%`** | **`100.0%`** |
| **`OCRBench`** *(10 types)* | `100` | **`85.00%`** | — | `83.00%` | **`+2.00%`** | `0.0%` |
| **`MMMU`** *(val, 30 subjects)* | `150` | `81.33%` | — | **`83.33%`** | `-2.00%` | `0.0%` |
| **`MathVista`** *(5 tasks)* | `100` | `78.00%` | — | **`79.00%`** | `-1.00%` | `0.0%` |

### 4.2 Live Multimodal `vLLM` Zero-Copy Prefill & `FULL CUDAGraph` Decode Speed (`2k → 256k`, 4 Configs, 1× 32 GB GPU)

All 4 configurations verified `Capturing CUDA graphs (FULL): 100%` across all 52 layers (`LANGUAGE_MODEL_ONLY=0`, `MAX_MODEL_LEN=266240`, `GPU_MEMORY_UTILIZATION=0.92`, zero-copy Triton paged block-sparse Flash-Prefill + fused 5-kernel `Block64`-cached decode).

| Context Horizon | `Full Attention NVFP4` (`c=1` Dec / TTFT) | `H-NSAR @ 8,192` (`c=1` Dec / TTFT) | `H-NSAR @ 4,096` (`c=1` Dec / TTFT) | `Quest-Calibrated @ 2,048` (`c=1` Dec / TTFT) | Batched Decode Highlight (`Agg tok/s`) |
| :---: | ---: | ---: | ---: | ---: | :--- |
| **`2k`** (`2,129` tok) | `66.31 tok/s` / `0.20 s` | `65.77 tok/s` / **`0.19 s`** | `65.65 tok/s` / **`0.19 s`** | `65.16 tok/s` / `0.65 s` | `c=8`: Full `444.1` · H-NSAR 4k `434.6` · Quest `434.6` |
| **`16k`** (`16,290` tok) | `65.79 tok/s` / `1.65 s` | `62.64 tok/s` / `1.78 s` | `63.25 tok/s` / `1.80 s` | `65.05 tok/s` / **`1.65 s`** | `c=8`: **Quest `434.3` (`+4.0%`)** · **H-NSAR 4k `420.9`** > Full `417.7` |
| **`32k`** (`32,559` tok) | `65.14 tok/s` / `3.63 s` | `62.58 tok/s` / `3.74 s` | `63.35 tok/s` / `3.66 s` | `65.06 tok/s` / **`3.42 s`** | `c=8`: **All 3 beat Full** (`429.3` / `418.9` / `411.2` vs `397.4`) |
| **`64k`** (`65,140` tok) | `63.46 tok/s` / `8.64 s` | `62.35 tok/s` / **`7.68 s`** | `62.95 tok/s` / **`7.43 s`** | **`64.58 tok/s`** / **`7.21 s`** | `c=4`: **All 3 beat Full** (`250.5` / `247.0` / `245.1` vs `227.0`, **`+10.4%`**) |
| **`96k`** (`97,727` tok) | `62.45 tok/s` / `15.10 s` | `62.04 tok/s` / **`11.67 s`** | **`62.77 tok/s`** / **`12.13 s`** | **`64.57 tok/s`** / **`10.60 s`** | `c=4`: **All 3 beat Full** (`248.9` / `242.2` / `240.6` vs `212.6`, **`+17.0%`**) |
| **`128k`** (`130,309` tok) | `60.70 tok/s` / `22.75 s` | **`61.81 tok/s`** / **`15.29 s`** | **`62.43 tok/s`** / **`14.39 s`** | **`64.27 tok/s`** / **`14.40 s`** | `c=2`: **All 3 beat Full** (`124.9` / `123.0` / `122.0` vs `113.0`, **`+10.5%`**) |
| **`192k`** (`195,418` tok) | `58.67 tok/s` / `42.69 s` | **`60.49 tok/s`** / **`23.68 s`** | **`61.44 tok/s`** / **`22.05 s`** | **`63.66 tok/s`** / **`22.30 s`** | All 3 beat Full on **both** decode (`+3.1%–8.5%`) & TTFT (`1.80×–1.94×`) |
| **`256k`** (`260,586` tok) | `56.20 tok/s` / `67.69 s` | **`60.71 tok/s` (`+8.0%`)** / **`29.98 s` (`2.26×`)** | **`60.76 tok/s` (`+8.1%`)** / **`29.06 s` (`2.33×`)** | **`63.10 tok/s` (`+12.3%`)** / **`30.37 s` (`2.23×`)** | All 3 beat Full on **both** decode (`+8.0%–12.3%`) & TTFT (`2.23×–2.33×`) |

---

## 5. Phase-2B Ultra-Low-Budget RULER (`512–32k`), 6-Variant Hyperparameter Matrix, & Official Model Card Benchmarks (`BF16`)

Full per-horizon matrices, 13-layer SVD singular-value spectrum (`r = 16 → 24 → 32 → 256`), and detailed ablations are published in [`./phase2_ruler_tuning_and_modelcard_report.md`](./phase2_ruler_tuning_and_modelcard_report.md) and [`../results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`](../results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json).

### 5.1 6-Variant Hyperparameter & Ultra-Low-Budget RULER Summary (`16k–128k`)

| Variant | Targets (`r_QK / r_VO`) | Total Params | Budget Curriculum | `32k` Held-Out KL (`8k / 4k / 2k / 1k`) ↓ | RULER 4-Len Avg (`8k / 4k / 2k / 1k`) ↑ | `128k` RULER (`2k / 4k / 8k / 16k / 32k`) ↑ |
| :--- | :---: | ---: | :--- | :---: | :---: | :---: |
| `Phase-1 H-NSAR` | None (`0 / 0`) | `6.29M` | `[16k, 8k, 4k, 2k]` | `0.0034 / 0.0123 / 0.0287 / 0.0839` | `85.53 / 72.50 / 54.33 / 30.48%` | `40.0 / 48.9 / 71.5 / 74.6 / 84.6%` |
| `Phase-2A QK-Only` | `Q, K` (`16 / 0`) | `9.96M` | `[8k, 4k, 2k, 16k]` | `0.0103 / 0.0242 / — / —` | `84.42 / 74.52 / 62.60 / 32.69%` | `41.9 / 53.9 / 68.9 / 83.1 / 83.1%` |
| `Phase-2A QKV/O` | `Q, K, V, O` (`16 / 16`) | `13.64M` | `[8k, 4k, 2k, 16k]` | `0.0112 / 0.0219 / — / —` | `86.78 / 76.06 / 66.16 / —` | `40.0 / 51.5 / 78.5 / 78.5 / 86.2%` |
| `Phase-2B QK-Tuned` | `Q, K` (`24 / 0`) | `11.80M` | `[8k, 4k, 8k, 2k, 8k, 16k]` | `0.0243 / 0.0274 / 0.0391 / 0.0949` | `89.23 / 72.88 / 58.80 / 42.40%` | `40.4 / 51.9 / 69.6 / 82.3 / 99.2%` |
| `Phase-2B Asym QK32+VO4` | `Q, K, V, O` (`32 / 4`) | `14.55M` | `[8k, 4k, 2k, 1k, 4k, 2k]` | **`0.0193 / 0.0218 / 0.0293`** `/ 0.0760` | `85.58 / 73.56 / 61.83 / 39.43%` | `46.2 / 59.6 / 67.7 / 86.2 / 99.2%` |
| **`Phase-2B Pure QK r=32` *(Champion)*** | **`Q, K` (`32 / 0`)** | **`13.64M`** | **`[8k, 4k, 2k, 1k, 4k, 2k]`** | `0.0230 / 0.0239 / 0.0296 /` **`0.0755`** | **`89.91 / 74.08 / 62.40 / 42.89%`** | **`55.4 / 61.9 / 78.1 / 88.9 / 100.0%`** |

### 5.2 Direct Official `Muse Glimmer 1.5` Model Card Long-Context & Multimodal Head-to-Head (`1.8B ViT-G/14` Intact)

| Benchmark | Split & Avg Prompt Tokens | Published Model Card | Measured `Full Attention BF16` | Measured `Pure QK r=32 @ 8,192` | Measured `Pure QK r=32` Aggressive (`@ 4k / @ 2k`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`MLCR (AA)`** | `AA-LCR` v1.1 (`n=28`, `94.4k` tok) | `23.3%` | **`78.57%`** | **`67.86%`** (`11.5×`, `86.4%` ret.) | **`67.86%`** (`@ 4,096`, `23.0×`, zero drop) |
| **`Screenspot pro (Original)`** | `ScreenSpot-Pro` (`n=48`, `4.3k` tok) | `72.6%` | **`62.50%`** | **`62.50%`** (`+0.00%` exact parity) | **`64.58%`** (`@ 2,048`, **`+2.08 pp` > Full!**) |
| **`MMMU Pro`** | `MMMU_Pro` (`n=60`, `1.3k+0.9k` tok) | `80.0%` | **`61.66%`** | `58.34%` (`vision 60.0%` parity) | **`63.34%`** (`@ 2,048`, **`+1.68 pp` > Full!**) |
| **`Chartography (Original)`** | `Chartography-v1.1` (`n=2` public) | `29.8%` | `0.00%` (`0/2`) | `0.00%` (`0/2`, exact parity) | `0.00%` (`0/2` `@ 2,048`, exact parity) |

---

## 6. Phase-3 (`H-NSAR v3`) Decoupled Pure-NoPE `4×4 → P=16` Indexer, `cmp=ON/OFF` & `NVFP4` Summary Cache Ablations, Official Model Card, & `BF16 → GGUF v3` Export

Full Stage-A convergence curves, 13-subtask per-horizon RULER matrices, `32k` 4-family KL breakdowns, and live 30B export telemetry are published in [`./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) and [`../results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`](../results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json).

### 6.1 Same-Checkpoint `cmp=ON/OFF` & `NVFP4` Summary Cache RULER (`512–32k`) & Held-Out `32k` Full-KL Summary

| Variant (`100%` Frozen 30.5B Base + 1.8B ViT-G/14) | Summary Cache (`128k` / `1M` 13L HBM) | `32k` Held-Out KL (`16k / 8k / 4k / 2k / 1k`) ↓ | RULER 4-Horizon Avg (`512 / 1k / 2k / 4k / 8k`) ↑ | `128k` RULER (`512 / 1k / 2k / 4k / 8k / 16k`) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `Landmark-1 (Phase-2B Pure QK r=32)` | `BF16` (`q/k` LoRA) | `0.0220 / 0.0226 / 0.0362 / 0.0527 / 0.0816` | `13.3 / 42.9 / 62.4 / 74.1 / 89.9%` | `9.2 / 35.8 / 55.4 / 61.9 / 78.1 / 88.9%` |
| **`Phase-3 cmp=ON (BF16 Summary)`** | `BF16` (`208 MiB / 1.63 GiB`) | `0.0023 /` **`0.0046`** `/ 0.0124 / 0.0239 /` **`0.0435`** | **`87.3`** `/ 97.5 /` **`98.3 / 99.5 / 99.9%`** | **`78.5`** `/ 94.6 / 96.9 /` **`100.0 / 100.0 / 100.0%`** |
| **`Phase-3 cmp=OFF (Pure GGUF Indexer)`** | `BF16` (`208 MiB / 1.63 GiB`) | **`0.0019`** `/ 0.0055 / 0.0130 / 0.0239 / 0.0459` | `86.9 /` **`98.1`** `/ 98.1 / 99.4 / 98.8%` | **`78.5 / 96.9`** `/ 96.9 / 99.2 / 95.4 / 100.0%` |
| **`Phase-3 cmp=ON (NVFP4 Summary)`** | **`NVFP4` (`58.5 MiB / 0.46 GiB`, `3.56×`)** | `0.0022 / 0.0048 /` **`0.0123`** `/ 0.0241 / 0.0441` | `84.2 / 93.7 /` **`98.3`** `/ 98.8 / 99.8%` | `76.9 / 95.4 /` **`98.5`** `/ 98.5 /` **`100.0 / 100.0%`** |
| **`Phase-3 Bundled FP8-Pack (68.4 MiB) + NVFP4`** | **`NVFP4` (`58.5 MiB / 0.46 GiB`, `3.56×`)** | `0.0023 / 0.0051 / 0.0125 / 0.0238 / 0.0466` | *(Verified on `128k`)* | `— / — /` **`98.5`** `/ — / 99.2% / —` |

### 6.2 Official `Muse Glimmer 1.5` Model Card Benchmarks (`1.8B ViT-G/14` Intact)

| Benchmark | `Full Attention BF16` | `Landmark-1` (`@8k / @4k or 2k`) | `Phase-3 cmp=ON` (`@8k / @4k or 2k / @1k`) | `Phase-3 cmp=OFF` (`@4k or 2k / @1k`) | `Phase-3 NVFP4` (`@4k or 2k`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`MLCR (AA)`** (`n=28`, `94.4k` tok) | **`78.57%`** | `67.86% / 67.86%` | `67.86% / 71.43% (@4k) / 71.43% (@2k)` | `71.43% (@4k) /` **`75.00%`** `(@2k, 46.1×)` | **`71.43%`** `(@4k)` |
| **`ScreenSpot-Pro`** (`n=48`, `4.3k` tok) | `62.50%` | `62.50% / 64.58%` | `68.75% (@8k) /` **`66.67%`** `(@2k) /` **`62.50%`** `(@1k)` | **`66.67%`** `(@2k) /` **`62.50%`** `(@1k)` | **`66.67%`** `(@2k)` |
| **`MMMU Pro`** (`n=60`, `30/30` subj.) | `61.66%` | `58.34% / 63.34%` | **`61.66%`** `(@8k 0-drift) /` **`65.00%`** `(@2k) /` **`68.33%`** `(@1k)` | **`63.34%`** `(@1k)` | — |
| **`Chartography`** (`n=2` public) | `0.00%` | `0.00% / 0.00%` | `0.00% (@8k) / 0.00% (@2k)` | `0.00% (@2k)` | — |

### 6.3 One-Click `BF16` Fusion & `GGUF v3` / `llama-quantize` Export Commands

```bash
# Merge into clean HF BF16 dir (base checkpoint strictly read-only; add --lora-path optionally):
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/hnsar_v3_nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16

# Export standalone 127.4 MiB F16 GGUF v3 indexer OR full 30B merged GGUF v3 (27.69 GiB Q8_0 + F16 indexer):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16 \
  --out-type q8_0 --indexer-type f16 --top-k 4096 \
  --output-gguf ./exports/muse_glimmer_1_5_30b_hnsar_v3_q8_0.gguf

# Quantize BF16 GGUF via llama.cpp while pinning all 65 indexer tensors to F16:
llama-quantize --leave-output-tensor --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_bf16.gguf \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_Q4_K_M.gguf Q4_K_M
```

### 6.4 Zero-Shot Cross-Quantization Transfer (`BF16 → Native NVFP4 & GGUF Q4_K_M + GGML Q4_0 Summary Cache`, Single `32.6 GiB` RTX 5090)

Evaluated the **100% identical `68.38 MiB` FP8-packed `BF16`-trained Phase-3 Indexer file** (`weights/hnsar_v3_nope_indexer_fp8.safetensors`, `sha256: e7792effd0041e990de420de96ba2e60d091ab90416db7ce114ea9731a001645`, unpacked identically to `FP32` compute on both backbones) with **`0` retraining steps (`100%` zero-shot)** on **official Meta Native `Muse-Glimmer-1.5-30B-NVFP4`** (`14.59 GiB`, `W4A4` MLP + `W4A16` Attn/LM-Head, `72 B/vec` `nvfp4` summaries) and **our own `llama.cpp`-spec `GGUF Q4_K_M` quantization** (`15.74 GiB`, `340 Q4_K + 78 Q6_K`, FP32 norms, `72 B/vec` `GGML Q4_0` summaries, quantized in-memory from the official Meta `BF16` checkpoint since Meta published only `BF16` and `NVFP4`), using bounded `SWA-2048` eviction (`<= 2,047` cached tokens, `77.96 MiB` total SWA KV at `128k`). Full per-family and per-horizon metrics in [`../results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](../results/phase3_nvfp4_and_q4_transfer_benchmarks.json) and Section 6 of [`./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](./phase3_decoupled_nope_indexer_and_cmp_ablation_report.md).

| Backbone & Mode (`0` Retraining) | Peak VRAM (`128k`) | `32k` Intra-KL (`16k / 8k / 4k / 2k / 1k`) ↓ | `32k` E2E KL vs `BF16_Full` (`Floor → 8k / 1k`) ↓ | `128k` RULER (`1k / 2k / 8k` or `Full`) ↑ | **4-Horizon Mean RULER (`1k / 2k / 8k` or `Full`)** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Native NVFP4 Full` *(Dense)*** | `17.35 GiB` | `0.00000` (ref) | `0.17245` (`94.13%` top-1) | `100.00%` | **`100.00%`** |
| **`GGUF Q4_K_M Full` *(Dense)*** | `18.53 GiB` | `0.00000` (ref) | **`0.05555`** (`95.30%` top-1) | `100.00%` | **`100.00%`** |
| **`Native NVFP4 + Phase-3 cmp=ON (NVFP4)`** | `19.57 GiB` | `0.0292 / 0.0348 / 0.0425 / 0.0594 / 0.0896` | `0.1725 → 0.2034 / 0.2924` | `89.23 /` **`99.23`** `/` **`100.00%`** | `91.54 / 96.92 /` **`100.00%`** |
| **`Native NVFP4 + Phase-3 cmp=OFF (NVFP4)`** | `19.57 GiB` | `0.0291 / 0.0357 / 0.0440 / 0.0593 / 0.0913` | `0.1725 → 0.2080 / 0.2983` | `89.23 / 95.38 / 99.23%` | **`93.65`** `/ 95.96 / 99.81%` |
| **`GGUF Q4 + Phase-3 cmp=OFF (Q4_0, Pure GGUF)`** | `20.23 GiB` | **`0.0056`** `/ 0.0106 / 0.0184 / 0.0299 / 0.0556` | **`0.0556 → 0.0588 / 0.1042`** | `86.92 / 96.15 / 99.23%` | `92.69 / 95.58 / 99.62%` |
| **`GGUF Q4 + Phase-3 cmp=ON (Q4_0)`** | `20.66 GiB` | `0.0063 /` **`0.0088 / 0.0174 / 0.0287 / 0.0538`** | **`0.0556 → 0.0608 / 0.1019`** | `86.92 /` **`98.46`** `/ 99.23%` | `91.54 /` **`98.08`** `/ 99.62%` |
