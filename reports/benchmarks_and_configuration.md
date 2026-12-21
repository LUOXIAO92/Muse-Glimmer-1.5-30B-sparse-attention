# Benchmarks & Serving Configuration Reference

This document provides the full numerical tables behind the visual charts in [`../README.md`](../README.md), along with the complete environment-variable reference for one-click `vLLM` Docker serving.

- **Raw Machine-Readable Metrics**: [`../results/t10_final_pareto_metrics.json`](../results/t10_final_pareto_metrics.json) & [`../results/head_to_head_benchmarks.json`](../results/head_to_head_benchmarks.json)
- **Live Multimodal Head-to-Head & `2k–256k` `FULL CUDAGraph` Speed Report**: [`./head_to_head_benchmarks.md`](./head_to_head_benchmarks.md)
- **Full Research & Ablation Report**: [`./final_sparse_attention_report.md`](./final_sparse_attention_report.md)
- **Reproducible Chart Generator**: [`../scripts/generate_readme_charts.py`](../scripts/generate_readme_charts.py)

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

All 15 environment variables supported by [`../docker-compose.yml`](../docker-compose.yml), [`../.env.example`](../.env.example), and [`../docker/entrypoint.sh`](../docker/entrypoint.sh):

| Variable | Default | Supported Values & Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required on host)* | Host path to read-only `Muse-Glimmer-1.5-30B-NVFP4` directory (mounted `:ro` into `/models/Muse-Glimmer-1.5-30B-NVFP4`) |
| `MUSE_SPARSE_ENABLE` | `1` | `1` activates the 13-layer Global NoPE sparse plugin; `0` runs unmodified dense `vLLM` |
| `MUSE_SPARSE_MODE` | `hnsar` | `hnsar` (`H-NSAR` `6.29M`-param learned sparse router + coarse-summary merge), `quest_calibrated` (`832` static head weights, router-free), `quest_free` (zero-parameter training-free baseline) |
| `MUSE_SPARSE_BUDGET` | `8192` | `16384`, `8192`, `4096`, `2048` (or any integer `>= 16`), `top_2pct`, `top_1pct` (`min = 2048`, `cap = 16384`) |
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
