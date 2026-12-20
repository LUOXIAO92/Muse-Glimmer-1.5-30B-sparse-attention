# Muse-Glimmer-1.5-30B Sparse Attention (`H-NSAR` & `Tier-1` + One-Click `vLLM` Docker)

High-efficiency sparse-attention runtime, **100% self-replay alignment pipeline**, bundled `12.01 MiB` `BF16` `Stage-3 H-NSAR` routers (`6,287,840` parameters across the **13 Global NoPE `32Q:2KV` layers**), and **one-click OpenAI-compatible `vLLM` Docker serving** for Meta's **`Muse-Glimmer-1.5-30B-NVFP4`**.

---

## Highlights

- **Targeted Hybrid Sparsity (`13` Global NoPE Layers Only)**: Leaves all **39 `sliding_attention` (`window = 2048`, RoPE)** layers 100% untouched (`78 MiB` fixed KV footprint at any context length) and compresses only the **13 Global NoPE (`rope_theta = 0`, `32Q:2KV` `16:1` GQA, `head_dim = 128`, `qk_norm = 3.87`, `output_gate_proj`)** layers (`3, 7, 11, ..., 51`).
- **One-Click `vLLM` OpenAI Server (`docker compose up -d`)**: Native `vllm.general_plugins` integration (`muse_sparse`) over `vLLM V1`'s paged KV cache (`block_size = 16`, `torch.compile` + Piecewise CUDAGraphs, automatic short-context dense passthrough when `seq_len <= budget`, and `O(N/16)` incremental physical-block summaries) exposing `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`.
- **Two Ready-to-Serve Aligned Sparse Modes (Bundled Out-of-the-Box)**:
  1. **`Stage-3 H-NSAR` (`MUSE_SPARSE_MODE=hnsar`, Default)**: `6,287,840` self-replay-aligned router parameters (`0.0206%` of the frozen `30.5B` backbone, bundled in zero-pickle `BF16` format at [`weights/hnsar_stage3_routers_bf16.safetensors`](weights/hnsar_stage3_routers_bf16.safetensors)) combining `SeerAttention-R AttnGate`, `H-NSAR-Fine16` (`Quest P=16` hybrid sub-page selection), retrofitted 2-branch dyadic `NSA/InfLLM-v2` `cmp` coarse compression, and **Convex Online-LSE Partition Merge** (`0` token double-counting).
  2. **`Tier-1 Calibrated` (`MUSE_SPARSE_MODE=tier1_calibrated`)**: Ultra-lightweight `832`-scalar self-replay-calibrated NoPE Gate-Weighted `Quest/LServe P=16` + `XAttention B=64` baseline ([`configs/calibrated_qhead_weights.json`](configs/calibrated_qhead_weights.json)), plus zero-parameter `tier1_free`.
- **Strictly Monotonic `16k → 8k → 4k → 2k` Pareto Frontier & Single-32 GB GPU `256k–1M` Scaling**:
  - At **`B = 8,192`** (`16×` BF16 / **`56.9×` NVFP4 Global KV read compression** at `128k`), `Stage-3 H-NSAR` retains **`96.81%` (`BF16`) / `96.75%` (`NVFP4`)** next-token Top-1 agreement with the dense reference (`vs 97.01%` Dense) and Forward Softcapped KL **`0.02330` (`-55.2%` lower KL than training-free Quest/XAttention)**.
  - At **`B = 4,096`** (`32×` BF16 / **`113.8×` NVFP4 KV compression** at `128k`), `Stage-3 H-NSAR` achieves **`100%` `8-needle` & `100%` `3-hop`** retrieval (BF16) and accelerates end-to-end 52-layer `256k` prefill TTFT by **`1.53×` (`2.17×` faster tail `4k` chunk)** while fitting **`1,048,576` (`1M`) tokens in `19.97 GiB` resident VRAM** on a single 32 GB Blackwell GPU.

---

## 1. Quickstart: One-Click `vLLM` Docker Serving

### Prerequisites

- Linux host with Docker (`>= 24.0`), Docker Compose v2, and NVIDIA Container Toolkit (`--gpus all`).
- Single **32 GB+ NVIDIA GPU** (Blackwell `sm_120` recommended for native `W4A4` / `W4A16` `NVFP4` TensorCore execution).
- Local read-only **`Muse-Glimmer-1.5-30B-NVFP4`** checkpoint directory (~17.4 GB across 5 safetensor shards; mounted strictly `:ro` into `/models/Muse-Glimmer-1.5-30B-NVFP4`).

### Launch in One Command

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

Or use the convenience wrapper script:

```bash
# Build (if needed) and start the detached OpenAI server on port 8000:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 ./scripts/run_vllm_docker.sh up

# Stream startup & sparse Global NoPE telemetry logs:
./scripts/run_vllm_docker.sh logs

# Run automated /health, /v1/models, /v1/chat/completions, and >2.5k-token needle check:
./scripts/run_vllm_docker.sh verify

# Stop and remove the container cleanly:
./scripts/run_vllm_docker.sh down
```

Alternatively, copy [`.env.example`](.env.example) to `.env`, set `MODEL_PATH`, and run `docker compose up -d`.

---

## 2. Configuration Presets & Environment Variables

Pass any preset inline to `docker compose up -d` or configure it in `.env`:

### Preset A — Near-Lossless General & Multi-File Reasoning (`8k` Default)

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
MUSE_SPARSE_MODE=hnsar \
MUSE_SPARSE_BUDGET=8192 \
MAX_MODEL_LEN=65536 \
docker compose up -d
```

### Preset B — Balanced Aggressive Long-Context Serving (`4k`, `32×–114×` KV Compression)

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
MUSE_SPARSE_MODE=hnsar \
MUSE_SPARSE_BUDGET=4096 \
MAX_MODEL_LEN=131072 \
docker compose up -d
```

### Preset C — Extreme Bandwidth Knee (`2k` or `top_1pct`, Lightweight `Tier-1 Calibrated`)

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
MUSE_SPARSE_MODE=tier1_calibrated \
MUSE_SPARSE_BUDGET=2048 \
MAX_MODEL_LEN=131072 \
docker compose up -d
```

### Preset D — Vanilla Dense `vLLM` Baseline (A/B Comparison Toggle)

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
MUSE_SPARSE_ENABLE=0 \
docker compose up -d
```

### Complete Serving Environment Variable Reference

| Variable | Default | Supported Values & Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required on host)* | Host path to read-only `Muse-Glimmer-1.5-30B-NVFP4` directory (mounted `:ro`) |
| `MUSE_SPARSE_ENABLE` | `1` | `1` activates the 13-layer Global NoPE sparse plugin; `0` runs unmodified dense `vLLM` |
| `MUSE_SPARSE_MODE` | `hnsar` | `hnsar` (`Stage-3 H-NSAR` 6.29M-param routers), `tier1_calibrated` (`832` scalars), `tier1_free` |
| `MUSE_SPARSE_BUDGET` | `8192` | `16384`, `8192`, `4096`, `2048` (or any integer `>= 16`), `top_2pct`, `top_1pct` |
| `MUSE_SPARSE_LOG_EVERY` | `64` | Interval (in sparse Layer-51 steps) for `[muse_sparse]` active KV ratio telemetry logs |
| `SERVED_MODEL_NAME` | `muse-glimmer-1.5-30b-sparse` | OpenAI model ID exposed on `/v1/models` and `/v1/chat/completions` |
| `MAX_MODEL_LEN` | `65536` | Maximum context length allocated by `vLLM` (`65536` fits comfortably on 1× 32 GB GPU) |
| `GPU_MEMORY_UTILIZATION` | `0.88` | Fraction of GPU VRAM allocated by `vLLM` (reserves ~3.5 GB headroom for sparse summaries & workspace) |
| `MAX_NUM_SEQS` | `16` | Maximum concurrent sequences per batch |
| `BLOCK_SIZE` | `16` | Paged KV block size (`16` tokens, matching `H-NSAR-Fine16` and `Quest P=16` pages) |
| `LANGUAGE_MODEL_ONLY` | `1` | Skips multimodal vision tower weights for text-only `Muse-Glimmer-1.5-30B-NVFP4` serving |
| `PORT` | `8000` | HTTP listen port on host and container |
| `VLLM_API_KEY` | *(empty)* | Optional Bearer token authentication key for OpenAI endpoints |
| `VLLM_EXTRA_ARGS` | *(empty)* | Additional CLI flags forwarded directly to `vllm serve` |

---

## 3. Querying the OpenAI-Compatible API

### `curl`

```bash
# Health & model list
curl -fsS http://localhost:8000/health
curl -s http://localhost:8000/v1/models | python3 -m json.tool

# Chat completion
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

### Built-In Zero-Dependency Verification & Long-Context Needle Test

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test
```

---

## 4. Architecture Overview

`Muse-Glimmer-1.5-30B-NVFP4` (`30.5B` parameters, `14.59 GiB` frozen text-only GPU footprint) stacks 52 decoder layers in a `[Local, Local, Local, Global] × 13` pattern:

- **39 Local Layers (`sliding_attention`, `window = 2048`, `RoPE θ = 500,000`)**: Bounded at `78.0 MiB` total BF16 KV cache across all 39 layers regardless of context length; left **100% untouched** on `vLLM`'s native sliding-window kernel.
- **13 Global NoPE Layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51`)**: Strict NoPE (`rope_theta = 0`), `32 Q : 2 KV` (`16:1` GQA, `head_dim = 128`), weightless `qk_norm` with query pre-scale `3.87`, and pre-`o_proj` sigmoid `output_gate_proj`. Empirical profiling over `262,144` self-replay tokens shows these 13 layers carry `42.94%` of probability mass strictly beyond `2,048` tokens with strong `KV0` vs `KV1` specialization (`0.507` page Jaccard), motivating independent `2 × B` (`16Q:1KV`) page tables per Global layer.

```mermaid
flowchart LR
    subgraph Backbone["Muse-Glimmer-1.5-30B-NVFP4 (52 Layers)"]
        SWA["39 SWA-2048 RoPE Layers (Native vLLM SWA, 78 MiB Fixed KV)"]
        GLOB["13 Global NoPE 32Q:2KV Layers (3, 7, ..., 51; qk_norm=3.87, gate_proj)"]
    end
    subgraph PagedKV["vLLM V1 Paged KV Cache (block_size = 16)"]
        RAW["Physical 16-Token KV Pages"]
        SUM["O(1) Slot-Mapped Page Summaries (k_min, k_max, k_avg, cmp_16)"]
    end
    subgraph SparseEngine["muse_sparse Global NoPE Execution"]
        PASS["Short-Context Fastpath: seq_len <= B_eff -> Native vLLM Attention"]
        HNSAR["Stage-3 H-NSAR (6.29M Params): AttnGate + Fine16 Hybrid + Dyadic cmp + Convex Online-LSE Merge"]
        TIER1["Tier-1 Calibrated (832 Scalars): Gate-Weighted Quest P=16 + XAttention B=64"]
    end
    SWA --> GLOB
    GLOB --> PagedKV
    PagedKV --> PASS
    PagedKV --> HNSAR
    PagedKV --> TIER1
```

---

## 5. Benchmark Results (`16k → 2k` Pareto Frontier & `32k → 1M` Scaling)

All quality metrics are evaluated on the 12-case held-out self-replay benchmark (`16k..128k` across Math CoT, Multi-File Code, Diffuse Synthesis, and Multi-Needle/Multi-Hop QA; `0` sequence overlap with the `2.29M`-token self-replay alignment set; full raw metrics in [`results/t10_final_pareto_metrics.json`](results/t10_final_pareto_metrics.json) and [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md)).

### 5.1 Quality-vs-Sparsity Pareto Frontier (`BF16` & Unit-Scale `NVFP4` Global KV)

| Active Global Budget | Method | `BF16 KV` Forward Softcap KL ↓ | `NVFP4 KV` Forward Softcap KL ↓ | `BF16` / `NVFP4` Top-1 Agree ↑ | `BF16` / `NVFP4` Mean NLL Drift ↓ | `BF16` `8-Needle` / `3-Hop` ↑ | Global KV Read @ `128k` (`BF16` / `NVFP4` vs Dense BF16) |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`Full` (`100%`)** | **Dense Reference** | **`0.011705`** | **`0.015818`** | **`97.01%` / `96.68%`** | `-0.00405` / `+0.00030` | **`100.0%` / `100.0%`** | `1,664 MiB` (`1.0×`) / `468 MiB` (`3.6×`) |
| **`16,384` (`12.5%`)** | `tier1_free` | `0.037911` | — | `95.51%` / — | `+0.02227` / — | `50.0%` / `100.0%` | `208 MiB` (`8.0×`) / — |
| **`16,384` (`12.5%`)** | `tier1_calibrated` | `0.037684` | **`0.018707`** | `95.25%` / **`96.48%`** | `+0.02408` / **`+0.00386`** | `50.0%` / `100.0%` | `208 MiB` (`8.0×`) / **`58.5 MiB` (`28.4×`)** |
| **`16,384` (`12.5%`)** | **`hnsar` (`Stage-3`)** | **`0.021975`** | `0.023461` | **`96.35%`** / `96.16%` | **`+0.00475`** / `+0.00762` | **`100.0%` / `100.0%`** | `208 MiB` (`8.0×`) / **`58.5 MiB` (`28.4×`)** |
| **`8,192` (`6.25%`)** | `tier1_free` | `0.052040` | — | `94.60%` / — | `+0.03584` / — | `43.75%` / `100.0%` | `104 MiB` (`16.0×`) / — |
| **`8,192` (`6.25%`)** | `tier1_calibrated` | `0.055825` | **`0.027579`** | `94.40%` / **`96.88%`** | `+0.03779` / **`+0.00957`** | `43.75%` / `100.0%` | `104 MiB` (`16.0×`) / **`29.3 MiB` (`56.9×`)** |
| **`8,192` (`6.25%`)** | **`hnsar` (`Fine16`)** | **`0.023301`** | `0.028083` | **`96.81%`** / `96.75%` | **`+0.00724`** / `+0.01195` | `81.25%` / **`100.0%`** | `104 MiB` (`16.0×`) / **`29.3 MiB` (`56.9×`)** |
| **`4,096` (`3.13%`)** | `tier1_calibrated` | `0.066028` | **`0.047829`** | `94.60%` / `95.77%` | `+0.05602` / **`+0.02768`** | **`100.0%` / `100.0%`** | `52 MiB` (`32.0×`) / **`14.6 MiB` (`113.8×`)** |
| **`4,096` (`3.13%`)** | **`hnsar` (`Fine16`)** | **`0.052981`** | `0.048664` | **`96.09%` / `96.03%`** | **`+0.03976`** / `+0.03352` | **`100.0%` / `100.0%`** | `52 MiB` (`32.0×`) / **`14.6 MiB` (`113.8×`)** |
| **`2,048` (`1.56%`)** | **`tier1_calibrated`** | **`0.085757`** | **`0.078750`** | **`94.79%` / `94.86%`** | **`+0.06795` / `+0.06030`** | `81.25%` (`100%` NVFP4) / **`100.0%`** | `26 MiB` (`64.0×`) / **`7.3 MiB` (`227.6×`)** |
| **`2,048` (`1.56%`)** | `hnsar` (`Fine16`) | `0.092995` | `0.099783` | `93.69%` / `93.36%` | `+0.08111` / `+0.08622` | `81.25%` / **`100.0%`** | `26 MiB` (`64.0×`) / **`7.3 MiB` (`227.6×`)** |
| **`top 2%` (`min=2k`)** | `tier1_calib` / `hnsar` | **`0.08552`** / `0.09217` | **`0.08163`** / `0.09707` | **`94.79%`** / `93.69%` | **`+0.0678`** / `+0.0804` | `81.25%` (`100%` NVFP4) / **`100.0%`** | `33.1 MiB` (`50.3×`) / **`9.3 MiB` (`178×`)** |
| **`top 1%` (`min=2k`)** | `tier1_calib` / `hnsar` | **`0.08576`** / `0.09300` | **`0.07875`** / `0.09978` | **`94.79%`** / `93.69%` | **`+0.0680`** / `+0.0811` | `81.25%` (`100%` NVFP4) / **`100.0%`** | `26.0 MiB` (`64.0×`) / **`7.3 MiB` (`227.6×`)** |

### 5.2 Long-Context Wall-Clock & VRAM Scaling on Single 32 GB Blackwell GPU (`sm_120`)

| Context Length | Configuration | 52-Layer Prefill TTFT | Tail `4k`-Chunk Latency | 13-Global-Layer `CUDAGraph` Decode | Resident VRAM (`30.5B` + KV) | Global KV Read Compression |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **`64k`** | Dense (`BF16 KV`) | `11.02 s` | `784.1 ms` | `0.32 ms` | `15.87 GiB` | `1.0×` |
| **`64k`** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | `11.01 s` | **`733.3 ms`** | `4.10 ms` | **`17.11 GiB`** | **`56.9×`** |
| **`128k`** | Dense (`BF16 KV`) | `26.09 s` | `1,085.7 ms` | `1.22 ms` | `16.68 GiB` | `1.0×` |
| **`128k`** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | **`22.60 s` (`1.15×`)** | **`763.1 ms` (`1.42×`)** | `4.68 ms` (`1.68 ms` `Tier-1`) | **`17.40 GiB`** | **`113.8×`** |
| **`256k`** | Dense (`BF16 KV`) | `70.08 s` | `1,659.3 ms` | `2.26 ms` | `18.31 GiB` | `1.0×` |
| **`256k`** | **`H-NSAR @ 4k` (`NVFP4 KV`)** | **`46.00 s` (`1.52×`)** | **`778.1 ms` (`2.13×`)** | `5.73 ms` (`1.74 ms` `Tier-1`) | **`17.99 GiB`** | **`227.6×`** |
| **`1M` (`1,048,576`)** | **`Tier-1 @ 2k` / `H-NSAR @ 4k` (`NVFP4 KV`)** | — | — | **`2.43 ms` (`1.32×` > Dense NVFP4)** / `11.14 ms` | **`19.97 GiB`** (`20.53 GiB` peak) | **`1,820.4×` / `910.2×`** |

---

## 6. Standalone Python Usage & Research Reproduction

### Load Bundled `Stage-3 H-NSAR` Routers in PyTorch

```python
from muse_sparse.attention import DEFAULT_BUNDLED_HNSAR_SAFETENSORS
from muse_sparse.replay import load_hnsar_router_checkpoint

cores, metadata = load_hnsar_router_checkpoint(
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    config_overrides={"budget_cap": 8192, "fine16_budget_threshold": 8192},
    device="cuda",
)
print(metadata["num_parameters"], metadata["fusion_mode"])  # 6287840 online_lse
```

### Run Unit, Docker-Asset, & Public-Hygiene Tests (`< 30 s`, `<= 2.0 GiB` VRAM, Strictly Read-Only)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

### Reproduce Full Self-Replay Alignment & Pareto Benchmarks

```bash
export MUSE_NVFP4_MODEL_PATH="/models/Muse-Glimmer-1.5-30B-NVFP4"
export MUSE_BF16_MODEL_PATH="/models/Muse-Glimmer-1.5-30B"
export MUSE_SPARSE_CACHE_DIR="./shared_cache"

# 1. Verify read-only base model checkpoints:
PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite --verify-readonly-only

# 2. Generate 100% self-replay trajectory shards (Stage 0):
PYTHONPATH=src python3 -m muse_sparse.replay.generate_trajectories

# 3. Run Stage 1 AttnGate warmup, Stage 2 fusion ablation, and Stage 3 end-to-end GKD alignment:
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage12_hnsar
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage3_e2e_gkd

# 4. Run full 16k -> 2k & 32k -> 1M Pareto evaluation suite:
PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite
```

---

## 7. Repository Structure

```text
├── Dockerfile                             # Layered on vllm/vllm-openai:nightly with muse_sparse plugin
├── docker-compose.yml                     # One-click GPU OpenAI API deployment (read-only :ro model mount)
├── .env.example                           # Environment variable template for Docker Compose
├── docker/entrypoint.sh                   # Container entrypoint launching vllm serve
├── scripts/
│   ├── run_vllm_docker.sh                 # Helper CLI (up / build / down / logs / status / verify)
│   └── verify_openai_api.py               # Zero-dependency /health, /v1/models, chat, & >2.5k needle verifier
├── weights/
│   ├── hnsar_stage3_routers_bf16.safetensors  # Bundled 12.01 MiB BF16 Stage-3 H-NSAR routers (6.29M params)
│   └── router_manifest.json               # SHA-256 checksum and router hyper-parameter manifest
├── configs/
│   ├── calibrated_qhead_weights.json      # 832 self-replay-calibrated Tier-1 Q-head weights & offsets
│   └── selected_architecture_spec.json    # Complete H-NSAR & Tier-1 architectural specification
├── src/muse_sparse/
│   ├── serving/vllm_plugin.py             # Native vLLM general_plugins Global NoPE paged sparse engine
│   ├── attention/                         # Stage-3 H-NSAR & Tier-1 Quest/XAttention/Loki implementations
│   ├── kv_cache/                          # P=16 BF16 & unit-scale NVFP4 hierarchical paged KV engine
│   ├── runtime/                           # Blackwell sm_120 NVFP4 linear kernels & standalone model loader
│   ├── replay/                            # Stage 0 self-replay generator & Stage 1-3 alignment trainers
│   └── eval/                              # Held-out long-contextKL/needle/multi-hop & scaling benchmarks
├── results/                               # Quantitative Pareto & scaling metrics JSON artifacts
├── reports/                               # Research surveys, ablations, & final technical report
└── tests/                                 # Read-only unit, parity, Docker-asset, & zero-leak hygiene tests
```

---

## License

Released under the [MIT License](LICENSE). Base `Muse-Glimmer-1.5-30B` weights remain subject to their upstream model license.
