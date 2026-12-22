# Phase-2 Native BF16 13-Layer Global-NoPE `QKV/O` LoRA + `H-NSAR` Joint Self-Replay Alignment Report

This report documents the end-to-end native `BF16` self-replay generation, multi-budget joint `13`-layer Global-NoPE `QKV/O` LoRA + `H-NSAR` alignment training, in-notebook `BF16` head-to-head verification, `vLLM` `FULL CUDAGraph` serving-bridge validation, and clean VM release executed strictly inside deterministic Jupyter `.ipynb` notebooks on a single Google Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, `sm_120`).

- **Machine-Readable Metrics**: [`../results/phase2_bf16_joint_lora_hnsar_metrics.json`](../results/phase2_bf16_joint_lora_hnsar_metrics.json)
- **Deterministic Colab Notebooks**: [`../notebooks/colab_01_self_replay_gen.ipynb`](../notebooks/colab_01_self_replay_gen.ipynb), [`../notebooks/colab_02_joint_lora_hnsar_train.ipynb`](../notebooks/colab_02_joint_lora_hnsar_train.ipynb), [`../notebooks/colab_03_smoke_eval_and_export.ipynb`](../notebooks/colab_03_smoke_eval_and_export.ipynb)
- **Trainer & Serving Bridge**: [`../src/muse_sparse/replay/train_bf16_lora_hnsar_joint.py`](../src/muse_sparse/replay/train_bf16_lora_hnsar_joint.py), [`../src/muse_sparse/runtime/bf16_lora_model.py`](../src/muse_sparse/runtime/bf16_lora_model.py), [`../src/muse_sparse/serving/vllm_plugin.py`](../src/muse_sparse/serving/vllm_plugin.py)
- **Downloaded BF16 Checkpoints (Outside Git)**: `<SPARSE_CACHE_DIR>/checkpoints/phase2_joint_lora_hnsar/`

---

## 1. Architectural Formulation & Key Algorithmic Upgrades

To close long-context multi-key/UUID needle retrieval gaps at aggressive `4×–16×` KV compression without full-backbone retraining or short-context reasoning drift, Phase-2 jointly optimizes **only `13,636,064` trainable parameters (`0.0447%` of `30.5B`) exclusively on the 13 Global NoPE layers `[3, 7, 11, ..., 51]`** while keeping all **39 `sliding_attention` (`window = 2048`, RoPE) layers** and **100% of base `BF16` backbone weights strictly frozen**:

1. **13-Layer Global-NoPE `QKV/O` LoRA (`7,348,224` params, `14.026 MiB` BF16)**:
   - Low-rank adapters (`r = 16`, `alpha = 32.0`, `scaling = 2.0`) on `q_proj`, `k_proj`, `v_proj`, and `o_proj` with Kaiming-uniform `lora_A` and zero-initialized `lora_B` (guaranteeing exact bit-for-bit Step-0 identity with the frozen dense teacher).
   - Single-model zero-duplicate-VRAM Teacher/Student toggling (`set_teacher_mode()` vs. `set_student_mode()`) with per-layer `use_reentrant=False` gradient checkpointing and `512`-token chunked softcapped Full-KL (`20.0 * tanh(0.19611613513818404 * lm_head(h) / 20.0)`).
2. **Warm-Started `H-NSAR` Routers & Coarse-Summary Merge (`6,287,840` params, `12.008 MiB` BF16)**:
   - Initialized from bundled [`../weights/hnsar_stage3_routers_bf16.safetensors`](../weights/hnsar_stage3_routers_bf16.safetensors) and co-trained jointly with `QKV/O` LoRA across `8,192 / 4,096 / 2,048 / 16,384` budgets on `16,384` and `32,768`-token trajectories (`2×`, `4×`, `8×`, and `16×` compression).
3. **Non-Anchor Competing-Domain Routing & Dual `B=64` + `P=16` Key-Concentration Objective**:
   - Excludes always-pinned sink and local-tail anchor blocks from router KL and adaptive key-concentration losses (with `3×` query-block weighting on question/answer zones), focusing `100%` of routing gradients on separating distant retrieval blocks from distractors.
   - Couples differentiable `AttnGate` (`B = 64`) block scoring with differentiable `Quest` (`P = 16` sub-page) and `Block-64` upper-bound key-query contrast so `q_proj`/`k_proj` LoRA sharpens both `16,384`-budget block routing and `8,192`/`4,096`-budget `16`-token sub-page routing simultaneously.
   - Balanced family interleaving (`grad_accum_steps = 2`) pairs retrieval (`uuid_multikey_retrieval`, `multihop_variable_chain`) with reasoning/diffuse (`long_cot_math_code_reasoning`, `diffuse_long_doc_aggregation`) inside every optimizer step.

---

## 2. Stage 1: 100% Native BF16 Self-Replay Corpus Generation

Executed via [`../notebooks/colab_01_self_replay_gen.ipynb`](../notebooks/colab_01_self_replay_gen.ipynb) strictly from the read-only BF16 Dense Teacher (`/models/Muse-Glimmer-1.5-30B`, zero external training corpora):

| Shard | Target Length | Sequences | Families Covered | SHA-256 Prefix | Generation Time |
| :--- | ---: | ---: | :--- | :--- | ---: |
| `bf16_self_replay_16384.pt` | `16,384` | `32` (`8`/family) | 4 families + 4 UUID/multi-key collision modes | `149a953764d614db...` | — |
| `bf16_self_replay_32768.pt` | `32,768` | `16` (`4`/family) | 4 families + 4 UUID/multi-key collision modes | `aec7b9d0f01df1e3...` | — |
| **Total Self-Replay Corpus** | **`16k & 32k`** | **`48`** | **`1,044,176` tokens (100% BF16 teacher-generated)** | Verified | **`1,776.0 s` (`29.6 min`)** |

Within `uuid_multikey_retrieval`, sequences cycle evenly across four structural collision regimes: (1) `pure_uuid_haystack` (100% homogeneous UUID-to-UUID bindings), (2) `pure_num_kv_haystack` (100% homogeneous word-key-to-7-digit bindings), (3) `uuid_in_teacher_prose` (UUID needles embedded in BF16 teacher prose), and (4) `multivalue_in_teacher_prose` (four values bound to one key across stratified depths).

---

## 3. Stage 2: Joint Multi-Budget `16k–32k` Training Telemetry

Executed via [`../notebooks/colab_02_joint_lora_hnsar_train.ipynb`](../notebooks/colab_02_joint_lora_hnsar_train.ipynb) for `60` optimizer steps (`120` micro-batches, `2.5` full epochs over `1.044M` tokens) using `torch.compile(flex_attention)` (`2048`-bucket static padding, zero dynamo recompiles), `lora_lr = 1e-4`, `attngate_lr = 3e-4`, `hnsar_lr = 3e-4`, atomic `fsync` + `os.replace` checkpointing every 15 steps, and `/proc/uptime` deadline guard (`< 23h`):

| Metric | Initial (`Step 1`) | Mid (`Step 28–30`) | Final (`Step 60`) | Peak / Summary |
| :--- | ---: | ---: | ---: | :--- |
| **Total Joint Loss** | `0.6592` | `0.4421` (`Step 28`) | **`0.4210`** | **`-36.1%`** (`0.6592 -> 0.4210`) |
| **Softcapped Full-KL** | `0.0199` | `0.0038` (`Step 28`) | **`0.0031`** | **`-84.6%`** (`0.0199 -> 0.0031`; `0.0024` at Step 57) |
| **13-Layer Pre/Post-`o_proj` Loss** | `0.1789` | `0.1192` (`Step 28`) | **`0.1153`** | **`-35.5%`** |
| **Non-Anchor Router Block-64 KL** | `1.2757` (`1.8482` peak) | `0.9121` (`Step 28`) | **`0.8609`** | **`-32.5%`** vs Step 1 (`-53.4%` vs Step 8 peak) |
| **Non-Anchor Key-Concentration Loss** | `3.5847` (`3.7422` peak) | `2.4182` (`Step 28`) | **`2.3112`** | **`-35.5%`** (`2.1850` min at Step 49) |
| **Peak CUDA VRAM** | `88.37 GiB` (`32k`) | `69.96 GiB` (`16k`) | `69.96 GiB` (`16k`) | **`69.96 GiB` (`16k`) / `88.52 GiB` (`32k`)** on `94.97 GiB` G4 |
| **Wall Time** | — | — | **`5,168.0 s` (`86.1 min`)** | `0` OOMs, `0` NaNs, `VM uptime = 2.39h` |

### Verified Exported BF16 Checkpoints

| Artifact (`<SPARSE_CACHE_DIR>/checkpoints/phase2_joint_lora_hnsar/`) | Parameters | Tensors | Size | Dtype | SHA-256 |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `global_nope_lora_bf16.safetensors` | `7,348,224` | `104` | `14.026 MiB` | `bfloat16` | `22efc6fc161b84c087343f501210bea7b0f986093c80013c6b88b91d8401e7e4` |
| `hnsar_joint_routers_bf16.safetensors` | `6,287,840` | `169` | `12.008 MiB` | `bfloat16` | `05bbf3bbac85a1633faa9502349ae89e6e59d6cf204546ef88089d05d0a7326b` |

---

## 4. Stage 3: Apples-to-Apples Native BF16 Verification & `vLLM` Bridge Check

### 4.1 Long-Context `32,768`-Token Head-to-Head (`8` Stratified Trajectories, 2/Family, `FlashInfer BSR`)

| Active Budget | Compression (`@ 32k`) | Config | Overall Full-KL ↓ | `uuid_multikey` KL ↓ | `long_cot_reasoning` KL ↓ | `diffuse_agg` KL ↓ | Top-1 Agreement ↑ | Delta (`Phase-2 vs. Phase-1`) |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`16,384`** | `2×` | Phase-1 `H-NSAR`-only | `0.018868` | `0.048438` | `0.006470` | `0.015426` | `97.259%` | — |
| **`16,384`** | `2×` | **Phase-2 Joint `LoRA + H-NSAR`** | **`0.009760`** | **`0.004795`** | `0.008218` | `0.016146` | **`97.500%`** | **`-48.27%` KL (`-90.1%` UUID KL), `+0.24%` Top-1** |
| **`8,192`** | `4×` | Phase-1 `H-NSAR`-only | `0.008032` | `0.004230` | `0.006669` | `0.013591` | `97.747%` | — |
| **`8,192`** | `4×` | **Phase-2 Joint `LoRA + H-NSAR`** | `0.010211` | `0.005348` | `0.008623` | `0.015283` | `97.611%` | Parity (`~0.010` KL, `97.61%` Top-1) |
| **`4,096`** | `8×` | Phase-1 `H-NSAR`-only | `0.026215` | `0.039899` | `0.014844` | `0.032562` | `96.309%` | — |
| **`4,096`** | `8×` | **Phase-2 Joint `LoRA + H-NSAR`** | **`0.021072`** | **`0.029925`** | **`0.012193`** | **`0.024909`** | **`96.810%`** | **`-19.62%` KL (all 4 families win), `+0.50%` Top-1** |

### 4.2 `16,384`-Token Smoke Evaluation (`8` Stratified Trajectories) & `vLLM` Bridge Check

- At **`4,096` budget (`4×` compression on `16k`)**, Phase-2 Joint `QKV-LoRA + H-NSAR` cuts overall softcapped Full-KL by **`-11.74%`** (`0.012329 -> 0.010882`), cuts **`uuid_multikey_retrieval` KL by `-58.2%`** (`0.008612 -> 0.003598`), improves `diffuse_long_doc_aggregation` (`0.023520 -> 0.021436`) and `long_cot_math_code_reasoning` (`0.013851 -> 0.013229`), and lifts Top-1 agreement from `96.810%` to **`97.350%` (`+0.540%`)**.
- **Serving Bridge & `FULL CUDAGraph` Replay**: `load_global_nope_lora_serving_pack` passed real `sm_120` `torch.cuda.CUDAGraph` capture and mutated replay (`atol=1e-2, rtol=1e-2`) across all 13 Global NoPE layers, and the local `muse-glimmer-sparse-vllm:latest` Docker image was rebuilt and verified with `MUSE_SPARSE_LORA_PATH` and `MUSE_SPARSE_WEIGHTS_PATH` support.
- **Colab VM Release**: Session `muse-train` was stopped immediately after local SHA-256 verification (`No active sessions`, `Active assignments: 0`, `Usage rate: 0.00/hr`).

---

## 5. Production `vLLM` NVFP4 Evaluation Command

Once a `32 GB` Blackwell GPU is idle (`0 MiB` used), launch the production `vLLM` container with the downloaded Phase-2 checkpoints and evaluate `RULER 32k / 64k / 128k` + `IFEval` / `GPQA` head-to-head:

```bash
# Start vLLM NVFP4 with Phase-2 Joint QKV/O LoRA + H-NSAR routers (example: budget 8192 or 16384):
docker run -d --name muse-phase2-vllm --gpus all --ipc host -p 8000:8000 \
  -v /path/to/Muse-Glimmer-1.5-30B-NVFP4:/models/Muse-Glimmer-1.5-30B-NVFP4:ro \
  -v /path/to/shared_cache/checkpoints/phase2_joint_lora_hnsar:/opt/phase2_ckpt:ro \
  -e MUSE_SPARSE_ENABLE=1 \
  -e MUSE_SPARSE_MODE=hnsar \
  -e MUSE_SPARSE_BUDGET=16384 \
  -e MUSE_SPARSE_WEIGHTS_PATH=/opt/phase2_ckpt/hnsar_joint_routers_bf16.safetensors \
  -e MUSE_SPARSE_LORA_PATH=/opt/phase2_ckpt/global_nope_lora_bf16.safetensors \
  -e MAX_MODEL_LEN=139264 \
  -e GPU_MEMORY_UTILIZATION=0.92 \
  -e LANGUAGE_MODEL_ONLY=0 \
  muse-glimmer-sparse-vllm:latest

# Run RULER 32k / 64k / 128k head-to-head evaluation:
python3 scripts/run_head_to_head_benchmarks.py \
  --base-url http://localhost:8000 \
  --config-id phase2_joint_lora_hnsar_16384 \
  --effective-budget 16384 \
  --benchmarks ruler_32k,ruler_64k,ruler_128k \
  --concurrency 4
```
