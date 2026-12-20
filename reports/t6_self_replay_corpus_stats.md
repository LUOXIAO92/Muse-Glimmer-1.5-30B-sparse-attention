# Technical Report: NVFP4 Self-Replay Long-Context Trajectory Corpus & Deterministic Evaluation Suite

## 1. Executive Summary

- **100% Self-Replay Alignment & Diagnostic Corpus (`Zero External Datasets`)**: Generated directly from frozen `Muse-Glimmer-1.5-30B-NVFP4` (`temperature=1.0, top_p=0.95, top_k=64`) on RTX 5090 (`sm_120`, `Python 3.14 / PyTorch + CUDA 13.2`), producing **`2,293,760` training tokens** across **`95` complete long-context trajectories** (`8k`, `16k`, `32k`, `64k`, `128k`) plus **`1,474,560` strictly disjoint held-out evaluation tokens** (`16k`, `32k`, `64k`, `128k`) — **`3,768,320` (`3.77M`) total persisted tokens** in `./shared_cache/replay_cache/` (`MUSE_SPARSE_CACHE_DIR`).
- **High-Signal Model-Generated Content**: **`2,065,944` / `2,293,760` (`90.07%`)** of training corpus tokens are pure `Muse-Glimmer-1.5-30B-NVFP4` assistant reasoning (`to=self`) and synthesis (`to=user`) completions (`loss_mask == 1`), with every `8k`–`128k` sequence ending in a **true full-context cross-episode synthesis / debugging / multi-hop resolution turn** conditioned on the entire preceding context.
- **In-Process `vllm 0.28.0` `W4A16_NVFP4` Embedding Plugin (`src/muse_sparse/runtime/vllm_replay_plugin.py`)**: Resolves stock `vllm 0.28.0`'s missing `VocabParallelEmbedding` `W4A16_NVFP4` dispatch (`721.4 MiB` row-gather dequantizer vs `2.57 GiB` BF16), bypasses unquantized vision layers cleanly via `hf_overrides={"has_vision": False}` + `skip_prefixes`, auto-disables `GPUModelRunnerV2` on non-UVA hosts (`VLLM_USE_V2_MODEL_RUNNER=0`), enforces `gpu_memory_utilization <= 0.72` (**`21.93 GiB` measured VRAM at `0.68`**, leaving **`9.89 GiB` free**, **`1,054.2 tok/s`** at 16 sequences), and includes an automatic fallback to `MuseGlimmerNVFP4CausalLM` (`PyTorchNVFP4BatchGenerator` with Marlin W4A16 MLP small-batch fastpath).
- **Deterministic Held-Out Evaluation Suite (`src/muse_sparse/eval/long_context_suite.py`)**: Covers `16k`, `32k`, `64k`, and `128k` contexts (`24` held-out benchmark cases, `0` sequence overlap with training shards) with precomputed dense PyTorch NVFP4 teacher hidden windows (`128` tokens/case) measuring exact softcapped logit KL (`20.0 * tanh(0.19611613513818404 * z / 20.0)`), `1/4/8`-needle & `3-hop` exact-match retrieval accuracy, diffuse global aggregation & multi-file code continuation NLL drift, CUDA-event TTFT/TPOT, and Global NoPE KV bandwidth.

---

## 2. Training Corpus Balance Across 4 Families & 5 Context Buckets

### 2.1 Per-Family Token & Ratio Accounting

| Trajectory Family | Target Mix | Actual Mix | Sequences | Total Tokens | Model-Generated Tokens (`loss_mask=1`) | Self-Gen % |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `long_cot_math_logic` | `30.00%` | **`30.00%`** | `32` | `688,128` | `618,829` | `89.93%` |
| `multi_file_code_synthesis_debug` | `25.00%` | **`25.00%`** | `23` | `573,440` | `512,007` | `89.29%` |
| `diffuse_long_doc_summarization_aggregation` | `25.00%` | **`25.00%`** | `23` | `573,440` | `514,290` | `89.69%` |
| `multi_needle_multihop_qa` | `20.00%` | **`20.00%`** | `17` | `458,752` | `420,818` | `91.73%` |
| **Total Training Corpus** | `100.00%` | **`100.00%`** | **`95`** | **`2,293,760`** | **`2,065,944`** | **`90.07%`** |

### 2.2 Per-Bucket Sequence & Token Distribution (`8k` → `128k`)

| Context Bucket | Sequence Length | Sequences | Total Tokens | Model-Generated Tokens | Share of Train Corpus |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`8k`** | `8,192` | `44` | `360,448` | `320,903` | `15.71%` |
| **`16k`** | `16,384` | `24` | `393,216` | `352,250` | `17.14%` |
| **`32k`** | `32,768` | `15` | `491,520` | `441,846` | `21.43%` |
| **`64k`** | `65,536` | `8` | `524,288` | `475,125` | `22.86%` |
| **`128k`** | `131,072` | `4` | `524,288` | `475,820` | `22.86%` |

### 2.3 Family × Context-Bucket Matrix (Tokens)

| Family | `8k` (`8,192`) | `16k` (`16,384`) | `32k` (`32,768`) | `64k` (`65,536`) | `128k` (`131,072`) | Family Total |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `long_cot_math_logic` | `131,072` | `131,072` | `163,840` | `131,072` | `131,072` | **`688,128`** |
| `multi_file_code_synthesis_debug` | `81,920` | `98,304` | `131,072` | `131,072` | `131,072` | **`573,440`** |
| `diffuse_long_doc_summarization_aggregation` | `81,920` | `98,304` | `131,072` | `131,072` | `131,072` | **`573,440`** |
| `multi_needle_multihop_qa` | `65,536` | `65,536` | `65,536` | `131,072` | `131,072` | **`458,752`** |

---

## 3. Persistent Shared-Cache Shard Inventory & Checksums

All raw `.pt` tensor shards use pure primitive + `torch.Tensor` payloads (`torch.load(..., weights_only=True)` compatible in PyTorch `2.13.0`) and reside strictly outside Git in `./shared_cache/replay_cache/` (`MUSE_SPARSE_CACHE_DIR`):

| Shard ID | Split | Family / Benchmark | Bucket | Shape (`[N, L]`) | Size (KiB) | SHA256 Prefix |
| --- | :---: | --- | :---: | :---: | :---: | --- |
| `long_cot_math_logic_8k_000` | `train` | `long_cot_math_logic` | `8k` | `[16, 8192]` | `644.6` | `8ec1027a79dd03ab...` |
| `long_cot_math_logic_16k_000` | `train` | `long_cot_math_logic` | `16k` | `[8, 16384]` | `643.7` | `3395b49778a08e1a...` |
| `long_cot_math_logic_32k_000` | `train` | `long_cot_math_logic` | `32k` | `[5, 32768]` | `803.4` | `c0ad423da2dec290...` |
| `long_cot_math_logic_64k_000` | `train` | `long_cot_math_logic` | `64k` | `[2, 65536]` | `643.1` | `dc6169c9d17cb291...` |
| `long_cot_math_logic_128k_000` | `train` | `long_cot_math_logic` | `128k` | `[1, 131072]` | `643.0` | `18e8431e1b9cd63a...` |
| `multi_file_code_synthesis_debug_8k_000` | `train` | `multi_file_code_synthesis_debug` | `8k` | `[10, 8192]` | `404.0` | `5f73a9612891d9e5...` |
| `multi_file_code_synthesis_debug_16k_000` | `train` | `multi_file_code_synthesis_debug` | `16k` | `[6, 16384]` | `483.5` | `8e93bce0d254879b...` |
| `multi_file_code_synthesis_debug_32k_000` | `train` | `multi_file_code_synthesis_debug` | `32k` | `[4, 32768]` | `643.4` | `715f53191b44b861...` |
| `multi_file_code_synthesis_debug_64k_000` | `train` | `multi_file_code_synthesis_debug` | `64k` | `[2, 65536]` | `643.1` | `685f531617b369c1...` |
| `multi_file_code_synthesis_debug_128k_000` | `train` | `multi_file_code_synthesis_debug` | `128k` | `[1, 131072]` | `643.0` | `84e6fdfb02cf02d6...` |
| `diffuse_long_doc_summarization_aggregation_8k_000` | `train` | `diffuse_long_doc_summarization_aggregation` | `8k` | `[10, 8192]` | `404.2` | `33be070fef1658fb...` |
| `diffuse_long_doc_summarization_aggregation_16k_000` | `train` | `diffuse_long_doc_summarization_aggregation` | `16k` | `[6, 16384]` | `483.7` | `d6b1ef34fae100c8...` |
| `diffuse_long_doc_summarization_aggregation_32k_000` | `train` | `diffuse_long_doc_summarization_aggregation` | `32k` | `[4, 32768]` | `643.4` | `e32a1cb5d6a40497...` |
| `diffuse_long_doc_summarization_aggregation_64k_000` | `train` | `diffuse_long_doc_summarization_aggregation` | `64k` | `[2, 65536]` | `643.2` | `ce9e6e457cf8d9f9...` |
| `diffuse_long_doc_summarization_aggregation_128k_000` | `train` | `diffuse_long_doc_summarization_aggregation` | `128k` | `[1, 131072]` | `643.1` | `f5b1953ba837d33d...` |
| `multi_needle_multihop_qa_8k_000` | `train` | `multi_needle_multihop_qa` | `8k` | `[8, 8192]` | `324.5` | `e9dadc090e964bc1...` |
| `multi_needle_multihop_qa_16k_000` | `train` | `multi_needle_multihop_qa` | `16k` | `[4, 16384]` | `323.7` | `13088b924230b220...` |
| `multi_needle_multihop_qa_32k_000` | `train` | `multi_needle_multihop_qa` | `32k` | `[2, 32768]` | `323.2` | `0ba9ba21f94fd782...` |
| `multi_needle_multihop_qa_64k_000` | `train` | `multi_needle_multihop_qa` | `64k` | `[2, 65536]` | `643.2` | `d7bdfb1723a7f8a2...` |
| `multi_needle_multihop_qa_128k_000` | `train` | `multi_needle_multihop_qa` | `128k` | `[1, 131072]` | `643.1` | `22e35661ac7081ff...` |
| `eval_16k` | `eval` | `6-task held-out suite` | `16k` | `[6, 16384]` | `10374.4` | `e2c5f8ec95cf22cc...` |
| `eval_32k` | `eval` | `6-task held-out suite` | `32k` | `[6, 32768]` | `10758.6` | `cce5af28d4991922...` |
| `eval_64k` | `eval` | `6-task held-out suite` | `64k` | `[6, 65536]` | `11526.7` | `08c20e520807e024...` |
| `eval_128k` | `eval` | `6-task held-out suite` | `128k` | `[6, 131072]` | `13062.6` | `eec42c9e7b72550e...` |

- **Train / Held-Out Eval Disjointness**: Separate seed namespaces (`train_seed_namespace = 20261220`, `eval_seed_namespace = 20269999`), verified SHA256 sequence overlap = **`0`**.
- **Configurable Scaling (`20M–50M` Tokens)**: Passing `--target-tokens 25000000` (or `50000000`) to `python -m muse_sparse.replay.generate_trajectories` scales all 5 buckets proportionally while maintaining the `30% / 25% / 25% / 20%` 4-family balance and resuming across already-completed shards.

---

## 4. Deterministic Held-Out Evaluation Suite & Dense Baseline Verification

Each held-out evaluation bucket (`16k`, `32k`, `64k`, `128k`) contains 6 deterministic cases:
1. **`1-needle` exact retrieval** (`depth = 0.47` deep middle of context — probes NoPE position-free middle retrieval).
2. **`4-needle` exact retrieval** (`depths = [0.12, 0.37, 0.63, 0.86]`).
3. **`8-needle` exact retrieval** (`depths = [0.07, 0.19, 0.31, 0.43, 0.56, 0.68, 0.79, 0.90]` — directly differentiates `16-token sub-page routing` (`P=16`) vs coarse `64-token block routing` (`B=64`) at `4k`/`2k` budgets).
4. **`3-hop` non-monotonic pointer-chain retrieval** (`depths = [0.24, 0.53, 0.78]` permuted so hop resolution traverses both backward and forward across the context).
5. **`diffuse_global_aggregation`** (multi-chapter audit tag & anomaly count synthesis spanning `0%..100%` of context — specifically tests the `cmp` summary branch against hard top-$k$ dropping).
6. **`multi_file_code_reasoning`** (cross-module invariant & bug-fix synthesis continuation).

### Dense Teacher Self-Consistency & Smoke Benchmark (`MuseGlimmerNVFP4CausalLM`)

- **Buckets Verified in Live Smoke Run**: `16k` (`6` cases)
- **Dense-vs-Cached-Teacher Softcapped Logit Forward KL**: **`0.000000e+00`** (JSD: `-7.729189e-09`, Top-1 Token Agreement: **`100.00%`**, NLL Drift: **`0.000000e+00`**)
- **Needle Exact-Match Recall**: `{"1_needle": 0.0, "3_hop": 1.0, "4_needle": 1.0, "8_needle": 1.0}`

| Bucket | Mean Prefill TTFT (`ms`) | Mean Decode TPOT (`ms/tok`) | Peak VRAM (`GiB`) | Dense Global KV Read/Step (`MiB`) |
| :---: | :---: | :---: | :---: | :---: |
| `16k` | `2258.5` | `68.73` | `15.72` | `203.0` |

---

## 5. Python API Usage for Alignment & Evaluation

```python
from muse_sparse.replay import SelfReplayShardDataset, load_replay_manifest
from muse_sparse.eval import LongContextEvalSuite

# 1. Stream balanced self-replay trajectories for router gate warmup, coarse-summary merge, & end-to-end logit distillation:
dataset = SelfReplayShardDataset(buckets=['8k', '16k', '32k', '64k', '128k'], verify_checksums=True)
sample = dataset[0]  # {'input_ids': LongTensor[L], 'loss_mask': BoolTensor[L], 'tail_eval_start': int, ...}

# 2. Evaluate sparse student against precomputed dense NVFP4 teacher hidden windows:
suite = LongContextEvalSuite()
summary = suite.evaluate_model(sparse_model, buckets=['16k', '32k', '64k', '128k'], active_global_budget=4096)
```
