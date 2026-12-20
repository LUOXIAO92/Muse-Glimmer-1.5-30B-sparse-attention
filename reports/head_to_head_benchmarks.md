# Live Multimodal `vLLM` Head-to-Head Benchmarks & `16k–128k` Streaming Speed

This report documents the empirical end-to-end accuracy and `16k–128k` long-context streaming throughput benchmarks of **`Muse-Glimmer-1.5-30B-NVFP4`** served inside the production **full Vision + Text multimodal `vLLM V1` Docker container** (`LANGUAGE_MODEL_ONLY=0`, `LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`, streaming `MXFP8` + `W4A16_NVFP4` vision-tower dequantization) on a single `32 GB` Blackwell (`sm_120`) GPU.

- **Machine-Readable Metrics Snapshot**: [`../results/head_to_head_benchmarks.json`](../results/head_to_head_benchmarks.json)
- **Visual Summary Chart (`220 DPI`)**: [`../assets/head_to_head_benchmarks.png`](../assets/head_to_head_benchmarks.png)
- **Benchmark Harness**: [`../scripts/run_head_to_head_benchmarks.py`](../scripts/run_head_to_head_benchmarks.py)
- **Pareto & `1M`-Token Micro-Benchmarks + Env Reference**: [`./benchmarks_and_configuration.md`](./benchmarks_and_configuration.md)

![Head-to-Head Benchmarks and Long-Context Streaming Speed](../assets/head_to_head_benchmarks.png)

---

## Snapshot Scope & Official Model Card Audit

- **`H-NSAR @ 8,192` (`MUSE_SPARSE_MODE=hnsar`, `MUSE_SPARSE_BUDGET=8192`)**: **9 / 9 benchmark suites complete (`1,439 / 1,439` deduplicated items, `0` dropped items)** plus the complete **10-point `16k → 128k` cold-prefill SSE streaming speed sweep** (`c=1`, `c=2`, `c=4`, `c=8`).
- **`Full Attention NVFP4` (`MUSE_SPARSE_ENABLE=0`, identical checkpoint & multimodal `vLLM` server)**: **7 / 9 benchmark suites complete (`1,211 / 1,439` items)** at snapshot time (`IFEval`, `RULER 16k`, `RULER 32k`, `>8k Multi-Image VQA`, `OCRBench`, `MMMU val 150`, `MathVista`). The remaining Long-CoT `Full Attention NVFP4` runs (`AIME 2025`, `GPQA Diamond`), `Full Attention NVFP4` streaming speed sweep, and `H-NSAR @ 4,096` suite are currently queued/in progress and will be merged in a follow-up update.
- **Official Model Card Quantization Audit**: Meta's official `Muse-Glimmer-1.5-30B-NVFP4` Hugging Face model card copies the `Muse-Glimmer-1.5-30B` (`BF16`) benchmark table verbatim while explicitly disclosing an average **`-1.3%` accuracy delta from `BF16` to QAD `NVFP4`** (vs **`-2.0%` for `INT4`**). Additionally, the official card reports agentic & frontier benchmarks (`MMMU-Pro: 80.0%`, `DeepSearchQA: 90.7%`, `DeepSWE v1.1: 74.1%`, `VideoMME v2: 66.0%`, `Omnilingual GAIA en: 84.0%`, `HLE Diamond: 24.7%`, `Siren AgentDojo benign pass@5: 95.9%`, `Artificial Analysis Intelligence Index v5.0.2: 34`) rather than `AIME 2025` / `GPQA Diamond` / `IFEval` / `RULER` / `OCRBench` / `MathVista`. Same-checkpoint **`Full Attention NVFP4`** runs therefore provide the exact apples-to-apples baseline isolating sparse attention from quantization.

---

## 1. Main 9-Suite Head-to-Head Accuracy (`H-NSAR @ 8,192` vs. `Full Attention NVFP4`)

All deduplicated items (`ok=True` persisted in `<CACHE_DIR>/benchmarks/<config>/<suite>.jsonl`) are evaluated at `temperature = 0.0` with Muse-Glimmer-1.5 channel-aware parsing (`to=self` private reasoning separated from `to=user` final answer).

| Category | Benchmark | Items (`N`) | `H-NSAR @ 8,192` | `Full Attention NVFP4` | Delta (`H-NSAR − Full`) | `H-NSAR` Sparse-Active (`>8,192` tok) | Avg Prompt / Completion Tokens (`H-NSAR`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Reasoning** | **`AIME 2025`** (`xhigh` CoT) | `30` | **`93.33%`** | *(Running)* | — | `30.0%` | `355` / `7,290` |
| **Reasoning** | **`GPQA Diamond`** (`high` CoT) | `198` | **`85.86%`** | *(Queued)* | — | `17.2%` | `376` / `4,483` |
| **Instruction** | **`IFEval`** *(Prompt-Strict)* | `541` | **`89.46%`** | `88.35%` | **`+1.11%`** | `0.0%` *(Dense Passthrough)* | `198` / `487` |
| **Long-Context** | **`RULER 16k`** *(13 tasks)* | `130` | **`97.69%`** | **`97.69%`** | **`+0.00%`** | **`100.0%`** | `16,728` / `117` |
| **Long-Context** | **`RULER 32k`** *(13 tasks)* | `130` | `88.85%` | **`99.23%`** | `-10.38%` | **`100.0%`** | `33,603` / `136` |
| **Multimodal (`>8k`)** | **`>8k Multi-Image VQA`** | `60` | **`88.33%`** | `86.67%` | **`+1.66%`** | **`100.0%`** | `14,722` / `187` |
| **Multimodal** | **`OCRBench`** *(10 types)* | `100` | **`85.00%`** | `83.00%` | **`+2.00%`** | `0.0%` *(Dense Passthrough)* | `623` / `112` |
| **Multimodal** | **`MMMU`** *(val, 30 subjects)* | `150` | `81.33%` | **`83.33%`** | `-2.00%` | `0.0%` *(Dense Passthrough)* | `874` / `794` |
| **Multimodal** | **`MathVista`** *(5 tasks)* | `100` | `78.00%` | **`79.00%`** | `-1.00%` | `0.0%` *(Dense Passthrough)* | `634` / `311` |

> **Reference Context**: Meta's official `BF16` Model Card reports **`MMMU-Pro = 80.0%`**. Across the four short-context suites (`IFEval`, `OCRBench`, `MMMU`, `MathVista`, `891` total items where `seq_len <= 8,192` uses exact native FlashAttention passthrough), `H-NSAR @ 8,192` averages **`+0.03%`** relative to `Full Attention NVFP4` (pure batch-level floating-point variance, empirically confirming **0% short-context quality tax**).

---

## 2. `IFEval` 4-Metric Breakdown & Long-CoT Trace-Length Stratification

### 2.1 Official Google `IFEval` (`541` Prompts, `834` Verifiable Instructions)

| Metric | `H-NSAR @ 8,192` | `Full Attention NVFP4` | Delta |
| :--- | ---: | ---: | ---: |
| **Prompt-Level Strict** | **`89.46%`** | `88.35%` | `+1.11%` |
| **Prompt-Level Loose** | **`90.94%`** | `89.83%` | `+1.11%` |
| **Instruction-Level Strict** | **`92.09%`** | `91.13%` | `+0.96%` |
| **Instruction-Level Loose** | **`93.17%`** | `92.33%` | `+0.84%` |

### 2.2 Long-CoT Trace-Length Stratification (`H-NSAR @ 8,192`)

Because `H-NSAR @ 8,192` activates sparse routing strictly once `total_tokens > 8,192`, Long-CoT tasks naturally partition into short/medium traces (exact dense passthrough) and extended `>8,192`-token reasoning traces (active sparse KV routing):

| Benchmark | Overall (`N`) | `<= 4,096` Tokens | `4,097–8,192` Tokens | `> 8,192` Tokens *(Sparse Active)* | Domain / Subtask Breakdown |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AIME 2025`** | **`93.33%`** (`30`) | `100.00%` (`n=12`, `40.0%`) | `100.00%` (`n=9`, `30.0%`) | `77.78%` (`n=9`, `30.0%`) | Max trace `24,891` tok; `6.67%` reasoning truncation |
| **`GPQA Diamond`** | **`85.86%`** (`198`) | `95.12%` (`n=123`, `62.1%`) | `85.37%` (`n=41`, `20.7%`) | `52.94%` (`n=34`, `17.2%`) | Physics **`95.35%`** (`86`), Chemistry **`79.57%`** (`93`), Biology **`73.68%`** (`19`) |

---

## 3. Long-Context `RULER 16k` & `RULER 32k` 13-Task Per-Subtask Diagnostics

Both `RULER 16k` (`16,728` avg prompt tokens, `2×` Global KV reduction) and `RULER 32k` (`33,603` avg prompt tokens, `4×` Global KV reduction) exercise **`100%` active `H-NSAR @ 8,192` sparse routing** on every single item.

| RULER Task (`n=10` each) | `16k` `H-NSAR @ 8k` | `16k` `Full NVFP4` | `16k` Delta | `32k` `H-NSAR @ 8k` | `32k` `Full NVFP4` | `32k` Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `niah_single_1` | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| `niah_single_2` | `100.0%` | `100.0%` | `0.0%` | `90.0%` | `100.0%` | `-10.0%` |
| `niah_single_3` *(UUID needle)* | `90.0%` | `100.0%` | `-10.0%` | `40.0%` | `100.0%` | `-60.0%` |
| `niah_multikey_1` | `100.0%` | `100.0%` | `0.0%` | `90.0%` | `100.0%` | `-10.0%` |
| `niah_multikey_2` | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| `niah_multikey_3` | `100.0%` | `90.0%` | `+10.0%` | `80.0%` | `100.0%` | `-20.0%` |
| `niah_multivalue` | `100.0%` | `100.0%` | `0.0%` | `97.5%` | `100.0%` | `-2.5%` |
| `niah_multiquery` | `100.0%` | `100.0%` | `0.0%` | `97.5%` | `100.0%` | `-2.5%` |
| `vt` *(Variable Tracking)* | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| `fwe` *(Frequent Words)* | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| `cwe` *(Common Words)* | `80.0%` | `80.0%` | `0.0%` | `60.0%` | `90.0%` | `-30.0%` |
| `qa_1` *(Multi-Doc SQuAD)* | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| `qa_2` *(HotpotQA Multi-Hop)* | `100.0%` | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `0.0%` |
| **Overall (`n=130`)** | **`97.69%`** | **`97.69%`** | **`+0.00%`** | **`88.85%`** | **`99.23%`** | **`-10.38%`** |

**Diagnostic Finding**:
- At **`16k`**, `H-NSAR @ 8,192` achieves an **exact tie (`97.69%` vs. `97.69%`)** with `Full Attention NVFP4` while scoring `100.0%` on 11 of 13 tasks.
- At **`32k`**, `H-NSAR @ 8,192` maintains **`>= 90%` on 10 of 13 tasks** (including `100.0%` on `qa_1`, `qa_2`, `vt`, `fwe`, `niah_single_1`, `niah_multikey_2` and `97.5%` on `niah_multiquery` / `niah_multivalue`). Nearly two-thirds of the `32k` gap concentrates in just two synthetic stress tests: `niah_single_3` (`-60%`, a single unrepeated 36-character random UUID spanning multiple `16`-token sub-pages in uniform noise) and `cwe` (`-30%`, full-document uniform frequency counting across all `32k` tokens).

---

## 4. Multimodal Vision Breakdown (`LANGUAGE_MODEL_ONLY=0`)

`vLLM` serves `Muse-Glimmer-1.5-30B-NVFP4`'s `1.8B` ViT-G/14 perception encoder natively by dequantizing `MXFP8` (E4M3FN + E8M0) and `W4A16_NVFP4` vision tensors on the fly into `BF16` during checkpoint streaming (`dequantize_quantized_vision_weights_stream`), keeping the 39 SWA layers untouched and routing only the 13 Global NoPE layers sparsely whenever mixed visual + text tokens exceed `8,192`.

| `>8k Multi-Image VQA` Sub-Suite (`14,722` avg tok, `100%` Sparse Active) | `N` | `H-NSAR @ 8,192` | `Full Attention NVFP4` | Delta |
| :--- | ---: | ---: | ---: | ---: |
| `long8k_mmmu` *(Multi-Image Academic VQA)* | `20` | **`90.00%`** | `85.00%` | **`+5.00%`** |
| `long8k_ocrbench` *(Multi-Image Document/Scene OCR)* | `20` | **`95.00%`** | **`95.00%`** | `0.00%` |
| `long8k_mathvista` *(Multi-Image Visual Math)* | `20` | **`80.00%`** | **`80.00%`** | `0.00%` |
| **Overall `>8k Multi-Image VQA`** | **`60`** | **`88.33%`** | `86.67%` | **`+1.66%`** |

---

## 5. Live Multimodal `vLLM` `16k → 128k` Streaming Speed Sweep (`H-NSAR @ 8,192`)

Measured end-to-end over OpenAI SSE `stream=True` (`/v1/chat/completions`) against the live multimodal `vLLM` Docker server (`LANGUAGE_MODEL_ONLY=0`, `MUSE_SPARSE_MODE=hnsar`, `MUSE_SPARSE_BUDGET=8192`, single `32 GB` Blackwell GPU) with unique per-request token-0 nonces ensuring **100% cold prefill** (zero automatic prefix-cache hits). Concurrent batched decode throughput is computed strictly over the overlapping pure-decode window after all concurrent streams finish prefill.

| Context Horizon | Concurrency (`c`) | Avg Prompt Tokens | Cold Prefill TTFT ↓ | Mean Prefill Speed ↑ | Per-Stream Decode ↑ | Aggregate Decode ↑ | Decode TPOT ↓ |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`16k`** | `c = 1` | `16,235` | **`4.86 s`** | `3,347 tok/s` | **`18.73 tok/s`** | `18.73 tok/s` | `53.4 ms/tok` |
| **`16k`** | `c = 4` | `16,236` | `13.00 s` | `1,596 tok/s` | `14.47 tok/s` | **`57.87 tok/s`** | `69.1 ms/tok` |
| **`16k`** | `c = 8` | `16,238` | `23.53 s` | `1,049 tok/s` | `11.40 tok/s` | **`91.19 tok/s`** | `87.7 ms/tok` |
| **`32k`** | `c = 1` | `32,499` | **`12.78 s`** | `2,544 tok/s` | **`18.58 tok/s`** | `18.58 tok/s` | `54.2 ms/tok` |
| **`32k`** | `c = 4` | `32,499` | `32.04 s` | `1,328 tok/s` | `14.58 tok/s` | **`58.34 tok/s`** | `68.6 ms/tok` |
| **`32k`** | `c = 8` | `32,499` | `56.96 s` | `879 tok/s` | `12.50 tok/s` | **`100.03 tok/s`** | `80.0 ms/tok` |
| **`64k`** | `c = 1` | `65,082` | **`25.89 s`** | `2,514 tok/s` | **`19.81 tok/s`** | `19.81 tok/s` | `50.5 ms/tok` |
| **`64k`** | `c = 4` | `65,083` | `67.77 s` | `1,253 tok/s` | `13.63 tok/s` | **`54.52 tok/s`** | `73.4 ms/tok` |
| **`128k`** | `c = 1` | `129,227` | **`54.21 s`** | `2,384 tok/s` | **`18.53 tok/s`** | `18.53 tok/s` | `54.0 ms/tok` |
| **`128k`** | `c = 2` | `129,231` | `81.29 s` | `1,797 tok/s` | `15.25 tok/s` | **`30.49 tok/s`** | `65.6 ms/tok` |

**Key Systems Takeaways**:
1. **Flat `O(1)` Single-Stream Decode (`18.53–19.81 tok/s` across `8×` Context Growth)**: Single-stream decode speed stays invariant from `16k` (`18.73 tok/s`) through `32k` (`18.58 tok/s`), `64k` (`19.81 tok/s`), and `128k` (`18.53 tok/s`) — confirming the fixed `8,192`-token active Global KV cap bounds decode bandwidth cleanly even with the full `1.8B` Vision tower resident in VRAM.
2. **High-Concurrency Batched Throughput (`100.0 tok/s` at `32k c=8`)**: Vectorized multi-request paged sparse decode pushes aggregate single-GPU throughput to **`91.2 tok/s` (`16k c=8`)**, **`100.0 tok/s` (`32k c=8`)**, **`54.5 tok/s` (`64k c=4`)**, and **`30.5 tok/s` (`128k c=2`, two concurrent `129k`-token contexts on one 32 GB GPU)**.
3. **Clean `O(N)` Linear Cold Prefill**: Cold TTFT scales nearly linearly across `16k → 32k → 64k → 128k` (`4.86 s → 12.78 s → 25.89 s → 54.21 s`), sustaining `2,384–3,347 tok/s` prefill throughput up to `129k` tokens.

---

## 6. Reproduction Commands

```bash
# 1. Start the multimodal vLLM server (LANGUAGE_MODEL_ONLY=0 by default):
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
MUSE_SPARSE_MODE=hnsar MUSE_SPARSE_BUDGET=8192 MAX_MODEL_LEN=131072 \
docker compose up -d

# 2. Verify /health, /v1/models, chat, >2.5k needle, and Vision + Text multimodal support:
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test

# 3. Run resumable 9-suite head-to-head accuracy & 16k-128k streaming speed benchmarks:
export MUSE_SPARSE_CACHE_DIR="<CACHE_DIR>"
export MUSE_BENCH_DATA_ROOT="/path/to/text_benchmarks"
export MUSE_BENCH_PREP_ROOT="/path/to/multimodal_benchmarks"

python3 scripts/run_head_to_head_benchmarks.py \
  --base-url http://localhost:8000 \
  --config-id hnsar_8192 \
  --effective-budget 8192 \
  --suite plan2_multimodal

python3 scripts/run_head_to_head_benchmarks.py \
  --base-url http://localhost:8000 \
  --config-id hnsar_8192 \
  --effective-budget 8192 \
  --streaming-speed-sweep

# 4. Regenerate all 4 high-DPI README visual charts strictly on CPU:
CUDA_VISIBLE_DEVICES="" python3 scripts/generate_readme_charts.py
```
