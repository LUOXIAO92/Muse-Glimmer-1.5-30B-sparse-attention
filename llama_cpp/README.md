# Native C++/CUDA `llama.cpp` `NoPE-Indexer` (`INT4 Q4_0` + `__dp4a`) Sparse Operators

This directory packages the reproducible patch bundle and build automation adding native C++/CUDA **`NoPE-Indexer`** sparse attention operators to upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`src/models/muse-glimmer.cpp` + `ggml-cuda`) for **`Muse-Glimmer-1.5-30B`**.

---

## 1. Bundle Contents

| File | Description |
| :--- | :--- |
| `UPSTREAM_COMMIT.txt` | Exact 40-char upstream `ggml-org/llama.cpp` commit SHA verified against this patch. |
| `nope_indexer_llama_cpp.patch` | Self-contained `git diff` adding `NoPE-Indexer` GGUF loading, GPU `Q4_0` 4-token sub-block cache, `__dp4a` `4x4 -> P=16` scoring, GPU Radix Top-K, `nvcuda::wmma` TensorCore + 128-bit `uint4` `P=16` GQA Flash-Prefill & Split-K Decode kernels, and zero-reallocation dynamic `ub_seq_info` chunking. |
| `apply_and_build_cuda.sh` | Idempotent script to verify patch cleanliness (`--check`), clone/checkout upstream `llama.cpp` outside the Git tree, apply the patch, and build `llama-cli`, `llama-server`, `llama-quantize`, and `llama-bench` with `-DGGML_CUDA=ON`. |
| `Dockerfile` | Multi-stage CUDA `:latest` container build packaging `llama-server` with `LLAMA_NOPE_INDEXER_TOPK=4096` enabled by default. |

---

## 2. Operator Architecture (`muse-glimmer.cpp` + `ggml-cuda`)

`Muse-Glimmer-1.5-30B` alternates **39 Local Sliding-Window RoPE** layers (`window = 2048`) with **13 Global Pure-NoPE** layers (`3, 7, 11, ..., 51`, `32 Q : 2 KV` 16:1 GQA, `head_dim = 128`, `qk_scale_factor = 3.87`, `gate_proj`). Local SWA layers run upstream `llama.cpp` FlashAttention unmodified; Global NoPE layers execute the 100%-frozen-backbone `NoPE-Indexer` pipeline whenever `blk.%d.indexer.*` weights are present:

1. **Backward-Compatible GGUF Metadata & Optional Tensor Loading**:
   - Loads `muse-glimmer.attention.indexer.{head_count, head_count_kv, key_length, top_k, page_size, subblock_size, q_tile_size, norm_unit_offset}` and optional per-Global-layer `blk.%d.indexer.{attn_q_b, attn_k, q_norm, k_norm, proj}.weight` (plus `{q_proj, k_proj, head_proj}` aliases) with `TENSOR_NOT_REQUIRED`.
   - Standard un-injected dense `muse-glimmer` GGUF checkpoints allocate **0 bytes** of indexer cache and run upstream dense FlashAttention 100% unchanged.
   - Aligns directly with `scripts/export_merged_bf16_and_gguf.py` (`inject-gguf` / `export-gguf`): `q_norm` and `k_norm` carry `(1.0 + w)` folded in `F32`, and `proj` (`head_proj`) applies `softplus(x + ln(e - 1))`.

2. **GPU-Resident `INT4 (GGML_TYPE_Q4_0, 72 B/vec)` 4-Token Sub-Block Index Cache (`ggml_internal_nope_sub4_update`)**:
   - Allocates a compact `GGML_TYPE_Q4_0` (`4 x 18 B = 72 B` per `128`-dim vector; `58.5 MiB` total across all 13 Global layers at `128K` context) 4-token sub-block key cache inside `llama_kv_cache_iswa`, synchronized with sequence lifecycle hooks (`clear`, `seq_rm`, `seq_cp`, `seq_keep`).
   - Maintains a small per-sequence 4-slot FP32 running partial-sum ring buffer for **`O(1)` single-token decode updates** and a race-free 2-stage CUDA prefill reduction (`4-token linear mean -> RMSNorm + folded k_norm -> warp-level Q4_0 quantization`).

3. **Hardware `__dp4a` (`Q8_1 x Q4_0`) `Exact-Q 4x4 -> P=16` Scorer + GPU Radix Top-K (`ggml_internal_nope_dp4a_topk`)**:
   - Quantizes exact single-token indexer queries (`[n_kv, n_q_per_kv, n_tokens, 128]`) on the fly in shared memory to `Q8_1` (`int8` + `fp16` scale) and evaluates hardware **`__dp4a`** 4-way integer dot products (`ggml_cuda_dp4a`) against the `Q4_0` sub-block key cache across SM61–SM120 GPUs.
   - Applies `ReLU`, `head_w` weighting, `4`-subblock max pooling into `P = 16` KV page scores, per-token causal page completion (`(p + 1) * 16 <= t_glob`), and `Q_TILE = 16` causal tile-max pooling during prefill.
   - Selects **`Anchors (Sink 64 + Tail 448 for >=4K / Tail 192 for >=1K) U Top-K`** `P = 16` pages directly on GPU via a 4-pass 8-bit IEEE-754 Radix Top-K selector with deterministic lowest-page-index tie-breaking and **zero host synchronization**.

4. **Zero-Overhead Dense Passthrough, Zero-Reallocation Chunking & `nvcuda::wmma` TensorCore `P = 16` GQA Attention (`ggml_internal_nope_p16_attn`)**:
   - Whenever `n_kv <= eff_budget` (or `LLAMA_NOPE_INDEXER_TOPK=0`), Global layers take a zero-overhead dense passthrough directly into `llama.cpp`'s native `build_attn` FlashAttention while keeping the `Q4_0` sub-block index cache warm.
   - Pre-reserves fixed-capacity sparse compute metadata and passes dynamic per-`ubatch` sequence start positions via a compact 4-int32 `ub_seq_info` tensor (`[q_offset, n_kv_cur, n_pages_cur, eff_budget]`), eliminating `sched_graph_realloc` mid-prefill graph rebuilds across `1k -> 256k` chunked prefill.
   - Whenever `n_kv > eff_budget`, Global layers execute a dedicated `nvcuda::wmma` FP16 TensorCore + 128-bit `uint4` vectorized CUDA `P = 16` GQA (`32 Q : 2 KV`, `d = 128`) Flash-Prefill (`Q_TILE = 16`, odd-stride bank-conflict-free shared memory `< 48 KiB`) or single-warp Split-K (`64` splits) Decode kernel supporting `F16`, `BF16`, `F32`, `Q8_0`, and `Q4_0` KV caches with online FP32 softmax.

---

## 3. Quickstart: Verify Patch, Build CUDA Binaries & Fuse Any Community GGUF

### A. Verify Patch & Compile Outside the Git Worktree

```bash
# 1. Verify patch applies cleanly to upstream ggml-org/llama.cpp @ UPSTREAM_COMMIT.txt:
bash llama_cpp/apply_and_build_cuda.sh --check

# 2. Clone upstream llama.cpp into shared_cache/llama_cpp_nope_indexer, apply patch, and compile:
#    (Pass --cuda-arch 120 for RTX 5090 / Blackwell SM120, 90 for H100, 89 for RTX 4090, or native)
bash llama_cpp/apply_and_build_cuda.sh --cuda-arch 120 -j 16
```

### B. Inject HuggingFace `NoPE-Indexer` into Any Quantized `Muse-Glimmer-1.5-30B` GGUF

```bash
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./shared_cache/muse-glimmer-1.5-30b-q4_k_m-nope-indexer.gguf \
  --indexer-type f16 \
  --top-k 4096
```

If quantizing from an F16/BF16 GGUF via `llama-quantize`, keep the lightweight indexer projections in `f16` / `q8_0`:

```bash
./shared_cache/llama_cpp_nope_indexer/build/bin/llama-quantize \
  --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./shared_cache/muse-glimmer-1.5-30b-bf16-nope-indexer.gguf \
  ./shared_cache/muse-glimmer-1.5-30b-q4_k_m-nope-indexer.gguf \
  Q4_K_M
```

### C. Runtime Active Token Budget Control (`LLAMA_NOPE_INDEXER_TOPK`)

| `LLAMA_NOPE_INDEXER_TOPK` | Behavior |
| :--- | :--- |
| Unset *(or `4096`)* | Default `4096`-token active Global KV budget (`Sink 64 + Tail 448 + 224 Top-K P=16 pages`; dense passthrough at `<= 4096` tokens). |
| `1024` | Extreme `1024`-token active Global KV budget (`Sink 64 + Tail 192 + 48 Top-K P=16 pages`; `128x` active-KV compression at `128K`). |
| `0` | Explicit dense FlashAttention passthrough across all lengths (zero indexer overhead). |

```bash
# Launch OpenAI-compatible llama-server with 4096-token NoPE-Indexer sparse budget (up to 256k context on 1x 32 GB GPU):
LLAMA_NOPE_INDEXER_TOPK=4096 \
  ./shared_cache/llama_cpp_nope_indexer/build/bin/llama-server \
  -m ./shared_cache/gguf/Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf \
  -ngl 999 -c 262272 -b 2048 -ub 2048 -fa on --port 8080
```

> **Important C/C++ API Note (`cparams.swa_full = false`)**: `llama-cli` and `llama-server` (`common_params`) automatically default `swa_full = false`, bounding all 39 local `SWA-2048` layers to a fixed `2,048`-token ring cache (`22.07 GiB` total VRAM at `256k`). If calling `libllama.so` directly via `llama_context_default_params()`, explicitly set `cparams.swa_full = false` (and do not pass `--swa-full` on the CLI) so the 39 SWA layers stay `O(N)` and do not allocate an extra `+9.75 GiB` of quadratic local KV cells at `256k`.

### D. Container Build (`llama_cpp/Dockerfile`)

```bash
docker build -f llama_cpp/Dockerfile -t muse-glimmer-sparse-llama-cpp:latest .
```

---

## 4. End-to-End 30.5B `Q4_K_M` Speed on a Single 32.6 GiB RTX 5090 (`1k -> 256k`, `±1σ` SE)

Measured sequentially with zero GPU contention (`Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf`, `17.37 GiB`, `796` tensors = `731` `Q4_K_M` backbone + `65` `F16`/`F32` `NoPE-Indexer` tensors; `ngl = 999`, `flash_attn = on`, `swa_full = false`, `128` greedy decode tokens per repeat; reproducible via [`scripts/benchmark_llama_cpp_e2e.py`](../scripts/benchmark_llama_cpp_e2e.py)):

| Horizon | Full Attn (`TOPK=0`) TTFT (`s ± 1σ`) | Full Prefill (`tok/s`) | Full Decode (`tok/s ± 1σ`) | `NoPE 4k` (`INT4`) TTFT (`s ± 1σ`, vs Full) | `NoPE 4k` Prefill (`tok/s`) | `NoPE 4k` Decode (`tok/s ± 1σ`) | `NoPE 1k` (`INT4`) TTFT (`s ± 1σ`, vs Full) | `NoPE 1k` Prefill (`tok/s`) | `NoPE 1k` Decode (`tok/s ± 1σ`) | Peak VRAM (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1k` | `0.209 ± 0.000` | `4,904` | `75.39 ± 0.01` | `0.215 ± 0.000` (`0.97×`) | `4,766` | `74.56 ± 0.06` | `0.216 ± 0.000` (`0.97×`) | `4,747` | `71.13 ± 0.04` | `18.30` |
| `2k` | `0.416 ± 0.000` | `4,929` | `74.18 ± 0.02` | `0.426 ± 0.000` (`0.98×`) | `4,806` | `73.38 ± 0.02` | `0.432 ± 0.001` (`0.96×`) | `4,745` | `70.26 ± 0.02` | `19.02` |
| `4k` | `0.840 ± 0.001` | `4,877` | `72.57 ± 0.01` | `0.868 ± 0.004` (`0.97×`) | `4,720` | `68.32 ± 0.03` | `0.880 ± 0.002` (`0.95×`) | `4,653` | `69.14 ± 0.04` | `19.12` |
| `8k` | `1.703 ± 0.001` | `4,809` | `72.66 ± 0.02` | `1.838 ± 0.003` (`0.93×`) | `4,457` | `68.18 ± 0.08` | `1.771 ± 0.003` (`0.96×`) | `4,626` | `68.98 ± 0.20` | `19.19` |
| `16k` | `3.481 ± 0.003` | `4,707` | `72.25 ± 0.02` | `3.746 ± 0.005` (`0.93×`) | `4,374` | `67.82 ± 0.08` | `3.548 ± 0.009` (`0.98×`) | `4,618` | `68.77 ± 0.09` | `19.33` |
| `32k` | `7.242 ± 0.007` | `4,525` | `71.35 ± 0.05` | `7.561 ± 0.014` (`0.96×`) | `4,334` | `67.61 ± 0.04` | **`7.093 ± 0.006` (`1.02×`)** | **`4,620`** | `68.78 ± 0.09` | `19.60` |
| `64k` | `15.550 ± 0.013` | `4,215` | `69.79 ± 0.00` | **`15.324 ± 0.024` (`1.02×`)** | **`4,277`** | `67.04 ± 0.04` | **`14.318 ± 0.001` (`1.09×`)** | **`4,577`** | `68.23 ± 0.02` | `20.15` |
| `128k` | `35.210 ± 0.031` | `3,723` | `66.84 ± 0.05` | **`31.454 ± 0.005` (`1.12×`)** | **`4,167`** | `65.92 ± 0.05` | **`29.404 ± 0.012` (`1.20×`)** | **`4,458`** | **`67.44 ± 0.07`** | `21.24` |
| `256k` | `88.681 ± 0.087` | `2,956` | `61.86 ± 0.31` | **`66.982 ± 0.003` (`1.32×`)** | **`3,914`** | **`64.51 ± 0.00` (`+4.3%`)** | **`63.069 ± 0.032` (`1.41×`)** | **`4,156`** | **`65.33 ± 0.01` (`+5.6%`)** | `22.07` |
