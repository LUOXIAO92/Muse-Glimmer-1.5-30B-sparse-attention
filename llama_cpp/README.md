# Native C++/CUDA `llama.cpp` `NoPE-Indexer` (`INT4 Q4_0` + `__dp4a`) Sparse Operators

This directory packages the reproducible patch bundle and build automation adding native C++/CUDA **`NoPE-Indexer`** sparse attention operators to upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`src/models/muse-glimmer.cpp` + `ggml-cuda`) for **`Muse-Glimmer-1.5-30B`**.

---

## 1. Bundle Contents

| File | Description |
| :--- | :--- |
| `UPSTREAM_COMMIT.txt` | Exact 40-char upstream `ggml-org/llama.cpp` commit SHA verified against this patch. |
| `nope_indexer_llama_cpp.patch` | Self-contained `git diff` adding `NoPE-Indexer` GGUF loading, GPU `Q4_0` 4-token sub-block cache, `__dp4a` `4x4 -> P=16` scoring, GPU Radix Top-K, and CUDA `P=16` GQA sparse attention. |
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

4. **Zero-Overhead Dense Passthrough & Zero-Host-Sync CUDA `P = 16` GQA Attention (`ggml_internal_nope_p16_attn`)**:
   - Whenever `n_kv <= eff_budget` (or `LLAMA_NOPE_INDEXER_TOPK=0`), Global layers take a zero-overhead dense passthrough directly into `llama.cpp`'s native `build_attn` FlashAttention while keeping the `Q4_0` sub-block index cache warm.
   - Whenever `n_kv > eff_budget`, Global layers execute a dedicated CUDA `P = 16` GQA (`32 Q : 2 KV`, `d = 128`) Flash-Prefill (`Q_TILE = 16`) or Split-K Decode kernel supporting `F16`, `BF16`, `F32`, `Q8_0`, and `Q4_0` KV caches with online FP32 softmax.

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

### B. Inject Bundled `NoPE-Indexer` into Any Quantized `Muse-Glimmer-1.5-30B` GGUF

```bash
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --indexer-path weights/nope_indexer_fp8.safetensors \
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
# Launch OpenAI-compatible llama-server with 4096-token NoPE-Indexer sparse budget:
LLAMA_NOPE_INDEXER_TOPK=4096 \
  ./shared_cache/llama_cpp_nope_indexer/build/bin/llama-server \
  -m ./shared_cache/muse-glimmer-1.5-30b-q4_k_m-nope-indexer.gguf \
  -ngl 999 -c 131072 -fa on --port 8080
```

### D. Container Build (`llama_cpp/Dockerfile`)

```bash
docker build -f llama_cpp/Dockerfile -t muse-glimmer-sparse-llama-cpp:latest .
```
