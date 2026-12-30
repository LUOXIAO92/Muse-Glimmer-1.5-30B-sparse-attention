# Muse-Glimmer-1.5-30B Sparse Attention (`NoPE-Indexer`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Hugging Face: NoPE-Indexer](https://img.shields.io/badge/Hugging%20Face-NoPE--Indexer-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** is a plug-and-play sparse-attention plugin for Meta's **`Muse-Glimmer-1.5-30B`** that enables fast **256k long-context** inference on a single 32 GB GPU in `vLLM` and `llama.cpp`. Simply attach a lightweight indexer weight to enable sparse attention without fine-tuning the base model or loading LoRA — run Meta's `NVFP4` model directly via Docker, or fuse the indexer into any community-quantized `.gguf` in one command.

- **Extra Resource Overhead**: The default INT4 Index Cache adds only **3.4%** relative to main BF16 KV (**58.5 MiB** at 128k / **117.0 MiB** at 256k vs. 1.70 / 3.33 GiB main BF16 KV; ~6.8% vs. FP8/Q8_0 KV), and the indexer weights add **0.4%–0.7%** to a 4-bit 30B model (68.38 MiB FP8 / 131.72 MiB BF16)
- **Weights on HuggingFace**: [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) (`nope_indexer_bf16.safetensors` 131.72 MiB lossless master, `nope_indexer_fp8.safetensors` 68.38 MiB, plus companion GGUFs; downloaded automatically on first run)
- **Full Benchmark & Ablation Report**: [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) (raw data: [`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json), [`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json))
- **Configuration & `llama.cpp` Guides**: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) and [`llama_cpp/README.md`](llama_cpp/README.md)

---

## Table of Contents

- [1. Benchmarks & End-to-End Speed (1k–256k)](#1-benchmarks--end-to-end-speed-1k256k)
- [2. Quickstart: One-Click Multimodal vLLM Docker Serving](#2-quickstart-one-click-multimodal-vllm-docker-serving)
- [3. Community Quantized GGUF Fusion, GGUF Export & Native C++/CUDA llama.cpp](#3-community-quantized-gguf-fusion-gguf-export--native-ccuda-llamacpp)
- [4. Technical Reference: Architecture, Background Summary Math & Paper Provenance](#4-technical-reference-architecture-background-summary-math--paper-provenance)
  - [4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer](#41-decoupled-pure-nope-44--p16-page-indexer)
  - [4.2 Experimental Background Summary & Zero-Double-Counting Online-LSE Merge](#42-experimental-background-summary--zero-double-counting-online-lse-merge)
  - [4.3 Literature & Theoretical Provenance](#43-literature--theoretical-provenance)
- [5. Repository Layout & HuggingFace Weights](#5-repository-layout--huggingface-weights)
- [6. Collaborators](#6-collaborators)
- [7. License](#7-license)

---

## 1. Benchmarks & End-to-End Speed (1k–256k)

![NoPE-Indexer Quantized Hero Benchmarks with ±1σ Error Bars](assets/nope_indexer_quantized_hero.png)

![All-Linear 1k-256k End-to-End Speed and 39-SWA Breakdown with ±1σ Error Bars](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **Linear-X Visual Comparison (0→256k / 0→128k)**: [`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) plots the same curves on a proportional token axis (`O(N)` straight lines vs. `O(N²)` full-attention growth).

- **256k Prefill Speed (1× 32 GB RTX 5090, ±1σ)**: Cuts 256k time-to-first-token (TTFT) from **67.9 s → 26.6 s (2.55× faster)** on `vLLM` (`NVFP4`, **25.7 s / 2.64×** at 1k extreme budget) and from **88.7 s → 67.0 s (1.32× faster)** on native C++/CUDA `llama.cpp` (`GGUF Q4_K_M`, **63.1 s / 1.41×** at 1k, 22.07 GiB peak VRAM), with zero short-context slowdown.
- **Long-Context Decode Throughput**: Lifts 256k single-stream decode by **+13.9%** (**56.6 → 64.5 tok/s**, **65.2 tok/s / +15.3%** at 1k) and 64k 4×-concurrent throughput by **+15.8%** (**225.0 → 260.6 tok/s**) on `vLLM`, and by **+4.3% to +5.6%** (**61.9 → 64.5–65.3 tok/s**) at 256k in native `llama.cpp`.
- **Untruncated Quality Matching `BF16 Full Attention`**: At the default 4,096 (`4k`) token budget (using a universal INT4 `4-Bit Index Cache` that adds only **58.5 MiB** at 128k alongside unmodified BF16 main KV), both `NVFP4` and `GGUF Q4_K_M` match **BF16 Full Attention** within ±1σ across `RULER` 16k / 32k / 64k / 128k (**100% / 100% / 100% / 99.2%** on `NVFP4` and **100% across all four lengths** on `GGUF Q4_K_M`, 100% needle retrieval everywhere), `MLCR` 94.4k (**75.0%** & **78.6%** vs. **78.6%**), `MMMU Pro` (**73.3%** & **81.7%** vs. **76.7%**), and `ScreenSpot-Pro` (**66.7%** & **68.8%** vs. **62.5%**).
- **Why Only 13 Layers Are Sparsified**: 39 of the 52 layers already use sliding-window attention (`SWA-2048`, **78 MiB** fixed KV); past 64k tokens, the remaining **13 Global layers** overtake both SWA and MLPs as the #1 prefill bottleneck (**39.2%** of 128k runtime), and `NoPE-Indexer` shrinks their cost by **2.6×–3.6×**. Full per-horizon tables, 32k KL ablations, and `n = 233` `[Experimental]` Background Summary (`+12.5%` additive, lifting `GGUF Q4_K_M` 1k `RULER 128k` from 91.5% to **97.7%**) sweeps are in [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md).

---

## 2. Quickstart: One-Click Multimodal vLLM Docker Serving

Launch an OpenAI-compatible Vision + Text `vLLM` server (`LANGUAGE_MODEL_ONLY=0`) over Meta's read-only `Muse-Glimmer-1.5-30B-NVFP4` checkpoint with Docker Compose:

```bash
cp .env.example .env
# Point MODEL_PATH at your local Muse-Glimmer-1.5-30B-NVFP4 folder and start:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **Defaults**: `MUSE_SPARSE_MODE=nope_indexer`, `MUSE_SPARSE_BUDGET=4096`, `MUSE_SPARSE_INDEX_CACHE=int4`, `MUSE_SPARSE_BACKGROUND_SUMMARY=0` (OFF), `LANGUAGE_MODEL_ONLY=0`.
- **Extreme 1k Budget (25.7 s 256k TTFT)**: `MUSE_SPARSE_BUDGET=1024 docker compose up -d`.
- **`[Experimental]` Background Summary (+12.5% extra summary slots)**: `MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d`.
- **Text-Only Mode**: Set `LANGUAGE_MODEL_ONLY=1` to skip loading the 1.8B vision encoder.
- **Health, Needle & Multimodal Check**:

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

Full environment variable reference: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md).

---

## 3. Community Quantized GGUF Fusion, GGUF Export & Native C++/CUDA llama.cpp

### Option A: One-Command Fusion into Any Community Quantized GGUF (`inject-gguf`, Recommended)

Because the 30.5B base model is untouched, you do not need the 61 GB BF16 checkpoint or any re-quantization to use `NoPE-Indexer` with community GGUFs (`GSQ-RCO-IQ3_S`, Unsloth `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`, `MXFP4`, single file or multi-shard `*-00001-of-0000N.gguf`). `inject-gguf` in [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) copies every base quantized tensor bit-for-bit (`< 128 MiB` RAM) and appends the 13-layer indexer (`+127.4 MiB` in default `f16` or `+67.7 MiB` in `q8_0`):

```bash
# 1. Auto-download lossless BF16 indexer weights from HuggingFace and fuse into any .gguf:
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. Or pass a local .safetensors / companion .gguf (multi-shard 1..N discovered automatically):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. Verify quantization histogram and injected NoPE-Indexer tensors:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### Option B: Frozen BF16 Packaging & Direct GGUF Export (`merge-bf16` / `export-gguf`)

If starting from a HuggingFace BF16 checkpoint directory, zero-copy link the base shards alongside the `NoPE-Indexer` companion shard and export a GGUF file directly (details in [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)):

```bash
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096
```

### Option C: Native C++/CUDA `llama.cpp` Serving & In-Repo PyTorch+Triton Engine

Run fused GGUF models up to 256k context on one 32 GB GPU via our patched **native C++/CUDA `llama.cpp`** ([`llama_cpp/README.md`](llama_cpp/README.md)) or the **in-repo PyTorch+Triton GGUF runner** ([`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)):

```bash
# 1. Build patched CUDA llama.cpp in one command (auto-detects local GPU SM architecture):
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. (Optional) Quantize an F16 NoPE-Indexer GGUF to Q4_K_M while keeping blk.*.indexer.* in F16:
./build_llama_cpp/build/bin/llama-quantize --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./Muse-Glimmer-1.5-30B-F16-NoPE-Indexer.gguf \
  ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf Q4_K_M

# 3. Serve 256k context in native C++/CUDA llama.cpp (67.0 s TTFT vs. 88.7 s Full, 22.07 GiB peak VRAM):
LLAMA_NOPE_INDEXER_TOPK=4096 ./build_llama_cpp/build/bin/llama-server \
  -m ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf -ngl 999 -fa on -c 262144 -ub 2048 -b 2048
```

---

## 4. Technical Reference: Architecture, Background Summary Math & Paper Provenance

### 4.1 Decoupled Pure-NoPE 4×4 → P=16 Page Indexer

![NoPE-Indexer Architecture](assets/nope_indexer_architecture.png)

- **Direct Projection From Full 6,656-Dim Hidden States**: The 13 Global NoPE layers use 16:1 GQA (`32 Q : 2 KV`, `head_dim = 128`), compressing standard keys to 256 dimensions. `NoPE-Indexer` bypasses `k_proj` and projects directly from the post-norm hidden state $h _ t \in \mathbb{R}^{6656}$ into dedicated Pure-NoPE (`rope_theta = 0`) indexer heads (`2 Q : 1 KV` per KV group, $d = 128$).
- **Exact-Q 4×4 → P=16 Page Scoring**: Each query token scores against 4-token linear-mean, RMS-normalized sub-block keys (4 sub-blocks per 16-token KV page), and prefill aggregates 16-token query tiles *after* dot-product scoring via causal tile-max:

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

- **INT4 `4-Bit Index Cache` + Unmodified BF16 Main KV**: Cached 4-token index keys $\bar{k} _ {s,g}^{\text{idx}}$ use INT4 (`GGML Q4_0`), requiring **58.5 MiB** across all 13 Global layers at 128k (117.0 MiB at 256k). `Top-K Page Select` passes the chosen `Page IDs` $\mathcal{S} _ {t,g}$ into the unmodified `BF16 KV Cache` to gather exact `Selected K, V` pages for `Block-Sparse Attention`.
- **Notation (`NoPE-Indexer`)**:
  - $t, j \in [0, N - 1]$ and $N$: query token index $t$, cached token index $j \le t$, and sequence length $N$, with hidden state $h _ t \in \mathbb{R}^{6656}$ and head dimension $d = 128$.
  - $h \in [0, 31]$, $g = \lfloor h / 16 \rfloor \in [0, 1]$, and $r \in [0, 1]$: main query head $h$ (32 heads), GQA KV group $g$ (2 groups), and indexer query sub-head $r$ (2 sub-heads per group, weighted by $w _ {t,g,r}^{\text{idx}}$).
  - $s \in [0, \lceil N / 4 \rceil - 1]$, $p \in [0, \lceil N / 16 \rceil - 1]$, and $v _ p \in [1, 16]$: 4-token sub-block index $s$ (span $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$) and 16-token KV page index $p$ containing $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ valid tokens (sub-blocks $4p + u$, $u \in \lbrace 0, 1, 2, 3 \rbrace$).
  - $B _ {\text{exact}}$, $P _ {\text{exact}}$, and $\mathcal{S} _ {t,g}$: exact token budget $B _ {\text{exact}}$ (`4,096` default, `1,024` extreme), page quota $P _ {\text{exact}}$ (equal to $\lfloor B _ {\text{exact}} / 16 \rfloor$, `256` or `64` pages), and selected page set $\mathcal{S} _ {t,g}$ (sink + local tail anchors $\mathcal{S} _ {\text{anc}}(t)$ plus Top-K pages).

### 4.2 Experimental Background Summary & Zero-Double-Counting Online-LSE Merge

![Global NoPE Layer Block Architecture with Switchable Background Summary](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` Status**: Background Summary defaults to **OFF** (`MUSE_SPARSE_BACKGROUND_SUMMARY=0`) for maximum speed (26.6 s 256k TTFT). Setting `MUSE_SPARSE_BACKGROUND_SUMMARY=1` adds `+12.5%` extra summary slots (`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`) on top of full exact page selection.

On each Global NoPE layer (`[3, 7, 11, ..., 51]`, `rope_theta = 0`), the frozen backbone projects $h _ t$ into scaled `qk_norm` queries/keys, values, and sigmoid output gates, while `Block-Sparse Attention` over causal selected tokens $\mathcal{T}(\mathcal{S} _ {t,g})$ outputs peak logit $s _ {\max,\text{slc},t}^{(h)}$, log-sum-exp $L _ {\text{slc},t}^{(h)}$, and selected attention output $u _ {\text{slc},t}^{(h)}$:

$$
\begin{aligned}
\tilde{q}_{t,h} &= 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right) \cr
\tilde{k}_{j,g} &= \mathrm{QKNorm}\left(W_K^{(g)} h_j\right) \cr
v_{j,g} &= W_V^{(g)} h_j \cr
g_{t,h} &= \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
\end{aligned}
$$

$$
\begin{aligned}
s_{\max,\text{slc},t}^{(h)} &= \max_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} \cr
L_{\text{slc},t}^{(h)} &= \ln \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}}\right) \cr
u_{\text{slc},t}^{(h)} &= \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} - L_{\text{slc},t}^{(h)}\right) v_{j,g}
\end{aligned}
$$

When $N > B _ {\text{exact}}$ and `MUSE_SPARSE_BACKGROUND_SUMMARY=1` ($r _ {\text{bg}} > 0$), unselected tokens are summarized in four parameter-free stages:

#### Stage 1 — Additive `+r_bg` Summary Budget (Zero Exact-Page Deduction)

Exact page quota $P _ {\text{exact}}$ stays untouched while unselected background tokens receive an additive slot cap $C _ {\text{bg}}$ (`+512` slots at 4k with $r _ {\text{bg}} = 0.125$) and minimal integer dyadic level $m \ge 0$:

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### Stage 2 — Parameter-Free 64-Token Moments & Dyadic Closure

A streaming Triton kernel records per-`block64` mean key, mean value, and mean squared key energy (`208 KB` total at 128k), which close under count-weighted ($C _ b$) dyadic pooling over $\mathcal{G} _ b$:

$$
\begin{aligned}
\bar{k}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \tilde{k}_{j,g} \cr
\bar{v}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} v_{j,g} \cr
e_{K,u}^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \left\lVert \tilde{k}_{j,g} \right\rVert_2^2
\end{aligned}
$$

$$
\begin{aligned}
\bar{k}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{k}_u^{(0),(g)} \cr
\bar{v}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{v}_u^{(0),(g)} \cr
e_{K,b}^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u e_{K,u}^{(0),(g)}
\end{aligned}
$$

#### Stage 3 — Complement Masking & Second-Moment Log-Partition Score

Excluding already-selected pages $\mathcal{S} _ {t,g}$ from super-block $\mathcal{P} _ b$ (`Complement Mask`, zero double-counting) and causal tiles at or past $t _ {\text{start}}$ gives disjoint remainder count $n _ {\text{rem},t,b}^{(g)}$, scored with within-block variance $v _ {t,h,b}$ ($\beta _ {\text{var}} = 0.35$) under a Random Energy Model (REM) upper envelope:

$$
\begin{aligned}
n_{\text{rem},t,b}^{(g)} &= \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p \cr
\mu_{t,h,b} &= \frac{\left\langle \tilde{q}_{t,h}, \bar{k}_b^{(m),(g)} \right\rangle}{\sqrt{d}} \cr
v_{t,h,b} &= \beta_{\text{var}} \frac{\left\lVert \tilde{q}_{t,h} \right\rVert_2^2}{d^2} \max\left(0, e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2\right)
\end{aligned}
$$

$$
s_{t,h,b}^{\text{bg}} = \begin{cases}
\mu_{t,h,b} + \ln n_{\text{rem},t,b}^{(g)} + \frac{1}{2} v_{t,h,b}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} \le 2 \ln n_{\text{rem},t,b}^{(g)} \cr
\mu_{t,h,b} + \sqrt{2 \ln\left(n_{\text{rem},t,b}^{(g)}\right) \cdot v_{t,h,b}}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} > 2 \ln n_{\text{rem},t,b}^{(g)} \cr
-\infty, & n_{\text{rem},t,b}^{(g)} = 0
\end{cases}
$$

$$
\begin{aligned}
L_{\text{bg},t}^{(h)} &= \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right) \cr
u_{\text{bg},t}^{(h)} &= \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{v}_b^{(m),(g)}
\end{aligned}
$$

#### Stage 4 — Concentration Hard Gate (`p_max`) & Pre-Gate Online-LSE Merge

Sharp retrieval/copy heads ($p _ {\max,t}^{(h)} \ge 0.25$) receive exact IEEE-754 zero background weight ($\lambda _ {\text{bg},t}^{(h)} = 0$, early-exiting before HBM reads), while diffuse heads merge via Online-LSE before `gate_proj` and `o_proj` ($\tau _ {\text{sharp}} = 0.25$, $m _ {\text{sharp}} = 0.15$, $\delta _ {\text{bg}} = -1.25$):

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

- **Notation (`[Experimental] Background Summary`)**:
  - $\tilde{q} _ {t,h}$, $\tilde{k} _ {j,g}$, $v _ {j,g}$, $g _ {t,h} \in \mathbb{R}^{d}$: scaled `qk_norm` query (`3.87` factor), unit-RMS `qk_norm` key, value vector, and pre-output sigmoid gate ($d = 128$, head $h \in [0, 31]$, KV group $g = \lfloor h / 16 \rfloor$).
  - $r _ {\text{bg}}$, $C _ {\text{bg}}$, $m \ge 0$, $B _ {\text{bg}}$, $N _ {\text{bg}}$: additive summary ratio $r _ {\text{bg}}$ (`0.125` default), slot cap $C _ {\text{bg}}$, minimal dyadic level $m$ with $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$, block span $B _ {\text{bg}} = 64 \cdot 2^m$, and active block count $N _ {\text{bg}}$.
  - $u$, $\mathcal{B} _ u$, $c _ u$, $b \in [0, N _ {\text{bg}} - 1]$, $\mathcal{G} _ b$, $C _ b$, $\mathcal{P} _ b$: base 64-token block $u$ (tokens $\mathcal{B} _ u$, count $c _ u \in [1, 64]$) and dyadic super-block $b$ pooling $2^m$ base blocks $\mathcal{G} _ b$ (total count $C _ b$, covering pages $\mathcal{P} _ b$).
  - $\bar{k} _ b^{(m),(g)}$, $\bar{v} _ b^{(m),(g)}$, $e _ {K,b}^{(m),(g)}$: super-block mean key, mean value, and mean squared key energy at level $m$ (`m = 0` denotes base 64-token moments).
  - $t _ {\text{start}}$, $n _ {\text{rem},t,b}^{(g)}$, $\mu _ {t,h,b}$, $v _ {t,h,b}$, $s _ {t,h,b}^{\text{bg}}$: active 16-token prefill tile start $t _ {\text{start}}$ (or $t$ in decode), disjoint unselected token count $n _ {\text{rem},t,b}^{(g)}$, mean logit $\mu _ {t,h,b}$, within-block logit variance $v _ {t,h,b}$, and REM-capped background score $s _ {t,h,b}^{\text{bg}}$.
  - $s _ {\max,\text{slc},t}^{(h)}$, $L _ {\text{slc},t}^{(h)}$, $u _ {\text{slc},t}^{(h)}$, $L _ {\text{bg},t}^{(h)}$, $u _ {\text{bg},t}^{(h)}$: selected-branch peak logit, log-sum-exp, and output over $\mathcal{T}(\mathcal{S} _ {t,g})$, paired with background log-sum-exp and output.
  - $p _ {\max,t}^{(h)}$, $g _ {\text{ent},t}^{(h)}$, $\lambda _ {\text{bg},t}^{(h)}$, $u _ {\text{fused},t}^{(h)}$, $y _ t$: peak selected probability mass, concentration gate, Online-LSE background weight, fused pre-gate vector, and layer output $y _ t$.

### 4.3 Literature & Theoretical Provenance

- **Coarse-Compression + Fine-Selection Decomposition**: Adapted from **DeepSeek Native Sparse Attention (NSA)** (Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)) and **InfLLM-v2** (2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)), simplified to two branches on Global NoPE layers (since 39/52 layers already use hardware `SWA-2048`) with an additive `+r_bg` summary budget.
- **Unnormalized Key Cumulants & Parameter-Free Dyadic Pyramid**: Builds on **Dynamic Mask Attention (DMA)** (2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)) and **Dynamic Memory Compression (DMC)** (Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636)), compensating unit-RMS key-mean norm shrinkage via closed-form key-energy $e _ K$ second moments.
- **Complement Masking, $+\ln n _ {\text{rem}}$ Multiplicity & Pre-Gate Online-LSE Merge**: Combines **Online Softmax** (Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)) and **FlashAttention** (Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) with cluster-size log-mass compensation from **Clustered / Multipole Attention** (Vyas et al., 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825); Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)), disjoint complement masking, and $p _ {\max}$ needle protection.

---

## 5. Repository Layout & HuggingFace Weights

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) & [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json): Official release weights (`nope_indexer_bf16.safetensors` 131.72 MiB lossless master, `nope_indexer_fp8.safetensors` 68.38 MiB, `nope_indexer_f16.gguf`, `nope_indexer_q8_0.gguf`; zero binary weights stored in Git) and SHA-256 manifest.
- `src/muse_sparse/`: Core `NoPE-Indexer` modules, `vLLM` plugin, Triton kernels, GGUF injector/exporter, and evaluation suites.
- `llama_cpp/`: Patched native C++/CUDA `llama.cpp` backend, one-command builder, and guide ([`llama_cpp/README.md`](llama_cpp/README.md)).
- `scripts/` & `docker/`: GGUF exporter ([`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)), chart generator ([`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)), Docker launcher ([`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)), and OpenAI endpoint verifier ([`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)).
- `reports/` & `results/`: Detailed benchmark & design reports ([`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)) and raw JSON outputs.
- `tests/`: Unit, kernel, `llama.cpp`, GGUF injection, Docker, and documentation tests (`python3 -m unittest discover -s tests -p "test_*.py"`).
- *Archive*: Earlier exploratory prototypes and negative-result notes live in [`archive/README.md`](archive/README.md).

---

## 6. Collaborators

<p>
  <a href="https://x.com/798145343h/status/2117498752202133939">
    <img src="assets/gemini_collaborator.jpg" alt="Gemini Collaborator Avatar" width="108" align="left" />
  </a>
  <strong>Gemini</strong> — AI research &amp; engineering collaborator across sparse-attention architecture design, fused Triton &amp; CUDA kernel optimization, GGUF fusion tooling, and full-horizon benchmark evaluation.<br/>
  <sub>Character design by <a href="https://space.bilibili.com/4168597">ZipZipPipe</a> · <a href="https://x.com/798145343h/status/2117498752202133939">Illustration source</a> · Character artwork licensed under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> (Non-Commercial, ShareAlike).</sub>
</p>
<br clear="left"/>

---

## 7. License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`; specification at [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)) — see [`LICENSE`](LICENSE). Meta's base `Muse-Glimmer-1.5-30B` checkpoints remain read-only under Meta's upstream model license, and the Gemini character artwork (`assets/gemini_collaborator.jpg` by [ZipZipPipe](https://space.bilibili.com/4168597)) is licensed separately under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
