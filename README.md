# Muse-Glimmer-1.5-30B Sparse Attention (`NoPE-Indexer`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**English** | **[简体中文](README_zh.md)** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** is a drop-in sparse-attention module, fused Triton prefill/decode runtime, one-click multimodal `vLLM` Docker server, and `BF16 / GGUF v3` exporter for Meta's **`Muse-Glimmer-1.5-30B`**. It compresses only the **13 Global NoPE layers** while keeping **100% of the `30.5B` language backbone and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA, zero short-context drift), transferring zero-shot (`0` retraining steps) from `BF16` directly onto **4-bit `NVFP4` and `GGUF Q4_K_M`** on a single 32 GB GPU.

- **Full End-to-End Speed (`1k–256k`), `39-SWA` Breakdown, & Quantized Benchmarks (`±1σ` SE)**: [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) ([`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json))
- **Complete Serving Configuration & `BF16 / GGUF v3` Export Reference**: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## Highlights

- **100% Frozen Backbone & Zero Short-Context Drift**: Leaves all **39 local sliding-window layers (`SWA-2048`, `78 MiB` fixed KV)** and the **`1.8B ViT-G/14` vision encoder** untouched, routing only the **13 Global NoPE layers (`[3, 7, 11, ..., 51]`)**. Whenever `seq_len <= budget`, attention falls through to exact unmodified Full Attention.
- **Single `68.38 MiB` `FP8` Indexer Across `BF16`, `NVFP4`, & `GGUF Q4_K_M` (`0` Retraining)**: The bundled [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) checkpoint (`67.76M` parameters, unpacked to `FP32` compute) transfers zero-shot across both official Meta **`NVFP4`** (`14.59 GiB`, peak `20.36 GiB` @ `128k`; `256k` production `vLLM` on one 32 GB GPU) and **`GGUF Q4_K_M`** (`15.74 GiB`, peak **`21.66 GiB` @ `256k`** with zero-copy Static KV + 52-layer `CUDAGraph`) on a single 32 GB GPU.
- **Tiny `4-Bit Index Cache` (`72 B/vec`) with Uncompressed `BF16` Main KV**: Both quantized engines keep the main attention KV cache uncompressed in `BF16` (`1,664 MiB @ 128k`, `3,328 MiB @ 256k` across 13 Global layers) and compress only the `4`-token indexer keys to **`4.5-bit` (`72 B/vec`: `FP4` on `NVFP4`, `INT4` on `GGUF Q4_K_M`)** — occupying just **`58.5 MiB` at `128k`** (`117.0 MiB` at `256k`, `468 MiB` at `1M`, `3.56×` smaller than `BF16`).
- **All-Linear `1k–256k` End-to-End `TTFT`, `Prefilling`, & `CUDAGraph Decode TPS`**:
  - **Production `vLLM V1 + FULL CUDAGraph` (`NVFP4`, `1k–256k`)**: Cuts `256k` E2E TTFT from `65.9 s` to **`33.8 s` (`4k` default, `1.95×`) / `30.9 s` (`4k BG OFF`, `2.13×`) / `29.9 s` (`1k BG OFF`, `2.20×`)**, turns `Full Attention`'s `-64.6%` prefill collapse (`11.2k → 3.98k tok/s`) into a flat **`7.77k–8.76k tok/s`** plateau, and raises `256k` Decode TPS from `58.3` to **`63.8–64.8 tok/s` (`+9.4%..+11.1%`)** (`+5.5%` concurrent `64k c=4` at `247.4 vs 234.4 tok/s`; `+6.5%` at `128k c=2` `125.8 vs 118.1 tok/s`).
  - **`GGUF Q4_K_M` Static-KV + 52-Layer `CUDAGraph` (`1k–256k`, Peak `21.66 GiB`)**: Cuts `256k` E2E TTFT from `107.2 s` to **`79.5 s` (`4k` default, `1.35×`) / `78.9 s` (`4k BG OFF`, `1.36×`) / `77.8 s` (`1k BG OFF`, `1.38×`)**, holds prefill flat at **`3.30k–3.37k tok/s`** (vs `Full`'s `-31.5%` drop to `2.44k tok/s`), and boosts `256k` CUDAGraph Decode TPS from `49.1` to **`51.8–52.2 tok/s` (`+5.5%..+6.3%`)**.
- **3-Way `39-SWA` vs `13-Global` vs `52-MLP` Proof**: All **39 `SWA-2048` layers** scale strictly linearly (`86.7 ms → 5.68 s`), while just **13 Global Full-Attention layers** tie all 39 SWA layers at `64k` (`2.83 s` each, `26.8%`) and become the `#1` bottleneck at `128k` (`9.95 s`, **`39.2%`** on `NVFP4`). `NoPE-Indexer` shrinks those 13 Global layers by **`2.63×–3.63×` (`NVFP4`) / `2.69×–3.57×` (`GGUF Q4_K_M`)**, pulling them right back below `39-SWA` (`2.74–3.79 s`).
- **One-Click Fusion into Pre-Quantized Community GGUFs (`inject-gguf`, Zero `BF16` Required)**: Because `NoPE-Indexer` keeps 100% of the `30.5B` backbone frozen, `inject-gguf` streams the 13-layer indexer directly into any pre-quantized single or split (`*-00001-of-0000N.gguf`) community GGUF v3 checkpoint (e.g., `GSQ-RCO-IQ3_S`, Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`) **without the `61 GB` `BF16` checkpoint and with zero dequantization or re-quantization** (`100%` bit-for-bit identical base quantized blocks; `+127.4 MiB` in `f16` or `+67.7 MiB` with `--indexer-type q8_0`).
- **Statistical Parity with `BF16 Full Attention` & Same-Checkpoint `Background Summary` Toggle**: At the recommended **`4,096` default budget (`32×` compression @ `128k`)**, both `NVFP4` and `GGUF Q4_K_M` achieve **`98.5%–99.4%` 4-horizon `RULER` (`16k–128k`, `n=52`)** and sit within `±1–1.5σ` of `BF16 Full Attention` across `MLCR 94.4k` (`n=28`), `MMMU Pro` (`n=60`), and `ScreenSpot-Pro` (`n=48`). Toggle `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` on the same checkpoint to trade diffuse-document smoothness (`ON`) against peak speed and exact localized grounding (`OFF`) at extreme **`1,024` (`1k`)** budgets.

---

## 1. How NoPE-Indexer Works

![NoPE-Indexer Architecture](assets/nope_indexer_architecture.png)

- **Decoupled From `k_proj`, Direct From Full `6,656`-Dim Hidden States**: `Muse-Glimmer-1.5-30B`'s 13 Global NoPE layers use aggressive `16:1` GQA (`32 Q : 2 KV`, `head_dim = 128`), compressing base keys down to `256` dimensions. `NoPE-Indexer` bypasses that bottleneck by projecting directly from the post-norm `6,656`-dim hidden state into dedicated Pure-NoPE (`rope_theta = 0`) indexer heads (`2 Q : 1 KV` per KV group, `d = 128`).
- **Exact-Q `4×4 → P=16` Scoring (Zero Query Averaging, Zero Bounding-Box False Positives)**: Every token scores its own exact single-token query `q_t` against `4`-token linear-mean, unit-RMS normalized key summaries (`4` sub-blocks per `16`-token physical KV page). Page importance is the maximum across its `4` sub-blocks, and prefill coalesces `16`-token query tiles strictly *after* dot-product scoring via causal **tile-max** — eliminating query dilution and phantom distractor collisions.
- **4-Bit Index Cache (`FP4` / `INT4`) + Optional `Background Summary` Online-LSE Merge**: Storing `4`-token sub-block keys in `4.5-bit` (`72 B/vec`) takes `58.5 MiB` total across all 13 Global layers at `128k` while main attention attends to unmodified `BF16` KV pages. When `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, unselected pages are folded into dyadic `64 × 2^m` coarse summaries and merged via zero-double-counting `Online-LSE`; setting `0` allocates `100%` of the budget to exact `16`-token pages.

### Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge

![Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge](assets/nope_indexer_background_summary.svg)

Across each of the 13 Global NoPE layers $\ell \in \{3, 7, 11, \dots, 51\}$ ($32\text{ Q} : 2\text{ KV}$, GQA group $g = \lfloor h/16 \rfloor \in \{0, 1\}$, $d = 128$, $\text{rope\_theta} = 0$), the frozen backbone maps post-norm hidden states $h_t \in \mathbb{R}^{6656}$ to scaled `qk_norm` queries/keys, values, and pre-output sigmoid gates $\tilde{q}_{t,h} = 3.87\,\text{qk\_norm}(W_Q^{(h)} h_t)$, $\tilde{k}_{j,g} = \text{qk\_norm}(W_K^{(g)} h_j)$, $v_{j,g} = W_V^{(g)} h_j$, and $g_{t,h} = \sigma(W_{\text{gate}}^{(h)} h_t)$. Whenever $N > B_{\text{eff}}$ and `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, unselected tokens outside the exact `P = 16` pages $\mathcal{S}_{t,g} = \mathcal{S}_{\text{anc}} \cup \mathcal{S}_{\text{topk},t,g}$ are compressed and merged in four stages:

1. **Stage 1 — `64`-Token Value-Salience & Intra-Block Slot-Residual Pooling**: Every $B_0 = 64$ contiguous KV tokens ($4 \times (P{=}16)$ physical pages, valid count $c_n = \min(64, N - 64n) \in [1, 64]$) are pooled per KV head $g$ via value-salience weights $\pi_{n,i}^{(g)} = \text{softmax}_{0 \le i < c_n}(\langle w_{\text{dma}}^{(g)}, V_{n,i}^{(g)} \rangle)$ (masked to $-\infty$ for $i \ge c_n$) and zero-initialized `SiLU` slot-residual MLPs $\phi_{\{K,V\}}^{(g)}(z) = W_{\text{cmp},\{K,V\}2}^{(g)}\,\text{SiLU}(W_{\text{cmp},\{K,V\}1}^{(g)} z)$ with intra-block slot embeddings $E_{\text{intra},\{K,V\}}^{(g)} \in \mathbb{R}^{64 \times 128}$:

$$\bar{K}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\!\left(\tilde{K}_{n,i}^{(g)} + E_{\text{intra},K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(V_{n,i}^{(g)} + \phi_V^{(g)}\!\left(V_{n,i}^{(g)} + E_{\text{intra},V,i}^{(g)}\right)\right)$$

2. **Stage 2 — Parameter-Free Dyadic $2^m$ Pyramid & Active-Budget Conservation**: Bounded by the adaptive slot cap $C_{\max}(B_{\text{eff}}) \in \{64, 128, 512, 1024\}$ with $C_{\text{eff}} = \min(\lceil N/64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}})$, base summaries merge with **zero extra learned parameters** into dyadic super-blocks of span $B_{\text{bg}} = 64 \cdot 2^m$ where $m = \max(0, \lceil \log_2(N / (64 \cdot C_{\text{eff}})) \rceil)$ and $N_{\text{bg}} = \lceil N / B_{\text{bg}} \rceil \le C_{\text{eff}}$, preventing summary slots from ever starving exact `P = 16` pages:

$$\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{K}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{V}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{slc,dyn}} + N_{\text{bg}} \le B_{\text{eff}}$$

3. **Stage 3 — Disjoint Remainder Count $n_{\text{rem}}$ & $+\ln(n_{\text{rem}})$ Zero-Double-Counting Mass Bias**: Over the physical pages $\mathcal{P}_b$ inside super-block $b$, pages already selected in $\mathcal{S}_{t,g}$ are excluded from $n_{\text{rem},t,b}^{(g)}$ (zero double-counting) and any block overlapping or succeeding the active prefill query tile start $t_{\text{start}}$ is masked out (zero future leakage), scoring only $n_{\text{rem},t,b}^{(g)} > 0$ blocks with exact log-mass bias $+\ln(n_{\text{rem},t,b}^{(g)})$:

$$n_{\text{rem},t,b}^{(g)} = \mathbb{I}\!\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} \text{valid\_tok}(p), \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \dfrac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\!\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}$$

$$L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}}-1} \exp\!\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\!\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}$$

4. **Stage 4 — Calibrated Pre-Gate `Online-LSE` Partition Merge & Runtime `1|0` Switch**: Combining exact selected-page attention $(u_{\text{slc},t}^{(h)}, L_{\text{slc},t}^{(h)})$ with horizon-remainder scaling $\gamma_{\text{rem},t}^{(g)} = \min(1, B_{\text{slc}} / \max(1, N_{\text{rem},t}^{(g)}))$ and per-head query-gate calibration $\psi_{t,h} = \delta_h + \langle w_{\psi,h}, [\tilde{q}_{t,h}; g_{t,h}] \rangle$ fuses both partitions in $O(1)$ register space **strictly before** frozen multiplicative gating $g_{t,h} = \sigma(\text{gate\_proj}(h_t))$ and $o_{\text{proj}}$:

$$\lambda_{\text{bg},t}^{(h)} = \sigma\!\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right), \qquad u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)}\, u_{\text{bg},t}^{(h)}, \qquad y_t = W_O\,\text{concat}_{h=0}^{31}\!\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)$$

Setting `MUSE_SPARSE_BACKGROUND_SUMMARY=0` on the identical `68.38 MiB` checkpoint forces $N_{\text{bg}} = 0$ and $\lambda_{\text{bg},t}^{(h)} \equiv 0$ ($u_{\text{fused},t}^{(h)} \equiv u_{\text{slc},t}^{(h)}$), routing `100%` of $B_{\text{eff}}$ to exact `P = 16` pages.

---

## 2. End-to-End Speed (`1k–256k`), `39-SWA` Breakdown, & Quantized Benchmarks

![All-Linear 1k-256k End-to-End Speed and 39-SWA Breakdown with ±1σ Error Bars](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **Proportional Linear-X (`0→256k` / `0→128k`) Visual Comparison**: [`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) — companion all-linear X & Y view showing `≥64k` spans `75%` of the `0–256k` token axis (`O(N)` rays vs. `O(N²)` parabolas).

![NoPE-Indexer Quantized Hero Benchmarks with ±1σ Error Bars](assets/nope_indexer_quantized_hero.png)

**Controlled Comparison & Fairness**: Both 4-bit engines loaded the **identical `68.38 MiB` `FP8` `NoPE-Indexer` checkpoint** (`0` retraining steps, identical unpacked `FP32` compute), **identical uncompressed `BF16` Main Attention KV Caches** (`1,664 MiB @ 128k`, `3,328 MiB @ 256k`, plus `78 MiB` bounded `SWA-2048`), and **identical `72 B/vec` (`58.5 MiB @ 128k`) `4-Bit Index Caches`** (`FP4` on `NVFP4` vs. `INT4` on `GGUF Q4_K_M`). Every speed, throughput, TPS, and layer-breakdown panel uses a **strictly linear Y-axis** (zero `log10` distortion) with **`±1σ` standard error (SE)** bars and exact sample sizes (`n=...`).

- **`1k → 256k` End-to-End `TTFT` & `Prefilling Throughput` (Linear Y, Top Panels A & B)**:
  - **Production `vLLM V1 + FULL CUDAGraph` (`NVFP4`, `0%` prefix cache)**: `Full Attention` prefill throughput collapses **`-64.6%`** from `11,238 tok/s` (`4k`) to `3,977 tok/s` (`256k`), pushing `256k` TTFT to **`65.9 ± 0.10 s`**. `NoPE-Indexer` locks onto a flat `O(N)` plateau (`7,765–8,757 tok/s` at `256k`), slashing `256k` TTFT to **`33.8 ± 0.08 s` (`4k` default, `1.95×`)**, **`30.9 ± 0.06 s` (`4k BG OFF`, `2.13×`)**, and **`29.9 ± 0.13 s` (`1k BG OFF`, `2.20×`)** — saving **`32.2–36.0 s`** per request.
  - **`GGUF Q4_K_M` Static-KV + 52-Layer `CUDAGraph` (`1k → 256k`, Peak `21.66 GiB`)**: `Full Attention` prefill drops **`-31.5%`** (`3,567 → 2,444 tok/s`, **`107.2 ± 0.06 s`** TTFT @ `256k`). `NoPE-Indexer` holds flat at **`3,298–3,369 tok/s`**, cutting `256k` TTFT to **`79.5 ± 0.02 s` (`4k` default, `1.35×`)**, **`78.9 ± 0.00 s` (`4k BG OFF`, `1.36×`)**, and **`77.8 ± 0.01 s` (`1k BG OFF`, `1.38×`)** — saving **`27.7–29.4 s`** per request while fitting all `256k` tokens within **`21.27–21.66 GiB`** VRAM.
- **`1k → 256k` End-to-End `CUDAGraph Decode TPS` (Linear Y, Panels C1 & C2)**:
  - **Single-Stream `c=1` (`vLLM NVFP4` & `GGUF Q4_K_M`)**: Both engines exhibit the exact `1k → 2k` step (`75.1 → 68.8 tok/s` on `vLLM`; `56.1 → 55.0 tok/s` on `GGUF Q4_K_M`) where the **39 local `SWA-2048` layers** saturate their `2,048`-token window (`78 MiB` fixed KV). Beyond `2k`, `Full Attention` degrades steadily as 13-Global `BF16` KV bandwidth grows (`68.8 → 58.3 tok/s` on `vLLM`; `55.0 → 49.1 tok/s` on `GGUF Q4_K_M`), whereas fused 4-bit `NoPE-Indexer` inside `CUDAGraph` overtakes `Full` from `64k` (`vLLM`) / `128k` (`GGUF`) onward — delivering **`63.8–64.8 tok/s` (`+9.4%..+11.1%`) on `vLLM`** and **`51.8–52.2 tok/s` (`+5.5%..+6.3%`) on `GGUF Q4_K_M`** at `256k`.
  - **Multi-Stream Concurrent (`vLLM` `c=4` & `c=2`)**: At `256k` total resident KV, `NoPE-Indexer` outperforms `Full Attention` across concurrent streams: **`243.2–247.4 vs. 234.4 tok/s` (`+3.7%..+5.5%`) at `64k (c=4)`** and **`123.4–125.8 vs. 118.1 tok/s` (`+4.5%..+6.5%`) at `128k (c=2)`** while also cutting concurrent TTFT from `34.0 s` to `22.3–25.9 s`.
- **`39-Layer SWA-2048` vs. `13-Layer Global` vs. `52-Layer Dense MLP` Breakdown (`1k → 128k`, Panels D1 & D2)**:
  - Across `1k → 128k`, all **39 `SWA-2048` layers** scale strictly linearly (`86.7 ms → 5.68 s` on `NVFP4`, `85.0 ms → 5.97 s` on `GGUF Q4_K_M`). Meanwhile, just **13 Global Full-Attention layers** start below `1/3` of `39-SWA` at `1k` (`24.1 ms`, `11.7%` vs. `41.8%`), **tie all 39 SWA layers at `64k` (`2.83 s` vs. `2.83 s`, `26.8%` each)**, and overtake **both `39-SWA` (`22.4%`) and `52-MLP` (`38.5%`)** to become the `#1` cost at `128k` (`9.95 s`, **`39.2%`**).
  - `NoPE-Indexer` cuts `13-Global` time by **`2.63×–3.63×` on `NVFP4` (`9.95 s → 3.79 s / 3.27 s / 2.74 s`)** and **`2.69×–3.57×` on `GGUF Q4_K_M` (`10.04 s → 3.74 s / 3.33 s / 2.81 s`)**, restoring all 13 Global layers below `39-SWA`. Panel D2 also explains the engine speedup gap via Amdahl's Law: Blackwell hardware `W4A4` `NVFP4` keeps `52-MLP` at **`38.5%`** (`128k` Full, `51.0%–53.9%` Sparse), whereas software-dequantized `GGUF Q4_K_M` spends **`65.0%`** (`75.5%–77.3%` Sparse) in `52-MLP` (and `32–38%` `SWA-39`, `46–55%` `MLP-52`, `11–18%` `Global-13` in uncompiled eager decode before `CUDAGraph` removes host dispatch).
- **Horizontal Accuracy Parity vs. `BF16 Full Attention` Reference (Panel B, `±1σ` SE)**:
  - **`MLCR 94.4k` (`n=28`, binomial `SE ≈ ±7.8%–8.5%`)**: `BF16 Full` `78.6 ± 7.8%` vs. `NVFP4 4k` **`75.0 ± 8.2%`** (`Full 71.4 ± 8.5%`) and `GGUF Q4_K_M 4k` **`71.4 ± 8.5%`** (`Full 71.4 ± 8.5%`).
  - **`MMMU Pro` (`n=60`, binomial `SE ≈ ±5.8%–6.3%`)**: `BF16 Full` `61.7 ± 6.3%` vs. `NVFP4 4k` **`63.3 ± 6.2%`** (`Full 65.0 ± 6.2%`) and `GGUF Q4_K_M 4k` **`71.7 ± 5.8%`** (`Full 71.7 ± 5.8%`).
  - **`ScreenSpot-Pro` (`n=48`, binomial `SE ≈ ±6.7%–7.0%`)**: `BF16 Full` `62.5 ± 7.0%` vs. `NVFP4 4k` **`64.6 ± 6.9%`** (`66.7 ± 6.8%` `BG OFF`) and `GGUF Q4_K_M 4k` **`66.7 ± 6.8%`** (`68.8 ± 6.7%` `BG OFF`).
  - **`RULER 128k` (`n=13` subtasks, `±1σ` subtask SEM)**: `BF16 Full` `100.0%` vs. `NVFP4 4k` **`99.2 ± 0.8%`** and `GGUF Q4_K_M 4k` **`96.2 ± 3.9%`** (`100.0%` `BG OFF`), with 4-horizon (`16k–128k`, `n=52`) averages of **`99.0 ± 0.8%`** (`NVFP4 4k`) and **`98.5 ± 1.1%`** (`GGUF Q4_K_M 4k`; `99.4 ± 0.6%` `BG OFF`).
  - **Honest Finite-Sample Variance Interpretation**: On `MMMU Pro` (`n=60`), `ScreenSpot-Pro` (`n=48`), and `MLCR` (`n=28`), every 4-bit quantized and `NoPE-Indexer 4k` score overlaps the `BF16 Full Attention` reference within `±1–1.5σ` (binomial sampling variance + greedy Chain-of-Thought trajectory bifurcation). Rather than claiming 4-bit quantization exceeds `BF16` intelligence, these overlapping `±1σ` intervals establish **statistically indistinguishable parity with `BF16 Full Attention`**.
- **Large-Sample `262,144`-Token `32k` KL Isolates Backbone Quantization Physics (Panel C2)**: Measured over `n=8` held-out `32k` trajectories (`262,144` token positions across 4 families), `GGUF Q4_K_M`'s dense quantization floor against `BF16 Full` is **`0.0556 ± 0.0290`** — **`3.10×` lower** than `NVFP4`'s **`0.1724 ± 0.1490`**, and its intra-backbone `NoPE-Indexer` KL stays **`0.0174` at `4k` / `0.0538` at `1k`** (`2.0×–5.2×` lower than `NVFP4`'s `0.0425` / `0.0896`). Because both backbones share identical `BF16` main KV, identical `72 B/vec` 4-bit index caches, and the identical indexer checkpoint, this gap cleanly isolates **`W4A16 + Q6_K`** smooth activations vs. **`W4A4`** dynamic 4-bit MLP activation quantization.
- **Extreme `1k` (`1,024` Budget) — `Background Summary ON` vs. `OFF` (Panel D)**: Toggling `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` on the same checkpoint reveals a clear operating tradeoff at `128×` compression (`1,024` tokens): **`ON`** cuts `32k` diffuse-document aggregation KL by **`-3.1%` on `NVFP4` (`0.1214` vs. `0.1253`)** and **`-8.7%` on `GGUF Q4_K_M` (`0.0772` vs. `0.0846`)** while aiding holistic reasoning (`MMMU Pro @ 1k`: `65.0%` vs. `61.7%` on `NVFP4`; `66.7%` vs. `65.0%` on `GGUF Q4_K_M`), whereas **`OFF`** hands `100%` of the `1,024` budget to exact `16`-token pages — accelerating `256k` `vLLM` TTFT to **`2.20×`** (`128k` Global-13 to **`3.63×`**) and lifting sharp UI/retrieval grounding (`ScreenSpot-Pro @ 1k`: `64.6%` vs. `60.4%` on both backbones; `RULER 4-Len`: `93.7 ± 3.0%` vs. `91.5 ± 3.5%` on `NVFP4`).

---

## 3. Quickstart: One-Click Multimodal vLLM Docker Serving

Deploy Meta's read-only `Muse-Glimmer-1.5-30B-NVFP4` checkpoint with `NoPE-Indexer` enabled across both **Vision + Text** (`LANGUAGE_MODEL_ONLY=0` default) via Docker Compose:

```bash
cp .env.example .env
# Edit MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 in .env, then launch:
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **Default Settings**: `MUSE_SPARSE_MODE=nope_indexer`, `MUSE_SPARSE_BUDGET=4096`, `MUSE_SPARSE_BACKGROUND_SUMMARY=1`, `MUSE_SPARSE_INDEX_CACHE=fp4`, `LANGUAGE_MODEL_ONLY=0`, `LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`.
- **Extreme `1k` Budget (`Background Summary OFF`)**: Override `MUSE_SPARSE_BUDGET=1024 MUSE_SPARSE_BACKGROUND_SUMMARY=0 docker compose up -d`.
- **Optional Text-Only Mode**: Set `LANGUAGE_MODEL_ONLY=1` to skip loading the `1.8B ViT-G/14` vision tower.
- **Verify Live Endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, Needle & Multimodal)**:

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

Full 19-variable Docker & serving reference: [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md).

---

## 4. One-Click Community Quantized GGUF Fusion, BF16 Packaging & GGUF v3 Export

### Option A: One-Click Fusion with Pre-Quantized Community GGUFs (`inject-gguf` — Zero `BF16` Required, Zero Re-Quantization)

Because `NoPE-Indexer` keeps **100% of the `30.5B` language backbone strictly frozen**, you do **not** need the `61 GB` `BF16` checkpoint—and never need to dequantize or re-quantize—to pair `NoPE-Indexer` with high-craft community quantizations (`GSQ-RCO-IQ3_S`, Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`, `Q4_K_M`, `MXFP4`, single `.gguf` or multi-shard split `*-00001-of-0000N.gguf`). The `inject-gguf` subcommand in [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) streams every base quantized tensor **100% bit-for-bit identically** (`< 128 MiB` host RAM, preserving all official `0..39` and custom `ggml_type` blocks, `imatrix` / tokenizer metadata, and auto-detected `general.architecture`) while appending the 13-layer `NoPE-Indexer` tensors (`+127.4 MiB` in default `f16`, `+67.7 MiB` with `--indexer-type q8_0`, plus optional `+4.3 MiB` `--include-background-summary`):

```bash
# 1. Fuse NoPE-Indexer directly into any single-file community quantized GGUF (zero BF16, zero re-quant):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. Fuse into a multi-shard split community GGUF (auto-discovers shards 1..N; optional Q8_0 + Background Summary):
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. Inspect backbone quantization histogram + injected NoPE-Indexer metadata & tensors:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### Option B: Frozen BF16 Packaging & Direct GGUF v3 Export (`merge-bf16` / `export-gguf`)

When starting from a HuggingFace `BF16` directory, zero-copy link the strictly read-only base shards alongside the 13-layer `NoPE-Indexer` companion shard (`model-sparse-indexer.safetensors`) and stream standards-compliant **`GGUF v3`** binaries (`blk.{bid}.indexer.*` + `{arch}.attention.indexer.*` metadata):

```bash
# 1. Zero-copy package frozen BF16 base shards + NoPE-Indexer companion shard:
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. Export full streaming GGUF v3 binary (or compact standalone indexer GGUF v3):
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. Validate GGUF v3 header, alignment, metadata, and indexer tensor specs:
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

- **GGUF Runtime Note**: All `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` benchmarks reported above were executed on our bit-exact PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` engine ([`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)), constructed in-memory from the read-only official Meta `BF16` checkpoint (since Meta published only `BF16` and `NVFP4`), alongside our verified `GGUF v3` binary exporter above; upstream `llama.cpp` C++ does not yet include native `Muse-Glimmer-1.5` architecture support.

---

## 5. Repository Layout & Bundled Weights

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) & [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json): Bundled `68.38 MiB` `FP8`-packed 13-layer `NoPE-Indexer` weights & SHA-256 manifest.
- `src/muse_sparse/`: Active `NoPE-Indexer` package (`attention/nope_indexer.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `replay/train_nope_indexer.py`, `eval/nope_indexer_quantized_suite.py`).
- `scripts/` & `docker/`: Chart renderer ([`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)), `BF16 / GGUF v3` exporter ([`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)), Docker launcher ([`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)), and OpenAI API verifier ([`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)).
- `reports/` & `results/`: Complete quantitative reports ([`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)) and raw benchmark JSONs ([`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)).
- `tests/`: Automated CPU-safe unit, serving/Docker, hygiene/zero-leak, and multilingual README verification tests (`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`).
- *Historical note*: Earlier exploratory sparse-attention prototypes and negative-result analyses are preserved for reference in [`archive/README.md`](archive/README.md).

---

## 6. License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`; upstream specification at [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)) — see [`LICENSE`](LICENSE) for full terms. Meta's base `Muse-Glimmer-1.5-30B` checkpoints remain strictly read-only and governed by Meta's upstream model license.
