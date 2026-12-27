# Architecture Synthesis & Design Specification: Mature Sparse Attention Selection and Extreme Top-K (`16k → 8k → 4k → 2k`) for `Muse-Glimmer-1.5-30B-NVFP4`

## 1. Executive Decision Summary

This document synthesizes the [NVFP4 Checkpoint & Blackwell Environment Probe](t1_nvfp4_and_env_probe.md), the [Block-Sparse & Page-Sparse KV-Selection Survey](t2a_block_and_kv_sparse_survey.md), and the [Trainable Sparse Routing & NVFP4 Execution Survey](t2b_learned_sparse_and_nvfp4_runtime_survey.md) into a single, mathematically and systems-verified **Dual-Mode Sparse Attention & Self-Replay Alignment Specification** (machine-readable companion: [`configs/selected_architecture_spec.json`](../configs/selected_architecture_spec.json)).

### Architectural Decisions Locked

1. **Scope Invariant (13 Global NoPE Layers Only)**: All 39 `sliding_attention` (`window = 2048`, `RoPE theta = 500,000`, `78.0 MiB` fixed BF16 KV cache) layers remain **100% untouched**. All sparse routing, hierarchical paging, and self-replay alignment target exclusively the **13 Global NoPE layers** (`l ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}`), which feature `rope_theta = 0` (`position_embeddings = None`), `32 Q : 2 KV` (`16:1` GQA, `26` Global KV heads across the entire 30B model), `head_dim = 128`, parameter-free `qk_norm` (`qk_scale_factor = 3.87`, bounded pre-softmax logits $s_{t,j}^{(h)} \in [-43.784, +43.784]$), post-attention sigmoid gating (`self_attn.gate_proj`), `post_attention_layernorm` (`MuseGlimmerTextCenteredRMSNorm`, $\varepsilon = 10^{-8}$), and pre-scaled tanh softcapped logits ($20.0 \cdot \tanh(0.19611613513818404 \cdot W_{\text{lm}} h_t / 20.0)$).
2. **Dual-Mode Mature-Reuse Architecture Built Over One Unified `page_size = 16` Paged KV Store**:
   - **Router-Free `Quest-Calibrated` & `Quest-Free` Modes (Training-Free + Lightweight Self-Replay Head Calibration)**: **NoPE Gate-Weighted Quest / LServe (`page_size = 16` decode) + XAttention (`B = 64` prefill)**, with `Loki` (closed-form NoPE Key PCA) as a zero-SGD control. Exploits NoPE's exact position-invariant min-max bounding box (`0%` RoPE phase inflation), aggregates the 16 Q heads per KV head via **Gate-Weighted Anchor-Normalized Softmax-Margin Max**, and executes independent per-KV-head top-$k$ page tables via `2*B` (`16Q:1KV`) reshape in verified FlashInfer `xqa` (supporting both BF16 and QAT unit-scale NVFP4 KV caches). Lightweight head calibration (`Quest-Calibrated`, `quest_calibrated`) tunes only `416` Q-head retrieval weights $w_{l,h}$ and `416` remainder offsets $\delta_{l,h}$, while `Quest-Free` (`quest_free`) uses zero parameters.
   - **Learned-Router Primary Architecture (`H-NSAR`, `hnsar`)**: **Hybrid NoPE Sparse Attention Retrofit (`6.29M` trainable parameters = `0.021%` of 30B = `12.58 MiB` BF16; frozen NVFP4 backbone)**. Combines:
     1. **`slc` Fine Selection Branch**: Driven by a post-`qk_norm` **SeerAttention-R GQA-grouped `AttnGate`** (`[Max64, Min64, Avg64]` K cache, `d_g = 64`, `6.5 MiB` at `128k`), executing contiguous `4 × 16` pages (`64-token block routing`, `B = 64`) at `16k` and **hierarchical `16-token sub-page routing` (`P = 16`)** at `≤ 8k` (`8k / 4k / 2k`) to preserve `4×` more disjoint single-token needle sites inside FlashInfer `xqa`.
     2. **`cmp` Coarse Summary Branch**: Retrofitted **2-branch NSA + InfLLM-v2** (dropping NSA's redundant 3rd sliding-window branch because `39 / 52` layers already run RoPE `SWA-2048`), warm-started at step 0 via **unnormalized block mean-pooling** (matching Jensen's exact logit-mean bound on $\mathbb{S}^{127}(\sqrt{128})$) + learnable intra-block NoPE position embeddings $E_{\text{intra},K/V} \in \mathbb{R}^{2 \times 64 \times 128}$ + DMA-inspired V-salience intra-block weights + zero-init residual SiLU MLP, scaled to arbitrary context lengths up to `1M` tokens via a **dyadic $2^m$ pyramid** so `cmp` never exceeds `25%` of the active budget.
     3. **Exact Convex Online-LSE Partition Merge (Pre-`gate_proj`)**: Fuses `slc` and `cmp` using their exact log-sum-exp partition functions ($L_{\text{slc}}^{(h)}, L_{\text{cmp}}^{(h)}$), strict **zero double-counting** ($\log n_b^{\text{rem}}$ multiplicity weighting, $-\infty$ masking on fully selected blocks), and a learned query+gate-conditioned log-calibration $\psi_{l,h}(\tilde{q}_t^{(h)}, g_t^{(h)})$. This simultaneously prevents background leakage on sharp needles, restores the missing softmax denominator on diffuse tasks, and preserves per-head norm balance before `gate_proj → o_proj → post_attention_layernorm`.
   - **Optional Blackwell Token-Level FP4 Indexer Upgrade**: `vllm 0.28.0` ships **`sm120_fp4_mqa_logits.cuh`** (DeepSeek-V3.2 DSA NVFP4 Lightning Indexer hardcoded for `head_dim = 128`). If `P = 16` sub-page routing + end-to-end logit distillation trails Dense by `>2.0%` on single-token multi-needle retrieval at `< 2,048` tokens, this hardware-native FP4 indexer provides a direct token-level upgrade path.
3. **Zero-Install `Python 3.14 / PyTorch + CUDA 13.2` NVFP4 Execution & Self-Replay Alignment Engine (`14.594 GiB` VRAM)**:
   - Uses direct PyTorch `MuseGlimmerTextModel` backed by precompiled `vllm._custom_ops` **`CutlassNvFp4LinearKernel`** (`W4A4` MLP, `1,489 TFLOPS`) + **`MarlinNvFp4LinearKernel`** (`W4A16` Attn/LM-Head, `242.5 TFLOPS`, `0.0254 ms` `M=1` decode) + **`NVFP4NormedEmbedding`** (`721.4 MiB`) + **4,096-row chunked-dequant `torch.autograd.Function`** (`<25 MiB` transient buffer, zero BF16 weight copies).
   - Pairs with an optional **~35-line in-process `vllm 0.28.0` W4A16_NVFP4 embedding plugin** (`has_vision=False`) for high-throughput **Self-Replay Trajectory Generation** (`zero external datasets`), followed by **Router Gate Warmup** (GQA `B=64` Block-KL, zero NVFP4 backward, `~25 min`) → **Coarse-Summary Merge Alignment** (Layerwise post-`o_proj` + `post_attention_layernorm` MSE/Cosine, `~45 min`) → **End-to-End Logit Distillation** (Chunked-vocab softcapped logit KL at $T_{\text{cap}} = 20.0$ + `30%` on-policy GKD rollouts, `~90 min`).

---

## 2. Unified Ranked Comparison of All 15 Surveyed Mature Sparse Designs

All 15 mature sparse attention methods surveyed in our technical surveys are evaluated below against `Muse-Glimmer-1.5-30B-NVFP4`'s five binding constraints: **(1) NoPE + `qk_norm(3.87)` + `gate_proj` fit**, **(2) `32Q:2KV` (`16:1` GQA) hardware/recall fit**, **(3) RTX 5090 (`sm_120`, `Python 3.14 / PyTorch + CUDA 13.2`) prefill + decode speed**, **(4) Self-replay alignment efficiency**, and **(5) Extreme budget fidelity across `16k → 8k → 4k → 2k` & `top 1%–2%`**.

| Rank | Mature Method / Family | Mode & Granularity | NoPE + `qk_norm(3.87)` Fit | `32Q:2KV` (`16:1` GQA) Fit | `sm_120` Prefill + Decode Speed | Self-Replay Sample Efficiency | `16k → 8k → 4k → 2k` Fidelity | Score (/10) | Architecture Decision |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **1** | **H-NSAR Hybrid** *(SeerAttention-R + 2-Br NSA/InfLLM-v2 + Quest-16)* | Aligned; `B=64` + `P=16` `slc` & dyadic `cmp` | **5.0/5** (exact Jensen + NoPE `E_intra` + `P=16` bounds) | **5.0/5** (group-shared + `2*B` indep. KV heads) | **4.8/5** (BSR/Flex + `xqa` BF16/NVFP4) | **4.6/5** (`6.29M` params; `~2.7h` pipeline) | **5.0 / 4.9 / 4.6 / 4.0** | **9.5** | **PRIMARY LEARNED MODE (`hnsar`)** |
| **2** | **LServe** ([MLSys'25](https://arxiv.org/abs/2502.14866), `omniserve`) | Training-free/cal.; hierarchical `P=16` + 4b KV | **5.0/5** (exact NoPE sub-page bounds) | **4.5/5** *(must disable 50% KV-head eviction)* | **4.9/5** (`xqa` NVFP4 + BSR/Flex) | **4.8/5** (0 or `832` weights) | **4.9 / 4.6 / 4.1 / 3.0** | **8.9** | **ROUTER-FREE UNIFIED SERVING BLUEPRINT** |
| **3** | **Quest** ([ICML'24](https://arxiv.org/abs/2406.10774), `mit-han-lab/Quest`) | Training-free/cal.; `P=16` min-max decode | **5.0/5** (zero RoPE rotation inflation!) | **4.6/5** (gate/margin max + `2*B` `xqa`) | **4.8/5** (decode only; pairs w/ XAttn) | **4.8/5** (0 or `832` weights) | **4.9 / 4.6 / 4.1 / 3.0** | **8.7** | **ROUTER-FREE DECODE & `P=16` SUB-PAGE REFINER** |
| **4** | **SeerAttention / SeerAttention-R** ([2410.13276](https://arxiv.org/abs/2410.13276), [2506.08889](https://arxiv.org/abs/2506.08889)) | Self-distilled `AttnGate`; `B=64` `[Max,Min,Avg]` | **4.9/5** (stationary post-`qk_norm` pool) | **4.9/5** (native 16-Q group-max) | **4.7/5** (`6.5 MiB` cache; BSR/Flex/`xqa`) | **4.9/5** (`10–25M` tok, zero NVFP4 bwd) | **4.9 / 4.6 / 3.8 / 2.8** *(diffuse cliff)* | **8.6** | **LEARNED ROUTER CORE IN H-NSAR** |
| **5** | **DeepSeek NSA + InfLLM-v2** ([2502.11089](https://arxiv.org/abs/2502.11089), [2509.24663](https://arxiv.org/abs/2509.24663)) | Aligned 2-branch `cmp` + `slc`; identity warm-start | **4.7/5** (needs `E_intra`; drop redundant `win`) | **5.0/5** (built specifically for `16:1` GQA) | **4.6/5** (Triton/Flex + `xqa`) | **4.3/5** (`30–50M` tok w/ warm-start) | **5.0 / 4.8 / 4.5 / 3.8** | **8.5** | **COARSE `cmp` CORE IN H-NSAR** |
| **6** | **XAttention** ([ICML'25](https://arxiv.org/abs/2503.16428), `x-attention`) | Training-free prefill; `B=64` antidiag `S=8/16` | **4.5/5** (hits every NoPE vertical & slash) | **4.5/5** (`[2, MB, NB]` group mask) | **4.7/5** (`6.25–12.5%` score cost; prefill only) | **4.7/5** (0 or $\tau$ cal.) | **4.8 / 4.4 / 3.9 / 2.9** | **8.3** | **ROUTER-FREE PREFILL PARTNER** |
| **7** | **DeepSeek-V3.2 DSA FP4 Indexer** ([2512.02556](https://arxiv.org/abs/2512.02556)) | Self-distilled token FP4 ReLU MQA $\to$ page-pool | **4.8/5** (exact `d=128`, NoPE clean) | **4.7/5** (1 MQA indexer / KV head) | **5.0/5** (`sm120_fp4_mqa_logits.cuh` local!) | **4.2/5** (`25–80M` tok KL warmup) | **4.9 / 4.7 / 4.2 / 3.4** *(without `cmp`)* | **8.1** | **OPTIONAL TOKEN-LEVEL FP4 UPGRADE** |
| **8** | **MoBA** ([2502.13189](https://arxiv.org/abs/2502.13189), `MoonshotAI/MoBA`) | Aligned block routing (`B=64..128`); `varlen` + LSE | **2.0/5 frozen / 4.0/5 aligned** ($1/B$ needle cancel) | **3.5/5** (must group-reduce to avoid `16×` KV) | **3.5/5** (`flash_attn_varlen` prefill; poor decode) | **3.2/5** (needs full/adapter alignment) | **4.5 / 3.8 / 3.0 / 2.0** *(aligned)* | **6.4** | **SECONDARY LEARNED ALTERNATIVE** |
| **9** | **Loki** ([2406.02542](https://arxiv.org/abs/2406.02542)) | Zero-SGD PCA (`d=32`) key subspace | **4.2/5** (stationary NoPE covariance) | **3.4/5** (token-level needs page pooling) | **3.4/5** (`130 MiB` aux or rotated K) | **4.9/5** (`1M` tok SVD, zero SGD) | **4.2 / 3.5 / 2.7 / 1.9** | **5.8** | **ZERO-SGD CONTROL BASELINE** |
| **10** | **HashAttention (`USA-Net`)** ([2412.14468](https://arxiv.org/abs/2412.14468)) | Self-distilled 32-bit binary hash MLP | **4.2/5** (clean NoPE hashing) | **2.8/5** (per-Q token gather fragments GQA) | **2.8/5** (INT32 `popcount` vs `1.49-PFLOPS` FP4) | **4.1/5** (`20–60M` tok aux CE) | **4.6 / 4.1 / 3.4 / 2.5** | **5.5** | **SUPERSEDED BY DSA/ATTNGATE** |
| **11** | **DMA** ([2508.02124](https://arxiv.org/abs/2508.02124), `flash-dmattn`) | Trainable $M = f(V)$ dynamic mask | **3.0/5** (query-agnostic $V$-salience) | **4.0/5** (GQA union skip) | **3.3/5** (Hopper/Ampere CUDA rebuild) | **3.0/5** (`50–150M` tok e2e grad) | **4.0 / 3.2 / 2.4 / 1.6** | **5.1** | **BORROW V-SALIENCE ONLY** |
| **12** | **MInference 1.0 / 2.0** ([NeurIPS'24](https://arxiv.org/abs/2407.02490)) | Calibrated A-shape / Vertical-Slash prefill | **2.5/5** (slash redundant w/ SWA-39; `last_q=64` blind) | **2.2/5** (per-Q-head gather breaks `16:1` GQA) | **2.8/5** (uninstalled; prefill only) | **4.0/5** (offline calibration) | **4.2 / 3.4 / 2.5 / 1.8** | **4.6** | **SUPERSEDED BY XATTENTION** |
| **13** | **SpargeAttn** ([ICML'25](https://arxiv.org/abs/2502.18137)) | Threshold self-sim + online PV-skip prefill | **3.5/5** (good guard; $\beta=43.78$ aids PV-skip) | **3.2/5** (per-head PV skip; `nvfp4_attn` MHA-only) | **2.6/5** (uninstalled; `30–60%` density on text) | **4.0/5** (threshold search) | **Fails fixed `16k/8k/4k` cap** | **4.3** | **INCOMPATIBLE W/ `1–2%` CAP** |
| **14** | **DuoAttention / RazorAttention** ([ICLR'25](https://arxiv.org/abs/2410.10819), [2407.15891](https://arxiv.org/abs/2407.15891)) | Static whole-KV-head eviction + comp. tok | **1.5/5 KV** (mean comp. collapses) / **4.0/5 Q** | **1.0/5 KV** (`2` KV heads $\Rightarrow 97.2\%$ overlap) | **3.5/5** (standard kernels) | **4.0/5** (passkey $L_1$ / echo probe) | **Fails `O(N)` surviving heads** | **3.0** | **REJECT STANDALONE; REUSE $w_{l,h}$ ONLY** |
| **15** | **MagicPIG** ([2410.16179](https://arxiv.org/abs/2410.16179)) | CPU-offloaded SimHash LSH sampling | **3.0/5** (importance sampling unbiased) | **2.0/5** (per-Q CPU hash lookups) | **1.5/5** (PCIe sync vs `0.46 GiB` NVFP4 KV!) | **1.0/5** (no alignment path) | **3.5 / 2.8 / 2.0 / 1.5** | **2.4** | **REJECT** |

### Why No Single Unmodified Literature Design Suffices Alone

- **Training-Free Top-K Alone (`Quest` / `LServe` / `XAttention`)** is **near-lossless at `16k`** and strong on sharp needles at `8k`, because NoPE makes 16-token key bounding boxes exact and full recallable KV fits comfortably on RTX 5090 (`1.625 GiB` BF16 / `0.457 GiB` NVFP4 at `128k`). However, at **`4,096` and `2,048` tokens**, pure hard dropping discards `96.9%–98.4%` of a `128k` context without any coarse fallback, causing **(i) diffuse-context gist loss**, **(ii) softmax denominator underestimation** ($\tilde{Z}_t < Z_t$), and **(iii) 16:1 GQA head competition** across the 16 query heads sharing each KV head.
- **Vanilla Self-Distilled `SeerAttention-R`** fixes learned block ranking (`block_size = 64`), **but** still drops `100%` of unselected blocks (failing diffuse tasks at `4k`) and loses `4×` needle-slot count compared to `page_size = 16` when constrained to `40` dynamic blocks at `4k`.
- **Vanilla `DeepSeek NSA`** fixes diffuse-context loss via its `cmp` summary branch, **but** (a) carries an unnecessary 3rd sliding-window branch redundant with Muse-Glimmer's 39 RoPE `SWA-2048` layers, (b) its fixed-stride `cmp` branch ($N/64$ tokens) **violates the `4k`/`8k` active token cap at `256k–1M` contexts**, and (c) its unconstrained additive gate $g_{\text{slc}} u_{\text{slc}} + g_{\text{cmp}} u_{\text{cmp}}$ leaks background noise into sharp needle heads and perturbs relative head norms entering `gate_proj → o_proj → post_attention_layernorm`.
- **`H-NSAR` resolves all three gaps cleanly** by uniting `SeerAttention-R`, `InfLLM-v2`/`NSA` 2-branch dyadic `cmp`, `Quest/LServe` `P=16` sub-page refinement, and **Convex Online-LSE Partition Merge** over the exact same FlashInfer `xqa` / `BlockSparseAttentionWrapper` / `FlexAttention` kernel stack!

---

## 3. Exact Mathematical & Architectural Specification

### 3.1 Exact `MuseGlimmerTextDecoderLayer` Forward Invariants (Global NoPE Layer $l \in \{3, 7, \dots, 51\}$)

Verified directly against `modeling_muse_glimmer.py` (`transformers 5.16.1`) and `Muse-Glimmer-1.5-30B-NVFP4/config.json`:

$$x_t = \mathrm{CenteredRMSNorm}\!\left(h_t^{(l),\text{in}};\; w_{\text{in}}^{(l)},\; \varepsilon = 10^{-5}\right) \in \mathbb{R}^{6656},$$
$$q_t = W_Q x_t \in \mathbb{R}^{32 \times 128}, \quad k_t = W_K x_t \in \mathbb{R}^{2 \times 128}, \quad v_t = W_V x_t \in \mathbb{R}^{2 \times 128}, \quad g_t = \sigma(W_{\text{gate}} x_t) \in (0, 1)^{32 \times 128},$$
$$\tilde{q}_t^{(h)} = 3.87 \cdot \mathrm{RMSNorm}_{\text{fp32}}\!\left(q_t^{(h)};\; \varepsilon=10^{-5}\right), \qquad \tilde{k}_t^{(g)} = \mathrm{RMSNorm}_{\text{fp32}}\!\left(k_t^{(g)};\; \varepsilon=10^{-5}\right),$$
$$s_{t,j}^{(h)} = \frac{\langle \tilde{q}_t^{(h)}, \tilde{k}_j^{(g(h))} \rangle}{\sqrt{128}} = 3.87\sqrt{128}\cos\theta_{t,j}^{(h)} \approx 43.784052\cos\theta_{t,j}^{(h)} \in [-43.784, +43.784], \quad g(h) = \lfloor h / 16 \rfloor \in \{0, 1\},$$
$$z_t = \mathrm{concat}_{h=0}^{31}\!\left(u_t^{(h)} \odot g_t^{(h)}\right) \in \mathbb{R}^{4096}, \qquad y_t = W_O z_t \in \mathbb{R}^{6656},$$
$$\Delta h_t^{(l)} = \mathrm{CenteredRMSNorm}\!\left(y_t;\; w_{\text{post\_attn}}^{(l)},\; \varepsilon = 10^{-8}\right), \qquad h_t^{(l),\text{mid}} = h_t^{(l),\text{in}} + \Delta h_t^{(l)}.$$

**Key Architectural Consequence of `post_attention_layernorm`**: Because `CenteredRMSNorm` normalizes $y_t \in \mathbb{R}^{6656}$ before adding to the residual stream, uniform scalar scaling of $y_t$ is invariant, whereas **relative norm distortion across the 32 heads** (e.g., an uncalibrated additive branch inflating head $h_1$ relative to $h_2$) rotates $y_t$ and corrupts $\Delta h_t^{(l)}$. Therefore: (1) sparse branch fusion MUST preserve per-head convex output norm, and (2) coarse-summary merge alignment MUST supervise both $y_t$ and the exact residual update $\Delta h_t^{(l)}$.

---

### 3.2 Hierarchical Page/Block Geometry (`page_size = 16` $\subset$ `block_size = 64` $\subset$ Dyadic `cmp`)

Both `Quest` (`quest_calibrated` / `quest_free`) and `H-NSAR` (`hnsar`) share a **single physical KV cache** with **`P_phys = 16` tokens/page** (BF16 or QAT unit-scale NVFP4 via `flashinfer.nvfp4_kv_quantize`, `global_scale = 1.0`, `block_size = 16`, `float8_e4m3fn` scales):

```text
Physical KV Pages (P = 16) :  [ p=0 ][ p=1 ][ p=2 ][ p=3 ] | [ p=4 ][ p=5 ][ p=6 ][ p=7 ] | ...
                              \___________  _____________/   \___________  _____________/
Coarse Blocks (B = 64)     :       Block b = 0 (4x16)             Block b = 1 (4x16)
                                  AttnGate K_gate[b]             AttnGate K_gate[b]
                                  Base cmp_64 KV[b]              Base cmp_64 KV[b]
                              \____________________________  ____________________________/
Dyadic Pyramid (m = 1, 128):               Super-Block cmp_128[0]  (when N > 64 * B_cmp_cap)
```

- **Independent Per-KV-Head Selection (`2*B` Reshape)**: Because Muse-Glimmer has `32 Q : 2 KV`, reshaping `[B, 32, 128] → [2*B, 16, 128]` with `1 KV head` per batch row preserves exact `group_size = 16` TensorCore MMA packing inside FlashInfer `xqa` while allowing **KV head `0` and KV head `1` to fetch completely independent top-$k$ page tables** $\mathcal{P}_t^{(0)} \ne \mathcal{P}_t^{(1)}$!
- **Quantization-Exact Bounds Under NVFP4 KV**: Whenever runtime NVFP4 KV cache is active, Quest's 16-token bounding boxes $(m_p^{(g)}, M_p^{(g)})$ are computed from **post-NVFP4-dequantized keys** $\tilde{k}_j^{\text{NVFP4}} = \mathrm{dequant}(\mathrm{quant}(\tilde{k}_j))$ at cache-append time, guaranteeing zero quantization bound violation against `xqa`.

---

### 3.3 Router-Free Modes (`Quest-Calibrated` & `Quest-Free`): NoPE Gate-Weighted Quest/LServe + XAttention

- **Prefill (`XAttention`, $B = 64$, stride $S = 16$ at `16k` and $S = 8$ at `8k/4k/2k`)**: Computes $O(N^2/S)$ antidiagonal block logits per Q head, weights per-Q-head block softmax probabilities by block-averaged gate norm $\bar{\gamma}_{q,h} = \frac{1}{64}\sum_{t \in q}\|\sigma(W_{\text{gate},h} x_t)\|_2 / \sqrt{128}$ (and optional calibrated weight $w_{l,h}$), sums over the 16 Q heads in each KV group $g \in \{0, 1\}$, selects top-$K_{\text{blk}}$ blocks (plus pinned anchor blocks), and executes via `FlashInfer BlockSparseAttentionWrapper (64×64, auto/fa2)` or `torch.compile(flex_attention, enable_gqa=True)` while populating the `P = 16` KV cache and `(m_p, M_p)` metadata.
- **Decode (`NoPE Quest/LServe`, $P = 16$)**:
  1. Always retain the fixed anchor page set $\mathcal{A}_t$ (`32` pages = `512` tok: `4` initial sink pages + `28` recent local pages for $B \ge 4096$; `16` pages = `256` tok: `4` sink + `12` local for $B = 2048$).
  2. Compute exact anchor log-partition $l_{t,\mathcal{A}}^{(h)} = \log\sum_{j \in \mathcal{A}_t}\exp(s_{t,j}^{(h)})$ and pre-attention gate norm $\gamma_{t,h} = \|g_t^{(h)}\|_2 / \sqrt{128}$.
  3. Score every non-anchor 16-token page $p$ via exact NoPE channelwise upper bound:
     $$U_p^{(h)}(\tilde{q}_t) = \frac{1}{\sqrt{128}}\sum_{c=0}^{127}\max\!\left(\tilde{q}_{t,c}^{(h)} m_{p,c}^{(g)},\; \tilde{q}_{t,c}^{(h)} M_{p,c}^{(g)}\right).$$
  4. Reduce across the 16 Q heads $h \in \mathcal{G}_g = \{16g, \dots, 16g+15\}$ using **Gate-Weighted Anchor-Normalized Softmax-Margin Max**:
     $$S_p^{\text{Quest},(g)}(x_t) = \max_{h \in \mathcal{G}_g}\!\left(U_p^{(h)}(\tilde{q}_t) - l_{t,\mathcal{A}}^{(h)} + \log\!\left(w_{l,h}\,\gamma_{t,h} + \epsilon\right)\right),$$
     where $w_{l,h} = 1.0$ in `Quest-Free` (`quest_free`) and $w_{l,h} \in [0, 1]$ (`13 × 32 = 416` static weights) in `Quest-Calibrated` (`quest_calibrated`, reusing Q-head retrieval profiling strictly for vote suppression—**never** evicting either Global KV head!).
  5. Gather top-$K_{\text{dyn}}$ pages per KV head via `flashinfer.top_k_page_table_transform` and run `FlashInfer xqa` (`trtllm_batch_decode_with_kv_cache`, `2*B` view). In `Quest-Calibrated`, per-head scalar remainder offset $\delta_{l,h}$ (`416` static weights) corrects denominator shrinkage via $u_t^{(h)} \leftarrow \sigma(L_{\text{slc}}^{(h)} - (\delta_{l,h} + \log n_{\text{rem}}))\, u_{\text{slc}}^{(h)}$.

---

### 3.4 Primary Self-Replay-Aligned Architecture (`H-NSAR`)

#### (1) `slc` Fine Selection Router (`SeerAttention-R AttnGate` + `16-Token Sub-Page Routing` Refinement)

For each 64-token block $b$ and KV head $g \in \{0, 1\}$, construct the stationary post-`qk_norm` key feature vector:
$$\phi_b^{(g)} = \left[\mathrm{MaxPool}_{64}(\tilde{K}_b^{(g)});\; \mathrm{MinPool}_{64}(\tilde{K}_b^{(g)});\; \mathrm{AvgPool}_{64}(\tilde{K}_b^{(g)})\right] \in \mathbb{R}^{384}, \qquad k_b^{\text{gate},(g)} = \phi_b^{(g)} W_{K}^{(l,g)} \in \mathbb{R}^{64},$$
requiring only **`6.5 MiB`** across all 13 Global layers at `128k` context (`52 MiB` at `1M`). For query head $h \in \mathcal{G}_g$ (using unpooled $\tilde{q}_t^{(h)}$ in decode and $\mathrm{AvgPool}_{64}(\tilde{Q}_q^{(h)})$ in prefill):
$$r_{t,b}^{(h)} = \frac{\langle \tilde{q}_t^{(h)} W_Q^{(l,h)},\; k_b^{\text{gate},(g)} \rangle}{\sqrt{64}}, \qquad R_{t,b}^{(g)} = \max_{h \in \mathcal{G}_g}\!\left(r_{t,b}^{(h)} + \log\!\left(w_{l,h}\,\gamma_{t,h} + \epsilon\right)\right).$$

- **Prefill & `16k` Decode (`64-Token Block Routing`, `B = 64` as `4 × 16`)**: Select top-$K_{\text{slc,blk}}$ 64-token blocks per KV head (pinned anchors + top-$K_{\text{slc,blk}}$ dynamic blocks); each block maps to 4 contiguous physical pages `[4b, 4b+1, 4b+2, 4b+3]` in `FlashInfer xqa` (decode) or one `(64, 64)` BSR tile (prefill).
- **`8k / 4k / 2k` Decode (`16-Token Sub-Page Routing`, `P = 16`)**: Combines learned `AttnGate` block features with exact NoPE `Quest` `(m_p, M_p)` 16-token sub-page upper bounds (`zscore(Quest P=16) + 0.35 * zscore(AttnGate)`) and picks the top $K_{\text{slc,page}} = 4 K_{\text{slc,blk}}$ individual 16-token pages (`352` pages at `8k`, `160` pages at `4k`, `80` pages at `2k`)—quadrupling disjoint needle slots within the identical token budget!

#### (2) `cmp` Coarse Compression Branch (Retrofitted 2-Branch NSA + InfLLM-v2 + Dyadic Pyramid)

For each base 64-token block $b$ ($i \in \{0, \dots, 63\}$) and KV head $g \in \{0, 1\}$, we initialize compressed keys and values at **exact InfLLM-v2 identity mean-pooling** with DMA-inspired value-salience intra-block weights $\pi_{b,i}^{(g)}$ and learnable intra-block NoPE position embeddings $E_{\text{intra},K}^{(l,g)}, E_{\text{intra},V}^{(l,g)} \in \mathbb{R}^{64 \times 128}$:
$$\pi_{b,i}^{(g)} = \mathrm{softmax}_{i=0}^{63}\!\left(\langle w_{\text{dma}}^{(l,g)},\; v_{64b+i}^{(g)} \rangle\right) \quad \text{(initialized } w_{\text{dma}} = 0 \Rightarrow \pi_{b,i} = \tfrac{1}{64}\text{)},$$
$$\tilde{k}_b^{\text{cmp},(g)} = \sum_{i=0}^{63} \pi_{b,i}^{(g)}\!\left[\tilde{k}_{64b+i}^{(g)} + W_{\text{cmp},K}^{(2,l,g)}\,\mathrm{SiLU}\!\left(W_{\text{cmp},K}^{(1,l,g)}\left(\tilde{k}_{64b+i}^{(g)} + E_{\text{intra},K,i}^{(l,g)}\right)\right)\right],$$
$$v_b^{\text{cmp},(g)} = \sum_{i=0}^{63} \pi_{b,i}^{(g)}\!\left[v_{64b+i}^{(g)} + W_{\text{cmp},V}^{(2,l,g)}\,\mathrm{SiLU}\!\left(W_{\text{cmp},V}^{(1,l,g)}\left(v_{64b+i}^{(g)} + E_{\text{intra},V,i}^{(l,g)}\right)\right)\right],$$
with $W_{\text{cmp},K}^{(2,l,g)} = 0, W_{\text{cmp},V}^{(2,l,g)} = 0$ at initialization! **Crucially, we do NOT re-apply `RMSNorm` to $\tilde{k}_b^{\text{cmp},(g)}$**: keeping the unnormalized mean key ensures that at initialization $\frac{\langle \tilde{q}_t^{(h)}, \tilde{k}_b^{\text{cmp},(g)} \rangle}{\sqrt{128}} = \frac{1}{64}\sum_{i=0}^{63} s_{t,64b+i}^{(h)}$ satisfies **Jensen's exact cumulant inequality**:
$$\log \sum_{j \in I_b} \exp\!\left(s_{t,j}^{(h)}\right) \;\ge\; \frac{\langle \tilde{q}_t^{(h)}, \bar{k}_b^{(g)} \rangle}{\sqrt{128}} + \log n_b^{\text{rem}},$$
preventing noisy incoherent background blocks from being artificially inflated to norm $\sqrt{128}$ and falsely overpowering fine needle tokens!

**Adaptive Dyadic Pyramid for Arbitrary Context $N \le 1\text{M}$**: Whenever $\lceil N / 64 \rceil > B_{\text{cmp,cap}}$ (e.g., `128k` at $B=4096$ or `256k–1M` at any budget), apply $m = \max\!\left(0, \lceil \log_2(N / (64 \cdot B_{\text{cmp,cap}})) \rceil\right)$ stages of parameter-free 2-to-1 mean pooling over consecutive `cmp_64` vectors ($B_{\text{cmp}} = 64 \cdot 2^m$), guaranteeing $B_{\text{cmp,active}} \le B_{\text{cmp,cap}}$ with 100% global context coverage!

#### (3) Exact Convex Online-LSE Partition Merge & Zero Double-Counting (Pre-`gate_proj`)

Let $\mathcal{S}_t^{(g)}$ be the exact fine token set (`anchor ∪ slc_dynamic`), and for each summary block $b$ of span $B_{\text{cmp}}$, let $n_b^{\text{rem}} = |I_b \setminus \mathcal{S}_t^{(g)}| \in \{0, 16, 32, \dots, B_{\text{cmp}}\}$ be the **exact count of unselected tokens** inside block $b$:

1. **Fine Branch (`slc`)** — returns exact output $u_{\text{slc}}^{(h)}$ and exact log-sum-exp $L_{\text{slc}}^{(h)} = \log \sum_{j \in \mathcal{S}_t^{(g)}} \exp(s_{t,j}^{(h)})$ directly from `xqa` / `BlockSparseAttentionWrapper` / `FlexAttention`.
2. **Coarse Branch (`cmp`) — Strict Disjointness / Zero Double-Counting**:
   $$s_{t,b}^{\text{cmp},(h)} = \begin{cases} -\infty & \text{if } n_b^{\text{rem}} = 0 \quad (\text{block fully covered in } \mathcal{S}_t^{(g)}\text{; zero double-counting!}) \\ \dfrac{\alpha_{l,h}^{\text{cmp}}}{\sqrt{128}} \langle \tilde{q}_t^{(h)}, \tilde{k}_b^{\text{cmp},(g)} \rangle + \log\!\left(n_b^{\text{rem}}\right) & \text{if } n_b^{\text{rem}} > 0 \end{cases}$$
   yielding $L_{\text{cmp}}^{(h)} = \log \sum_{b: n_b^{\text{rem}} > 0} \exp(s_{t,b}^{\text{cmp},(h)})$ and $u_{\text{cmp}}^{(h)} = \sum_{b} \exp(s_{t,b}^{\text{cmp},(h)} - L_{\text{cmp}}^{(h)})\, v_b^{\text{cmp},(g)}$.
3. **Query- & Gate-Conditioned Online-LSE Partition Merge (Pre-`gate_proj`)**:
   $$\psi_{l,h}(\tilde{q}_t^{(h)}, g_t^{(h)}) = \delta_{l,h} + w_{\psi,l,h}^\top \left[\tilde{q}_t^{(h)};\; g_t^{(h)}\right], \qquad \tilde{L}_{\text{cmp}}^{(h)} = L_{\text{cmp}}^{(h)} + \psi_{l,h}(\tilde{q}_t^{(h)}, g_t^{(h)}),$$
   $$\lambda_{\text{cmp}}^{(h)} = \sigma\!\left(\tilde{L}_{\text{cmp}}^{(h)} - L_{\text{slc}}^{(h)}\right), \qquad \lambda_{\text{slc}}^{(h)} = 1 - \lambda_{\text{cmp}}^{(h)},$$
   $$u_t^{(h)} = \lambda_{\text{slc}}^{(h)}\, u_{\text{slc}}^{(h)} + \lambda_{\text{cmp}}^{(h)}\, u_{\text{cmp}}^{(h)},$$
   followed directly by Muse-Glimmer's frozen `gate_proj`, `o_proj`, and `post_attention_layernorm`:
   $$z_t = \mathrm{concat}_{h=0}^{31}\!\left(u_t^{(h)} \odot g_t^{(h)}\right), \qquad y_t = W_O z_t, \qquad \Delta h_t^{(l)} = \mathrm{CenteredRMSNorm}(y_t;\; w_{\text{post\_attn}}^{(l)},\; 10^{-8}).$$

- **Why Online-LSE Merge Beats Unconstrained NSA Additive Gating Here**:
  - When `slc` hits a sharp needle ($L_{\text{slc}} \approx 38 \gg \tilde{L}_{\text{cmp}} \approx 14$), $\lambda_{\text{cmp}} < 10^{-10} \Rightarrow$ **zero background noise leakage**.
  - When context is diffuse, $\tilde{L}_{\text{cmp}}$ supplies the exact missing denominator mass ($\log n_b^{\text{rem}}$ + learned intra-block variance cumulant $\psi_{l,h}$), eliminating denominator underestimation.
  - Because $\lambda_{\text{slc}} + \lambda_{\text{cmp}} \equiv 1$, per-head output norms stay strictly calibrated before `gate_proj → o_proj → post_attention_layernorm`.
  - *(Falsifiable Ablation)*: Our controlled fusion ablation explicitly benchmarks Online-LSE Partition Merge head-to-head against NSA's independent sigmoid gate ($g_{\text{slc}} u_{\text{slc}} + g_{\text{cmp}} u_{\text{cmp}}$) across `16k / 8k / 4k / 2k`.

#### (4) Trainable Parameter & Auxiliary Memory Budget (All 13 Global Layers)

| `H-NSAR` Component | Parameter Formula (13 Global Layers) | Trainable Params | BF16 Weights | Aux Cache (`128k` / `1M`) |
| --- | --- | :---: | :---: | :---: |
| `SeerAttention-R AttnGate` ($d_g = 64$) | $13 \times (32 \cdot 128 \cdot 64 + 2 \cdot 384 \cdot 64 + 32)$ | `4,047,264` | `8.09 MiB` | `6.5 MiB` / `52.0 MiB` |
| `cmp` Residual MLP + `E_intra_K/V` + `w_dma` | $13 \times (4 \cdot 64 \cdot 128 + 4 \cdot 128^2 + 256)$ | `2,133,248` | `4.27 MiB` | `26.0 MiB` (+`≤26` pyr) / `208 MiB` |
| Online-LSE Calibration ($\alpha, \delta, w_\psi$) | $13 \times (32 \cdot 256 + 64)$ | `107,328` | `0.21 MiB` | `0` |
| `Quest` `P=16` `(m_p, M_p)` Metadata (FP8) | Non-trainable dynamic cache | `0` | `0` | `52.0 MiB` / `416.0 MiB` |
| **Total `H-NSAR` Overhead** | **`0.021%` of 30B backbone** | **`6,287,840`** | **`12.58 MiB`** | **`110.5 MiB` (`0.11 GiB`) / `0.82 GiB`** |

**Total Single-RTX-5090 (`32.6 GiB`) VRAM Footprint**:
- At **`128k` (BF16 KV)**: `14.594` (NVFP4 text) + `0.076` (39 SWA) + `1.625` (13 Global BF16 KV) + `0.108` (Aux) + `0.013` (H-NSAR) = **`16.42 GiB`** (`~15.8 GiB` free!).
- At **`1M` (QAT Unit-Scale NVFP4 Global KV)**: `14.594` + `0.076` + `3.656` (13 Global NVFP4 KV) + `0.82` (Aux) + `0.013` = **`19.16 GiB`** (`~13.0 GiB` free!).

---

## 4. Exact Token Budget Accounting (`16k → 8k → 4k → 2k` & `top 1%–2%`)

**Hard Budget Invariant** (unit-tested across every $(N, B_{\text{eff}}, g, l)$):
$$B_{\text{anchor}} + B_{\text{slc,dyn}} + B_{\text{cmp,active}} \;\le\; B_{\text{eff}}(N),$$
where $B_{\text{eff}}(N) = \min(N, B_{\text{cap}})$ for the fixed ladder $B_{\text{cap}} \in \{16384, 8192, 4096, 2048\}$, and $B_{\text{eff}}(N) = \min(N, 16384, \max(B_{\min}, 16\lfloor \rho N / 16 \rfloor))$ for fractional $\rho \in [0.01, 0.02]$ sweeps. Deterministic allocation:
1. $B_{\text{anchor}} = 512$ (`64` initial sink + `448` recent local) for $B_{\text{eff}} \ge 4096$, and $B_{\text{anchor}} = 256$ (`64` sink + `192` local) for $B_{\text{eff}} = 2048$.
2. For `H-NSAR`, $B_{\text{cmp,cap}} = \min(\lceil N / 64 \rceil,\; \lfloor 0.25\, B_{\text{eff}} \rfloor_{\downarrow 64})$ (with $B_{\text{cmp,cap}} = 2048$ at $128\text{k}, B=16384$).
3. $B_{\text{slc,dyn}} = B_{\text{eff}} - B_{\text{anchor}} - B_{\text{cmp,cap}}$ (rounded down to a multiple of `64` in `64-token block routing` mode or `16` in `16-token sub-page routing` decode mode).

| Target Budget $B_{\text{cap}}$ | % of `128k` / `1M` | `Quest-Calibrated` / `Quest-Free` (`Quest/LServe P=16`, `cmp=0`) | `H-NSAR` at `128k` (`cmp` + `anchor` + `slc_dyn`) | `H-NSAR` at `1M` (`cmp` + `anchor` + `slc_dyn`) | Exact Sum Check |
| --- | :---: | --- | --- | --- | :---: |
| **`16,384` (`16k`)** | `12.5%` / `1.56%` | `512` (`32p`) + `15,872` (`992p`) | `2,048` (`B=64`) + `512` + `13,824` (`216 blk`) | `4,096` (`B=256`) + `512` + `11,776` (`184 blk`) | `= 16,384` ✓ |
| **`8,192` (`8k`)** | `6.25%` / `0.78%` | `512` (`32p`) + `7,680` (`480p`) | `2,048` (`B=64`) + `512` + `5,632` (`88 blk` / **`352 p16`**) | `2,048` (`B=512`) + `512` + `5,632` (`352 p16`) | `= 8,192` ✓ |
| **`4,096` (`4k`)** | `3.13%` / `0.39%` | `512` (`32p`) + `3,584` (`224p`) | `1,024` (`B=128`) + `512` + `2,560` (`40 blk` / **`160 p16`**) | `1,024` (`B=1024`) + `512` + `2,560` (`160 p16`) | `= 4,096` ✓ |
| **`2,048` (`2k`)** | `1.56%` / `0.20%` | `256` (`16p`) + `1,792` (`112p`) | `512` (`B=256`) + `256` + `1,280` (`20 blk` / **`80 p16`**) | `512` (`B=2048`) + `256` + `1,280` (`80 p16`) | `= 2,048` ✓ |

*(Note: Because fully selected blocks are masked out of `cmp` via $n_b^{\text{rem}} = 0 \implies -\infty$, the actual number of non-masked tokens attended by `H-NSAR` is strictly $\le B_{\text{cap}}$.)*

---

## 5. Self-Replay Alignment Loss Design & Unified NVFP4 Runtime (`Python 3.14 / PyTorch + CUDA 13.2`)

### 5.1 Multi-Step Self-Replay Alignment Curriculum (Zero External Corpus Priority)

- **Self-Replay Trajectory Generation (`8k / 16k / 32k / 64k / 128k`)**: Generated exclusively by `Muse-Glimmer-1.5-30B-NVFP4` (`temperature = 1.0, top_p = 0.95, top_k = 64`) via the ~35-line in-process `vllm 0.28.0` W4A16_NVFP4 embedding plugin (fallback: PyTorch NVFP4 runner), balanced across: `30%` long-CoT math/logic reasoning, `25%` multi-file code synthesis/debugging, `25%` diffuse long-document summarization/aggregation, and `20%` self-generated multi-needle & multi-hop QA. Stored in git-ignored `./shared_cache/replay_cache/` (`MUSE_SPARSE_CACHE_DIR`).
- **Router Gate Warmup (`B=64` GQA Attention KL Warmup, `~25 min`, Zero NVFP4 Backward)**:
  Trains `AttnGate` (`W_Q^g, W_K^g, w_{l,h}`) on each of the 13 Global layers independently using teacher block-max dense attention probabilities weighted by post-`gate_proj` head activity $\gamma_{t,h}$:
  $$\mathcal{L}_{\text{warmup}}^{(l)} = \sum_{g=0}^1 D_{\text{KL}}\!\left(\mathrm{normalize}_b\!\left(\max_{h \in \mathcal{G}_g, j \in I_b} \gamma_{t,h}\, \alpha_{t,j}^{(l,h),\text{dense}}\right) \;\middle\|\; \mathrm{softmax}_b\!\left(R_{t,b}^{(l,g)}\right)\right).$$
- **Coarse-Summary Merge Alignment (`~45 min`, `o_proj`-Only Chunked Dequant Backward)**:
  Trains `cmp` (`W_cmp_K, W_cmp_V, E_intra_K/V, w_dma`) and Online-LSE calibration ($\alpha_{l,h}^{\text{cmp}}, \delta_{l,h}, w_{\psi,l,h}$) under mixed budget sampling $B \sim \mathrm{Uniform}\{16384, 8192, 4096, 2048\}$, directly supervising both $y_t^{(l)}$ and the exact `post_attention_layernorm` residual delta $\Delta h_t^{(l)}$:
  $$\mathcal{L}_{\text{merge}}^{(l)} = \frac{\|\Delta h_{t,\text{sparse}}^{(l)} - \Delta h_{t,\text{dense}}^{(l)}\|_2^2}{\|\Delta h_{t,\text{dense}}^{(l)}\|_2^2 + \epsilon} + 0.5\left(1 - \cos\!\left(\Delta h_{t,\text{sparse}}^{(l)},\; \Delta h_{t,\text{dense}}^{(l)}\right)\right) + 0.25\,\frac{\|y_{t,\text{sparse}}^{(l)} - y_{t,\text{dense}}^{(l)}\|_2^2}{\|y_{t,\text{dense}}^{(l)}\|_2^2 + \epsilon}.$$
- **End-to-End Logit Distillation (`~90 min`, `<25 GiB` Peak VRAM)**:
  Jointly fine-tunes all `6.29M` `H-NSAR` parameters across layers `3..51` (backbone frozen, `GradientCheckpointingLayer` + chunked NVFP4 dequant autograd) targeting `8k`, `4k`, and `2k` budgets with exact pre-scaled tanh softcapping:
  $$z_{\text{cap},t} = 20.0 \cdot \tanh\!\left(\frac{0.19611613513818404 \cdot W_{\text{lm}} h_t^{(52)}}{20.0}\right),$$
  $$\mathcal{L}_{\text{distill}} = (1 - \beta_{\text{rev}})\, D_{\text{KL}}\!\left(\mathrm{softmax}(z_{\text{cap}}^{\text{dense}}) \;\middle\|\; \mathrm{softmax}(z_{\text{cap}}^{\text{sparse}})\right) + \beta_{\text{rev}}\, D_{\text{KL}}\!\left(\mathrm{softmax}(z_{\text{cap}}^{\text{sparse}}) \;\middle\|\; \mathrm{softmax}(z_{\text{cap}}^{\text{dense}})\right),$$
  using `70%` off-policy dense trajectories ($\beta_{\text{rev}} = 0$) and `30%` on-policy student rollouts ($\beta_{\text{rev}} = 0.5$, JSD/GKD) to eliminate cross-layer error compounding and decode exposure bias. **VRAM Guard**: Stream `lm_head` + softcap + KL in **`512`-token chunks** (`413 MiB` peak FP32 logit buffer instead of `26.5 GiB` at `32k`!).

### 5.2 Unified Codebase Module Boundaries

| Module Path | Responsibility | Verified `sm_120` Kernel Stack |
| --- | --- | --- |
| `src/muse_sparse/runtime/nvfp4_linear.py` & `nvfp4_model.py` | `14.594 GiB` text-only `MuseGlimmerTextModel` loader + `NVFP4NormedEmbedding` + 4,096-row chunked-dequant `torch.autograd.Function` | `CutlassNvFp4LinearKernel` (`W4A4` MLP, `1.49 PFLOPS`) + `MarlinNvFp4LinearKernel` (`W4A16` Attn/LM-Head + optional `M<=16` MLP) |
| `src/muse_sparse/runtime/vllm_replay_plugin.py` | ~35-line in-process `W4A16_NVFP4` `VocabParallelEmbedding` patch + `has_vision=False` | `vllm 0.28.0` continuous batching & CUDA graphs |
| `src/muse_sparse/kv_cache/hierarchical_paged_kv.py` | Unified `page_size=16` KV cache (`BF16` & unit-scale `NVFP4`) + `(m_p, M_p)` + `K_gate` + dyadic `cmp` pyramid | `flashinfer.nvfp4_kv_quantize` (`global_scale=1.0`, `fp8_e4m3fn`) |
| `src/muse_sparse/attention/baseline_quest_xattention.py` | `Quest-Calibrated` & `Quest-Free` (`NoPE Gate-Weighted Quest/LServe + XAttention`) + `Loki` diagnostic control | `top_k_page_table_transform` + `xqa` (`2*B` view) + `BlockSparseAttentionWrapper (64×64)` / `FlexAttention` |
| `src/muse_sparse/attention/hnsar_attention.py` | `H-NSAR` (`AttnGate` + 2-branch `cmp` + Online-LSE Partition Merge + `B=64` block & `P=16` sub-page routing + NSA sigmoid ablation) | `BlockSparseAttentionWrapper` / `FlexAttention` (prefill & train) + `FlashInfer xqa` (decode) |
| `src/muse_sparse/serving/vllm_plugin.py` | Production `vLLM V1` `vllm.general_plugins` paged sparse-attention serving plugin (`hnsar`, `quest_calibrated`, `quest_free`) | `vllm::muse_global_sparse_attn_with_output` + Piecewise CUDAGraphs |

> **Environment Invariant**: Runtime entrypoints ensure the active Python environment's `bin/` (`ninja`) and `/usr/local/cuda/bin` (`nvcc 13.2`) are on `PATH` before importing FlashInfer/Triton so JIT compilation resolves cleanly without `flashinfer-cubin`.

---

## 6. End-to-End Engineering & Verification Pipeline

```mermaid
flowchart TD
    M1["1. Architecture Synthesis & Spec (selected_architecture_spec.json)"]
    M2["2. NVFP4 Runtime, Chunked Autograd & Paged KV Engine"]
    M3["3. Self-Replay Trajectory Corpus & Disjoint Held-Out Eval Suite"]
    M4["4. 13-Layer Global NoPE Profiling & Quest-Calibrated / Quest-Free Pareto"]
    M5["5. H-NSAR Router Gate Warmup & Coarse-Summary Merge Ablation"]
    M6["6. End-to-End Softcapped Logit Distillation + On-Policy GKD"]
    M7["7. Final BF16 & NVFP4 Pareto, 1M Scaling, & vLLM Docker Serving"]

    M1 --> M2
    M1 --> M3
    M2 --> M4
    M3 --> M4
    M2 --> M5
    M3 --> M5
    M4 -.->|"832 calibrated Q-head weights & 4k diagnosis"| M5
    M5 --> M6
    M4 --> M7
    M6 --> M7
```

| Milestone | Core Deliverables | Falsifiable Acceptance Gate |
| :--- | --- | --- |
| **NVFP4 Runtime & Paged KV Engine** | `nvfp4_linear.py`, `nvfp4_model.py`, `hierarchical_paged_kv.py`, `tests/test_nvfp4_runtime_and_kv.py` | Text-only VRAM `≤ 15.0 GiB`; Layer-3 dense parity `cos ≥ 0.9999`; finite chunked-dequant `grad_x`; `xqa` BF16 & NVFP4 `2*B` decode tests pass on `sm_120`. |
| **Self-Replay Trajectory Corpus** | `vllm_replay_plugin.py`, `generate_trajectories.py`, `configs/self_replay_manifest.json`, `reports/t6_self_replay_corpus_stats.md` | Self-generated trajectories spanning `8k/16k/32k/64k/128k` across all 4 families in git-ignored `./shared_cache/replay_cache/`; zero external corpus dependency. |
| **Global NoPE Profiling & `Quest` Baselines** | `baseline_quest_xattention.py`, `profile_global_nope.py`, `results/t7_tier1_baseline_pareto.json`, `reports/t7_nope_profiling_and_baseline_pareto.md` | 13-layer Global NoPE empirical profile + Dense vs `Quest-Free` vs `Quest-Calibrated` (`w_{l,h}, δ_{l,h}`) vs `Loki` across `[16384, 8192, 4096, 2048]` (softcapped KL, needle recall, diffuse fidelity, TTFT/TPOT). |
| **`H-NSAR` Warmup & Coarse-Summary Merge** | `hnsar_attention.py`, `train_stage12_hnsar.py`, `tests/test_hnsar_budget_and_fusion.py` | Unit tests prove `anchor + slc + cmp ≤ B` across `64k/128k/1M` and zero double-counting; router warmup + coarse-summary merge converge; head-to-head Online-LSE vs NSA Sigmoid Gate ablation across `16k → 2k`. |
| **End-to-End Logit Distillation** | `train_stage3_e2e_gkd.py`, `results/t9_hnsar_alignment_metrics.json`, `reports/t9_stage123_alignment_and_ablation.md` | End-to-end distillation converges `< 26 GiB` VRAM with exact $T_{\text{cap}}=20.0$ chunked-vocab KL + `30%` on-policy GKD; evaluates multi-needle recall across `16k → 2k`. |
| **Final Pareto & One-Click `vLLM` Serving** | `benchmark_pareto_suite.py`, `vllm_plugin.py`, `weights/hnsar_stage3_routers_bf16.safetensors`, `reports/final_sparse_attention_report.md` | Complete Dense vs `Quest-Free` / `Quest-Calibrated` vs `H-NSAR` Pareto matrix across `[16384, 8192, 4096, 2048]` & `top 1%–2%` (both BF16 & QAT NVFP4 Global KV, `32k–1M` latency/VRAM stress tests) + Docker serving. |

### Key Risks & Built-In Mitigations

1. **Coarse Over-Smoothing at `1M` Context (`B_cmp ≥ 512`)**: Mitigated by dyadic $2^m$ summary pooling with horizon-remainder scaling (`scale_rem`).
2. **Single-Token Needle Recall Ceiling at `4k` / `2k`**: Mitigated in two layers—first by `16-token sub-page routing` (`4×` disjoint needle pages via Quest `P=16` refinement combined with learned `AttnGate` features), and second by optional escalation to `sm120_fp4_mqa_logits.cuh` (DeepSeek-V3.2 DSA NVFP4 Lightning Indexer) for `< 2k` single-token `≥ 8`-needle lookups.
3. **`vllm 0.28.0` In-Process Plugin Isolation**: Mitigated by keeping the ~35-line patch isolated to offline bulk trajectory generation with a built-in fallback to the standalone PyTorch NVFP4 runner, while shipping a native `vLLM V1` `vllm.general_plugins` extension (`muse_sparse`) for production Docker serving.
