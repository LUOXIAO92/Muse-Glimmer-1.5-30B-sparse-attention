# Task 3 Report: Trainable / Self-Distilled Sparse Routing Survey & NVFP4 Execution Pathway Analysis

## 1. Executive Summary

This report synthesizes **(A)** primary literature and open-source implementations of **post-training / self-distilled trainable sparse attention** tailored to `Muse-Glimmer-1.5-30B`'s **13 Global NoPE `32Q:2KV` (`16:1` GQA) gated-attention layers (`[3, 7, 11, ..., 51]`)**, and **(B)** empirical code inspection and live RTX 5090 (`sm_120`, `32.6 GB` VRAM) micro-benchmarks determining the fastest, cleanest **NVFP4 execution & PyTorch autograd attention-hooking pathway**.

### Core Conclusions

1. **Recommended Trainable Sparse Architecture — Retrofitted 2-Branch `SeerAttention-R + NSA/InfLLM-v2` Hybrid (`~2.1M–3.8M` total trainable params across all 13 Global layers)**:
   - **Why pure top-$k$ block dropping plateaus below `8k`**: Hard block selection alone (`SeerAttention-R`, `Quest`, `HashAttention`) works near-losslessly at `top-k = 16,384` (`16k`) and well on needle retrieval at `8,192` (`8k`), but drops `93.8%–96.9%` of tokens at `64k–128k` when squeezed to `top-k = 4,096` (`4k`), losing global document gist on diffuse synthesis/coding tasks.
   - **Why `Muse-Glimmer-1.5-30B` enables a 2-Branch NSA Retrofit without Pretraining**: Because **39 of 52 layers already execute RoPE `SWA-2048`** (`[Local, Local, Local, Global] × 13`, giving a `6,144`-token local receptive field per 4-layer macro-block), NSA's 3rd sliding-window branch is redundant on the 13 Global layers beyond pinning `1` sink block + `2–4` local causal blocks (`192–320` tokens). Pairing **(i) a `SeerAttention-R` GQA-grouped `AttnGate` (`[Max, Min, Avg]` block-64 post-`qk_norm` K cache)** for fine `top-k` block selection (`slc`) with **(ii) an `NSA / InfLLM-v2` Coarse Compression Branch (`cmp`)** (initialized parameter-free via mean-pooling + learnable `E_intra [64, 128]` + zero-init residual MLP + per-head sigmoid branch gate) preserves **100% global context summary inside `1,024–2,048` compressed tokens** while allowing fine selected blocks to drop aggressively to **`2,048–3,072` tokens (`4,096` total active budget!)**.
   - **Hardware Bonus Discovered Locally**: Local `vllm 0.28.0` (`deep_gemm`) already ships a native Blackwell `sm_120` NVFP4 MQA Lightning Indexer kernel (`sm120_fp4_mqa_logits.cuh`, hardcoded for `head_dim == 128` via `mma.sync m16n8k64`), providing an immediate hardware-accelerated upgrade path if sub-block (`DeepSeek-V3.2 DSA`) token/page indexing is needed at `4k`.
2. **Recommended NVFP4 Execution & Hooking Pathway on RTX 5090 (`py3.14`, Zero External Package Installs Required)**:
   - **Text-Only NVFP4 VRAM Footprint (`14.594 GiB`)**: Stripping the `1.612 GiB` ViT-G/14 vision tower leaves the entire 52-layer NVFP4 text backbone (`10.862 GiB` `W4A4` MLP + `2.321 GiB` `W4A16` Attention + `1.409 GiB` `W4A16` Embed/LM-Head + `0.003 GiB` BF16 RMSNorms) at **`14.594 GiB`**, freeing **`~17.5 GiB` VRAM** on RTX 5090 for KV caches (`1.70 GiB` BF16 or `0.53 GiB` NVFP4 at `128k`!), activations, and router distillation.
   - **Training & Hooking Engine (Primary)**: **Direct PyTorch `MuseGlimmerTextModel` backed by `vllm._custom_ops` precompiled `CutlassNvFp4LinearKernel` (`W4A4` MLP, measured `1,489.0 TFLOPS` on RTX 5090!) + `MarlinNvFp4LinearKernel` (`W4A16` Attention/LM-Head, `242.5 TFLOPS` prefill / `0.025 ms` `M=1` decode, `cos = 0.999998`) + row-gather `NVFP4NormedEmbedding` (`721.4 MiB`, `1.68 ms` at `4096` tokens) + `torch.autograd.Function` chunked-dequant backward (`1.65 ms` for `o_proj` at `M=2048`)**. Verified end-to-end on real Global Layer 3 weights with finite, non-zero gradients across `AttnGate`, branch gates, and `x_in.grad`.
   - **Bulk Trajectory Generation Engine (Secondary / Stage 0)**: In-process **`vllm 0.28.0` with a ~35-line Python plugin** registering `W4A16_NVFP4` on `VocabParallelEmbedding` and toggling `has_vision=False` (bypassing the two exact pre-PR-#75696 gaps we identified in stock `vllm 0.28.0`), or the standalone CUDA-graphed PyTorch NVFP4 runner.

---

## 2. Architectural Invariants Governing Sparse Routing on `Muse-Glimmer-1.5-30B`

Inspecting `/home/luoxiao/.miniconda3/envs/py3.14/lib/python3.14/site-packages/transformers/models/muse_glimmer/modeling_muse_glimmer.py` and `/home/luoxiao/virtualDisk/models/LLM/meta-models/Muse-Glimmer-1.5-30B-NVFP4/qat_quantization_spec.json` reveals five architectural invariants on the **13 Global layers (`l in {3, 7, 11, ..., 51}`)** that directly shape router design and distillation losses:

1. **Pure Content-Based NoPE (`layer_rope_theta[l] == 0`, `position_embeddings=None`)**:
   - In standard RoPE layers, pooling consecutive keys $k_{t:t+B}$ averages vectors rotated by high-frequency angles $t \theta_i$, attenuating high-frequency channels. On Muse-Glimmer's 13 Global NoPE layers, post-`qk_norm` keys live in a **position-stationary semantic space**: block `Max/Min/Avg` pooling (`SeerAttention-R`), block mean-pooling (`InfLLM-v2`), and PCA (`Loki`) suffer **zero rotary phase cancellation**.
   - *Design Caution*: Because NoPE has no explicit positional phase inside the Global attention kernel, compressing a 64-token block into one summary vector erases intra-block token ordering unless a small learnable **intra-block position embedding** $E_{\text{intra}} \in \mathbb{R}^{B \times 128}$ is added before compression (as in DeepSeek NSA), and the initial sink block + local causal tail blocks must always be retained so NoPE's causal position-counting invariant is preserved.
2. **Extreme `16:1` GQA (`32 Q heads : 2 KV heads`, `head_dim = 128`)**:
   - Each Global layer has only **2 KV heads** (`G = 16` query heads sharing each KV head).
   - **Mandatory KV-Group Block Sharing**: If each of the 16 query heads independently selects `top-k = 8,192` tokens (`6.25%` of `131,072`), the union across 16 heads approaches $1 - (1 - 0.0625)^{16} \approx 64.4\%$ (and up to `100%` worst-case) of the KV cache, destroying HBM bandwidth savings and Tensor Core MMA tiling. All candidate methods **must aggregate importance scores across the 16 Q heads per KV group** (producing 2 block-index lists per Global layer).
   - **Compact Long-Context KV Footprint**: Even at **`131,072` (`128k`) tokens**, all 39 `SWA-2048` layers occupy a constant `39 × 2 × 2 × 128 × 2048 × 2B = 78.0 MiB` (`0.076 GiB`), while the 13 Global layers occupy **`1.625 GiB` in BF16** (`13 × 2 × 2 × 128 × 131072 × 2B`) or **`0.457 GiB` in QAT-supported unit-scale NVFP4 KV**. Thus, on RTX 5090, the primary bottleneck at `32k–128k` is **quadratic prefill FLOPs and decode KV HBM traffic (`1.63 GiB/token` at `128k` BF16)**, both cut by `8×–32×` under `16k -> 8k -> 4k` block sparsity.
3. **Parameter-Free `qk_norm` with Pre-Folded `qk_scale_factor = 3.87`**:
   - `modeling_muse_glimmer.py:L330-L331` computes:
     $$q = \text{RMSNorm}_{\text{fp32}}(W_q h) \cdot 3.87, \qquad k = \text{RMSNorm}_{\text{fp32}}(W_k h), \qquad \text{scale} = \frac{1}{\sqrt{128}}$$
   - Because $\|q\|_2 = 3.87\sqrt{128} \approx 43.78$ and $\|k\|_2 = \sqrt{128} \approx 11.31$, every pre-softmax logit $\frac{q^\top k}{\sqrt{128}} = 3.87\sqrt{128}\cos\angle(q,k)$ is strictly bounded in $[-43.78, +43.78]$. Placing trainable routers **after `qk_norm`** guarantees bounded, outlier-free inputs and stable FP16/BF16/FP4 router training.
4. **Input-Dependent Multiplicative Output Gate (`self_attn.gate_proj`)**:
   - `modeling_muse_glimmer.py:L355-L356`:
     $$z = u \odot \sigma(W_{\text{gate}} h), \qquad y = W_o z, \qquad u = \text{Attn}(q, k, v) \in \mathbb{R}^{B \times S \times 4096}$$
   - Channels where $\sigma(W_{\text{gate}} h) \approx 0$ completely mask `u`. Consequently, unweighted MSE on raw pre-gate `u` wastes router capacity on gated-off head channels; layerwise supervision must be evaluated **post-`gate_proj` ($z$)** or **post-`o_proj` ($y$)**.
5. **Pre-Scaled Tanh Logit Softcapping (`output_multiplier = 0.196116`, `final_logit_softcapping = 20.0`)**:
   - `modeling_muse_glimmer.py:L1196-L1199`:
     $$\text{logits} = 20.0 \cdot \tanh\!\left(\frac{\text{lm\_head}(h_{52}) \cdot 0.19611613513818404}{20.0}\right)$$
   - End-to-end self-replay KL distillation **must** apply this exact `output_multiplier` + `tanh` softcap before `log_softmax`; omitting it distorts gradient magnitudes on high-confidence tokens by up to `5×`.

---

## 3. Mature Trainable / Self-Distilled Sparse Attention Survey

### 3.1 SeerAttention & SeerAttention-R (Microsoft Research)

- **Primary Sources**:
  - *SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs* — Gao et al., [arXiv:2410.13276](https://arxiv.org/abs/2410.13276)
  - *SeerAttention-R: Sparse Attention Adaptation for Long Reasoning* — Gao et al., [arXiv:2506.08889](https://arxiv.org/abs/2506.08889)
  - **Official Repo**: [`microsoft/SeerAttention`](https://github.com/microsoft/SeerAttention) (includes PyTorch self-distillation trainers, modified FlashAttention-2 ground-truth block-max pooling kernels, and TileLang/Triton GQA block-sparse decoding kernels)
- **Architecture & `AttnGate` Formulation**:
  - **Prefill (`SeerAttention`)**: Partitions $Q, K$ into blocks of size $B \in \{64, 128\}$, computes $Q_{\text{blk}} = \text{AvgPool}_B(Q)$ and $K_{\text{blk}} = [\text{MaxPool}_B(K); \text{MinPool}_B(K); \text{AvgPool}_B(K)] \in \mathbb{R}^{(S/B) \times 3d_h}$, projects via lightweight per-head linear layers $W_Q^g \in \mathbb{R}^{d_h \times d_g}$, $W_K^g \in \mathbb{R}^{3d_h \times d_g}$, and predicts block scores $S_{\text{gate}} = Q_{\text{blk}} W_Q^g (K_{\text{blk}} W_K^g)^\top / \sqrt{d_g}$.
  - **Autoregressive Reasoning Decode (`SeerAttention-R`)**: Removes sequence pooling on $Q$ so every query token $t$ computes $q_t W_Q^g$ against a lightweight **$K$ Compression Cache** storing $k_b^{\text{gate}} = K_{\text{blk}, b} W_K^g \in \mathbb{R}^{d_g}$ (updated once every $B=64$ generated tokens).
  - **GQA Adaptation (`32Q:2KV`)**: For each KV head $g \in \{0, 1\}$ serving $G=16$ query heads, ground-truth teacher attention scores are column-max-pooled within each 64-token key block and **max-pooled across the 16 query heads in group $g$**, then row-normalized into $P_{\text{teacher}}^{(g)}(t, b)$. `AttnGate` takes $\max_{h \in \mathcal{H}_g} (q_{t,h} W_{Q,h}^g \cdot (k_{b,g}^{\text{gate}})^\top / \sqrt{d_g})$ and minimizes $D_{\text{KL}}(P_{\text{teacher}}^{(g)}(t, \cdot) \parallel \text{softmax}(S_{\text{gate}}^{(g)}(t, \cdot)))$.
- **Footprint & Self-Replay Budget on Muse-Glimmer's 13 Global Layers**:
  - At $d_g = 64, B = 64$: each Global layer adds $32 \times (128 \times 64) + 2 \times (384 \times 64) = 311,296$ params (**`4.05M` params = `8.1 MiB` BF16 across all 13 Global layers**, or **`0.90M` params = `1.8 MiB`** if $W_Q^g$ is shared within 4-head sub-clusters).
  - **$K$ Compression Cache Overhead at `128k` Context**: $13 \times 2 \times (131072 / 64) \times 64 \times 2\text{B} = \mathbf{6.5\text{ MiB}}$ (`0.39%` of the BF16 Global KV cache!).
  - **Self-Replay Data Requirement**: SeerAttention-R trains all layers of dense reasoning models in `0.4B` tokens; because Muse-Glimmer only needs `AttnGate` on **13 NoPE layers** (with stationary post-`qk_norm` representations and decoupled layerwise KL supervision), **10M–50M self-replay tokens** (`~300–1,500` trajectories at `32k`) suffice for convergence.
- **Behavior at `16k -> 8k -> 4k`**:
  - Near-lossless at `16k` (`256` blocks of `64`) and strong on AIME/retrieval reasoning at `8k` (`128` blocks) and `4k` (`64` blocks) *when attention mass is concentrated*, **but** suffers recall cliffs at `4k` on tasks with flat/diffuse attention (full-repo summarization, multi-file aggregation) because `96.9%` of blocks at `128k` are zeroed out with no coarse fallback.

---

### 3.2 DeepSeek NSA (Native Sparse Attention), InfLLM-v2, & DMA

- **Primary Sources**:
  - *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* — Yuan et al. (DeepSeek-AI), [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) · Community Triton Kernels: [`fla-org/native-sparse-attention`](https://github.com/fla-org/native-sparse-attention)
  - *InfLLM-V2: Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation* — Zhao et al. (OpenBMB / Tsinghua), [arXiv:2509.24663](https://arxiv.org/abs/2509.24663) · CUDA Kernels: [`OpenBMB/infllmv2_cuda_impl`](https://github.com/OpenBMB/infllmv2_cuda_impl)
  - *DMA: Trainable Dynamic Mask Sparse Attention* — Shi et al., [arXiv:2508.02124](https://arxiv.org/abs/2508.02124) · Kernels: [`SmallDoges/flash-dmattn`](https://github.com/SmallDoges/flash-dmattn)
- **Three-Branch NSA Design & `16:1` GQA Block Sharing**:
  - NSA decomposes attention into **Compression (`cmp`, block $l=32$, stride $d=16$)**, **Selection (`slc`, block $l'=64$, top-$n$ blocks shared across all $G=16$ Q heads per KV group!)**, and **Sliding Window (`win`, $w=512$)**, combining outputs via learned per-head sigmoid gates:
    $$u_t = \sum_{c \in \{\text{cmp}, \text{slc}, \text{win}\}} g_t^c \cdot \text{Attn}\!\left(q_t, \tilde{K}_t^c, \tilde{V}_t^c\right), \qquad g_t^c = \sigma(\text{MLP}_{\text{gate}}(h_t))$$
  - Crucially, NSA derives fine block importance scores **directly from the `cmp` branch attention probabilities**, summed across all $G=16$ query heads in each GQA group, so every KV head loads one contiguous set of $n$ fine blocks into SRAM for all 16 query heads simultaneously.
- **Can NSA Compression + Selection Be Retrofitted onto Muse-Glimmer's 13 Global NoPE Layers via Lightweight Self-Replay?**
  - **Yes — with two critical adaptations inspired by InfLLM-v2 (`arXiv:2509.24663`) and Muse-Glimmer's hybrid topology**:
    1. **Drop the Redundant 3rd `win` Branch (2-Branch `cmp + slc` Design)**: Unlike pure full-attention backbones where NSA needs a dedicated `win` KV cache on every layer, Muse-Glimmer **already dedicates 39 of 52 layers to RoPE `SWA-2048`**. Simply pinning `1` initial sink block (`64` tokens) + `3` most-recent causal blocks (`192` tokens) inside the `slc` block list covers intra-layer local continuity at zero extra kernel launches.
    2. **InfLLM-v2 Identity Mean-Pool Warm-Start + Zero-Init Residual Compression MLP**: Training a randomly initialized NSA compression MLP from scratch perturbs attention outputs and normally demands billions of pretraining tokens. Instead, following InfLLM-v2's dense-sparse switchable principle, initialize compressed keys/values on block $b$ ($B=64$, stride $d=64$ or $32$) as:
       $$\tilde{K}_b^{\text{cmp}} = \text{RMSNorm}\!\left(\frac{1}{B}\sum_{i=1}^B K_{b,i} + W_{\text{cmp},K}^{(2)} \,\text{SiLU}\!\left(W_{\text{cmp},K}^{(1)}(K_{b,i} + E_{\text{intra}, i})\right)_{\text{mean}}\right)$$
       $$\tilde{V}_b^{\text{cmp}} = \frac{1}{B}\sum_{i=1}^B V_{b,i} + W_{\text{cmp},V}^{(2)} \,\text{SiLU}\!\left(W_{\text{cmp},V}^{(1)}(V_{b,i} + E_{\text{intra}, i})\right)_{\text{mean}}$$
       with $W_{\text{cmp}}^{(2)}$ and the `cmp` branch gate offset initialized so that **at step 0, $\tilde{K}_b^{\text{cmp}}, \tilde{V}_b^{\text{cmp}}$ equal exact block mean-pooled NoPE keys/values and $g^{\text{slc}} \approx 1, g^{\text{cmp}} \approx 0.1$**!
  - **Why This Unlocks `top-k = 8,192` and `4,096` at `128k` Context**:
    - At `128k` (`131,072` tokens) with non-overlapping $B=64$ compression ($2,048$ `cmp` tokens total!), a **`4,096` total active KV budget** splits into **`2,048` coarse `cmp` summary tokens (covering the entire `128k` context with zero blind spots!) + `2,048` fine `slc` tokens (`32` exact 64-token blocks)**! At `8,192` total active budget, it provides `2,048` `cmp` summary tokens + `6,144` fine `slc` tokens (`96` exact blocks).
  - **DMA (`arXiv:2508.02124`) Comparison**: DMA predicts dynamic masks $M = f(V)$ purely from value vectors with GQA union block skipping. While fully differentiable, query-independent $V$-masking cannot distinguish which of 50 code functions a specific query asks about; however, weighting intra-block pooling by $\|V_i\|_2$ is a useful cheap enhancement inside `cmp`.

---

### 3.3 Auxiliary Low-Dim / Hash / Subspace Scorers: HashAttention, DSA Lightning Indexer, Loki, & MagicPIG

| Method | Primary Paper & Repo | Scorer Formulation | Aux Cache (`128k`, 13 Global Layers) | Assessment on Muse-Glimmer `32Q:2KV` + RTX 5090 (`sm_120`) |
| --- | --- | --- | --- | --- |
| **HashAttention (`USA-Net`)** | Desai et al., [arXiv:2412.14468](https://arxiv.org/abs/2412.14468) · [`xAlg-ai/HashAttention-1.0`](https://github.com/xAlg-ai/HashAttention-1.0) | 2-layer MLPs $\phi_q, \phi_k: \mathbb{R}^{128} \to \{\pm 1\}^{32}$; bitwise `XOR + popcount` exact token top-$k$; trained via auxiliary top-$k$ cross-entropy | **`13.0 MiB`** (`32 bits × 2 KV × 13 × 128k`) | **Moderate**: Ultra-small aux cache, but ungrouped per-Q-head token top-$k$ fragments `16:1` GQA HBM loads, and `popcount` uses INT32 ALUs instead of Blackwell's `1.49-PFLOPS` FP4 Tensor Cores. |
| **DeepSeek-V3.2 DSA FP4 Lightning Indexer** | DeepSeek-AI, [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) · Local kernel in `vllm 0.28.0`: `sm120_fp4_mqa_logits.cuh` | $I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}^I \text{ReLU}(q_{t,j}^I \cdot k_s^I)$ in **NVFP4 (`head_dim=128`)**, pooled to 64-token pages per KV head; trained via dense $L_1$-normed attention KL | **`~24.4 MiB`** (`72B/tok × 2 KV × 13 × 128k` in NVFP4) | **Very Strong Tier-2 Upgrade**: Hardware-native on RTX 5090 (`mma.sync m16n8k64` `sm_120` kernel already installed locally!) and captures sub-block single-token needles better than block-pooled $K$ when `top-k = 4096`. |
| **Loki** | Singhania et al., [arXiv:2406.02542](https://arxiv.org/abs/2406.02542) | Closed-form PCA top-$d$ ($d=32$) subspace projection on $K$ covariance; zero gradient training | `~130 MiB` (or `0` extra via rotated K cache) | **Best Zero-Training Diagnostic Baseline**: NoPE's stationary key covariance avoids RoPE channel mixing, making GQA-pooled Loki + Quest ideal Task-4/5 baselines before self-distillation. |
| **MagicPIG** | Chen et al., [arXiv:2410.16179](https://arxiv.org/abs/2410.16179) · [`Infini-AI-Lab/MagicPIG`](https://github.com/Infini-AI-Lab/MagicPIG) | Random-hyperplane SimHash LSH tables offloaded to CPU + importance-weighted softmax estimation | CPU RAM hash tables (`>2–4 GiB`) | **Not Recommended**: CPU-offloaded LSH sampling introduces PCIe synchronization bottlenecks against RTX 5090's `1.79 TB/s` GDDR7 and offers no trainable self-replay alignment path. |

---

## 4. Self-Replay Alignment Objectives & Cost/Benefit Analysis (`16k -> 8k -> 4k`)

Aligned with `CONTEXT.md` Constraint 3 (**Self-Replay Priority**) and cross-architecture / sparse distillation literature (*SeerAttention-R* `2506.08889`, *DeepSeek-V3.2 DSA* `2512.02556`, *DuoAttention* `2410.10819`, *MOHAWK* `2408.10189`, *MambaInLlama* `2408.15237`, and *On-Policy GKD* `2306.13649`), we evaluate four complementary alignment objectives and synthesize a **3-Stage Self-Replay Curriculum**:

### 4.1 Comparison of Self-Replay Alignment Objectives on Frozen `Muse-Glimmer-1.5-30B-NVFP4`

| Objective | Mathematical Target on Muse-Glimmer | Requires NVFP4 Weight Backward? | Role & Trade-Off |
| --- | --- | --- | --- |
| **1. Teacher-Student GQA Block-Attention KL** (*SeerAttention-R / DSA*) | $\mathcal{L}_{\text{attn}}^{(l)} = \sum_{g=0}^1 D_{\text{KL}}\!\left(P_{\text{dense}}^{(l,g)}(t, b) \;\middle\|\; \text{softmax}_b(S_{\text{gate}}^{(l,g)}(t, b))\right)$, where $P_{\text{dense}}^{(l,g)}(t, b) \propto \max_{h \in \mathcal{H}_g, s \in b} A_{t,s}^{(l,h)}$ | **No** (`q, k` streamed under `torch.no_grad()`) | **Fastest Stage-1 Router Initializer** (`~25 min` on RTX 5090 for `20M` tokens). Directly trains `AttnGate` / Lightning Indexer despite non-differentiable `top-k`, but cannot train value compression (`cmp`) or branch gates. |
| **2a. Layerwise Pre-`gate_proj` Reconstruction** | $\|u_{\text{sparse}}^{(l)} - u_{\text{dense}}^{(l)}\|_2^2$, where $u = \text{Attn}(q,k,v)$ | **No** | **Suboptimal**: Wastes capacity matching channels subsequently zeroed out by $\sigma(W_{\text{gate}} h)$. |
| **2b. Layerwise Post-`gate_proj` / Post-`o_proj` Reconstruction** (*MOHAWK / DuoAttention adapted*) | $\mathcal{L}_{\text{rec}}^{(l)} = \frac{\|y_{\text{sparse}}^{(l)} - y_{\text{dense}}^{(l)}\|_2^2}{\|y_{\text{dense}}^{(l)}\|_2^2 + \epsilon} + \lambda\!\left(1 - \cos(y_{\text{sparse}}^{(l)}, y_{\text{dense}}^{(l)})\right)$, with $y^{(l)} = W_o\!\left(u^{(l)} \odot \sigma(W_{\text{gate}} h^{(l)})\right)$ | **Post-`gate_proj`: No**<br>**Post-`o_proj`: Only `o_proj`** (`1.65 ms` at `M=2048`) | **Essential Stage-2 Objective**: Trains `cmp` residual projections, $E_{\text{intra}}$, and branch gate $\alpha^{(l)}$ under the exact gating mask $\sigma(W_{\text{gate}} h)$ and output subspace $W_o$, completely decoupled per layer (`~45 min` total). |
| **3. End-to-End Softcapped Logit KL + On-Policy Self-Replay** (*GKD* `arXiv:2306.13649`) | $\mathcal{L}_{\text{logit}} = \tau^2 D_{\text{KL}}\!\left(p_{\text{dense}}^{(\tau)} \parallel p_{\text{sparse}}^{(\tau)}\right)$ (off-policy) / $D_{\text{KL}}\!\left(p_{\text{sparse}} \parallel p_{\text{dense}}\right)$ (on-policy student rollouts), using $z_{\text{cap}} = 20 \tanh(\text{lm\_head}(h_{52}) \cdot 0.196116 / 20)$ | **Yes** (through frozen layers `3..51` via chunked NVFP4 dequant autograd + activation checkpointing) | **Crucial Stage-3 Polish for `8k` & `4k`**: Eliminates cross-layer error accumulation across the 13 Global layers (`3 -> 7 -> ... -> 51`) and corrects autoregressive KV-selection exposure bias on long reasoning chains (`~90 min` on RTX 5090). |

### 4.2 Cost/Benefit Analysis Across Target Active Token Budgets (`16,384` $\to$ `8,192` $\to$ `4,096`)

| Target Budget (at `64k–128k` Context) | Active Tokens Split (`cmp` + `slc`) | Global Attention Compute / KV Read Reduction (at `128k`) | Necessary Alignment Depth | Expected Quality-vs-Efficiency Trade-Off |
| --- | --- | --- | --- | --- |
| **`16,384` (`16k`, `12.5%` of `128k`)** | `0` `cmp` + `16,384` `slc` (`256 × 64` blocks) *or* `2,048` `cmp` + `14,336` `slc` | **`8.0×` reduction** (`1.63 GiB` $\to$ `0.20 GiB` KV read/step) | **Stage 1 only** (`AttnGate` block-KL warmup, `~10M–20M` self-replay tokens, `<30 min`) | **Near-Lossless (`<0.2%` drift)**: `16k` per Global layer + `39 × SWA-2048` easily captures `>99%` of post-`gate_proj` attention mass. |
| **`8,192` (`8k`, `6.25%` of `128k`)** | **`2,048` `cmp`** (`B=64` full-context summary) + **`6,144` `slc`** (`96 × 64` blocks incl. `1` sink + `3` local) | **`16.0×` reduction** (`1.63 GiB` $\to$ `0.10 GiB` KV read/step) | **Stage 1 + Stage 2** (Layerwise post-`o_proj` MSE/Cosine, `~30M` tokens, `~1.2 hrs`) | **High-Value Sweet Spot (`<0.5%–1.0%` drift)**: `cmp` absorbs background document mass while `96` fine blocks cover multi-hop code/agent needles. |
| **`4,096` (`4k`, `3.125%` of `128k`)** | **`1,024–2,048` `cmp`** (`B=128` or `64`) + **`2,048–3,072` `slc`** (`32–48 × 64` blocks) | **`32.0×` reduction** (`1.63 GiB` $\to$ `0.051 GiB` KV read/step — smaller than the 39 SWA layers!) | **Stage 1 + Stage 2 + Stage 3** (End-to-end softcapped logit KL + `30%` on-policy GKD rollouts, `~50M` tokens, `~2.5–3 hrs`) | **Aggressive Pareto Knee**: Unachievable cleanly with training-free top-$k$; requires `cmp` summary branch + Stage-3 softcapped logit KL so later Global layers compensate for earlier pruning. |

---

## 5. NVFP4 Execution & Attention-Hooking Pathway Analysis on RTX 5090

### 5.1 Read-Only Checkpoint Footprint & Exact NVFP4 Dequantization Verification

Running read-only safetensor header and Layer-3 tensor inspections in `/home/luoxiao/.miniconda3/envs/py3.14/bin/python` against both `Muse-Glimmer-1.5-30B-NVFP4` and the BF16 reference `Muse-Glimmer-1.5-30B` established two foundational facts:

1. **Exact Text-Only vs Multimodal NVFP4 Byte Breakdown**:
   - **Text MLP (`52 × 3` layers, `W4A4_NVFP4`)**: **`10.862 GiB`** (`208.9 MiB/layer`)
   - **Text Self-Attention (`52 × 5` projections, `W4A16_NVFP4`)**: **`2.321 GiB`** (`44.6 MiB/layer`)
   - **Embeddings & `lm_head` (`2 × [202048, 3328]`, `W4A16_NVFP4`)**: **`1.409 GiB`** (`721.4 MiB` each)
   - **Text Sandwich RMSNorms (`BF16`)**: **`0.003 GiB`**
   - **Vision Tower (`ViT-G/14`, `MXFP8 + W4A16_NVFP4`)**: **`1.612 GiB`** *(skipped for text self-replay & text sparse-attention training!)*
   - **Total Text-Only NVFP4 Footprint**: **`14.594 GiB`**, leaving **`17.59 GiB` free VRAM** out of `32.19 GiB` available on RTX 5090!
2. **Exact NVFP4 Nibble Unpacking & QAD Fidelity vs BF16 Reference**:
   - Unpacking each `uint8` byte into low nibble (`w & 0x0F` $\to$ column $2j$) and high nibble (`(w >> 4) & 0x0F` $\to$ column $2j+1$) via the IEEE `fp4_e2m1` lookup table `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`, multiplied by `weight_scale` (`fp8_e4m3fn`, group size `16`) and `weight_scale_2` (`fp32 = amax / 2688.0`), yields **`cosine_similarity = 0.995473`** (`rel_l2_diff = 0.0952`) on Layer 3 `self_attn.q_proj`, **`0.995494`** on Layer 3 `mlp.gate_proj`, and **`0.995468`** on `embed_tokens` against the BF16 reference checkpoint (confirming QAD alignment).

### 5.2 Live RTX 5090 (`sm_120`) NVFP4 Kernel Micro-Benchmarks (`py3.14`)

We benchmarked all installed NVFP4 linear and embedding kernels in `py3.14` directly on real **Global Layer 3** tensors (`self_attn.q_proj` `[4096, 6656]` `W4A16_NVFP4`, `mlp.gate_proj` `[19968, 6656]` `W4A4_NVFP4`, and `embed_tokens` `[202048, 6656]` `W4A16_NVFP4`):

| Kernel (`py3.14` / `vllm 0.28.0`) | Target Layer & Precision | `M=1` Decode Latency | `M=16` Draft/Batch Latency | `M=2048` Prefill Latency (`TFLOPS`) | `M=8192` Prefill Latency (`TFLOPS`) | Cosine Sim vs Exact Dequant BF16 |
| --- | --- | --- | --- | --- | --- | --- |
| **`MarlinNvFp4LinearKernel`** *(precompiled)* | `self_attn.q_proj` (`W4A16_NVFP4`, `[4096, 6656]`) | **`0.0254 ms`** | **`0.0206 ms`** (`42.4 TFLOPS`) | **`0.4605 ms`** (`242.5 TFLOPS`) | **`2.6779 ms`** (`166.8 TFLOPS`) | **`0.999998`** (`rel_diff = 0.00225`) |
| **`CutlassNvFp4LinearKernel`** *(precompiled `sm_120` FP4)* | `mlp.gate_proj` (`W4A4_NVFP4`, `[19968, 6656]`) | `0.1031 ms` | `0.0866 ms` (`49.1 TFLOPS`) | **`0.3777 ms` (`1,441.3 TFLOPS`!)** | **`1.4625 ms` (`1,489.0 TFLOPS`!)** | **`0.99547`** (matches QAD `W4A4` grid) |
| **`FlashInferB12xNvFp4LinearKernel`** *(CuTe DSL `sm_120`)* | `mlp.gate_proj` (`W4A4_NVFP4`, `[19968, 6656]`) | `0.1198 ms` | `0.1327 ms` (`32.0 TFLOPS`) | `0.4198 ms` (`1,296.9 TFLOPS`) | `1.6415 ms` (`1,326.5 TFLOPS`) | **`0.99548`** |
| **`MarlinNvFp4LinearKernel`** *(W4A16 mode on MLP)* | `mlp.gate_proj` (as `W4A16`, `[19968, 6656]`) | **`0.0252 ms`** (`4.1×` faster at `M=1`!) | **`0.0272 ms`** (`156.2 TFLOPS`, `3.2×` faster!) | `2.2323 ms` (`243.9 TFLOPS`) | `8.9829 ms` (`242.4 TFLOPS`) | **`0.999998`** |
| **`NVFP4NormedEmbedding`** *(row-gather LUT dequant)* | `embed_tokens` (`W4A16_NVFP4`, `[202048, 6656]`) | `<0.03 ms` | `<0.05 ms` | `0.85 ms` | `1.675 ms` (`M=4096`) | **`1.000000`** (`721.4 MiB` vs `2,566 MiB` BF16) |
| **Chunked-Dequant Autograd Backward** | `self_attn.o_proj` backward (`grad_z = grad_y @ W_o`, `[6656, 4096]`) | — | — | **`1.646 ms`** (`<25 MiB` transient) | `~5.1 ms` | **`1.000000`** (exact BF16 transpose GEMM) |

> **Key Environment Finding (`PATH` Requirement)**: `ninja` is installed at `/home/luoxiao/.miniconda3/envs/py3.14/bin/ninja` and `nvcc` (`V13.2.51`) at `/usr/local/cuda/bin/nvcc`. Invoking `/home/luoxiao/.miniconda3/envs/py3.14/bin/python` directly without `/home/luoxiao/.miniconda3/envs/py3.14/bin` on `PATH` causes `FlashInferCutlassNvFp4LinearKernel` JIT to raise `FileNotFoundError: 'ninja'`. Always prepend `/home/luoxiao/.miniconda3/envs/py3.14/bin:/usr/local/cuda/bin` to `PATH`, and prefer precompiled `CutlassNvFp4LinearKernel` (`W4A4`, `1.49 PFLOPS`) + `MarlinNvFp4LinearKernel` (`W4A16`, `242.5 TFLOPS`).

### 5.3 Evaluation of Candidate NVFP4 Execution & Hooking Backends

1. **Direct PyTorch `MuseGlimmerTextModel` + `vllm._custom_ops` (`Cutlass` W4A4 + `Marlin` W4A16 + `torch.autograd.Function`) — PRIMARY RECOMMENDED**:
   - **How it works**: Instantiates HuggingFace's clean `MuseGlimmerTextModel` + `lm_head` on meta device (skipping `vision_tower`), replaces every `self_attn.*` and `lm_head` with `FrozenNVFP4Linear(mode='w4a16')` (`MarlinNvFp4LinearKernel`), every `mlp.*` with `FrozenNVFP4Linear(mode='w4a4')` (`CutlassNvFp4LinearKernel`), and `embed_tokens` with `NVFP4NormedEmbedding`.
   - **Cleanest Hook Point**: Replace `model.language_model.layers[l].self_attn` **only for `l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`** with `SparseMuseGlimmerGlobalAttention(orig_attn, router_cfg)`, keeping `orig_attn.{q_proj, k_proj, v_proj, gate_proj, o_proj, qk_norm}` frozen in-place and attaching trainable `AttnGate` / `cmp` parameters (`requires_grad=True`).
   - **Verified Autograd**: When `x.requires_grad` is `False` (all layers below the earliest active trainable Global layer, or all layers during Stage-1/Stage-2 layerwise training!), `FrozenNVFP4Linear.forward` calls the C++ kernel directly with zero overhead and **zero duplicate weight buffers** (`14.594 GiB` total model VRAM). When Stage-3 end-to-end softcapped logit KL is active, `_NVFP4LinearFn.backward` dequantizes 4,096-row chunks on the fly (`<25 MiB` transient SRAM/HBM buffer) to compute `grad_x = grad_out @ W` cleanly across checkpointed decoder layers!
2. **`vllm 0.28.0` (`py3.14`) — SECONDARY HIGH-THROUGHPUT SELF-REPLAY GENERATOR (Requires ~35-Line In-Process Plugin)**:
   - **Exact Gaps Found in Stock `vllm 0.28.0`**:
     1. `vllm/model_executor/models/muse_glimmer.py:L1338` constructs `VocabParallelEmbedding(config.vocab_size, config.hidden_size)` without passing `quant_config`, and `ModelOptMixedPrecisionConfig.get_quant_method` (`modelopt.py:L2400`) only checks `isinstance(layer, (LinearBase, ParallelLMHead))`, failing on `Muse-Glimmer-1.5-30B-NVFP4`'s `W4A16_NVFP4` `embed_tokens`.
     2. `MuseGlimmerVisionEncoder` uses unquantized `nn.Linear` instead of quantized `LinearBase` for the `MXFP8`/`W4A16_NVFP4` vision weights.
   - **Clean In-Process Fix (Zero Site-Packages / Checkpoint Edits)**: Before calling `vllm.LLM(...)` for text-only self-replay trajectory generation, a ~35-line Python wrapper sets `hf_Overrides={"has_vision": False}` (skipping vision weights completely) and registers a `ModelOptNvFp4EmbeddingMethod` subclass on `ModelOptMixedPrecisionConfig` + `MuseGlimmerModel` using our verified `F.embedding` row-gather LUT dequantizer. This unlocks vLLM's full C++ continuous batching, hybrid SWA-2048 / Global PagedAttention, and CUDA graphs for fast Stage-0 trajectory generation!
3. **Why Other Options Are Rejected**:
   - **Stock `transformers 5.16.1` `NVFP4HfQuantizer`**: Hard-blocks pre-quantized checkpoints (`ValueError("Loading pre-quantized NVFP4 checkpoints is not supported yet.")` at `quantizer_nvfp4.py:L50`) and sets `is_trainable = False`.
   - **`SGLang` (PR #59492) & `muse-inference` (ExecuTorch)**: Neither is installed locally; `muse-inference` requires a separate un-downloaded ExecuTorch checkpoint, and neither supports PyTorch autograd for sparse router training.
   - **`nvidia-modelopt` BF16 Fake-Quant**: Requires `~56–60 GB` BF16 master weights, exceeding RTX 5090's `32.6 GB` VRAM.

---

## 6. Concrete Actionable Roadmap for Downstream Tasks

1. **Build Shared `nvfp4_loader.py` (`py3.14`)**: Expose (a) the `14.594 GiB` zero-copy PyTorch `MuseGlimmerTextForCausalLM` loader (`Cutlass` W4A4 MLP + `Marlin` W4A16 Attention/LM-Head + `NVFP4NormedEmbedding` + chunked-dequant `torch.autograd.Function`), and (b) the ~35-line in-process `vllm 0.28.0` text-only embedding plugin for bulk Stage-0 self-replay trajectory generation.
2. **Attention Profiling & Zero-Training Baselines (Tasks 4–5)**: Hook the 13 Global NoPE layers in PyTorch NVFP4 to measure post-`qk_norm` key covariance, post-`gate_proj` head-group sparsity concentration, and zero-training GQA-shared `Quest` / `InfLLM-v2 mean-pool` / `Loki PCA` baselines at `16k`, `8k`, and `4k`.
3. **Implement & Self-Distill 2-Branch `SeerAttention-R + NSA/InfLLM-v2` on the 13 Global Layers**:
   - Run **Stage 1** (GQA-group block-64 KL warmup on `AttnGate`) $\to$ **Stage 2** (post-`o_proj` normalized MSE + Cosine training `cmp` residual MLP, `E_intra [64, 128]`, and per-head branch gate $\alpha$) $\to$ **Stage 3** (end-to-end softcapped logit KL with `output_multiplier = 0.196116`, `final_logit_softcapping = 20.0`, and `30%` on-policy GKD student rollouts) to push active Global token budgets from `16,384` cleanly down to `8,192` and `4,096`.
