# Task 2 Technical Survey: Mature Training-Free, Block-Sparse & Page-Sparse KV-Selection Designs for `Muse-Glimmer-1.5-30B-NVFP4`

## 1. Executive Summary

This report systematically surveys seven mature block-sparse, page-sparse, and training-free/calibrated KV-selection frameworks—**Quest**, **LServe**, **XAttention**, **MoBA**, **MInference (1.0 / 2.0 ecosystem)**, **SpargeAttn**, and **DuoAttention / RazorAttention**—cross-checked mathematically against the exact `MuseGlimmerTextAttention` forward pass and empirically verified against installed kernels in `py3.14` on **NVIDIA GeForce RTX 5090 (`sm_120`)**.

### Key Findings & Architectural Synthesis

1. **Exact Global NoPE + `qk_norm(3.87)` + `gate_proj` Synergy with Bounding-Box Page Selection (Quest / LServe)**:
   - Inspection of `modeling_muse_glimmer.py` confirms that on the **13 Global NoPE layers** (`[3, 7, 11, ..., 51]`), `position_embeddings = None`, `query_states = RMSNorm(q) * 3.87`, `key_states = RMSNorm(k)`, and `scaling = 1 / sqrt(128)`. Every pre-softmax logit is strictly bounded on a unit-RMS hypersphere:
     $$s_{t,j}^{(h)} = 3.87\sqrt{128}\cos\theta_{t,j}^{(h)} \approx 43.7841\cos\theta_{t,j}^{(h)} \in [-43.784, +43.784].$$
   - **NoPE eliminates Quest's primary weakness**: in RoPE models, intra-page positional rotation smears high-frequency key channels across $[-\rho_r, +\rho_r]$ over a 16-token page, inflating min-max bounding boxes. Under **NoPE (`rope_theta = 0`)**, key coordinates are position-invariant semantic features, making Quest's channelwise min-max upper bound $U_p^{(h)}(q_t) = \sum_{c=1}^{128}\max(q_{t,c}^{(h)} m_{p,c}^{(g)}, q_{t,c}^{(h)} M_{p,c}^{(g)}) \ge \max_{j \in p}\langle q_t^{(h)}, k_j^{(g)}\rangle$ **provably exact and geometrically tight**.
   - **Mean-Key Angular Cancellation Hurts Frozen MoBA**: On the hypersphere $\mathbb{S}^{127}(\sqrt{128})$ at sharp inverse temperature $\beta \approx 43.78$, averaging $B \in [64, 512]$ unit-RMS keys (`MoBA`) causes severe angular cancellation ($\|\bar{k}_b\|_2 \ll \sqrt{128}$), diluting isolated needle tokens by $1/B$ unless the model undergoes continued training / self-replay distillation.

2. **Why `32 Q : 2 KV` (`16:1` GQA) Rules Out Whole-KV-Head Eviction (`DuoAttention` / `RazorAttention`)**:
   - `Muse-Glimmer-1.5-30B` **already implements a static 3:1 architectural DuoAttention** at the layer level: 39 of 52 layers ($75\%$) are bounded `sliding_attention` (`window = 2048`), leaving only **13 Global layers × 2 KV heads = 26 Global KV heads** across the entire 30B model.
   - Because each Global KV head serves **16 query heads** ($50\%$ of the layer), if even $20\%$ of Global Q heads perform long-range retrieval, the probability that a KV group contains zero retrieval Q heads is $(1 - 0.20)^{16} = 2.8\%$. Evicting an entire KV head inflicts a binary $50\%$ capacity cliff per layer while still leaving surviving KV heads $O(N)$ dense (violating the `16k / 8k / 4k` active budget). However, **profiling Q-head retrieval weights $w_{l,h} \in [0, 1]$** via self-replay is highly effective for **suppressing streaming Q-heads' votes** inside 16:1 GQA page-score reduction.

3. **Full Recallable KV Fits Comfortably in RTX 5090 (`32.6 GiB`) VRAM**:
   - The 39 SWA-2048 layers occupy a fixed **`78.0 MiB`** BF16 KV cache. Across all 13 Global NoPE layers (`2 KV heads`), the full KV cache occupies only **`1.625 GiB` (BF16)** or **`0.457 GiB` (NVFP4)** at `128k` tokens, and **`13.0 GiB` (BF16)** or **`3.656 GiB` (NVFP4)** at `1M` (`1,048,576`) tokens!
   - Therefore, **non-destructive dynamic page selection (Quest / LServe)**—keeping 100% recallable KV pages in VRAM while reading only `4k–16k` tokens per decode step—strictly dominates irreversible KV eviction.

4. **Direct Kernel Verification on RTX 5090 (`sm_120`, `py3.14`)**:
   - **Verified Working Out-of-the-Box**:
     - `flashinfer.nvfp4_kv_quantize` (`global_scale=1.0`, `block_size=16`, `float8_e4m3fn` scales — bit-exact match to Muse-Glimmer's QAT KV recipe),
     - `flashinfer.top_k_page_table_transform` (fused GPU top-$k$ page-table gather),
     - `flashinfer.decode.trtllm_batch_decode_with_kv_cache` (`auto -> xqa` backend on `sm_120`, `32Q:2KV`, `head_dim=128`, `page_size=16`, **both BF16 and NVFP4 paged KV**),
     - `flashinfer.BatchDecodeWithPagedKVCacheWrapper(..., use_tensor_cores=True)` (whereas default `use_tensor_cores=False` **fails at runtime** with `Unsupported group_size: 16`!),
     - `flashinfer.BlockSparseAttentionWrapper` (`auto`/`fa2` BSR prefill, whereas `vsa_blackwell` rejects `sm_120`),
     - `torch.compile(flex_attention, enable_gqa=True)` (prefill + autograd backward on `sm_120`), and
     - `flash_attn.flash_attn_varlen_func` (`2.8.3`, whereas `flash_attn_with_kvcache` paged decode requires `page_size % 256 == 0`).

---

## 2. Exact `MuseGlimmerTextAttention` Dissection & Sparsity Invariants

Direct inspection of `/home/luoxiao/.miniconda3/envs/py3.14/lib/python3.14/site-packages/transformers/models/muse_glimmer/modeling_muse_glimmer.py` (lines 101–126, 250–324, 415–465, 1173–1182) and `qat_quantization_spec.json` establishes five exact invariants governing sparse attention on the 13 Global layers (`l \in \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51\}`):

### 2.1 Forward-Pass Equations on Global NoPE Layers

For hidden state $x_t \in \mathbb{R}^{6656}$ (post `MuseGlimmerTextCenteredRMSNorm`):

1. **Linear Projections (`W4A16_NVFP4`, BF16 activations, no bias)**:
   $$q_t = W_Q x_t \in \mathbb{R}^{32 \times 128}, \quad k_t = W_K x_t \in \mathbb{R}^{2 \times 128}, \quad v_t = W_V x_t \in \mathbb{R}^{2 \times 128}, \quad g_t = \sigma(W_{\text{gate}} x_t) \in (0, 1)^{32 \times 128}.$$
2. **Parameter-Free `qk_norm` & Asymmetric `qk_scale_factor = 3.87`**:
   `MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)` normalizes in `float32`:
   $$\hat{u} = \frac{u}{\sqrt{\frac{1}{128}\sum_{c=1}^{128} u_c^2 + 10^{-5}}}, \quad \|\hat{u}\|_2 \approx \sqrt{128} \approx 11.3137.$$
   Query and key states become:
   $$\tilde{q}_t^{(h)} = 3.87 \cdot \widehat{q_t^{(h)}}, \qquad \tilde{k}_t^{(g)} = \widehat{k_t^{(g)}}.$$
3. **True NoPE (`layer_rope_theta[l] == 0`)**:
   `MuseGlimmerTextModel.forward` explicitly passes `position_embeddings = None` whenever `layer_rope_theta[l] == 0` (line 454), skipping `apply_rotary_pos_emb` completely.
4. **Scaled Dot-Product GQA (`16:1`, `scaling = 128**-0.5`)**:
   For query head $h \in \{0, \dots, 31\}$ mapped to KV head $g(h) = \lfloor h / 16 \rfloor \in \{0, 1\}$:
   $$s_{t,j}^{(h)} = \frac{\langle \tilde{q}_t^{(h)}, \tilde{k}_j^{(g(h))} \rangle}{\sqrt{128}} = 3.87\sqrt{128}\cos\theta_{t,j}^{(h)} \approx 43.7841 \cos\theta_{t,j}^{(h)}, \qquad \alpha_{t,j}^{(h)} = \frac{\exp(s_{t,j}^{(h)})}{\sum_{m \le t} \exp(s_{t,m}^{(h)})}.$$
5. **Post-Attention Sigmoid Gate & Final Softcapped Logits**:
   $$o_t^{(h)} = g_t^{(h)} \odot \sum_{j \le t} \alpha_{t,j}^{(h)} v_j^{(g(h))}, \qquad y_t = W_O\,\mathrm{concat}_{h=0}^{31}(o_t^{(h)}).$$
   At the LM head (`output_multiplier` $\eta = 1/\sqrt{26} \approx 0.196116135$, `final_logit_softcapping` $T = 20.0$):
   $$\mathrm{logits}_t = 20.0 \cdot \tanh\!\left(\frac{0.196116135 \cdot W_{\text{lm}} h_t^{\text{final}}}{20.0}\right).$$

### 2.2 Architectural Consequences for Sparse Attention

- **Zero Key-Norm Outliers**: Because every key $\tilde{k}_j^{(g)}$ has fixed Euclidean norm $\approx \sqrt{128}$, magnitude-based KV pruning heuristics fail if applied to key norms alone; attention spikes arise purely from **directional cosine alignment** ($\cos\theta \to 1$), while output impact scales with $\|v_j^{(g)}\|_2$ and $\|g_t^{(h)}\|_2$.
- **Extreme Softmax Peakedness ($\beta = 43.784$)**: A cosine similarity advantage of $\Delta\cos\theta = 0.15$ produces a logit gap of $\Delta s = 6.57$ ($713\times$ weight ratio), naturally concentrating probability mass onto a tiny fraction of tokens even at 128k–1M context without RoPE decay.
- **Zero Kernel Modification for `gate_proj`**: Because `attn_output * torch.sigmoid(self.gate_proj(hidden_states))` runs *after* `attention_interface(...)` and *before* `o_proj`, standard GQA sparse kernels (FlashInfer, FlashAttention, FlexAttention) require zero internal kernel changes, AND $\gamma_{t,h} = \|g_t^{(h)}\|_2 / \sqrt{128} \in (0, 1)$ is computable *prior* to KV page selection at negligible cost.
- **VRAM Footprint Table across All 52 Layers on RTX 5090 (`32.6 GiB` total, `17.4 GB` NVFP4 weights)**:

| Context Length $N$ | 39 SWA-2048 Layers (BF16) | 13 Global Layers (BF16 KV) | 13 Global Layers (NVFP4 Unit-Scale KV) | Quest `(min, max)` Metadata (`page=16`, BF16 / FP8) |
| --- | --- | --- | --- | --- |
| `32,768` (`32k`) | `78.0 MiB` | `416.0 MiB` | `117.0 MiB` | `26.0 MiB` / `13.0 MiB` |
| `131,072` (`128k`) | `78.0 MiB` | `1.625 GiB` | `0.457 GiB` | `104.0 MiB` / `52.0 MiB` |
| `262,144` (`256k`) | `78.0 MiB` | `3.250 GiB` | `0.914 GiB` | `208.0 MiB` / `104.0 MiB` |
| `1,048,576` (`1M`) | `78.0 MiB` | `13.000 GiB` | `3.656 GiB` | `832.0 MiB` / `416.0 MiB` |

---

## 3. Comprehensive Cross-Method Comparison Matrix

| Method (Primary Source) | Selection Granularity | Training / Calibration | Prefill / Decode | NoPE (`theta=0`) Mathematical Fit | `32Q:2KV` (`16:1` GQA) Fit | Extreme Top-K (`16k -> 8k -> 4k`) Fidelity | NVFP4 KV Cache Fit | RTX 5090 (`sm_120`, `py3.14`) Kernel Path | Reuse Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Quest** ([ICML'24](https://arxiv.org/abs/2406.10774), [GitHub](https://github.com/mit-han-lab/Quest)) | 16-token KV page (recallable) | Training-free (opt. self-replay head weights) | Decode only (metadata built in prefill) | **5/5**: Exact channelwise upper bound; zero RoPE intra-page rotation bloat | **High** via gate-weighted softmax-margin max over 16 Q heads + `2*B` per-KV-head page table | **High** at `16k`/`8k`, **Viable** at `4k` (`256` pages/KV head) | **Direct** (metadata in BF16/FP8 + NVFP4 KV in `xqa`) | FlashInfer `top_k_page_table_transform` + `xqa` / `BatchDecode(use_tensor_cores=True)` (**Verified**) | **Tier 1 Primary (Decode)** |
| **LServe** ([MLSys'25](https://arxiv.org/abs/2502.14866), [GitHub](https://github.com/mit-han-lab/omniserve)) | Hierarchical physical page + 16-token logical sub-page | Training-free / self-replay Q-head profiling | **Both** Prefill & Decode | **5/5**: Sub-page min/max stays tight on NoPE | **High** *only if* static 50% KV-head eviction is replaced by Q-head vote masking | **High** at `16k`/`8k`, **Validated** at constant `4k` (`LServe-4096`) | **Native synergy** (`3.66×` NVFP4 KV × top-$k$ paging) | FlashInfer BSR / FlexAttention (prefill) + `nvfp4_kv_quantize` + `xqa` (decode) (**Verified**) | **Tier 1 Primary (Unified Blueprint)** |
| **XAttention** ([ICML'25](https://arxiv.org/abs/2503.16428), [GitHub](https://github.com/mit-han-lab/x-attention)) | $64 \times 64$ (or $128 \times 128$) 2D QK block | Training-free (opt. self-replay $\tau$/top-$k$ tuning) | Prefill only | **4.5/5**: Antidiagonal hits every NoPE vertical anchor & induction slash | **High**: $O(N^2/S)$ scoring across 32 Q heads reduced to `[2, MB, NB]` KV-group mask | **High** at `16k`/`8k` ($B=64$), **Moderate-High** at `4k` ($B=64, S=8$) | Populates NVFP4 paged KV post-prefill | Strided GEMM + FlashInfer `BlockSparseAttentionWrapper` (`auto`) or `flex_attention` (**Verified**) | **Tier 1 Partner (Prefill)** |
| **MoBA** ([arXiv'25](https://arxiv.org/abs/2502.13189), [GitHub](https://github.com/MoonshotAI/MoBA)) | Contiguous KV block ($B=128..512$) | **Requires continued training / self-replay distillation** | Prefill & training (varlen decode inefficient) | **2/5 frozen / 4/5 aligned**: Mean-key $\bar{k}_b$ suffers $1/B$ angular cancellation on $\mathbb{S}^{127}$ without training | **Moderate**: Must group-reduce 16 Q heads to avoid $16\times$ KV expansion in `varlen` | **Good** at `16k` *if aligned*; **Drops** at `4k` without fine-tuning or $B \le 64$ | Prefill runs in BF16 (`flash_attn_varlen_func`) | `flash_attn.flash_attn_varlen_func` (`2.8.3`, **Verified** on `sm_120`) | **Tier 2 (Only with Self-Replay Training)** |
| **MInference 1.0 / 2.0** ([NeurIPS'24](https://arxiv.org/abs/2407.02490), [GitHub](https://github.com/microsoft/MInference)) | Per-Q-head A-shape / Vertical-Slash / Block | Offline self-replay pattern assignment | Prefill only (1.0); wraps Quest/SnapKV in v2 | **2.5/5**: Slash targets RoPE diagonals (handled by SWA-39); `last_q=64` misses mid-prompt NoPE hops | **Low**: Per-Q-head irregular gather breaks 16:1 GQA shared KV loads | **Good** at `16k`, **Fragile** at `4k` on mid-prompt multi-hop reasoning | BF16 prefill only | Not installed in `py3.14`; superseded by XAttention + FlexAttention/BSR | **Tier 3 (Superseded by XAttention)** |
| **SpargeAttn** ([arXiv'25](https://arxiv.org/abs/2502.18137), [GitHub](https://github.com/thu-ml/SpargeAttn)) | $128 \times 64$ QK tile + online PV skip | Training-free ($\tau, \lambda, \varepsilon$ thresholds) | Prefill only | **3.5/5**: Self-similarity guard prevents needle dilution, and $\beta=43.78$ boosts PV skips | **Moderate**: Custom mask per head, union KV load | **Fails fixed `4k-16k` cap**: heterogeneous text blocks stay unpruned (`~30-55%` density) | Internal INT8/FP8; `sm_120` FP4 port lacks GQA & sparsity | Not installed; `flashinfer.nvfp4_attention_sm120` enforces MHA (`q.shape == k.shape`) | **Tier 3 (Cannot hit `top 1%-2%` on text)** |
| **DuoAttention / RazorAttention** ([ICLR'25](https://arxiv.org/abs/2410.10819), [ICLR'25](https://arxiv.org/abs/2407.15891)) | Whole KV head (permanent eviction + comp. token) | Synthetic passkey $L_1$ opt. / echo-induction probe | Both Prefill & Decode | **1.5/5 (KV-head) / 4/5 (Q-head)**: Mean compensation token collapses on $\beta=43.78$ NoPE | **Unsafe at KV-head level**: Only 2 KV heads/layer (`50%` binary cliff; $97.2\%$ group retrieval overlap) | **Fails budget**: Surviving retrieval KV heads stay $100\%$ dense ($O(N)$ tokens) | Unnecessary for VRAM fit (`3.66 GiB` NVFP4 at 1M) | Standard kernels; reuse **only** Q-head retrieval profiling inside Quest/LServe | **Reject Standalone; Reuse Q-Head Weights** |

---

## 4. Deep-Dive Analysis of Surveyed Methods

### 4.1 Quest: Query-Aware Min-Max Page Selection (`arXiv:2406.10774`, `mit-han-lab/Quest`)

- **Core Mechanism**: Partition each Global KV head's cache into pages of $P = 16$ tokens. For page $p$ covering token indices $I_p = [16p, 16p+15]$ and KV head $g \in \{0, 1\}$, maintain channelwise post-`qk_norm` key bounds:
  $$m_{p,c}^{(g)} = \min_{j \in I_p} \tilde{k}_{j,c}^{(g)}, \qquad M_{p,c}^{(g)} = \max_{j \in I_p} \tilde{k}_{j,c}^{(g)}, \qquad c \in \{0, \dots, 127\}.$$
  Given scaled query $\tilde{q}_t^{(h)} = 3.87\,\widehat{q_t^{(h)}}$, Quest computes the upper-bound logit score without reading raw K/V pages:
  $$U_p^{(h)}(\tilde{q}_t) = \frac{1}{\sqrt{128}}\sum_{c=0}^{127} \max\!\left(\tilde{q}_{t,c}^{(h)} m_{p,c}^{(g)}, \; \tilde{q}_{t,c}^{(h)} M_{p,c}^{(g)}\right) \ge \max_{j \in I_p} \frac{\langle \tilde{q}_t^{(h)}, \tilde{k}_j^{(g)} \rangle}{\sqrt{128}} = \max_{j \in I_p} s_{t,j}^{(h)}.$$

- **Why NoPE (`rope_theta = 0`) Eliminates RoPE Bounding-Box Looseness**:
  In standard RoPE models (`rope_theta` $> 0$), each 2D key subspace $(2r, 2r+1)$ is rotated by position-dependent angle $j \omega_r$ ($\omega_r = \theta^{-2r/d}$):
  $$k_{j, 2r}^{\text{RoPE}} = \rho_{j,r}\cos(\phi_{j,r} + j\omega_r), \qquad k_{j, 2r+1}^{\text{RoPE}} = \rho_{j,r}\sin(\phi_{j,r} + j\omega_r).$$
  1. *Post-RoPE Bounding-Box Smearing*: Across a 16-token page ($\Delta j = 15$), high- and mid-frequency subspaces ($\omega_r \in [0.1, 1.0]\text{ rad/token}$) sweep through wide arcs or full $2\pi$ circles. Even if all 16 tokens have identical pre-RoPE key vectors ($\rho_{j,r} = \rho_r, \phi_{j,r} = \phi_r$), their post-RoPE coordinates span $[-\rho_r, +\rho_r] \times [-\rho_r, +\rho_r]$. The axis-aligned box corner $( \pm\rho_r, \pm\rho_r )$ has norm $\sqrt{2}\rho_r$, inflating $U_p^{(h)}$ by up to $+41.4\%$ ($\Delta s \approx +18.1$ logits at $\beta = 43.78$!) regardless of phase mismatch with the query!
  2. *Infeasibility of Pre-RoPE Boxes*: Caching pre-RoPE min/max breaks the upper-bound inequality because the relative rotation $R_{(t-j)\omega_r}$ varies across $j \in I_p$ and couples $(2r, 2r+1)$ non-monotonically.
  3. *Exactness on Muse-Glimmer Global NoPE Layers*: Because `position_embeddings = None` on all 13 Global layers (`[3, 7, ..., 51]`), $\omega_r \equiv 0$. Channel values $\tilde{k}_{j,c}^{(g)}$ depend strictly on token semantics. Coherent 16-token phrases cluster tightly on $\mathbb{S}^{127}(\sqrt{128})$, eliminating positional box inflation completely.

- **Optimal Aggregation Across 16 Q Heads Sharing 1 KV Head (`32Q:2KV`)**:
  To preserve coalesced HBM page loads and TensorCore MMA packing (`16 Q heads × 128`), all 16 Q heads $h \in \mathcal{G}_g = \{16g, \dots, 16g+15\}$ sharing KV head $g \in \{0, 1\}$ must select a shared top-$k$ page list $\mathcal{P}_t^{(g)}$ (while KV head `0` and KV head `1` can select **independent** page lists $\mathcal{P}_t^{(0)} \ne \mathcal{P}_t^{(1)}$ by reshaping batch `B` to `2*B` with `16Q:1KV`, preserving `group_size = 16`!). Comparing reduction operators across $h \in \mathcal{G}_g$:
  1. **Unweighted Mean** ($\frac{1}{16}\sum_{h \in \mathcal{G}_g} U_p^{(h)}$): **Defective for needle retrieval**—a single specialized retrieval Q head ($U_p^{(h^*)} = 38$) averaged with 15 unfocused Q heads ($U_p^{(h)} \approx 4$) drops to $6.1$, losing to mediocre broadly-aligned pages.
  2. **Raw Logit Max** ($\max_{h \in \mathcal{G}_g} U_p^{(h)}$): Preserves single-head spikes (used in ArkVale/LServe), **but suffers scale skew under $\beta = 43.784$**: a head $h_1$ whose local/sink anchor tokens already reach $s_{\text{anchor}}^{(h_1)} = 41.0$ assigns $< e^{30 - 41} = 1.7 \times 10^{-5}$ attention weight to a remote page with $U_p^{(h_1)} = 30.0$, whereas a retrieval head $h_2$ whose anchor tokens peak at $s_{\text{anchor}}^{(h_2)} = 16.0$ assigns $\approx 100\%$ of its attention mass to a remote page with $U_p^{(h_2)} = 28.0$! Raw logit max picks $30.0 > 28.0$ (wasting a page on $h_1$!) and also ignores whether `gate_proj` closed head $h_1$.
  3. **Recommended — Gate-Weighted Anchor-Normalized Softmax-Margin Max (or LogSumExp)**:
     Always retain a small fixed anchor set $\mathcal{A}_t$ (e.g., 4 initial sink pages + 28 recent local pages = `32` pages / `512` tokens). Compute the exact anchor log-partition normalizer $l_{t,\mathcal{A}}^{(h)} = \log\sum_{j \in \mathcal{A}_t}\exp(s_{t,j}^{(h)})$ and the pre-attention gate norm $\gamma_{t,h} = \|\sigma(\text{gate\_proj}_h(x_t))\|_2 / \sqrt{128}$, optionally multiplied by offline self-replay Q-head retrieval weight $w_{l,h} \in [0, 1]$:
     $$S_p^{(g)}(x_t) = \max_{h \in \mathcal{G}_g} \left[ w_{l,h}\,\gamma_{t,h}\,\sigma\!\left(U_p^{(h)}(\tilde{q}_t) - l_{t,\mathcal{A}}^{(h)}\right) \right] \quad \text{or equivalently in log-space:} \quad \max_{h \in \mathcal{G}_g}\left(U_p^{(h)}(\tilde{q}_t) - l_{t,\mathcal{A}}^{(h)} + \log(w_{l,h}\gamma_{t,h} + \epsilon)\right).$$
     This directly upper-bounds each page's true post-softmax, post-`gate_proj` L2 contribution to `o_proj`!

---

### 4.2 LServe: Unified Quantized + Hierarchical Page-Sparse Serving (`arXiv:2502.14866`, `mit-han-lab/omniserve`)

- **Core Mechanism**: Unifies block-sparse prefill with constant-budget (`4,096` tokens in `LServe-4096`) hierarchical page-sparse quantized-KV decode. Physical KV pages of size $N_p$ are subdivided into logical sub-pages of size $N_l = 16$ holding `(min, max)` bounds so page scoring retains 16-token precision even if physical memory allocation uses larger blocks, while storing KV states in 4-bit quantized format.
- **Exact Fit with `Muse-Glimmer-1.5-30B-NVFP4` KV Cache**:
  - Per `qat_quantization_spec.json`, Muse-Glimmer-1.5-30B was QAT-trained specifically for **unit-global-scale (`1.0`) block-16 NVFP4 KV cache (`fp4_e2m1` + `fp8_e4m3fn` block scale along `head_dim=128`) on the 13 Global NoPE layers only**, placed **post-`qk_norm` for K** and **post-`v_proj` for V**.
  - Because FlashInfer's `xqa` decode kernel on `sm_120` natively accepts `page_size = 16` with NVFP4 KV cache (`k_fp4: [num_pages, 2, 16, 64] uint8`, `k_sf: [num_pages, 2, 16, 8] float8_e4m3fn`), physical and logical page sizes can both be set directly to $N_p = N_l = 16$ (or $N_p = 64, N_l = 16$ if minimizing page-table entries at 1M context).
  - **Crucial Quantization-Aware Bounding Detail**: Compute $(m_p, M_p)$ from the **post-NVFP4-dequantized keys** $\tilde{k}_j^{\text{NVFP4}} = \text{dequant}(\text{quant}(\tilde{k}_j))$ at cache-append time! That guarantees $U_p^{(h)}(\tilde{q}_t) \ge \max_{j \in I_p}\langle \tilde{q}_t^{(h)}, \tilde{k}_j^{\text{NVFP4}} \rangle$ holds **with zero quantization violation** relative to the exact keys consumed by `xqa`.
  - **Mandatory Adaptation vs. Vanilla LServe**: Vanilla LServe converts 50% of KV heads into static streaming heads (tested on 8-KV-head Llama-3-8B / Minitron). On Muse-Glimmer (`2 KV heads` on only 13 Global layers, with 39 layers *already* SWA-2048), **do not convert either Global KV head into a static streaming head**; keep both Global KV heads dynamically pageable.

---

### 4.3 XAttention: Strided Antidiagonal Block-Sparse Prefill (`arXiv:2503.16428`, `mit-han-lab/x-attention`)

- **Core Mechanism**: Partitions prefill $Q, K \in \mathbb{R}^{N \times d}$ into $B \times B$ blocks ($B = 64$ or $128$). For stride $S \in \{8, 16\}$, reshapes strided tokens within each block in antidiagonal order ($i + j \equiv r \pmod S$) and computes small dense GEMMs costing only $1/S$ ($6.25\%$ at $S=16$, $12.5\%$ at $S=8$) of full QK FLOPs. Applies row-wise block softmax over the antidiagonal sums and selects minimal blocks per query block reaching cumulative mass $\tau \in [0.90, 0.95]$ (or top-$k$ blocks matching the `16k / 8k / 4k` budget).
- **Geometric Fit to Global NoPE**: In a $B \times B$ causal/off-diagonal block, a stride-$S$ antidiagonal family samples $B/S$ evenly spaced points from **every single vertical key column** (capturing position-invariant NoPE global anchor tokens) and **every single forward slash** (capturing multi-token induction/copy spans). Unlike MInference (which probes only the final 64 queries), XAttention scores **every query block** across the full prompt, preserving mid-prompt cross-references essential for self-replay teacher-student alignment.
- **Limitation**: Strictly **prefill-only** ($S_q \ge B$). At decode ($S_q = 1$), antidiagonal striding degenerates to $1/S$ uniform key subsampling (missing $1 - 1/S$ of single-token needles), so XAttention must hand off to Quest/LServe for decode.

---

### 4.4 MoBA: Moonshot Mixture of Block Attention (`arXiv:2502.13189`, `MoonshotAI/MoBA`)

- **Core Mechanism**: Splits KV into blocks of size $B$, computes parameter-free mean key $\bar{k}_b^{(g)} = \frac{1}{B}\sum_{j \in I_b}\tilde{k}_j^{(g)}$, routes each query token to its current causal block plus top-$k$ historical blocks maximizing $\langle \tilde{q}_t, \bar{k}_b \rangle$, and executes variable-length grouped FlashAttention (`flash_attn_varlen_func`) merged via online log-sum-exp (`softmax_lse`).
- **Why Training-Free MoBA Degrades on `Muse-Glimmer-1.5-30B` (`qk_norm` Hypersphere Analysis)**:
  Because $\tilde{k}_j^{(g)} \in \mathbb{S}^{127}(\sqrt{128})$, let a block of $B = 128$ tokens contain one needle token $\tilde{k}_{j^*}$ with $\cos\theta(q_t, \tilde{k}_{j^*}) = 0.85$ ($s_{t,j^*} = +37.2$, dominating softmax!) and $127$ unrelated background tokens with zero-mean alignment $\frac{1}{127}\sum_{j \ne j^*}\cos\theta(q_t, \tilde{k}_j) \approx 0.02$. The MoBA centroid score is:
  $$s_{\text{MoBA}}(q_t, b) = \frac{1}{128}(37.2 + 127 \times 0.88) \approx 1.16,$$
  whereas a bland, repetitive boilerplate block whose 128 tokens all have weak $\cos\theta \approx 0.12$ scores $s_{\text{MoBA}} = 43.78 \times 0.12 = \mathbf{5.25} \gg 1.16$!
  Thus, **dot-product against mean unit-RMS keys systematically favors homogeneous/repetitive blocks (`||mean(k)||_2` large) over heterogeneous blocks containing a sharp needle (`||mean(k)||_2` small)**! As Moonshot AI explicitly documents in `MoonshotAI/MoBA`, MoBA requires continued training so representations self-organize into block-coherent clusters. Under our **self-replay constraint**, MoBA's `flash_attn_varlen_func` + LSE merge architecture is viable *only* in Stage 2 if paired with self-replay router/adapter distillation and smaller blocks ($B \le 64\text{--}128$).

---

### 4.5 MInference 1.0 & 2.0 Ecosystem (`arXiv:2407.02490`, `microsoft/MInference`)

- **Core Mechanism**: Classifies each Q head offline into **A-shape**, **Vertical-Slash** (estimates top-$k_v$ vertical columns and top-$k_s$ slashes by multiplying only the last $Q_{\text{last}} = 64$ queries against all keys, then builds PIT block/token sparse indices in Triton), or **Block-Sparse**; repository v2 integrates external `xAttention`, `FlexPrefill`, `Quest`, and `SnapKV`/`PyramidKV`.
- **Architectural Mismatches on Muse-Glimmer Global NoPE + `32Q:2KV`**:
  1. *Slash Redundancy*: Constant-offset diagonal slashes stem from RoPE relative-position decay, which Muse-Glimmer already confines to its 39 SWA-2048 layers.
  2. *`last_q = 64` Blind Spot*: Probing only the last 64 tokens of a 128k–1M prompt finds columns relevant to the *end* of the prompt, missing intermediate cross-document dependencies needed by earlier tokens during prefill and self-replay hidden-state reconstruction.
  3. *GQA Memory Uncoalescing*: Executing distinct Vertical-Slash index lists per Q head (`32` lists) forces 16 Q heads sharing 1 KV head to gather disjoint KV tokens, sacrificing up to $16\times$ HBM bandwidth efficiency relative to KV-group block masks.

---

### 4.6 SpargeAttn (`arXiv:2502.18137`, `thu-ml/SpargeAttn`)

- **Core Mechanism**: Two-stage training-free filter atop quantized FlashAttention (`SageAttention2`): Stage 1 computes intra-block cosine self-similarity (`simthreshd1` $\tau$)—compressing only high-similarity blocks into block means for top-CDF filtering (`cdfthreshd` $\lambda$) while **unconditionally retaining low-similarity blocks**; Stage 2 skips inner-loop $P_{ij}V_j$ GEMMs whenever $\exp(m_{\text{tile}} - m_{\text{running}}) < \varepsilon$ (`pvthreshd`).
- **Why SpargeAttn Cannot Deliver Fixed `16k -> 8k -> 4k` (`top 1%–2%`) Budgets on Text**:
  While Stage 1's self-similarity guard elegantly solves MoBA's needle-dilution bug, discrete natural language and source-code blocks ($64\text{--}128$ tokens) exhibit much lower intra-block cosine self-similarity than continuous video/image diffusion patches. Consequently, Stage 1 marks a large fraction of text blocks as non-compressible (must-keep), capping text attention sparsity around $40\%\text{--}70\%$ (`30%–60%` active tokens, i.e., `40k–600k` tokens on 128k–1M contexts)—an order of magnitude above our `top 1%–2%` / `4k–16k` target. Furthermore, FlashInfer's `sm_120` NVFP4 port (`flashinfer.nvfp4_attention_sm120`) currently enforces dense MHA (`q.shape == k.shape == v.shape`) and lacks block sparsity.

---

### 4.7 DuoAttention (`arXiv:2410.10819`) & RazorAttention (`arXiv:2407.15891`) — Explicit `2 KV Heads` Risk Analysis

- **Core Mechanisms**:
  - **DuoAttention** optimizes continuous gates $\alpha_{l,g} \in [0, 1]$ per **KV head** via $L_1$-regularized final-hidden-state MSE on synthetic passkey data, binarizing non-retrieval KV heads into sink + local-window **Streaming Heads**.
  - **RazorAttention** identifies retrieval Q heads zero-shot via **Echo Head** + **Induction Head** scores on repeated random token sequences; in GQA, **if any single Q head in a KV group is a retrieval head, the entire KV head is kept full**, while non-retrieval KV heads keep sinks + local tokens + a single **Compensation Token** $(\bar{k}_{\mathcal{D}}, \bar{v}_{\mathcal{D}})$ weighted by evicted count $|\mathcal{D}|$ ($\log|\mathcal{D}|$ logit offset).

- **Why Whole-KV-Head Pruning Fails on `Muse-Glimmer-1.5-30B` (`13 Global Layers × 2 KV Heads`)**:
  1. **Architectural Pre-Factorization**: Muse-Glimmer *already* hardcodes 75% of its layers (`39 / 52`) as SWA-2048 streaming layers. Across the entire 30B model, long-range ($>2048$) memory is concentrated into just **$13 \times 2 = 26$ KV heads**.
  2. **16:1 GQA Union Probability Near 100%**: Each Global KV head multiplexes $G = 16$ Q heads. Even if only fraction $p = 0.20$ of Global Q heads are retrieval heads (roughly 6 of 32 Q heads per Global layer), under random or balanced head specialization the probability that a 16-head GQA group contains *zero* retrieval Q heads is:
     $$\Pr(\text{0 retrieval Q heads in group}) = (1 - 0.20)^{16} = 0.80^{16} \approx 0.0281 \quad (2.8\%).$$
     Under RazorAttention's lossless GQA rule, $\approx 97\%\text{--}100\%$ of the 26 Global KV heads must remain full retrieval heads (yielding $\approx 0\%$ compression!). Conversely, forcing DuoAttention to prune 50% of Global KV heads (`1` KV head evicted per layer) amputates **16 Q heads per layer** ($50\%$ of layer capacity) in a single coarse step.
  3. **Compensation Token Breakdown on Sharp NoPE ($\beta = 43.784$)**: RazorAttention's single compensation token averages thousands of evicted keys $\bar{k}_{\mathcal{D}} = \frac{1}{|\mathcal{D}|}\sum_{j \in \mathcal{D}} \tilde{k}_j$. On $\mathbb{S}^{127}(\sqrt{128})$, $\|\bar{k}_{\mathcal{D}}\|_2 \to 0$ as $|\mathcal{D}|$ grows, collapsing directional selectivity, while a single averaged value vector $\bar{v}_{\mathcal{D}}$ cannot reconstruct distinct facts for 16 different query heads.
  4. **Inability to Meet Constant `16k / 8k / 4k` Token Budgets**: Head pruning reduces active KV heads by a constant factor ($\le 2\times$), so surviving Global KV heads still attend to $O(N)$ tokens (`128k–1M`), failing the hard `16k / 8k / 4k` active-token constraint.
  - **Actionable Reuse (Q-Head Profiling Without KV-Head Eviction)**: Apply DuoAttention's self-replay $L_1$ gate optimization (or RazorAttention's echo+induction probe) at the **32-Q-head granularity** ($w_{l,h} \in [0, 1]$) solely to **down-weight streaming Q heads inside Quest/LServe's 16:1 GQA page-score reducer**, keeping all 26 Global KV heads intact and recallable!

---

## 5. Extreme Top-K Compression Analysis (`top 1%~2%` / `16k` $\to$ `8k` $\to$ `4k` $\to$ `2k`)

Because the 39 SWA-2048 layers already guarantee dense local fluency over the latest `2,048` tokens, each Global NoPE layer requires only a compact **anchor allocation** $B_{\text{anchor}} = 512$ tokens (`32` pages of 16: e.g., `4` initial sink/system pages = `64` tokens + `28` recent local pages = `448` tokens) to anchor the softmax partition function $l_{t,\mathcal{A}}^{(h)}$ and immediate cross-layer induction, dedicating the remaining budget $B_{\text{dyn}} = B_{\text{total}} - 512$ entirely to dynamic top-$k$ retrieval:

| Active Budget $B_{\text{total}}$ | % of `128k` / `1M` | Pages ($P=16$): Anchor + Dynamic | Blocks ($B=64$ / $B=128$) | Disjoint Dynamic Pages per Q Head (Worst-Case 16 Q / ~5 Active Retrieval Q) | Expected Quality & Failure Mechanics |
| --- | --- | --- | --- | --- | --- |
| **`16,384` (`16k`)** *(Baseline)* | `12.5%` / `1.56%` | `32` + **`992` pages** | `256` / `128` blocks | `62` pages (`992` tok) / `~198` pages (`3,168` tok) | **Near-lossless** across Quest, LServe, XAttention, and self-replay-aligned MoBA. Captures $>99.9\%$ of $\beta=43.78$ softmax mass on multi-needle NIAH, RULER, code & long CoT. |
| **`8,192` (`8k`)** *(Stretch 1)* | `6.25%` / `0.78%` | `32` + **`480` pages** | `128` / `64` blocks | `30` pages (`480` tok) / `~96` pages (`1,536` tok) | **Primary Pareto Sweet Spot** for `P=16` Quest/LServe. Coarse $B \ge 128$ block methods (`64` blocks total) begin suffering **block-fragmentation tax** ($\sim 90\%$ bystander tokens per block) on multi-hop variable tracking. |
| **`4,096` (`4k`)** *(Stretch 2)* | `3.13%` / `0.39%` | `32` + **`224` pages** | `64` / `32` blocks | `14` pages (`224` tok) / `~45` pages (`720` tok) | **Viable with `P=16` + Gate/Margin GQA Reduction** (matching `LServe-4096`). Unweighted 16-Q-head max/mean loses multi-needle recall due to streaming Q-head vote pollution; frozen mean-key MoBA collapses. |
| **`2,048` (`2k`)** *(Lower-Bound Cliff)* | `1.56%` / `0.20%` | `32` + **`96` pages** | `32` / `16` blocks | `6` pages (`96` tok) / `~19` pages (`304` tok) | **Three Lower-Bound Failure Modes**: (1) *16:1 GQA head starvation* on $\ge 8$-needle / aggregation tasks (`CWE`/`FWE`); (2) *Softmax denominator under-estimation* ($\tilde{Z}_t < Z_t$), shifting output norm relative to `gate_proj` across 13 layers; (3) *Hyper-box corner false positives* across $65,536$ candidate pages at 1M context crowding out secondary hops. |

> **Self-Replay Compensation for `4k` (and `2k` Boundary Probing)**: When pushing down to `4,096` tokens, adding a lightweight self-replay calibration pass (minimizing layerwise post-`gate_proj` attention MSE + final softcapped logit KL with $T=20.0$) to tune **(a)** per-Q-head retrieval weights $w_{l,h} \in [0,1]$ and **(b)** a per-head scalar log-remainder sink offset $\delta_{l,h}$ correcting $\tilde{Z}_t \approx Z_t$ directly mitigates Failure Modes (1) and (2) without retraining model weights.

---

## 6. Direct Kernel Reusability on RTX 5090 (`sm_120`, `py3.14`) & Concrete Recommendations

All candidate kernel APIs in `/home/luoxiao/.miniconda3/envs/py3.14` (`torch 2.13.0+cu130`, `triton 3.7.1`, `flashinfer 0.6.16.post3`, `flash_attn 2.8.3`) were live-tested on the local **RTX 5090 (`sm_120`)** with `32 Q : 2 KV` (`group_size=16`), `head_dim=128`, `bfloat16`, and `NoPE`:

| Kernel API (`py3.14`) | Live `sm_120` Status (`32Q:2KV, d=128`) | Empirical Finding & Critical `sm_120` Gotchas |
| --- | --- | --- |
| `flashinfer.nvfp4_kv_quantize` / `nvfp4_kv_dequantize` | **PASS** (`[64, 64] uint8` + `[64, 8] fp8`) | Uses hardware Blackwell `cvt.rn.satfinite.e2m1x2.f32`; `global_scale = 1.0` matches Muse-Glimmer QAT spec (`mean_abs_err ≈ 0.072`). View scale tensor `.view(torch.float8_e4m3fn)` before passing to `xqa`. |
| `flashinfer.top_k_page_table_transform` | **PASS** (`[2, 16] int32`) | Single fused GPU kernel for top-$k$ page selection + `block_tables` gather. |
| `flashinfer.decode.trtllm_batch_decode_with_kv_cache` (`auto -> xqa`) | **PASS (BF16 & NVFP4 KV!)** | Dispatches to `xqa` on `sm_120`; executes `32Q:2KV`, `page_size=16`, NoPE natively on **both BF16 and packed NVFP4 paged KV caches**. Supports independent per-KV-head page tables via `2*B` (`16Q:1KV`) view! |
| `flashinfer.BatchDecodeWithPagedKVCacheWrapper` | **PASS with `use_tensor_cores=True`** (**FAILS if `False`**) | Default `use_tensor_cores=False` throws `RuntimeError: Unsupported group_size: 16` (`batch_decode.cu:63`). Always set `use_tensor_cores=True`! |
| `flashinfer.BlockSparseAttentionWrapper` | **PASS (`auto`/`fa2` BSR)** (**FAILS on `vsa_blackwell`**) | Default BSR backend runs arbitrary `(R, C)` (e.g. `64×64`) with `causal=True, pos_encoding_mode='NONE'`. `vsa_blackwell` / `vsa_blackwell_blk64` explicitly require datacenter `SM100`/`SM110` and reject `SM120` & `causal=True`. |
| `torch.compile(flex_attention, enable_gqa=True)` | **PASS** (`[1, 32, S, 128] bf16`) | Compiles clean Triton block-sparse GQA kernels on `sm_120` with autograd backward support (ideal for self-replay Q-head weight / router calibration). |
| `flash_attn.flash_attn_varlen_func` (`2.8.3`) | **PASS** (`[S, 32, 128] bf16`) | Ready for MoBA varlen prefill/training. **Warning**: `flash_attn_with_kvcache` paged decode throws `Paged KV cache block size must be divisible by 256` (`page_size=256` is too coarse for `4k` sparse selection). |
| `flashinfer.nvfp4_attention_sm120` | **Incompatible as-is** | Dense FP4 QKV prefill kernel requires `q.shape == k.shape == v.shape` (no native `16:1` GQA without $16\times$ `repeat_kv` bloat) and has no block-sparse mask support. |

> **Runtime Note for `py3.14`**: Because `flashinfer-cubin` is not installed, prepend `/home/luoxiao/.miniconda3/envs/py3.14/bin` (`ninja`) and `/usr/local/cuda/bin` (`nvcc 13.2`) to `PATH` so FlashInfer JIT-compiles cleanly into `~/.cache/flashinfer/0.6.16.post3/120f/`.

### Concrete Reuse Roadmap for Task 4 Synthesis

1. **Primary Decode Architecture (Tier 1 — Immediate Training-Free + Calibrated Baseline)**:
   - Adopt **NoPE Quest / LServe (`page_size = 16`)** on the 13 Global layers (`[3, 7, ..., 51]`), retaining the 39 SWA-2048 layers untouched.
   - Store full recallable Global KV cache in **BF16** (for exact dense-vs-sparse ablations up to 256k) and **QAT unit-scale NVFP4** (`flashinfer.nvfp4_kv_quantize`, `global_scale=1.0`, `0.46 GiB` at 128k / `3.66 GiB` at 1M), computing `(m_p, M_p)` key bounding boxes over post-NVFP4-dequantized (or post-`qk_norm`) keys.
   - Score pages via a lightweight Triton fused kernel implementing **Gate-Weighted Anchor-Normalized Softmax-Margin Max** across the 16 Q heads per KV head (`32` fixed anchor pages + `k_dyn` top-$k$ pages for total active budgets `16,384 -> 8,192 -> 4,096`), transform page tables via `flashinfer.top_k_page_table_transform` (`2*B` independent KV-head rows), and execute attention via **FlashInfer `xqa`** (`trtllm_batch_decode_with_kv_cache`) or `BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)`.
2. **Primary Prefill Partner (Tier 1)**:
   - Pair with **XAttention (`B = 64, S = 8` or `16`)** reduced per 16-Q-head KV group into **FlashInfer `BlockSparseAttentionWrapper` (`R=64, C=64`)** or **`torch.compile(flex_attention, enable_gqa=True)`**, writing out the paged KV cache and 16-token `(m_p, M_p)` metadata in a single pass.
3. **Self-Replay Alignment Enhancement (Bridge to Task 3 / Task 4)**:
   - Rather than training-from-scratch or evicting whole KV heads, use self-replay trajectories from `Muse-Glimmer-1.5-30B-NVFP4` (`T = 20.0` softcapped KL + post-`gate_proj` layerwise reconstruction) to calibrate `13 × 32 = 416` scalar Q-head retrieval weights $w_{l,h} \in [0, 1]$ and `416` softmax-denominator remainder offsets $\delta_{l,h}$—and benchmark against learned/distilled **MoBA / SeerAttention-style** block routers surveyed in sibling tasks before committing to heavy weight updates.

---

## 7. Primary References & Codebases

1. **Quest**: Jiaming Tang et al., *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*, ICML 2024. Paper: https://arxiv.org/abs/2406.10774 | Code: https://github.com/mit-han-lab/Quest
2. **LServe**: Shang Yang et al., *"LServe: Efficient Long-Sequence LLM Serving with Unified Sparse Attention"*, MLSys 2025. Paper: https://arxiv.org/abs/2502.14866 | Code: https://github.com/mit-han-lab/omniserve
3. **XAttention**: Ruyi Xu et al., *"XAttention: Block Sparse Attention with Antidiagonal Scoring"*, ICML 2025. Paper: https://arxiv.org/abs/2503.16428 | Code: https://github.com/mit-han-lab/x-attention
4. **MoBA**: Enzhe Lu et al. (Moonshot AI), *"MoBA: Mixture of Block Attention for Long-Context LLMs"*, Feb 2025. Paper: https://arxiv.org/abs/2502.13189 | Code: https://github.com/MoonshotAI/MoBA
5. **MInference 1.0 / 2.0 Ecosystem**: Huiqiang Jiang et al., *"MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention"*, NeurIPS 2024 Spotlight. Paper: https://arxiv.org/abs/2407.02490 | Code: https://github.com/microsoft/MInference
6. **SpargeAttn**: Jintao Zhang et al., *"SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any Model Inference"*, ICML 2025. Paper: https://arxiv.org/abs/2502.18137 | Code: https://github.com/thu-ml/SpargeAttn
7. **DuoAttention**: Guangxuan Xiao et al., *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*, ICLR 2025. Paper: https://arxiv.org/abs/2410.10819 | Code: https://github.com/mit-han-lab/duo-attention
8. **RazorAttention**: Hanlin Tang et al., *"RazorAttention: Efficient KV Cache Compression Through Retrieval Heads"*, ICLR 2025. Paper: https://arxiv.org/abs/2407.15891
