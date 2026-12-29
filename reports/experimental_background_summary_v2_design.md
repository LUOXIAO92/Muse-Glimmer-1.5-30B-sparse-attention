# `[Experimental]` Additive-Percentage (`+r_bg`) Entropy-Gated Background Summary v2 — Mathematical & Architectural Design Note

**Status**: Experimental prototype module (`Task 48`, strictly zero-conflict with v1 `BackgroundSummaryBranch` / `OnlineLSEBranchFusion` and `NoPE-Indexer` runtime kernels; ready for end-to-end 30B wiring in `Task 49`).

**Deliverables**:
- Core PyTorch + Triton module: [`src/muse_sparse/attention/experimental_bg_summary_v2.py`](../src/muse_sparse/attention/experimental_bg_summary_v2.py)
- Backward-compatible v1 module with opt-in v2 re-exports: [`src/muse_sparse/attention/background_summary.py`](../src/muse_sparse/attention/background_summary.py)
- High-power paired statistical sweep harness: [`src/muse_sparse/eval/paired_bg_ratio_eval.py`](../src/muse_sparse/eval/paired_bg_ratio_eval.py)
- Unit, synthetic dominance, Triton parity, and overhead tests: [`tests/test_experimental_bg_summary_v2.py`](../tests/test_experimental_bg_summary_v2.py)

---

## 1. Root-Cause Diagnosis of v1 Background Summary Trade-Offs

Empirical v1 evaluations in [`reports/nope_indexer_benchmarks_and_prefill.md`](nope_indexer_benchmarks_and_prefill.md) established that enabling v1 `Background Summary` (`MUSE_SPARSE_BACKGROUND_SUMMARY=1`) reduced `32k` diffuse long-document softcapped KL by **`-3.1%`** on `NVFP4` (`0.1214` vs `0.1253`) and **`-8.7%`** on `GGUF Q4_K_M` (`0.0772` vs `0.0846`), yet simultaneously degraded sharp localized retrieval and UI grounding (`RULER 4-Len @ 1k`: `91.54%` vs `93.65%` on `NVFP4`; `RULER 4-Len @ 4k`: `98.46%` vs `99.42%` on `GGUF Q4_K_M`; `ScreenSpot-Pro @ 1k`: `60.42%` vs `64.58%`) and added prefill/decode overhead (`33.76 s` vs `30.87 s` `256k` `vLLM` TTFT).

Four distinct mathematical and systems root causes explain every observed regression:

1. **Exact-Page Budget Cannibalization**: v1 enforced strict sum conservation (`anchor_tokens + slc_dyn_tokens + N_bg <= B_eff`), deducting summary slots directly from exact `P = 16` dynamic pages. At `B = 4,096`, `BG ON` removed **`32` exact pages (`-14.3%` of dynamic pages: `224 -> 192`)**; at `B = 1,024`, it removed **`4` exact pages (`-8.3%`: `48 -> 44`)**. On marginal needle-retrieval prompts, dropping exact pages lowers top-K needle recall before attention fusion even executes.
2. **Low-Entropy Needle Dilution Under Soft Sigmoid Online-LSE**: v1 computed a strictly positive merge weight from a smooth sigmoid over `L_bg + ln(gamma_rem) + psi - L_slc`. Because the logistic sigmoid never hits exact zero, sharp needle-retrieval heads (`p_max >= 0.90`) still suffered residual convex blending toward the diffuse haystack value mean, while the heuristic horizon cap `gamma_rem = min(1, B_slc / N_rem)` and negative bias `delta = -2.0` under-weighted true long-horizon diffuse mass at `128k–256k`.
3. **Unit-RMS Key-Mean Norm Collapse (Jensen Log-Partition Bias)**: Across the 13 Global NoPE layers of `Muse-Glimmer-1.5-30B` (`rope_theta = 0`, `32 Q : 2 KV` 16:1 GQA, `head_dim = 128`, `qk_scale_factor = 3.87`), keys are unit-RMS normalized so each key has squared Euclidean norm approximately equal to $d = 128$. Averaging `64` or `64 * 2^m` diverse keys collapses the block-mean key norm well below $\sqrt{d}$, causing naive block-mean scores $\mu _ b$ to systematically under-estimate the true unselected log-partition sum by **`0.43–5.98` nats** (`1.5×–393×` mass collapse!).
4. **Heavy `6x` `128x128` FP32 `blk64` MLP Bottleneck & Low-Power Finite-Sample Evaluation**: v1 `compress_base_blocks64` executed four `128x128` FP32 matmuls plus `SiLU` and DMA softmax per token (`0.319 ms` per layer on an `8k` chunk = `4.15 ms` across 13 layers), while unpaired binary QA evaluations (`n = 28..60`, `SE = ±5.8%..±9.0%`) masked true sub-percentage differences under between-item variance.

---

## 2. Mathematical Formulation of Background Summary v2

### 2.1 Additive Extra-Percentage Budget Plan (`+r_bg`, Zero Exact Cannibalization)

Given sequence length $N$, exact token budget $B _ {\text{exact}}$ (in `P = 16` pages), additive ratio $r _ {\text{bg}} \ge 0$ (default `0.125`, i.e., `+12.5%`), and base block size $B _ 0 = 64$, `compute_additive_bg_budget_plan` completely decouples exact page allocation from summary allocation:

1. **Dense Passthrough ($N \le B _ {\text{exact}}$)**: executes exact dense attention with `bg_enabled = False` and `bg_total_blocks = 0`.
2. **Exact-Page Invariance ($N > B _ {\text{exact}}$)**:

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
P_{\text{dyn}} &= P_{\text{exact}} - P_{\text{anc}}
\end{aligned}
$$

Both $P _ {\text{exact}}$ and $P _ {\text{dyn}}$ are **100% invariant** to $r _ {\text{bg}}$ (full `256` pages / `224` dynamic pages at `4,096`; full `64` pages / `48` dynamic pages at `1,024`), guaranteeing zero exact-page cannibalization.

3. **Exact Continuity at `bg_budget_ratio = 0.0`**: When $r _ {\text{bg}} = 0$, the module early-exits with `bg_enabled = False`, `bg_total_blocks = 0`, $\lambda _ {\text{bg}} = 0$, and bit-exact `u_fused == u_slc`.
4. **Minimal Dyadic Level for `bg_budget_ratio > 0`**: Allocate additive summary cap $C _ {\text{bg}}$ and choose the minimal integer dyadic level $m \ge 0$ satisfying exact integer ceiling division (zero floating-point `log2` boundary rounding bugs):

$$
\begin{aligned}
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
m &= \min\left(k \in \mathbb{Z}_{\ge 0} : \left\lceil \frac{N}{64 \cdot 2^k} \right\rceil \le C_{\text{bg}}\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}} \cr
S_{\text{active}} &= 16 P_{\text{exact}} + N_{\text{bg}}
\end{aligned}
$$

#### Granularity Scaling Table (`B_exact = 4,096` and `B_exact = 1,024`)

| Exact Budget | `bg_budget_ratio` (`+r_bg`) | Exact Pages (`dyn`) | Additive `C_bg` | `32k` (`m`, `B_bg`) | `64k` (`m`, `B_bg`) | `128k` (`m`, `B_bg`) | `256k` (`m`, `B_bg`) | `1M` (`m`, `B_bg`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,096` | `0.0` (`BG OFF`) | `256` (`224`) | `+0` | — | — | — | — | — |
| `4,096` | `0.03125` (`+3.125%`) | `256` (`224`) | `+128` | `m=2` (`256`) | `m=3` (`512`) | `m=4` (`1024`) | `m=5` (`2048`) | `m=7` (`8192`) |
| `4,096` | `0.0625` (`+6.25%`) | `256` (`224`) | `+256` | `m=1` (`128`) | `m=2` (`256`) | `m=3` (`512`) | `m=4` (`1024`) | `m=6` (`4096`) |
| **`4,096`** | **`0.125` (`+12.5%`, Default)** | **`256` (`224`)** | **`+512`** | **`m=0` (`64`)** | **`m=1` (`128`)** | **`m=2` (`256`)** | **`m=3` (`512`)** | **`m=5` (`2048`)** |
| `4,096` | `0.25` (`+25%`) | `256` (`224`) | `+1,024` | `m=0` (`64`) | `m=0` (`64`) | `m=1` (`128`) | `m=2` (`256`) | `m=4` (`1024`) |
| `1,024` | `0.0625` (`+6.25%`) | `64` (`48`) | `+64` | `m=3` (`512`) | `m=4` (`1024`) | `m=5` (`2048`) | `m=6` (`4096`) | `m=8` (`16384`) |
| **`1,024`** | **`0.125` (`+12.5%`, Default)** | **`64` (`48`)** | **`+128`** | **`m=2` (`256`)** | **`m=3` (`512`)** | **`m=4` (`1024`)** | **`m=5` (`2048`)** | **`m=7` (`8192`)** |
| `1,024` | `0.25` (`+25%`) | `64` (`48`) | `+256` | `m=1` (`128`) | `m=2` (`256`) | `m=3` (`512`) | `m=4` (`1024`) | `m=6` (`4096`) |

---

### 2.2 Zero-MLP Block-Mean `(k_bar64, v_bar64)` + `O(1)` Key-Energy Second-Moment Partition Correction

Background Summary v2 eliminates **all** trainable `128x128` MLPs (`0` trainable parameters vs `229,632` FP32 parameters per layer in v1). For each base `64`-token block $u$ with valid token count $c _ u = \min(64, N - 64u)$ and KV head $g$, a single-pass streaming Triton kernel extracts three exact moments:

$$
\begin{aligned}
\bar{k}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \tilde{k}_{j,g} \cr
\bar{v}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} v_{j,g} \cr
e_{K,u}^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \left\lVert \tilde{k}_{j,g} \right\rVert_2^2
\end{aligned}
$$

The extra scalar energy $e _ K$ occupies **`4 B` per `block64` per KV head** (`8 B` per 64 tokens across 2 KV heads = `16 KB` per layer at `128k` tokens, `208 KB` total across all 13 Global layers!).

#### Exact Closure Under Dyadic Pooling (Law of Total Variance)

When $2^m$ base blocks $u \in \mathcal{G} _ b$ are pooled by valid token counts (`C_b = sum_{u in G_b} c_u`) into super-block $b$, linearity of expectation preserves the **exact** super-block second moment at every dyadic level $m \ge 0$:

$$
\begin{aligned}
\bar{k}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{k}_u^{(0),(g)} \cr
\bar{v}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{v}_u^{(0),(g)} \cr
e_{K,b}^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u e_{K,u}^{(0),(g)}
\end{aligned}
$$

Consequently, the trace of the true within-super-block key covariance matrix automatically decomposes into intra-block64 variance plus inter-block64 centroid spread with zero approximation error:

$$
\begin{aligned}
\mathrm{tr}\left(\Sigma_{K,b}^{(m),(g)}\right) &= e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2 \cr
&= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \left(e_{K,u}^{(0),(g)} - \left\lVert \bar{k}_u^{(0),(g)} \right\rVert_2^2\right) + \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \left\lVert \bar{k}_u^{(0),(g)} - \bar{k}_b^{(m),(g)} \right\rVert_2^2 \ge 0
\end{aligned}
$$

#### Trace-Matched Second-Moment Cumulant & Random Energy Model (REM) Envelope

Let $s _ j$ denote individual attention logits `dot(q_tilde, k_tilde_j) / sqrt(d)` inside super-block $b$. Expanding the log-partition sum via its cumulant generating function yields:

$$
\begin{aligned}
\mu_{t,h,b} &= \frac{\left\langle \tilde{q}_{t,h}, \bar{k}_b^{(m),(g)} \right\rangle}{\sqrt{d}} \cr
\ln \sum_{j \in B_b} e^{s_j} &= \ln n_b + \mu_{t,h,b} + \frac{1}{2} \sigma_{t,h,b}^2 + \cdots
\end{aligned}
$$

Under an isotropic trace-matched within-block key covariance (`Sigma_{K,b} ~= (tr(Sigma_{K,b}) / d) * I_d`), the expected within-block logit variance for query $\tilde{q} _ {t,h}$ is dimensionally exact (one $1/d$ factor from the attention dot-product scale $1/\sqrt{d}$ squared, and one $1/d$ factor converting total trace variance to per-coordinate variance):

$$
\begin{aligned}
\hat{\sigma}_{t,h,b}^2 &= \frac{\left\lVert \tilde{q}_{t,h} \right\rVert_2^2}{d} \cdot \frac{\max\left(0, e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2\right)}{d} \cr
&= \frac{\left\lVert \tilde{q}_{t,h} \right\rVert_2^2}{d^2} \max\left(0, e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2\right)
\end{aligned}
$$

Notice that for unit-RMS queries and independent unit-RMS keys ($\lVert \tilde{q} \rVert ^ 2 = d$, $e _ K = d$, mean squared norm `||k_bar||^2 ~= d / n_b`), this reduces to `sigma_b^2 = 1 - 1 / n_b`, matching the exact empirical sample variance. For `Muse-Glimmer-1.5-30B`'s large query scale (`qk_scale_factor = 3.87`, where $\hat{\sigma} _ b$ can exceed the finite-sample Random Energy Model condensation threshold `sigma_c = sqrt(2 * ln(n_rem))`), an uncapped quadratic term $+\frac{1}{2}\hat{\sigma} _ b^2$ slightly overshoots the finite-sample extreme-value bound `sigma_b * sqrt(2 * ln(n_rem))`. Applying the `C^1`-smooth Random Energy Model upper envelope (continuous value and first derivative at $v = 2 \ln n _ {\text{rem}}$) with scaling $\beta _ {\text{var}} \ge 0$ (default `1.0`) defines $v _ {t,h,b}$ as $\beta _ {\text{var}}$ times $\hat{\sigma} _ {t,h,b}^2$:

$$
s_{t,h,b}^{\text{bg}} = \begin{cases}
\mu_{t,h,b} + \ln n_{\text{rem},t,b}^{(g)} + \frac{1}{2} v_{t,h,b}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} \le 2 \ln n_{\text{rem},t,b}^{(g)} \cr
\mu_{t,h,b} + \sqrt{2 \ln\left(n_{\text{rem},t,b}^{(g)}\right) \cdot v_{t,h,b}}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} > 2 \ln n_{\text{rem},t,b}^{(g)} \cr
-\infty, & n_{\text{rem},t,b}^{(g)} = 0
\end{cases}
$$

for every super-block with disjoint unselected token count $n _ {\text{rem},t,b}^{(g)} > 0$ (and $-\infty$ when $n _ {\text{rem},t,b}^{(g)} = 0$). When $n _ {\text{rem}} = 1$, $2\ln 1 = 0$, so the variance correction vanishes identically.

#### Empirical Verification of Log-Partition Bias Reduction (`N = 4,096`, `B_bg = 64`, `d = 128`)

| Query Scale | Naive Block-Mean `MAE` (`bias`) | Uncapped `0.5 * sigma^2` `MAE` (`bias`) | `C^1` REM-Capped v2 `MAE` (`bias`) | Error Reduction vs Naive |
| :--- | :---: | :---: | :---: | :---: |
| `1.00` (Standard) | `0.433` (`-0.433`) | `0.010` (`+0.000`) | **`0.010` (`+0.000`)** | **`43.3×`** |
| `1.80` (Diffuse Global) | `1.396` (`-1.396`) | `0.043` (`+0.006`) | **`0.043` (`+0.006`)** | **`32.5×`** |
| `2.50` (Moderate Global) | `2.542` (`-2.542`) | `0.184` (`+0.160`) | **`0.184` (`+0.160`)** | **`13.8×`** |
| **`3.87` (`Muse-Glimmer` Max)** | **`5.975` (`-5.975`)** | `0.809` (`+0.507`) | **`0.651` (`+0.249`)** | **`9.2×`** (`2.0×` lower bias vs uncapped) |

---

### 2.3 Selected-Page Concentration / Entropy Hard Gate ("Zero Needle Dilution")

Every FlashAttention / Triton sparse attention kernel already maintains the exact selected-branch running maximum $s _ {\max,\text{slc}}$ alongside natural log-sum-exp $L _ {\text{slc}}$ in registers. Exposing $s _ {\max,\text{slc}}$ yields the exact peak probability mass (exponential of negative Rényi min-entropy $H _ \infty$) in $O(1)$ ALU operations without re-scanning logits:

$$
p_{\max,t}^{(h)} = \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) = \max_{j \in \mathcal{T}(\mathcal{S}_{t,g})} P_{\text{slc}}(j \mid t, h) \in (0, 1]
$$

Background Summary v2 gates pre-gate Online-LSE fusion via a ReLU hinge (supporting `peak_mass` default, optional `normalized_entropy` using `H_slc / ln(B_exact)`, or `hybrid` elementwise minimum):

$$
\begin{aligned}
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{hinge}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_h - L_{\text{slc},t}^{(h)}\right)
\end{aligned}
$$

$$
u_{\text{fused},t}^{(h)} = \begin{cases}
u_{\text{slc},t}^{(h)}, & \lambda_{\text{bg},t}^{(h)} = 0 \lor N_{\text{rem},t}^{(g)} = 0 \lor r_{\text{bg}} = 0 \cr
\left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)}, & \text{otherwise}
\end{cases}
$$

Default thresholds (`tau_sharp = 0.25`, `margin_sharp = 0.15`) provide three crisp operational regimes:
- **Sharp Retrieval / Needle / Copy Heads ($p _ {\max} \ge 0.25$)**: $g _ {\text{ent}} = 0.0$ and $\lambda _ {\text{bg}} = 0.0$ in exact IEEE-754 arithmetic, returning **bit-exact** `u_fused == u_slc` (zero needle dilution even at `100%` haystack noise!). Furthermore, when all heads in a Triton CTA satisfy $g _ {\text{ent}} = 0$, the CTA exits immediately before loading any background summary keys or values from HBM.
- **Transition Regime ($0.10 < p _ {\max} < 0.25$)**: smooth linear ramp prevents threshold chatter across borderline multi-needle heads.
- **Diffuse Long-Document Aggregation Heads ($p _ {\max} \le 0.10$)**: $g _ {\text{ent}} = 1.0$, unlocking exact unbiased two-partition Online-LSE fusion ($\delta _ h = 0.0$, no v1 horizon suppression needed).

Because $g _ {\text{ent}}$ is evaluated per query head $h \in [0, 31]$, sharp needle heads and diffuse aggregation heads sharing the **same** 16:1 GQA KV head operate simultaneously with zero crosstalk.

---

## 3. Triton Kernel Design, Numerical Parity, & Wall-Clock Overhead

Three zero-host-sync, CUDAGraph-compatible Triton kernels are implemented in [`src/muse_sparse/attention/experimental_bg_summary_v2.py`](../src/muse_sparse/attention/experimental_bg_summary_v2.py):

1. **`_triton_build_block64_mean_energy_kernel`**: Single-pass streaming extraction of `(k_bar64, v_bar64, e_k64)` with exact partial-tail masking.
2. **`_triton_bg_summary_v2_prefill_fuse_kernel`**: Tile-coalesced GQA-16:1 prefill kernel computing `g_ent` first (enabling all-sharp CTA early exit), second-moment REM-capped log-partition scores, and bit-exact zero-drift Online-LSE fusion. Automatically halves tile dimensions for `FP32` inputs to stay within SM120 `101 KB` shared memory while keeping full `BLOCK_M = 128`, `BLOCK_C = 64` TensorCore tiles for `BF16`.
3. **`_triton_bg_summary_v2_decode_splitk_stage1_kernel` + `stage2`**: Split-K (`8` splits by default) single-token decode kernel saturating GPU SMs even at `batch_size = 1`, with Stage-1 sharp-group early exit and Stage-2 exact Online-LSE reduction.

### 3.1 Triton vs PyTorch FP32 Reference Parity (`32 Q : 2 KV`, `d = 128`, RTX 5090, `< 310 MiB` VRAM)

| Kernel & Input Dtype | `max_abs_diff` (`u_fused` / `k_bar`) | `max_abs_diff` (`lambda_bg` / `e_k`) | `max_abs_diff` (`g_ent`) | Acceptance (`< 1e-3`) |
| :--- | :---: | :---: | :---: | :---: |
| `Block64 Mean+Energy` (`FP32`) | `1.19e-07` (`k_bar`), `7.45e-08` (`v_bar`) | `1.53e-05` (`e_k`) | — | PASS |
| `Block64 Mean+Energy` (`BF16`) | `7.45e-09` (`k_bar`), `7.45e-09` (`v_bar`) | `3.05e-05` (`e_k`) | — | PASS |
| `Decode Split-K` (`FP32`, mixed heads) | `6.56e-07` | `1.19e-07` | `0.00e+00` | PASS |
| `Decode Split-K` (`BF16`, mixed heads) | `1.05e-04` | `1.19e-07` | `0.00e+00` | PASS |
| `Prefill Fused` (`FP32`, chunked + early-exit) | `1.55e-06` | `1.79e-07` | `0.00e+00` | PASS |
| `Prefill Fused` (`BF16`, chunked + early-exit) | `3.54e-04` | `1.79e-07` | `0.00e+00` | PASS |

### 3.2 Measured Wall-Clock Overhead at `+12.5%` (`N_bg = 512` Extra Summaries for `4k` Exact Budget)

Measured on RTX 5090 (`BF16`, `32 Q : 2 KV`, `head_dim = 128`, peak `305.2 MiB` VRAM):

| Stage | Baseline / v1 Cost | v2 Triton Cost (`1` Layer) | Projected `13` Global Layers | Share of End-to-End `vLLM NVFP4` Budget |
| :--- | :---: | :---: | :---: | :---: |
| `Block64` Extraction (`8k` chunk) | `0.3190 ms` (v1 `6x` MLP) | **`0.0250 ms`** (**`12.8×` faster**) | `0.325 ms` | `0.03%` of `960 ms` `8k` prefill chunk |
| Prefill BG Fuse (`8k` chunk, 100% diffuse) | — | `1.337 ms` | **`17.70 ms`** (incl. `Block64`) | **`1.84%`** of `960 ms` `8k` prefill chunk (`< 2%`) |
| Prefill BG Fuse (`8k` chunk, sharp early-exit) | — | **`0.326 ms`** (`4.1×` faster) | **`4.57 ms`** (incl. `Block64`) | **`0.48%`** of `960 ms` `8k` prefill chunk |
| Decode Split-K (`CUDAGraph`, 100% diffuse) | — | **`10.6 us`** | **`0.137 ms`** | **`0.89%`** of `15.46 ms` `256k` TPOT (`< 2%`) |
| Decode Split-K (`CUDAGraph`, sharp early-exit) | — | **`9.4 us`** | **`0.122 ms`** | **`0.79%`** of `15.46 ms` `256k` TPOT |

---

## 4. High-Power Paired Statistical Harness & `r_bg` Granularity Sweet-Spot Analysis

[`src/muse_sparse/eval/paired_bg_ratio_eval.py`](../src/muse_sparse/eval/paired_bg_ratio_eval.py) eliminates between-item variance masking by computing strictly item-aligned deltas (`Delta_i = metric_i(r_bg) - metric_i(0.0)`) across $n \ge 200$ windows/prompts for `bg_budget_ratio` in `(0.0, 0.03125, 0.0625, 0.125, 0.25)` with:

- **10,000-resample vectorized paired bootstrap** (`±1σ_paired` SE, percentile `95%` CI, empirical two-sided and directional p-values),
- **Exact log-space binomial sign test** (overflow-free for arbitrarily large $n$), and
- **Wilcoxon signed-rank test** (exact DP for untied $n \le 20$; tie-corrected and continuity-corrected normal approximation via `erfc` otherwise, zero external `scipy` dependency).

### 4.1 Multi-Regime Synthetic Paired Sweep (`n = 240` Windows, `S = 16,384`, `B_exact = 1,024`, `10,000` Resamples)

Evaluated across `80` `sharp_needle`, `80` `diffuse_aggregation`, and `80` `mixed_heads` (`16` sharp + `16` diffuse heads sharing the same `2` KV heads) windows at `109.8 MiB` peak GPU VRAM:

| `bg_budget_ratio` | Extra Slots (`m`, `B_bg`) | Overall Softcapped KL (`Delta ± 1σ_paired`) | `95%` Bootstrap CI | `sharp_needle` `Delta_KL` (`n=80`) | `diffuse_aggregation` KL (`n=80`) | `mixed_heads` KL (`n=80`) | Wilcoxon `p` (2-sided) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `+0%` (`0.0`) | `+0` (`BG OFF`) | `0.022572` (`+0.000000 ± 0.000000`) | `[+0.000000, +0.000000]` | `+0.000000` | `0.047370` | `0.020347` | `1.000e+00` |
| `+3.125%` (`0.03125`) | `+32` (`m=3`, `512`) | `0.003018` (`-0.019555 ± 0.001109`) | `[-0.021715, -0.017370]` | **`+0.000000`** | `0.006315` (`-86.7%`) | `0.002738` (`-86.5%`) | `5.289e-28` |
| `+6.25%` (`0.0625`) | `+64` (`m=2`, `256`) | `0.002910` (`-0.019663 ± 0.001116`) | `[-0.021830, -0.017468]` | **`+0.000000`** | `0.006144` (`-87.0%`) | `0.002585` (`-87.3%`) | `5.289e-28` |
| **`+12.5%` (`0.125`)** | **`+128` (`m=1`, `128`)** | **`0.002654` (`-0.019919 ± 0.001125`)** | **`[-0.022146, -0.017728]`** | **`+0.000000`** | **`0.005796` (`-87.8%`)** | **`0.002165` (`-89.4%`)** | **`5.289e-28`** |
| `+25%` (`0.25`) | `+256` (`m=0`, `64`) | `0.001804` (`-0.020768 ± 0.001167`) | `[-0.023098, -0.018526]` | **`+0.000000`** | `0.004673` (`-90.1%`) | `0.000740` (`-96.4%`) | `5.289e-28` |

Corresponding `output_mse` (`n = 240`) tracks the identical monotone trajectory: `0.045807` (`BG OFF`) -> `0.006089` (`+3.125%`) -> `0.005873` (`+6.25%`) -> `0.005350` (`+12.5%`) -> `0.003653` (`+25%`), with exact `0.000000` MSE delta on all `80` `sharp_needle` windows (`p = 5.289e-28` overall, sign test `p = 1.368e-48`).

### 4.2 Granularity Sweet-Spot Analysis (`+6.25%` vs `+12.5%` vs `+25%`)

1. **First-Order Recovery Already Saturates Above `85%` at `+3.125%–+6.25%`**: Once exact-page cannibalization is eliminated and the second-moment log-partition correction removes norm-collapse bias, even coarse super-blocks (`B_bg = 256..512`) recover `86%–87%` of diffuse tail KL/MSE error.
2. **Why `+12.5%` (`r_bg = 0.125`, Default) Is the Production Knee for `B_exact = 4,096`**:
   - At `32k` context (`4k` exact budget), `+12.5%` (`+512` summaries) hits the **finest base resolution `m = 0` (`B_bg = 64`)** — identical resolution to `+25%` at half the memory traffic!
   - At `64k–128k`, `+12.5%` maintains `B_bg = 128..256` (fine enough to separate paragraph-scale semantic topics) while keeping 13-layer decode overhead at **`0.89%`** and worst-case diffuse prefill overhead at **`1.84%`** (`0.48%` on sharp heads).
   - Moving from `+12.5%` to `+25%` (`+1,024` summaries at `4k`) doubles summary bandwidth (`~3.7%` prefill / `~1.8%` decode overhead) for an additional `2–7%` relative residual error reduction at `128k–256k`, making `+25%` useful mainly for extreme `1k` exact budgets (`+256` slots) or ultra-diffuse `256k` summarization workloads.

---

## 5. Wiring Contract for End-to-End 30B Evaluation (`Task 49`)

To integrate Background Summary v2 cleanly into `NoPE-Indexer` (`nope_indexer.py`, `triton_nope_decode.py`, `vllm_plugin.py`, and `q4_gguf_model.py`) in `Task 49`:

1. **Exact-Branch `max_logit_slc` Export (2-Line Kernel Addition)**: Store the already-computed online-softmax running maximum `m_i * ln(2)` from `_triton_p16_block_sparse_prefill_kernel` and `_triton_nope_decode_splitk_kernel` alongside `lse_slc` (zero extra FLOPs, zero extra HBM reads).
2. **Cache Storage (`4 B` per `block64`)**: Allocate one companion `float32` scalar buffer `blk64_ek` alongside `(blk64_k, blk64_v)` populated by `build_block64_mean_and_energy` (replacing v1 `compress_base_blocks64` when experimental v2 mode is selected).
3. **Paired 30B Sweep (`n >= 200` Windows/Prompts)**: Feed per-window `32k–128k` softcapped logit KL and multi-horizon RULER / QA item scores directly into `PairedBGRatioSweepEvaluator(ratios=(0.0, 0.03125, 0.0625, 0.125, 0.25))` to quantify real 30B `Delta_i` with `±1σ_paired` SE, `95%` bootstrap CIs, Wilcoxon, and sign-test p-values.
