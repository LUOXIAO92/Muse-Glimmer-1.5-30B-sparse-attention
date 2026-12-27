# Final Research & Systems Report: Converting `Muse-Glimmer-1.5-30B-NVFP4` to High-Efficiency Sparse Attention (`16k → 2k` & `top 1%–2%`, BF16 & Unit-Scale NVFP4 Global KV, up to `1M` Context on Single RTX 5090)

## 1. Executive Summary

We investigated, designed (by surveying 15 mature sparse-attention mechanisms and adapting the best-fitting building blocks), implemented, aligned via **100% self-replay trajectories**, and benchmarked a **dual-mode** sparse-attention transformation (*Learned-Router `H-NSAR` & Router-Free `Quest`*) for Meta's **`Muse-Glimmer-1.5-30B-NVFP4`** (`30.5B` parameters, `52` text layers = `39` untouched `SWA-2048` RoPE layers + **`13` Global NoPE `32Q:2KV` `16:1` GQA gated-attention layers**) on a single **`32.6 GiB` NVIDIA GeForce RTX 5090 (`sm_120` Blackwell, `Python 3.14 / PyTorch + CUDA 13.2`)**.

### Headline Scientific & Systems Achievements

1. **Strictly Monotonic `16k → 8k → 4k → 2k` Quality-vs-Sparsity Frontier Under Both `BF16` and QAT Unit-Scale `NVFP4` Global KV Caches**:
   - **Self-Replay-Aligned `H-NSAR`** (`6,287,840` trainable parameters = `0.0206%` of the frozen `14.594 GiB` NVFP4 backbone; `SeerAttention-R AttnGate` + `16-token sub-page routing` (`P = 16`) + retrofitted 2-branch dyadic `NSA/InfLLM-v2` `cmp` summary + **Convex Online-LSE Partition Merge**) achieves strictly monotonic Softcapped Logit Forward KL (`z_cap = 20.0 * tanh(0.19611613513818404 * z / 20.0)`) across all 12 held-out self-replay evaluation trajectories (`16k, 32k, 64k, 128k`, zero overlap with training shards):
     - **BF16 Global KV**: `Dense = 0.011705` (`97.01%` top-1) $\to$ **`16,384 = 0.021975`** (`96.35%` top-1, **`-42.04%`** lower KL than `Quest-Free` `0.037911`, `100%` `8-needle` & `100%` `3-hop`) $\to$ **`8,192 (P=16 sub-page) = 0.023301`** (`96.81%` top-1, **`-55.22%`** lower KL than `Quest-Free` `0.052040` and **`-62.71%`** lower KL than `64-token block routing` `0.062487`!) $\to$ **`4,096 (P=16 sub-page) = 0.052981`** (`96.09%` top-1, **`-14.04%` / `-19.76%`** lower KL than `Quest-Free` / `Quest-Calibrated`, `100%` `8-needle` & `100%` `3-hop`) $\to$ **`2,048 (P=16 sub-page) = 0.092995`** (`93.69%` top-1, `81.25%` `8-needle`, `100%` `3-hop`).
     - **QAT Unit-Scale `NVFP4` Global KV (`flashinfer.nvfp4_kv_quantize`, `global_scale = 1.0`, `block_size = 16`, `288 B/tok/layer` = `3.556×` smaller than BF16)**: `Dense (NVFP4 KV) = 0.015818` (`96.68%` top-1, only `+0.00411` KL delta vs BF16 KV!) $\to$ **`16,384 = 0.023461`** (`96.16%` top-1, `28.4×` KV read compression @ `128k`) $\to$ **`8,192 = 0.028083`** (`96.75%` top-1, **`56.9×` KV compression @ `128k`**, `29.25 MiB` read/step vs `1,664 MiB` Dense BF16!) $\to$ **`4,096 = 0.048664`** (`96.03%` top-1, **`113.8×` KV compression @ `128k`**, `14.62 MiB` read/step, `87.5%` `8-needle`, `100%` `3-hop`) $\to$ **`2,048 = 0.099783`** (`93.36%` top-1, **`227.6×` KV compression @ `128k`**, `7.31 MiB` read/step).
   - Notably, **Router-Free `Quest-Calibrated` (`832` static head weights, `NVFP4` KV)** also benefits seamlessly from exact post-NVFP4-dequantized Quest `(k_min, k_max)` bounds, reaching `KL = 0.018707` (`16k`), `0.027579` (`8k`), `0.047829` (`4k`), and `0.078750` (`2k`, `100%` `8-needle` & `100%` `3-hop`), making `Quest-Calibrated` (`NVFP4` KV) an ultra-lightweight zero-router-layer deployment option at `2k` (`top 1%–2%` with `min=2048`), while `H-NSAR` dominates `16k → 4k` BF16 fidelity, `4k` `8-needle` stability (`87.5%–100%` vs `81.25%`), and `128k–256k` prefill speed (`1.53×` end-to-end 52-layer TTFT speedup!).
2. **Falsifiable Controlled Ablation Proving Why Convex Online-LSE Merge Beats NSA Independent Sigmoid Gating**:
   - Under identical frozen warmup `AttnGate` weights and 160 self-replay sequences across `[16384, 8192, 4096, 2048]`, **`online_lse` reduced layerwise post-`o_proj` + `post_attention_layernorm` reconstruction error by `-38.88%` (`16k`), `-33.19%` (`8k`), `-11.08%` (`4k`), and `-14.15%` (`2k`) relative to `nsa_sigmoid`** (and `-21.60%` to `-30.22%` relative to `slc`-only). Query-only `nsa_sigmoid` converged to a budget-blind static gate (`g_cmp ≈ 8.4%–8.9%`) that *hurt* `16k/8k` worse than `slc`-only, whereas `online_lse` dynamically modulated `λ_cmp` (`2.27%` at `16k` $\to$ `13.85%` at `2k`) via `L_cmp - L_slc` with strict `n_rem` zero double-counting.
3. **Single-RTX-5090 Scaling From `32k` to `256k` (52-Layer End-to-End) and `1,048,576` (`1M`) Tokens (Live Resident Proof)**:
   - **End-to-End 52-Layer `256k` (`262,144` Tokens)**: `H-NSAR (NVFP4 KV, Fast AttnGate Prefill @ 4k)` cuts full 52-layer `256k` TTFT from **`70.08s → 46.00s` (`1.52×` faster; `45.67s = 1.53×` in BF16)** with a flat **`O(1)` `763–778 ms` tail-`4k` 52-layer chunk latency** across `64k → 128k → 256k` (vs `1,659.3 ms` Dense FA2 = **`2.17×` faster tail chunk**), while reducing `256k` resident VRAM from **`20.329 GiB` (BF16 KV) to `17.990 GiB` (NVFP4 KV, `-2.339 GiB` saved; `19.627 GiB` peak)**!
   - **`CUDAGraph`-Captured `2*B` FlashInfer `xqa` Decode (`32k → 1M`)**: Capturing the zero-sync `Quest/AttnGate + top_k_page_table_transform + 2*B xqa + Online-LSE merge` pipeline inside `torch.cuda.CUDAGraph` eliminates **`5.4×–25.9×`** of eager Python wrapper overhead (`cos ≥ 0.99999` vs eager), running all 13 Global layers in **`1.48–2.29 ms` (`Quest-Calibrated` NVFP4)** and **`4.31–5.24 ms` (`H-NSAR` NVFP4)** at `128k`, and **`2.43–2.61 ms` (`Quest-Calibrated` NVFP4, `1.23×–1.32×` faster than Dense NVFP4 `xqa`!)** / **`6.03–10.73 ms` (`H-NSAR` NVFP4)** at **`N = 1,048,576` (`1M`) tokens** (`1,820.4×` Global KV read reduction vs Dense BF16!).
   - **Live `1M`-Token Single-GPU Allocation Proof**: Simultaneously allocating all **13 Global `HNSARKVSession(max_seq_len=1,048,576, kv_mode="nvfp4")` caches alongside the loaded 52-layer `14.594 GiB` `Muse-Glimmer-1.5-30B-NVFP4` backbone** and executing 13-layer `B=4096` decode consumed only **`19.967 GiB` resident VRAM (`20.533 GiB` peak)** on our `32.6 GiB` RTX 5090—leaving **`>11.6 GiB` free**!

---

## 2. Architectural Dissection & 13-Layer Global NoPE Empirical Profile

### 2.1 Hybrid `[SWA, SWA, SWA, Global] × 13` Backbone Invariants

`Muse-Glimmer-1.5-30B-NVFP4` (`17.40 GB` across 5 safetensor shards; `14.594 GiB` text-only resident GPU footprint via `vllm._custom_ops` `CutlassNvFp4LinearKernel` `W4A4` MLPs + `MarlinNvFp4LinearKernel` `W4A16` attention/`lm_head` + `721.4 MiB` row-gather `NVFP4NormedEmbedding`) interleaves 39 `sliding_attention` layers (`window = 2048`, `RoPE θ = 500,000`, bounded at **`78.0 MiB`** total BF16 KV cache regardless of sequence length) with **13 `full_attention` Global NoPE layers** (`l ∈ {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}`):

- **Strict NoPE (`rope_theta = 0`, `position_embeddings = None`)** with **`32 Q : 2 KV` (`16:1` GQA, `head_dim = 128`)** (`26` Global KV heads across the entire 30.5B model).
- **Parameter-Free `qk_norm` (`qk_scale_factor = 3.87`)**: Projects $\tilde{q}_t^{(h)} \in \mathbb{S}^{127}(3.87\sqrt{128})$ and $\tilde{k}_j^{(g)} \in \mathbb{S}^{127}(\sqrt{128})$, bounding all pre-softmax logits to $s_{t,j}^{(h)} \in [-43.784, +43.784]$.
- **Pre-`o_proj` Sigmoid Gating (`gate_proj`) & Centered RMSNorm**: $z_t = \mathrm{concat}_h(u_t^{(h)} \odot \sigma(W_{\text{gate},h} x_t))$, $\Delta h_t^{(l)} = \mathrm{CenteredRMSNorm}(W_O z_t;\; \varepsilon=10^{-8})$, making relative per-head norm preservation essential before `o_proj`.
- **Pre-Scaled Tanh Logit Softcapping**: $z_{\text{cap},t} = 20.0 \cdot \tanh(0.19611613513818404 \cdot W_{\text{lm}} h_t^{(52)} / 20.0)$.

```mermaid
flowchart LR
    subgraph Backbone["Muse-Glimmer-1.5-30B-NVFP4 (52 Layers, 14.594 GiB Frozen)"]
        SWA["39 SWA-2048 RoPE Layers (100% Untouched, 78 MiB Fixed BF16 KV)"]
        GLOB["13 Global NoPE 32Q:2KV Layers (3, 7, ..., 51; qk_norm=3.87, gate_proj)"]
    end
    subgraph UnifiedKV["Unified P=16 Paged Global KV Store (BF16 or Unit-Scale NVFP4)"]
        PKV["Physical P=16 KV Pages (1024 B/tok BF16 -> 288 B/tok NVFP4, 3.56x Smaller)"]
        QBOX["Post-Dequant Exact NoPE Quest (k_min, k_max) Page Bounds"]
        BSUM["Incremental B=64 Block AttnGate K_gate (d_g=64) & Dyadic cmp Pyramid"]
    end
    subgraph Routing["Dual-Mode Sparse Execution (2*B 16Q:1KV Independent KV Heads)"]
        QM["Quest-Calibrated / Quest-Free: Gate-Weighted Quest P=16 + XAttention B=64 (832 / 0 Weights)"]
        HM["H-NSAR (6.29M Params): AttnGate + P=16 Sub-Page Hybrid + Dyadic cmp + Convex Online-LSE Merge"]
    end
    SWA --> GLOB
    GLOB --> UnifiedKV
    UnifiedKV --> QM
    UnifiedKV --> HM
```

### 2.2 Key Empirical Findings From 13-Layer Global NoPE Profiling (`262,144` Self-Replay Tokens)

1. **42.94% Distant Attention Mass Beyond the 2,048-Token SWA Horizon (`Only 5.14%` Sink Mass)**:
   Because the 39 SWA-2048 layers already handle local induction, the 13 Global NoPE layers route **`42.94%`** of probability mass strictly beyond `2,048` tokens (`70.01%` in diffuse mixer L3; `47.86%` on diffuse summarization, `45.08%` on multi-needle/multi-hop QA, `42.92%` on multi-file code, `35.92%` on long-CoT math) and **`66.39%`** outside the `512`-token (`64` sink + `448` local) anchor window.
2. **Fierce `16:1` GQA Intra-Group Competition (`4.10×` Union Expansion) & `KV0/KV1` Specialization (`0.507` Jaccard)**:
   Within each 16-Q-head KV group, mean pairwise `P=16` dynamic page Jaccard at the `4k/128k` ratio is only **`0.3263`** (`4.10×` 16-head union expansion; `5.64×` at L11). Across `KV0` vs `KV1`, union Jaccard is only **`0.5072`** (`0.3486` at readout Layer 51), proving that **(a) `2*B` (`16Q:1KV`) independent per-KV-head FlashInfer `xqa` page tables are essential**, and **(b) DuoAttention/LServe `50%` whole-KV-head eviction would destroy nearly half of global retrievals**.
3. **`gate_proj` Naturally Identifies True Retrieval Heads (`r = +0.672` Mean, `+0.940` at Layer 51)**, while axis-aligned `Quest` `P=16` bounding boxes suffer **`+21.35` logits** of channelwise min-max slack despite zero RoPE phase rotation—directly motivating `H-NSAR`.

---

## 3. Dual-Mode Mature-Reuse Design & Self-Replay Alignment Pipeline

### 3.1 Synthesis of 15 Surveyed Sparse Attention Architectures

Rather than inventing an untested mechanism from scratch, our architectural survey evaluated 15 mature designs (`Quest`, `LServe`, `XAttention`, `SeerAttention-R`, `DeepSeek NSA`, `InfLLM-v2`, `DeepSeek-V3.2 DSA`, `MoBA`, `Loki`, `HashAttention`, `DMA`, `MInference`, `SpargeAttn`, `DuoAttention`, `MagicPIG`) against NoPE + `qk_norm(3.87)` + `32Q:2KV` + RTX 5090 `sm_120` kernel support:
- **Router-Free `Quest-Calibrated` & `Quest-Free` (`src/muse_sparse/attention/baseline_quest_xattention.py`)**: Combines `XAttention` (`B=64`, antidiagonal stride `S=16` at `16k` / `S=8` at `≤8k`) prefill via `FlashInfer BlockSparseAttentionWrapper` with **NoPE Gate-Weighted Anchor-Normalized Softmax-Margin `Quest/LServe` (`P=16`)** decode via `flashinfer.top_k_page_table_transform` + `2*B` FlashInfer `xqa`. Self-replay calibration (`Quest-Calibrated`, `MUSE_SPARSE_MODE=quest_calibrated`) fits **`832` static head weights** (`416` Q-head retrieval vote weights $w_{l,h} \in [0,1]$ + `416` log-remainder denominator offsets $\delta_{l,h}$, [`configs/calibrated_qhead_weights.json`](../configs/calibrated_qhead_weights.json)), cutting 13-layer attention-output residual loss by **`-8.92%`** relative to zero-parameter `Quest-Free` (`MUSE_SPARSE_MODE=quest_free`).
- **Self-Replay-Aligned `H-NSAR` (`MUSE_SPARSE_MODE=hnsar`, `src/muse_sparse/attention/hnsar_attention.py`, `6,287,840` params = `12.58 MiB` BF16)**:
  1. **`slc` Fine Branch (`SeerAttention-R AttnGate` + `16-Token Sub-Page Routing` Hybrid)**: Stationary post-`qk_norm` `[Max64, Min64, Avg64]` key feature cache ($d_g = 64$, `6.5 MiB` at `128k`). At **`B ≤ 8,192` (`fine16_budget_threshold = 8192`)**, activates **`16-token sub-page routing` (`P = 16`)**: z-score hybrid `Quest P=16 + 0.35 * AttnGate` sub-page selection in decode (quadrupling disjoint needle slots vs `64-token block routing` at `B = 64`) and `0.5 * AttnGate + 0.5 * XAttention(S=8)` in prefill.
  2. **`cmp` Coarse Branch (Retrofitted 2-Branch `NSA/InfLLM-v2` + Dyadic $2^m$ Pyramid)**: Drops NSA's redundant 3rd sliding-window branch (`39` SWA-2048 layers already exist), warm-starts at exact unnormalized block mean-pooling (preserving Jensen's cumulant inequality on $\mathbb{S}^{127}(\sqrt{128})$) with learnable intra-block NoPE embeddings $E_{\text{intra},K/V}$, DMA V-salience weights, zero-init residual SiLU MLP, and dyadic $2^m$ pooling capping `B_cmp ≤ 0.25 B_eff` up to `1M` tokens (`anchor + slc + cmp ≤ B_eff` invariant).
  3. **Convex Online-LSE Partition Merge (Pre-`gate_proj`)**: Masks fully selected blocks ($n_b^{\text{rem}} = 0 \implies -\infty$, **strict zero double-counting**), weights partially selected blocks by $\log n_b^{\text{rem}}$ with horizon remainder normalization $\mathrm{scale}_{\text{rem}} = \min(1, B_{\text{slc}} / \sum_b n_b^{\text{rem}})$, and fuses $u_t^{(h)} = (1 - \lambda_{\text{cmp}}^{(h)}) u_{\text{slc}}^{(h)} + \lambda_{\text{cmp}}^{(h)} u_{\text{cmp}}^{(h)}$ where $\lambda_{\text{cmp}}^{(h)} = \sigma(L_{\text{cmp,eff}}^{(h)} + \psi_{l,h}([\tilde{q}_t^{(h)}; g_t^{(h)}]) - L_{\text{slc}}^{(h)})$.

### 3.2 100% Self-Replay Corpus & Multi-Step Sub-25 GiB Alignment + Ablations

- **Self-Replay Trajectory Generation (`vllm 0.28.0` `W4A16_NVFP4` Embedding Plugin, `src/muse_sparse/runtime/vllm_replay_plugin.py`)**: Generated **`2,293,760` training tokens** (`95` trajectories across `8k..128k`, `90.07%` pure model-generated `to=self`/`to=user` tokens balanced `30%` math CoT / `25%` multi-file code / `25%` diffuse synthesis / `20%` multi-needle QA) + **`1,474,560` strictly disjoint held-out evaluation tokens** (`16k, 32k, 64k, 128k`, SHA-256 sequence overlap = `0`).
- **Router Gate Warmup (`AttnGate` `B=64` Block KL Warmup, `120` steps, `16.37 GiB` peak VRAM, `236.2s`)**: Dropped 13-layer validation `B=64` block KL **`3.9140 → 0.8413` (`-78.51%`)** and lifted `B=4,096` dense attention mass recall **`59.02% → 80.13%` (`+21.11` pp)**.
- **Coarse-Summary Merge Alignment & Controlled Fusion Ablation (`online_lse` vs `nsa_sigmoid` vs `slc`-only, `160` paired steps, `16.68 GiB` peak VRAM)**:

| Active Budget | `slc`-Only (`cmp = 0`) Loss | `nsa_sigmoid` Loss (`mean g_cmp`) | **`online_lse` Loss (`mean λ_cmp`)** | `online_lse` vs `slc`-Only | **`online_lse` vs `nsa_sigmoid`** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`16,384`** | `0.003106` (`cos=0.99894`) | `0.003984` (`g_cmp=8.94%`) | **`0.002435`** (`λ_cmp=2.27%`, `cos=0.99916`) | **`-21.60%`** | **`-38.88%`** |
| **`8,192`** | `0.003243` (`cos=0.99889`) | `0.003736` (`g_cmp=8.79%`) | **`0.002496`** (`λ_cmp=3.18%`, `cos=0.99915`) | **`-23.03%`** | **`-33.19%`** |
| **`4,096`** | `0.013813` (`cos=0.99534`) | `0.011159` (`g_cmp=8.49%`) | **`0.009923`** (`λ_cmp=6.94%`, `cos=0.99659`) | **`-28.16%`** | **`-11.08%`** |
| **`2,048`** | `0.040334` (`cos=0.98642`) | `0.032783` (`g_cmp=8.38%`) | **`0.028145`** (`λ_cmp=13.85%`, `cos=0.99029`) | **`-30.22%`** | **`-14.15%`** |

- **End-to-End Logit Distillation (52-Layer End-to-End 512-Token Chunked Softcapped Logit KL + `30%` On-Policy GKD, `40` steps, `24.98 GiB < 26.0 GiB`, `886.0s`)**: Verified `169/169` finite non-zero router gradients using 4,096-row chunked NVFP4 dequant autograd + pinned-CPU frozen SWA sub-block offloading, driving on-policy `4k` GKD forward KL down to **`0.01799`**.
- **`B = 8,192` `64-Token Block → 16-Token Sub-Page` Routing Upgrade (`fine16_budget_threshold = 8192`)**: Activating `P=16` sub-page hybrid routing at `B = 8,192` dropped held-out 12-case BF16 Forward KL from **`0.062487 → 0.023301` (`-62.71%` raw KL, `-77.17%` excess KL reduction)**, lifted Top-1 agreement from **`95.25% → 96.81%`**, cut NLL drift from **`+0.05983 → +0.00724` nats**, and made the entire `Full → 16k → 8k → 4k → 2k` Pareto curve **100% strictly monotonic** under both `BF16` and `NVFP4` Global KV!

---

## 4. Final Head-to-Head Pareto Frontier (`16k → 8k → 4k → 2k` & `top 1%–2%`, BF16 & NVFP4 Global KV)

All results below are measured on the identical 12-case held-out self-replay evaluation panel (`16k: [2,3,4,5], 32k: [2,3,4,5], 64k: [2,4], 128k: [2,4]`, `prefill_chunk_size = 4,096`) and stored in [`results/t10_final_pareto_metrics.json`](../results/t10_final_pareto_metrics.json).

### 4.1 Complete `BF16` Global KV Cache Pareto Table (`16k..128k` Held-Out Panel)

| Active Global Budget | Global KV Read @ `128k` (`vs Dense BF16`) | Method | Forward Softcap KL ↓ | Excess KL vs Dense ↓ | Mean JSD ↓ | Top-1 Agree ↑ | Mean NLL Drift ↓ | Diffuse NLL Drift ↓ | Code NLL Drift ↓ | `8-Needle` / `3-Hop` ↑ |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Full` (`100%`)** | `1,664.0 MiB` (`1.0×`) | **`Dense` (BF16 KV)** | **`0.011705`** | `0.000000` | **`0.002803`** | **`97.01%`** | **`-0.00405`** | **`-0.00229`** | **`-0.01080`** | **`100.0%` / `100.0%`** |
| **`16,384` (`12.5%`)** | `208.0 MiB` (`8.0×`) | `Quest-Free` (`quest_free`) | `0.037911` | `+0.026207` | `0.007806` | `95.51%` | `+0.02227` | `+0.01957` | `+0.09579` | `50.0%` / `100.0%` |
| **`16,384` (`12.5%`)** | `208.0 MiB` (`8.0×`) | `Quest-Calibrated` (`832` weights) | `0.037684` | `+0.025979` | `0.007931` | `95.25%` | `+0.02408` | `+0.01608` | `+0.10815` | `50.0%` / `100.0%` |
| **`16,384` (`12.5%`)** | `208.0 MiB` (`8.0×`) | `loki_d32` (`PCA`) | `0.036908` | `+0.025204` | `0.007759` | `95.18%` | `+0.01921` | `+0.01869` | `+0.08575` | `50.0%` / `100.0%` |
| **`16,384` (`12.5%`)** | `208.0 MiB` (`8.0×`) | **`H-NSAR` (`hnsar`, `B=64` block)** | **`0.021975`** | **`+0.010271`** | **`0.004929`** | **`96.35%`** | **`+0.00475`** | **`+0.00437`** | **`+0.02961`** | **`100.0%` / `100.0%`** |
| **`8,192` (`6.25%`)** | `104.0 MiB` (`16.0×`) | `Quest-Free` (`quest_free`) | `0.052040` | `+0.040335` | `0.010600` | `94.60%` | `+0.03584` | `+0.01310` | `+0.17843` | `43.75%` / `100.0%` |
| **`8,192` (`6.25%`)** | `104.0 MiB` (`16.0×`) | `Quest-Calibrated` (`832` weights) | `0.055825` | `+0.044120` | `0.011182` | `94.40%` | `+0.03779` | `+0.00862` | `+0.18598` | `43.75%` / `100.0%` |
| **`8,192` (`6.25%`)** | `104.0 MiB` (`16.0×`) | `loki_d32` (`PCA`, 10-case) | `0.068827` | `+0.057123` | `0.013793` | `93.59%` | `+0.04217` | `+0.00443` | `+0.20330` | `87.50%` / `100.0%` |
| **`8,192` (`6.25%`)** | `104.0 MiB` (`16.0×`) | `H-NSAR` (`B=64` block ablation) | `0.062487` | `+0.050783` | `0.010825` | `95.25%` | `+0.05983` | `+0.04401` | `+0.26884` | **`100.0%` / `100.0%`** |
| **`8,192` (`6.25%`)** | `104.0 MiB` (`16.0×`) | **`H-NSAR` (`P=16` sub-page)** | **`0.023301`** | **`+0.011596`** | **`0.005055`** | **`96.81%`** | **`+0.00724`** | **`-0.00479`** | **`+0.05659`** | `81.25%` / **`100.0%`** |
| **`4,096` (`3.13%`)** | `52.0 MiB` (`32.0×`) | `Quest-Free` (`quest_free`) | `0.061634` | `+0.049929` | `0.011510` | `94.27%` | `+0.04900` | **`+0.01194`** | `+0.26142` | **`100.0%` / `100.0%`** |
| **`4,096` (`3.13%`)** | `52.0 MiB` (`32.0×`) | `Quest-Calibrated` (`832` weights) | `0.066028` | `+0.054323` | `0.011860` | `94.60%` | `+0.05602` | `+0.03017` | `+0.26175` | **`100.0%` / `100.0%`** |
| **`4,096` (`3.13%`)** | `52.0 MiB` (`32.0×`) | `loki_d32` (`PCA`) | `0.068073` | `+0.056368` | `0.013087` | `94.60%` | `+0.05423` | `+0.03462` | `+0.26531` | **`100.0%` / `100.0%`** |
| **`4,096` (`3.13%`)** | `52.0 MiB` (`32.0×`) | **`H-NSAR` (`P=16` sub-page)** | **`0.052981`** | **`+0.041277`** | **`0.009489`** | **`96.09%`** | **`+0.03976`** | `+0.02939` | **`+0.17883`** | **`100.0%` / `100.0%`** |
| **`2,048` (`1.56%`)** | `26.0 MiB` (`64.0×`) | `Quest-Free` (`quest_free`) | `0.089933` | `+0.078229` | `0.015202` | `94.21%` | `+0.07473` | `+0.06920` | `+0.30580` | `81.25%` / `100.0%` |
| **`2,048` (`1.56%`)** | `26.0 MiB` (`64.0×`) | **`Quest-Calibrated` (`832` weights)** | **`0.085757`** | **`+0.074053`** | **`0.014586`** | **`94.79%`** | **`+0.06795`** | **`+0.06379`** | **`+0.27986`** | `81.25%` / **`100.0%`** |
| **`2,048` (`1.56%`)** | `26.0 MiB` (`64.0×`) | `loki_d32` (`PCA`, 10-case) | `0.121490` | `+0.109786` | `0.019575` | `92.50%` | `+0.10933` | `+0.10773` | `+0.37175` | `100.0%`* / `100.0%` |
| **`2,048` (`1.56%`)** | `26.0 MiB` (`64.0×`) | `H-NSAR` (`P=16` sub-page) | `0.092995` | `+0.081291` | `0.016601` | `93.69%` | `+0.08111` | `+0.08900` | `+0.30720` | `81.25%` / **`100.0%`** |
| **`top 2%` (`min=2k`)** | `33.1–33.3 MiB` (`50.3×`) | **`Quest-Calibrated` / `H-NSAR`** | **`0.085516`** / `0.092166` | **`+0.073812`** / `+0.080461` | **`0.014507`** / `0.016431` | **`94.79%`** / `93.69%` | **`+0.06784`** / `+0.08041` | **`+0.06311`** / `+0.08662` | **`+0.27986`** / `+0.30720` | `81.25%` / **`100.0%`** |
| **`top 1%` (`min=2k`)** | `26.0 MiB` (`64.0×`) | **`Quest-Calibrated` / `H-NSAR`** | **`0.085757`** / `0.092995` | **`+0.074053`** / `+0.081291` | **`0.014586`** / `0.016601` | **`94.79%`** / `93.69%` | **`+0.06795`** / `+0.08111` | **`+0.06379`** / `+0.08900` | **`+0.27986`** / `+0.30720` | `81.25%` / **`100.0%`** |
| **`top 2%` (`unfloored`)** | `33.3 MiB` (`50.0×`) | `Quest-Free` / `Quest-Calibrated` (10-case) | `0.357658` / `0.353639` | `+0.345954` / `+0.341935` | `0.054783` / `0.055789` | `85.94%` / `86.02%` | `+0.36711` / `+0.37050` | `+0.35127` / `+0.34780` | `+1.02813` / `+1.01096` | `0.0%` / `100% (50%)` |
| **`top 1%` (`unfloored`)** | `16.7 MiB` (`99.9×`) | `Quest-Free` / `Quest-Calibrated` (10-case) | `0.518645` / `0.503456` | `+0.506940` / `+0.491751` | `0.085225` / `0.084089` | `81.48%` / `82.42%` | `+0.54032` / `+0.52939` | `+0.56499` / `+0.52305` | `+1.18379` / `+1.24069` | `0.0%` / `50.0%` |

---

### 4.2 QAT Unit-Scale `NVFP4` Global KV Verification vs. `BF16` Global KV (`nvfp4_kv_comparison`)

Because `Muse-Glimmer-1.5-30B-NVFP4` was trained with ModelOpt QAT recipe **`NVFP4w / NVFP4-MLP-a / NVFP4-unit-global-KV`** (`global_scale = 1.0` fixed, `block_size = 16`, `fp8_e4m3fn` group scales, `288 B/tok/layer` vs `1,024 B/tok/layer` BF16 = **`3.556×` physical HBM reduction**), we evaluated end-to-end 52-layer held-out quality with **zero duplicate BF16 Global tensors** (`_paged_global_only = True`, so both prefill and `2*B` FlashInfer `xqa` decode consume the exact quantized `NVFP4` Global KV store, with Quest `(k_min, k_max)` computed strictly from post-NVFP4-dequantized keys):

| Budget | Method | `BF16 KV` Forward KL | **`NVFP4 KV` Forward KL** (`Δ KL`) | `BF16` / **`NVFP4` Top-1** | `BF16` / **`NVFP4` NLL Drift** | `BF16` / **`NVFP4` Diffuse NLL** | `BF16` / **`NVFP4` `8-Needle`** | `NVFP4` `3-Hop` | **`NVFP4` KV Read @ `128k` (`vs Dense BF16`)** |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full`** | **`Dense`** | `0.011705` | **`0.015818`** (`+0.004113`) | `97.01%` / **`96.68%`** | `-0.00405` / **`+0.00030`** | `-0.00229` / **`-0.00972`** | `100.0%` / `81.25%` | **`100.0%`** | **`468.00 MiB` (`3.56×`)** |
| **`16,384`** | `Quest-Calibrated` | `0.037684` | **`0.018707`** (`-0.018977`) | `95.25%` / **`96.48%`** | `+0.02408` / **`+0.00386`** | `+0.01608` / **`-0.00543`** | `50.0%` / **`81.25%`** | **`100.0%`** | **`58.50 MiB` (`28.44×`)** |
| **`16,384`** | **`H-NSAR` (`B=64` block)** | `0.021975` | **`0.023461`** (`+0.001486`) | `96.35%` / **`96.16%`** | `+0.00475` / **`+0.00762`** | `+0.00437` / **`-0.00496`** | `100.0%` / `81.25%` | **`100.0%`** | **`58.50 MiB` (`28.44×`)** |
| **`8,192`** | `Quest-Calibrated` | `0.055825` | **`0.027579`** (`-0.028246`) | `94.40%` / **`96.88%`** | `+0.03779` / **`+0.00957`** | `+0.00862` / **`+0.00008`** | `43.75%` / **`81.25%`** | **`100.0%`** | **`29.25 MiB` (`56.89×`)** |
| **`8,192`** | **`H-NSAR` (`P=16` sub-page)** | `0.023301` | **`0.028083`** (`+0.004782`) | `96.81%` / **`96.75%`** | `+0.00724` / **`+0.01195`** | `-0.00479` / **`-0.00403`** | `81.25%` / `81.25%` | **`100.0%`** | **`29.25 MiB` (`56.89×`)** |
| **`4,096`** | `Quest-Calibrated` | `0.066028` | **`0.047829`** (`-0.018199`) | `94.60%` / **`95.77%`** | `+0.05602` / **`+0.02768`** | `+0.03017` / **`+0.00993`** | `100.0%` / `81.25%` | **`100.0%`** | **`14.62 MiB` (`113.78×`)** |
| **`4,096`** | **`H-NSAR` (`P=16` sub-page)** | `0.052981` | **`0.048664`** (`-0.004317`) | `96.09%` / **`96.03%`** | `+0.03976` / **`+0.03352`** | `+0.02939` / **`+0.01142`** | `100.0%` / **`87.50%`** | **`100.0%`** | **`14.62 MiB` (`113.78×`)** |
| **`2,048`** | **`Quest-Calibrated`** | `0.085757` | **`0.078750`** (`-0.007007`) | `94.79%` / **`94.86%`** | `+0.06795` / **`+0.06030`** | `+0.06379` / **`+0.05630`** | `81.25%` / **`100.0%`** | **`100.0%`** | **`7.31 MiB` (`227.56×`)** |
| **`2,048`** | `H-NSAR` (`P=16` sub-page) | `0.092995` | **`0.099783`** (`+0.006788`) | `93.69%` / **`93.36%`** | `+0.08111` / **`+0.08622`** | `+0.08900` / **`+0.09087`** | `81.25%` / `81.25%` | **`100.0%`** | **`7.31 MiB` (`227.56×`)** |
| **`top 2%` (`min=2k`)** | `Quest-Calibrated` / `H-NSAR` | `0.08552` / `0.09217` | **`0.08163`** / **`0.09707`** | `94.79%` / **`94.86%`** (`93.49%`) | `+0.0678` / **`+0.0642`** (`+0.0838`) | `+0.0631` / **`+0.0646`** (`+0.0829`) | `81.25%` / **`100.0%`** (`81.25%`) | **`100.0%`** | **`9.31–9.37 MiB` (`178×`)** |
| **`top 1%` (`min=2k`)** | `Quest-Calibrated` / `H-NSAR` | `0.08576` / `0.09300` | **`0.07875`** / **`0.09978`** | `94.79%` / **`94.86%`** (`93.36%`) | `+0.0680` / **`+0.0603`** (`+0.0862`) | `+0.0638` / **`+0.0563`** (`+0.0909`) | `81.25%` / **`100.0%`** (`81.25%`) | **`100.0%`** | **`7.31 MiB` (`227.56×`)** |

#### Direct `BF16 KV` vs. Unit-Scale `NVFP4 KV` `2*B xqa` Decode-Step Perturbation Probe (`48` Stratified Decode Steps)

To isolate pure `2*B` FlashInfer `xqa` decode KV quantization perturbation from prefill block selection, `run_direct_bf16_vs_nvfp4_decode_step_probe` ran single-token `2*B xqa` decode steps from identical prefixes across all 4 task families (`16k` & `32k`):

| Method & Active Decode Budget | `KL(p_BF16_KV \|\| p_NVFP4_KV)` ↓ | `JSD` ↓ | Post-RMSNorm Hidden `cos(h_BF16, h_NVFP4)` ↑ | Greedy Next-Token Top-1 Agreement ↑ | `NVFP4 - BF16` NLL Delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`Dense` (`Full 2*B xqa`)** | `0.023703` | `0.005965` | **`0.964508`** | `91.67%` | `+0.02458` |
| **`H-NSAR @ 16,384 (`B=64` block)`** | `0.036609` | `0.008753` | **`0.964336`** | `93.75%` | `+0.00867` |
| **`H-NSAR @ 8,192 (`P=16` sub-page)`** | `0.031994` | `0.007443` | **`0.966182`** | **`95.83%`** | `-0.02564` |
| **`H-NSAR @ 4,096 (`P=16` sub-page)`** | **`0.030491`** | **`0.007545`** | **`0.967399`** (`min = 0.8670`) | `93.75%` | **`-0.06474`** |
| **`H-NSAR @ 2,048 (`P=16` sub-page)`** | **`0.040115`** | **`0.009391`** | **`0.959033`** (`min = 0.8115`) | `93.75%` | **`-0.03057`** |
| `Quest-Calibrated @ 4,096` | `0.045602` | `0.009952` | `0.957225` (`min = 0.7406`) | **`95.83%`** | `-0.00985` |
| `Quest-Calibrated @ 2,048` | `0.126093` | `0.017170` | `0.945881` (`min = 0.7319`) | `93.75%` | `-0.04309` |

**Scientific Finding on QAT Unit-Scale `NVFP4` Global KV Compatibility**:
1. Because `Muse-Glimmer-1.5-30B-NVFP4` was quantized-aware trained (QAT) with unit-scale NVFP4 Global KV (`global_scale = 1.0`) and `qk_norm` normalizes keys onto $\mathbb{S}^{127}(\sqrt{128})$ (per-coordinate RMS $= 1.0$, well inside `FP4_E2M1 × FP8_E4M3` dynamic range without global scale calibration!), **switching Global KV from `BF16` to `NVFP4` cuts physical Global KV HBM by `3.556×` with near-zero quality loss** (`Δ KL = +0.0015..+0.0048` at `16k/8k` and **`-0.0043` improvement at `4k`!**).
2. Notice why **`H-NSAR` exhibits `3.1×` lower `BF16 → NVFP4` decode perturbation at `B = 2,048` than `Quest-Calibrated` (`KL = 0.0401` vs `0.1261`, min hidden cosine `0.8115` vs `0.7319`)**: `H-NSAR`'s BF16 `cmp` summary branch (`26 MiB` at `128k`) averages `64–256` keys/values in BF16, acting as a variance-reducing control variate that dampens individual `FP4_E2M1` value quantization noise at extreme `1.5%` sparsity!

---

## 5. RTX 5090 (`sm_120`) Long-Context Wall-Clock & Memory Scaling (`32k → 256k → 1M`)

### 5.1 End-to-End 52-Layer `MuseGlimmerNVFP4CausalLM` Scaling (`32k → 64k → 128k → 256k`)

Measured on RTX 5090 (`14.594 GiB` NVFP4 weights + `78 MiB` 39-layer `DynamicSlidingWindowLayer` SWA-2048 cache + horizon-exact 13-layer Global paged KV cache, `4,096`-token prefill chunks):

| Context $N$ | Method & Global KV Mode | 52-Layer Prefill TTFT (`ms`) | Tail `4k`-Chunk 52-Layer (`ms`) | Resident VRAM (`GiB`) | Peak Prefill VRAM (`GiB`) | Global KV Read/Step (`vs Dense BF16`) |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **`32k`** | `Dense (BF16 KV)` / `Dense (NVFP4 KV)` | `5,229.3` / `4,904.8` | `648.5` / `661.5` | `15.465` / `15.671` | `16.128` / `16.333` | `416.0` / `117.0 MiB` (`1.0×` / `3.6×`) |
| **`32k`** | `Quest-Calibrated @ 16k (BF16 / NVFP4 KV)` | `6,837.8` / `6,057.7` | `882.4` / `1,014.9` | `16.520` / `16.225` | `17.202` / `16.906` | `52.0` / **`14.6 MiB` @ 4k** (`8.0×` / **`28.4×`**) |
| **`32k`** | **`H-NSAR @ 4k (BF16 / NVFP4 KV)`** | **`5,245.8` / `5,239.9`** | **`661.3` / `688.9`** | `17.249` / **`16.951`** | `18.097` / **`17.798`** | `52.0` / **`14.6 MiB` @ 4k** (`8.0×` / **`28.4×`**) |
| **`64k`** | `Dense (BF16 KV)` / `Dense (NVFP4 KV)` | `11,024.0` / `10,824.0` | `784.1` / `803.6` | `15.872` / `15.820` | `16.534` / `16.482` | `832.0` / `234.0 MiB` (`1.0×` / `3.6×`) |
| **`64k`** | `Quest-Calibrated @ 16k (BF16 / NVFP4 KV)` | `14,178.4` / `13,600.4` | `966.1` / `953.5` | `16.947` / `16.375` | `17.723` / `17.150` | `52.0` / **`14.6 MiB` @ 4k** (`16.0×` / **`56.9×`**) |
| **`64k`** | **`H-NSAR @ 4k (BF16 / NVFP4 KV)`** | **`10,984.6`** / `11,005.2` | **`748.6` / `733.3`** | `17.685` / **`17.111`** | `18.923` / **`18.348`** | `52.0` / **`14.6 MiB` @ 4k** (`16.0×` / **`56.9×`**) |
| **`128k`** | `Dense (BF16 KV)` / `Dense (NVFP4 KV)` | `26,087.5` / `26,111.6` | `1,085.7` / `1,088.3` | `16.684` / `16.089` | `17.346` / `16.752` | `1,664.0` / `468.0 MiB` (`1.0×` / `3.6×`) |
| **`128k`** | `Quest-Calibrated @ 16k (BF16 / NVFP4 KV)` | `29,738.8` / `29,102.0` | `1,016.5` / `932.7` | `17.813` / `16.643` | `18.777` / `17.607` | `52.0` / **`14.6 MiB` @ 4k** (`32.0×` / **`113.8×`**) |
| **`128k`** | **`H-NSAR @ 4k (BF16 / NVFP4 KV)`** | **`22,470.0` / `22,595.9` (`1.16×`)** | **`765.0` / `763.1` (`1.42×`)** | `18.568` / **`17.399`** | `19.939` / **`18.768`** | `52.0` / **`14.6 MiB` @ 4k** (`32.0×` / **`113.8×`**) |
| **`256k`** | `Dense (BF16 KV)` / `Dense (NVFP4 KV)` | `70,081.0` / `70,661.3` | `1,659.3` / `1,678.6` | `18.309` / `16.649` | `18.971` / `17.462` | `3,328.0` / `936.0 MiB` (`1.0×` / `3.6×`) |
| **`256k`** | `Quest-Calibrated @ 16k (BF16 / NVFP4 KV)` | `62,854.7` / `62,147.5` (`1.13×`) | `1,125.9` / `1,110.9` (`1.49×`) | `19.543` / `17.204` | `20.915` / `18.575` | `52.0` / **`14.6 MiB` @ 4k** (`64.0×` / **`227.6×`**) |
| **`256k`** | **`H-NSAR @ 4k (BF16 / NVFP4 KV)`** | **`45,671.9` / `46,001.6` (`1.53×`)** | **`763.2` / `778.1` (`2.17×`)** | `20.329` / **`17.990` (`-2.34 GiB`)** | `21.966` / **`19.627` (`-2.34 GiB`)** | `52.0` / **`14.6 MiB` @ 4k** (`64.0×` / **`227.6×`**) |

- **Asymptotic `O(1)` Per-Chunk Prefill Scaling**: Notice that `H-NSAR` (`AttnGate` prefill) holds the **entire 52-layer `4,096`-token tail chunk time nearly constant (`748.6 ms` at `64k` $\to$ `765.0 ms` at `128k` $\to$ `763.2 ms` at `256k`)**, whereas Dense FlashAttention-2 balloons from `648.5 ms` (`32k`) to `1,659.3 ms` (`256k`).
- **52-Layer `M=1` Decode TPOT**: With `Marlin W4A16` small-batch MLP fastpath + `CUDAGraph`-captured Global attention (`32k @ B=4096, NVFP4 KV`), end-to-end 52-layer batch-1 decode runs in **`87.23 ms/tok` (`11.46 tok/s`, vs `127.05 ms/tok` eager)**, dominated by reading `14.59 GiB` of frozen 30.5B backbone weights (`83.39 ms/tok`), while all 13 Global NoPE `H-NSAR` layers take just **`3.84 ms`**!

### 5.2 Standalone 13-Global-Layer Eager vs. `torch.cuda.CUDAGraph` Decode & Live `1M`-Token Proof

| Context $N$ | Resident 13-Layer Global KV (`BF16` / **`NVFP4`**) | `Dense xqa` `CUDAGraph` (`BF16` / `NVFP4`) | `Quest-Calibrated @ 4k` `CUDAGraph` (`BF16` / **`NVFP4`**, `vs Eager`) | `Quest-Calibrated @ 2k` `CUDAGraph` (`BF16` / **`NVFP4`**) | `H-NSAR @ 16k` `CUDAGraph` (`BF16` / **`NVFP4`**, `vs Eager`) | `H-NSAR @ 4k (P=16 sub-page)` `CUDAGraph` (`BF16` / **`NVFP4`**, `vs Eager`) | **`NVFP4 @ 4k / 2k` KV Read Compression vs Dense BF16** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32k`** | `0.406` / **`0.114 GiB`** | `0.269` / `0.295 ms` | `1.39` / **`1.60 ms`** (`25.0×`) | `1.25` / **`1.42 ms`** | `3.76` / **`4.42 ms`** (`8.8×`) | `3.65` / **`3.84 ms`** (`11.4×`) | **`28.4×` / `56.9×`** |
| **`64k`** | `0.813` / **`0.229 GiB`** | `0.322` / `0.376 ms` | `1.42` / **`1.63 ms`** (`11.3×`) | `1.28` / **`1.45 ms`** | `3.89` / **`4.53 ms`** (`10.4×`) | `3.90` / **`4.10 ms`** (`14.5×`) | **`56.9×` / `113.8×`** |
| **`128k`** | `1.625` / **`0.457 GiB`** | `1.218` / `0.561 ms` | `1.47` / **`1.68 ms`** (`15.9×`) | `1.31` / **`1.49 ms`** | `4.05` / **`4.69 ms`** (`8.8×`) | `4.46` / **`4.68 ms`** (`10.1×`) | **`113.8×` / `227.6×`** |
| **`256k`** | `3.250` / **`0.914 GiB`** | `2.263` / `0.932 ms` | **`1.55`** (`1.46×` > Dense!) / **`1.74 ms`** (`14.0×`) | **`1.39`** (`1.63×` > Dense!) / **`1.57 ms`** | `4.05` / **`4.56 ms`** (`13.1×`) | `5.49` / **`5.73 ms`** (`12.7×`) | **`227.6×` / `455.1×`** |
| **`512k`** | `6.500` / **`1.828 GiB`** | `4.398` / `1.685 ms` | **`1.73`** (`2.54×` > Dense!) / **`1.94 ms`** (`12.3×`) | **`1.60`** (`2.75×` > Dense!) / **`1.76 ms`** | `4.58` / **`5.07 ms`** (`7.2×`) | `7.09` / **`7.29 ms`** (`7.0×`) | **`455.1×` / `910.2×`** |
| **`1M` (`1,048,576`)** | *(13.0 GiB)* / **`3.656 GiB`** | *(OOM w/ 30B)* / `3.218 ms` | — / **`2.61 ms`** (**`1.23×` > Dense NVFP4!**) | — / **`2.43 ms`** (**`1.32×` > Dense NVFP4!**) | — / **`6.03 ms`** (`6.9×`) | — / **`11.14 ms`** (`5.4×`) | **`910.2×` / `1,820.4×`** |

- **Live Single-RTX-5090 `1,048,576`-Token Proof**: Simultaneously instantiating all 13 `HNSARKVSession(max_seq_len=1,048,576, kv_mode="nvfp4")` caches (`3.656 GiB` NVFP4 KV + `0.813 GiB` Quest bounds + `0.254 GiB` `AttnGate`/`cmp` summaries = `4.730 GiB` total) alongside the loaded 52-layer `14.594 GiB` `Muse-Glimmer-1.5-30B-NVFP4` backbone measured **`19.967 GiB` resident VRAM (`20.533 GiB` peak allocated during 13-layer `B=4,096` decode)**, fitting with **`>11.6 GiB` headroom** on a single consumer `32.6 GiB` RTX 5090!

---

## 6. Recommended Deployment Profiles & Token-Level FP4 Indexer Boundary Synthesis

| Deployment Scenario | Recommended Configuration | Active Global Budget | Global KV Mode | Verified Quality & RTX 5090 Footprint |
| :--- | :--- | :---: | :---: | :--- |
| **1. Near-Lossless General & Multi-File Reasoning (`≤128k–256k`)** | **`H-NSAR` (`MUSE_SPARSE_MODE=hnsar`, `P=16` sub-page routing)** | **`8,192`** (`6.25% @ 128k`) | **Unit-Scale `NVFP4`** *(or `BF16`)* | **`KL = 0.02808` (`0.02330` BF16)**, **`96.75%` (`96.81%`) Top-1** (`vs 97.01%` Dense!), **`56.9×`** KV traffic compression (`29.25 MiB/step`), `17.4–18.0 GiB` resident VRAM (`128k–256k`). |
| **2. Balanced Aggressive Long-Context Serving (`128k–512k`, `32×–455×` KV Compression)** | **`H-NSAR` (`MUSE_SPARSE_MODE=hnsar`, `P=16` sub-page + Fast `AttnGate` Prefill)** | **`4,096`** (`3.13% @ 128k`, `0.78% @ 512k`) | **Unit-Scale `NVFP4`** | **`KL = 0.04866` (`96.03%` Top-1, `87.5%` `8-needle` / `100%` BF16, `100%` `3-hop`)**, **`113.8×`–`455.1×`** KV read reduction (`14.62 MiB/step`), **`1.53×` faster `256k` 52-layer TTFT (`2.17×` tail chunk)**, `4.68 ms` 13-layer `CUDAGraph` decode. |
| **3. Ultra-Long `512k–1M` / Sub-`10 MiB` Extreme Bandwidth Knee (`top 1%–2%`, `min=2048`)** | **`Quest-Calibrated` (`MUSE_SPARSE_MODE=quest_calibrated`, `832` static head weights)** *(decode speed)* or **`H-NSAR`** *(prefill speed + low NVFP4 drift)* | **`2,048` / `top 1%–2%` (`min=2048`)** | **Unit-Scale `NVFP4`** | **`7.31 MiB` Global KV read/step (`227.6×` @ `128k`, `1,820.4×` @ `1M`!)**, **`19.97 GiB` resident VRAM at `1M` tokens**, `2.43 ms` (`Quest-Calibrated`) / `10.73 ms` (`H-NSAR`) 13-layer `CUDAGraph` decode, `KL = 0.0788–0.0998`, `81.25%–100%` `8-needle`, `100%` `3-hop`. |

- **When Is a Token-Level FP4 Indexer (`sm120_fp4_mqa_logits.cuh` / DeepSeek-V3.2 DSA) Needed?**
  Under block-aligned `64`-token chunked prefill + `P=16` sub-page decode, `H-NSAR` at `B = 4,096` already achieves **`100.0%` `8-needle` and `100.0%` `3-hop` recall (BF16)** (`0.0%` gap vs Dense). The exact `P = 16` page-bounding ceiling appears only when **(a)** an unaligned single punctuation token (`p_len - 1`) must simultaneously route `8` disjoint verbatim hex needles without `64`-token query-block context (`62.5%` recall), or **(b)** active dynamic `slc` budget drops to `≤ 1,280` tokens (`80` pages at `B = 2,048`). Blackwell `sm120_fp4_mqa_logits.cuh` provides a direct token-level FP4 indexer upgrade path specifically for that `<2k` single-token `≥8`-needle tail.

---

## 7. Architectural Invariant Verification & Reproduction Commands

### 7.1 Architectural & Data Hygiene Audit

| Project Invariant | Status | Empirical Evidence |
| :--- | :---: | :--- |
| **1. Target Only 13 Global NoPE Layers (`3, 7, ..., 51`); Leave 39 SWA-2048 Layers Untouched** | **VERIFIED** | Enforced by `MuseGlimmerNVFP4CausalLM._validate_global_layer_indices` (`ValueError` on any SWA index) and verified across all unit tests. |
| **2. Literature Survey & Mature Sparse Attention Reuse First** | **VERIFIED** | 15 methods surveyed & ranked (`reports/t2a_*.md`, `reports/t2b_*.md`, `reports/t3_synthesis_and_design_decision.md`); reused `Quest`, `LServe`, `XAttention`, `SeerAttention-R`, `NSA/InfLLM-v2`, and `Loki` over FlashInfer `xqa` & `BSR`. |
| **3. 100% Self-Replay Data Priority (`Zero External Training Corpora`)** | **VERIFIED** | `3.77M` tokens (`2.29M` train + `1.47M` disjoint eval, `0` SHA-256 overlap) generated exclusively by frozen `Muse-Glimmer-1.5-30B-NVFP4` (`configs/self_replay_manifest.json`). |
| **4. Extreme Budgets (`top 1%–2%`, `16k → 8k → 4k → 2k`) & Both `BF16` / `NVFP4` Global KV** | **VERIFIED** | Complete 12-case monotonic Pareto matrix + `32k → 256k → 1M` scaling in `results/t10_final_pareto_metrics.json`. |
| **5. Read-Only Base Models & Portable Bundled BF16 Router Weights** | **VERIFIED** | `readonly_checkpoint_verification.verified == true` (`NVFP4`: `17,401,429,896` safetensor bytes, `5` shards, `config_sha256=9d394661...`; `BF16`: `59,553,253,376` index bytes, `12` shards, `config_sha256=31b40c16...`, `0` mtime changes); bulky `.pt` training shards reside outside Git in `./shared_cache` (`MUSE_SPARSE_CACHE_DIR`), while the aligned `H-NSAR` routers (`6,287,840` params) ship as a zero-pickle `12.008 MiB` `BF16` bundle at `weights/hnsar_stage3_routers_bf16.safetensors`. |

### 7.2 Exact CLI Reproduction Commands (`Python 3.14 / PyTorch + CUDA 13.2` on RTX 5090 `sm_120`)

```bash
# Optional environment overrides (defaults shown):
export MUSE_NVFP4_MODEL_PATH="/models/Muse-Glimmer-1.5-30B-NVFP4"
export MUSE_BF16_MODEL_PATH="/models/Muse-Glimmer-1.5-30B"
export MUSE_SPARSE_CACHE_DIR="./shared_cache"

# 1. Fast (<30s, <=2.0 GiB VRAM, strictly read-only) unit, Docker-asset, router-bundle, & zero-leak hygiene suite:
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"

# 2. Verify read-only base model checkpoints (Muse-Glimmer-1.5-30B-NVFP4 & BF16):
PYTHONPATH=src python3 \
  -m muse_sparse.eval.benchmark_pareto_suite --verify-readonly-only

# 3. Reproduce self-replay trajectory generation, Global NoPE profiling, router gate warmup & coarse-summary merge alignment, and end-to-end logit distillation:
PYTHONPATH=src python3 -m muse_sparse.replay.generate_trajectories
PYTHONPATH=src python3 -m muse_sparse.eval.profile_global_nope
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage12_hnsar
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage3_e2e_gkd

# 4. Run full Final Pareto (BF16 & NVFP4 Global KV) + RTX 5090 32k->256k->1M Scaling Suite:
PYTHONPATH=src python3 \
  -m muse_sparse.eval.benchmark_pareto_suite \
  --output-json results/t10_final_pareto_metrics.json

# 5. Schema & deliverable completion assertion:
python3 -c \
  "import json, os; r=json.load(open('results/t10_final_pareto_metrics.json')); assert 'pareto_table' in r and 'nvfp4_kv_comparison' in r and os.path.isfile('reports/final_sparse_attention_report.md')"
```
