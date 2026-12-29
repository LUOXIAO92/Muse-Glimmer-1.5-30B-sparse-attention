# Archived Exploratory Sparse-Attention Methods

This directory preserves earlier sparse-attention prototypes, routers, LoRA adapters, benchmark reports, plots, scripts, notebooks, and legacy unit tests explored during the development of **`NoPE-Indexer`** for Meta's **`Muse-Glimmer-1.5-30B`**.

All active production code, serving plugins, quantized benchmarks, and HuggingFace-hosted weights in the root repository now focus exclusively on **`NoPE-Indexer`** ([`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer), SHA-256 manifest tracked in [`weights/nope_indexer_manifest.json`](../weights/nope_indexer_manifest.json)). Everything in [`legacy_explorations/`](legacy_explorations/) is preserved strictly as a scientific negative-result and historical reference — no active module under `src/muse_sparse/` imports from `archive/`.

---

## Directory Map (`archive/legacy_explorations/`)

- **`src/`**: Earlier exploratory implementations including training-free and head-calibrated `Quest + XAttention` (`baseline_quest_xattention.py`), 64-token block-router `H-NSAR` (`hnsar_attention.py`, `triton_sparse_decode.py`, `triton_sparse_prefill.py`), BF16 Global-NoPE `QK` LoRA joint training (`bf16_lora_model.py`, `train_bf16_lora_hnsar_joint.py`), Stage-1/2/3 `H-NSAR` alignment trainers (`train_stage12_hnsar.py`, `train_stage3_e2e_gkd.py`), and early profiling/evaluation suites (`profile_global_nope.py`, `long_context_suite.py`, `benchmark_pareto_suite.py`, `phase2b_ruler_and_modelcard_eval.py`, `phase3_eval_suite.py`, `vllm_replay_plugin.py`).
- **`weights/`**: Historical JSON manifests (`router_manifest.json`, `phase2b_joint_manifest.json`) documenting superseded router and LoRA checkpoints (all binary `.safetensors` weights have been removed from Git so zero binary model weights remain tracked in the repository).
- **`configs/`**: Head-calibration weights (`calibrated_qhead_weights.json`) and initial literature survey matrices (`selected_architecture_spec.json`, `t2a_method_matrix.json`, `t2b_learned_and_runtime_matrix.json`).
- **`reports/` & `results/`**: Historical stage reports (`t1`–`t10`, `head_to_head_benchmarks`, `phase2*`, `phase3_*`) and their raw JSON outputs.
- **`assets/` & `scripts/` & `notebooks/`**: Superseded multi-method comparison charts, plotting scripts, and Colab provisioning notebooks.
- **`tests/`**: Legacy unit tests targeting archived modules.

---

## Four Scientific Lessons That Led to `NoPE-Indexer`

Across `16k → 128k` RULER stress tests, held-out `32k` logit-KL diagnostics, and multimodal Model Card evaluations (`MLCR`, `MMMU Pro`, `ScreenSpot-Pro`), four concrete retrieval blind spots emerged in the earlier exploratory designs:

1. **Query Dilution from `AvgPool64(Q)` Block-Averaged Prefill Scoring**
   - Earlier 64-token block routers averaged consecutive query vectors into 64-token query blocks (`AvgPool64(Q)`) before computing dot products against key summaries. When a single passkey or entity query sat inside a 64-token prompt window surrounded by filler tokens, averaging the query diluted the retrieval signal before scoring even happened.
   - **`NoPE-Indexer` fix**: Zero query averaging anywhere. Every query token $t$ computes its own exact single-token indexer query $q_t$, and prefill coalesces page scores strictly *after* dot-product scoring via causal **tile-max** across 16-token query tiles (`Exact-Q 4×4 → P=16`).

2. **The `256`-Dimensional `k_proj` Information Bottleneck**
   - `Muse-Glimmer-1.5-30B`'s 13 Global NoPE layers use `16:1` GQA (`32 Q : 2 KV`, `head_dim = 128`), so the base key projection compresses the `6,656`-dimensional hidden state down to just `2 × 128 = 256` dimensions. Earlier routers fed post-`k_proj` keys into a tiny MLP gate, starving the router of lexical and entity features that had already been compressed away for value retrieval.
   - **`NoPE-Indexer` fix**: Decouple the indexer completely from `k_proj`. `NoPE-Indexer` projects directly from the full `6,656`-dim post-`input_layernorm` hidden state into dedicated Pure-NoPE indexer projections (`67.76M` params total across 13 layers, stored at `68.38 MiB` in per-row `FP8`).

3. **Channelwise Bounding-Box (`k_min`, `k_max`) Phantom False Positives**
   - `Quest`-style bounding-box routers summarize each page by independent channelwise `(min, max)` envelopes across tokens. On high-entropy random-UUID distractors (`niah_multikey_2/3` in `RULER`), mixing extreme coordinate values from *different* tokens inside a page fabricates synthetic "phantom" keys with artificially high inner products, causing dense distractor pages to crowd out true needles.
   - **`NoPE-Indexer` fix**: Replace channelwise bounding boxes with pure linear means over fine **4-token sub-blocks** (`4` sub-blocks per `P = 16` page) followed by unit-RMS normalization and max-pooling over the 4 sub-blocks — eliminating phantom cross-token vectors while compressing the 4-bit Index Cache (`FP4` / `INT4`) to `72 B/vec` (`58.5 MiB` total at `128k` across all 13 layers).

4. **Short-Context & Multimodal Drift from Backbone QK-LoRA Adapters**
   - Attaching rank-32 `Q/K` LoRA adapters directly to the 13 Global NoPE layers improved `128k` RULER over 64-block routers, but mutating the base `q_proj`/`k_proj` projections altered the model's exact behavior on short-context and multimodal tasks even when `seq_len <= budget`, and required maintaining separate merged weights.
   - **`NoPE-Indexer` fix**: Keep **100% of the `30.5B` language backbone and `1.8B ViT-G/14` vision encoder strictly frozen** (zero LoRA). Whenever `seq_len <= budget`, attention falls through to unmodified Full Attention with exact bit-for-bit parity (`0.0` drift), and the same `68.38 MiB` `NoPE-Indexer` checkpoint transfers **zero-shot (`0` retraining steps)** across `BF16`, official Meta `NVFP4`, and `GGUF Q4_K_M`.
