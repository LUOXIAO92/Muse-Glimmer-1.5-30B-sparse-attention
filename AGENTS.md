# AGENTS.md — Task Worker Rules

## Context Pointers

- [`CONTEXT.md`](CONTEXT.md): Read first in every session for read-only model locations (`Muse-Glimmer-1.5-30B-NVFP4` primary, `Muse-Glimmer-1.5-30B` BF16 reference) and research constraints.
- [`docs/project-spec.md`](docs/project-spec.md): Read first when designing, implementing, or evaluating sparse attention mechanisms, self-replay pipelines, or token budgets.

## Architectural & Data Invariants

- **Target Layers**: `Muse-Glimmer-1.5-30B` has 52 text layers (`[Local, Local, Local, Global] × 13`). Leave the 39 `sliding_attention` (`window = 2048`, RoPE) layers intact unless your task states otherwise; focus sparsity routing and KV compression on the **13 Global NoPE (`rope_theta = 0`, `32 Q : 2 KV` 16:1 GQA, `head_dim = 128`, `qk_norm` with `qk_scale_factor = 3.87`, `gate_proj`)** layers (`3, 7, 11, ..., 51`).
- **Mature Reuse & Extreme Top-K**: Reuse and adapt proven sparse-attention algorithms and kernels (block/page selection, GQA-grouped routing, self-distilled gates) capable of scaling active token budgets from `top 1%~2%` / `16384` down through `8192` and `4096`.
- **Self-Replay Alignment**: Generate calibration, distillation, and diagnostic trajectories from `Muse-Glimmer-1.5-30B` itself (layerwise attention-output reconstruction and softcapped logit KL with `final_logit_softcapping = 20.0`) rather than external training corpora.
- **Read-Only Checkpoints & Clean Git**: Open base model files under `/models/` (`MUSE_NVFP4_MODEL_PATH`, `MUSE_BF16_MODEL_PATH`) strictly read-only. Store large generated checkpoints, `.pt` files, replay caches, and raw activations in git-ignored `<SPARSE_CACHE_DIR>` directories (only compact bundled router weights under `weights/` are whitelisted); commit source code, configs, compact metrics JSON/CSV, plots, tests, and Markdown reports.

## Task Delivery Protocol

1. Implement and run the task's verification checks inside your assigned Task Worktree until all acceptance criteria pass.
2. Stage and commit only clean, reproducible deliverables (`git status` clean before submission).
3. Save your role report via GraphTraj MCP `submit_report` when applicable, then formally record the committed `HEAD` commit hash, `result_refs`, and verification `evidence_refs` via GraphTraj MCP `submit_result`.
