# Task 1 Report: NVFP4 Checkpoint, Tensor Layout & Blackwell Runtime Environment Probe

## 1. Executive Summary

- **Hardware**: `NVIDIA GeForce RTX 5090` (`32,607 MiB` VRAM, `32,187 MiB` free, Compute Capability `12.0` / `sm_120`, driver `621.40`), `110 GiB` system RAM (`106 GiB` available), CUDA toolkit `13.2` (`V13.2.51`) at `/usr/local/cuda/bin/nvcc`.
- **Primary Checkpoint (`Muse-Glimmer-1.5-30B-NVFP4`)**: `17.4 GB` (`17,401,429,896` bytes across 5 safetensor shards, `2,778` weight keys), exported via `modelopt 0.39.0` (`MIXED_PRECISION`). All 52 text attention layers use `W4A16_NVFP4` (`group_size=16`, BF16 activations); all 52 text MLP blocks use `NVFP4` (`W4A4` with static `input_scale`).
- **Best Local Runtime (`py3.14`)**: `/home/luoxiao/.miniconda3/envs/py3.14/bin/python` (Python `3.14.7`) has PyTorch `2.13.0+cu130` (`sm_120` supported, `flex_attention` available), Triton `3.7.1`, FlashInfer `0.6.16.post3`, FlashAttention `2.8.3`, vLLM `0.28.0`, Safetensors `0.8.0`, and `transformers 5.16.1` with native `muse_glimmer` support.
- **Gaps Identified**: `nvidia-modelopt` (`modelopt`), `sglang`, `muse-inference`, and `flashinfer-cubin` are not installed in any local environment.

---

## 2. Read-Only Checkpoint Dissection

### 2.1 Text Architecture & Global NoPE Layers

Both `Muse-Glimmer-1.5-30B-NVFP4` (`config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`) and the BF16 reference `Muse-Glimmer-1.5-30B` (`config.json`, `GETTING_STARTED.md`) share the exact `MuseGlimmerForConditionalGeneration` (`model_type: muse_glimmer`) layout:

- **52 text layers**: `[sliding_attention, sliding_attention, sliding_attention, full_attention] × 13`
  - **39 SWA-2048 layers** (`window = 2048`, `rope_theta = 500000.0`): `[0, 1, 2, 4, 5, 6, ..., 50]`
  - **13 Global NoPE layers** (`rope_theta = 0`, `sliding_window = null`): `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]`
- **Attention geometry**: `hidden_size = 6656`, `num_attention_heads = 32`, `num_key_value_heads = 2` (`16:1` GQA), `head_dim = 128`, `attention_bias = false`.
- **Gating & Scaling**:
  - Gated attention (`self_attn.gate_proj`, `4096 × 6656` logical).
  - `qk_norm` is **parameter-free** (zero `qk_norm`/`q_norm`/`k_norm` tensors in `model.safetensors.index.json`), scaled by `qk_scale_factor = 3.87`.
  - `output_multiplier = 0.19611613513818404`
  - `final_logit_softcapping = 20.0`
- **MLP & Vocab**: `intermediate_size = 19968`, `hidden_activation = silu`, `vocab_size = 202048`, `max_position_embeddings = 1048576`.

### 2.2 Layer 0 (SWA-2048) vs Layer 3 (Global NoPE) Tensor Layout

Inspecting safetensor headers only (read-only) confirms Layer 0 and Layer 3 have identical tensor names, shapes, and dtypes:

| Module | Quant Algo | NVFP4 `weight` (`U8`) | `weight_scale` (`F8_E4M3`) | `weight_scale_2` (`F32`) | `input_scale` (`F32`) | BF16 `weight` (`BF16`) |
| --- | --- | --- | --- | --- | --- | --- |
| `self_attn.q_proj` | `W4A16_NVFP4` | `[4096, 3328]` | `[4096, 416]` | `[1]` | — | `[4096, 6656]` |
| `self_attn.k_proj` | `W4A16_NVFP4` | `[256, 3328]` | `[256, 416]` | `[1]` | — | `[256, 6656]` |
| `self_attn.v_proj` | `W4A16_NVFP4` | `[256, 3328]` | `[256, 416]` | `[1]` | — | `[256, 6656]` |
| `self_attn.gate_proj` | `W4A16_NVFP4` | `[4096, 3328]` | `[4096, 416]` | `[1]` | — | `[4096, 6656]` |
| `self_attn.o_proj` | `W4A16_NVFP4` | `[6656, 2048]` | `[6656, 256]` | `[1]` | — | `[6656, 4096]` |
| `mlp.gate_proj` | `NVFP4` (`W4A4`) | `[19968, 3328]` | `[19968, 416]` | `[]` | `[]` | `[19968, 6656]` |
| `mlp.up_proj` | `NVFP4` (`W4A4`) | `[19968, 3328]` | `[19968, 416]` | `[]` | `[]` | `[19968, 6656]` |
| `mlp.down_proj` | `NVFP4` (`W4A4`) | `[6656, 9984]` | `[6656, 1248]` | `[]` | `[]` | `[6656, 19968]` |
| `*_layernorm` (4×) | Unquantized | `BF16 [6656]` | — | — | — | `BF16 [6656]` |

**Key NVFP4 Quantization Details (`qat_quantization_spec.json`)**:
- Two FP4 (`fp4_e2m1`) weights are packed per `U8` byte (`3328 = 6656 / 2`).
- `weight_scale` stores one `fp8_e4m3fn` block scale per 16 weights (`416 = 6656 / 16`).
- `weight_scale_2` stores per-tensor `fp32` global scale as `amax / 2688.0` (shared across fused `[q, k, v, gate]` and `[gate, up]` groups).
- `kv_cache_quant_algo` is `null` in `config.json` (defaults to BF16 KV cache), though the QAT recipe supports runtime NVFP4 KV cache (`unit = 1.0` global scale, `block_size = 16`, post-`qk_norm` K and post-`v_proj` V) on the 13 Global NoPE layers only.

---

## 3. Local Python / Conda / Kernel Environment Inventory

All environments with PyTorch CUDA report `device_capability = [12, 0]` (`sm_120` supported) and `torch.nn.attention.flex_attention` available. Summary of key environments:

| Env | Python | PyTorch / CUDA | Triton | FlashInfer | FlashAttn | vLLM | Transformers (`muse_glimmer`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`py3.14`** *(recommended)* | `3.14.7` | `2.13.0+cu130` | `3.7.1` | `0.6.16.post3` | `2.8.3` | `0.28.0` | `5.16.1` (**Yes**) |
| `moss-image-trainer` | `3.12.15` | `2.14.0+cu130` | `3.8.0` | — | — | — | `5.20.1` (**Yes**) |
| `rl-rollout` | `3.13.14` | `2.11.0+cu130` | `3.6.0` | `0.6.13` | — | `0.25.0` | `5.12.1` (No) |
| `comfyui-dasiwa` | `3.12.13` | `2.12.0+cu130` | `3.7.0` | — | `2.8.3` | — | `5.9.0` (No) |
| `comfyui-default` | `3.13.14` | `2.13.0+cu130` | `3.7.1` | — | — | — | `5.14.1` (No) |
| `py3.12` | `3.12.11` | `2.10.0+cu130` | `3.6.0` | — | `2.8.3` | — | `4.57.6` (No) |
| `qwen-asr` | `3.12.13` | `2.12.1+cu130` | `3.7.1` | — | `2.8.3` | — | `4.57.6` (No) |
| `anima-trainer` | `3.12.13` | `2.7.0+cu128` | `3.3.0` | — | `2.6.3` | — | `4.54.1` (No) |

- **Missing across all environments**: `nvidia-modelopt` (`modelopt`), `sglang`, `muse-inference`, `flashinfer-cubin`, `flashinfer-jit-cache`.
- **Implications for downstream tasks**:
  - `py3.14` is the only local environment combining `transformers` with `muse_glimmer`, `flashinfer`, `flash_attn`, `vllm`, and `triton` + `flex_attention`.
  - Because `nvidia-modelopt` and `sglang` are absent locally, loading `Muse-Glimmer-1.5-30B-NVFP4` in PyTorch/Transformers or vLLM will either require installing `nvidia-modelopt` / `flashinfer-cubin` in a dedicated env or using `vllm 0.28.0` / custom Triton W4A16_NVFP4 dequantization kernels.

---

## 4. Git Hygiene Hardening

Updated `.gitignore` in the Task Worktree to ignore:
`*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.npz`, `checkpoints/`, `replay_cache/`, `activations/`, `data/raw/`, `results/caches/`.
