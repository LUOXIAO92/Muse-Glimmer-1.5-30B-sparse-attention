# Muse-Glimmer-1.5-30B-sparse-attention

Blackwell (`sm_120`) NVFP4 PyTorch runtime, 100% self-replay alignment pipeline, `P=16` BF16 / unit-scale NVFP4 hierarchical paged KV engine, and **Tier-2 `H-NSAR`** (`6,287,840` trainable parameters across the 13 Global NoPE `32Q:2KV` layers) for **Muse-Glimmer-1.5-30B**.

## Bundled Aligned `H-NSAR` Routers

The Stage-3 self-replay-aligned 13-layer `H-NSAR` routers (`6,287,840` parameters, Convex Online-LSE Partition Merge, `fine16_budget_threshold = 8192`) are bundled directly in zero-pickle `BF16` `safetensors` format:

- `weights/hnsar_stage3_routers_bf16.safetensors` (`12.008 MiB`, 169 tensors)
- `weights/router_manifest.json` (SHA-256 checksum and architectural metadata)

Load out of the box in Python:

```python
from muse_sparse.attention import DEFAULT_BUNDLED_HNSAR_SAFETENSORS
from muse_sparse.replay import load_hnsar_router_checkpoint

cores, meta = load_hnsar_router_checkpoint(DEFAULT_BUNDLED_HNSAR_SAFETENSORS, device="cuda")
```

## Portable Environment Configuration

| Environment Variable | Default Value | Description |
| :--- | :--- | :--- |
| `MUSE_NVFP4_MODEL_PATH` | `/models/Muse-Glimmer-1.5-30B-NVFP4` | Read-only ModelOpt NVFP4 primary checkpoint |
| `MUSE_BF16_MODEL_PATH` | `/models/Muse-Glimmer-1.5-30B` | Read-only BF16 reference checkpoint |
| `MUSE_SPARSE_CACHE_DIR` | `./shared_cache` | Local directory for self-replay `.pt` shards & training checkpoints |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA toolkit root (`nvcc` for FlashInfer JIT) |

## Verification & Reports

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_public_release_hygiene.py"
```

See [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md) for the complete `16k -> 2k` & `top 1%-2%` Pareto tables, BF16 vs unit-scale NVFP4 Global KV analysis, and `32k -> 1M` scaling benchmarks.
