"""Muse-Glimmer-1.5-30B-NVFP4 sparse attention runtime and P=16 hierarchical paged KV package."""

from .runtime.env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    ensure_runtime_path,
)

ensure_runtime_path()

from .kv_cache import (
    HierarchicalPagedKVCache,
    KVCacheMode,
    SparseDecodeResult,
    normalize_kv_mode,
)
from .runtime import (
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    FrozenNVFP4Linear,
    MuseGlimmerNVFP4CausalLM,
    NVFP4Mode,
    NVFP4ModelMemoryReport,
    NVFP4NormedEmbedding,
    apply_logit_softcap,
    chunked_softcapped_kl_loss,
    chunked_softcapped_lm_head,
    dequantize_nvfp4_weight,
    load_single_bf16_reference_decoder_layer,
    load_single_dequant_reference_decoder_layer,
    load_single_nvfp4_decoder_layer,
    load_text_config,
    load_tokenizer,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BF16_CHECKPOINT",
    "DEFAULT_BF16_MODEL_PATH",
    "DEFAULT_BUNDLED_HNSAR_SAFETENSORS",
    "DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST",
    "DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS",
    "DEFAULT_FINAL_LOGIT_SOFTCAPPING",
    "DEFAULT_NVFP4_CHECKPOINT",
    "DEFAULT_OUTPUT_MULTIPLIER",
    "DEFAULT_SPARSE_CACHE_DIR",
    "FrozenNVFP4Linear",
    "GLOBAL_NOPE_LAYER_INDICES",
    "HierarchicalPagedKVCache",
    "KVCacheMode",
    "MuseGlimmerNVFP4CausalLM",
    "NVFP4Mode",
    "NVFP4ModelMemoryReport",
    "NVFP4NormedEmbedding",
    "SLIDING_ROPE_LAYER_INDICES",
    "SparseDecodeResult",
    "apply_logit_softcap",
    "chunked_softcapped_kl_loss",
    "chunked_softcapped_lm_head",
    "dequantize_nvfp4_weight",
    "ensure_runtime_path",
    "load_single_bf16_reference_decoder_layer",
    "load_single_dequant_reference_decoder_layer",
    "load_single_nvfp4_decoder_layer",
    "load_text_config",
    "load_tokenizer",
    "normalize_kv_mode",
]
