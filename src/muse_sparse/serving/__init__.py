"""Native vLLM general_plugins sparse-attention serving integration for Muse-Glimmer-1.5-30B."""

from .triton_sparse_decode_v3 import (
    run_triton_cudagraph_sparse_decode_v3,
    update_v3_subblock4_cache_static_decode,
)
from .vllm_plugin import (
    SUPPORTED_SPARSE_MODES,
    GlobalNoPELoRALayerTensors,
    GlobalNoPELoRAServingPack,
    GlobalSparseTelemetry,
    PagedGlobalBlockSummaryCache,
    SparseServingConfig,
    VLLMPagedGlobalSparseRunner,
    dequantize_mxfp8_weight,
    dequantize_quantized_vision_weights_stream,
    get_active_sparse_serving_config,
    get_sparse_plugin_telemetry,
    is_sparse_plugin_enabled,
    load_global_nope_lora_serving_pack,
    parse_sparse_budget_spec,
    register_vllm_sparse_plugin,
    reset_sparse_plugin_telemetry,
    reset_vllm_lora_pack_cache,
)

__all__ = [
    "GlobalNoPELoRALayerTensors",
    "GlobalNoPELoRAServingPack",
    "GlobalSparseTelemetry",
    "PagedGlobalBlockSummaryCache",
    "SUPPORTED_SPARSE_MODES",
    "SparseServingConfig",
    "VLLMPagedGlobalSparseRunner",
    "dequantize_mxfp8_weight",
    "dequantize_quantized_vision_weights_stream",
    "get_active_sparse_serving_config",
    "get_sparse_plugin_telemetry",
    "is_sparse_plugin_enabled",
    "load_global_nope_lora_serving_pack",
    "parse_sparse_budget_spec",
    "register_vllm_sparse_plugin",
    "reset_sparse_plugin_telemetry",
    "reset_vllm_lora_pack_cache",
    "run_triton_cudagraph_sparse_decode_v3",
    "update_v3_subblock4_cache_static_decode",
]
