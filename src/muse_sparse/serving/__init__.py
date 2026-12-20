"""Native vLLM general_plugins sparse-attention serving integration for Muse-Glimmer-1.5-30B."""

from .vllm_plugin import (
    SUPPORTED_SPARSE_MODES,
    GlobalSparseTelemetry,
    PagedGlobalBlockSummaryCache,
    SparseServingConfig,
    VLLMPagedGlobalSparseRunner,
    dequantize_mxfp8_weight,
    dequantize_quantized_vision_weights_stream,
    get_active_sparse_serving_config,
    get_sparse_plugin_telemetry,
    is_sparse_plugin_enabled,
    parse_sparse_budget_spec,
    register_vllm_sparse_plugin,
    reset_sparse_plugin_telemetry,
)

__all__ = [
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
    "parse_sparse_budget_spec",
    "register_vllm_sparse_plugin",
    "reset_sparse_plugin_telemetry",
]
