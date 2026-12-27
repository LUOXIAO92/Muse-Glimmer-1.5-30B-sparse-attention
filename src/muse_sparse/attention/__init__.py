"""Decoupled Pure-NoPE ``4x4 -> P=16`` ``NoPE-Indexer`` sparse attention modules."""

from ..runtime.env import (
    DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
    DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS,
)
from .background_summary import (
    BackgroundSummaryBranch,
    BranchFusionResult,
    FusionMode,
    OnlineLSEBranchFusion,
    build_flex_block_mask_from_2kv,
    count_trainable_parameters,
)
from .nope_indexer import (
    HNSAR_V3_SCHEMA_VERSION,
    DecoupledNoPEPageIndexer,
    NoPEIndexerBudgetPlan,
    NoPEIndexerConfig,
    NoPEIndexerCore,
    NoPEIndexerForwardResult,
    NoPEIndexerGlobalAttention,
    NoPEIndexerKVSession,
    NoPEIndexerPrefillBackend,
    NoPEPageIndexer,
    UnitOffsetRMSNorm,
    adaptive_cmp_cap_for_budget,
    build_13_layer_nope_indexer_cores,
    build_prefill_tile_page16_mask,
    compute_nope_indexer_budget_plan,
    expected_indexer_params_per_layer,
    load_nope_indexer_checkpoint,
    save_nope_indexer_checkpoint,
)

NOPE_INDEXER_SCHEMA_VERSION = HNSAR_V3_SCHEMA_VERSION

__all__ = [
    "BackgroundSummaryBranch",
    "BranchFusionResult",
    "DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST",
    "DEFAULT_BUNDLED_NOPE_INDEXER_SAFETENSORS",
    "DecoupledNoPEPageIndexer",
    "FusionMode",
    "NOPE_INDEXER_SCHEMA_VERSION",
    "NoPEIndexerBudgetPlan",
    "NoPEIndexerConfig",
    "NoPEIndexerCore",
    "NoPEIndexerForwardResult",
    "NoPEIndexerGlobalAttention",
    "NoPEIndexerKVSession",
    "NoPEIndexerPrefillBackend",
    "NoPEPageIndexer",
    "OnlineLSEBranchFusion",
    "UnitOffsetRMSNorm",
    "adaptive_cmp_cap_for_budget",
    "build_13_layer_nope_indexer_cores",
    "build_flex_block_mask_from_2kv",
    "build_prefill_tile_page16_mask",
    "compute_nope_indexer_budget_plan",
    "count_trainable_parameters",
    "expected_indexer_params_per_layer",
    "load_nope_indexer_checkpoint",
    "save_nope_indexer_checkpoint",
]
