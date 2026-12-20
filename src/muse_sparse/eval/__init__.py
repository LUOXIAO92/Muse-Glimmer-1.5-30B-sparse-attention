"""Deterministic self-replay long-context evaluation & 13-layer Global NoPE profiling suite."""

from .long_context_suite import (
    DEFAULT_EVAL_BUCKETS,
    DEFAULT_SHARED_EVAL_CACHE_DIR,
    EvalCaseResult,
    EvalSuiteSummary,
    LongContextEvalSuite,
    compute_global_kv_bytes_per_decode_step,
    compute_window_softcapped_kl_metrics,
    evaluate_needle_exact_match,
    load_held_out_eval_shard,
)
from .profile_global_nope import (
    THEORETICAL_QKNORM_LOGIT_BOUND,
    benchmark_sm120_tier1_attention_kernels,
    evaluate_model_shared_prefix_fast,
    profile_and_calibrate_global_nope_layers,
    run_full_task7_profiling_and_pareto,
    select_stratified_query_positions,
)

__all__ = [
    "DEFAULT_EVAL_BUCKETS",
    "DEFAULT_SHARED_EVAL_CACHE_DIR",
    "EvalCaseResult",
    "EvalSuiteSummary",
    "LongContextEvalSuite",
    "THEORETICAL_QKNORM_LOGIT_BOUND",
    "benchmark_sm120_tier1_attention_kernels",
    "compute_global_kv_bytes_per_decode_step",
    "compute_window_softcapped_kl_metrics",
    "evaluate_model_shared_prefix_fast",
    "evaluate_needle_exact_match",
    "load_held_out_eval_shard",
    "profile_and_calibrate_global_nope_layers",
    "run_full_task7_profiling_and_pareto",
    "select_stratified_query_positions",
]
