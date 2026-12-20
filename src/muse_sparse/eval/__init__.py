"""Deterministic self-replay long-context evaluation, Global NoPE profiling, & final Pareto suite."""

from __future__ import annotations

import importlib
from typing import Any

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

_PARETO_SUITE_EXPORTS: frozenset[str] = frozenset(
    {
        "assemble_final_pareto_table",
        "benchmark_13layer_cudagraph_and_1m_scaling",
        "benchmark_52layer_e2e_scaling_32k_to_256k",
        "build_cudagraph_hnsar_1layer_runner",
        "build_cudagraph_tier1_1layer_runner",
        "check_pareto_monotonicity",
        "evaluate_installed_model_on_panel",
        "run_direct_bf16_vs_nvfp4_decode_step_probe",
        "run_full_task10_pareto_suite",
        "snapshot_readonly_checkpoint",
        "verify_readonly_checkpoints",
    }
)


def __getattr__(name: str) -> Any:
    if name in _PARETO_SUITE_EXPORTS:
        mod = importlib.import_module(".benchmark_pareto_suite", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_EVAL_BUCKETS",
    "DEFAULT_SHARED_EVAL_CACHE_DIR",
    "EvalCaseResult",
    "EvalSuiteSummary",
    "LongContextEvalSuite",
    "THEORETICAL_QKNORM_LOGIT_BOUND",
    "assemble_final_pareto_table",
    "benchmark_13layer_cudagraph_and_1m_scaling",
    "benchmark_52layer_e2e_scaling_32k_to_256k",
    "benchmark_sm120_tier1_attention_kernels",
    "build_cudagraph_hnsar_1layer_runner",
    "build_cudagraph_tier1_1layer_runner",
    "check_pareto_monotonicity",
    "compute_global_kv_bytes_per_decode_step",
    "compute_window_softcapped_kl_metrics",
    "evaluate_installed_model_on_panel",
    "evaluate_model_shared_prefix_fast",
    "evaluate_needle_exact_match",
    "load_held_out_eval_shard",
    "profile_and_calibrate_global_nope_layers",
    "run_direct_bf16_vs_nvfp4_decode_step_probe",
    "run_full_task7_profiling_and_pareto",
    "run_full_task10_pareto_suite",
    "select_stratified_query_positions",
    "snapshot_readonly_checkpoint",
    "verify_readonly_checkpoints",
]
