"""Self-replay trajectory generation, dataset loading, and ``NoPE-Indexer`` alignment training."""

from .dataset import (
    SelfReplayDataset,
    SelfReplaySample,
)
from .generate_trajectories import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SHARED_REPLAY_CACHE_DIR,
    FAMILY_SPECS,
    TRAIN_BUCKET_TOKENS,
    SelfReplayEngine,
    SelfReplayShardDataset,
    compute_file_sha256,
    generate_self_replay_corpus,
    load_replay_manifest,
    load_replay_shard,
)
from .train_nope_indexer import (
    DEFAULT_PHASE3_EXPORT_DIR as DEFAULT_NOPE_INDEXER_EXPORT_DIR,
    DEFAULT_PHASE3_STAGE2_BUDGETS as DEFAULT_BACKGROUND_SUMMARY_BUDGETS,
    Phase3NoPEIndexerTrainer as NoPEIndexerTrainer,
    Phase3TrainConfig as NoPEIndexerTrainConfig,
    compute_dense_teacher_sub4_and_page16_targets,
    compute_phase3_indexer_kl_loss as compute_nope_indexer_kl_loss,
    evaluate_phase3_ablation as evaluate_nope_indexer_ablation,
    run_phase3_stage1_parallel_step as run_nope_indexer_stage1_step,
    run_phase3_stage2_cmp_step as run_background_summary_stage2_step,
    select_training_query_indices,
)

__all__ = [
    "DEFAULT_BACKGROUND_SUMMARY_BUDGETS",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_NOPE_INDEXER_EXPORT_DIR",
    "DEFAULT_SHARED_REPLAY_CACHE_DIR",
    "FAMILY_SPECS",
    "NoPEIndexerTrainConfig",
    "NoPEIndexerTrainer",
    "SelfReplayDataset",
    "SelfReplayEngine",
    "SelfReplaySample",
    "SelfReplayShardDataset",
    "TRAIN_BUCKET_TOKENS",
    "compute_dense_teacher_sub4_and_page16_targets",
    "compute_file_sha256",
    "compute_nope_indexer_kl_loss",
    "evaluate_nope_indexer_ablation",
    "generate_self_replay_corpus",
    "load_replay_manifest",
    "load_replay_shard",
    "run_background_summary_stage2_step",
    "run_nope_indexer_stage1_step",
    "select_training_query_indices",
]
