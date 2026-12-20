"""100% self-replay long-context trajectory generator and dataset loader for Muse-Glimmer-1.5-30B."""

from .generate_trajectories import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SHARED_REPLAY_CACHE_DIR,
    FAMILY_SPECS,
    TRAIN_BUCKET_TOKENS,
    SelfReplayShardDataset,
    compute_file_sha256,
    generate_self_replay_corpus,
    load_replay_manifest,
    load_replay_shard,
)
from .train_stage12_hnsar import (
    DEFAULT_BUNDLED_HNSAR_MANIFEST,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    load_hnsar_router_checkpoint,
    run_stage1_block_kl_warmup,
    run_stage2_residual_alignment_and_ablation,
    run_stage12_pipeline,
    save_hnsar_router_checkpoint,
    stage2_residual_alignment_loss,
)
from .train_stage3_e2e_gkd import (
    evaluate_hnsar_on_t7_panel,
    forward_52layer_student_checkpointed,
    generate_on_policy_student_rollout,
    run_full_task9_pipeline,
    run_stage3_e2e_gkd_training,
    verify_stage3_vram_1step,
)

__all__ = [
    "DEFAULT_BUNDLED_HNSAR_MANIFEST",
    "DEFAULT_BUNDLED_HNSAR_SAFETENSORS",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_PERSISTENT_CHECKPOINT_DIR",
    "DEFAULT_SHARED_REPLAY_CACHE_DIR",
    "FAMILY_SPECS",
    "TRAIN_BUCKET_TOKENS",
    "SelfReplayShardDataset",
    "compute_file_sha256",
    "evaluate_hnsar_on_t7_panel",
    "forward_52layer_student_checkpointed",
    "generate_on_policy_student_rollout",
    "generate_self_replay_corpus",
    "load_hnsar_router_checkpoint",
    "load_replay_manifest",
    "load_replay_shard",
    "run_full_task9_pipeline",
    "run_stage12_pipeline",
    "run_stage1_block_kl_warmup",
    "run_stage2_residual_alignment_and_ablation",
    "run_stage3_e2e_gkd_training",
    "save_hnsar_router_checkpoint",
    "stage2_residual_alignment_loss",
    "verify_stage3_vram_1step",
]
