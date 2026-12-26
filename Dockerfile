FROM vllm/vllm-openai:nightly

LABEL org.opencontainers.image.title="muse-glimmer-sparse-vllm" \
      org.opencontainers.image.description="One-click vLLM OpenAI-compatible sparse-attention server (H-NSAR, Quest-Calibrated, & Quest-Free) for Muse-Glimmer-1.5-30B-NVFP4"

WORKDIR /opt/muse-sparse

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY weights ./weights
COPY configs/calibrated_qhead_weights.json ./configs/calibrated_qhead_weights.json
COPY docker ./docker
COPY scripts ./scripts

RUN pip install --no-cache-dir --no-deps --no-build-isolation . \
    && chmod +x /opt/muse-sparse/docker/entrypoint.sh /opt/muse-sparse/scripts/run_vllm_docker.sh

# MUSE_SPARSE_MODE options:
# - hnsar (default — self-replay-aligned 6.29M-param sparse router + coarse-summary merge;
#          auto-loads /opt/muse-sparse/weights/hnsar_stage3_routers_bf16.safetensors)
# - hnsar_v3 (Phase-3 Decoupled Pure-NoPE 4x4 -> P=16 Page Indexer + optional adaptive cmp;
#             auto-loads /opt/muse-sparse/weights/hnsar_v3_nope_indexer_fp8.safetensors, 100% frozen backbone)
# - hnsar_lora (one-click Phase-2B Pure QK-Only LoRA r=32 + H-NSAR routers, 13.64M params total;
#               auto-loads weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors
#               and weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors)
# - quest_calibrated (router-free head-calibrated Quest + XAttention, 832 static head weights)
# - quest_free (training-free Quest + XAttention baseline, 0 parameters)
ENV MUSE_SPARSE_HOME=/opt/muse-sparse \
    MUSE_SPARSE_ENABLE=1 \
    MUSE_SPARSE_MODE=hnsar \
    MUSE_SPARSE_BUDGET=8192 \
    MUSE_SPARSE_ENABLE_CMP= \
    MUSE_SPARSE_SUMMARY_KV_MODE= \
    MUSE_SPARSE_Q_TILE_SIZE= \
    MUSE_SPARSE_WEIGHTS_PATH= \
    MUSE_SPARSE_V3_WEIGHTS_PATH= \
    MUSE_SPARSE_LORA_PATH= \
    MUSE_SPARSE_CALIBRATED_PATH=/opt/muse-sparse/configs/calibrated_qhead_weights.json \
    MODEL_CONTAINER_PATH=/models/Muse-Glimmer-1.5-30B-NVFP4 \
    SERVED_MODEL_NAME=muse-glimmer-1.5-30b-sparse \
    QUANTIZATION=modelopt_mixed \
    DTYPE=bfloat16 \
    BLOCK_SIZE=16 \
    MAX_MODEL_LEN=65536 \
    MAX_NUM_SEQS=16 \
    GPU_MEMORY_UTILIZATION=0.88 \
    LANGUAGE_MODEL_ONLY=0 \
    LIMIT_MM_PER_PROMPT='{"image":8,"video":0}' \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

ENTRYPOINT ["/opt/muse-sparse/docker/entrypoint.sh"]
