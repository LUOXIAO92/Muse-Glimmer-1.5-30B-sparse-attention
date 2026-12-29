FROM vllm/vllm-openai:latest

LABEL org.opencontainers.image.title="muse-glimmer-sparse-vllm" \
      org.opencontainers.image.description="One-click vLLM OpenAI-compatible NoPE-Indexer sparse-attention server for Muse-Glimmer-1.5-30B-NVFP4"

WORKDIR /opt/muse-sparse

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY weights ./weights
COPY docker ./docker
COPY scripts ./scripts

RUN pip install --no-cache-dir --no-deps --no-build-isolation . \
    && chmod +x /opt/muse-sparse/docker/entrypoint.sh /opt/muse-sparse/scripts/run_vllm_docker.sh

# NoPE-Indexer serving controls (13 Global NoPE layers: 3, 7, 11, ..., 51; 100% frozen backbone):
# - MUSE_SPARSE_MODE               : nope_indexer (default — auto-resolves BF16/FP8 weights from LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)
# - MUSE_SPARSE_BUDGET             : 4096 (default) | 1024 (extreme) | 2048 | 8192 | 16384 | top_2pct | top_1pct
# - MUSE_SPARSE_BACKGROUND_SUMMARY : 0 (default — OFF; 100% budget to exact 16-token pages) | 1 ([Experimental] ON)
# - MUSE_SPARSE_BG_VERSION         : v2 (default — additive +r_bg entropy-gated summary when BG ON) | v1 (legacy)
# - MUSE_SPARSE_BG_BUDGET_RATIO    : 0.125 (default — +12.5% additive background slots when BG ON)
# - MUSE_SPARSE_INDEX_CACHE        : int4 (default — 4-bit INT4 Q4_0, 72 B/vec) | fp4 | fp8 | bf16
ENV MUSE_SPARSE_HOME=/opt/muse-sparse \
    MUSE_SPARSE_ENABLE=1 \
    MUSE_SPARSE_MODE=nope_indexer \
    MUSE_SPARSE_BUDGET=4096 \
    MUSE_SPARSE_BACKGROUND_SUMMARY=0 \
    MUSE_SPARSE_BG_VERSION=v2 \
    MUSE_SPARSE_BG_BUDGET_RATIO=0.125 \
    MUSE_SPARSE_INDEX_CACHE=int4 \
    MUSE_SPARSE_Q_TILE_SIZE=16 \
    MUSE_SPARSE_INDEXER_WEIGHTS_PATH= \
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
