#!/usr/bin/env bash
set -euo pipefail

# Allow direct command override (e.g., `docker run --rm IMAGE python3 -c ...` or `bash`):
if [[ $# -gt 0 ]]; then
  case "$1" in
    python*|bash|sh|pytest)
      exec "$@"
      ;;
    --help|-h)
      exec vllm serve --help
      ;;
  esac
fi

MODEL_DIR="${MODEL_CONTAINER_PATH:-/models/Muse-Glimmer-1.5-30B-NVFP4}"
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[muse-sparse-vllm] ERROR: Model directory not found inside container: ${MODEL_DIR}" >&2
  echo "[muse-sparse-vllm] Mount your read-only Muse-Glimmer-1.5-30B-NVFP4 checkpoint to ${MODEL_DIR}:ro, e.g.:" >&2
  echo "  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d" >&2
  exit 1
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b-sparse}"
QUANTIZATION="${QUANTIZATION:-modelopt_mixed}"
DTYPE="${DTYPE:-bfloat16}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
if [[ -z "${LIMIT_MM_PER_PROMPT:-}" ]]; then
  LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'
fi
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"

CMD=(
  vllm serve "${MODEL_DIR}"
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --dtype "${DTYPE}"
  --block-size "${BLOCK_SIZE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
)

if [[ -n "${QUANTIZATION}" && "${QUANTIZATION}" != "none" ]]; then
  CMD+=(--quantization "${QUANTIZATION}")
fi

if [[ "${LANGUAGE_MODEL_ONLY}" == "1" || "${LANGUAGE_MODEL_ONLY}" == "true" ]]; then
  CMD+=(--language-model-only)
elif [[ -n "${LIMIT_MM_PER_PROMPT}" && "${LIMIT_MM_PER_PROMPT}" != "none" ]]; then
  CMD+=(--limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT}")
fi

if [[ "${ENFORCE_EAGER}" == "1" || "${ENFORCE_EAGER}" == "true" ]]; then
  CMD+=(--enforce-eager)
fi

if [[ -n "${VLLM_API_KEY:-}" ]]; then
  CMD+=(--api-key "${VLLM_API_KEY}")
fi

if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${VLLM_EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

if [[ $# -gt 0 ]]; then
  CMD+=("$@")
fi

LORA_DISPLAY="${MUSE_SPARSE_LORA_PATH:-${MUSE_GLOBAL_NOPE_LORA_PATH:-}}"
if [[ -z "${LORA_DISPLAY}" ]]; then
  case "${MUSE_SPARSE_MODE:-hnsar}" in
    hnsar_lora|hnsar_qk_lora|joint_lora_hnsar|phase2b|phase2b_pure_qk)
      LORA_DISPLAY="auto-bundled (weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors)"
      ;;
    *)
      LORA_DISPLAY="none"
      ;;
  esac
fi

echo "========================================================================"
echo " Muse-Glimmer-1.5-30B Sparse-Attention vLLM OpenAI Server"
echo "------------------------------------------------------------------------"
echo " Model Checkpoint       : ${MODEL_DIR} (read-only)"
echo " Served Model Name      : ${SERVED_MODEL_NAME}"
echo " Sparse Plugin Enabled  : ${MUSE_SPARSE_ENABLE:-1}"
echo " Sparse Mode            : ${MUSE_SPARSE_MODE:-hnsar}"
echo " Active Global Budget   : ${MUSE_SPARSE_BUDGET:-8192}"
if [[ "${MUSE_SPARSE_MODE:-hnsar}" == "hnsar_v3" || "${MUSE_SPARSE_MODE:-hnsar}" == "phase3" || "${MUSE_SPARSE_MODE:-hnsar}" == "phase3_nope" ]]; then
  echo " Phase-3 Coarse cmp     : ${MUSE_SPARSE_ENABLE_CMP:-auto (from weights metadata)}"
  echo " Phase-3 Summary Cache  : ${MUSE_SPARSE_SUMMARY_KV_MODE:-auto (nvfp4)}"
fi
echo " Global-NoPE LoRA Path  : ${LORA_DISPLAY}"
echo " Max Context Length     : ${MAX_MODEL_LEN}"
echo " Multimodal Vision      : $( [[ "${LANGUAGE_MODEL_ONLY}" == "1" || "${LANGUAGE_MODEL_ONLY}" == "true" ]] && echo "disabled (LANGUAGE_MODEL_ONLY=1)" || echo "enabled (Vision + Text)" )"
echo " GPU Memory Utilization : ${GPU_MEMORY_UTILIZATION}"
echo " Paged KV Block Size    : ${BLOCK_SIZE}"
echo " Listen Address         : http://${HOST}:${PORT}"
echo "========================================================================"

exec "${CMD[@]}"
