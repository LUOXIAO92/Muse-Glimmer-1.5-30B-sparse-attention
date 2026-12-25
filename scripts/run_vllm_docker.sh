#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

ACTION="${1:-up}"
IMAGE_NAME="${IMAGE_NAME:-muse-glimmer-sparse-vllm:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-sparse-vllm}"
PORT="${PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-${MUSE_NVFP4_MODEL_PATH:-/models/Muse-Glimmer-1.5-30B-NVFP4}}"

export IMAGE_NAME CONTAINER_NAME PORT MODEL_PATH

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 ./scripts/run_vllm_docker.sh [up|build|down|logs|status|verify]

Environment overrides:
  MODEL_PATH              Host path to read-only Muse-Glimmer-1.5-30B-NVFP4 directory
  PORT                    Host/container HTTP port (default: 8000)
  MUSE_SPARSE_ENABLE      1 (sparse Global NoPE active) | 0 (dense vLLM baseline)
  MUSE_SPARSE_MODE        hnsar (default, 6.29M-param sparse router + coarse-summary merge)
                        | hnsar_lora (one-click Phase-2B Pure QK-Only LoRA r=32 + H-NSAR routers, 13.64M params; best extreme-compression & 128k accuracy)
                        | quest_calibrated (router-free head-calibrated Quest + XAttention, 832 static head weights)
                        | quest_free (training-free Quest + XAttention baseline, 0 parameters)
  MUSE_SPARSE_BUDGET      8192 (default) | 16384 | 4096 | 2048 | 1024 | top_2pct | top_1pct
  MUSE_SPARSE_LORA_PATH   Optional path override for Global-NoPE LoRA safetensors (auto-bundled when MUSE_SPARSE_MODE=hnsar_lora)
  LANGUAGE_MODEL_ONLY     0 (default, full Vision + Text multimodal) | 1 (text-only)
  MAX_MODEL_LEN           Maximum context length (default: 65536)
  GPU_MEMORY_UTILIZATION  vLLM GPU memory fraction (default: 0.88)
EOF
}

case "${ACTION}" in
  build)
    docker build -t "${IMAGE_NAME}" .
    ;;
  up)
    if [[ ! -d "${MODEL_PATH}" ]]; then
      echo "[run_vllm_docker.sh] ERROR: MODEL_PATH does not exist: ${MODEL_PATH}" >&2
      usage >&2
      exit 1
    fi
    if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
      echo "[run_vllm_docker.sh] Building ${IMAGE_NAME} ..."
      docker build -t "${IMAGE_NAME}" .
    fi
    docker compose up -d
    echo "[run_vllm_docker.sh] Started ${CONTAINER_NAME} on http://localhost:${PORT}"
    echo "[run_vllm_docker.sh] Follow startup logs: docker logs -f ${CONTAINER_NAME}"
    echo "[run_vllm_docker.sh] Verify endpoints   : python3 scripts/verify_openai_api.py --base-url http://localhost:${PORT} --needle-test --multimodal-test"
    ;;
  down|stop)
    docker compose down --remove-orphans || docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    ;;
  logs)
    docker logs -f "${CONTAINER_NAME}"
    ;;
  status)
    docker ps -a --filter "name=${CONTAINER_NAME}"
    ;;
  verify)
    if [[ "${LANGUAGE_MODEL_ONLY:-0}" == "1" || "${LANGUAGE_MODEL_ONLY:-0}" == "true" ]]; then
      python3 "${REPO_ROOT}/scripts/verify_openai_api.py" --base-url "http://localhost:${PORT}" --needle-test
    else
      python3 "${REPO_ROOT}/scripts/verify_openai_api.py" --base-url "http://localhost:${PORT}" --needle-test --multimodal-test
    fi
    ;;
  help|--help|-h)
    usage
    ;;
  *)
    echo "[run_vllm_docker.sh] Unknown action: ${ACTION}" >&2
    usage >&2
    exit 1
    ;;
esac
