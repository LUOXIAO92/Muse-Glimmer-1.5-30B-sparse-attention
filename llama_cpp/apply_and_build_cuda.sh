#!/usr/bin/env bash
# Clone/verify upstream ggml-org/llama.cpp at UPSTREAM_COMMIT.txt, apply the
# native C++/CUDA NoPE-Indexer (INT4 Q4_0 + __dp4a) patch, and compile CUDA targets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMMIT_FILE="${SCRIPT_DIR}/UPSTREAM_COMMIT.txt"
PATCH_FILE="${SCRIPT_DIR}/nope_indexer_llama_cpp.patch"
UPSTREAM_REPO_URL="${LLAMA_CPP_REPO_URL:-https://github.com/ggml-org/llama.cpp.git}"

if [[ ! -f "${COMMIT_FILE}" ]]; then
    echo "ERROR: Missing ${COMMIT_FILE}" >&2
    exit 1
fi
UPSTREAM_COMMIT="$(tr -d '[:space:]' < "${COMMIT_FILE}")"
if [[ ! "${UPSTREAM_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: Invalid 40-char git SHA in ${COMMIT_FILE}: '${UPSTREAM_COMMIT}'" >&2
    exit 1
fi

if [[ ! -s "${PATCH_FILE}" ]]; then
    echo "ERROR: Missing or empty patch file ${PATCH_FILE}" >&2
    exit 1
fi

find_default_llama_cpp_dir() {
    if [[ -n "${LLAMA_CPP_DIR:-}" ]]; then
        printf '%s\n' "${LLAMA_CPP_DIR}"
        return 0
    fi
    if [[ -n "${MUSE_SPARSE_CACHE_DIR:-}" ]]; then
        printf '%s\n' "${MUSE_SPARSE_CACHE_DIR}/llama_cpp_nope_indexer"
        return 0
    fi
    local probe="${REPO_ROOT}"
    for _ in 1 2 3 4 5; do
        if [[ -d "${probe}/shared_cache/llama_cpp_nope_indexer/.git" ]]; then
            printf '%s\n' "${probe}/shared_cache/llama_cpp_nope_indexer"
            return 0
        fi
        local parent
        parent="$(dirname "${probe}")"
        if [[ "${parent}" == "${probe}" ]]; then
            break
        fi
        probe="${parent}"
    done
    printf '%s\n' "${REPO_ROOT}/shared_cache/llama_cpp_nope_indexer"
}

CHECK_ONLY=0
TARGET_DIR="$(find_default_llama_cpp_dir)"
CUDA_ARCH="${CMAKE_CUDA_ARCHITECTURES:-native}"
JOBS="${BUILD_JOBS:-16}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --dir)
            TARGET_DIR="$2"
            shift 2
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        -j|--jobs)
            JOBS="$2"
            shift 2
            ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --check             Verify that nope_indexer_llama_cpp.patch applies cleanly
                      to the exact upstream commit in UPSTREAM_COMMIT.txt.
  --dir <PATH>        External directory for the upstream llama.cpp checkout
                      (default: \$LLAMA_CPP_DIR or shared_cache/llama_cpp_nope_indexer).
  --cuda-arch <ARCH>  CMAKE_CUDA_ARCHITECTURES value (default: native; e.g. 120, 90, 89).
  -j, --jobs <N>      Parallel build jobs (default: 16).
EOF
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

ensure_upstream_commit_present() {
    local repo_dir="$1"
    if [[ ! -d "${repo_dir}/.git" ]]; then
        mkdir -p "$(dirname "${repo_dir}")"
        git init -q "${repo_dir}"
        git -C "${repo_dir}" remote add origin "${UPSTREAM_REPO_URL}"
    fi
    if ! git -C "${repo_dir}" cat-file -e "${UPSTREAM_COMMIT}^{commit}" 2>/dev/null; then
        echo "[llama_cpp] Fetching upstream commit ${UPSTREAM_COMMIT} from ${UPSTREAM_REPO_URL} ..."
        git -C "${repo_dir}" fetch --depth 1 origin "${UPSTREAM_COMMIT}"
    fi
}

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    ensure_upstream_commit_present "${TARGET_DIR}"
    TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/llama_cpp_patch_check.XXXXXX")"
    cleanup_check() {
        git -C "${TARGET_DIR}" worktree remove --force "${TMP_WT}" >/dev/null 2>&1 || rm -rf "${TMP_WT}"
    }
    trap cleanup_check EXIT

    git -C "${TARGET_DIR}" worktree add --quiet --detach "${TMP_WT}" "${UPSTREAM_COMMIT}"
    ACTUAL_HEAD="$(git -C "${TMP_WT}" rev-parse HEAD)"
    if [[ "${ACTUAL_HEAD}" != "${UPSTREAM_COMMIT}" ]]; then
        echo "ERROR: Detached HEAD ${ACTUAL_HEAD} != expected ${UPSTREAM_COMMIT}" >&2
        exit 1
    fi

    git -C "${TMP_WT}" apply --check "${PATCH_FILE}"
    git -C "${TMP_WT}" apply "${PATCH_FILE}"
    git -C "${TMP_WT}" apply --reverse --check "${PATCH_FILE}"
    echo "[OK] Patch ${PATCH_FILE} applies and reverses cleanly on upstream llama.cpp @ ${UPSTREAM_COMMIT}"
    exit 0
fi

if [[ -d "/usr/local/cuda/bin" ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi

ensure_upstream_commit_present "${TARGET_DIR}"

CURRENT_HEAD="$(git -C "${TARGET_DIR}" rev-parse HEAD 2>/dev/null || true)"
if [[ "${CURRENT_HEAD}" != "${UPSTREAM_COMMIT}" ]]; then
    git -C "${TARGET_DIR}" checkout --force "${UPSTREAM_COMMIT}"
fi

if git -C "${TARGET_DIR}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "[llama_cpp] NoPE-Indexer patch already applied on ${TARGET_DIR}"
else
    echo "[llama_cpp] Applying NoPE-Indexer patch to ${TARGET_DIR} @ ${UPSTREAM_COMMIT} ..."
    git -C "${TARGET_DIR}" apply "${PATCH_FILE}"
fi

echo "[llama_cpp] Configuring CMake CUDA build (CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}) ..."
cmake -S "${TARGET_DIR}" -B "${TARGET_DIR}/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_BUILD_TYPE=Release

echo "[llama_cpp] Building llama-cli, llama-server, llama-quantize, llama-bench (-j ${JOBS}) ..."
cmake --build "${TARGET_DIR}/build" \
    --config Release \
    -j "${JOBS}" \
    --target llama-cli llama-server llama-quantize llama-bench

echo "[OK] Built native CUDA NoPE-Indexer llama.cpp binaries under ${TARGET_DIR}/build/bin"
