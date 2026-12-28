ARG CUDA_BASE_IMAGE=nvidia/cuda:latest
FROM ${CUDA_BASE_IMAGE} AS builder

LABEL org.opencontainers.image.title="muse-glimmer-sparse-llama-cpp" \
      org.opencontainers.image.description="Native C++/CUDA llama.cpp NoPE-Indexer (INT4 Q4_0 + __dp4a) sparse-attention server for Muse-Glimmer-1.5-30B"

ARG CMAKE_CUDA_ARCHITECTURES="89;90;120"
ARG BUILD_JOBS=16

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/local/cuda/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/muse-sparse/llama_cpp

COPY llama_cpp/UPSTREAM_COMMIT.txt ./UPSTREAM_COMMIT.txt
COPY llama_cpp/nope_indexer_llama_cpp.patch ./nope_indexer_llama_cpp.patch
COPY llama_cpp/apply_and_build_cuda.sh ./apply_and_build_cuda.sh

RUN chmod +x ./apply_and_build_cuda.sh \
    && ./apply_and_build_cuda.sh \
        --dir /opt/llama.cpp \
        --cuda-arch "${CMAKE_CUDA_ARCHITECTURES}" \
        --jobs "${BUILD_JOBS}"

FROM ${CUDA_BASE_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/llama.cpp/bin:/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/llama.cpp/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH} \
    LLAMA_NOPE_INDEXER_TOPK=4096 \
    MODEL_GGUF_PATH=/models/muse-glimmer-1.5-30b-q4_k_m-nope-indexer.gguf \
    CTX_SIZE=131072 \
    N_GPU_LAYERS=999 \
    HOST=0.0.0.0 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/llama.cpp/build/bin /opt/llama.cpp/bin

EXPOSE 8080

ENTRYPOINT ["/opt/llama.cpp/bin/llama-server"]
CMD ["-m", "/models/muse-glimmer-1.5-30b-q4_k_m-nope-indexer.gguf", "-ngl", "999", "-c", "131072", "-fa", "on", "--host", "0.0.0.0", "--port", "8080"]
