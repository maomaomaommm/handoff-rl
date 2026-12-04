#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
args=(
    --host "${HOST:-127.0.0.1}"
    --port "${PORT:-8000}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-8}"
    --dtype bfloat16
    --max-model-len "${MAX_MODEL_LEN:-32768}"
    --enable-prefix-caching
    --generation-config vllm
)
if [[ -n "${VLLM_API_KEY:-}" ]]; then
    args+=(--api-key "$VLLM_API_KEY")
fi
exec vllm serve "${MODEL:-Qwen/Qwen3-8B}" "${args[@]}" "$@"
