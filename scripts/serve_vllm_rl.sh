#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
args=(
    --host "${HOST:-127.0.0.1}"
    --port "${PORT:-8000}"
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-2}"
    --dtype bfloat16
    --max-model-len "${MAX_MODEL_LEN:-40960}"
    --enable-prefix-caching
    --enable-lora
    --max-lora-rank "${MAX_LORA_RANK:-32}"
    --generation-config vllm
)
if [[ -n "${VLLM_API_KEY:-}" ]]; then
    args+=(--api-key "$VLLM_API_KEY")
fi
exec vllm serve "${MODEL:-Qwen/Qwen3-8B}" "${args[@]}" "$@"
