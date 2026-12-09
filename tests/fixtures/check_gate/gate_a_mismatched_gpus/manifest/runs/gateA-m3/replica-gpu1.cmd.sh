#!/usr/bin/env bash
# Record of the exact command started by the pilot launch scripts. (SYNTHETIC FIXTURE - not produced by vLLM, Mooncake or a GPU)
# name=replica-gpu1
exec env \
  CUDA_VISIBLE_DEVICES=1 \
  VLLM_LOGGING_LEVEL=INFO \
  VLLM_USE_V2_MODEL_RUNNER=1 \
  /opt/venv/bin/vllm serve Qwen/Qwen3-8B \
    ...
