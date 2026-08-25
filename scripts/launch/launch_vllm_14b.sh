#!/bin/bash

# Select the visible GPU.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

# Force the stable V0 engine.
export VLLM_USE_V1=0

# Model path.
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Qwen2.5-14B model directory}"

echo "Starting vLLM server with model: $MODEL_PATH on GPU 3"

python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "Qwen2.5-14B-Instruct" \
    --tensor-parallel-size 1 \
    --port 8000 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192
