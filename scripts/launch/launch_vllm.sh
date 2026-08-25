#!/bin/bash

# 1. Use the four designated GPUs.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

# 2. Force the stable engine implementation.
export VLLM_USE_V1=0
export VLLM_VERSION=v0

# Model path.
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Qwen3-30B model directory}"

echo "Starting vLLM server (30B) on Port 8001 using TP=4 (GPUs 4,5,6,7)"

# 3. Launch with TP=4 on port 8001 and 0.8 GPU memory utilization.
python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "Qwen3-30B-Instruct" \
    --tensor-parallel-size 4 \
    --port 8001 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 8192 \
    --enforce-eager
