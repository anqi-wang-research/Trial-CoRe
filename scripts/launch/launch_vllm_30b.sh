#!/bin/bash

# Launch a vLLM OpenAI-compatible API server for a 30B model.

# Adjust GPU selection and tensor parallelism for the target host.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" # Use four GPUs by default.

# Use the stable V0 engine.
export VLLM_USE_V1=0

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Qwen3-30B model directory}"

SERVED_MODEL_NAME="Qwen3-30B-A3B-Instruct-2507" # Adjust to match your model.

TENSOR_PARALLEL_SIZE=4 # Adjust to match the selected GPU count.

API_PORT=8001 # Port 8001 avoids the common default port 8000.

GPU_MEM_UTILIZATION=0.8

MAX_MODEL_LENGTH=8192 # Keep consistent with the 14B script unless required otherwise.

echo "Starting vLLM server with model: $MODEL_PATH"
echo "Using GPUs: $CUDA_VISIBLE_DEVICES"
echo "Served model name: $SERVED_MODEL_NAME"
echo "API Port: $API_PORT"

python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --port "$API_PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTILIZATION" \
    --max-model-len "$MAX_MODEL_LENGTH" \
    --enforce-eager
