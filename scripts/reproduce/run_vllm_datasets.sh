#!/bin/bash
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT" || exit 1

# Wait until the local vLLM endpoint is ready.
echo "Waiting for vLLM server to be ready..."
until curl -s http://localhost:8001/v1/models > /dev/null; do
  sleep 5
  echo "Still waiting..."
done
echo "vLLM server is ready!"
# GPU reserved for the MedCPT retriever.
export CUDA_VISIBLE_DEVICES=1

# Local 30B vLLM endpoint.
export VLLM_API_BASE="http://localhost:8001/v1"
export VLLM_API_KEY="local-vllm"

# These identifiers must match --served-model-name in launch_vllm.sh.
KEYWORD_MODEL="Qwen3-30B-Instruct"
AGGREGATION_MODEL="Qwen3-30B-Instruct"
MATCHING_MODEL="Qwen3-30B-Instruct"

# Workflow settings.
MODE="planner"
MATCHING_BACKEND="criterion"
TOP_N="${TOP_N:-25}"

OUTPUT_DIR="${OUTPUT_DIR:-results/vllm_results_30b}"
mkdir -p "$OUTPUT_DIR"

echo "Starting Trial CoRe workflow using Local vLLM API..."
echo "Model: $KEYWORD_MODEL"
echo "Output Directory: $OUTPUT_DIR"
echo "--------------------------------------------------"

for DATASET in "sigir" "trec_2021" "trec_2022"
do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running dataset: $DATASET"
    
    "${PYTHON_BIN:-python}" -m trialcore.run_dataset \
        "$DATASET" \
        "$KEYWORD_MODEL" \
        "$MATCHING_MODEL" \
        "$AGGREGATION_MODEL" \
        --mode "$MODE" \
        --matching-backend "$MATCHING_BACKEND" \
        --top-n "$TOP_N" \
        --compact-output \
        --force-rerun \
        --output-dir "$OUTPUT_DIR" \
        --trajectory-log "$OUTPUT_DIR/trajectories_$DATASET.jsonl"
        
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Finished dataset: $DATASET"
    echo "--------------------------------------------------"
done

echo "All datasets processed successfully."
