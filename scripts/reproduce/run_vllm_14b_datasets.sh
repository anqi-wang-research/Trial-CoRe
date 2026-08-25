#!/bin/bash

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT" || exit 1

# Local vLLM endpoint for Qwen2.5-14B.
export VLLM_API_BASE="http://localhost:8000/v1"
export VLLM_API_KEY="local-vllm"

# Stage-specific model identifiers.
KEYWORD_MODEL="Qwen2.5-14B-Instruct"
AGGREGATION_MODEL="Qwen2.5-14B-Instruct"
MATCHING_MODEL="Qwen2.5-14B-Instruct"

# Workflow settings.
MODE="planner"
MATCHING_BACKEND="criterion"
TOP_N="${TOP_N:-25}"

OUTPUT_DIR="results/vllm_results_14b"
mkdir -p "$OUTPUT_DIR"

echo "Starting Trial CoRe workflow using Local vLLM API (14B)..."
echo "Model: $KEYWORD_MODEL"
echo "Output Directory: $OUTPUT_DIR"
echo "Shortlist Size (TOP_N): $TOP_N"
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
