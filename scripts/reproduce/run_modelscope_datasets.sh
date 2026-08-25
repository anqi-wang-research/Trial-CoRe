#!/bin/bash

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT" || exit 1

# ModelScope API credentials.
: "${MODELSCOPE_API_KEY:?Set MODELSCOPE_API_KEY in your environment}"

# Optional DashScope alternative:
# export DASHSCOPE_API_KEY="your_dashscope_api_key"

# Stage-specific model identifiers.
KEYWORD_MODEL="deepseek-ai/DeepSeek-V4-Flash"
AGGREGATION_MODEL="deepseek-ai/DeepSeek-V4-Flash"

MATCHING_MODEL="deepseek-ai/DeepSeek-V4-Flash"

# Example DashScope model identifiers:
# KEYWORD_MODEL="qwen-plus"
# AGGREGATION_MODEL="qwen-plus"
# MATCHING_MODEL="qwen-max"

# Workflow settings.
MODE="planner"                 # baseline or planner
MATCHING_BACKEND="criterion"  # trial or criterion
TOP_N=10                       # Candidate trials retained per patient.

OUTPUT_DIR="results/modelscope_results"
mkdir -p "$OUTPUT_DIR"

echo "Starting Trial CoRe workflow using ModelScope API..."
echo "Keyword Model: $KEYWORD_MODEL"
echo "Matching Model: $MATCHING_MODEL"
echo "Aggregation Model: $AGGREGATION_MODEL"
echo "Output Directory: $OUTPUT_DIR"
echo "--------------------------------------------------"

# Run all benchmark datasets.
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
        --output-dir "$OUTPUT_DIR" \
        --trajectory-log "$OUTPUT_DIR/trajectories_$DATASET.jsonl"
        
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Finished dataset: $DATASET"
    echo "--------------------------------------------------"
done

echo "All datasets processed successfully."
