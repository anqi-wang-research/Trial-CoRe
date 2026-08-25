#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT_DIR="$ROOT/experiments/fixed_retrieval_paired_14b"

export TRIALCORE_API_BASE_URL=http://127.0.0.1:18015/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=16
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=16
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1

attempt=1
max_attempts=5
while [ "$attempt" -le "$max_attempts" ]; do
    echo "[$(date '+%F %T')] FIXED_CACHE attempt=$attempt/$max_attempts start"
    "${PYTHON_BIN:-python}" -u experiments/fixed_retrieval_paired_baselines.py \
        --datasets sigir trec_2021 trec_2022 \
        --results-root "$ROOT/results" \
        --output-dir "$OUTPUT_DIR" \
        --model Qwen2.5-14B-Instruct \
        --workers 16 \
        --bootstrap-samples 20000 \
        --max-passes 5
    status=$?

    if [ "$status" -eq 0 ] && [ -s "$OUTPUT_DIR/summary.json" ]; then
        echo "[$(date '+%F %T')] FIXED_CACHE all datasets complete"
        exit 0
    fi

    echo "[$(date '+%F %T')] FIXED_CACHE exit=$status checkpoint retained; retrying in 60s"
    attempt=$((attempt + 1))
    sleep 60
done

echo "[$(date '+%F %T')] FIXED_CACHE exhausted retries=$max_attempts"
exit 1
