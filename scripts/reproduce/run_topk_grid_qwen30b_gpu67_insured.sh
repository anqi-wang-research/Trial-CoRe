#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT="$ROOT/experiments/topk_grid_search_qwen30b"
RESULTS="$ROOT/results"
QWEN14_OUTPUT="$ROOT/experiments/topk_grid_search_14b"
MODEL=Qwen3-30B-A3B-Instruct-2507
export TRIALCORE_API_BASE_URL=http://127.0.0.1:18030/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=48
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=32
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=6

cd "$ROOT" || exit 1

run_grid() {
    dataset="$1"
    shift
    attempt=1
    while [ "$attempt" -le 5 ]; do
        echo "[$(date '+%F %T')] Qwen3-30B grid dataset=$dataset attempt=$attempt/5"
        "${PYTHON_BIN:-python}" -u experiments/topk_grid_search_qwen30b.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --results-root "$RESULTS" \
            --output-dir "$OUTPUT" \
            --workers 48 \
            --model "$MODEL" \
            --trial-tops 25 50 100 \
            --criterion-tops 5 10 \
            --regenerate-retrieval \
            "$@"
        status=$?
        if [ "$status" -eq 0 ] && [ -s "$OUTPUT/${dataset}_summary.json" ]; then
            echo "[$(date '+%F %T')] Qwen3-30B grid dataset=$dataset complete"
            return 0
        fi
        attempt=$((attempt + 1))
        echo "[$(date '+%F %T')] Qwen3-30B grid dataset=$dataset retry in 60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] Qwen3-30B grid dataset=$dataset exhausted retries"
    return 1
}

run_grid sigir
run_grid trec_2021

while [ ! -s "$QWEN14_OUTPUT/trec_2022_summary.json" ]; do
    echo "[$(date '+%F %T')] waiting for complete TREC 2022 retrieval source"
    sleep 60
done

run_grid trec_2022 \
    --selection-summaries \
    "$OUTPUT/sigir_summary.json" \
    "$OUTPUT/trec_2021_summary.json"

echo "[$(date '+%F %T')] Qwen3-30B tuned grid and locked TREC 2022 finished"
