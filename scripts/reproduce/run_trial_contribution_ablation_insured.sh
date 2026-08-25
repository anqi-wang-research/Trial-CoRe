#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS_ROOT="$ROOT/results"
OUTPUT_DIR="$ROOT/experiments/trial_contribution_ablation_14b"
export TRIALCORE_API_BASE_URL=http://127.0.0.1:18015/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=16
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=16
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1

wait_for_metrics() {
    dataset="$1"
    while ! find "$RESULTS_ROOT/two_stage_v2_14b_$dataset" \
        -maxdepth 1 -type f -name '*module_metrics.json' -size +0c | grep -q .; do
        echo "[$(date '+%F %T')] waiting for C metrics dataset=$dataset"
        sleep 60
    done
}

run_dataset_control() {
    dataset="$1"
    attempt=1
    while [ "$attempt" -le 5 ]; do
        echo "[$(date '+%F %T')] B-control dataset=$dataset attempt=$attempt/5"
        "${PYTHON_BIN:-python}" -u experiments/trial_contribution_ablation.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --results-root "$RESULTS_ROOT" \
            --output-dir "$OUTPUT_DIR" \
            --workers 10
        status=$?
        comparison="$OUTPUT_DIR/${dataset}_A_B_C_comparison.json"
        if [ "$status" -eq 0 ] && [ -s "$comparison" ]; then
            echo "[$(date '+%F %T')] B-control dataset=$dataset complete"
            return 0
        fi
        attempt=$((attempt + 1))
        echo "[$(date '+%F %T')] B-control dataset=$dataset retry in 60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] B-control dataset=$dataset exhausted retries"
    return 1
}

for dataset in sigir trec_2021 trec_2022; do
    wait_for_metrics "$dataset"
    run_dataset_control "$dataset"
done

echo "[$(date '+%F %T')] A/B/C contribution ablation finished"
