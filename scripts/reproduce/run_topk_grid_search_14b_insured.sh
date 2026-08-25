#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT="$ROOT/experiments/topk_grid_search_14b"
RESULTS="$ROOT/results"
export TRIALCORE_API_BASE_URL=http://127.0.0.1:18017/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=32
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=24
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1

wait_for_source() {
    dataset="$1"
    while ! find "$RESULTS/two_stage_v2_14b_$dataset" \
        -maxdepth 1 -type f -name 'patient_level_workflow_full*.json' -size +0c | grep -q .; do
        echo "[$(date '+%F %T')] waiting for source dataset=$dataset"
        sleep 60
    done
}

run_grid() {
    dataset="$1"
    shift
    attempt=1
    while [ "$attempt" -le 5 ]; do
        echo "[$(date '+%F %T')] top-k search dataset=$dataset attempt=$attempt/5"
        "${PYTHON_BIN:-python}" -u experiments/topk_grid_search.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --results-root "$RESULTS" \
            --output-dir "$OUTPUT" \
            --workers 32 "$@"
        status=$?
        if [ "$status" -eq 0 ] && [ -s "$OUTPUT/${dataset}_summary.json" ]; then
            echo "[$(date '+%F %T')] top-k search dataset=$dataset complete"
            return 0
        fi
        attempt=$((attempt + 1))
        echo "[$(date '+%F %T')] top-k search dataset=$dataset retry in 60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] top-k search dataset=$dataset exhausted retries"
    return 1
}

if pgrep -f "experiments/topk_grid_search.py --dataset sigir" >/dev/null; then
    echo "[$(date '+%F %T')] existing SIGIR grid detected; waiting for its summary"
    while [ ! -s "$OUTPUT/sigir_summary.json" ]; do
        sleep 30
    done
else
    wait_for_source sigir
    run_grid sigir
fi

echo "[$(date '+%F %T')] waiting for independent TREC 2021 validation summary"
while [ ! -s "$OUTPUT/trec_2021_summary.json" ]; do
    sleep 30
done

wait_for_source trec_2022
run_grid trec_2022 \
    --selection-summaries \
    "$OUTPUT/sigir_summary.json" \
    "$OUTPUT/trec_2021_summary.json"

echo "[$(date '+%F %T')] SIGIR + TREC 2021 selection -> locked TREC 2022 finished"
