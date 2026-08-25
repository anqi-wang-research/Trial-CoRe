#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUTPUT="$ROOT/experiments/topk_grid_search_14b"
RESULTS="$ROOT/results"
LOCK="$OUTPUT/trec_2021_parallel.lock"
export TRIALCORE_API_BASE_URL=http://127.0.0.1:18014/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=32
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=24
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1
mkdir -p "$OUTPUT"
printf '%s\n' "$$" > "$LOCK"

attempt=1
while [ "$attempt" -le 5 ]; do
    echo "[$(date '+%F %T')] GPU3 TREC 2021 grid attempt=$attempt/5"
    "${PYTHON_BIN:-python}" -u experiments/topk_grid_search.py \
        --dataset trec_2021 \
        --repo-root "$ROOT" \
        --results-root "$RESULTS" \
        --output-dir "$OUTPUT" \
        --workers 32
    status=$?
    if [ "$status" -eq 0 ] && [ -s "$OUTPUT/trec_2021_summary.json" ]; then
        rm -f "$LOCK"
        echo "[$(date '+%F %T')] GPU3 TREC 2021 grid complete"
        exit 0
    fi
    attempt=$((attempt + 1))
    echo "[$(date '+%F %T')] GPU3 TREC 2021 retry in 60s"
    sleep 60
done

echo "[$(date '+%F %T')] GPU3 TREC 2021 exhausted retries; lock retained for diagnosis"
exit 1
