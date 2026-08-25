#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export TRIALCORE_API_BASE_URL=http://127.0.0.1:18014/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=32
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=16
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT" || exit 1

run_corpus() {
    corpus="$1"
    output_dir="$ROOT/results/two_stage_v2_14b_$corpus"
    max_attempts=5
    attempt=1

    while [ "$attempt" -le "$max_attempts" ]; do
        echo "[$(date '+%F %T')] SUPERVISOR corpus=$corpus attempt=$attempt/$max_attempts start"

        "${PYTHON_BIN:-python}" -u -m trialcore.run_dataset \
            "$corpus" \
            Qwen2.5-14B-Instruct \
            Qwen2.5-14B-Instruct \
            Qwen2.5-14B-Instruct \
            --mode planner \
            --planner-policy rule \
            --matching-backend two_stage \
            --top-n 25 \
            --verification-top-k 10 \
            --retrieval-eval-top-n 500 \
            --retrieval-k 20 \
            --bm25-wt 1 \
            --medcpt-wt 1 \
            --criterion-path-samples 1 \
            --criterion-enable-retry \
            --save-every 1 \
            --eval-every 0 \
            --compact-output \
            --output-dir "$output_dir"

        status=$?
        metrics_file="$(find "$output_dir" -maxdepth 1 -type f -name '*module_metrics.json' -size +0c -print -quit 2>/dev/null)"
        if [ "$status" -eq 0 ] && [ -n "$metrics_file" ]; then
            echo "[$(date '+%F %T')] SUPERVISOR corpus=$corpus complete metrics=$metrics_file"
            return 0
        fi

        echo "[$(date '+%F %T')] SUPERVISOR corpus=$corpus incomplete exit=$status; checkpoint retained; retrying in 60s"
        attempt=$((attempt + 1))
        sleep 60
    done

    echo "[$(date '+%F %T')] SUPERVISOR corpus=$corpus exhausted_retries=$max_attempts; continuing to next corpus"
    return 1
}

run_corpus sigir
run_corpus trec_2021
run_corpus trec_2022

echo "[$(date '+%F %T')] SUPERVISOR all datasets attempted"
