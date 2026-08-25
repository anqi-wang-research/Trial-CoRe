#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID="$ROOT/experiments/topk_grid_search_llama8b"
OUTPUT="$ROOT/experiments/final_nk_rabc_llama8b"
BACKUP="$GRID/pre_repair_backup_20260730"
LOG_DIR="$ROOT/logs/final_nk_rabc_llama8b_gpu7"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Llama-8B model directory}"
MODEL=Meta-Llama-3.1-8B-Instruct
PORT=18037
API="http://127.0.0.1:${PORT}/v1"
PY="${PYTHON_BIN:-python}"
VLLM_PY="${VLLM_PYTHON_BIN:-${PYTHON_BIN:-python}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

export TRIALCORE_API_BASE_URL="$API"
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=48
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=32
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$BACKUP/checkpoints" "$BACKUP/failures" "$BACKUP/summaries"
if [ ! -e "$BACKUP/backup_complete" ]; then
    for dataset in sigir trec_2022; do
        cp "$GRID/checkpoints/${dataset}.json" "$BACKUP/checkpoints/${dataset}.json"
        cp "$GRID/failures/${dataset}.json" "$BACKUP/failures/${dataset}.json"
        cp "$GRID/${dataset}_summary.json" "$BACKUP/summaries/${dataset}_summary.json"
    done
    touch "$BACKUP/backup_complete"
fi

mkdir -p "$OUTPUT/checkpoints" "$OUTPUT/failures" "$LOG_DIR"
cd "$ROOT" || exit 1

"$VLLM_PY" -P -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL" \
    --tensor-parallel-size 1 \
    --port "$PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 32768 \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    > "$LOG_DIR/vllm.log" 2>&1 &
vllm_pid=$!
echo "$vllm_pid" > "$LOG_DIR/vllm.pid"

cleanup() {
    if kill -0 "$vllm_pid" 2>/dev/null; then
        kill -TERM "$vllm_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

ready=0
for attempt in $(seq 1 180); do
    if curl -fsS --max-time 3 "$API/models" >/dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$vllm_pid" 2>/dev/null; then
        echo "[$(date '+%F %T')] Llama-8B vLLM exited during startup"
        exit 1
    fi
    sleep 5
done
if [ "$ready" -ne 1 ]; then
    echo "[$(date '+%F %T')] Llama-8B endpoint unavailable: $API"
    exit 1
fi

repair_grid() {
    dataset="$1"
    expected="$2"
    shift 2
    for attempt in $(seq 1 5); do
        echo "[$(date '+%F %T')] Llama grid repair dataset=$dataset attempt=$attempt/5"
        "$PY" -u experiments/topk_grid_search_llama8b.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --results-root "$ROOT/results" \
            --output-dir "$GRID" \
            --workers 48 \
            --model "$MODEL" \
            --trial-tops 25 50 100 \
            --criterion-tops 5 10 \
            --regenerate-retrieval \
            "$@"
        if jq -e \
            --argjson expected "$expected" \
            '.failure_count == 0 and .num_paired_patients == $expected' \
            "$GRID/${dataset}_summary.json" >/dev/null; then
            echo "[$(date '+%F %T')] Llama grid repair dataset=$dataset complete"
            return 0
        fi
        echo "[$(date '+%F %T')] Llama grid repair dataset=$dataset retry_in=60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] Llama grid repair dataset=$dataset exhausted"
    return 1
}

repair_grid sigir 58 || exit 1
repair_grid trec_2022 50 \
    --selection-summaries \
    "$GRID/sigir_summary.json" \
    "$GRID/trec_2021_summary.json" || exit 1

run_dataset() {
    dataset="$1"
    for attempt in $(seq 1 5); do
        echo "[$(date '+%F %T')] Llama RABC dataset=$dataset attempt=$attempt/5"
        "$PY" -u experiments/final_nk_rabc_paired.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --grid-dir "$GRID" \
            --output-dir "$OUTPUT" \
            --model "$MODEL" \
            --trial-top-n 100 \
            --criterion-top-k 5 \
            --workers 48 \
            --bootstrap-samples 20000
        status=$?
        report="$OUTPUT/${dataset}_RABC_paired.json"
        if [ "$status" -eq 0 ] && [ -s "$report" ]; then
            echo "[$(date '+%F %T')] Llama RABC dataset=$dataset complete"
            return 0
        fi
        echo "[$(date '+%F %T')] Llama RABC dataset=$dataset retry_in=60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] Llama RABC dataset=$dataset exhausted"
    return 1
}

overall_status=0
for dataset in sigir trec_2021 trec_2022; do
    run_dataset "$dataset" || overall_status=1
done

"$PY" -c '
import json
from pathlib import Path
root = Path("experiments/final_nk_rabc_llama8b")
reports = {}
for dataset in ("sigir", "trec_2021", "trec_2022"):
    path = root / f"{dataset}_RABC_paired.json"
    if path.exists():
        reports[dataset] = json.loads(path.read_text(encoding="utf-8"))
temp = root / "summary.json.tmp"
temp.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
temp.replace(root / "summary.json")
'

echo "[$(date '+%F %T')] Llama-8B final N=100 K=5 R/A/B/C queue finished status=$overall_status"
exit "$overall_status"
