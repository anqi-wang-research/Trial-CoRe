#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID_DIR="$ROOT/experiments/topk_grid_search_qwen30b"
OUTPUT_DIR="$ROOT/experiments/final_nk_rabc_qwen30b"
MODEL=Qwen3-30B-A3B-Instruct-2507
API=http://127.0.0.1:18030/v1

export TRIALCORE_API_BASE_URL="$API"
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=48
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=32
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=6,7

mkdir -p "$OUTPUT_DIR/checkpoints" "$OUTPUT_DIR/failures"
cd "$ROOT" || exit 1

ready=0
for attempt in $(seq 1 120); do
    if curl -fsS --max-time 3 "$API/models" >/dev/null; then
        ready=1
        break
    fi
    sleep 5
done
if [ "$ready" -ne 1 ]; then
    echo "[$(date '+%F %T')] Qwen3-30B endpoint unavailable: $API"
    exit 1
fi

run_dataset() {
    dataset="$1"
    attempt=1
    while [ "$attempt" -le 5 ]; do
        echo "[$(date '+%F %T')] RABC dataset=$dataset attempt=$attempt/5"
        "${PYTHON_BIN:-python}" -u experiments/final_nk_rabc_paired.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --grid-dir "$GRID_DIR" \
            --output-dir "$OUTPUT_DIR" \
            --model "$MODEL" \
            --trial-top-n 100 \
            --criterion-top-k 5 \
            --workers 48 \
            --bootstrap-samples 20000
        status=$?
        report="$OUTPUT_DIR/${dataset}_RABC_paired.json"
        if [ "$status" -eq 0 ] && [ -s "$report" ]; then
            echo "[$(date '+%F %T')] RABC dataset=$dataset complete"
            return 0
        fi
        attempt=$((attempt + 1))
        echo "[$(date '+%F %T')] RABC dataset=$dataset retry_in=60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] RABC dataset=$dataset exhausted"
    return 1
}

for dataset in sigir trec_2021 trec_2022; do
    run_dataset "$dataset"
done

"${PYTHON_BIN:-python}" -c '
import json
from pathlib import Path
root = Path("experiments/final_nk_rabc_qwen30b")
reports = {}
for dataset in ("sigir", "trec_2021", "trec_2022"):
    path = root / f"{dataset}_RABC_paired.json"
    if path.exists():
        reports[dataset] = json.loads(path.read_text(encoding="utf-8"))
temp = root / "summary.json.tmp"
temp.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
temp.replace(root / "summary.json")
'

echo "[$(date '+%F %T')] Qwen3-30B final N=100 K=5 R/A/B/C queue finished"
