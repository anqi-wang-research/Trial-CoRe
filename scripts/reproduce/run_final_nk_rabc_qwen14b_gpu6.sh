#!/usr/bin/env bash
set -u
ulimit -n 65535

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GRID="$ROOT/experiments/topk_grid_search_14b"
INPUT="$ROOT/experiments/final_nk_rabc_qwen14b_inputs"
OUTPUT="$ROOT/experiments/final_nk_rabc_qwen14b"
LOG_DIR="$ROOT/logs/final_nk_rabc_qwen14b_gpu6"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Qwen2.5-14B model directory}"
MODEL=Qwen2.5-14B-Instruct
PORT=18036
API="http://127.0.0.1:${PORT}/v1"
PY="${PYTHON_BIN:-python}"
VLLM_PY="${VLLM_PYTHON_BIN:-${PYTHON_BIN:-python}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"

export TRIALCORE_API_BASE_URL="$API"
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_PLANNER_MATCHING_CONCURRENCY=48
export TRIALCORE_PLANNER_AGGREGATION_CONCURRENCY=32
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p \
    "$INPUT/retrieval_cache" \
    "$INPUT/checkpoints" \
    "$OUTPUT/checkpoints" \
    "$OUTPUT/failures" \
    "$LOG_DIR"

for dataset in sigir trec_2021 trec_2022; do
    summary="$GRID/${dataset}_summary.json"
    source="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_result"])' "$summary")"
    ln -sfn "$source" "$INPUT/retrieval_cache/${dataset}.json"
    ln -sfn "$GRID/checkpoints/${dataset}.json" "$INPUT/checkpoints/${dataset}.json"
done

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
        echo "[$(date '+%F %T')] Qwen2.5-14B vLLM exited during startup"
        exit 1
    fi
    sleep 5
done
if [ "$ready" -ne 1 ]; then
    echo "[$(date '+%F %T')] Qwen2.5-14B endpoint unavailable: $API"
    exit 1
fi

run_dataset() {
    dataset="$1"
    for attempt in $(seq 1 5); do
        echo "[$(date '+%F %T')] Qwen14 RABC dataset=$dataset attempt=$attempt/5"
        "$PY" -u experiments/final_nk_rabc_paired.py \
            --dataset "$dataset" \
            --repo-root "$ROOT" \
            --grid-dir "$INPUT" \
            --output-dir "$OUTPUT" \
            --model "$MODEL" \
            --trial-top-n 100 \
            --criterion-top-k 5 \
            --workers 48 \
            --bootstrap-samples 20000
        status=$?
        report="$OUTPUT/${dataset}_RABC_paired.json"
        if [ "$status" -eq 0 ] && [ -s "$report" ]; then
            echo "[$(date '+%F %T')] Qwen14 RABC dataset=$dataset complete"
            return 0
        fi
        echo "[$(date '+%F %T')] Qwen14 RABC dataset=$dataset retry_in=60s"
        sleep 60
    done
    echo "[$(date '+%F %T')] Qwen14 RABC dataset=$dataset exhausted"
    return 1
}

overall_status=0
for dataset in sigir trec_2021 trec_2022; do
    run_dataset "$dataset" || overall_status=1
done

"$PY" -c '
import json
from pathlib import Path
root = Path("experiments/final_nk_rabc_qwen14b")
reports = {}
for dataset in ("sigir", "trec_2021", "trec_2022"):
    path = root / f"{dataset}_RABC_paired.json"
    if path.exists():
        reports[dataset] = json.loads(path.read_text(encoding="utf-8"))
temp = root / "summary.json.tmp"
temp.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
temp.replace(root / "summary.json")
'

echo "[$(date '+%F %T')] Qwen2.5-14B final N=100 K=5 R/A/B/C queue finished status=$overall_status"
exit "$overall_status"
