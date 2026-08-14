#!/usr/bin/env bash
# Generate a disjoint Math-train calibration pool when data/traces.jsonl is absent.
set -euo pipefail

GPU_IDS="${1:?usage: prepare_round8_traces.sh <gpu-ids> [output.jsonl]}"
OUT="${2:-data/traces.jsonl}"
PYTHON="${ROUND8_PYTHON:-$(command -v python)}"

if [[ -f "$OUT" ]]; then
  echo "[resume] calibration pool already exists: $OUT"
  exit 0
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "ERROR: unset CUDA_VISIBLE_DEVICES before selecting physical GPUs." >&2
  exit 1
fi

IFS=',' read -ra GPU_LIST <<<"$GPU_IDS"
NUM_SHARDS=${#GPU_LIST[@]}
PART_DIR="data/round8_trace_parts"
LOG_DIR="experiments/rounds/r08_extensive_ab/logs"
mkdir -p "$PART_DIR" "$LOG_DIR"
pids=()
parts=()

cleanup() {
  trap - INT TERM EXIT
  if [[ ${#pids[@]} -gt 0 ]]; then
    kill -TERM "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

echo "Generating a 768-problem Math-train calibration pool on $NUM_SHARDS GPU(s)."
for i in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$i]}"
  part="$PART_DIR/traces_shard${i}of${NUM_SHARDS}.jsonl"
  shard_number=$((i + 1))
  log="$LOG_DIR/trace_generation__shard-${shard_number}-of-${NUM_SHARDS}__gpu-${gpu}.log"
  parts+=("$part")
  echo "  shard $i -> physical GPU $gpu ($log)"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/08_generate_traces.py \
    --num-problems 768 \
    --k 4 \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$i" \
    --seed "$i" \
    --out "$part" >"$log" 2>&1 &
  pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
trap - INT TERM EXIT
if [[ $status -ne 0 ]]; then
  echo "Trace generation failed; inspect $LOG_DIR/trace_generation__shard-*.log" >&2
  exit 1
fi

"$PYTHON" scripts/13_merge_traces.py \
  --inputs "${parts[@]}" \
  --out "$OUT" \
  --min-traces 128
