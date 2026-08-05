#!/usr/bin/env bash
# Data-parallel eval: one full copy of the model per GPU, examples split N ways.
#
#   ./scripts/run_sharded.sh 4 --datasets aime25 --limit 30 --max-new-tokens 32768
#
# First arg is the GPU count; everything after is passed to 02_baseline_eval.py.
# Logs go to experiments/logs/. Merge afterwards with 03_merge_shards.py.
set -euo pipefail

NUM_GPUS="${1:?usage: run_sharded.sh <num_gpus> [args for 02_baseline_eval.py]}"
shift

mkdir -p experiments/logs
pids=()

for ((i = 0; i < NUM_GPUS; i++)); do
  log="experiments/logs/shard${i}of${NUM_GPUS}.log"
  echo "launching shard $i on cuda:$i -> $log"
  python scripts/02_baseline_eval.py \
    --device "cuda:$i" \
    --num-shards "$NUM_GPUS" \
    --shard-index "$i" \
    "$@" >"$log" 2>&1 &
  pids+=($!)
done

echo "waiting for ${#pids[@]} shards..."
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

if [[ $status -ne 0 ]]; then
  echo "at least one shard failed — check experiments/logs/" >&2
  exit 1
fi
echo "all shards done. Merge with: python scripts/03_merge_shards.py --prefix <run_name>"
