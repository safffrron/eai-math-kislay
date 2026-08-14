#!/usr/bin/env bash
# Data-parallel eval: one full copy of the model per GPU, examples split N ways.
#
#   ./scripts/run_sharded.sh 2,3 --datasets gate --max-new-tokens 65536
#   ./scripts/run_sharded.sh 0   --datasets gate            # single GPU
#
# First arg is a COMMA-SEPARATED LIST OF PHYSICAL GPU IDS (see nvidia-smi);
# everything after is passed to 02_baseline_eval.py.
#
# Each shard gets CUDA_VISIBLE_DEVICES set to exactly one GPU and therefore
# addresses it as cuda:0. Do NOT export CUDA_VISIBLE_DEVICES yourself before
# running this -- the ids here would then be interpreted relative to your
# filtered view, which is how you end up with "invalid device ordinal".
set -euo pipefail

GPUS="${1:?usage: run_sharded.sh <gpu-ids, e.g. 0,1> [args for 02_baseline_eval.py]}"
shift
PASSTHRU_ARGS=("$@")

# Keep logs from successive configs distinct. The old fixed shard log names
# meant every call erased the warnings from the preceding experiment.
RUN_TAG="eval"
for ((arg_i = 0; arg_i < ${#PASSTHRU_ARGS[@]}; arg_i++)); do
  if [[ "${PASSTHRU_ARGS[$arg_i]}" == "--run-name" ]] \
    && ((arg_i + 1 < ${#PASSTHRU_ARGS[@]})); then
    RUN_TAG="${PASSTHRU_ARGS[$((arg_i + 1))]}"
    break
  fi
done
RUN_TAG="${RUN_TAG//\//_}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES is already set to '${CUDA_VISIBLE_DEVICES}'." >&2
  echo "       Unset it (unset CUDA_VISIBLE_DEVICES) and pass GPU ids to this script." >&2
  exit 1
fi

IFS=',' read -ra GPU_LIST <<<"$GPUS"
NUM_SHARDS=${#GPU_LIST[@]}

# `|| true` matters: under `set -e` a non-zero here aborts before any shard runs.
echo "requested GPUs:"
nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.used,memory.total \
  --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true

LOG_DIR="${EAIMATH_LOG_DIR:-experiments/adhoc/logs}"
mkdir -p "$LOG_DIR"
pids=()

# POSIX gives commands started with `&` in a non-interactive shell SIGINT set to
# ignore, so a Ctrl-C here would kill this script and leave the Python shards
# orphaned -- still holding VRAM. Forward the signal explicitly.
cleanup() {
  trap - INT TERM EXIT
  if [[ ${#pids[@]} -gt 0 ]]; then
    echo "stopping ${#pids[@]} shard(s)..." >&2
    # Descendants too: torch spawns dataloader/compile helpers that would
    # otherwise survive their parent and keep holding VRAM.
    for pid in "${pids[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
    done
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 3
    for pid in "${pids[@]}"; do
      pkill -KILL -P "$pid" 2>/dev/null || true
    done
    kill -KILL "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

for i in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$i]}"
  shard_number=$((i + 1))
  log="$LOG_DIR/${RUN_TAG}__shard-${shard_number}-of-${NUM_SHARDS}__gpu-${gpu}.log"
  echo "launching shard $i on physical GPU $gpu -> $log"
  CUDA_VISIBLE_DEVICES="$gpu" python scripts/02_baseline_eval.py \
    --device cuda:0 \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$i" \
    "$@" >"$log" 2>&1 &
  pids+=($!)
done

echo "waiting for ${#pids[@]} shard(s)...  (Ctrl-C stops them cleanly)"
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

trap - INT TERM EXIT

if [[ $status -ne 0 ]]; then
  echo "at least one shard failed -- check $LOG_DIR/" >&2
  exit 1
fi
echo "all shards done. Merge with: python scripts/03_merge_shards.py --prefix <run_name>"
