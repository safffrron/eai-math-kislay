#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?usage: run_public_eval.sh <restored-model> <gpu-ids> <keep-ids.json>}"
GPUS="${2:?usage: run_public_eval.sh <restored-model> <gpu-ids> <keep-ids.json>}"
KEEP_IDS="${3:?usage: run_public_eval.sh <restored-model> <gpu-ids> <keep-ids.json>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

unset CUDA_VISIBLE_DEVICES
./scripts/run_sharded.sh "$GPUS" --backend vllm --model "$MODEL" \
  --datasets checkpoint --max-new-tokens 65536 --repetition-penalty 1.20 \
  --vocab-keep-file "$KEEP_IDS" --round submission_week02 \
  --run-name track20_checkpoint_t65536_rp120
python scripts/03_merge_shards.py \
  --experiments-dir experiments/rounds/submission_week02 \
  --prefix track20_checkpoint_t65536_rp120
