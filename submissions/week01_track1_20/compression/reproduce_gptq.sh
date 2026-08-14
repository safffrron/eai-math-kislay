#!/usr/bin/env bash
set -euo pipefail

SOURCE="${1:?usage: reproduce_gptq.sh <short-source> <traces.jsonl> <gpu-id> <work-dir>}"
TRACES="${2:?usage: reproduce_gptq.sh <short-source> <traces.jsonl> <gpu-id> <work-dir>}"
GPU="${3:?usage: reproduce_gptq.sh <short-source> <traces.jsonl> <gpu-id> <work-dir>}"
WORK="${4:?usage: reproduce_gptq.sh <short-source> <traces.jsonl> <gpu-id> <work-dir>}"
SOURCE_CHECKPOINT="$WORK/source_m16l16a8e8"
GPTQ_CHECKPOINT="$WORK/gptq_m3l4a8e8"
mkdir -p "$WORK"
unset CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$GPU" python scripts/07_make_checkpoint.py \
  --model "$SOURCE" --config m16l16a8e8 --group-size 128 \
  --quant-device cuda:0 --out "$SOURCE_CHECKPOINT"
CUDA_VISIBLE_DEVICES="$GPU" python scripts/10_build_gptq.py \
  --model "$SOURCE_CHECKPOINT" --calibration "$TRACES" --config m3l4a8e8 \
  --gptq-components mlp linear_attn --num-samples 128 \
  --max-calibration-tokens 4096 --group-size 128 \
  --activation-order gar --device cuda:0 --out "$GPTQ_CHECKPOINT"
echo "$GPTQ_CHECKPOINT"
