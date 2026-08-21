#!/usr/bin/env bash
set -euo pipefail

TRACES="${1:?usage: reproduce_source.sh <traces.jsonl> <output-dir> [gpu-id]}"
OUT="${2:?usage: reproduce_source.sh <traces.jsonl> <output-dir> [gpu-id]}"
GPU="${3:-0}"
unset CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$GPU" python scripts/09_brevity_sft.py \
  --traces "$TRACES" --out "$OUT" --epochs 1 --batch-size 1 \
  --grad-accum 16 --lr 5e-5 --lora-rank 16 --lora-alpha 32 \
  --max-length 4096 --max-trace-tokens 2500 --seed 6013 --device cuda:0
