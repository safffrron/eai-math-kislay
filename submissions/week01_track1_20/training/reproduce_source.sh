#!/usr/bin/env bash
set -euo pipefail

TRACES="${1:?usage: reproduce_source.sh <traces.jsonl> <gpu-id> <output-dir>}"
GPU="${2:?usage: reproduce_source.sh <traces.jsonl> <gpu-id> <output-dir>}"
OUT="${3:?usage: reproduce_source.sh <traces.jsonl> <gpu-id> <output-dir>}"
unset CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$GPU" python scripts/09_brevity_sft.py \
  --traces "$TRACES" --out "$OUT" --epochs 1 --batch-size 1 \
  --grad-accum 16 --lr 5e-5 --lora-rank 16 --lora-alpha 32 \
  --max-length 4096 --max-trace-tokens 2500 --seed 6013 --device cuda:0
