#!/usr/bin/env bash
set -euo pipefail

SHORT_SOURCE="${1:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
RESTORED_B20="${2:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
TRACES="${3:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
KEEP_IDS="${4:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
GPU="${5:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
WORK="${6:?usage: reproduce_adapter.sh <short-source> <restored-b20> <traces.jsonl> <keep-ids.json> <gpu-id> <work-dir>}"
mkdir -p "$WORK"
unset CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$GPU" python scripts/53_cache_teacher_topk.py \
  --model "$SHORT_SOURCE" --traces "$TRACES" --keep-ids "$KEEP_IDS" \
  --max-trace-tokens 2500 --max-length 1024 --top-k 64 --temperature 2 \
  --device cuda:0 --out "$WORK/teacher_topk.pt"
CUDA_VISIBLE_DEVICES="$GPU" python scripts/54_distill_quantized_adapter.py \
  --model "$RESTORED_B20" --teacher-cache "$WORK/teacher_topk.pt" \
  --adapter-out "$WORK/b_postq_jsd_r8" --objective jsd --epochs 2 \
  --grad-accum 16 --lr 2e-5 --lora-rank 8 --lora-alpha 16 \
  --mix-alpha .5 --seed 1801 --device cuda:0
echo "EAIMATH_WEEK2_ADAPTER_SOURCE=$WORK/b_postq_jsd_r8"
