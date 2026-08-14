#!/usr/bin/env bash
# Round 9: turn the Round 8 GPTQ precursor into a real Bucket-B artifact,
# exercise restoration controls, gate it, and conditionally run n=560.
#
#   ./scripts/run_round9.sh 2,3 data/traces.jsonl
set -euo pipefail

GPU_IDS="${1:?usage: run_round9.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
QUANT_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND9_PYTHON:-$(command -v python)}"
ROUND="r09_bucket_b_artifact"
ROUND_DIR="experiments/rounds/${ROUND}"
LOG_DIR="$ROUND_DIR/logs"
SOURCE_ATTN="checkpoints/r08_source_a8e8"
GPTQ_SOURCE="checkpoints/r08_gptq_m3l3a8e8"
ARTIFACT="checkpoints/r09_b0_m3l3a8e8_v30000.pt"
KEEP_IDS="${ARTIFACT}.keep_ids.json"
PRIMARY="checkpoints/r09_b0_zero_hf"
MEAN_CONTROL="checkpoints/r09_b0_mean_hf"
BASE_CONTROL="checkpoints/r09_b0_base_hf"
RUNNER_LOG="$LOG_DIR/runner.log"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi

mkdir -p "$LOG_DIR"
exec > >(tee -a "$RUNNER_LOG") 2>&1

echo "ROUND 9 PREFLIGHT"
MIN_DISK_GB=25
if [[ ! -f "$GPTQ_SOURCE/experiment_config.json" ]]; then
  MIN_DISK_GB=40
fi
"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" \
  --calibration "$TRACES" \
  --min-free-disk-gb "$MIN_DISK_GB" \
  --recommended-free-disk-gb 50

if [[ ! -f "$GPTQ_SOURCE/experiment_config.json" ]]; then
  echo "Round 8 GPTQ source is absent; rebuilding only the exact m3l3a8e8 source."
  if [[ ! -f "$SOURCE_ATTN/size_report.json" ]]; then
    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --config m16l16a8e8 \
      --out "$SOURCE_ATTN" \
      --quant-device cuda:0
  fi
  CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/10_build_gptq.py \
    --model "$SOURCE_ATTN" \
    --config m3l3a8e8 \
    --gptq-components mlp linear_attn \
    --calibration "$TRACES" \
    --out "$GPTQ_SOURCE" \
    --num-samples 128 \
    --max-calibration-tokens 4096 \
    --activation-order gar \
    --device cuda:0
fi

if [[ ! -f "$ARTIFACT" ]]; then
  "$PYTHON" scripts/14_pack_submission.py \
    --gptq-model "$GPTQ_SOURCE" \
    --vocab-corpus "$TRACES" \
    --vocab-size 30000 \
    --out "$ARTIFACT"
else
  echo "[resume] artifact exists: $ARTIFACT"
fi

"$PYTHON" scripts/17_validate_artifact.py \
  --artifact "$ARTIFACT" \
  --keep-ids "$KEEP_IDS"

"$PYTHON" scripts/16_vocab_coverage.py \
  --keep-ids "$KEEP_IDS" \
  --datasets gate checkpoint \
  --out "$ROUND_DIR/vocab_coverage.json"

eval_sharded() {
  local model="$1"
  local run_name="$2"
  local datasets="$3"
  local limit="$4"
  local mask_mode="${5:-fixed}"
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] merged evaluation exists: $run_name"
    return
  fi
  local limit_args=()
  if [[ "$limit" != "all" ]]; then
    limit_args=(--limit "$limit")
  fi
  local vocab_args=()
  if [[ "$mask_mode" == "fixed" ]]; then
    vocab_args=(--vocab-keep-file "$KEEP_IDS")
  elif [[ "$mask_mode" != "none" ]]; then
    echo "unknown mask mode: $mask_mode" >&2
    return 2
  fi
  ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm \
    --model "$model" \
    --datasets "$datasets" \
    "${limit_args[@]}" \
    --max-new-tokens 32768 \
    --batch-size 2 \
    --repetition-penalty 1.20 \
    "${vocab_args[@]}" \
    --round "$ROUND" \
    --run-name "$run_name"
  "$PYTHON" scripts/03_merge_shards.py \
    --experiments-dir "$ROUND_DIR" \
    --prefix "$run_name"
}

restore_if_needed() {
  local fill="$1"
  local out="$2"
  if [[ -f "$out/artifact_restore.json" ]]; then
    echo "[resume] $fill restore exists: $out"
    return
  fi
  if [[ -e "$out" ]]; then
    moved="${out}.incomplete.${SECONDS}"
    mv "$out" "$moved"
    echo "preserved incomplete restore as: $moved"
  fi
  "$PYTHON" scripts/15_restore_submission.py \
    --artifact "$ARTIFACT" \
    --out "$out" \
    --embedding-fill "$fill"
}

clean_control_restore() {
  local target="$1"
  if [[ -d "$target" ]]; then
    "$PYTHON" -c 'import shutil, sys; shutil.rmtree(sys.argv[1])' "$target"
    echo "deleted temporary control restore: $target"
  fi
}

echo ""
echo "ROUND 9 / PHASE 1: valid zero-fill artifact"
restore_if_needed zero "$PRIMARY"
eval_sharded "$PRIMARY" artifact_b0_zero_gate_t32768_rp12 gate all

echo ""
echo "ROUND 9 / PHASE 2: deployment and embedding-fill controls (n=30)"
eval_sharded "$PRIMARY" artifact_b0_zero_nomask_gate_n30_t32768_rp12 gate 30 none
restore_if_needed mean "$MEAN_CONTROL"
eval_sharded "$MEAN_CONTROL" artifact_b0_mean_gate_n30_t32768_rp12 gate 30
clean_control_restore "$MEAN_CONTROL"
restore_if_needed base "$BASE_CONTROL"
eval_sharded "$BASE_CONTROL" artifact_b0_base_gate_n30_t32768_rp12 gate 30
clean_control_restore "$BASE_CONTROL"

echo ""
echo "ROUND 9 / PHASE 3: conditional checkpoint-tier evaluation"
GATE_SUMMARY="$ROUND_DIR/artifact_b0_zero_gate_t32768_rp12/summary.json"
if "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(not (m["accuracy"] >= .78 and m["parse_rate"] >= .85 and (m.get("accuracy_when_finished") or 0) >= .90))' "$GATE_SUMMARY"; then
  echo "Primary artifact cleared the quality gate; running all 560 checkpoint problems."
  eval_sharded "$PRIMARY" artifact_b0_zero_checkpoint_t32768_rp12 checkpoint all
else
  echo "Primary artifact did not clear the quality gate; n=560 is intentionally skipped."
fi

echo ""
echo "ROUND 9 SUMMARY"
"$PYTHON" scripts/18_collect_round9.py
echo "Complete runner log: $RUNNER_LOG"
echo "Paste the ROUND 9 EVIDENCE block above into Codex."
