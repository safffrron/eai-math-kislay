#!/usr/bin/env bash
# Round 16: physical-first C scale coding plus causal Bucket-B controls.
set -euo pipefail

GPU_IDS="${1:?usage: run_round16.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND16_PYTHON:-$(command -v python)}"
ROUND="r16_physical_causal"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r16"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r16"
SOURCE_ROOT="$CHECKPOINT_ROOT/source"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
CANDIDATE_ROOT="$CHECKPOINT_ROOT/candidates"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
R15_SENSITIVITY="checkpoints/r15/sensitivity/seq_seed1501.pt"
C_ALLOCATION="$SOURCE_ROOT/c_seed1501_allocation/block_adaptive_report.json"
R15_ALLOCATION="$ROUND_DIR/../r15_reasoning_aware/live-c_seq_seed1501_b64-build.json"
HISTORICAL_B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_RTN_SOURCE="$SOURCE_ROOT/b_short_m16l16a8e8"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$SOURCE_ROOT" "$ARTIFACT_ROOT" "$CANDIDATE_ROOT"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

progress() {
  "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"
}

run_heartbeat() {
  local label="$1"
  shift
  "$@" &
  local pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      sleep 60
      if kill -0 "$pid" 2>/dev/null; then
        echo "[heartbeat] still running: $label"
        progress show
      fi
    done
  ) &
  local monitor=$!
  set +e
  wait "$pid"
  local status=$?
  set -e
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  return "$status"
}

start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible intermediate: $target"
  fi
}

clean_artifact() {
  local artifact="$1"
  clean_path "$artifact"
  clean_path "$artifact.json"
  clean_path "$artifact.keep_ids.json"
}

metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" data="$4" limit="$5" keep="${6:-none}"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local lim=() vocab=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  [[ "$keep" != fixed:* ]] || vocab=(--vocab-keep-file "${keep#fixed:}")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$data" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    "${vocab[@]}" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

run_band() {
  local model="$1" tag="$2" band="$3" task_prefix="$4" keep="${5:-none}"
  local signal_tag="${tag}_signal_n30_t32768_rp120"
  local gate_tag="${tag}_gate_t32768_rp120"
  local checkpoint_tag="${tag}_checkpoint_t32768_rp120"
  local signal_floor gate_floor
  case "$band" in
    B) signal_floor=.70; gate_floor=.82 ;;
    C) signal_floor=.80; gate_floor=.90 ;;
    *) echo "unsupported band: $band" >&2; return 2 ;;
  esac
  eval_sharded "${task_prefix}_n30" "$model" "$signal_tag" gate 30 "$keep"
  if ! metric_at_least "$ROUND_DIR/$signal_tag/summary.json" accuracy "$signal_floor"; then
    echo "$tag stopped at n=30"
    skip_stage "${task_prefix}_n100" "n=30 promotion floor failed"
    skip_stage "${task_prefix}_n560" "n=30 promotion floor failed"
    return
  fi
  eval_sharded "${task_prefix}_n100" "$model" "$gate_tag" gate all "$keep"
  if ! metric_at_least "$ROUND_DIR/$gate_tag/summary.json" accuracy "$gate_floor"; then
    echo "$tag stopped at n=100"
    skip_stage "${task_prefix}_n560" "n=100 promotion floor failed"
    return
  fi
  eval_sharded "${task_prefix}_n560" "$model" "$checkpoint_tag" checkpoint all "$keep"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 16 is already complete"
  "$PYTHON" scripts/50_collect_round16.py
  progress show
  exit 0
fi

echo "ROUND 16 / PHASE 0: preflight and source audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 45 --recommended-free-disk-gb 75
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  run_heartbeat "rebuild short2500 source" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/09_brevity_sft.py --traces "$TRACES" --out "$SHORT_SOURCE" \
    --epochs 1 --batch-size 1 --grad-accum 16 --lr 5e-5 --lora-rank 16 \
    --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 --seed 6013 \
    --device cuda:0
fi
complete_stage preflight

echo "ROUND 16 / PHASE 1: recover the replicated seed-1501 allocation"
start_stage c_allocation
if [[ ! -f "$C_ALLOCATION" ]]; then
  mkdir -p "$(dirname "$C_ALLOCATION")"
  if [[ -f "$R15_ALLOCATION" ]]; then
    cp "$R15_ALLOCATION" "$C_ALLOCATION"
  else
    if [[ ! -f "$R15_SENSITIVITY" || ! -f "$R15_SENSITIVITY.json" ]]; then
      mkdir -p "$(dirname "$R15_SENSITIVITY")"
      run_heartbeat "recapture seed-1501 sensitivity" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
        "$PYTHON" scripts/30_capture_sensitivity.py --model "$SHORT_SOURCE" \
        --traces "$TRACES" --num-samples 96 --max-length 4096 --seed 1501 \
        --position-region sequence --completion-window 512 --device cuda:0 \
        --out "$R15_SENSITIVITY"
    fi
    run_heartbeat "rebuild seed-1501 allocation report" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/33_build_block_adaptive_c.py --model "$SHORT_SOURCE" \
      --sensitivity-cache "$R15_SENSITIVITY" --objective activation \
      --budget 3350000000 --row-block 64 --group-size 128 --device cuda:0 \
      --report-only --out "$(dirname "$C_ALLOCATION")"
  fi
fi
cp "$C_ALLOCATION" "$ROUND_DIR/live-c-seed1501-allocation.json"
"$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["row_block"]==64; assert r["total_bytes"]==3349982464, r["total_bytes"]' "$C_ALLOCATION"
complete_stage c_allocation

build_and_run_c() {
  local tag="$1" mode="$2" task="$3"
  local artifact="$ARTIFACT_ROOT/$tag.pt"
  local restore="$CANDIDATE_ROOT/${tag}_restored"
  start_stage "${task}_pack"
  if [[ ! -f "$artifact" ]]; then
    clean_artifact "$artifact"
    run_heartbeat "pack $tag" "$PYTHON" scripts/36_pack_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --allocation-report "$C_ALLOCATION" \
      --scale-normalization "$mode" --out "$artifact"
  fi
  "$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$artifact" \
    --expected-row-block 64 --expected-tensor-bytes 3349982464 \
    --expected-scale-normalization "$mode"
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  if [[ ! -f "$restore/block_adaptive_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/37_restore_block_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --artifact "$artifact" --out "$restore"
  fi
  complete_stage "${task}_pack"
  run_band "$restore" "$tag" C "$task"
  clean_path "$restore"
}

echo "ROUND 16 / PHASE 2: physical-first C scale-stream experiment"
build_and_run_c c_physical_raw_seed1501 none c_raw
build_and_run_c c_physical_pow2_seed1501 pow2 c_pow2

echo "ROUND 16 / PHASE 3: matched Bucket-B GPTQ calibration controls"
start_stage b_source
if [[ ! -f "$B_RTN_SOURCE/size_report.json" ]]; then
  clean_path "$B_RTN_SOURCE"
  run_heartbeat "prepare matched B RTN source" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/07_make_checkpoint.py --model "$SHORT_SOURCE" \
    --config m16l16a8e8 --group-size 128 --quant-device cuda:0 \
    --out "$B_RTN_SOURCE"
fi
complete_stage b_source

build_and_run_b() {
  local tag="$1" seed="$2" source="$3" task="$4" restore_base="$5"
  local gptq="$CANDIDATE_ROOT/${tag}_gptq"
  local artifact="$ARTIFACT_ROOT/$tag.ptz"
  local restore="$CANDIDATE_ROOT/${tag}_restored"
  start_stage "${task}_build"
  if [[ ! -f "$gptq/experiment_config.json" ]]; then
    clean_path "$gptq"
    run_heartbeat "GPTQ $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/10_build_gptq.py --model "$source" --calibration "$TRACES" \
      --config m3l4a8e8 --gptq-components mlp linear_attn --num-samples 128 \
      --max-calibration-tokens 4096 --group-size 128 --activation-order gar \
      --device cuda:0 --seed "$seed" --out "$gptq"
  fi
  if [[ ! -f "$artifact" ]]; then
    clean_artifact "$artifact"
    run_heartbeat "pack $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/14_pack_submission.py --gptq-model "$gptq" \
      --vocab-corpus "$TRACES" --vocab-size 30000 --vocab-strategy problem-first \
      --group-size 128 --embedding-predictor token272 --predictor-device cuda:0 \
      --lossless-codec zlib --zlib-level 6 --out "$artifact"
  fi
  "$PYTHON" scripts/17_validate_artifact.py --artifact "$artifact" \
    --keep-ids "$artifact.keep_ids.json" --expected-vocab-size 30000 \
    --expected-recipe m3l4a8e8
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  if [[ ! -f "$restore/artifact_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/15_restore_submission.py \
      --model "$restore_base" --artifact "$artifact" --embedding-fill token \
      --out "$restore"
  fi
  complete_stage "${task}_build"
  run_band "$restore" "$tag" B "$task" "fixed:$artifact.keep_ids.json"
  clean_path "$restore"
  clean_path "$gptq"
}

build_and_run_b b_base_seed0 0 "$B_RTN_SOURCE" b_seed0 "$SHORT_SOURCE"
build_and_run_b b_base_seed1505 1505 "$B_RTN_SOURCE" b_seed1505 "$SHORT_SOURCE"

echo "ROUND 16 / PHASE 4: separate adaptation from requantization"
B_FRONTIER_ARTIFACT="$HISTORICAL_B_ARTIFACT"
if [[ ! -f "$B_FRONTIER_ARTIFACT" || ! -f "$B_FRONTIER_ARTIFACT.json" || ! -f "$B_FRONTIER_ARTIFACT.keep_ids.json" ]]; then
  B_FRONTIER_ARTIFACT="$ARTIFACT_ROOT/b_base_seed0.ptz"
fi
B_BASE_RESTORE="$SOURCE_ROOT/b_frontier_restored"
B_TRAINED="$CANDIDATE_ROOT/b_adapt_uniform_trained"

start_stage b_adapt_train
if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B_BASE_RESTORE"
  run_heartbeat "restore physical B frontier" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_FRONTIER_ARTIFACT" \
    --embedding-fill token --out "$B_BASE_RESTORE"
fi
if [[ ! -f "$B_TRAINED/training_report.json" ]]; then
  clean_path "$B_TRAINED"
  run_heartbeat "uniform B recovery training" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/09_brevity_sft.py --model "$B_BASE_RESTORE" --traces "$TRACES" \
    --vocab-keep-file "$B_FRONTIER_ARTIFACT.keep_ids.json" --out "$B_TRAINED" \
    --epochs 1 --batch-size 1 --grad-accum 16 --lr 2e-5 --lora-rank 16 \
    --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 \
    --loss-profile uniform --focus-tokens 512 --focus-weight 2 --seed 1505 \
    --target-profile full --device cuda:0
fi
cp "$B_TRAINED/training_report.json" "$ROUND_DIR/live-b-adapt-uniform-training.json"
complete_stage b_adapt_train

run_band "$B_TRAINED" b_adapt_uniform_bf16 B b_adapt_bf16 \
  "fixed:$B_FRONTIER_ARTIFACT.keep_ids.json"

B_ADAPT_PREQUANT="$CANDIDATE_ROOT/b_adapt_uniform_seed0_prequant"
start_stage b_adapt_seed0_build
if [[ ! -f "$B_ADAPT_PREQUANT/size_report.json" ]]; then
  clean_path "$B_ADAPT_PREQUANT"
  run_heartbeat "prepare adapted B source" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/07_make_checkpoint.py --model "$B_TRAINED" \
    --config m16l16a8e8 --group-size 128 --quant-device cuda:0 \
    --out "$B_ADAPT_PREQUANT"
fi
# build_and_run_b owns the same build task; mark it pending-safe and reuse its
# build/pack/restore logic with seed 0. The progress command is idempotent.
build_and_run_b b_adapt_uniform_seed0 0 "$B_ADAPT_PREQUANT" b_adapt_seed0 "$B_TRAINED"

echo "ROUND 16 / PHASE 5: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/50_collect_round16.py
complete_stage collect

clean_path "$B_BASE_RESTORE"
clean_path "$B_TRAINED"
clean_path "$B_ADAPT_PREQUANT"
clean_path "$B_RTN_SOURCE"

# Retain only the better fully evaluated C artifact. All build reports and raw
# generations remain, so the losing physical control is reproducible.
C_RAW_SUMMARY="$ROUND_DIR/c_physical_raw_seed1501_checkpoint_t32768_rp120/summary.json"
C_POW2_SUMMARY="$ROUND_DIR/c_physical_pow2_seed1501_checkpoint_t32768_rp120/summary.json"
if [[ -f "$C_RAW_SUMMARY" && -f "$C_POW2_SUMMARY" ]]; then
  C_LOSER="$($PYTHON -c 'import json,sys; a=json.load(open(sys.argv[1]))["overall"]["accuracy"]; b=json.load(open(sys.argv[2]))["overall"]["accuracy"]; print("c_physical_raw_seed1501" if b>=a else "c_physical_pow2_seed1501")' "$C_RAW_SUMMARY" "$C_POW2_SUMMARY")"
  clean_artifact "$ARTIFACT_ROOT/$C_LOSER.pt"
elif [[ ! -f "$C_RAW_SUMMARY" ]]; then
  clean_artifact "$ARTIFACT_ROOT/c_physical_raw_seed1501.pt"
elif [[ ! -f "$C_POW2_SUMMARY" ]]; then
  clean_artifact "$ARTIFACT_ROOT/c_physical_pow2_seed1501.pt"
fi

# Control artifacts remain only when they establish a new physical frontier.
for tag in b_base_seed1505 b_adapt_uniform_seed0; do
  summary="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$summary" ]] || ! metric_at_least "$summary" accuracy .879001; then
    clean_artifact "$ARTIFACT_ROOT/$tag.ptz"
  fi
done
if [[ -f "$HISTORICAL_B_ARTIFACT" ]]; then
  clean_artifact "$ARTIFACT_ROOT/b_base_seed0.ptz"
fi

touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 16 COMPLETE"
