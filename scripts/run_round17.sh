#!/usr/bin/env bash
# Round 17: completion-gradient allocation crossed with real physical C headroom.
set -euo pipefail

GPU_IDS="${1:?usage: run_round17.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND17_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND17_HEARTBEAT_SECONDS:-600}"
ROUND="r17_fisher_physical"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r17"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r17"
SENSITIVITY_ROOT="$CHECKPOINT_ROOT/sensitivity"
ALLOCATION_ROOT="$CHECKPOINT_ROOT/allocations"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
ACTIVATION_CACHE="checkpoints/r15/sensitivity/seq_seed1501.pt"
FISHER_CACHE="$SENSITIVITY_ROOT/fisher_seed1701.pt"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 60 )); then
  echo "ROUND17_HEARTBEAT_SECONDS must be an integer >= 60" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$SENSITIVITY_ROOT" "$ALLOCATION_ROOT" \
  "$ARTIFACT_ROOT" "$RESTORE_ROOT"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

progress() {
  "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"
}
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }

run_heartbeat() {
  local label="$1"
  shift
  "$@" &
  local pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$HEARTBEAT_SECONDS"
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

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible intermediate: $target"
  fi
}
clean_artifact() {
  clean_path "$1"
  clean_path "$1.json"
  clean_path "$1.keep_ids.json"
}
metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" data="$4" limit="$5"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local lim=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$data" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

run_band() {
  local model="$1" tag="$2" task="$3"
  eval_sharded "${task}_n30" "$model" "${tag}_signal_n30_t32768_rp120" gate 30
  if ! metric_at_least "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" accuracy .80; then
    skip_stage "${task}_n100" "n=30 promotion floor failed"
    skip_stage "${task}_n560" "n=30 promotion floor failed"
    return
  fi
  eval_sharded "${task}_n100" "$model" "${tag}_gate_t32768_rp120" gate all
  if ! metric_at_least "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" accuracy .90; then
    skip_stage "${task}_n560" "n=100 promotion floor failed"
    return
  fi
  eval_sharded "${task}_n560" "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 17 is already complete"
  "$PYTHON" scripts/52_collect_round17.py
  progress show
  exit 0
fi

echo "ROUND 17 / PHASE 0: preflight and source audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 35 --recommended-free-disk-gb 55
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  run_heartbeat "rebuild short2500 source" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/09_brevity_sft.py --traces "$TRACES" --out "$SHORT_SOURCE" \
    --epochs 1 --batch-size 1 --grad-accum 16 --lr 5e-5 --lora-rank 16 \
    --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 --seed 6013 \
    --device cuda:0
fi
if [[ ! -f "$ACTIVATION_CACHE" ]]; then
  mkdir -p "$(dirname "$ACTIVATION_CACHE")"
  run_heartbeat "recapture seed-1501 activation moments" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 96 \
    --max-length 4096 --seed 1501 --position-region sequence \
    --completion-window 512 --device cuda:0 --out "$ACTIVATION_CACHE"
fi
complete_stage preflight

echo "ROUND 17 / PHASE 1: completion-loss Fisher capture"
start_stage fisher_capture
if [[ ! -f "$FISHER_CACHE" ]]; then
  run_heartbeat "capture completion-loss Fisher moments" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/51_capture_fisher_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 32 \
    --max-length 1024 --seed 1701 --device cuda:0 --out "$FISHER_CACHE"
fi
cp "$FISHER_CACHE.json" "$ROUND_DIR/live-fisher-capture.json"
complete_stage fisher_capture

build_allocation() {
  local tag="$1" objective="$2" budget="$3" cache="$4" task="$5"
  local out="$ALLOCATION_ROOT/$tag"
  start_stage "$task"
  if [[ ! -f "$out/block_adaptive_report.json" ]]; then
    clean_path "$out"
    run_heartbeat "allocate $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/33_build_block_adaptive_c.py --model "$SHORT_SOURCE" \
      --sensitivity-cache "$cache" --objective "$objective" --budget "$budget" \
      --row-block 64 --group-size 128 --device cuda:0 --report-only --out "$out"
  fi
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); objective=sys.argv[2]; assert r["objective"]==objective; assert r["row_block"]==64; assert r["total_bytes"]<=int(sys.argv[3]); assert r["sensitivity_tensors_used"]>=100; assert not objective.startswith("fisher") or r["output_sensitivity_tensors_used"]>=100' \
    "$out/block_adaptive_report.json" "$objective" "$budget"
  cp "$out/block_adaptive_report.json" "$ROUND_DIR/live-$tag-allocation.json"
  complete_stage "$task"
}

echo "ROUND 17 / PHASE 2: crossed physical allocations"
build_allocation c_act_b3359 activation 3359000000 "$ACTIVATION_CACHE" act3359_allocate
build_allocation c_fisher_b3350 fisher 3350000000 "$FISHER_CACHE" fisher3350_allocate
build_allocation c_fisher_b3359 fisher 3359000000 "$FISHER_CACHE" fisher3359_allocate
build_allocation c_fisher_sqrt_b3359 fisher_sqrt 3359000000 "$FISHER_CACHE" fisher_sqrt3359_allocate

build_and_run() {
  local tag="$1" task="$2"
  local allocation="$ALLOCATION_ROOT/$tag/block_adaptive_report.json"
  local artifact="$ARTIFACT_ROOT/$tag.pt"
  local restore="$RESTORE_ROOT/$tag"
  local expected
  expected="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_bytes"])' "$allocation")"
  start_stage "${task}_pack"
  if [[ ! -f "$artifact" ]]; then
    clean_artifact "$artifact"
    run_heartbeat "pack $tag" "$PYTHON" scripts/36_pack_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --allocation-report "$allocation" \
      --scale-normalization none --ceiling-bytes 3360000000 --out "$artifact"
  fi
  "$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$artifact" \
    --ceiling-bytes 3360000000 --expected-row-block 64 \
    --expected-tensor-bytes "$expected" --expected-scale-normalization none
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  if [[ ! -f "$restore/block_adaptive_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/37_restore_block_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --artifact "$artifact" --out "$restore"
  fi
  complete_stage "${task}_pack"
  run_band "$restore" "$tag" "$task"
  clean_path "$restore"
}

echo "ROUND 17 / PHASE 3: physical generation funnel"
build_and_run c_act_b3359 act3359
build_and_run c_fisher_b3350 fisher3350
build_and_run c_fisher_b3359 fisher3359
build_and_run c_fisher_sqrt_b3359 fisher_sqrt3359

echo "ROUND 17 / PHASE 4: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/52_collect_round17.py
complete_stage collect

BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r17_fisher_physical')
tags=('c_act_b3359','c_fisher_b3350','c_fisher_b3359','c_fisher_sqrt_b3359')
rows=[]
for tag in tags:
    path=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
    if path.is_file():
        rows.append((json.loads(path.read_text())['overall']['accuracy'], tag))
print(max(rows)[1] if rows and max(rows)[0] >= .932 else '')
PY
)"
for tag in c_act_b3359 c_fisher_b3350 c_fisher_b3359 c_fisher_sqrt_b3359; do
  if [[ "$tag" != "$BEST" ]]; then
    clean_artifact "$ARTIFACT_ROOT/$tag.pt"
  fi
done

touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 17 COMPLETE"
