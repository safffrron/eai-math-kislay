#!/usr/bin/env bash
# Round 32: independent replication and reliability-aware identity OPD.
set -euo pipefail

GPU_IDS="${1:?usage: run_round32.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND32_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND32_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND32_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r32_reliability_opd"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r32"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
R13="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$R13.keep_ids.json"
R31_ADAPTER="checkpoints/r31/adapters/gkd_identity_rkl"
ROOT="checkpoints/r32"
RESTORES="$ROOT/restores"
ADAPTERS="$ROOT/adapters"
PACKAGES="$ROOT/packages"
TEACHER="$ROOT/teacher"
SNAPSHOT="$ROOT/rollout-problems.jsonl"
SNAPSHOT_REPORT="$ROOT/rollout-problems.json"
RESCUE_GENERATIONS="$ROOT/rescue-generations.jsonl"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(rep_identity_384 scale_identity_685 iw_identity_685 late_identity_685 fire_identity_685 rescue_identity_685 refresh_identity_685)
CONTROLS=(r13 r31_identity)
export EAIMATH_LOG_DIR="$LOG_DIR"

(( NUM_GPUS >= 1 )) || { echo "provide at least one physical GPU id" >&2; exit 2; }
[[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] && (( HEARTBEAT_SECONDS >= 900 )) || {
  echo "ROUND32_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2; }
"$PYTHON" -c 'import sys; x=float(sys.argv[1]); raise SystemExit(0 if .70<=x<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || { echo "ROUND32_GPU_MEMORY_UTILIZATION must lie in [0.70, 0.95]" >&2; exit 2; }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORES" "$ADAPTERS" "$PACKAGES" "$TEACHER"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 32 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; independent arms use one GPU each; vLLM=$GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }
clean_path() { "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else (p.unlink() if p.exists() else None)' "$1"; }
run_heartbeat() {
  local label="$1"; shift; "$@" & local pid=$!
  ( while kill -0 "$pid" 2>/dev/null; do sleep "$HEARTBEAT_SECONDS"; if kill -0 "$pid" 2>/dev/null; then echo "[heartbeat] still running: $label"; progress show; fi; done ) & local monitor=$!
  trap 'pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true' INT TERM
  set +e; wait "$pid"; local status=$?; set -e; trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
wait_group() {
  local label="$1"; shift; local pids=("$@") status=0
  ( while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] still running: $label"; progress show; done ) & local monitor=$!
  trap 'for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true; done' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM; kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
selected() { "$PYTHON" -c 'import json,sys; x=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in x.get("selected",[]) else 1)' "$1" "$2"; }

eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6" seed="$7" max_tokens="${8:-32768}"
  if [[ -f "$ROUND_DIR/$tag/summary.json" && -f "$ROUND_DIR/$tag/generations.jsonl" ]]; then complete_stage "$task"; return; fi
  local limit_args=(); [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$suite" --examples-file "$snapshot" "${limit_args[@]}" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$KEEP_IDS" \
    --max-new-tokens "$max_tokens" --temperature 0 --repetition-penalty 1.20 --seed "$seed" \
    --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

rollout_one() {
  local task="$1" model="$2" tag="$3" seed="$4"
  if [[ -f "$ROUND_DIR/$tag/summary.json" && -f "$ROUND_DIR/$tag/generations.jsonl" ]]; then complete_stage "$task"; return; fi
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets gate --examples-file "$SNAPSHOT" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$KEEP_IDS" \
    --max-new-tokens 8192 --temperature 1 --top-p 1 --top-k -1 --repetition-penalty 1 \
    --seed "$seed" --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

cache_build() {
  local profile="$1" generations="$2"
  "$PYTHON" scripts/119_cache_round31_onpolicy.py --model "$SOURCE" --examples "$SNAPSHOT" \
    --generations "$generations" --keep-ids "$KEEP_IDS" --profile identity \
    --out "$TEACHER/$profile.pt" --max-length 4096 --max-response-tokens 3072 \
    --max-positions 1024 --top-k 256 --temperature 1 --reliability-metadata --device cuda:0
}

train_one() {
  local candidate="$1" cache="$2" max_records="$3" weighting="$4" filter_fraction="$5" lr="$6" seed="$7" init="${8:-}"
  local out="$ADAPTERS/$candidate"
  [[ -f "$out/training_report.json" ]] && { echo "[resume] trained $candidate"; return; }
  clean_path "$out"
  local init_args=(); [[ -n "$init" ]] && init_args=(--init-adapter "$init")
  local max_args=(); [[ "$max_records" != 0 ]] && max_args=(--max-records "$max_records")
  local validation=64; [[ "$max_records" == 384 ]] && validation=32
  "$PYTHON" scripts/120_train_round31_onpolicy.py --model "$RESTORES/r13" \
    --teacher-cache "$cache" --adapter-out "$out" --objective reverse_kl \
    --epochs 1 --grad-accum 16 --lr "$lr" --lora-rank 8 --lora-alpha 16 \
    --validation-records "$validation" --validation-every 4 --validation-seed 3299 \
    --seed "$seed" --record-seed 3201 --weighting "$weighting" --weight-gamma 0.5 \
    --filter-fraction "$filter_fraction" --report-format eaimath-round32-reliability-adapter-v1 \
    --run-label r32 --device cuda:0 "${max_args[@]}" "${init_args[@]}"
}

package_restore() {
  local candidate="$1" task_package="package_$1" task_restore="restore_$1"
  start_stage "$task_package"
  "$PYTHON" scripts/55_validate_adapter_representation.py --base-artifact "$R13" \
    --keep-ids "$KEEP_IDS" --adapter "$ADAPTERS/$candidate" --ceiling-bytes 1682400000 \
    --expected-rank 8 --out "$PACKAGES/$candidate.json"
  complete_stage "$task_package"; start_stage "$task_restore"
  if [[ ! -f "$RESTORES/$candidate/adapter_restore_report.json" ]]; then
    clean_path "$RESTORES/$candidate"
    run_heartbeat "apply adapter $candidate" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$RESTORES/r13" --adapter "$ADAPTERS/$candidate" --keep-ids "$KEEP_IDS" \
      --out "$RESTORES/$candidate" --device cpu
  fi
  complete_stage "$task_restore"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 32 already complete"; "$PYTHON" scripts/125_collect_round32.py; progress show; exit 0
fi

echo "ROUND 32 / PHASE 0: environment and two retained controls"
start_stage preflight; ./scripts/setup_round32.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" --min-free-disk-gb 260 --recommended-free-disk-gb 520
complete_stage preflight
start_stage restore_r13
if [[ ! -f "$RESTORES/r13/artifact_restore.json" ]]; then
  clean_path "$RESTORES/r13"
  run_heartbeat "restore R13" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" --artifact "$R13" --embedding-fill token --out "$RESTORES/r13"
fi
complete_stage restore_r13
start_stage restore_r31_identity
if [[ ! -f "$RESTORES/r31_identity/adapter_restore_report.json" ]]; then
  clean_path "$RESTORES/r31_identity"
  run_heartbeat "apply frozen Round-31 identity adapter" "$PYTHON" scripts/56_apply_adapter.py \
    --model "$RESTORES/r13" --adapter "$R31_ADAPTER" --keep-ids "$KEEP_IDS" \
    --out "$RESTORES/r31_identity" --device cpu
fi
complete_stage restore_r31_identity

echo "ROUND 32 / PHASE 1: independent all-trace on-policy populations"
start_stage snapshot
if [[ ! -f "$SNAPSHOT" || ! -f "$SNAPSHOT_REPORT" ]]; then
  clean_path "$SNAPSHOT"; clean_path "$SNAPSHOT_REPORT"
  "$PYTHON" scripts/118_prepare_round31_rollouts.py --traces "$TRACES" --out "$SNAPSHOT" \
    --report "$SNAPSHOT_REPORT" --num-problems 685 --seed 3201 --id-prefix r32-train \
    --format-name eaimath-r32-rollout-snapshot-v1
fi
complete_stage snapshot
rollout_one rollout_base "$RESTORES/r13" student_rollout_base 3201
rollout_one rollout_r31_identity "$RESTORES/r31_identity" student_rollout_r31_identity 3202
rollout_one rollout_teacher "$SOURCE" teacher_rollout_base 3203

echo "ROUND 32 / PHASE 2: rescue mixture and reliability caches"
start_stage rescue_mix
if [[ ! -f "$RESCUE_GENERATIONS" || ! -f "$ROUND_DIR/rescue-mixture.json" ]]; then
  clean_path "$RESCUE_GENERATIONS"; clean_path "$ROUND_DIR/rescue-mixture.json"
  "$PYTHON" scripts/123_build_round32_rescue.py \
    --student "$ROUND_DIR/student_rollout_base/generations.jsonl" \
    --teacher "$ROUND_DIR/teacher_rollout_base/generations.jsonl" \
    --out "$RESCUE_GENERATIONS" --report "$ROUND_DIR/rescue-mixture.json"
fi
complete_stage rescue_mix
CACHE_CASES=(
  "base|$ROUND_DIR/student_rollout_base/generations.jsonl"
  "refresh|$ROUND_DIR/student_rollout_r31_identity/generations.jsonl"
  "rescue|$RESCUE_GENERATIONS"
)
for ((wave_start=0; wave_start<3; wave_start+=NUM_GPUS)); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 3 )) || break
    IFS='|' read -r profile generations <<<"${CACHE_CASES[$index]}"
    if [[ -f "$TEACHER/$profile.pt" && -f "$TEACHER/$profile.pt.json" ]]; then complete_stage "cache_$profile"; continue; fi
    clean_path "$TEACHER/$profile.pt"; clean_path "$TEACHER/$profile.pt.json"
    start_stage "cache_$profile"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" cache_build "$profile" "$generations" >"$LOG_DIR/cache-$profile.log" 2>&1 &
    pids+=($!); active+=("$profile")
  done
  (( ${#pids[@]} )) && wait_group "Round-32 reliability-cache wave" "${pids[@]}"
  for profile in "${active[@]}"; do
    [[ -f "$TEACHER/$profile.pt" && -f "$TEACHER/$profile.pt.json" ]] || { echo "cache failed: $profile" >&2; exit 1; }
    cp "$TEACHER/$profile.pt.json" "$ROUND_DIR/teacher-$profile.json"
    complete_stage "cache_$profile"
  done
done

echo "ROUND 32 / PHASE 3: replication, reliability, rescue, and identity refresh"
SPECS=(
  "rep_identity_384|base|384|uniform|0|5e-6|3201|"
  "scale_identity_685|base|0|uniform|0|5e-6|3202|"
  "iw_identity_685|base|0|iw_prefix|0|5e-6|3203|"
  "late_identity_685|base|0|late_position|0|5e-6|3204|"
  "fire_identity_685|base|0|fire_entropy|0.25|5e-6|3205|"
  "rescue_identity_685|rescue|0|uniform|0|5e-6|3206|"
  "refresh_identity_685|refresh|0|uniform|0|1e-6|3207|$R31_ADAPTER"
)
for ((wave_start=0; wave_start<7; wave_start+=NUM_GPUS)); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 7 )) || break
    IFS='|' read -r candidate cache max_records weighting filter_fraction lr seed init <<<"${SPECS[$index]}"
    start_stage "train_$candidate"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" train_one "$candidate" "$TEACHER/$cache.pt" "$max_records" \
      "$weighting" "$filter_fraction" "$lr" "$seed" "$init" >"$LOG_DIR/train-$candidate.log" 2>&1 &
    pids+=($!); active+=("$candidate")
  done
  (( ${#pids[@]} )) && wait_group "Round-32 training wave" "${pids[@]}"
  for candidate in "${active[@]}"; do
    [[ -f "$ADAPTERS/$candidate/training_report.json" ]] || { echo "training failed: $candidate" >&2; exit 1; }
    complete_stage "train_$candidate"
  done
done

echo "ROUND 32 / PHASE 4: physical accounting and n=30 screen"
eval_one n30_r13 "$RESTORES/r13" b_r13_n30 "$GATE" gate 30 3200
eval_one n30_r31_identity "$RESTORES/r31_identity" b_r31_identity_n30 "$GATE" gate 30 3200
for candidate in "${CANDIDATES[@]}"; do
  package_restore "$candidate"
  eval_one "n30_$candidate" "$RESTORES/$candidate" "b_${candidate}_n30" "$GATE" gate 30 3200
done
start_stage select_n30; "$PYTHON" scripts/124_select_round32.py --round-dir "$ROUND_DIR" --tier n30 --out "$ROUND_DIR/live-selection-n30.json"; complete_stage select_n30

echo "ROUND 32 / PHASE 5: repeated n=100 promotion"
for control in "${CONTROLS[@]}"; do
  for suffix in a b; do seed=3201; [[ "$suffix" == b ]] && seed=3202
    eval_one "${control}_n100_$suffix" "$RESTORES/$control" "b_${control}_n100_$suffix" "$GATE" gate 100 "$seed"
  done
done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3201; [[ "$suffix" == b ]] && seed=3202
    if selected "$ROUND_DIR/live-selection-n30.json" "$candidate"; then
      eval_one "n100_${candidate}_$suffix" "$RESTORES/$candidate" "b_${candidate}_n100_$suffix" "$GATE" gate 100 "$seed"
    else skip_stage "n100_${candidate}_$suffix" "not in frozen n=30 top four or forced replication"; fi
  done
done
start_stage select_n100; "$PYTHON" scripts/124_select_round32.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"; complete_stage select_n100

echo "ROUND 32 / PHASE 6: repeated n=560 frontier decision"
for control in "${CONTROLS[@]}"; do
  for suffix in a b; do seed=3201; [[ "$suffix" == b ]] && seed=3202
    eval_one "${control}_n560_$suffix" "$RESTORES/$control" "b_${control}_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed"
  done
done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3201; [[ "$suffix" == b ]] && seed=3202
    if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then
      eval_one "n560_${candidate}_$suffix" "$RESTORES/$candidate" "b_${candidate}_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed"
    else skip_stage "n560_${candidate}_$suffix" "not in frozen n=100 top two or forced replication"; fi
  done
done
start_stage select_n560; "$PYTHON" scripts/124_select_round32.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"; complete_stage select_n560

echo "ROUND 32 / PHASE 7: matched 65k hard-tail evidence"
eval_one term65_r13 "$RESTORES/r13" b_r13_term65 "$TERMINATION" checkpoint all 3203 65536
eval_one term65_r31_identity "$RESTORES/r31_identity" b_r31_identity_term65 "$TERMINATION" checkpoint all 3203 65536
winner="$($PYTHON -c 'import json; print(json.load(open("experiments/rounds/r32_reliability_opd/live-selection-n560.json"))["selected"][0])')"
for candidate in "${CANDIDATES[@]}"; do
  if [[ "$candidate" == "$winner" || "$candidate" == rep_identity_384 ]]; then
    eval_one "term65_$candidate" "$RESTORES/$candidate" "b_${candidate}_term65" "$TERMINATION" checkpoint all 3203 65536
  else skip_stage "term65_$candidate" "neither final winner nor mandatory exact replication"; fi
done

echo "ROUND 32 / PHASE 8: evidence and bounded cleanup"
start_stage collect; "$PYTHON" scripts/125_collect_round32.py | tee "$ROUND_DIR/final-evidence.txt"; complete_stage collect
start_stage cleanup
clean_path "$RESTORES"; for cache in "$TEACHER"/*.pt; do [[ -e "$cache" ]] && clean_path "$cache"; done
touch "$STATE_DIR/round.complete"; complete_stage cleanup; progress show
echo "ROUND 32 COMPLETE"
