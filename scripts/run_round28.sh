#!/usr/bin/env bash
# Round 28: post-reset breadth portfolio plus exact-grid all-matrix QAD.
set -euo pipefail

GPU_IDS="${1:?usage: run_round28.sh <gpu-ids, e.g. 1,2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND28_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND28_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND28_GPU_MEMORY_UTILIZATION:-0.90}"
QAD_STEPS="${ROUND28_QAD_STEPS:-48}"
ROUND="r28_global_frontier"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r28"
QAD_DIR="$STATE_DIR/qad"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
ARTIFACT_DIR="checkpoints/r28/artifacts"
RESTORE_DIR="checkpoints/r28/restores"
SENSITIVITY="checkpoints/r28/activation_seq96.pt"
FISHER="checkpoints/r28/fisher_completion48.pt"
FIELDS="checkpoints/r28/representative_fields.pt"
BREADTH_CACHE="checkpoints/r28/breadth_cache.pt"
TEACHER_CACHE="checkpoints/r28/teacher_top128_l1024.pt"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
LOCAL_MODES=(scale ste fourier fourier_scale)
GLOBAL_MODES=(global_ste global_ste_conf global_fourier global_fourier_conf)
MODES=(scale ste fourier fourier_scale global_ste global_ste_conf global_fourier global_fourier_conf)
FAMILIES=(superweight lift_binary schur_residual astc_6x6 fpt_signed slim_2of4 structured_prune tile_entropy)
export EAIMATH_LOG_DIR="$LOG_DIR"

if (( NUM_GPUS < 1 )); then echo "provide at least one physical GPU id" >&2; exit 2; fi
if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND28_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2
fi
"$PYTHON" -c 'import sys; v=float(sys.argv[1]); raise SystemExit(0 if .50<=v<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || {
    echo "ROUND28_GPU_MEMORY_UTILIZATION must be between 0.50 and 0.95" >&2; exit 2
  }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$QAD_DIR" "$ARTIFACT_DIR" "$RESTORE_DIR" "$ROUND_DIR/breadth"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 28 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; 4 concurrent QAD lanes/GPU; vLLM utilization=$GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }

run_heartbeat() {
  local label="$1"; shift
  "$@" & local pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$HEARTBEAT_SECONDS"
      if kill -0 "$pid" 2>/dev/null; then echo "[heartbeat] still running: $label"; progress show; fi
    done
  ) & local monitor=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; pkill -TERM -P "$pid" 2>/dev/null || true' INT TERM
  set +e; wait "$pid"; local status=$?; set -e
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}

wait_group() {
  local label="$1"; shift
  local pids=("$@") status=0
  group_interrupt() {
    echo "[interrupt] stopping ${#pids[@]} processes in: $label" >&2
    kill "$monitor" 2>/dev/null || true
    for active_pid in "${pids[@]}"; do
      pkill -TERM -P "$active_pid" 2>/dev/null || true
      kill -TERM "$active_pid" 2>/dev/null || true
    done
  }
  (
    while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] still running: $label"; progress show; done
  ) & local monitor=$!
  trap 'group_interrupt' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}

exists_selected() {
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in p.get("selected",[]) else 1)' "$1" "$2"
}

size_eligible() {
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get("size_eligible") else 1)' "$1"
}

eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then echo "[resume] evaluation exists: $tag"; complete_stage "$task"; return; fi
  local limit_args=() vocab_args=()
  [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  vocab_args=(--vocab-keep-file "$B_KEEP_IDS")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$suite" --examples-file "$snapshot" \
    "${limit_args[@]}" --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    "${vocab_args[@]}" --max-new-tokens 32768 --temperature 0 \
    --repetition-penalty 1.20 --seed 2800 --stop-token-id 248044 --stop-token-id 248046 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 28 is already complete"; "$PYTHON" scripts/104_collect_round28.py; progress show; exit 0
fi

echo "ROUND 28 / PHASE 0: environment and retained-frontier audit"
start_stage preflight
./scripts/setup_round28.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 120 --recommended-free-disk-gb 300
complete_stage preflight

echo "ROUND 28 / PHASE 1: train-only shared fields"
start_stage sensitivity
if [[ ! -f "$SENSITIVITY" ]]; then
  run_heartbeat "96-trace activation field" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/30_capture_sensitivity.py --model "$SOURCE" --traces "$TRACES" --out "$SENSITIVITY" \
    --num-samples 96 --max-length 4096 --seed 2801 --position-region sequence --device cuda:0
fi
complete_stage sensitivity
start_stage fisher
if [[ ! -f "$FISHER" ]]; then
  run_heartbeat "48-trace completion Fisher" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/51_capture_fisher_sensitivity.py --model "$SOURCE" --traces "$TRACES" --out "$FISHER" \
    --num-samples 48 --max-length 1536 --seed 2802 --loss-region completion --device cuda:0
fi
complete_stage fisher
start_stage fields
if [[ ! -f "$FIELDS" ]]; then
  run_heartbeat "representative held-out fields" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/73_capture_round24_fields.py --model "$SOURCE" --traces "$TRACES" --out "$FIELDS" \
    --num-samples 24 --max-length 2048 --positions-per-module 2048 --seed 2803 --device cuda:0
fi
complete_stage fields
start_stage breadth_cache
if [[ ! -f "$BREADTH_CACHE" ]]; then
  run_heartbeat "real-Qwen breadth cache" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/83_capture_tree_exhaustion.py --model "$SOURCE" --fields "$FIELDS" \
    --keep-ids "$B_KEEP_IDS" --out "$BREADTH_CACHE" --device cuda:0
fi
complete_stage breadth_cache
start_stage teacher_cache
if [[ ! -f "$TEACHER_CACHE" ]]; then
  run_heartbeat "BF16 grouped-distribution teacher cache" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/53_cache_teacher_topk.py --model "$SOURCE" --traces "$TRACES" \
    --keep-ids "$B_KEEP_IDS" --out "$TEACHER_CACHE" --max-trace-tokens 2500 \
    --max-length 1024 --top-k 128 --temperature 2.0 --device cuda:0
fi
complete_stage teacher_cache

echo "ROUND 28 / PHASE 2: mostly-breadth frontier screens"
breadth_pids=()
for index in "${!FAMILIES[@]}"; do
  family="${FAMILIES[$index]}"; report="$ROUND_DIR/breadth/$family.json"; task="breadth_$family"
  if [[ -f "$report" ]]; then complete_stage "$task"; continue; fi
  gpu="${GPU_ARRAY[$((index % NUM_GPUS))]}"; start_stage "$task"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/100_probe_round28_frontier.py \
    --family "$family" --cache "$BREADTH_CACHE" --artifact "$B_ARTIFACT" \
    --out "$report" --device cuda:0 >"$LOG_DIR/breadth-$family.log" 2>&1 &
  breadth_pids+=($!)
done
if (( ${#breadth_pids[@]} )); then wait_group "parallel breadth screens" "${breadth_pids[@]}"; fi
for family in "${FAMILIES[@]}"; do
  [[ -f "$ROUND_DIR/breadth/$family.json" ]] || { echo "breadth screen failed: $family" >&2; exit 1; }
  complete_stage "breadth_$family"
done

echo "ROUND 28 / PHASE 3: four concurrent exact-grid QAD lanes per GPU"
qad_pids=()
for mode in "${LOCAL_MODES[@]}"; do start_stage "qad_$mode"; done
for mode in "${LOCAL_MODES[@]}"; do
  for index in "${!GPU_ARRAY[@]}"; do
    gpu="${GPU_ARRAY[$index]}"; shard="$QAD_DIR/${mode}_shard${index}of${NUM_GPUS}.pt"
    [[ -f "$shard" ]] && continue
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PYTHON" scripts/101_train_round28_qad_shard.py \
      --model "$SOURCE" --artifact "$B_ARTIFACT" --sensitivity "$SENSITIVITY" --fisher "$FISHER" \
      --mode "$mode" --num-shards "$NUM_GPUS" --shard-index "$index" --steps "$QAD_STEPS" \
      --device cuda:0 --out "$shard" >"$LOG_DIR/qad-${mode}-shard${index}.log" 2>&1 &
    qad_pids+=($!)
  done
done
if (( ${#qad_pids[@]} )); then wait_group "all-matrix QAD portfolio" "${qad_pids[@]}"; fi
for mode in "${LOCAL_MODES[@]}"; do
  for index in "${!GPU_ARRAY[@]}"; do [[ -f "$QAD_DIR/${mode}_shard${index}of${NUM_GPUS}.pt" ]] || { echo "QAD shard failed: $mode $index" >&2; exit 1; }; done
  complete_stage "qad_$mode"
done

echo "ROUND 28 / PHASE 4: physical merge, actual-byte charge, exact restore"
for mode in "${LOCAL_MODES[@]}"; do
  artifact="$ARTIFACT_DIR/b_qad_${mode}.ptz"; start_stage "merge_$mode"
  if [[ ! -f "$artifact" ]]; then
    shard_args=(); for index in "${!GPU_ARRAY[@]}"; do shard_args+=(--shard "$QAD_DIR/${mode}_shard${index}of${NUM_GPUS}.pt"); done
    run_heartbeat "pack $mode physical artifact" "$PYTHON" scripts/102_merge_round28_qad.py \
      --artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --mode "$mode" \
      "${shard_args[@]}" --out "$artifact"
  fi
  complete_stage "merge_$mode"
done

start_stage restore_r13
if [[ ! -f "$RESTORE_DIR/b_r13/artifact_restore.json" ]]; then
  "$PYTHON" -c 'import pathlib,shutil; p=pathlib.Path("checkpoints/r28/restores/b_r13"); shutil.rmtree(p) if p.exists() else None'
  run_heartbeat "restore R13 control" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$RESTORE_DIR/b_r13"
fi
complete_stage restore_r13

echo "ROUND 28 / PHASE 3B: full-grid sequence-level distillation"
for mode in "${GLOBAL_MODES[@]}"; do start_stage "qad_$mode"; done
global_specs=(
  "global_ste|ste|uniform|2811"
  "global_ste_conf|ste|confident|2812"
  "global_fourier|fourier|uniform|2813"
  "global_fourier_conf|fourier|confident|2814"
)
for wave_start in $(seq 0 "$NUM_GPUS" $((${#global_specs[@]} - 1))); do
  global_pids=(); wave_modes=()
  for offset in "${!GPU_ARRAY[@]}"; do
    spec_index=$((wave_start + offset)); (( spec_index < ${#global_specs[@]} )) || break
    IFS='|' read -r mode estimator profile seed <<<"${global_specs[$spec_index]}"
    artifact="$ARTIFACT_DIR/b_qad_${mode}.ptz"
    if [[ -f "$artifact" ]]; then continue; fi
    gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PYTHON" scripts/105_train_round28_global_qad.py --model "$RESTORE_DIR/b_r13" \
      --artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --teacher-cache "$TEACHER_CACHE" \
      --estimator "$estimator" --position-profile "$profile" --epochs 2 --grad-accum 16 \
      --step-size 0.04 --validation-records 24 --seed "$seed" --device cuda:0 --out "$artifact" \
      >"$LOG_DIR/qad-${mode}.log" 2>&1 &
    global_pids+=($!); wave_modes+=("$mode")
  done
  if (( ${#global_pids[@]} )); then wait_group "full-grid global QAD wave" "${global_pids[@]}"; fi
done
for mode in "${GLOBAL_MODES[@]}"; do
  [[ -f "$ARTIFACT_DIR/b_qad_${mode}.ptz" ]] || { echo "global QAD failed: $mode" >&2; exit 1; }
  complete_stage "qad_$mode"
done
for mode in "${MODES[@]}"; do
  artifact="$ARTIFACT_DIR/b_qad_${mode}.ptz"; restore="$RESTORE_DIR/b_qad_${mode}"; task="restore_$mode"
  if ! size_eligible "$artifact.json"; then skip_stage "$task" "physical artifact outside Bucket B"; continue; fi
  start_stage "$task"
  if [[ ! -f "$restore/artifact_restore.json" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.exists() else None' "$restore"
    run_heartbeat "restore $mode QAD" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SOURCE" --artifact "$artifact" --embedding-fill token --out "$restore"
  fi
  complete_stage "$task"
done

echo "ROUND 28 / PHASE 5: coherence and repeated n=100 funnel"
for mode in "${MODES[@]}"; do
  artifact="$ARTIFACT_DIR/b_qad_${mode}.ptz"
  if size_eligible "$artifact.json"; then eval_one "n30_$mode" "$RESTORE_DIR/b_qad_${mode}" "b_qad_${mode}_n30" "$GATE" gate 30
  else skip_stage "n30_$mode" "size rejected"; fi
done
start_stage select_n30
"$PYTHON" scripts/103_select_round28.py --round-dir "$ROUND_DIR" --tier n30 --out "$ROUND_DIR/live-selection-n30.json"
complete_stage select_n30

eval_one r13_n100_a "$RESTORE_DIR/b_r13" b_r13_n100_a "$GATE" gate 100
eval_one r13_n100_b "$RESTORE_DIR/b_r13" b_r13_n100_b "$GATE" gate 100
for mode in "${MODES[@]}"; do
  for suffix in a b; do
    if exists_selected "$ROUND_DIR/live-selection-n30.json" "$mode"; then
      eval_one "n100_${mode}_${suffix}" "$RESTORE_DIR/b_qad_${mode}" "b_qad_${mode}_n100_${suffix}" "$GATE" gate 100
    else skip_stage "n100_${mode}_${suffix}" "failed frozen n=30 coherence gate"; fi
  done
done
start_stage select_n100
"$PYTHON" scripts/103_select_round28.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"
complete_stage select_n100

echo "ROUND 28 / PHASE 6: repeated frozen checkpoint comparison"
eval_one r13_n560_a "$RESTORE_DIR/b_r13" b_r13_n560_a "$CHECKPOINT" checkpoint all
eval_one r13_n560_b "$RESTORE_DIR/b_r13" b_r13_n560_b "$CHECKPOINT" checkpoint all
for mode in "${MODES[@]}"; do
  for suffix in a b; do
    if exists_selected "$ROUND_DIR/live-selection-n100.json" "$mode"; then
      eval_one "n560_${mode}_${suffix}" "$RESTORE_DIR/b_qad_${mode}" "b_qad_${mode}_n560_${suffix}" "$CHECKPOINT" checkpoint all
    else skip_stage "n560_${mode}_${suffix}" "not in frozen top two after repeated n=100"; fi
  done
done
start_stage select_n560
"$PYTHON" scripts/103_select_round28.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"
complete_stage select_n560

echo "ROUND 28 / PHASE 7: separate 65k termination diagnostic"
for mode in "${MODES[@]}"; do
  if exists_selected "$ROUND_DIR/live-selection-n560.json" "$mode"; then
    task="term65_$mode"; tag="b_qad_${mode}_term65"
    if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then complete_stage "$task"; continue; fi
    start_stage "$task"
    run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm \
      --model "$RESTORE_DIR/b_qad_${mode}" --datasets checkpoint --examples-file "$TERMINATION" \
      --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
      --vocab-keep-file "$B_KEEP_IDS" --max-new-tokens 65536 --temperature 0 \
      --repetition-penalty 1.20 --seed 2800 --stop-token-id 248044 --stop-token-id 248046 \
      --round "$ROUND" --run-name "$tag"
    "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
    complete_stage "$task"
  else skip_stage "term65_$mode" "not the repeated checkpoint winner"; fi
done

echo "ROUND 28 / PHASE 8: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/104_collect_round28.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
"$PYTHON" -c 'import pathlib,shutil; [shutil.rmtree(p) for p in map(pathlib.Path,["checkpoints/r28/restores",".work/r28/qad"]) if p.exists()]'
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 28 COMPLETE"
