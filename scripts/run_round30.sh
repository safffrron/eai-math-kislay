#!/usr/bin/env bash
# Round 30: physically exact recovery of the coherent 7296-wide subnet.
set -euo pipefail

GPU_IDS="${1:?usage: run_round30.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND30_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND30_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND30_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r30_structured_recovery"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r30"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
R13="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$R13.keep_ids.json"
ROOT="checkpoints/r30"
BASELINES="$ROOT/baselines"
ARTIFACTS="$ROOT/artifacts"
RESTORES="$ROOT/restores"
TEACHER="$ROOT/teacher/topk256_t1_long4096.pt"
SENSITIVITY="$ROOT/activation_seq96.pt"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(code_kl code_mixed code_geometry continuous_jsd progressive_kl)
export EAIMATH_LOG_DIR="$LOG_DIR"

if (( NUM_GPUS < 1 )); then echo "provide at least one physical GPU id" >&2; exit 2; fi
if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND30_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2
fi
"$PYTHON" -c 'import sys; x=float(sys.argv[1]); raise SystemExit(0 if .70<=x<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || {
    echo "ROUND30_GPU_MEMORY_UTILIZATION must lie in [0.70, 0.95]" >&2; exit 2
  }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$BASELINES" "$ARTIFACTS" "$RESTORES" "$(dirname "$TEACHER")"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 30 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; independent training arms occupy one card each; vLLM=$GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }
clean_path() {
  "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else (p.unlink() if p.exists() else None)' "$1"
}
run_heartbeat() {
  local label="$1"; shift
  "$@" & local pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$HEARTBEAT_SECONDS"
      if kill -0 "$pid" 2>/dev/null; then echo "[heartbeat] still running: $label"; progress show; fi
    done
  ) & local monitor=$!
  trap 'pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true' INT TERM
  set +e; wait "$pid"; local status=$?; set -e
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
wait_group() {
  local label="$1"; shift; local pids=("$@") status=0
  (
    while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] still running: $label"; progress show; done
  ) & local monitor=$!
  trap 'for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true; done' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
selected() {
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in p.get("selected",[]) else 1)' "$1" "$2"
}
proxy_passes() {
  local candidate="$1" artifact="$ARTIFACTS/b_${candidate}.ptz"
  if [[ "$candidate" == progressive_kl ]]; then
    "$PYTHON" scripts/114_validate_round30.py --artifact "$artifact" \
      --keep-ids "$artifact.keep_ids.json" --expected-width 7296 --trained \
      --physical-key cumulative_physical --min-improvement 0 --allow-step-zero
  else
    "$PYTHON" scripts/114_validate_round30.py --artifact "$artifact" \
      --keep-ids "$artifact.keep_ids.json" --expected-width 7296 --trained
  fi
}
eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6" seed="$7"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then complete_stage "$task"; return; fi
  local limit_args=(); [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$suite" --examples-file "$snapshot" \
    "${limit_args[@]}" --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --vocab-keep-file "$KEEP_IDS" --max-new-tokens 32768 --temperature 0 \
    --repetition-penalty 1.20 --seed "$seed" --stop-token-id 248044 --stop-token-id 248046 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

train_one() {
  local candidate="$1" input_artifact="$2" input_restore="$3" mode="$4" objective="$5" seed="$6"
  shift 6
  local output="$ARTIFACTS/b_${candidate}.ptz"
  if [[ -f "$output" && -f "$output.json" ]]; then echo "[resume] trained $candidate"; return; fi
  clean_path "$output"; clean_path "$output.json"; clean_path "$output.keep_ids.json"
  "$PYTHON" scripts/112_train_round30_structured.py \
    --model "$input_restore" --artifact "$input_artifact" --keep-ids "$KEEP_IDS" \
    --teacher-cache "$TEACHER" --mode "$mode" --objective "$objective" \
    --rank 8 --radius 1 --epochs 3 --grad-accum 8 --validation-records 64 \
    --validation-every 40 --seed "$seed" --device cuda:0 --out "$output" "$@"
}

train_progressive() {
  local final="$ARTIFACTS/b_progressive_kl.ptz"
  [[ -f "$final" && -f "$final.json" ]] && { echo "[resume] trained progressive_kl"; return; }
  local work="$ROOT/progressive"
  mkdir -p "$work"
  local a8064="$work/w8064_trained.ptz" n7680="$work/w7680_from8064.ptz"
  local a7680="$work/w7680_trained.ptz" n7296="$work/w7296_from7680.ptz"
  local r7680="$work/restore_w7680" r7296="$work/restore_w7296"
  if [[ ! -f "$a8064" || ! -f "$a8064.json" ]]; then
    clean_path "$a8064"; clean_path "$a8064.json"; clean_path "$a8064.keep_ids.json"
    "$PYTHON" scripts/112_train_round30_structured.py --model "$RESTORES/width8064" \
      --artifact "$BASELINES/width8064.ptz" --keep-ids "$KEEP_IDS" --teacher-cache "$TEACHER" \
      --mode exact --objective kl --rank 8 --radius 1 --epochs 1 --grad-accum 8 \
      --validation-records 64 --validation-every 40 --seed 3005 --device cuda:0 --out "$a8064"
  fi
  if [[ ! -f "$n7680" || ! -f "$n7680.json" ]]; then
    clean_path "$n7680"; clean_path "$n7680.json"; clean_path "$n7680.keep_ids.json"
    "$PYTHON" scripts/113_narrow_round30_artifact.py --wider "$a8064" \
      --narrow-baseline "$BASELINES/width7680.ptz" --keep-ids "$KEEP_IDS" --out "$n7680"
  fi
  if [[ ! -f "$r7680/artifact_restore.json" ]]; then
    clean_path "$r7680"
    "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" --artifact "$n7680" \
      --embedding-fill token --out "$r7680"
  fi
  if [[ ! -f "$a7680" || ! -f "$a7680.json" ]]; then
    clean_path "$a7680"; clean_path "$a7680.json"; clean_path "$a7680.keep_ids.json"
    "$PYTHON" scripts/112_train_round30_structured.py --model "$r7680" \
      --artifact "$n7680" --keep-ids "$KEEP_IDS" --teacher-cache "$TEACHER" \
      --mode exact --objective kl --rank 8 --radius 1 --epochs 1 --grad-accum 8 \
      --validation-records 64 --validation-every 40 --seed 3006 --device cuda:0 --out "$a7680"
  fi
  if [[ ! -f "$n7296" || ! -f "$n7296.json" ]]; then
    clean_path "$n7296"; clean_path "$n7296.json"; clean_path "$n7296.keep_ids.json"
    "$PYTHON" scripts/113_narrow_round30_artifact.py --wider "$a7680" \
      --narrow-baseline "$BASELINES/width7296.ptz" --keep-ids "$KEEP_IDS" --out "$n7296"
  fi
  if [[ ! -f "$r7296/artifact_restore.json" ]]; then
    clean_path "$r7296"
    "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" --artifact "$n7296" \
      --embedding-fill token --out "$r7296"
  fi
  clean_path "$final"; clean_path "$final.json"; clean_path "$final.keep_ids.json"
  "$PYTHON" scripts/112_train_round30_structured.py --model "$r7296" \
    --artifact "$n7296" --keep-ids "$KEEP_IDS" --teacher-cache "$TEACHER" \
    --mode exact --objective kl --rank 8 --radius 1 --epochs 2 --grad-accum 8 \
    --validation-records 64 --validation-every 40 --seed 3007 --device cuda:0 --out "$final"
  "$PYTHON" scripts/117_finalize_round30_progressive.py \
    --baseline "$BASELINES/width7296.ptz" --artifact "$final"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 30 already complete"; "$PYTHON" scripts/116_collect_round30.py; progress show; exit 0
fi

echo "ROUND 30 / PHASE 0: environment and immutable-source audit"
start_stage preflight
./scripts/setup_round30.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 160 --recommended-free-disk-gb 320
complete_stage preflight

echo "ROUND 30 / PHASE 1: shared activation ranking and long-trace teacher"
start_stage sensitivity
if [[ ! -f "$SENSITIVITY" ]]; then
  run_heartbeat "Round-30 activation ranking" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/30_capture_sensitivity.py --model "$SOURCE" --traces "$TRACES" --out "$SENSITIVITY" \
    --num-samples 96 --max-length 4096 --seed 2901 --position-region sequence --device cuda:0
fi
complete_stage sensitivity
start_stage teacher
if [[ ! -f "$TEACHER" || ! -f "$TEACHER.json" ]]; then
  [[ -f "$TEACHER" && ! -f "$TEACHER.json" ]] && clean_path "$TEACHER"
  run_heartbeat "top-256 tau-1 long-trace teacher cache" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/111_cache_round30_teacher.py --model "$SOURCE" --traces "$TRACES" \
    --keep-ids "$KEEP_IDS" --out "$TEACHER" --max-trace-tokens 32768 --max-length 4096 \
    --top-k 256 --temperature 1 --hidden-layers 8 16 24 32 --hidden-positions 32 --device cuda:0
fi
cp "$TEACHER.json" "$ROUND_DIR/live-teacher-cache.json"
complete_stage teacher

echo "ROUND 30 / PHASE 2: three exactly nested width baselines"
WIDTHS=(7296 7680 8064)
for wave_start in $(seq 0 "$NUM_GPUS" 2); do
  pids=(); widths=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 3 )) || break
    width="${WIDTHS[$index]}"; output="$BASELINES/width${width}.ptz"
    if [[ -f "$output" && -f "$output.json" ]]; then complete_stage "build_width${width}"; continue; fi
    clean_path "$output"; clean_path "$output.json"; clean_path "$output.keep_ids.json"
    start_stage "build_width${width}"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/110_build_round30_width.py \
      --model "$SOURCE" --base-artifact "$R13" --keep-ids "$KEEP_IDS" \
      --sensitivity "$SENSITIVITY" --width "$width" --device cuda:0 --out "$output" \
      >"$LOG_DIR/build-width${width}.log" 2>&1 &
    pids+=($!); widths+=("$width")
  done
  (( ${#pids[@]} )) && wait_group "nested width build wave" "${pids[@]}"
  for width in "${widths[@]}"; do
    oversize=(); [[ "$width" == 7296 ]] || oversize=(--allow-oversize)
    "$PYTHON" scripts/114_validate_round30.py --artifact "$BASELINES/width${width}.ptz" \
      --keep-ids "$BASELINES/width${width}.ptz.keep_ids.json" --expected-width "$width" \
      "${oversize[@]}"
    complete_stage "build_width${width}"
  done
done

echo "ROUND 30 / PHASE 3: exact BF16 restores"
start_stage restore_r13
if [[ ! -f "$RESTORES/r13/artifact_restore.json" ]]; then clean_path "$RESTORES/r13"; \
  run_heartbeat "restore R13" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" \
    --artifact "$R13" --embedding-fill token --out "$RESTORES/r13"; fi
complete_stage restore_r13
for width in "${WIDTHS[@]}"; do
  start_stage "restore_width${width}"
  if [[ ! -f "$RESTORES/width${width}/artifact_restore.json" ]]; then
    clean_path "$RESTORES/width${width}"
    run_heartbeat "restore width $width" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SOURCE" --artifact "$BASELINES/width${width}.ptz" \
      --embedding-fill token --out "$RESTORES/width${width}"
  fi
  complete_stage "restore_width${width}"
done

echo "ROUND 30 / PHASE 4: five physical recovery arms"
SPECS=(
  "code_kl|exact|kl|3001|--lr|5e-4"
  "code_mixed|exact|mixed|3002|--lr|5e-4|--hard-alpha|0.05"
  "code_geometry|exact|geometry|3003|--lr|5e-4|--geometry-alpha|0.15"
  "continuous_jsd|continuous|jsd|3004|--lr|1e-4"
  "progressive_kl|progressive|kl|3005"
)
for wave_start in $(seq 0 "$NUM_GPUS" 4); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 5 )) || break
    IFS='|' read -ra fields <<<"${SPECS[$index]}"
    candidate="${fields[0]}"; mode="${fields[1]}"; objective="${fields[2]}"; seed="${fields[3]}"
    start_stage "train_${candidate}"; gpu="${GPU_ARRAY[$offset]}"
    if [[ "$candidate" == progressive_kl ]]; then
      CUDA_VISIBLE_DEVICES="$gpu" train_progressive >"$LOG_DIR/train-${candidate}.log" 2>&1 &
    else
      extras=("${fields[@]:4}")
      CUDA_VISIBLE_DEVICES="$gpu" train_one "$candidate" "$BASELINES/width7296.ptz" \
        "$RESTORES/width7296" "$mode" "$objective" "$seed" "${extras[@]}" \
        >"$LOG_DIR/train-${candidate}.log" 2>&1 &
    fi
    pids+=($!); active+=("$candidate")
  done
  wait_group "structured recovery training wave" "${pids[@]}"
  for candidate in "${active[@]}"; do
    [[ -f "$ARTIFACTS/b_${candidate}.ptz.json" ]] || { echo "training failed: $candidate" >&2; exit 1; }
    complete_stage "train_${candidate}"
  done
done

echo "ROUND 30 / PHASE 5: frozen proxy gate, restore, and n=30 coherence"
for candidate in "${CANDIDATES[@]}"; do
  if ! proxy_passes "$candidate"; then
    echo "[proxy reject] $candidate"
    skip_stage "restore_${candidate}" "held-out improvement/code-motion gate failed"
    skip_stage "n30_${candidate}" "held-out improvement/code-motion gate failed"
    continue
  fi
  start_stage "restore_${candidate}"
  if [[ ! -f "$RESTORES/$candidate/artifact_restore.json" ]]; then
    clean_path "$RESTORES/$candidate"
    run_heartbeat "restore $candidate" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SOURCE" --artifact "$ARTIFACTS/b_${candidate}.ptz" \
      --embedding-fill token --out "$RESTORES/$candidate"
  fi
  complete_stage "restore_${candidate}"
  eval_one "n30_${candidate}" "$RESTORES/$candidate" "b_${candidate}_n30" "$GATE" gate 30 3000
done
start_stage select_n30
"$PYTHON" scripts/115_select_round30.py --round-dir "$ROUND_DIR" --tier n30 \
  --out "$ROUND_DIR/live-selection-n30.json"
complete_stage select_n30

echo "ROUND 30 / PHASE 6: repeated n=100 causal selection"
for control in r13 width7296; do
  for suffix in a b; do seed=3001; [[ "$suffix" == b ]] && seed=3002
    eval_one "${control}_n100_${suffix}" "$RESTORES/$control" "b_${control}_n100_${suffix}" \
      "$GATE" gate 100 "$seed"
  done
done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3001; [[ "$suffix" == b ]] && seed=3002
    if selected "$ROUND_DIR/live-selection-n30.json" "$candidate"; then
      eval_one "n100_${candidate}_${suffix}" "$RESTORES/$candidate" \
        "b_${candidate}_n100_${suffix}" "$GATE" gate 100 "$seed"
    else
      skip_stage "n100_${candidate}_${suffix}" "not in frozen n=30 top three"
    fi
  done
done
start_stage select_n100
"$PYTHON" scripts/115_select_round30.py --round-dir "$ROUND_DIR" --tier n100 \
  --out "$ROUND_DIR/live-selection-n100.json"
complete_stage select_n100

echo "ROUND 30 / PHASE 7: repeated n=560 matched controls"
for control in r13 width7296; do
  for suffix in a b; do seed=3001; [[ "$suffix" == b ]] && seed=3002
    eval_one "${control}_n560_${suffix}" "$RESTORES/$control" "b_${control}_n560_${suffix}" \
      "$CHECKPOINT" checkpoint all "$seed"
  done
done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3001; [[ "$suffix" == b ]] && seed=3002
    if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then
      eval_one "n560_${candidate}_${suffix}" "$RESTORES/$candidate" \
        "b_${candidate}_n560_${suffix}" "$CHECKPOINT" checkpoint all "$seed"
    else
      skip_stage "n560_${candidate}_${suffix}" "not in frozen repeated n=100 top two"
    fi
  done
done
start_stage select_n560
"$PYTHON" scripts/115_select_round30.py --round-dir "$ROUND_DIR" --tier n560 \
  --out "$ROUND_DIR/live-selection-n560.json"
complete_stage select_n560

echo "ROUND 30 / PHASE 8: independent 65k termination diagnostic"
for candidate in "${CANDIDATES[@]}"; do
  task="term65_${candidate}"; tag="b_${candidate}_term65"
  if ! selected "$ROUND_DIR/live-selection-n560.json" "$candidate"; then
    skip_stage "$task" "not the repeated checkpoint winner"; continue
  fi
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then complete_stage "$task"; continue; fi
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm \
    --model "$RESTORES/$candidate" --datasets checkpoint --examples-file "$TERMINATION" \
    --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --vocab-keep-file "$KEEP_IDS" --max-new-tokens 65536 --temperature 0 \
    --repetition-penalty 1.20 --seed 3003 --stop-token-id 248044 --stop-token-id 248046 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
done

echo "ROUND 30 / PHASE 9: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/116_collect_round30.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
clean_path "$RESTORES"
clean_path "$ROOT/progressive/restore_w7680"
clean_path "$ROOT/progressive/restore_w7296"
clean_path "$TEACHER"; clean_path "$TEACHER.json"
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 30 COMPLETE"
