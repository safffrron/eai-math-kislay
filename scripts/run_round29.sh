#!/usr/bin/env bash
# Round 29: physicalize the post-exhaustion ASTC/sparsity/structure frontier.
set -euo pipefail

GPU_IDS="${1:?usage: run_round29.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND29_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND29_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND29_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r29_physical_frontier"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r29"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
SENSITIVITY="checkpoints/r29/activation_seq96.pt"
ARTIFACT_DIR="checkpoints/r29/artifacts"
RESTORE_DIR="checkpoints/r29/restores"
CODEC="$STATE_DIR/bin/round29_tile_rans"
RANS_ARTIFACT="$ARTIFACT_DIR/b_r13_tile_rans.bin"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(astc20 astc50 slim_r8 slim_r32 patch_r8 patch_r32 width_k7296 width_k6912)
export EAIMATH_LOG_DIR="$LOG_DIR"

if (( NUM_GPUS < 1 )); then echo "provide at least one physical GPU id" >&2; exit 2; fi
if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND29_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2
fi
"$PYTHON" -c 'import sys; v=float(sys.argv[1]); raise SystemExit(0 if .70<=v<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || {
    echo "ROUND29_GPU_MEMORY_UTILIZATION must be between 0.70 and 0.95" >&2; exit 2
  }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$ARTIFACT_DIR" "$RESTORE_DIR" "$(dirname "$SENSITIVITY")"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 29 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; one full-model builder per GPU; vLLM utilization=$GPU_MEMORY_UTILIZATION"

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
  trap 'kill -TERM "$pid" 2>/dev/null || true; pkill -TERM -P "$pid" 2>/dev/null || true' INT TERM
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

size_eligible() {
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get("size_eligible") else 1)' "$1"
}
selected() {
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in p.get("selected",[]) else 1)' "$1" "$2"
}

eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6" seed="$7"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then echo "[resume] evaluation exists: $tag"; complete_stage "$task"; return; fi
  local limit_args=(); [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$suite" --examples-file "$snapshot" \
    "${limit_args[@]}" --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --vocab-keep-file "$B_KEEP_IDS" --max-new-tokens 32768 --temperature 0 \
    --repetition-penalty 1.20 --seed "$seed" --stop-token-id 248044 --stop-token-id 248046 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 29 is already complete"; "$PYTHON" scripts/109_collect_round29.py; progress show; exit 0
fi

echo "ROUND 29 / PHASE 0: environment and immutable-frontier audit"
start_stage preflight
./scripts/setup_round29.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 140 --recommended-free-disk-gb 260
complete_stage preflight

echo "ROUND 29 / PHASE 1: shared train-only field and exact control"
start_stage sensitivity
if [[ ! -f "$SENSITIVITY" ]]; then
  run_heartbeat "96-trace activation field" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" \
    scripts/30_capture_sensitivity.py --model "$SOURCE" --traces "$TRACES" --out "$SENSITIVITY" \
    --num-samples 96 --max-length 4096 --seed 2901 --position-region sequence --device cuda:0
fi
complete_stage sensitivity
start_stage restore_r13
if [[ ! -f "$RESTORE_DIR/b_r13/artifact_restore.json" ]]; then
  clean_path "$RESTORE_DIR/b_r13"
  run_heartbeat "restore R13 control" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$RESTORE_DIR/b_r13"
fi
complete_stage restore_r13
eval_one r13_n30 "$RESTORE_DIR/b_r13" b_r13_n30 "$GATE" gate 30 2900

echo "ROUND 29 / PHASE 2: exact lossless tile codec"
start_stage tile_rans
if [[ ! -f "$ROUND_DIR/tile-rans-report.json" ]]; then
  clean_path "$RANS_ARTIFACT"
  run_heartbeat "tile-rANS exact round trip" "$PYTHON" scripts/107_tile_rans_codec.py \
    --artifact "$B_ARTIFACT" --codec "$CODEC" --out "$RANS_ARTIFACT" \
    --report "$ROUND_DIR/tile-rans-report.json"
fi
complete_stage tile_rans

echo "ROUND 29 / PHASE 3: eight physical codecs, one builder per GPU"
for wave_start in $(seq 0 "$NUM_GPUS" $((${#CANDIDATES[@]} - 1))); do
  pids=(); wave_candidates=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < ${#CANDIDATES[@]} )) || break
    candidate="${CANDIDATES[$index]}"; artifact="$ARTIFACT_DIR/b_${candidate}.ptz"
    if [[ -f "$artifact" && -f "$artifact.json" ]]; then complete_stage "build_$candidate"; continue; fi
    clean_path "$artifact"; clean_path "$artifact.json"
    start_stage "build_$candidate"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PYTHON" scripts/106_build_round29_candidate.py --candidate "$candidate" \
      --model "$SOURCE" --artifact "$B_ARTIFACT" --sensitivity "$SENSITIVITY" \
      --seed $((2900 + index)) --device cuda:0 --out "$artifact" \
      >"$LOG_DIR/build-$candidate.log" 2>&1 &
    pids+=($!); wave_candidates+=("$candidate")
  done
  if (( ${#pids[@]} )); then wait_group "physical build wave ${wave_start}" "${pids[@]}"; fi
  for candidate in "${wave_candidates[@]}"; do
    [[ -f "$ARTIFACT_DIR/b_${candidate}.ptz.json" ]] || { echo "physical build failed: $candidate" >&2; exit 1; }
    complete_stage "build_$candidate"
  done
done

echo "ROUND 29 / PHASE 4: exact restore and n=30 coherence"
for candidate in "${CANDIDATES[@]}"; do
  artifact="$ARTIFACT_DIR/b_${candidate}.ptz"; restore="$RESTORE_DIR/b_${candidate}"
  if ! size_eligible "$artifact.json"; then
    skip_stage "restore_$candidate" "physical artifact outside Bucket B"
    skip_stage "n30_$candidate" "physical artifact outside Bucket B"
    continue
  fi
  start_stage "restore_$candidate"
  if [[ ! -f "$restore/artifact_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $candidate" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SOURCE" --artifact "$artifact" --embedding-fill token --out "$restore"
  fi
  complete_stage "restore_$candidate"
  eval_one "n30_$candidate" "$restore" "b_${candidate}_n30" "$GATE" gate 30 2900
done
start_stage select_n30
"$PYTHON" scripts/108_select_round29.py --round-dir "$ROUND_DIR" --tier n30 --out "$ROUND_DIR/live-selection-n30.json"
complete_stage select_n30

echo "ROUND 29 / PHASE 5: repeated n=100 selection"
eval_one r13_n100_a "$RESTORE_DIR/b_r13" b_r13_n100_a "$GATE" gate 100 2901
eval_one r13_n100_b "$RESTORE_DIR/b_r13" b_r13_n100_b "$GATE" gate 100 2902
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do
    seed=2901; [[ "$suffix" == b ]] && seed=2902
    if selected "$ROUND_DIR/live-selection-n30.json" "$candidate"; then
      eval_one "n100_${candidate}_${suffix}" "$RESTORE_DIR/b_${candidate}" \
        "b_${candidate}_n100_${suffix}" "$GATE" gate 100 "$seed"
    else
      skip_stage "n100_${candidate}_${suffix}" "not in frozen n=30 top four"
    fi
  done
done
start_stage select_n100
"$PYTHON" scripts/108_select_round29.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"
complete_stage select_n100

echo "ROUND 29 / PHASE 6: repeated n=560 matched checkpoint"
eval_one r13_n560_a "$RESTORE_DIR/b_r13" b_r13_n560_a "$CHECKPOINT" checkpoint all 2901
eval_one r13_n560_b "$RESTORE_DIR/b_r13" b_r13_n560_b "$CHECKPOINT" checkpoint all 2902
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do
    seed=2901; [[ "$suffix" == b ]] && seed=2902
    if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then
      eval_one "n560_${candidate}_${suffix}" "$RESTORE_DIR/b_${candidate}" \
        "b_${candidate}_n560_${suffix}" "$CHECKPOINT" checkpoint all "$seed"
    else
      skip_stage "n560_${candidate}_${suffix}" "not in frozen repeated n=100 top two"
    fi
  done
done
start_stage select_n560
"$PYTHON" scripts/108_select_round29.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"
complete_stage select_n560

echo "ROUND 29 / PHASE 7: independent 65k termination diagnostic"
for candidate in "${CANDIDATES[@]}"; do
  task="term65_$candidate"; tag="b_${candidate}_term65"
  if ! selected "$ROUND_DIR/live-selection-n560.json" "$candidate"; then
    skip_stage "$task" "not the repeated checkpoint winner"; continue
  fi
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then complete_stage "$task"; continue; fi
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm \
    --model "$RESTORE_DIR/b_${candidate}" --datasets checkpoint --examples-file "$TERMINATION" \
    --batch-size 2 --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --vocab-keep-file "$B_KEEP_IDS" --max-new-tokens 65536 --temperature 0 \
    --repetition-penalty 1.20 --seed 2903 --stop-token-id 248044 --stop-token-id 248046 \
    --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
done

echo "ROUND 29 / PHASE 8: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/109_collect_round29.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
"$PYTHON" -c 'import pathlib,shutil; p=pathlib.Path("checkpoints/r29/restores"); shutil.rmtree(p) if p.exists() else None'
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 29 COMPLETE"
