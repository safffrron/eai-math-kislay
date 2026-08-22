#!/usr/bin/env bash
# Round 26: exact physical promotion of the final two known Bucket-A leaves.
set -euo pipefail

GPU_IDS="${1:?usage: run_round26.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND26_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND26_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND26_GPU_MEMORY_UTILIZATION:-0.50}"
ROUND="r26_final_promotions"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r26"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r26"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
SHARED="$CHECKPOINT_ROOT/shared/predictor_vocab.pt"
SENSITIVITY="$CHECKPOINT_ROOT/shared/seq_seed2601.pt"
FIELDS="$CHECKPOINT_ROOT/shared/fields_seed2602.pt"
TREE_CACHE="$CHECKPOINT_ROOT/shared/bounded_qwen_cache.pt"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
SELECTION="$ROUND_DIR/live-selection.json"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND26_HEARTBEAT_SECONDS must be an integer >= 900" >&2
  exit 2
fi
"$PYTHON" -c 'import sys; value=float(sys.argv[1]); raise SystemExit(0 if 0.25 <= value <= 0.90 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || {
    echo "ROUND26_GPU_MEMORY_UTILIZATION must be between 0.25 and 0.90" >&2
    exit 2
  }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$ARTIFACT_ROOT" "$RESTORE_ROOT" \
  "$CHECKPOINT_ROOT/shared"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 26 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "Round 26 vLLM GPU-memory reservation: $GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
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
  local interrupted=0
  heartbeat_interrupt() {
    interrupted=1
    echo "[interrupt] stopping active stage: $label (pid $pid)" >&2
    kill "$monitor" 2>/dev/null || true
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  }
  trap 'heartbeat_interrupt' INT TERM
  set +e
  wait "$pid"
  local status=$?
  set -e
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  if (( interrupted )); then return 130; fi
  return "$status"
}

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible intermediate: $target"
  fi
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" dataset="$4" limit="$5"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local lim=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$dataset" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --vocab-keep-file "$B_KEEP_IDS" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

metric_passes() {
  local path="$1" min_accuracy="$2" min_parse="$3"
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(r["accuracy"])>=float(sys.argv[2]) and float(r["parse_rate"])>=float(sys.argv[3]) else 1)' "$path" "$min_accuracy" "$min_parse"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 26 is already complete"
  "$PYTHON" scripts/93_collect_round26.py
  progress show
  exit 0
fi

echo "ROUND 26 / PHASE 0: environment and retained-source audit"
start_stage preflight
./scripts/setup_round26.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 160 --recommended-free-disk-gb 260
complete_stage preflight

echo "ROUND 26 / PHASE 1: shared representation and held-out bridge"
start_stage shared
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-r26-shared-v1" and p.get("keep_ids") is not None and p.get("embedding_predictor") else 1)' "$SHARED" 2>/dev/null; then
  clean_path "$SHARED"
  clean_path "$SHARED.json"
  run_heartbeat "extract retained predictor and vocabulary" \
    "$PYTHON" scripts/87_prepare_round26_shared.py --artifact "$B_ARTIFACT" --out "$SHARED"
fi
complete_stage shared

start_stage sensitivity
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-sensitivity-v1" and len(p.get("second_moments",{}))>=200 else 1)' "$SENSITIVITY" 2>/dev/null; then
  clean_path "$SENSITIVITY"
  clean_path "$SENSITIVITY.json"
  run_heartbeat "capture Round26 all-linear activation moments" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
      --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 96 \
      --max-length 4096 --seed 2601 --position-region sequence \
      --device cuda:0 --out "$SENSITIVITY"
fi
complete_stage sensitivity

start_stage fields
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-r24-fields-v1" and p.get("modules") and p.get("inputs") else 1)' "$FIELDS" 2>/dev/null; then
  clean_path "$FIELDS"
  clean_path "$FIELDS.json"
  run_heartbeat "capture independent promotion activation fields" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/73_capture_round24_fields.py \
      --model "$SHORT_SOURCE" --traces "$TRACES" --out "$FIELDS" \
      --num-samples 16 --max-length 1536 --positions-per-module 1024 \
      --seed 2602 --device cuda:0
fi
complete_stage fields

start_stage tree_cache
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-tree-exhaustion-cache-v1" and p.get("rows") else 1)' "$TREE_CACHE" 2>/dev/null; then
  clean_path "$TREE_CACHE"
  clean_path "$TREE_CACHE.json"
  run_heartbeat "build bounded held-out promotion cache" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/83_capture_tree_exhaustion.py \
      --model "$SHORT_SOURCE" --fields "$FIELDS" --keep-ids "$B_KEEP_IDS" \
      --device cuda:0 --out "$TREE_CACHE"
fi
complete_stage tree_cache

start_stage bridge
if [[ ! -f "$ROUND_DIR/live-bridge.json" ]]; then
  run_heartbeat "A-compatible held-out bridge" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/91_probe_round26_bridge.py \
      --cache "$TREE_CACHE" --device cuda:0 --seed 2601 \
      --out "$ROUND_DIR/live-bridge.json"
fi
complete_stage bridge

echo "ROUND 26 / PHASE 2: five unconditional physical A artifacts"
# tag|task|kind|seed
CANDIDATES=(
  "a_scalar_control|control|scalar_control|2600"
  "a_butterfly_uniform|bfly_u|butterfly_uniform|2601"
  "a_butterfly_activation|bfly_a|butterfly_activation|2602"
  "a_sparse_magnitude|sparse_m|sparse_magnitude|2603"
  "a_sparse_activation|sparse_a|sparse_activation|2604"
)

run_candidate() {
  local tag="$1" task="$2" kind="$3" seed="$4"
  local artifact="$ARTIFACT_ROOT/$tag.pta"
  local restore="$RESTORE_ROOT/$tag"
  local n12="$ROUND_DIR/${tag}_signal_n12_t32768_rp120/summary.json"
  local n30="$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json"
  local gate="$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json"

  # A terminal evaluation result makes reconstruction unnecessary on resume.
  # This avoids repeatedly materialising 8-GB BF16 models after an unrelated
  # GPU-contention failure later in the round.
  if [[ -f "$gate" ]]; then
    echo "[resume] terminal n=100 result exists: $tag"
    complete_stage "${task}_build"
    complete_stage "${task}_restore"
    complete_stage "${task}_n12"
    complete_stage "${task}_n30"
    complete_stage "${task}_gate"
    clean_path "$restore"
    return
  fi
  if [[ -f "$n30" ]] && ! metric_passes "$n30" 0.10 0.70; then
    echo "[resume] terminal n=30 rejection exists: $tag"
    complete_stage "${task}_build"
    complete_stage "${task}_restore"
    complete_stage "${task}_n12"
    complete_stage "${task}_n30"
    skip_stage "${task}_gate" "existing n=30 accuracy/parse gate failed"
    clean_path "$restore"
    return
  fi
  if [[ -f "$n12" ]] && ! metric_passes "$n12" 0.083 0.50; then
    echo "[resume] terminal n=12 rejection exists: $tag"
    complete_stage "${task}_build"
    complete_stage "${task}_restore"
    complete_stage "${task}_n12"
    skip_stage "${task}_n30" "existing n=12 nonzero-correctness/parse gate failed"
    skip_stage "${task}_gate" "existing n=12 nonzero-correctness/parse gate failed"
    clean_path "$restore"
    return
  fi
  start_stage "${task}_build"
  if ! "$PYTHON" scripts/89_validate_round26_artifact.py \
      --artifact "$artifact" --expected-kind "$kind" --deep >/dev/null 2>&1; then
    clean_path "$artifact"
    clean_path "$artifact.json"
    clean_path "$restore"
    run_heartbeat "build $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/88_build_round26_candidate.py --model "$SHORT_SOURCE" \
        --kind "$kind" --shared "$SHARED" --sensitivity-cache "$SENSITIVITY" \
        --device cuda:0 --group-size 256 --outliers 8 --butterfly-steps 24 \
        --seed "$seed" --out "$artifact"
  fi
  complete_stage "${task}_build"

  start_stage "${task}_restore"
  "$PYTHON" scripts/89_validate_round26_artifact.py \
    --artifact "$artifact" --expected-kind "$kind" --deep
  if [[ ! -f "$restore/promotion_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/90_restore_round26_artifact.py \
      --model "$SHORT_SOURCE" --artifact "$artifact" --out "$restore"
  fi
  complete_stage "${task}_restore"

  eval_sharded "${task}_n12" "$restore" "${tag}_signal_n12_t32768_rp120" gate 12
  if metric_passes "$ROUND_DIR/${tag}_signal_n12_t32768_rp120/summary.json" 0.083 0.50; then
    eval_sharded "${task}_n30" "$restore" "${tag}_signal_n30_t32768_rp120" gate 30
    if metric_passes "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" 0.10 0.70; then
      eval_sharded "${task}_gate" "$restore" "${tag}_gate_t32768_rp120" gate all
    else
      skip_stage "${task}_gate" "n=30 accuracy/parse gate failed"
    fi
  else
    skip_stage "${task}_n30" "n=12 nonzero-correctness/parse gate failed"
    skip_stage "${task}_gate" "n=12 nonzero-correctness/parse gate failed"
  fi
  clean_path "$restore"
}

for spec in "${CANDIDATES[@]}"; do
  IFS='|' read -r tag task kind seed <<<"$spec"
  run_candidate "$tag" "$task" "$kind" "$seed"
done

echo "ROUND 26 / PHASE 3: conditional interaction"
butterfly_alive=0
sparse_alive=0
for tag in a_butterfly_uniform a_butterfly_activation; do
  path="$ROUND_DIR/${tag}_signal_n12_t32768_rp120/summary.json"
  if [[ -f "$path" ]] && metric_passes "$path" 0.083 0.50; then butterfly_alive=1; fi
done
for tag in a_sparse_magnitude a_sparse_activation; do
  path="$ROUND_DIR/${tag}_signal_n12_t32768_rp120/summary.json"
  if [[ -f "$path" ]] && metric_passes "$path" 0.083 0.50; then sparse_alive=1; fi
done
if (( butterfly_alive && sparse_alive )); then
  run_candidate a_hybrid_activation hybrid hybrid_activation 2605
else
  skip_stage hybrid_build "both families did not attain nonzero n=12 correctness"
  skip_stage hybrid_restore "conditional artifact not built"
  skip_stage hybrid_n12 "conditional artifact not built"
  skip_stage hybrid_n30 "conditional artifact not built"
  skip_stage hybrid_gate "conditional artifact not built"
fi

echo "ROUND 26 / PHASE 4: frozen survivor and checkpoint"
start_stage selection
"$PYTHON" scripts/92_select_round26.py --round-dir "$ROUND_DIR" --out "$SELECTION"
complete_stage selection
WINNER="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("selected") or "")' "$SELECTION")"
WINNER_ROW_GATE=0
if [[ -n "$WINNER" && -f "$ROUND_DIR/${WINNER}_gate_t32768_rp120/summary.json" ]]; then
  if metric_passes "$ROUND_DIR/${WINNER}_gate_t32768_rp120/summary.json" 0.30 0.70; then
    WINNER_ROW_GATE=1
  fi
fi
if (( WINNER_ROW_GATE )); then
  start_stage winner_restore
  WINNER_RESTORE="$RESTORE_ROOT/winner_$WINNER"
  if [[ ! -f "$WINNER_RESTORE/promotion_restore.json" ]]; then
    clean_path "$WINNER_RESTORE"
    run_heartbeat "restore frozen Round26 winner" \
      "$PYTHON" scripts/90_restore_round26_artifact.py --model "$SHORT_SOURCE" \
        --artifact "$ARTIFACT_ROOT/$WINNER.pta" --out "$WINNER_RESTORE"
  fi
  complete_stage winner_restore
  eval_sharded winner_checkpoint "$WINNER_RESTORE" \
    "${WINNER}_checkpoint_t32768_rp120" checkpoint all
else
  skip_stage winner_restore "no n=100 candidate reached the .30 checkpoint floor"
  skip_stage winner_checkpoint "no n=100 candidate reached the .30 checkpoint floor"
fi

echo "ROUND 26 / PHASE 5: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/93_collect_round26.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
clean_path "$RESTORE_ROOT"
clean_path "$TREE_CACHE"
clean_path "$TREE_CACHE.json"
for tag in a_scalar_control a_butterfly_uniform a_butterfly_activation \
  a_sparse_magnitude a_sparse_activation a_hybrid_activation; do
  if [[ "$tag" != "$WINNER" ]] || (( ! WINNER_ROW_GATE )); then
    clean_path "$ARTIFACT_ROOT/$tag.pta"
  fi
done
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 26 COMPLETE"
