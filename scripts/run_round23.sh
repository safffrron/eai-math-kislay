#!/usr/bin/env bash
# Round 23: matched Week-2 bake-off, frozen selection, holdout and evidence.
set -euo pipefail

GPU_IDS="${1:?usage: run_round23.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND23_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND23_HEARTBEAT_SECONDS:-1200}"
ROUND="r23_week2_checkpoint"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r23"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
RESTORE_ROOT="checkpoints/r23/restores"

SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
B_BASE_RESTORE="$RESTORE_ROOT/b_r13_base"
B_R18_RESTORE="$RESTORE_ROOT/b_r18_jsd"

C_R18_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"
C_R16_ARTIFACT="checkpoints/r16/artifacts/c_physical_raw_seed1501.pt"
C_R16_ALLOCATION="checkpoints/r16/source/c_seed1501_allocation/block_adaptive_report.json"
C_W01_ARTIFACT="checkpoints/week01_track1_40_block64.pt"
C_R18_RESTORE="$RESTORE_ROOT/c_r18_tail"
C_R16_RESTORE="$RESTORE_ROOT/c_r16_raw"
C_W01_RESTORE="$RESTORE_ROOT/c_w01_block64"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 600 )); then
  echo "ROUND23_HEARTBEAT_SECONDS must be an integer >= 600" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORE_ROOT" "$(dirname "$C_R16_ARTIFACT")"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 23 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }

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
  if (( interrupted )); then
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    return 130
  fi
  return "$status"
}

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible restored cache: $target"
  fi
}

eval_one() {
  local task="$1" model="$2" candidate="$3" tier="$4" keep="${5:-none}"
  local tag="${candidate}_${tier}_t32768_rp120"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local vocab=()
  [[ "$keep" == none ]] || vocab=(--vocab-keep-file "$keep")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$tier" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    "${vocab[@]}" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

restore_c() {
  local task="$1" artifact="$2" output="$3"
  start_stage "$task"
  if [[ ! -f "$output/block_adaptive_restore.json" ]]; then
    clean_path "$output"
    run_heartbeat "restore $(basename "$artifact")" \
      "$PYTHON" scripts/37_restore_block_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --artifact "$artifact" --out "$output"
  fi
  complete_stage "$task"
}

all_pre_evals_exist() {
  local candidate="$1"
  [[ -f "$ROUND_DIR/${candidate}_gate_t32768_rp120/summary.json" && \
     -f "$ROUND_DIR/${candidate}_checkpoint_t32768_rp120/summary.json" ]]
}

echo "ROUND 23 / PHASE 0: environment and retained representation audit"
if [[ ! -f "$PROGRESS_STATE" ]]; then
  "$PYTHON" scripts/49_round_progress.py init --state "$PROGRESS_STATE" --manifest "$PROGRESS_MANIFEST"
else
  progress show
fi
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 90
for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" "$C_R18_ARTIFACT" "$C_W01_ARTIFACT"; do
  if [[ ! -e "$required" ]]; then
    echo "ABORT: retained Week-2 prerequisite is missing: $required" >&2
    echo "Do not regenerate a historically different model under the same roster name." >&2
    exit 2
  fi
done
if [[ ! -f "$C_R16_ARTIFACT" && ! -f "$C_R16_ALLOCATION" ]]; then
  echo "ABORT: both the robust R16 artifact and its exact allocation map are missing." >&2
  echo "At least one must be retained; a historical score is not enough to rebuild its weights." >&2
  exit 2
fi
"$PYTHON" scripts/55_validate_adapter_representation.py \
  --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --adapter "$B_ADAPTER" \
  --ceiling-bytes 1682400000 --expected-rank 8 --out "$STATE_DIR/b_r18_package.json"
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_R18_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3359000000
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_W01_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3349966080
complete_stage preflight

echo "ROUND 23 / PHASE 1: recover the robust R16 physical comparator"
start_stage r16_artifact
if [[ ! -f "$C_R16_ARTIFACT" ]]; then
  clean_path "$C_R16_ARTIFACT"
  clean_path "$C_R16_ARTIFACT.json"
  run_heartbeat "repack exact R16 seed1501 allocation" \
    "$PYTHON" scripts/36_pack_block_adaptive_c.py --model "$SHORT_SOURCE" \
    --allocation-report "$C_R16_ALLOCATION" --scale-normalization none \
    --ceiling-bytes 3360000000 --out "$C_R16_ARTIFACT"
fi
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$C_R16_ARTIFACT" \
  --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes 3349982464
"$PYTHON" scripts/67_select_round23.py --physical-only
complete_stage r16_artifact

echo "ROUND 23 / PHASE 2: matched gate and checkpoint evaluations"
if ! all_pre_evals_exist b_r13_base || ! all_pre_evals_exist b_r18_jsd; then
  start_stage b_pre_restore
  if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
    clean_path "$B_BASE_RESTORE"
    run_heartbeat "restore canonical R13 B" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token \
      --out "$B_BASE_RESTORE"
  fi
  if [[ ! -f "$B_R18_RESTORE/adapter_restore_report.json" ]]; then
    clean_path "$B_R18_RESTORE"
    run_heartbeat "apply retained R18 grouped-JSD adapter" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$B_BASE_RESTORE" --adapter "$B_ADAPTER" --keep-ids "$B_KEEP_IDS" \
      --device cuda:0 --out "$B_R18_RESTORE"
  fi
  complete_stage b_pre_restore
else
  complete_stage b_pre_restore
fi
eval_one b_r13_gate "$B_BASE_RESTORE" b_r13_base gate "$B_KEEP_IDS"
eval_one b_r13_checkpoint "$B_BASE_RESTORE" b_r13_base checkpoint "$B_KEEP_IDS"
eval_one b_r18_gate "$B_R18_RESTORE" b_r18_jsd gate "$B_KEEP_IDS"
eval_one b_r18_checkpoint "$B_R18_RESTORE" b_r18_jsd checkpoint "$B_KEEP_IDS"
clean_path "$B_R18_RESTORE"
clean_path "$B_BASE_RESTORE"

run_c_pre() {
  local candidate="$1" artifact="$2" restore="$3" restore_task="$4" gate_task="$5" checkpoint_task="$6"
  if ! all_pre_evals_exist "$candidate"; then restore_c "$restore_task" "$artifact" "$restore"; else complete_stage "$restore_task"; fi
  eval_one "$gate_task" "$restore" "$candidate" gate
  eval_one "$checkpoint_task" "$restore" "$candidate" checkpoint
  clean_path "$restore"
}
run_c_pre c_r18_tail "$C_R18_ARTIFACT" "$C_R18_RESTORE" c_r18_restore c_r18_gate c_r18_checkpoint
run_c_pre c_r16_raw "$C_R16_ARTIFACT" "$C_R16_RESTORE" c_r16_restore c_r16_gate c_r16_checkpoint
run_c_pre c_w01_block64 "$C_W01_ARTIFACT" "$C_W01_RESTORE" c_w01_restore c_w01_gate c_w01_checkpoint

echo "ROUND 23 / PHASE 3: immutable selection precommit"
start_stage precommit
"$PYTHON" scripts/67_select_round23.py
complete_stage precommit

echo "ROUND 23 / PHASE 4: descriptive all-candidate holdout after selection"
if [[ ! -f "$ROUND_DIR/b_r13_base_holdout_t32768_rp120/summary.json" || \
      ! -f "$ROUND_DIR/b_r18_jsd_holdout_t32768_rp120/summary.json" ]]; then
  start_stage b_holdout_restore
  if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
    clean_path "$B_BASE_RESTORE"
    run_heartbeat "restore canonical R13 B for holdout" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token \
      --out "$B_BASE_RESTORE"
  fi
  if [[ ! -f "$B_R18_RESTORE/adapter_restore_report.json" ]]; then
    clean_path "$B_R18_RESTORE"
    run_heartbeat "apply retained R18 adapter for holdout" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$B_BASE_RESTORE" --adapter "$B_ADAPTER" --keep-ids "$B_KEEP_IDS" \
      --device cuda:0 --out "$B_R18_RESTORE"
  fi
  complete_stage b_holdout_restore
else
  complete_stage b_holdout_restore
fi
eval_one b_r13_holdout "$B_BASE_RESTORE" b_r13_base holdout "$B_KEEP_IDS"
eval_one b_r18_holdout "$B_R18_RESTORE" b_r18_jsd holdout "$B_KEEP_IDS"
clean_path "$B_R18_RESTORE"
clean_path "$B_BASE_RESTORE"

run_c_holdout() {
  local candidate="$1" artifact="$2" restore="$3" restore_task="$4" holdout_task="$5"
  if [[ ! -f "$ROUND_DIR/${candidate}_holdout_t32768_rp120/summary.json" ]]; then
    restore_c "$restore_task" "$artifact" "$restore"
  else
    complete_stage "$restore_task"
  fi
  eval_one "$holdout_task" "$restore" "$candidate" holdout
  clean_path "$restore"
}
run_c_holdout c_r18_tail "$C_R18_ARTIFACT" "$C_R18_RESTORE" c_r18_holdout_restore c_r18_holdout
run_c_holdout c_r16_raw "$C_R16_ARTIFACT" "$C_R16_RESTORE" c_r16_holdout_restore c_r16_holdout
run_c_holdout c_w01_block64 "$C_W01_ARTIFACT" "$C_W01_RESTORE" c_w01_holdout_restore c_w01_holdout

echo "ROUND 23 / PHASE 5: hashed evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/68_collect_round23.py
complete_stage collect
start_stage cleanup
clean_path "$RESTORE_ROOT"
complete_stage cleanup
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 23 COMPLETE"
