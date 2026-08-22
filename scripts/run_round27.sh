#!/usr/bin/env bash
# Round 27: clean measurement/provenance reset; no new compression method.
set -euo pipefail

GPU_IDS="${1:?usage: run_round27.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND27_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND27_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND27_GPU_MEMORY_UTILIZATION:-0.50}"
ROUND="r27_measurement_reset"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r27"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SNAPSHOT_DIR="data/r27_reset"
PROVENANCE="$ROUND_DIR/live-provenance-lock.json"
RESTORE_ROOT="checkpoints/r27/restores"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
B_PACKAGE="checkpoints/r18/packages/b_postq_jsd_r8.json"
C_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"
B13_RESTORE="$RESTORE_ROOT/b_r13"
B18_RESTORE="$RESTORE_ROOT/b_r18_jsd"
C18_RESTORE="$RESTORE_ROOT/c_r18_tail"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND27_HEARTBEAT_SECONDS must be an integer >= 900" >&2
  exit 2
fi
"$PYTHON" -c 'import sys; v=float(sys.argv[1]); raise SystemExit(0 if .25<=v<=.90 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || {
    echo "ROUND27_GPU_MEMORY_UTILIZATION must be between 0.25 and 0.90" >&2
    exit 2
  }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORE_ROOT" "$SNAPSHOT_DIR"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 27 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="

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
  if (( interrupted )); then return 130; fi
  return "$status"
}

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible Round-27 restore: $target"
  fi
}

eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite_label="$5" keep="$6"
  shift 6
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local vocab=()
  [[ "$keep" == none ]] || vocab=(--vocab-keep-file "$keep")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$suite_label" \
    --examples-file "$snapshot" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    "${vocab[@]}" --round "$ROUND" --run-name "$tag" "$@"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

compare_runs() {
  local task="$1" left="$2" right="$3" label="$4" out="$5"
  start_stage "$task"
  "$PYTHON" scripts/96_compare_reset_runs.py \
    --left "$ROUND_DIR/$left/generations.jsonl" \
    --right "$ROUND_DIR/$right/generations.jsonl" \
    --label "$label" --out "$ROUND_DIR/$out"
  complete_stage "$task"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 27 is already complete"
  "$PYTHON" scripts/97_collect_round27.py
  progress show
  exit 0
fi

echo "ROUND 27 / PHASE 0: post-cleanup and environment audit"
start_stage cleanup_receipt
"$PYTHON" scripts/94_cleanup_reset.py --check
complete_stage cleanup_receipt
start_stage preflight
./scripts/setup_round27.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 40 --recommended-free-disk-gb 80
complete_stage preflight

echo "ROUND 27 / PHASE 1: immutable provenance and development snapshots"
start_stage provenance
run_heartbeat "resolve Hub revisions and freeze snapshots" \
  "$PYTHON" scripts/95_capture_reset_provenance.py \
    --source "$SHORT_SOURCE" --b-artifact "$B_ARTIFACT" --b-keep-ids "$B_KEEP_IDS" \
    --b-adapter "$B_ADAPTER" \
    --b-package "$B_PACKAGE" --c-artifact "$C_ARTIFACT" \
    --snapshot-dir "$SNAPSHOT_DIR" --out "$PROVENANCE"
complete_stage provenance

echo "ROUND 27 / PHASE 2: exact frontier reconstruction"
start_stage b13_restore
if [[ ! -f "$B13_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B13_RESTORE"
  run_heartbeat "restore exact R13 B" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token \
    --out "$B13_RESTORE"
fi
complete_stage b13_restore

start_stage b18_restore
if [[ ! -f "$B18_RESTORE/adapter_restore_report.json" ]]; then
  clean_path "$B18_RESTORE"
  run_heartbeat "apply exact R18 grouped-JSD adapter" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$B13_RESTORE" --adapter "$B_ADAPTER" --keep-ids "$B_KEEP_IDS" \
      --device cuda:0 --out "$B18_RESTORE"
fi
complete_stage b18_restore

start_stage c18_restore
if [[ ! -f "$C18_RESTORE/block_adaptive_restore.json" ]]; then
  clean_path "$C18_RESTORE"
  run_heartbeat "restore exact R18 C" "$PYTHON" scripts/37_restore_block_adaptive_c.py \
    --model "$SHORT_SOURCE" --artifact "$C_ARTIFACT" --out "$C18_RESTORE"
fi
complete_stage c18_restore

GATE="$SNAPSHOT_DIR/gate.jsonl"
CHECKPOINT="$SNAPSHOT_DIR/checkpoint.jsonl"
TERMINATION="$SNAPSHOT_DIR/termination_dev.jsonl"
CURRENT_EXPLICIT=(--max-new-tokens 32768 --temperature 0 --repetition-penalty 1.20 \
  --seed 2700 --stop-token-id 248044 --stop-token-id 248046)
CURRENT_IMPLICIT=(--max-new-tokens 32768 --temperature 0 --repetition-penalty 1.20 --seed 2700)
OFFICIAL_2701=(--max-new-tokens 65536 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --presence-penalty 1.5 --repetition-penalty 1.0 --seed 2701 \
  --stop-token-id 248044 --stop-token-id 248046)
OFFICIAL_2702=(--max-new-tokens 65536 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --presence-penalty 1.5 --repetition-penalty 1.0 --seed 2702 \
  --stop-token-id 248044 --stop-token-id 248046)

echo "ROUND 27 / PHASE 3: frozen current-protocol gate and exact replication"
eval_one bf16_gate_explicit "$SHORT_SOURCE" bf16_gate_explicit "$GATE" gate none "${CURRENT_EXPLICIT[@]}"
eval_one b13_gate_explicit "$B13_RESTORE" b13_gate_explicit "$GATE" gate "$B_KEEP_IDS" "${CURRENT_EXPLICIT[@]}"
eval_one b18_gate_explicit "$B18_RESTORE" b18_gate_explicit "$GATE" gate "$B_KEEP_IDS" "${CURRENT_EXPLICIT[@]}"
eval_one c18_gate_explicit "$C18_RESTORE" c18_gate_explicit "$GATE" gate none "${CURRENT_EXPLICIT[@]}"
eval_one b18_gate_repeat "$B18_RESTORE" b18_gate_explicit_repeat "$GATE" gate "$B_KEEP_IDS" "${CURRENT_EXPLICIT[@]}"
eval_one c18_gate_repeat "$C18_RESTORE" c18_gate_explicit_repeat "$GATE" gate none "${CURRENT_EXPLICIT[@]}"
compare_runs b18_repeat_compare b18_gate_explicit b18_gate_explicit_repeat \
  "R18-B deterministic replicate" live-b18-repeat-comparison.json
compare_runs c18_repeat_compare c18_gate_explicit c18_gate_explicit_repeat \
  "R18-C deterministic replicate" live-c18-repeat-comparison.json

echo "ROUND 27 / PHASE 4: explicit versus implicit Qwen stopping"
eval_one b18_gate_implicit "$B18_RESTORE" b18_gate_implicit "$GATE" gate "$B_KEEP_IDS" "${CURRENT_IMPLICIT[@]}"
eval_one c18_gate_implicit "$C18_RESTORE" c18_gate_implicit "$GATE" gate none "${CURRENT_IMPLICIT[@]}"
compare_runs b18_eos_compare b18_gate_explicit b18_gate_implicit \
  "R18-B explicit versus implicit stops" live-b18-eos-comparison.json
compare_runs c18_eos_compare c18_gate_explicit c18_gate_implicit \
  "R18-C explicit versus implicit stops" live-c18-eos-comparison.json

echo "ROUND 27 / PHASE 5: hard-termination cap sensitivity"
eval_one b18_term64 "$B18_RESTORE" b18_termination_t65536 "$TERMINATION" checkpoint \
  "$B_KEEP_IDS" --max-new-tokens 65536 --temperature 0 --repetition-penalty 1.20 \
  --seed 2700 --stop-token-id 248044 --stop-token-id 248046
eval_one c18_term64 "$C18_RESTORE" c18_termination_t65536 "$TERMINATION" checkpoint \
  none --max-new-tokens 65536 --temperature 0 --repetition-penalty 1.20 \
  --seed 2700 --stop-token-id 248044 --stop-token-id 248046

echo "ROUND 27 / PHASE 6: Qwen-style 65k sampled protocol, two seeds"
for spec in \
  "bf16|$SHORT_SOURCE|none" \
  "b13|$B13_RESTORE|$B_KEEP_IDS" \
  "b18|$B18_RESTORE|$B_KEEP_IDS" \
  "c18|$C18_RESTORE|none"; do
  IFS='|' read -r tag model keep <<<"$spec"
  eval_one "${tag}_official_s2701" "$model" "${tag}_official_s2701" \
    "$TERMINATION" checkpoint "$keep" "${OFFICIAL_2701[@]}"
done
for spec in \
  "bf16|$SHORT_SOURCE|none" \
  "b13|$B13_RESTORE|$B_KEEP_IDS" \
  "b18|$B18_RESTORE|$B_KEEP_IDS" \
  "c18|$C18_RESTORE|none"; do
  IFS='|' read -r tag model keep <<<"$spec"
  eval_one "${tag}_official_s2702" "$model" "${tag}_official_s2702" \
    "$TERMINATION" checkpoint "$keep" "${OFFICIAL_2702[@]}"
done

echo "ROUND 27 / PHASE 7: immutable matched checkpoint baselines"
eval_one bf16_checkpoint "$SHORT_SOURCE" bf16_checkpoint_explicit "$CHECKPOINT" checkpoint none "${CURRENT_EXPLICIT[@]}"
eval_one b13_checkpoint "$B13_RESTORE" b13_checkpoint_explicit "$CHECKPOINT" checkpoint "$B_KEEP_IDS" "${CURRENT_EXPLICIT[@]}"
eval_one b18_checkpoint "$B18_RESTORE" b18_checkpoint_explicit "$CHECKPOINT" checkpoint "$B_KEEP_IDS" "${CURRENT_EXPLICIT[@]}"
eval_one c18_checkpoint "$C18_RESTORE" c18_checkpoint_explicit "$CHECKPOINT" checkpoint none "${CURRENT_EXPLICIT[@]}"

echo "ROUND 27 / PHASE 8: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/97_collect_round27.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
clean_path "$RESTORE_ROOT"
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 27 COMPLETE"
