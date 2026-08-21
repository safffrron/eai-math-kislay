#!/usr/bin/env bash
# Round 24: exhaust changed-premise literature transfers before novel training.
set -euo pipefail

GPU_IDS="${1:?usage: run_round24.sh <gpu-ids, e.g. 1,2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND24_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND24_HEARTBEAT_SECONDS:-1800}"
ROUND="r24_frontier_closure"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r24"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE_ROOT="$STATE_DIR/sources"
REPORT_ROOT="$ROUND_DIR/family-reports"
CHECKPOINT_ROOT="checkpoints/r24"
FIELD_ROOT="$CHECKPOINT_ROOT/fields"
CANDIDATE_ROOT="$CHECKPOINT_ROOT/candidates"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
FIELDS="$FIELD_ROOT/shared_fields.pt"
FISHER="checkpoints/r17/sensitivity/fisher_seed1701.pt"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
C_ARTIFACT="checkpoints/r18/artifacts/c_nested_tail.pt"
B_BASE_RESTORE="$RESTORE_ROOT/b_base"
B_INCUMBENT_RESTORE="$RESTORE_ROOT/b_r18"
C_INCUMBENT_RESTORE="$RESTORE_ROOT/c_r18"
SELECTION="$ROUND_DIR/live-promotion-freeze.json"
FAMILIES=(twla nanoquant kronq trellis externd recurrent predictive)
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND24_HEARTBEAT_SECONDS must be an integer >= 900" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$REPORT_ROOT" "$FIELD_ROOT" \
  "$CANDIDATE_ROOT" "$RESTORE_ROOT"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 24 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="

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
  if (( interrupted )); then
    for _ in 1 2 3 4 5; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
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
    echo "deleted reproducible expanded cache: $target"
  fi
}

metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" dataset="$4" limit="$5" keep="${6:-none}"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local lim=() vocab=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  [[ "$keep" == none ]] || vocab=(--vocab-keep-file "$keep")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$dataset" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    "${vocab[@]}" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

selected_for() {
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("selected",{}).get(sys.argv[2],""))' "$SELECTION" "$1"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 24 is already complete"
  "$PYTHON" scripts/78_collect_round24.py
  progress show
  exit 0
fi

echo "ROUND 24 / PHASE 0: environment and retained-state audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 90 --recommended-free-disk-gb 180
for required in "$SHORT_SOURCE/config.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_ADAPTER/adapter_config.json" "$C_ARTIFACT" "$PROGRESS_MANIFEST"; do
  [[ -e "$required" ]] || { echo "ABORT: missing retained prerequisite: $required" >&2; exit 2; }
done
for source in twla nanoquant kronq quip_sharp; do
  [[ -d "$SOURCE_ROOT/$source/.git" ]] || {
    echo "ABORT: pinned source $source is absent; run ./scripts/setup_round24.sh" >&2
    exit 2
  }
done
complete_stage preflight

echo "ROUND 24 / PHASE 1: pinned-source and shared-field audit"
start_stage source_audit
"$PYTHON" scripts/74_audit_round24_sources.py --source-root "$SOURCE_ROOT" \
  --out "$ROUND_DIR/live-source-audit.json"
complete_stage source_audit

start_stage fields
if ! "$PYTHON" -c 'import json,sys,torch; p=torch.load(sys.argv[1], map_location="cpu", weights_only=False); j=json.load(open(sys.argv[2])); raise SystemExit(0 if p.get("format")=="eaimath-r24-fields-v1" and j.get("format")=="eaimath-r24-fields-v1" else 1)' "$FIELDS" "$FIELDS.json" 2>/dev/null; then
  clean_path "$FIELDS"
  clean_path "$FIELDS.json"
  clean_path "$FIELDS.tmp"
  clean_path "$FIELDS.json.tmp"
  run_heartbeat "capture shared activation/gradient fields" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/73_capture_round24_fields.py \
      --model "$SHORT_SOURCE" --traces "$TRACES" --out "$FIELDS" \
      --num-samples 12 --max-length 1536 --positions-per-module 768 \
      --seed 2401 --device cuda:0
fi
cp "$FIELDS.json" "$ROUND_DIR/live-fields.json"
if [[ ! -f "$FISHER" ]]; then
  FISHER="$FIELD_ROOT/fisher_seed2401.pt"
  if [[ ! -f "$FISHER" || ! -f "$FISHER.json" ]]; then
    run_heartbeat "capture fallback full Fisher field" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/51_capture_fisher_sensitivity.py \
        --model "$SHORT_SOURCE" --traces "$TRACES" --out "$FISHER" \
        --num-samples 32 --max-length 1024 --seed 2401 --device cuda:0
  fi
fi
complete_stage fields

echo "ROUND 24 / PHASE 2: seven changed-premise family screens"
for family in "${FAMILIES[@]}"; do
  start_stage "$family"
  report="$REPORT_ROOT/$family.json"
  if ! "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get("format")=="eaimath-r24-family-screen-v1" and p.get("family")==sys.argv[2] else 1)' "$report" "$family" 2>/dev/null; then
    clean_path "$report"
    clean_path "$report.tmp"
    run_heartbeat "$family representative screen" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/75_probe_round24_family.py \
        --family "$family" --model "$SHORT_SOURCE" --fields "$FIELDS" \
        --fisher "$FISHER" --out "$report" --device cuda:0
  fi
  complete_stage "$family"
done

echo "ROUND 24 / PHASE 3: frozen promotion selection"
start_stage promotion_freeze
"$PYTHON" scripts/76_select_round24.py --reports "$REPORT_ROOT" --out "$SELECTION"
complete_stage promotion_freeze
A_FAMILY="$(selected_for A)"
B_FAMILY="$(selected_for B)"
C_FAMILY="$(selected_for C)"
echo "selected families: A=${A_FAMILY:-none}; B=${B_FAMILY:-none}; C=${C_FAMILY:-none}"

echo "ROUND 24 / PHASE 4: same-invocation physical incumbents"
if [[ -n "$B_FAMILY" ]]; then
  start_stage b_incumbent_restore
  if [[ ! -f "$B_INCUMBENT_RESTORE/adapter_restore_report.json" ]]; then
    if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
      clean_path "$B_BASE_RESTORE"
      run_heartbeat "restore R13 B base" "$PYTHON" scripts/15_restore_submission.py \
        --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token \
        --out "$B_BASE_RESTORE"
    fi
    clean_path "$B_INCUMBENT_RESTORE"
    run_heartbeat "apply R18 grouped-JSD adapter" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/56_apply_adapter.py \
        --model "$B_BASE_RESTORE" --adapter "$B_ADAPTER" --keep-ids "$B_KEEP_IDS" \
        --device cuda:0 --out "$B_INCUMBENT_RESTORE"
  fi
  complete_stage b_incumbent_restore
  eval_sharded b_incumbent_gate "$B_INCUMBENT_RESTORE" \
    incumbent_b_r18_gate_t32768_rp120 gate all "$B_KEEP_IDS"
  eval_sharded b_incumbent_checkpoint "$B_INCUMBENT_RESTORE" \
    incumbent_b_r18_checkpoint_t32768_rp120 checkpoint all "$B_KEEP_IDS"
else
  skip_stage b_incumbent_restore "no Bucket-B proxy passed promotion"
  skip_stage b_incumbent_gate "no Bucket-B proxy passed promotion"
  skip_stage b_incumbent_checkpoint "no Bucket-B proxy passed promotion"
fi

if [[ -n "$C_FAMILY" ]]; then
  start_stage c_incumbent_restore
  if [[ ! -f "$C_INCUMBENT_RESTORE/block_adaptive_restore.json" ]]; then
    clean_path "$C_INCUMBENT_RESTORE"
    run_heartbeat "restore R18 C incumbent" "$PYTHON" scripts/37_restore_block_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --artifact "$C_ARTIFACT" --out "$C_INCUMBENT_RESTORE"
  fi
  complete_stage c_incumbent_restore
  eval_sharded c_incumbent_gate "$C_INCUMBENT_RESTORE" \
    incumbent_c_r18_gate_t32768_rp120 gate all
  eval_sharded c_incumbent_checkpoint "$C_INCUMBENT_RESTORE" \
    incumbent_c_r18_checkpoint_t32768_rp120 checkpoint all
else
  skip_stage c_incumbent_restore "no Bucket-C proxy passed promotion"
  skip_stage c_incumbent_gate "no Bucket-C proxy passed promotion"
  skip_stage c_incumbent_checkpoint "no Bucket-C proxy passed promotion"
fi

run_promoted() {
  local band="$1" family="$2" signal_limit="$3" signal_floor="$4" gate_floor="$5"
  local lower
  lower="$(printf '%s' "$band" | tr '[:upper:]' '[:lower:]')"
  if [[ -z "$family" ]]; then
    skip_stage "${lower}_build" "no $band family passed representative gates"
    skip_stage "${lower}_signal" "no $band family passed representative gates"
    skip_stage "${lower}_gate" "no $band family passed representative gates"
    skip_stage "${lower}_checkpoint" "no $band family passed representative gates"
    return
  fi
  local output="$CANDIDATE_ROOT/$family"
  start_stage "${lower}_build"
  if ! "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get("format")=="eaimath-r24-expanded-candidate-v1" and p.get("family")==sys.argv[2] else 1)' "$output/round24_candidate_report.json" "$family" 2>/dev/null; then
    clean_path "$output"
    run_heartbeat "build promoted $family candidate" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/77_build_round24_candidate.py \
        --family "$family" --model "$SHORT_SOURCE" \
        --screen "$REPORT_ROOT/$family.json" --selection "$SELECTION" \
        --fields "$FIELDS" --fisher "$FISHER" --keep-ids "$B_KEEP_IDS" \
        --predictor-artifact "$B_ARTIFACT" --out "$output" --device cuda:0
  fi
  cp "$output/round24_candidate_report.json" "$ROUND_DIR/live-$family-candidate.json"
  complete_stage "${lower}_build"

  local signal_tag signal_summary
  signal_tag="${family}_signal_n${signal_limit}_t32768_rp120"
  eval_sharded "${lower}_signal" "$output" "$signal_tag" gate "$signal_limit" \
    "$output/keep_ids.json"
  signal_summary="$ROUND_DIR/$signal_tag/summary.json"
  if ! metric_at_least "$signal_summary" accuracy "$signal_floor"; then
    skip_stage "${lower}_gate" "signal promotion floor failed"
    skip_stage "${lower}_checkpoint" "signal promotion floor failed"
    return
  fi
  eval_sharded "${lower}_gate" "$output" "${family}_gate_t32768_rp120" gate all \
    "$output/keep_ids.json"
  if ! metric_at_least "$ROUND_DIR/${family}_gate_t32768_rp120/summary.json" \
    accuracy "$gate_floor"; then
    skip_stage "${lower}_checkpoint" "n=100 promotion floor failed"
    return
  fi
  eval_sharded "${lower}_checkpoint" "$output" \
    "${family}_checkpoint_t32768_rp120" checkpoint all "$output/keep_ids.json"
}

echo "ROUND 24 / PHASE 5: promoted whole-model generation funnels"
run_promoted A "$A_FAMILY" 12 0.001 0.50
run_promoted B "$B_FAMILY" 30 0.70 0.82
run_promoted C "$C_FAMILY" 30 0.82 0.90

echo "ROUND 24 / PHASE 6: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/78_collect_round24.py
complete_stage collect

start_stage cleanup
clean_path "$B_INCUMBENT_RESTORE"
clean_path "$B_BASE_RESTORE"
clean_path "$C_INCUMBENT_RESTORE"
for family in "${FAMILIES[@]}"; do clean_path "$CANDIDATE_ROOT/$family"; done
complete_stage cleanup
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 24 COMPLETE"
