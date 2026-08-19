#!/usr/bin/env bash
# Round 21: absorb learned recovery into frozen grids and test adaptive W4 codebooks.
set -euo pipefail

GPU_IDS="${1:?usage: run_round21.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND21_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND21_HEARTBEAT_SECONDS:-600}"
ROUND="r21_grid_codebooks"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r21"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r21"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
SENSITIVITY_ROOT="$CHECKPOINT_ROOT/sensitivity"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_CEILING_BYTES=1682400000
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_FRONTIER_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
B_BASE_RESTORE="$RESTORE_ROOT/b_frontier"
SENSITIVITY="$SENSITIVITY_ROOT/sequence_seed2101.pt"
export EAIMATH_LOG_DIR="$LOG_DIR"

GRID_TAGS=(grid_all_a05 grid_all_a10 grid_all_a20 grid_all_a40 grid_attention_a20 grid_gdn_a20)
AAAC_TAGS=(aaac_gdn_activation aaac_gdn_weight)
ALL_TAGS=("${GRID_TAGS[@]}" "${AAAC_TAGS[@]}")

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 300 )); then
  echo "ROUND21_HEARTBEAT_SECONDS must be an integer >= 300" >&2; exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$ARTIFACT_ROOT" "$RESTORE_ROOT" "$SENSITIVITY_ROOT"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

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
      if kill -0 "$pid" 2>/dev/null; then
        echo "[heartbeat] still running: $label"; progress show
      fi
    done
  ) & local monitor=$!
  local interrupted=0
  heartbeat_interrupt() {
    interrupted=1
    echo "[interrupt] stopping active stage: $label (pid $pid)" >&2
    kill "$monitor" 2>/dev/null || true
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  }
  trap 'heartbeat_interrupt' INT TERM
  set +e; wait "$pid"; local status=$?; set -e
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
    echo "deleted reproducible intermediate: $target"
  fi
}
clean_artifact() { clean_path "$1"; clean_path "$1.json"; clean_path "$1.keep_ids.json"; }
all_artifacts_exist() {
  local tag
  for tag in "$@"; do [[ -f "$ARTIFACT_ROOT/$tag.ptz" && -f "$ARTIFACT_ROOT/$tag.ptz.json" && -f "$ARTIFACT_ROOT/$tag.ptz.keep_ids.json" ]] || return 1; done
}
metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" data="$4" limit="$5"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"; complete_stage "$task"; return
  fi
  local lim=(); [[ "$limit" == all ]] || lim=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$data" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    --vocab-keep-file "$B_KEEP_IDS" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

run_band() {
  local model="$1" tag="$2" task="$3"
  eval_sharded "${task}_n30" "$model" "${tag}_signal_n30_t32768_rp120" gate 30
  if ! metric_at_least "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" accuracy .70; then
    skip_stage "${task}_n100" "n=30 promotion floor failed"
    skip_stage "${task}_n560" "n=30 promotion floor failed"; return
  fi
  eval_sharded "${task}_n100" "$model" "${tag}_gate_t32768_rp120" gate all
  if ! metric_at_least "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" accuracy .80; then
    skip_stage "${task}_n560" "n=100 promotion floor failed"; return
  fi
  eval_sharded "${task}_n560" "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 21 is already complete"; "$PYTHON" scripts/63_collect_round21.py; progress show; exit 0
fi

echo "ROUND 21 / PHASE 0: preflight and retained-frontier audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 45 --recommended-free-disk-gb 70
for required in "$SHORT_SOURCE/training_report.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "$B_FRONTIER_ADAPTER/training_report.json"; do
  [[ -e "$required" ]] || { echo "missing retained prerequisite: $required" >&2; exit 2; }
done
complete_stage preflight

echo "ROUND 21 / PHASE 1: frozen-grid projection family"
start_stage b_restore
if ! all_artifacts_exist "${GRID_TAGS[@]}"; then
  if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
    clean_path "$B_BASE_RESTORE"
    run_heartbeat "restore canonical B body" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$B_BASE_RESTORE"
  fi
fi
complete_stage b_restore

start_stage grid_build
if ! all_artifacts_exist "${GRID_TAGS[@]}"; then
  for tag in "${GRID_TAGS[@]}"; do clean_artifact "$ARTIFACT_ROOT/$tag.ptz"; done
  run_heartbeat "build frozen-grid family" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/61_build_grid_projection_family.py \
      --base-artifact "$B_ARTIFACT" --base-model "$B_BASE_RESTORE" \
      --adapter "$B_FRONTIER_ADAPTER" --keep-ids "$B_KEEP_IDS" --device cuda:0 \
      --candidate "grid_all_a05:0.5:all:$ARTIFACT_ROOT/grid_all_a05.ptz" \
      --candidate "grid_all_a10:1:all:$ARTIFACT_ROOT/grid_all_a10.ptz" \
      --candidate "grid_all_a20:2:all:$ARTIFACT_ROOT/grid_all_a20.ptz" \
      --candidate "grid_all_a40:4:all:$ARTIFACT_ROOT/grid_all_a40.ptz" \
      --candidate "grid_attention_a20:2:attention:$ARTIFACT_ROOT/grid_attention_a20.ptz" \
      --candidate "grid_gdn_a20:2:gdn:$ARTIFACT_ROOT/grid_gdn_a20.ptz"
fi
for tag in "${GRID_TAGS[@]}"; do cp "$ARTIFACT_ROOT/$tag.ptz.json" "$ROUND_DIR/live-$tag-artifact.json"; done
complete_stage grid_build
clean_path "$B_BASE_RESTORE"

echo "ROUND 21 / PHASE 2: activation field and adaptive-codebook family"
start_stage sensitivity
if [[ ! -f "$SENSITIVITY" || ! -f "$SENSITIVITY.json" ]]; then
  clean_path "$SENSITIVITY"; clean_path "$SENSITIVITY.json"
  run_heartbeat "capture sequence activations" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/30_capture_sensitivity.py --model "$SHORT_SOURCE" \
      --traces "$TRACES" --num-samples 64 --max-length 1024 --seed 2101 \
      --position-region sequence --device cuda:0 --out "$SENSITIVITY"
fi
cp "$SENSITIVITY.json" "$ROUND_DIR/live-sensitivity.json"
complete_stage sensitivity

start_stage aaac_build
if ! all_artifacts_exist "${AAAC_TAGS[@]}"; then
  for tag in "${AAAC_TAGS[@]}"; do clean_artifact "$ARTIFACT_ROOT/$tag.ptz"; done
  run_heartbeat "fit dual W4 GDN codebooks" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/62_build_aaac_artifact_family.py --base-artifact "$B_ARTIFACT" \
      --model "$SHORT_SOURCE" --sensitivity-cache "$SENSITIVITY" --keep-ids "$B_KEEP_IDS" \
      --activation-out "$ARTIFACT_ROOT/aaac_gdn_activation.ptz" \
      --weight-out "$ARTIFACT_ROOT/aaac_gdn_weight.ptz" --iterations 4 --device cuda:0
fi
for tag in "${AAAC_TAGS[@]}"; do cp "$ARTIFACT_ROOT/$tag.ptz.json" "$ROUND_DIR/live-$tag-artifact.json"; done
complete_stage aaac_build

build_and_run() {
  local tag="$1" task="$2"
  local artifact keep restore
  artifact="$ARTIFACT_ROOT/$tag.ptz"
  keep="$artifact.keep_ids.json"
  restore="$RESTORE_ROOT/$tag"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then
    echo "[resume] completed candidate: $tag"; clean_path "$restore"; return
  fi
  if ! "$PYTHON" -c 'import pathlib,sys; size=pathlib.Path(sys.argv[1]).stat().st_size; ceiling=int(sys.argv[2]); print(f"physical size: {size:,} bytes; Bucket-B ceiling: {ceiling:,}"); raise SystemExit(0 if size < ceiling else 1)' "$artifact" "$B_CEILING_BYTES"; then
    echo "[size-rejected] $tag is outside Bucket B; recording mechanism evidence without generation"
    skip_stage "${task}_apply" "physical artifact exceeds Bucket-B ceiling"
    skip_stage "${task}_n30" "physical artifact exceeds Bucket-B ceiling"
    skip_stage "${task}_n100" "physical artifact exceeds Bucket-B ceiling"
    skip_stage "${task}_n560" "physical artifact exceeds Bucket-B ceiling"
    clean_path "$restore"
    return
  fi
  start_stage "${task}_apply"
  local recipe
  recipe="$($PYTHON -c 'import json,sys; from eaimath.artifact_refine import resolved_recipe_from_report; print(resolved_recipe_from_report(json.load(open(sys.argv[1]))))' "$artifact.json")"
  "$PYTHON" scripts/17_validate_artifact.py --artifact "$artifact" --keep-ids "$keep" \
    --expected-vocab-size 30000 --expected-recipe "$recipe"
  if [[ ! -f "$restore/artifact_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$artifact" --embedding-fill token --out "$restore"
  fi
  complete_stage "${task}_apply"
  run_band "$restore" "$tag" "$task"
  clean_path "$restore"
}

echo "ROUND 21 / PHASE 3: physical generation funnel"
for tag in "${ALL_TAGS[@]}"; do build_and_run "$tag" "$tag"; done

echo "ROUND 21 / PHASE 4: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/63_collect_round21.py
complete_stage collect

BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r21_grid_codebooks'); rows=[]
for tag in ('grid_all_a05','grid_all_a10','grid_all_a20','grid_all_a40','grid_attention_a20','grid_gdn_a20','aaac_gdn_activation','aaac_gdn_weight'):
 p=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
 if p.is_file(): rows.append((json.loads(p.read_text())['overall']['accuracy'],tag))
print(max(rows)[1] if rows and max(rows)[0] > .896 else '')
PY
)"
for tag in "${ALL_TAGS[@]}"; do [[ "$tag" == "$BEST" ]] || clean_artifact "$ARTIFACT_ROOT/$tag.ptz"; done
clean_path "$SENSITIVITY"; clean_path "$SENSITIVITY.json"
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 21 COMPLETE"
