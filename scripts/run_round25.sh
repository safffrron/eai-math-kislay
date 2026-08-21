#!/usr/bin/env bash
# Round 25: direct sequence training of the physical GPTQ code map.
set -euo pipefail

GPU_IDS="${1:?usage: run_round25.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND25_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND25_HEARTBEAT_SECONDS:-1800}"
ROUND="r25_trajectory_code_qat"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r25"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r25"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
TEACHER_ROOT="$CHECKPOINT_ROOT/teacher"
TREE_ROOT="$CHECKPOINT_ROOT/tree_exhaustion"
TREE_REPORT_ROOT="$ROUND_DIR/tree-reports"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_ADAPTER="checkpoints/r18/adapters/b_postq_jsd_r8"
BASE_RESTORE="$RESTORE_ROOT/b_r13_base"
R18_RESTORE="$RESTORE_ROOT/b_r18_incumbent"
TEACHER="$TEACHER_ROOT/short_topk64_t2.pt"
FIELDS="$TREE_ROOT/shared_fields.pt"
TREE_CACHE="$TREE_ROOT/bounded_qwen_cache.pt"
TREE_FREEZE="$ROUND_DIR/live-tree-exhaustion-freeze.json"
SELECTION="$ROUND_DIR/live-selection.json"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 900 )); then
  echo "ROUND25_HEARTBEAT_SECONDS must be an integer >= 900" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$ARTIFACT_ROOT" "$RESTORE_ROOT" "$TEACHER_ROOT" \
  "$TREE_ROOT" "$TREE_REPORT_ROOT"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 25 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="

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
    echo "deleted reproducible cache: $target"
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
    --vocab-keep-file "$B_KEEP_IDS" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

signal_passes() {
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(r["accuracy"])>=0.50 and float(r["parse_rate"])>=0.70 else 1)' "$1"
}

"$PYTHON" scripts/86_migrate_round25_progress.py \
  --state "$PROGRESS_STATE" --manifest "$PROGRESS_MANIFEST"
progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" && -f "$TREE_FREEZE" ]]; then
  echo "[resume] Round 25 is already complete"
  "$PYTHON" scripts/82_collect_round25.py
  progress show
  exit 0
fi

echo "ROUND 25 / PHASE 0: physical and environment audit"
start_stage preflight
./scripts/setup_round25.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 120 --recommended-free-disk-gb 220
complete_stage preflight

echo "ROUND 25 / PHASE 1: exact base and teacher trajectory cache"
start_stage base_restore
if [[ ! -f "$BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$BASE_RESTORE"
  run_heartbeat "restore exact R13 B base" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$BASE_RESTORE"
fi
complete_stage base_restore

start_stage teacher
if ! "$PYTHON" -c 'import hashlib,json,sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); j=json.load(open(sys.argv[2])); keep=hashlib.sha256(open(sys.argv[3],"rb").read()).hexdigest(); raise SystemExit(0 if p.get("format")=="eaimath-teacher-topk-v1" and p.get("keep_ids_sha256")==keep and j.get("keep_ids_sha256")==keep and p.get("records") else 1)' "$TEACHER" "$TEACHER.json" "$B_KEEP_IDS" 2>/dev/null; then
  clean_path "$TEACHER"
  clean_path "$TEACHER.json"
  run_heartbeat "cache short2500 top-k teacher" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/53_cache_teacher_topk.py --model "$SHORT_SOURCE" \
    --traces "$TRACES" --keep-ids "$B_KEEP_IDS" --max-trace-tokens 2500 \
    --max-length 1024 --top-k 64 --temperature 2.0 --device cuda:0 --out "$TEACHER"
fi
cp "$TEACHER.json" "$ROUND_DIR/live-teacher-cache.json"
complete_stage teacher

echo "ROUND 25 / PHASE 1B: exhaust every remaining tree leaf"
start_stage tree_fields
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-r24-fields-v1" and p.get("modules") and p.get("inputs") else 1)' "$FIELDS" 2>/dev/null; then
  clean_path "$FIELDS"
  clean_path "$FIELDS.json"
  run_heartbeat "capture remaining-tree activation fields" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/73_capture_round24_fields.py --model "$SHORT_SOURCE" \
    --traces "$TRACES" --out "$FIELDS" --num-samples 12 --max-length 1536 \
    --positions-per-module 768 --seed 2500 --device cuda:0
fi
complete_stage tree_fields

start_stage tree_cache
if ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("format")=="eaimath-tree-exhaustion-cache-v1" and p.get("rows") and p.get("embedding") is not None else 1)' "$TREE_CACHE" 2>/dev/null; then
  clean_path "$TREE_CACHE"
  clean_path "$TREE_CACHE.json"
  run_heartbeat "capture bounded Qwen tensors for tree exhaustion" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/83_capture_tree_exhaustion.py \
    --model "$SHORT_SOURCE" --fields "$FIELDS" --keep-ids "$B_KEEP_IDS" \
    --device cuda:0 --out "$TREE_CACHE"
fi
complete_stage tree_cache

TREE_FAMILIES=(
  hyperprior scale_dpcm butterfly gdn_balance klt sparse_residual opq
  tt_embedding depth_haar mpo littlebit swiglu_thc tile_dictionary annealed_2bit
)
for family in "${TREE_FAMILIES[@]}"; do
  task="tree_${family}"
  report="$TREE_REPORT_ROOT/$family.json"
  start_stage "$task"
  if ! "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); raise SystemExit(0 if p.get("format")=="eaimath-tree-exhaustion-screen-v1" and p.get("family")==sys.argv[2] else 1)' "$report" "$family" 2>/dev/null; then
    clean_path "$report"
    run_heartbeat "remaining-tree screen: $family" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/84_probe_tree_family.py --family "$family" \
      --cache "$TREE_CACHE" --device cuda:0 --out "$report"
  fi
  complete_stage "$task"
done
start_stage tree_freeze
"$PYTHON" scripts/85_freeze_tree_exhaustion.py \
  --reports "$TREE_REPORT_ROOT" --out "$TREE_FREEZE"
complete_stage tree_freeze

echo "ROUND 25 / PHASE 2: matched physical incumbents"
eval_sharded incumbent_r13_gate "$BASE_RESTORE" incumbent_b_r13_gate_t32768_rp120 gate all
start_stage incumbent_r18_restore
if [[ ! -f "$R18_RESTORE/adapter_restore_report.json" ]]; then
  clean_path "$R18_RESTORE"
  run_heartbeat "apply R18 incumbent adapter" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/56_apply_adapter.py --model "$BASE_RESTORE" --adapter "$B_ADAPTER" \
    --keep-ids "$B_KEEP_IDS" --device cuda:0 --out "$R18_RESTORE"
fi
complete_stage incumbent_r18_restore
eval_sharded incumbent_r18_gate "$R18_RESTORE" incumbent_b_r18_gate_t32768_rp120 gate all

echo "ROUND 25 / PHASE 3: four direct realized-code training arms"
# tag|task-prefix|profile|rank|radius|position-profile|seed
CANDIDATES=(
  "b_code_all_r2_d1_uniform|all_r2|all|2|1|uniform|2501"
  "b_code_attn_r4_d1_uniform|attn_r4|attention|4|1|uniform|2502"
  "b_code_gdn_r8_d1_tail|gdn_r8|gdn|8|1|tail_boost|2503"
  "b_code_all_r4_d2_tail|all_r4d2|all|4|2|tail_boost|2504"
)
for spec in "${CANDIDATES[@]}"; do
  IFS='|' read -r tag task profile rank radius position seed <<<"$spec"
  artifact="$ARTIFACT_ROOT/$tag.ptz"
  restore="$RESTORE_ROOT/$tag"
  start_stage "${task}_train"
  if ! "$PYTHON" scripts/80_validate_code_qat.py --artifact "$artifact" \
      --keep-ids "$artifact.keep_ids.json" --allow-zero-changes >/dev/null 2>&1; then
    clean_path "$artifact"
    clean_path "$artifact.json"
    clean_path "$artifact.keep_ids.json"
    clean_path "$restore"
    run_heartbeat "train $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/79_train_code_qat.py --model "$BASE_RESTORE" \
      --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --teacher-cache "$TEACHER" \
      --profile "$profile" --position-profile "$position" --rank "$rank" \
      --radius "$radius" --epochs 2 --grad-accum 16 --lr 0.02 \
      --validation-records 32 --seed "$seed" --device cuda:0 --out "$artifact"
  fi
  complete_stage "${task}_train"

  start_stage "${task}_restore"
  "$PYTHON" scripts/80_validate_code_qat.py --artifact "$artifact" \
    --keep-ids "$artifact.keep_ids.json" --allow-zero-changes
  if [[ ! -f "$restore/artifact_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$artifact" --embedding-fill token --out "$restore"
  fi
  complete_stage "${task}_restore"

  # "signal" describes the tier in the run name; the evaluator's actual
  # dataset suite is the 100-problem `gate`, capped here to its first 30.
  eval_sharded "${task}_signal" "$restore" "${tag}_signal_n30_t32768_rp120" gate 30
  if signal_passes "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json"; then
    eval_sharded "${task}_gate" "$restore" "${tag}_gate_t32768_rp120" gate all
  else
    skip_stage "${task}_gate" "n=30 accuracy/parse coherence gate failed"
  fi
  clean_path "$restore"
done

echo "ROUND 25 / PHASE 4: frozen winner and matched checkpoint"
start_stage selection
"$PYTHON" scripts/81_select_round25.py --round-dir "$ROUND_DIR" --out "$SELECTION"
complete_stage selection
WINNER="$("$PYTHON" -c 'import json; print(json.load(open("experiments/rounds/r25_trajectory_code_qat/live-selection.json")).get("selected") or "")')"
if [[ -n "$WINNER" ]]; then
  start_stage winner_restore
  WINNER_RESTORE="$RESTORE_ROOT/$WINNER"
  if [[ ! -f "$WINNER_RESTORE/artifact_restore.json" ]]; then
    clean_path "$WINNER_RESTORE"
    run_heartbeat "restore frozen Round25 winner" "$PYTHON" scripts/15_restore_submission.py \
      --model "$SHORT_SOURCE" --artifact "$ARTIFACT_ROOT/$WINNER.ptz" \
      --embedding-fill token --out "$WINNER_RESTORE"
  fi
  complete_stage winner_restore
  eval_sharded winner_checkpoint "$WINNER_RESTORE" \
    "${WINNER}_checkpoint_t32768_rp120" checkpoint all
else
  skip_stage winner_restore "no candidate survived the signal/gate funnel"
  skip_stage winner_checkpoint "no candidate survived the signal/gate funnel"
fi
eval_sharded incumbent_r18_checkpoint "$R18_RESTORE" \
  incumbent_b_r18_checkpoint_t32768_rp120 checkpoint all

echo "ROUND 25 / PHASE 5: evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/82_collect_round25.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
clean_path "$BASE_RESTORE"
clean_path "$R18_RESTORE"
for spec in "${CANDIDATES[@]}"; do
  IFS='|' read -r tag _rest <<<"$spec"
  clean_path "$RESTORE_ROOT/$tag"
done
clean_path "$TEACHER"
clean_path "$TEACHER.json"
clean_path "$TREE_CACHE"
clean_path "$TREE_CACHE.json"
touch "$STATE_DIR/round.complete"
complete_stage cleanup
progress show
echo "ROUND 25 COMPLETE"
