#!/usr/bin/env bash
# Round 20: held-out grouped-JSD factorial plus structural correction allocation.
set -euo pipefail

GPU_IDS="${1:?usage: run_round20.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND20_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND20_HEARTBEAT_SECONDS:-600}"
ROUND="r20_heldout_structural"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r20"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r20"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
ADAPTER_ROOT="$CHECKPOINT_ROOT/adapters"
PACKAGE_ROOT="$CHECKPOINT_ROOT/packages"
TEACHER_ROOT="$CHECKPOINT_ROOT/teacher"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_BASE_RESTORE="$RESTORE_ROOT/b_frontier"
TEACHER_K64T2="$TEACHER_ROOT/short_topk64_t2.pt"
TEACHER_K100T1="$TEACHER_ROOT/short_topk100_t1.pt"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 300 )); then
  echo "ROUND20_HEARTBEAT_SECONDS must be an integer >= 300" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORE_ROOT" "$ADAPTER_ROOT" \
  "$PACKAGE_ROOT" "$TEACHER_ROOT"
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
        echo "[heartbeat] still running: $label"
        progress show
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
  echo "[resume] Round 20 is already complete"; "$PYTHON" scripts/60_collect_round20.py; progress show; exit 0
fi

echo "ROUND 20 / PHASE 0: preflight and causal-contract audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 45 --recommended-free-disk-gb 70
for required in "$SHORT_SOURCE/training_report.json" "$B_ARTIFACT" "$B_KEEP_IDS" \
  "experiments/rounds/r19_replication_distillation/archived-summary.json"; do
  [[ -e "$required" ]] || { echo "missing retained prerequisite: $required" >&2; exit 2; }
done
"$PYTHON" -c 'import json; r=json.load(open("experiments/rounds/r19_replication_distillation/archived-summary.json")); assert r["frontiers"]["B"]=="r18_b_postq_jsd_r8_checkpoint"'
complete_stage preflight

build_teacher() {
  local task="$1" output="$2" topk="$3" temperature="$4"
  start_stage "$task"
  if [[ ! -f "$output" || ! -f "$output.json" ]]; then
    clean_path "$output"; clean_path "$output.json"
    run_heartbeat "teacher top-$topk T=$temperature" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/53_cache_teacher_topk.py --model "$SHORT_SOURCE" \
      --traces "$TRACES" --keep-ids "$B_KEEP_IDS" --max-trace-tokens 2500 \
      --max-length 1024 --top-k "$topk" --temperature "$temperature" \
      --device cuda:0 --out "$output"
  fi
  cp "$output.json" "$ROUND_DIR/live-$task.json"
  complete_stage "$task"
}

echo "ROUND 20 / PHASE 1: matched teacher caches and physical source restore"
build_teacher teacher_k64t2 "$TEACHER_K64T2" 64 2
build_teacher teacher_k100t1 "$TEACHER_K100T1" 100 1
start_stage b_restore
if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B_BASE_RESTORE"
  run_heartbeat "restore canonical B frontier" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$B_BASE_RESTORE"
fi
complete_stage b_restore

build_and_run_b() {
  local tag="$1" cache="$2" rank="$3" alpha="$4" profile="$5" target="$6" task="$7"
  local adapter="$ADAPTER_ROOT/$tag" package="$PACKAGE_ROOT/$tag.json" candidate="$RESTORE_ROOT/$tag"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then
    echo "[resume] completed B: $tag"; clean_path "$candidate"; return
  fi
  start_stage "${task}_train"
  if [[ ! -f "$adapter/training_report.json" ]]; then
    clean_path "$adapter"
    local profile_args=(--position-profile "$profile")
    if [[ "$profile" == tail_boost ]]; then
      profile_args+=(--tail-positions 128 --tail-weight 2.0)
    fi
    run_heartbeat "train $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/54_distill_quantized_adapter.py --model "$B_BASE_RESTORE" \
      --teacher-cache "$cache" --adapter-out "$adapter" --objective jsd \
      --epochs 2 --grad-accum 16 --lr 2e-5 --lora-rank "$rank" --lora-alpha "$alpha" \
      --target-profile "$target" --validation-records 32 --validation-every 3 \
      --validation-seed 2001 --seed 2001 --device cuda:0 "${profile_args[@]}"
  fi
  cp "$adapter/training_report.json" "$ROUND_DIR/live-$tag-training.json"
  complete_stage "${task}_train"
  start_stage "${task}_apply"
  "$PYTHON" scripts/55_validate_adapter_representation.py --base-artifact "$B_ARTIFACT" \
    --keep-ids "$B_KEEP_IDS" --adapter "$adapter" --ceiling-bytes 1682400000 \
    --expected-rank "$rank" --out "$package"
  cp "$package" "$ROUND_DIR/live-$tag-package.json"
  if [[ ! -f "$candidate/adapter_restore_report.json" ]]; then
    clean_path "$candidate"
    run_heartbeat "apply $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/56_apply_adapter.py --model "$B_BASE_RESTORE" --adapter "$adapter" \
      --keep-ids "$B_KEEP_IDS" --device cuda:0 --out "$candidate"
  fi
  complete_stage "${task}_apply"
  run_band "$candidate" "$tag" "$task"
  clean_path "$candidate"
}

echo "ROUND 20 / PHASE 2: rank-8 held-out cache x position factorial"
build_and_run_b b_r8_k64_uniform "$TEACHER_K64T2" 8 16 uniform all r8_k64_uniform
build_and_run_b b_r8_k64_tailboost "$TEACHER_K64T2" 8 16 tail_boost all r8_k64_tailboost
build_and_run_b b_r8_k100_uniform "$TEACHER_K100T1" 8 16 uniform all r8_k100_uniform
build_and_run_b b_r8_k100_tailboost "$TEACHER_K100T1" 8 16 tail_boost all r8_k100_tailboost

echo "ROUND 20 / PHASE 3: structurally concentrated correction capacity"
build_and_run_b b_r16_mlp_tailboost "$TEACHER_K100T1" 16 32 tail_boost mlp r16_mlp
build_and_run_b b_r16_attn_tailboost "$TEACHER_K100T1" 16 32 tail_boost attention r16_attn

echo "ROUND 20 / PHASE 4: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/60_collect_round20.py
complete_stage collect

BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r20_heldout_structural'); rows=[]
for tag in ('b_r8_k64_uniform','b_r8_k64_tailboost','b_r8_k100_uniform','b_r8_k100_tailboost','b_r16_mlp_tailboost','b_r16_attn_tailboost'):
 p=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
 if p.is_file(): rows.append((json.loads(p.read_text())['overall']['accuracy'],tag))
print(max(rows)[1] if rows and max(rows)[0] > .896 else '')
PY
)"
for tag in b_r8_k64_uniform b_r8_k64_tailboost b_r8_k100_uniform b_r8_k100_tailboost b_r16_mlp_tailboost b_r16_attn_tailboost; do
  [[ "$tag" == "$BEST" ]] || clean_path "$ADAPTER_ROOT/$tag"
done
clean_path "$B_BASE_RESTORE"
clean_path "$TEACHER_K64T2"; clean_path "$TEACHER_K64T2.json"
clean_path "$TEACHER_K100T1"; clean_path "$TEACHER_K100T1.json"
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 20 COMPLETE"
