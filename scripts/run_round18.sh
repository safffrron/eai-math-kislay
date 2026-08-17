#!/usr/bin/env bash
# Round 18: monotonic C enhancement plus post-quantization B distillation.
set -euo pipefail

GPU_IDS="${1:?usage: run_round18.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND18_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND18_HEARTBEAT_SECONDS:-600}"
ROUND="r18_checkpoint_refinement"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r18"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r18"
SENSITIVITY_ROOT="$CHECKPOINT_ROOT/sensitivity"
ALLOCATION_ROOT="$CHECKPOINT_ROOT/allocations"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
ADAPTER_ROOT="$CHECKPOINT_ROOT/adapters"
PACKAGE_ROOT="$CHECKPOINT_ROOT/packages"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
ACTIVATION_CACHE="checkpoints/r15/sensitivity/seq_seed1501.pt"
FULL_FISHER_CACHE="checkpoints/r17/sensitivity/fisher_seed1701.pt"
TAIL_FISHER_CACHE="$SENSITIVITY_ROOT/tail_fisher_seed1801.pt"
C_BASE_ALLOCATION="checkpoints/r16/source/c_seed1501_allocation/block_adaptive_report.json"
R15_ALLOCATION="$ROUND_DIR/../r15_reasoning_aware/live-c_seq_seed1501_b64-build.json"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_BASE_RESTORE="$RESTORE_ROOT/b_frontier"
TEACHER_CACHE="$CHECKPOINT_ROOT/teacher/short_topk64_t2.pt"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 300 )); then
  echo "ROUND18_HEARTBEAT_SECONDS must be an integer >= 300" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$SENSITIVITY_ROOT" "$ALLOCATION_ROOT" \
  "$ARTIFACT_ROOT" "$RESTORE_ROOT" "$ADAPTER_ROOT" "$PACKAGE_ROOT" \
  "$(dirname "$TEACHER_CACHE")"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

progress() {
  "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"
}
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
    # Commands launched from a non-interactive shell can ignore SIGINT. Send
    # TERM explicitly to descendants and their parent so a packer/trainer does
    # not survive the outer runner and race the next resume attempt.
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
    # Give descendants a short grace period, then guarantee that none can keep
    # a GPU or output path alive after this runner exits.
    for _ in 1 2 3 4 5; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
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
clean_artifact() {
  clean_path "$1"
  clean_path "$1.json"
  clean_path "$1.keep_ids.json"
}
metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}

eval_sharded() {
  local task="$1" model="$2" tag="$3" data="$4" limit="$5" keep="${6:-none}"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then
    echo "[resume] evaluation exists: $tag"
    complete_stage "$task"
    return
  fi
  local lim=() vocab=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  [[ "$keep" != fixed:* ]] || vocab=(--vocab-keep-file "${keep#fixed:}")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$data" "${lim[@]}" \
    --max-new-tokens 32768 --batch-size 2 --repetition-penalty 1.20 \
    "${vocab[@]}" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

run_band() {
  local model="$1" tag="$2" band="$3" task="$4" keep="${5:-none}"
  local signal_floor gate_floor
  case "$band" in
    B) signal_floor=.70; gate_floor=.82 ;;
    C) signal_floor=.85; gate_floor=.91 ;;
    *) echo "unsupported band: $band" >&2; return 2 ;;
  esac
  eval_sharded "${task}_n30" "$model" "${tag}_signal_n30_t32768_rp120" gate 30 "$keep"
  if ! metric_at_least "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" accuracy "$signal_floor"; then
    skip_stage "${task}_n100" "n=30 promotion floor failed"
    skip_stage "${task}_n560" "n=30 promotion floor failed"
    return
  fi
  eval_sharded "${task}_n100" "$model" "${tag}_gate_t32768_rp120" gate all "$keep"
  if ! metric_at_least "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" accuracy "$gate_floor"; then
    skip_stage "${task}_n560" "n=100 promotion floor failed"
    return
  fi
  eval_sharded "${task}_n560" "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all "$keep"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 18 is already complete"
  "$PYTHON" scripts/57_collect_round18.py
  progress show
  exit 0
fi

echo "ROUND 18 / PHASE 0: preflight and exact-source audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 85
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  run_heartbeat "rebuild short2500 source" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/09_brevity_sft.py --traces "$TRACES" --out "$SHORT_SOURCE" \
    --epochs 1 --batch-size 1 --grad-accum 16 --lr 5e-5 --lora-rank 16 \
    --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 --seed 6013 \
    --device cuda:0
fi
if [[ ! -f "$ACTIVATION_CACHE" ]]; then
  mkdir -p "$(dirname "$ACTIVATION_CACHE")"
  run_heartbeat "recapture seed-1501 activation moments" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 96 \
    --max-length 4096 --seed 1501 --position-region sequence \
    --completion-window 512 --device cuda:0 --out "$ACTIVATION_CACHE"
fi
if [[ ! -f "$FULL_FISHER_CACHE" || ! -f "$FULL_FISHER_CACHE.json" ]]; then
  mkdir -p "$(dirname "$FULL_FISHER_CACHE")"
  clean_path "$FULL_FISHER_CACHE"
  clean_path "$FULL_FISHER_CACHE.json"
  run_heartbeat "recapture full-completion Fisher" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/51_capture_fisher_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 32 \
    --max-length 1024 --seed 1701 --loss-region completion --device cuda:0 \
    --out "$FULL_FISHER_CACHE"
fi
if [[ ! -f "$B_ARTIFACT" || ! -f "$B_KEEP_IDS" ]]; then
  echo "Missing canonical Round-13 B frontier. It is intentionally not rebuilt because" >&2
  echo "Round 16 proved that a rebuild is not bit/accuracy identical: $B_ARTIFACT" >&2
  exit 2
fi
complete_stage preflight

echo "ROUND 18 / PHASE 1: freeze the proven C base and capture answer-tail Fisher"
start_stage c_base
if [[ ! -f "$C_BASE_ALLOCATION" ]]; then
  mkdir -p "$(dirname "$C_BASE_ALLOCATION")"
  if [[ -f "$R15_ALLOCATION" ]]; then
    cp "$R15_ALLOCATION" "$C_BASE_ALLOCATION"
  else
    run_heartbeat "rebuild exact seed-1501 base allocation" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/33_build_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --sensitivity-cache "$ACTIVATION_CACHE" \
      --objective activation --budget 3350000000 --row-block 64 --group-size 128 \
      --device cuda:0 --report-only --out "$(dirname "$C_BASE_ALLOCATION")"
  fi
fi
"$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["row_block"]==64; assert r["group_size"]==128; assert r["total_bytes"]==3349982464, r["total_bytes"]' "$C_BASE_ALLOCATION"
cp "$C_BASE_ALLOCATION" "$ROUND_DIR/live-c-base-allocation.json"
complete_stage c_base

start_stage tail_fisher
if [[ ! -f "$TAIL_FISHER_CACHE" || ! -f "$TAIL_FISHER_CACHE.json" ]]; then
  clean_path "$TAIL_FISHER_CACHE"
  clean_path "$TAIL_FISHER_CACHE.json"
  run_heartbeat "capture final-128-token Fisher moments" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/51_capture_fisher_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 32 \
    --max-length 1024 --seed 1801 --loss-region tail --tail-tokens 128 \
    --device cuda:0 --out "$TAIL_FISHER_CACHE"
fi
cp "$TAIL_FISHER_CACHE.json" "$ROUND_DIR/live-tail-fisher.json"
complete_stage tail_fisher

build_allocation() {
  local tag="$1" objective="$2" cache="$3" task="$4"
  local out="$ALLOCATION_ROOT/$tag"
  start_stage "$task"
  if [[ ! -f "$out/block_adaptive_report.json" ]]; then
    clean_path "$out"
    run_heartbeat "allocate $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/33_build_block_adaptive_c.py --model "$SHORT_SOURCE" \
      --sensitivity-cache "$cache" --objective "$objective" --budget 3359000000 \
      --row-block 64 --group-size 128 --base-allocation "$C_BASE_ALLOCATION" \
      --device cuda:0 --report-only --out "$out"
  fi
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["objective"]==sys.argv[2]; assert r["total_bytes"]<=3359000000; assert r["base_total_bytes"]==3349982464; assert r["added_bytes"]>0; assert r["upgrade_blocks"]>0; assert r["downgrade_blocks"]==0' "$out/block_adaptive_report.json" "$objective"
  cp "$out/block_adaptive_report.json" "$ROUND_DIR/live-$tag-allocation.json"
  complete_stage "$task"
}

echo "ROUND 18 / PHASE 2: monotonic C enhancement portfolio"
build_allocation c_nested_act activation "$ACTIVATION_CACHE" c_act_allocate
build_allocation c_nested_weight weight "$ACTIVATION_CACHE" c_weight_allocate
build_allocation c_nested_fisher fisher "$FULL_FISHER_CACHE" c_fisher_allocate
build_allocation c_nested_tail fisher "$TAIL_FISHER_CACHE" c_tail_allocate

echo "ROUND 18 / PHASE 3: shared B teacher evidence and canonical restore"
start_stage teacher_cache
if [[ ! -f "$TEACHER_CACHE" || ! -f "$TEACHER_CACHE.json" ]]; then
  clean_path "$TEACHER_CACHE"
  clean_path "$TEACHER_CACHE.json"
  run_heartbeat "cache top-k teacher distributions" \
    env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/53_cache_teacher_topk.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --keep-ids "$B_KEEP_IDS" \
    --max-trace-tokens 2500 --max-length 1024 --top-k 64 --temperature 2 \
    --device cuda:0 --out "$TEACHER_CACHE"
fi
cp "$TEACHER_CACHE.json" "$ROUND_DIR/live-teacher-cache.json"
complete_stage teacher_cache

start_stage b_restore
if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B_BASE_RESTORE"
  run_heartbeat "restore canonical B frontier" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token \
    --out "$B_BASE_RESTORE"
fi
complete_stage b_restore

build_and_run_c() {
  local tag="$1" task="$2"
  local allocation="$ALLOCATION_ROOT/$tag/block_adaptive_report.json"
  local artifact="$ARTIFACT_ROOT/$tag.pt"
  local restore="$RESTORE_ROOT/$tag"
  local expected
  expected="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_bytes"])' "$allocation")"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then
    echo "[resume] completed physical C candidate: $tag"
    clean_path "$restore"
    return
  fi
  start_stage "${task}_pack"
  if [[ ! -f "$artifact" || ! -f "$artifact.json" ]]; then
    clean_artifact "$artifact"
    run_heartbeat "pack $tag" "$PYTHON" scripts/36_pack_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --allocation-report "$allocation" \
      --scale-normalization none --ceiling-bytes 3360000000 --out "$artifact"
  fi
  "$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$artifact" \
    --ceiling-bytes 3360000000 --expected-row-block 64 \
    --expected-tensor-bytes "$expected" --expected-scale-normalization none
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  if [[ ! -f "$restore/block_adaptive_restore.json" ]]; then
    clean_path "$restore"
    run_heartbeat "restore $tag" "$PYTHON" scripts/37_restore_block_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --artifact "$artifact" --out "$restore"
  fi
  complete_stage "${task}_pack"
  run_band "$restore" "$tag" C "$task"
  clean_path "$restore"
}

echo "ROUND 18 / PHASE 4: physical C generation funnel"
build_and_run_c c_nested_act c_act
build_and_run_c c_nested_weight c_weight
build_and_run_c c_nested_fisher c_fisher
build_and_run_c c_nested_tail c_tail

build_and_run_b() {
  local tag="$1" objective="$2" task="$3"
  local adapter="$ADAPTER_ROOT/$tag"
  local package="$PACKAGE_ROOT/$tag.json"
  local candidate="$RESTORE_ROOT/$tag"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then
    echo "[resume] completed physical B candidate: $tag"
    clean_path "$candidate"
    return
  fi
  start_stage "${task}_train"
  if [[ ! -f "$adapter/training_report.json" ]]; then
    clean_path "$adapter"
    run_heartbeat "train $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/54_distill_quantized_adapter.py --model "$B_BASE_RESTORE" \
      --teacher-cache "$TEACHER_CACHE" --adapter-out "$adapter" \
      --objective "$objective" --epochs 2 --grad-accum 16 --lr 2e-5 \
      --lora-rank 8 --lora-alpha 16 --mix-alpha .5 --seed 1801 --device cuda:0
  fi
  cp "$adapter/training_report.json" "$ROUND_DIR/live-$tag-training.json"
  complete_stage "${task}_train"

  start_stage "${task}_apply"
  "$PYTHON" scripts/55_validate_adapter_representation.py \
    --base-artifact "$B_ARTIFACT" --keep-ids "$B_KEEP_IDS" --adapter "$adapter" \
    --ceiling-bytes 1682400000 --expected-rank 8 --out "$package"
  cp "$package" "$ROUND_DIR/live-$tag-package.json"
  if [[ ! -f "$candidate/adapter_restore_report.json" ]]; then
    clean_path "$candidate"
    run_heartbeat "apply $tag from physical representation" \
      env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$B_BASE_RESTORE" --adapter "$adapter" --keep-ids "$B_KEEP_IDS" \
      --device cuda:0 --out "$candidate"
  fi
  complete_stage "${task}_apply"
  run_band "$candidate" "$tag" B "$task" "fixed:$B_KEEP_IDS"
  clean_path "$candidate"
}

echo "ROUND 18 / PHASE 5: post-quantization B recovery portfolio"
build_and_run_b b_postq_hard_r8 hard b_hard
build_and_run_b b_postq_kl_r8 kl b_kl
build_and_run_b b_postq_mixed_r8 mixed b_mixed
build_and_run_b b_postq_jsd_r8 jsd b_jsd

echo "ROUND 18 / PHASE 6: rich evidence and bounded cleanup"
start_stage collect
"$PYTHON" scripts/57_collect_round18.py
complete_stage collect

C_BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r18_checkpoint_refinement')
rows=[]
for tag in ('c_nested_act','c_nested_weight','c_nested_fisher','c_nested_tail'):
    path=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
    if path.is_file(): rows.append((json.loads(path.read_text())['overall']['accuracy'], tag))
print(max(rows)[1] if rows and max(rows)[0] > .932 else '')
PY
)"
for tag in c_nested_act c_nested_weight c_nested_fisher c_nested_tail; do
  if [[ "$tag" != "$C_BEST" ]]; then clean_artifact "$ARTIFACT_ROOT/$tag.pt"; fi
done

B_BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r18_checkpoint_refinement')
rows=[]
for tag in ('b_postq_hard_r8','b_postq_kl_r8','b_postq_mixed_r8','b_postq_jsd_r8'):
    path=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
    if path.is_file(): rows.append((json.loads(path.read_text())['overall']['accuracy'], tag))
print(max(rows)[1] if rows and max(rows)[0] > .879 else '')
PY
)"
for tag in b_postq_hard_r8 b_postq_kl_r8 b_postq_mixed_r8 b_postq_jsd_r8; do
  if [[ "$tag" != "$B_BEST" ]]; then clean_path "$ADAPTER_ROOT/$tag"; fi
done
clean_path "$B_BASE_RESTORE"
clean_path "$TEACHER_CACHE"
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 18 COMPLETE"
