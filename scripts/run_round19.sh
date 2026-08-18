#!/usr/bin/env bash
# Round 19: replicate and deepen the provisional Round-18 B/C frontiers.
set -euo pipefail

GPU_IDS="${1:?usage: run_round19.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND19_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND19_HEARTBEAT_SECONDS:-600}"
ROUND="r19_replication_distillation"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r19"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
CHECKPOINT_ROOT="checkpoints/r19"
SENSITIVITY_ROOT="$CHECKPOINT_ROOT/sensitivity"
ALLOCATION_ROOT="$CHECKPOINT_ROOT/allocations"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
RESTORE_ROOT="$CHECKPOINT_ROOT/restores"
ADAPTER_ROOT="$CHECKPOINT_ROOT/adapters"
PACKAGE_ROOT="$CHECKPOINT_ROOT/packages"
TEACHER_ROOT="$CHECKPOINT_ROOT/teacher"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
R16_BASE_ALLOCATION="checkpoints/r16/source/c_seed1501_allocation/block_adaptive_report.json"
R18_WIN_ALLOCATION="checkpoints/r18/allocations/c_nested_tail/block_adaptive_report.json"
R18_TAIL_FISHER="checkpoints/r18/sensitivity/tail_fisher_seed1801.pt"
TAIL_REP_FISHER="$SENSITIVITY_ROOT/tail128_seed1901.pt"
EOS_FISHER="$SENSITIVITY_ROOT/eos_seed1902.pt"
TAIL_CONSENSUS="$SENSITIVITY_ROOT/tail128_consensus_1801_1901.pt"
B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_KEEP_IDS="$B_ARTIFACT.keep_ids.json"
B_BASE_RESTORE="$RESTORE_ROOT/b_frontier"
TEACHER_K64T2="$TEACHER_ROOT/short_topk64_t2.pt"
TEACHER_K100T1="$TEACHER_ROOT/short_topk100_t1.pt"
export EAIMATH_LOG_DIR="$LOG_DIR"

if ! [[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] || (( HEARTBEAT_SECONDS < 300 )); then
  echo "ROUND19_HEARTBEAT_SECONDS must be an integer >= 300" >&2
  exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$SENSITIVITY_ROOT" "$ALLOCATION_ROOT" \
  "$ARTIFACT_ROOT" "$RESTORE_ROOT" "$ADAPTER_ROOT" "$PACKAGE_ROOT" "$TEACHER_ROOT"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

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
    echo "deleted reproducible intermediate: $target"
  fi
}
clean_artifact() { clean_path "$1"; clean_path "$1.json"; clean_path "$1.keep_ids.json"; }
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
  case "$band" in B) signal_floor=.70; gate_floor=.82 ;; C) signal_floor=.85; gate_floor=.91 ;; esac
  eval_sharded "${task}_n30" "$model" "${tag}_signal_n30_t32768_rp120" gate 30 "$keep"
  if ! metric_at_least "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" accuracy "$signal_floor"; then
    skip_stage "${task}_n100" "n=30 promotion floor failed"; skip_stage "${task}_n560" "n=30 promotion floor failed"; return
  fi
  eval_sharded "${task}_n100" "$model" "${tag}_gate_t32768_rp120" gate all "$keep"
  if ! metric_at_least "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" accuracy "$gate_floor"; then
    skip_stage "${task}_n560" "n=100 promotion floor failed"; return
  fi
  eval_sharded "${task}_n560" "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all "$keep"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 19 is already complete"; "$PYTHON" scripts/59_collect_round19.py; progress show; exit 0
fi

echo "ROUND 19 / PHASE 0: preflight and retained-frontier audit"
start_stage preflight
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 85
for required in "$SHORT_SOURCE/training_report.json" "$R16_BASE_ALLOCATION" \
  "$R18_WIN_ALLOCATION" "$R18_TAIL_FISHER" "$B_ARTIFACT" "$B_KEEP_IDS"; do
  [[ -e "$required" ]] || { echo "missing retained prerequisite: $required" >&2; exit 2; }
done
"$PYTHON" -c 'import json,sys; b=json.load(open(sys.argv[1])); w=json.load(open(sys.argv[2])); assert b["total_bytes"]==3349982464; assert w["base_total_bytes"]==3349982464; assert w["total_bytes"]==3358985472; assert w["downgrade_blocks"]==0' "$R16_BASE_ALLOCATION" "$R18_WIN_ALLOCATION"
complete_stage preflight

echo "ROUND 19 / PHASE 1: independent termination-sensitivity fields"
start_stage tail_rep_fisher
if [[ ! -f "$TAIL_REP_FISHER" || ! -f "$TAIL_REP_FISHER.json" ]]; then
  clean_path "$TAIL_REP_FISHER"; clean_path "$TAIL_REP_FISHER.json"
  run_heartbeat "capture independent tail-128 Fisher" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/51_capture_fisher_sensitivity.py --model "$SHORT_SOURCE" \
    --traces "$TRACES" --num-samples 32 --max-length 1024 --seed 1901 \
    --loss-region tail --tail-tokens 128 --device cuda:0 --out "$TAIL_REP_FISHER"
fi
cp "$TAIL_REP_FISHER.json" "$ROUND_DIR/live-tail-rep-fisher.json"
complete_stage tail_rep_fisher

start_stage eos_fisher
if [[ ! -f "$EOS_FISHER" || ! -f "$EOS_FISHER.json" ]]; then
  clean_path "$EOS_FISHER"; clean_path "$EOS_FISHER.json"
  run_heartbeat "capture EOS-only Fisher" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
    "$PYTHON" scripts/51_capture_fisher_sensitivity.py --model "$SHORT_SOURCE" \
    --traces "$TRACES" --num-samples 64 --max-length 1024 --seed 1902 \
    --loss-region eos --device cuda:0 --out "$EOS_FISHER"
fi
cp "$EOS_FISHER.json" "$ROUND_DIR/live-eos-fisher.json"
complete_stage eos_fisher

start_stage tail_consensus
if [[ ! -f "$TAIL_CONSENSUS" || ! -f "$TAIL_CONSENSUS.json" ]]; then
  clean_path "$TAIL_CONSENSUS"; clean_path "$TAIL_CONSENSUS.json"
  "$PYTHON" scripts/58_blend_fisher_sensitivity.py --mode geometric \
    --inputs "$R18_TAIL_FISHER" "$TAIL_REP_FISHER" --out "$TAIL_CONSENSUS"
fi
cp "$TAIL_CONSENSUS.json" "$ROUND_DIR/live-tail-consensus.json"
complete_stage tail_consensus

build_allocation() {
  local tag="$1" cache="$2" base="$3" budget="$4" task="$5"
  local out="$ALLOCATION_ROOT/$tag"
  start_stage "$task"
  if [[ ! -f "$out/block_adaptive_report.json" ]]; then
    clean_path "$out"
    run_heartbeat "allocate $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/33_build_block_adaptive_c.py --model "$SHORT_SOURCE" \
      --sensitivity-cache "$cache" --objective fisher --budget "$budget" \
      --row-block 64 --group-size 128 --base-allocation "$base" \
      --device cuda:0 --report-only --out "$out"
  fi
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["total_bytes"]<=int(sys.argv[2]); assert r["added_bytes"]>0; assert r["upgrade_blocks"]>0; assert r["downgrade_blocks"]==0' "$out/block_adaptive_report.json" "$budget"
  cp "$out/block_adaptive_report.json" "$ROUND_DIR/live-$tag-allocation.json"
  complete_stage "$task"
}

echo "ROUND 19 / PHASE 2: C replication, consensus, EOS, and final-byte depth"
build_allocation c_tail_rep "$TAIL_REP_FISHER" "$R16_BASE_ALLOCATION" 3359000000 c_tail_rep_allocate
build_allocation c_tail_consensus "$TAIL_CONSENSUS" "$R16_BASE_ALLOCATION" 3359000000 c_tail_consensus_allocate
build_allocation c_eos "$EOS_FISHER" "$R16_BASE_ALLOCATION" 3359000000 c_eos_allocate
build_allocation c_tail_plus "$TAIL_REP_FISHER" "$R18_WIN_ALLOCATION" 3359500000 c_tail_plus_allocate

echo "ROUND 19 / PHASE 3: teacher-cache fidelity controls and B restore"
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
build_teacher teacher_k64t2 "$TEACHER_K64T2" 64 2
build_teacher teacher_k100t1 "$TEACHER_K100T1" 100 1

start_stage b_restore
if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B_BASE_RESTORE"
  run_heartbeat "restore canonical B frontier" "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$B_ARTIFACT" --embedding-fill token --out "$B_BASE_RESTORE"
fi
complete_stage b_restore

build_and_run_c() {
  local tag="$1" task="$2"
  local allocation="$ALLOCATION_ROOT/$tag/block_adaptive_report.json" artifact="$ARTIFACT_ROOT/$tag.pt" restore="$RESTORE_ROOT/$tag"
  local expected
  expected="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_bytes"])' "$allocation")"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then echo "[resume] completed C: $tag"; clean_path "$restore"; return; fi
  start_stage "${task}_pack"
  if [[ ! -f "$artifact" || ! -f "$artifact.json" ]]; then
    clean_artifact "$artifact"
    run_heartbeat "pack $tag" "$PYTHON" scripts/36_pack_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --allocation-report "$allocation" --scale-normalization none \
      --ceiling-bytes 3360000000 --out "$artifact"
  fi
  "$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$artifact" \
    --ceiling-bytes 3360000000 --expected-row-block 64 --expected-tensor-bytes "$expected" \
    --expected-scale-normalization none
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

echo "ROUND 19 / PHASE 4: physical C funnel"
build_and_run_c c_tail_rep c_tail_rep
build_and_run_c c_tail_consensus c_tail_consensus
build_and_run_c c_eos c_eos
build_and_run_c c_tail_plus c_tail_plus

build_and_run_b() {
  local tag="$1" cache="$2" rank="$3" alpha="$4" profile="$5" task="$6"
  local adapter="$ADAPTER_ROOT/$tag" package="$PACKAGE_ROOT/$tag.json" candidate="$RESTORE_ROOT/$tag"
  if [[ -f "$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json" ]]; then echo "[resume] completed B: $tag"; clean_path "$candidate"; return; fi
  start_stage "${task}_train"
  if [[ ! -f "$adapter/training_report.json" ]]; then
    clean_path "$adapter"
    local position_args=()
    [[ "$profile" == uniform ]] || position_args=(--position-profile tail --tail-positions 128)
    run_heartbeat "train $tag" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" \
      "$PYTHON" scripts/54_distill_quantized_adapter.py --model "$B_BASE_RESTORE" \
      --teacher-cache "$cache" --adapter-out "$adapter" --objective jsd \
      --epochs 2 --grad-accum 16 --lr 2e-5 --lora-rank "$rank" --lora-alpha "$alpha" \
      --seed 1901 --device cuda:0 --save-best "${position_args[@]}"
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
  run_band "$candidate" "$tag" B "$task" "fixed:$B_KEEP_IDS"
  clean_path "$candidate"
}

echo "ROUND 19 / PHASE 5: best-step, rank, cache-fidelity, and tail-JSD B portfolio"
build_and_run_b b_jsd_r8_best "$TEACHER_K64T2" 8 16 uniform b_r8_best
build_and_run_b b_jsd_r14_best "$TEACHER_K64T2" 14 28 uniform b_r14_best
build_and_run_b b_jsd_r14_k100t1 "$TEACHER_K100T1" 14 28 uniform b_k100t1
build_and_run_b b_jsd_r14_tail "$TEACHER_K64T2" 14 28 tail b_tail

echo "ROUND 19 / PHASE 6: evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/59_collect_round19.py
complete_stage collect

C_BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r19_replication_distillation'); rows=[]
for tag in ('c_tail_rep','c_tail_consensus','c_eos','c_tail_plus'):
 p=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
 if p.is_file(): rows.append((json.loads(p.read_text())['overall']['accuracy'],tag))
print(max(rows)[1] if rows and max(rows)[0] > .946 else '')
PY
)"
for tag in c_tail_rep c_tail_consensus c_eos c_tail_plus; do [[ "$tag" == "$C_BEST" ]] || clean_artifact "$ARTIFACT_ROOT/$tag.pt"; done
B_BEST="$($PYTHON - <<'PY'
import json
from pathlib import Path
root=Path('experiments/rounds/r19_replication_distillation'); rows=[]
for tag in ('b_jsd_r8_best','b_jsd_r14_best','b_jsd_r14_k100t1','b_jsd_r14_tail'):
 p=root/f'{tag}_checkpoint_t32768_rp120'/'summary.json'
 if p.is_file(): rows.append((json.loads(p.read_text())['overall']['accuracy'],tag))
print(max(rows)[1] if rows and max(rows)[0] > .896 else '')
PY
)"
for tag in b_jsd_r8_best b_jsd_r14_best b_jsd_r14_k100t1 b_jsd_r14_tail; do [[ "$tag" == "$B_BEST" ]] || clean_path "$ADAPTER_ROOT/$tag"; done
clean_path "$B_BASE_RESTORE"
clean_path "$TEACHER_K64T2"; clean_path "$TEACHER_K64T2.json"
clean_path "$TEACHER_K100T1"; clean_path "$TEACHER_K100T1.json"
clean_path "$TAIL_REP_FISHER"; clean_path "$TAIL_REP_FISHER.json"
clean_path "$EOS_FISHER"; clean_path "$EOS_FISHER.json"
clean_path "$TAIL_CONSENSUS"; clean_path "$TAIL_CONSENSUS.json"
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 19 COMPLETE"
