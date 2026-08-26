#!/usr/bin/env bash
# Round 31: on-policy concise self-distillation on the retained R13 frontier.
set -euo pipefail

GPU_IDS="${1:?usage: run_round31.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND31_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND31_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND31_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r31_onpolicy_frontier"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r31"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
R13="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$R13.keep_ids.json"
ROOT="checkpoints/r31"
RESTORES="$ROOT/restores"
ADAPTERS="$ROOT/adapters"
PACKAGES="$ROOT/packages"
TEACHER="$ROOT/teacher"
SNAPSHOT="$ROOT/rollout-problems.jsonl"
SNAPSHOT_REPORT="$ROOT/rollout-problems.json"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(gkd_identity_rkl crisp_concise_rkl_lr1 crisp_concise_rkl_lr5 crisp_adaptive_rkl crisp_concise_jsd crisp_trajectory_rkl crisp_refresh2)
BASE_CANDIDATES=(gkd_identity_rkl crisp_concise_rkl_lr1 crisp_concise_rkl_lr5 crisp_adaptive_rkl crisp_concise_jsd crisp_trajectory_rkl)
export EAIMATH_LOG_DIR="$LOG_DIR"

(( NUM_GPUS >= 1 )) || { echo "provide at least one physical GPU id" >&2; exit 2; }
[[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] && (( HEARTBEAT_SECONDS >= 900 )) || {
  echo "ROUND31_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2; }
"$PYTHON" -c 'import sys; x=float(sys.argv[1]); raise SystemExit(0 if .70<=x<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || { echo "ROUND31_GPU_MEMORY_UTILIZATION must lie in [0.70, 0.95]" >&2; exit 2; }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."; unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORES" "$ADAPTERS" "$PACKAGES" "$TEACHER"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 31 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; training arms are data-parallel by candidate; vLLM=$GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }
clean_path() { "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else (p.unlink() if p.exists() else None)' "$1"; }
run_heartbeat() {
  local label="$1"; shift; "$@" & local pid=$!
  ( while kill -0 "$pid" 2>/dev/null; do sleep "$HEARTBEAT_SECONDS"; if kill -0 "$pid" 2>/dev/null; then echo "[heartbeat] still running: $label"; progress show; fi; done ) & local monitor=$!
  trap 'pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true' INT TERM
  set +e; wait "$pid"; local status=$?; set -e; trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; return "$status"
}
wait_group() {
  local label="$1"; shift; local pids=("$@") status=0
  ( while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] still running: $label"; progress show; done ) & local monitor=$!
  trap 'for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true; done' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done; trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; return "$status"
}
selected() { "$PYTHON" -c 'import json,sys; x=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in x.get("selected",[]) else 1)' "$1" "$2"; }
eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6" seed="$7" max_tokens="${8:-32768}"
  if [[ -f "$ROUND_DIR/$tag/summary.json" ]]; then complete_stage "$task"; return; fi
  local limit_args=(); [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$suite" --examples-file "$snapshot" "${limit_args[@]}" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$KEEP_IDS" \
    --max-new-tokens "$max_tokens" --temperature 0 --repetition-penalty 1.20 --seed "$seed" \
    --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}
rollout_one() {
  local task="$1" model="$2" tag="$3" seed="$4"
  if [[ -f "$ROUND_DIR/$tag/summary.json" && -f "$ROUND_DIR/$tag/generations.jsonl" ]]; then complete_stage "$task"; return; fi
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets gate --examples-file "$SNAPSHOT" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$KEEP_IDS" \
    --max-new-tokens 8192 --temperature 1 --top-p 1 --top-k -1 --repetition-penalty 1 \
    --seed "$seed" --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}
cache_one() {
  local task="$1" profile="$2" model="$3" generations="$4" hidden="$5"
  local out="$TEACHER/$profile.pt"
  if [[ -f "$out" && -f "$out.json" ]]; then complete_stage "$task"; return; fi
  clean_path "$out"; clean_path "$out.json"; start_stage "$task"
  local hidden_args=(); [[ "$hidden" == yes ]] && hidden_args=(--hidden-layers 8 16 24 32)
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" run_heartbeat "teacher cache $profile" "$PYTHON" \
    scripts/119_cache_round31_onpolicy.py --model "$model" --examples "$SNAPSHOT" \
    --generations "$generations" --keep-ids "$KEEP_IDS" --profile "${profile%%_*}" \
    --out "$out" --max-length 4096 --max-response-tokens 3072 --max-positions 1024 \
    --top-k 256 --temperature 1 "${hidden_args[@]}" --device cuda:0
  cp "$out.json" "$ROUND_DIR/teacher-$profile.json"; complete_stage "$task"
}
cache_build() {
  local profile="$1" model="$2" generations="$3" hidden="$4"
  local out="$TEACHER/$profile.pt"
  local hidden_args=(); [[ "$hidden" == yes ]] && hidden_args=(--hidden-layers 8 16 24 32)
  "$PYTHON" scripts/119_cache_round31_onpolicy.py --model "$model" --examples "$SNAPSHOT" \
    --generations "$generations" --keep-ids "$KEEP_IDS" --profile "${profile%%_*}" \
    --out "$out" --max-length 4096 --max-response-tokens 3072 --max-positions 1024 \
    --top-k 256 --temperature 1 "${hidden_args[@]}" --device cuda:0
}
train_one() {
  local candidate="$1" cache="$2" objective="$3" lr="$4" seed="$5" init="${6:-}"
  local out="$ADAPTERS/$candidate"
  [[ -f "$out/training_report.json" ]] && { echo "[resume] trained $candidate"; return; }
  clean_path "$out"; local init_args=(); [[ -n "$init" ]] && init_args=(--init-adapter "$init")
  "$PYTHON" scripts/120_train_round31_onpolicy.py --model "$RESTORES/r13" \
    --teacher-cache "$cache" --adapter-out "$out" --objective "$objective" \
    --epochs 1 --grad-accum 16 --lr "$lr" --lora-rank 8 --lora-alpha 16 \
    --validation-records 32 --validation-every 4 --seed "$seed" --device cuda:0 \
    "${init_args[@]}"
}
package_restore() {
  local candidate="$1"
  local task_package="package_$candidate" task_restore="restore_$candidate"
  start_stage "$task_package"
  "$PYTHON" scripts/55_validate_adapter_representation.py --base-artifact "$R13" \
    --keep-ids "$KEEP_IDS" --adapter "$ADAPTERS/$candidate" --ceiling-bytes 1682400000 \
    --expected-rank 8 --out "$PACKAGES/$candidate.json"
  complete_stage "$task_package"; start_stage "$task_restore"
  if [[ ! -f "$RESTORES/$candidate/adapter_restore_report.json" ]]; then
    clean_path "$RESTORES/$candidate"
    run_heartbeat "apply adapter $candidate" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$RESTORES/r13" --adapter "$ADAPTERS/$candidate" --keep-ids "$KEEP_IDS" \
      --out "$RESTORES/$candidate" --device cpu
  fi
  complete_stage "$task_restore"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then echo "[resume] Round 31 already complete"; "$PYTHON" scripts/122_collect_round31.py; progress show; exit 0; fi

echo "ROUND 31 / PHASE 0: environment, retained frontier, and disk audit"
start_stage preflight; ./scripts/setup_round31.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" --min-free-disk-gb 240 --recommended-free-disk-gb 480
complete_stage preflight
start_stage restore_r13
if [[ ! -f "$RESTORES/r13/artifact_restore.json" ]]; then clean_path "$RESTORES/r13"; run_heartbeat "restore R13" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" --artifact "$R13" --embedding-fill token --out "$RESTORES/r13"; fi
complete_stage restore_r13

echo "ROUND 31 / PHASE 1: frozen student-visited rollout population"
start_stage snapshot
if [[ ! -f "$SNAPSHOT" || ! -f "$SNAPSHOT_REPORT" ]]; then clean_path "$SNAPSHOT"; clean_path "$SNAPSHOT_REPORT"; "$PYTHON" scripts/118_prepare_round31_rollouts.py --traces "$TRACES" --out "$SNAPSHOT" --report "$SNAPSHOT_REPORT" --num-problems 384 --seed 3101; fi
complete_stage snapshot
rollout_one rollout_base "$RESTORES/r13" student_rollout_base 3101

echo "ROUND 31 / PHASE 2: identity, concise, and difficulty-adaptive teachers"
CASES=("identity|no" "concise|yes" "adaptive|no")
for wave_start in $(seq 0 "$NUM_GPUS" 2); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 3 )) || break
    IFS='|' read -r profile hidden <<<"${CASES[$index]}"; out="$TEACHER/$profile.pt"
    if [[ -f "$out" && -f "$out.json" ]]; then complete_stage "cache_$profile"; continue; fi
    clean_path "$out"; clean_path "$out.json"; start_stage "cache_$profile"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" cache_build "$profile" "$SOURCE" \
      "$ROUND_DIR/student_rollout_base/generations.jsonl" "$hidden" >"$LOG_DIR/cache-$profile.log" 2>&1 &
    pids+=($!); active+=("$profile")
  done
  (( ${#pids[@]} )) && wait_group "Round-31 teacher-cache wave" "${pids[@]}"
  for profile in "${active[@]}"; do
    [[ -f "$TEACHER/$profile.pt" && -f "$TEACHER/$profile.pt.json" ]] || { echo "cache failed: $profile" >&2; exit 1; }
    cp "$TEACHER/$profile.pt.json" "$ROUND_DIR/teacher-$profile.json"; complete_stage "cache_$profile"
  done
done

echo "ROUND 31 / PHASE 3: six causal on-policy training arms"
SPECS=(
  "gkd_identity_rkl|identity|reverse_kl|5e-6|3101"
  "crisp_concise_rkl_lr1|concise|reverse_kl|1e-6|3101"
  "crisp_concise_rkl_lr5|concise|reverse_kl|5e-6|3101"
  "crisp_adaptive_rkl|adaptive|reverse_kl|5e-6|3101"
  "crisp_concise_jsd|concise|jsd|5e-6|3101"
  "crisp_trajectory_rkl|concise|reverse_kl_trajectory|5e-6|3101"
)
for wave_start in $(seq 0 "$NUM_GPUS" 5); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 6 )) || break
    IFS='|' read -r candidate cache objective lr seed <<<"${SPECS[$index]}"
    start_stage "train_$candidate"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" train_one "$candidate" "$TEACHER/$cache.pt" "$objective" "$lr" "$seed" >"$LOG_DIR/train-$candidate.log" 2>&1 &
    pids+=($!); active+=("$candidate")
  done
  (( ${#pids[@]} )) && wait_group "Round-31 on-policy training wave" "${pids[@]}"
  for candidate in "${active[@]}"; do [[ -f "$ADAPTERS/$candidate/training_report.json" ]] || { echo "training failed: $candidate" >&2; exit 1; }; complete_stage "train_$candidate"; done
done

echo "ROUND 31 / PHASE 4: physical accounting, restores, and n=30 causal screen"
eval_one n30_r13 "$RESTORES/r13" b_r13_n30 "$GATE" gate 30 3100
for candidate in "${BASE_CANDIDATES[@]}"; do
  package_restore "$candidate"
  eval_one "n30_$candidate" "$RESTORES/$candidate" "b_${candidate}_n30" "$GATE" gate 30 3100
done

echo "ROUND 31 / PHASE 5: one genuine iterative self-policy refresh"
rollout_one rollout_refresh2 "$RESTORES/crisp_concise_rkl_lr5" student_rollout_refresh2 3102
cache_one cache_refresh2 "concise_refresh2" "$RESTORES/crisp_concise_rkl_lr5" "$ROUND_DIR/student_rollout_refresh2/generations.jsonl" no
start_stage train_crisp_refresh2
CUDA_VISIBLE_DEVICES="$BUILD_GPU" run_heartbeat "iterative self-policy refresh" train_one crisp_refresh2 "$TEACHER/concise_refresh2.pt" reverse_kl 1e-6 3107 "$ADAPTERS/crisp_concise_rkl_lr5"
complete_stage train_crisp_refresh2
package_restore crisp_refresh2
eval_one n30_crisp_refresh2 "$RESTORES/crisp_refresh2" b_crisp_refresh2_n30 "$GATE" gate 30 3100
start_stage select_n30; "$PYTHON" scripts/121_select_round31.py --round-dir "$ROUND_DIR" --tier n30 --out "$ROUND_DIR/live-selection-n30.json"; complete_stage select_n30

echo "ROUND 31 / PHASE 6: repeated n=100 promotion"
for suffix in a b; do seed=3101; [[ "$suffix" == b ]] && seed=3102; eval_one "r13_n100_$suffix" "$RESTORES/r13" "b_r13_n100_$suffix" "$GATE" gate 100 "$seed"; done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3101; [[ "$suffix" == b ]] && seed=3102
    if selected "$ROUND_DIR/live-selection-n30.json" "$candidate"; then eval_one "n100_${candidate}_$suffix" "$RESTORES/$candidate" "b_${candidate}_n100_$suffix" "$GATE" gate 100 "$seed"; else skip_stage "n100_${candidate}_$suffix" "not in frozen n=30 top three"; fi
  done
done
start_stage select_n100; "$PYTHON" scripts/121_select_round31.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"; complete_stage select_n100

echo "ROUND 31 / PHASE 7: repeated n=560 frontier decision"
for suffix in a b; do seed=3101; [[ "$suffix" == b ]] && seed=3102; eval_one "r13_n560_$suffix" "$RESTORES/r13" "b_r13_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed"; done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3101; [[ "$suffix" == b ]] && seed=3102
    if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then eval_one "n560_${candidate}_$suffix" "$RESTORES/$candidate" "b_${candidate}_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed"; else skip_stage "n560_${candidate}_$suffix" "not in frozen n=100 top two"; fi
  done
done
start_stage select_n560; "$PYTHON" scripts/121_select_round31.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"; complete_stage select_n560

echo "ROUND 31 / PHASE 8: matched 65k termination evidence"
eval_one term65_r13 "$RESTORES/r13" b_r13_term65 "$TERMINATION" checkpoint all 3103 65536
for candidate in "${CANDIDATES[@]}"; do
  if selected "$ROUND_DIR/live-selection-n560.json" "$candidate"; then eval_one "term65_$candidate" "$RESTORES/$candidate" "b_${candidate}_term65" "$TERMINATION" checkpoint all 3103 65536; else skip_stage "term65_$candidate" "not the frozen n=560 winner"; fi
done

echo "ROUND 31 / PHASE 9: evidence and bounded cleanup"
start_stage collect; "$PYTHON" scripts/122_collect_round31.py | tee "$ROUND_DIR/final-evidence.txt"; complete_stage collect
start_stage cleanup
clean_path "$RESTORES"; for cache in "$TEACHER"/*.pt; do [[ -e "$cache" ]] && clean_path "$cache"; done
touch "$STATE_DIR/round.complete"; complete_stage cleanup; progress show
echo "ROUND 31 COMPLETE"
