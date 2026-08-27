#!/usr/bin/env bash
# Round 33: measurement audit and outcome-preference trajectory repair.
set -euo pipefail

GPU_IDS="${1:?usage: run_round33.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
PYTHON="${ROUND33_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND33_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND33_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r33_outcome_preference"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r33"
PROGRESS_STATE="$STATE_DIR/progress.json"
PROGRESS_MANIFEST="$ROUND_DIR/progress-manifest.json"
SOURCE="checkpoints/r14_qwen3.5_short2500"
R13="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$R13.keep_ids.json"
R31_ADAPTER="checkpoints/r31/adapters/gkd_identity_rkl"
ROOT="checkpoints/r33"
RESTORES="$ROOT/restores"
ADAPTERS="$ROOT/adapters"
PACKAGES="$ROOT/packages"
SNAPSHOT="$ROOT/rollout-problems.jsonl"
SNAPSHOT_REPORT="$ROOT/rollout-problems.json"
PAIRS="$ROOT/preferences.jsonl"
ANCHORS="$ROOT/anchors.jsonl"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(sft_gold_r8 simpo_full_r8 simpo_boundary_r8 simpo_anchor_r8 simpo_unlikelihood_r8 simpo_routed_r8)
CONTROLS=(r13 r31_identity)
export EAIMATH_LOG_DIR="$LOG_DIR"

(( NUM_GPUS >= 1 )) || { echo "provide at least one physical GPU id" >&2; exit 2; }
[[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] && (( HEARTBEAT_SECONDS >= 900 )) || {
  echo "ROUND33_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2; }
"$PYTHON" -c 'import sys; x=float(sys.argv[1]); raise SystemExit(0 if .70<=x<=.95 else 1)' \
  "$GPU_MEMORY_UTILIZATION" || { echo "ROUND33_GPU_MEMORY_UTILIZATION must lie in [0.70, 0.95]" >&2; exit 2; }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESTORES" "$ADAPTERS" "$PACKAGES" "$ROUND_DIR/replay"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 33 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: all $NUM_GPUS supplied GPUs; training arms use one GPU each; vLLM=$GPU_MEMORY_UTILIZATION"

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
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
wait_group() {
  local label="$1"; shift; local pids=("$@") status=0
  ( while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] still running: $label"; progress show; done ) & local monitor=$!
  trap 'for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true; done' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM; kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
selected() { "$PYTHON" -c 'import json,sys; x=json.load(open(sys.argv[1])); raise SystemExit(0 if sys.argv[2] in x.get("selected",[]) else 1)' "$1" "$2"; }

eval_one() {
  local task="$1" model="$2" tag="$3" snapshot="$4" suite="$5" limit="$6" seed="$7" max_tokens="${8:-32768}" mode="${9:-deterministic}"
  shift 9 || true; local extras=("$@")
  if [[ -f "$ROUND_DIR/$tag/summary.json" && -f "$ROUND_DIR/$tag/generations.jsonl" ]]; then complete_stage "$task"; return; fi
  local limit_args=(); [[ "$limit" == all ]] || limit_args=(--limit "$limit")
  local prefix=(); [[ "$mode" == deterministic ]] && prefix=(env VLLM_ENABLE_V1_MULTIPROCESSING=0)
  start_stage "$task"
  run_heartbeat "$tag" "${prefix[@]}" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$suite" --examples-file "$snapshot" "${limit_args[@]}" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$KEEP_IDS" \
    --max-new-tokens "$max_tokens" --temperature 0 --repetition-penalty 1.20 --seed "$seed" \
    --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag" "${extras[@]}"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  complete_stage "$task"
}

compare_replay() {
  local task="$1" left="$2" right="$3" name="$4"
  if [[ -f "$ROUND_DIR/replay/$name.json" ]]; then complete_stage "$task"; return; fi
  start_stage "$task"
  "$PYTHON" scripts/129_compare_round33_replay.py \
    --left "$ROUND_DIR/$left/generations.jsonl" --right "$ROUND_DIR/$right/generations.jsonl" \
    --label "$name" --out "$ROUND_DIR/replay/$name.json"
  complete_stage "$task"
}

train_one() {
  local candidate="$1" objective="$2" profile="$3" anchor="$4" ul="$5" global_anchor="$6" seed="$7"
  local out="$ADAPTERS/$candidate"
  [[ -f "$out/training_report.json" ]] && { echo "[resume] trained $candidate"; return; }
  clean_path "$out"
  "$PYTHON" scripts/128_train_round33_preference.py --model "$RESTORES/r13" \
    --pairs "$PAIRS" --anchors "$ANCHORS" --keep-ids "$KEEP_IDS" --adapter-out "$out" \
    --objective "$objective" --score-profile "$profile" --max-length 8192 \
    --boundary-head 256 --boundary-tail 768 --beta 2 --margin 1 \
    --anchor-weight "$anchor" --unlikelihood-weight "$ul" --global-anchor-weight "$global_anchor" \
    --epochs 1 --grad-accum 8 --lr 5e-6 --validation-examples 48 --validation-every 8 \
    --lora-rank 8 --lora-alpha 16 --seed "$seed" --device cuda:0
}

package_restore() {
  local candidate="$1"
  start_stage "package_$candidate"
  if [[ ! -f "$PACKAGES/$candidate.json" ]]; then
    "$PYTHON" scripts/55_validate_adapter_representation.py --base-artifact "$R13" \
      --keep-ids "$KEEP_IDS" --adapter "$ADAPTERS/$candidate" --ceiling-bytes 1682400000 \
      --expected-rank 8 --out "$PACKAGES/$candidate.json"
  fi
  complete_stage "package_$candidate"; start_stage "restore_$candidate"
  if [[ ! -f "$RESTORES/$candidate/adapter_restore_report.json" ]]; then
    clean_path "$RESTORES/$candidate"
    run_heartbeat "apply adapter $candidate" "$PYTHON" scripts/56_apply_adapter.py \
      --model "$RESTORES/r13" --adapter "$ADAPTERS/$candidate" --keep-ids "$KEEP_IDS" \
      --out "$RESTORES/$candidate" --device cpu
  fi
  complete_stage "restore_$candidate"
}

progress init --manifest "$PROGRESS_MANIFEST"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 33 already complete"; "$PYTHON" scripts/131_collect_round33.py; progress show; exit 0
fi

echo "ROUND 33 / PHASE 0: environment and immutable controls"
start_stage preflight; ./scripts/setup_round33.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" --min-free-disk-gb 260 --recommended-free-disk-gb 520
complete_stage preflight
start_stage restore_r13
if [[ ! -f "$RESTORES/r13/artifact_restore.json" ]]; then
  clean_path "$RESTORES/r13"
  run_heartbeat "restore R13" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" --artifact "$R13" --embedding-fill token --out "$RESTORES/r13"
fi
complete_stage restore_r13
start_stage restore_r31_identity
if [[ ! -f "$RESTORES/r31_identity/adapter_restore_report.json" ]]; then
  clean_path "$RESTORES/r31_identity"
  run_heartbeat "apply frozen Round-31 control" "$PYTHON" scripts/56_apply_adapter.py \
    --model "$RESTORES/r13" --adapter "$R31_ADAPTER" --keep-ids "$KEEP_IDS" \
    --out "$RESTORES/r31_identity" --device cpu
fi
complete_stage restore_r31_identity

echo "ROUND 33 / PHASE 1: vLLM replay and seed audit"
eval_one audit_default_a "$RESTORES/r13" audit_default_a "$GATE" gate 100 3301 32768 default
eval_one audit_default_b "$RESTORES/r13" audit_default_b "$GATE" gate 100 3301 32768 default
compare_replay compare_default audit_default_a audit_default_b default_same_seed
eval_one audit_deterministic_a "$RESTORES/r13" audit_deterministic_a "$GATE" gate 100 3301 32768 deterministic
eval_one audit_deterministic_b "$RESTORES/r13" audit_deterministic_b "$GATE" gate 100 3301 32768 deterministic
compare_replay compare_deterministic audit_deterministic_a audit_deterministic_b deterministic_same_seed
eval_one audit_seed3302 "$RESTORES/r13" audit_seed3302 "$GATE" gate 100 3302 32768 deterministic
compare_replay compare_seed audit_deterministic_a audit_seed3302 deterministic_seed_change
eval_one audit_eager_a "$RESTORES/r13" audit_eager_a "$GATE" gate 30 3301 32768 deterministic --vllm-enforce-eager
eval_one audit_eager_b "$RESTORES/r13" audit_eager_b "$GATE" gate 30 3301 32768 deterministic --vllm-enforce-eager
compare_replay compare_eager audit_eager_a audit_eager_b eager_same_seed
eval_one audit_serial_a "$RESTORES/r13" audit_serial_a "$GATE" gate 30 3301 32768 deterministic --vllm-max-num-seqs 1
eval_one audit_serial_b "$RESTORES/r13" audit_serial_b "$GATE" gate 30 3301 32768 deterministic --vllm-max-num-seqs 1
compare_replay compare_serial audit_serial_a audit_serial_b serial_same_seed

echo "ROUND 33 / PHASE 2: deployment-matched verified preference population"
start_stage snapshot
if [[ ! -f "$SNAPSHOT" || ! -f "$SNAPSHOT_REPORT" ]]; then
  clean_path "$SNAPSHOT"; clean_path "$SNAPSHOT_REPORT"
  "$PYTHON" scripts/118_prepare_round31_rollouts.py --traces "$TRACES" --out "$SNAPSHOT" \
    --report "$SNAPSHOT_REPORT" --num-problems 685 --seed 3301 --id-prefix r33-train \
    --format-name eaimath-r33-rollout-snapshot-v1
fi
complete_stage snapshot
eval_one rollout_a "$RESTORES/r13" preference_rollout_a "$SNAPSHOT" gate all 3301 32768 deterministic
eval_one rollout_b "$RESTORES/r13" preference_rollout_b "$SNAPSHOT" gate all 3302 32768 deterministic
start_stage preferences
if [[ ! -f "$PAIRS" || ! -f "$ANCHORS" || ! -f "$ROUND_DIR/preference-report.json" ]]; then
  clean_path "$PAIRS"; clean_path "$ANCHORS"; clean_path "$ROUND_DIR/preference-report.json"
  "$PYTHON" scripts/127_prepare_round33_preferences.py --traces "$TRACES" --snapshot "$SNAPSHOT" \
    --generations "$ROUND_DIR/preference_rollout_a/generations.jsonl" "$ROUND_DIR/preference_rollout_b/generations.jsonl" \
    --pairs "$PAIRS" --anchors "$ANCHORS" --report "$ROUND_DIR/preference-report.json"
fi
complete_stage preferences

echo "ROUND 33 / PHASE 3: six causal outcome-preference arms"
SPECS=(
  "sft_gold_r8|sft|full|0|0|0|3301"
  "simpo_full_r8|simpo|full|0|0|0|3302"
  "simpo_boundary_r8|simpo|boundary|0|0|0|3303"
  "simpo_anchor_r8|simpo_anchor|boundary|0.2|0|0|3304"
  "simpo_unlikelihood_r8|simpo_unlikelihood|boundary|0|0.1|0|3305"
  "simpo_routed_r8|simpo_routed|boundary|0.2|0.1|0.1|3306"
)
for ((wave_start=0; wave_start<6; wave_start+=NUM_GPUS)); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 6 )) || break
    IFS='|' read -r candidate objective profile anchor ul global_anchor seed <<<"${SPECS[$index]}"
    start_stage "train_$candidate"; gpu="${GPU_ARRAY[$offset]}"
    CUDA_VISIBLE_DEVICES="$gpu" train_one "$candidate" "$objective" "$profile" "$anchor" "$ul" "$global_anchor" "$seed" \
      >"$LOG_DIR/train-$candidate.log" 2>&1 &
    pids+=($!); active+=("$candidate")
  done
  (( ${#pids[@]} )) && wait_group "Round-33 preference-training wave" "${pids[@]}"
  for candidate in "${active[@]}"; do
    [[ -f "$ADAPTERS/$candidate/training_report.json" ]] || { echo "training failed: $candidate" >&2; exit 1; }
    complete_stage "train_$candidate"
  done
done

echo "ROUND 33 / PHASE 4: physical accounting and coherence screen"
for candidate in "${CANDIDATES[@]}"; do
  package_restore "$candidate"
  eval_one "n30_$candidate" "$RESTORES/$candidate" "b_${candidate}_n30" "$GATE" gate 30 3300 32768 deterministic
done

echo "ROUND 33 / PHASE 5: all-arm repeated n=100 causal comparison"
for name in "${CONTROLS[@]}" "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3301; [[ "$suffix" == b ]] && seed=3302
    eval_one "n100_${name}_$suffix" "$RESTORES/$name" "b_${name}_n100_$suffix" "$GATE" gate 100 "$seed" 32768 deterministic
  done
done
start_stage select_n100; "$PYTHON" scripts/130_select_round33.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"; complete_stage select_n100

echo "ROUND 33 / PHASE 6: repeated n=560 frontier decision"
for control in "${CONTROLS[@]}"; do
  for suffix in a b; do seed=3301; [[ "$suffix" == b ]] && seed=3302
    eval_one "n560_${control}_$suffix" "$RESTORES/$control" "b_${control}_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed" 32768 deterministic
  done
done
for candidate in "${CANDIDATES[@]}"; do
  for suffix in a b; do seed=3301; [[ "$suffix" == b ]] && seed=3302
    if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then
      eval_one "n560_${candidate}_$suffix" "$RESTORES/$candidate" "b_${candidate}_n560_$suffix" "$CHECKPOINT" checkpoint all "$seed" 32768 deterministic
    else skip_stage "n560_${candidate}_$suffix" "not in frozen repeated n=100 top three"; fi
  done
done
start_stage select_n560; "$PYTHON" scripts/130_select_round33.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"; complete_stage select_n560

echo "ROUND 33 / PHASE 7: matched 65k hard-tail evidence"
eval_one term65_r13 "$RESTORES/r13" b_r13_term65 "$TERMINATION" checkpoint all 3303 65536 deterministic
eval_one term65_r31_identity "$RESTORES/r31_identity" b_r31_identity_term65 "$TERMINATION" checkpoint all 3303 65536 deterministic
winner="$($PYTHON -c 'import json; print(json.load(open("experiments/rounds/r33_outcome_preference/live-selection-n560.json"))["selected"][0])')"
for candidate in "${CANDIDATES[@]}"; do
  if [[ "$candidate" == "$winner" ]]; then
    eval_one "term65_$candidate" "$RESTORES/$candidate" "b_${candidate}_term65" "$TERMINATION" checkpoint all 3303 65536 deterministic
  else skip_stage "term65_$candidate" "not the frozen repeated n=560 winner"; fi
done

echo "ROUND 33 / PHASE 8: evidence and bounded cleanup"
start_stage collect; "$PYTHON" scripts/131_collect_round33.py | tee "$ROUND_DIR/final-evidence.txt"; complete_stage collect
start_stage cleanup
clean_path "$RESTORES"
touch "$STATE_DIR/round.complete"; complete_stage cleanup; progress show
echo "ROUND 33 COMPLETE"
