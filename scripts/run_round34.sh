#!/usr/bin/env bash
# Round 34: exact physical-capacity reset, not another tiny-data recovery sweep.
set -euo pipefail
if [[ "${1:-}" == --finalize-only ]]; then
  [[ $# == 1 ]] || { echo "usage: run_round34.sh --finalize-only" >&2; exit 2; }
  exec "${ROUND34_PYTHON:-python}" scripts/138_finalize_round34.py
fi
GPU_IDS="${1:?usage: run_round34.sh <physical-gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
[[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "GPU IDs must be comma-separated integers" >&2; exit 2; }
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
BUILD_GPU="${GPU_ARRAY[0]}"
PYTHON="${ROUND34_PYTHON:-$(command -v python)}"
HEARTBEAT_SECONDS="${ROUND34_HEARTBEAT_SECONDS:-1800}"
GPU_MEMORY_UTILIZATION="${ROUND34_GPU_MEMORY_UTILIZATION:-0.92}"
ROUND="r34_resolved_precision"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r34"
PROGRESS_STATE="$STATE_DIR/progress.json"
ROOT="checkpoints/r34"
SOURCE="checkpoints/r14_qwen3.5_short2500"
R13="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
KEEP_IDS="$R13.keep_ids.json"
CEILING=1863965619
FISHER="$ROOT/plans/quantized-fisher.pt"
GATE="data/r27_reset/gate.jsonl"
CHECKPOINT="data/r27_reset/checkpoint.jsonl"
TERMINATION="data/r27_reset/termination_dev.jsonl"
CANDIDATES=(attn10 attn11 embed16 mlp4_v24k mix64_activation mix64_fisher mix72_fisher mix64_fisher_a9)
# Candidate | calibrated recipe | fake-quantized source | vocab | plan file stem | bundle key
SPECS=(
  'attn10|m3l4a10e8|m16l16a10e8|30000|none|none'
  'attn11|m3l4a11e8|m16l16a11e8|30000|none|none'
  'embed16|m3l4a8e16|m16l16a8e16|30000|none|none'
  'mlp4_v24k|m4l4a8e4|m16l16a8e4|24000|none|none'
  'mix64_activation|m4l4a8e8|m16l16a8e8|30000|activation|top_64'
  'mix64_fisher|m4l4a8e8|m16l16a8e8|30000|fisher|top_64'
  'mix72_fisher|m4l4a8e8|m16l16a8e8|30000|fisher|top_72'
  'mix64_fisher_a9|m4l4a9e8|m16l16a9e8|30000|fisher|top_64'
)
export EAIMATH_LOG_DIR="$LOG_DIR"
# Preserve the known R33 reproducibility mode for every run in this round.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
[[ "$HEARTBEAT_SECONDS" =~ ^[0-9]+$ ]] && (( HEARTBEAT_SECONDS >= 900 )) || {
  echo "ROUND34_HEARTBEAT_SECONDS must be an integer >= 900" >&2; exit 2; }
"$PYTHON" -c 'import sys; x=float(sys.argv[1]); ids=sys.argv[2].split(","); raise SystemExit(0 if .70<=x<=.95 and len(ids)==len(set(ids)) else 1)' \
  "$GPU_MEMORY_UTILIZATION" "$GPU_IDS" || { echo "Use unique GPUs and memory utilization in [0.70,0.95]" >&2; exit 2; }
unset CUDA_VISIBLE_DEVICES
mkdir -p "$LOG_DIR" "$STATE_DIR" "$ROOT/artifacts" "$ROOT/restores" "$ROOT/plans" "$ROUND_DIR/physical"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1
echo "===== Round 34 invocation $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo "GPU policy: $NUM_GPUS supplied GPUs; parallel build arms, sharded evaluation; vLLM=$GPU_MEMORY_UTILIZATION"

progress() { "$PYTHON" scripts/49_round_progress.py "$1" --state "$PROGRESS_STATE" "${@:2}"; }
start_stage() { progress start --key "$1"; }
complete_stage() { progress complete --key "$1"; }
skip_stage() { progress skip --key "$1" --reason "$2"; }
prune() { "$PYTHON" scripts/137_round34_runtime.py prune "$@"; }
selected() { "$PYTHON" -c 'import json,sys; raise SystemExit(0 if sys.argv[2] in json.load(open(sys.argv[1]))["selected"] else 1)' "$1" "$2"; }
run_heartbeat() {
  local label="$1"; shift
  "$@" & local pid=$!
  ( while kill -0 "$pid" 2>/dev/null; do
      sleep "$HEARTBEAT_SECONDS"
      if kill -0 "$pid" 2>/dev/null; then echo "[heartbeat] $label"; progress show; fi
    done ) & local monitor=$!
  trap 'pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true' INT TERM
  local status=0
  wait "$pid" || status=$?
  trap - INT TERM
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  return "$status"
}
wait_builds() {
  local status=0 pid candidate
  ( while :; do sleep "$HEARTBEAT_SECONDS"; echo "[heartbeat] physical build wave"; progress show; done ) & local monitor=$!
  trap 'for pid in "${pids[@]}"; do pkill -TERM -P "$pid" 2>/dev/null || true; kill -TERM "$pid" 2>/dev/null || true; done' INT TERM
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM; kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  if (( status )); then
    for candidate in "${active[@]}"; do echo "=== build $candidate ==="; tail -60 "$LOG_DIR/build-$candidate.log"; done
  fi
  return "$status"
}

eval_one() {
  local task="$1" candidate="$2" tier="$3" snapshot="$4" suite="$5" count="$6" tokens="${7:-32768}"
  local tag="b_${candidate}_${tier}" model="$ROOT/restores/$candidate" keep="$ROOT/artifacts/$candidate.ptz.keep_ids.json"
  [[ "$candidate" != r13 ]] || keep="$KEEP_IDS"
  if [[ -f "$ROUND_DIR/$tag/summary.json" && -f "$ROUND_DIR/$tag/generations.jsonl" ]]; then
    "$PYTHON" scripts/137_round34_runtime.py verify-eval --run "$ROUND_DIR/$tag" --snapshot "$snapshot" --count "$count"
    complete_stage "$task"; return
  fi
  start_stage "$task"
  run_heartbeat "$tag" ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$suite" --examples-file "$snapshot" --limit "$count" --batch-size 2 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --vocab-keep-file "$keep" \
    --max-new-tokens "$tokens" --temperature 0 --repetition-penalty 1.20 --seed 3401 \
    --stop-token-id 248044 --stop-token-id 248046 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
  "$PYTHON" scripts/137_round34_runtime.py verify-eval --run "$ROUND_DIR/$tag" --snapshot "$snapshot" --count "$count"
  complete_stage "$task"
}

build_one() {
  local candidate="$1" config="$2" source_config="$3" vocab="$4" plan="$5" plan_key="$6"
  local source="$ROOT/sources/$candidate" gptq="$ROOT/gptq/$candidate" artifact="$ROOT/artifacts/$candidate.ptz"
  local plan_args=()
  local vocab_args=()
  [[ "$vocab" != 30000 ]] || vocab_args=(--vocab-keep-file "$KEEP_IDS")
  [[ "$plan" == none ]] || plan_args=(--module-bit-plan "$ROOT/plans/$plan.json" --module-bit-plan-name "$plan_key")
  if [[ -f "$ROUND_DIR/physical/$candidate-size-rejected.json" ]]; then
    "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["disk_bytes"]>=int(sys.argv[2]); assert r["recipe"]==sys.argv[3]' "$ROUND_DIR/physical/$candidate-size-rejected.json" "$CEILING" "$config"
    echo "[resume] measured size rejection: $candidate"; return
  fi
  if [[ -f "$artifact" && -f "$artifact.json" ]] && "$PYTHON" -c 'import pathlib,sys; raise SystemExit(0 if pathlib.Path(sys.argv[1]).stat().st_size>=int(sys.argv[2]) else 1)' "$artifact" "$CEILING"; then
    "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["disk_bytes"]>=int(sys.argv[2]); assert r["recipe"]==sys.argv[3]' "$artifact.json" "$CEILING" "$config"
    cp "$artifact.json" "$ROUND_DIR/physical/$candidate-size-rejected.json"
    "$PYTHON" -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.unlink(); pathlib.Path(str(p)+".keep_ids.json").unlink(missing_ok=True)' "$artifact"
    prune "$source" "$gptq"
    return
  fi
  if [[ ! -f "$artifact" || ! -f "$artifact.json" ]]; then
    # Only this candidate's unfinished artifact is reproducible; never touch other rounds.
    if [[ -f "$artifact" ]]; then
      "$PYTHON" -c 'import pathlib,sys; pathlib.Path(sys.argv[1]).unlink()' "$artifact"
    fi
    if [[ ! -f "$source/size_report.json" ]]; then
      prune "$source"
      "$PYTHON" scripts/07_make_checkpoint.py --model "$SOURCE" --config "$source_config" \
        --group-size 128 --quant-device cuda:0 --out "$source"
    fi
    if [[ ! -f "$gptq/experiment_config.json" ]]; then
      prune "$gptq"
      "$PYTHON" scripts/10_build_gptq.py --model "$source" --calibration "$TRACES" \
        --config "$config" --gptq-components mlp linear_attn --num-samples 128 \
        --max-calibration-tokens 4096 --group-size 128 --activation-order gar --seed 0 \
        --device cuda:0 --out "$gptq" ${plan_args[@]+"${plan_args[@]}"}
    fi
    local status=0
    "$PYTHON" scripts/14_pack_submission.py --gptq-model "$gptq" --vocab-corpus "$TRACES" \
      --vocab-size "$vocab" --vocab-strategy problem-first --group-size 128 \
      --embedding-predictor token272 --predictor-device cuda:0 --lossless-codec zlib \
      --zlib-level 6 --ceiling-bytes "$CEILING" --out "$artifact" ${vocab_args[@]+"${vocab_args[@]}"} || status=$?
    if (( status )); then
      if [[ -f "$artifact.json" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["disk_bytes"]>=int(sys.argv[2]) else 1)' "$artifact.json" "$CEILING"; then
        cp "$artifact.json" "$ROUND_DIR/physical/$candidate-size-rejected.json"
        "$PYTHON" -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.unlink(missing_ok=True); pathlib.Path(str(p)+".keep_ids.json").unlink(missing_ok=True)' "$artifact"
        prune "$source" "$gptq"
        echo "SIZE-REJECTED: $candidate; report retained; no GPU generation required"
        return
      fi
      echo "ABORT: packing failed for $candidate" >&2; return "$status"
    fi
  fi
  "$PYTHON" scripts/17_validate_artifact.py --artifact "$artifact" --keep-ids "$artifact.keep_ids.json" \
    --expected-vocab-size "$vocab" --expected-recipe "$config" --ceiling-bytes "$CEILING"
  "$PYTHON" scripts/136_validate_round34_layout.py --artifact "$artifact" --config "$config" \
    ${plan_args[@]+"${plan_args[@]}"} --out "$ROUND_DIR/physical/$candidate-layout.json"
  "$PYTHON" scripts/133_audit_round34_denominator.py --artifact "$artifact" --target-percent 20 \
    --out "$ROUND_DIR/physical/$candidate.json"
  cp "$artifact.json" "$ROUND_DIR/physical/$candidate-packing.json"
  prune "$source" "$gptq"
}

progress init --manifest "$ROUND_DIR/progress-manifest.json"
if [[ -f "$STATE_DIR/round.complete" ]]; then
  "$PYTHON" scripts/135_collect_round34.py; progress show; exit 0
fi
echo "ROUND 34 / PHASE 0: explicit accounting and immutable evaluation contract"
start_stage preflight
./scripts/setup_round34.sh
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" --min-free-disk-gb 120 --recommended-free-disk-gb 220
"$PYTHON" scripts/137_round34_runtime.py contract --state "$STATE_DIR/invocation.json" \
  --traces "$TRACES" --num-gpus "$NUM_GPUS" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
complete_stage preflight
start_stage denominator
"$PYTHON" scripts/133_audit_round34_denominator.py --artifact "$R13" --out "$ROUND_DIR/denominator-audit.json"
"$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["ceiling_bytes"]==1863965619; assert p["artifact"]["sha256"]=="2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091"' "$ROUND_DIR/denominator-audit.json"
complete_stage denominator
start_stage restore_r13
if [[ ! -f "$ROOT/restores/r13/artifact_restore.json" ]]; then
  prune "$ROOT/restores/r13"
  run_heartbeat "restore R13" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" \
    --artifact "$R13" --embedding-fill token --out "$ROOT/restores/r13"
fi
complete_stage restore_r13

echo "ROUND 34 / PHASE 1: train-only quantized-state ranking"
start_stage fisher
if [[ ! -f "$FISHER" || ! -f "$FISHER.json" ]]; then
  # A killed save has no completed report; recapture only this bounded cache.
  "$PYTHON" -c 'import pathlib,sys; pathlib.Path(sys.argv[1]).unlink(missing_ok=True)' "$FISHER"
  run_heartbeat "Fisher capture" env CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/51_capture_fisher_sensitivity.py \
    --model "$ROOT/restores/r13" --traces "$TRACES" --num-samples 64 --max-length 2048 \
    --seed 3401 --vocab-keep-file "$KEEP_IDS" --device cuda:0 --out "$FISHER"
fi
cp "$FISHER.json" "$ROUND_DIR/fisher-capture.json"
complete_stage fisher
start_stage plans
for strategy in mean fisher; do
  stem="$strategy"; [[ "$strategy" != mean ]] || stem=activation
  if [[ ! -f "$ROOT/plans/$stem.json" ]]; then
    "$PYTHON" scripts/132_select_mixed_precision_plan.py --sensitivity "$FISHER" \
      --strategy "$strategy" --upgrade-count 64 72 --base-bits 3 --upgrade-bits 4 --out "$ROOT/plans/$stem.json"
  fi
  "$PYTHON" -c 'import hashlib,json,sys; p=json.load(open(sys.argv[1])); assert p["source_sha256"]==hashlib.sha256(open(sys.argv[2],"rb").read()).hexdigest(); assert p["strategy"]==sys.argv[3]' "$ROOT/plans/$stem.json" "$FISHER" "$strategy"
done
"$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert all(len(v["module_bits"])==96 for v in p["plans"].values())' "$ROOT/plans/fisher.json"
cp "$ROOT/plans/activation.json" "$ROUND_DIR/activation-plan.json"
cp "$ROOT/plans/fisher.json" "$ROUND_DIR/fisher-plan.json"
"$PYTHON" scripts/137_round34_runtime.py build-contract --state "$STATE_DIR/build-contract.json" \
  --specs "${SPECS[@]}" --files "$ROOT/plans/activation.json" "$ROOT/plans/fisher.json" \
  "$SOURCE/config.json" "$KEEP_IDS"
complete_stage plans

echo "ROUND 34 / PHASE 2: eight real physical artifacts, parallel across supplied GPUs"
for ((wave_start=0; wave_start<8; wave_start+=NUM_GPUS)); do
  pids=(); active=()
  for offset in "${!GPU_ARRAY[@]}"; do
    index=$((wave_start + offset)); (( index < 8 )) || break
    IFS='|' read -r candidate config source_config vocab plan plan_key <<<"${SPECS[$index]}"
    start_stage "build_$candidate"
    CUDA_VISIBLE_DEVICES="${GPU_ARRAY[$offset]}" build_one "$candidate" "$config" "$source_config" "$vocab" "$plan" "$plan_key" \
      >"$LOG_DIR/build-$candidate.log" 2>&1 &
    pids+=($!); active+=("$candidate")
  done
  if ! wait_builds; then echo "Build wave failed; completed artifacts are resumable." >&2; exit 1; fi
  for candidate in "${active[@]}"; do complete_stage "build_$candidate"; done
done

echo "ROUND 34 / PHASE 3: all eligible arms get n=30 and n=100"
eval_one n100_r13 r13 n100 "$GATE" gate 100
for candidate in "${CANDIDATES[@]}"; do
  if [[ -f "$ROUND_DIR/physical/$candidate-size-rejected.json" ]]; then
    for phase in restore n30 n100; do skip_stage "${phase}_$candidate" "physical size rejected"; done
    continue
  fi
  start_stage "restore_$candidate"
  if [[ ! -f "$ROOT/restores/$candidate/artifact_restore.json" ]]; then
    prune "$ROOT/restores/$candidate"
    run_heartbeat "restore $candidate" "$PYTHON" scripts/15_restore_submission.py --model "$SOURCE" \
      --artifact "$ROOT/artifacts/$candidate.ptz" --embedding-fill token --out "$ROOT/restores/$candidate"
  fi
  complete_stage "restore_$candidate"
  eval_one "n30_$candidate" "$candidate" n30 "$GATE" gate 30
  eval_one "n100_$candidate" "$candidate" n100 "$GATE" gate 100
done
start_stage select_n100
"$PYTHON" scripts/134_select_round34.py --round-dir "$ROUND_DIR" --tier n100 --out "$ROUND_DIR/live-selection-n100.json"
complete_stage select_n100

echo "ROUND 34 / PHASE 4: deterministic checkpoint comparison"
eval_one n560_r13 r13 n560 "$CHECKPOINT" checkpoint 560
for candidate in "${CANDIDATES[@]}"; do
  if selected "$ROUND_DIR/live-selection-n100.json" "$candidate"; then
    eval_one "n560_$candidate" "$candidate" n560 "$CHECKPOINT" checkpoint 560
  else skip_stage "n560_$candidate" "not in frozen top four"; fi
done
start_stage select_n560
"$PYTHON" scripts/134_select_round34.py --round-dir "$ROUND_DIR" --tier n560 --out "$ROUND_DIR/live-selection-n560.json"
complete_stage select_n560
eval_one term65_r13 r13 term65 "$TERMINATION" gate 60 65536
for candidate in "${CANDIDATES[@]}"; do
  if selected "$ROUND_DIR/live-selection-n560.json" "$candidate"; then
    eval_one "term65_$candidate" "$candidate" term65 "$TERMINATION" gate 60 65536
  else skip_stage "term65_$candidate" "not the frozen checkpoint winner"; fi
done

echo "ROUND 34 / PHASE 5: paired evidence and bounded retention"
start_stage collect
"$PYTHON" scripts/135_collect_round34.py | tee "$ROUND_DIR/final-evidence.txt"
complete_stage collect
start_stage cleanup
prune "$ROOT/sources" "$ROOT/gptq" "$ROOT/restores"
complete_stage cleanup
touch "$STATE_DIR/round.complete"
progress show
echo "ROUND 34 COMPLETE; retained physical artifacts, plans, and all raw evidence."
