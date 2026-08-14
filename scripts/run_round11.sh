#!/usr/bin/env bash
# Round 11: extensive Bucket-A search across calibrated 2-bit controls,
# ternary/sparse scalar grids, and residual vector codebooks.
#
#   ./scripts/run_round11.sh 2,3 data/traces.jsonl
set -euo pipefail

GPU_IDS="${1:?usage: run_round11.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
QUANT_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND11_PYTHON:-$(command -v python)}"
ROUND="r11_extensive_a"
ROUND_DIR="experiments/rounds/${ROUND}"
LOG_DIR="$ROUND_DIR/logs"
RUNNER_LOG="$LOG_DIR/runner.log"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi

mkdir -p "$LOG_DIR"
exec > >(tee "$RUNNER_LOG") 2>&1

echo "ROUND 11 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" \
  --calibration "$TRACES" \
  --min-free-disk-gb 24 \
  --recommended-free-disk-gb 40
if ! CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/24_round11_gsq_audit.py \
  --source "${ROUND11_GSQ_DIR:-.round11/GSQ}" \
  --device cuda:0 \
  --out "$ROUND_DIR/live-gsq-source-audit.json"; then
  echo "WARNING: GSQ source audit failed; recording the diagnostic and continuing."
  echo "The self-contained GPTQ/scalar/vector experiment matrix is unaffected."
fi

eval_sharded() {
  local model="$1"
  local run_name="$2"
  local datasets="$3"
  local limit="$4"
  local vocab_mode="${5:-none}"
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] merged evaluation exists: $run_name"
    return
  fi
  local limit_args=()
  if [[ "$limit" != "all" ]]; then
    limit_args=(--limit "$limit")
  fi
  local vocab_args=()
  if [[ "$vocab_mode" == "math30k" ]]; then
    vocab_args=(--vocab-size 30000 --vocab-corpus "$TRACES")
  elif [[ "$vocab_mode" == fixed:* ]]; then
    vocab_args=(--vocab-keep-file "${vocab_mode#fixed:}")
  fi
  ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm \
    --model "$model" \
    --datasets "$datasets" \
    "${limit_args[@]}" \
    --max-new-tokens 32768 \
    --batch-size 2 \
    --repetition-penalty 1.20 \
    "${vocab_args[@]}" \
    --round "$ROUND" \
    --run-name "$run_name"
  "$PYTHON" scripts/03_merge_shards.py \
    --experiments-dir "$ROUND_DIR" \
    --prefix "$run_name"
}

clean_checkpoint() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() else p.unlink()' "$target"
    echo "deleted reproducible expanded checkpoint: $target"
  fi
}

qualifies_signal() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; ok=(m["accuracy"] >= .08 or (m["parse_rate"] >= .65 and m["truncation_rate"] <= .85)); raise SystemExit(0 if ok else 1)' "$1"
}

qualifies_gate() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; f=m.get("accuracy_when_finished") or 0; ok=(m["accuracy"] >= .10 or (m["parse_rate"] >= .75 and m["truncation_rate"] <= .70 and f >= .05)); raise SystemExit(0 if ok else 1)' "$1"
}

qualifies_checkpoint() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if m["accuracy"] >= .20 else 1)' "$1"
}

candidate_complete() {
  local tag="$1"
  local screen="$ROUND_DIR/${tag}_screen_n12_t32768_rp120/summary.json"
  local signal="$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json"
  local gate="$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json"
  local checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  [[ -f "$screen" ]] || return 1
  qualifies_signal "$screen" || return 0
  [[ -f "$signal" ]] || return 1
  qualifies_gate "$signal" || return 0
  [[ -f "$gate" ]] || return 1
  if [[ "$tag" == control_* ]]; then
    return 0
  fi
  qualifies_checkpoint "$gate" || return 0
  [[ -f "$checkpoint" ]]
}

run_tiers() {
  local model="$1"
  local tag="$2"
  local vocab_mode="$3"
  local allow_checkpoint="$4"
  local screen_name="${tag}_screen_n12_t32768_rp120"
  local signal_name="${tag}_signal_n30_t32768_rp120"
  local gate_name="${tag}_gate_t32768_rp120"
  local checkpoint_name="${tag}_checkpoint_t32768_rp120"

  if ! eval_sharded "$model" "$screen_name" gate 12 "$vocab_mode"; then
    echo "FAILED: $tag n=12 evaluation; continuing to the next candidate."
    return 1
  fi
  local screen="$ROUND_DIR/$screen_name/summary.json"
  if ! qualifies_signal "$screen"; then
    echo "$tag stopped at n=12: no accuracy or coherent-generation signal."
    return
  fi

  echo "$tag cleared the n=12 signal gate; expanding to n=30."
  if ! eval_sharded "$model" "$signal_name" gate 30 "$vocab_mode"; then
    echo "FAILED: $tag n=30 evaluation; continuing to the next candidate."
    return 1
  fi
  local signal="$ROUND_DIR/$signal_name/summary.json"
  if ! qualifies_gate "$signal"; then
    echo "$tag stopped at n=30: the early signal did not stabilize."
    return
  fi

  echo "$tag cleared n=30; expanding to the full n=100 gate."
  if ! eval_sharded "$model" "$gate_name" gate all "$vocab_mode"; then
    echo "FAILED: $tag n=100 evaluation; continuing to the next candidate."
    return 1
  fi
  local gate="$ROUND_DIR/$gate_name/summary.json"
  if [[ "$allow_checkpoint" == "yes" ]] && qualifies_checkpoint "$gate"; then
    echo "$tag reached 0.20 at the gate; validating all 560 checkpoint problems."
    if ! eval_sharded "$model" "$checkpoint_name" checkpoint all "$vocab_mode"; then
      echo "FAILED: $tag n=560 evaluation; earlier tiers remain valid."
      return 1
    fi
  fi
}

build_gptq_control() {
  local tag="$1"
  local config="$2"
  shift 2
  local components=("$@")
  local out="checkpoints/r11_${tag}"
  if candidate_complete "$tag"; then
    echo "[resume] completed control: $tag"
    clean_checkpoint "$out"
    return
  fi
  if [[ ! -f "$out/experiment_config.json" ]]; then
    clean_checkpoint "$out"
    if ! CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/10_build_gptq.py \
      --calibration "$TRACES" \
      --config "$config" \
      --gptq-components "${components[@]}" \
      --num-samples 128 \
      --max-calibration-tokens 4096 \
      --group-size 128 \
      --activation-order gar \
      --device cuda:0 \
      --out "$out"; then
      echo "FAILED: $tag GPTQ build; continuing to the next candidate."
      clean_checkpoint "$out"
      return 0
    fi
  fi
  if ! cp "$out/experiment_config.json" "$ROUND_DIR/live-${tag}-build.json"; then
    echo "FAILED: $tag build metadata is missing; continuing."
    clean_checkpoint "$out"
    return 0
  fi
  if ! run_tiers "$out" "$tag" none no; then
    echo "WARNING: $tag stopped because one evaluation command failed."
  fi
  clean_checkpoint "$out"
}

build_extreme_candidate() {
  local preset="$1"
  local tag="a_${preset}"
  local out="checkpoints/r11_${tag}"
  if candidate_complete "$tag"; then
    echo "[resume] completed candidate: $tag"
    clean_checkpoint "$out"
    return
  fi
  if [[ ! -f "$out/extreme_report.json" || ! -f "$out/keep_ids.json" ]]; then
    clean_checkpoint "$out"
    if ! CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/22_build_extreme.py \
      --preset "$preset" \
      --stored-vocab-rows 30000 \
      --vocab-corpus "$TRACES" \
      --device cuda:0 \
      --out "$out"; then
      echo "FAILED: $tag build; continuing to the next candidate."
      clean_checkpoint "$out"
      return 0
    fi
  fi
  if ! cp "$out/extreme_report.json" "$ROUND_DIR/live-${tag}-build.json"; then
    echo "FAILED: $tag build report is missing; continuing."
    clean_checkpoint "$out"
    return 0
  fi
  if ! run_tiers "$out" "$tag" "fixed:$out/keep_ids.json" yes; then
    echo "WARNING: $tag stopped because one evaluation command failed."
  fi
  clean_checkpoint "$out"
}

echo ""
echo "ROUND 11 / PHASE 1: calibrated 2-bit cold-start controls"
build_gptq_control control_gptq_mlp2 m2l16a16e16 mlp
build_gptq_control control_gptq_body2 m2l2a2e16 mlp linear_attn full_attn

echo ""
echo "ROUND 11 / PHASE 2: scalar ternary allocations"
build_extreme_candidate ternary_uniform
build_extreme_candidate ternary_protect_attn
build_extreme_candidate ternary_mlp_binary_gdn

echo ""
echo "ROUND 11 / PHASE 3: binary bases with exact sparse residuals"
build_extreme_candidate sparse2_protect_attn
build_extreme_candidate sparse4_mlp

echo ""
echo "ROUND 11 / PHASE 4: additive vector-codebook allocations"
build_extreme_candidate vq1_uniform
build_extreme_candidate vq15_uniform
build_extreme_candidate vq15_protect_attn
build_extreme_candidate vq1_mlp_protect_gdn
build_extreme_candidate vq15_sparse_gdn

echo ""
echo "ROUND 11 SUMMARY"
"$PYTHON" scripts/23_collect_round11.py
echo "Complete runner log: $RUNNER_LOG"
echo "All expanded Round 11 checkpoints were deleted after evaluation."
echo "Paste the ROUND 11 EVIDENCE block above into Codex."
