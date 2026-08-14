#!/usr/bin/env bash
# Round 13 final: depth from Round 12's short-chain B/C winner plus new
# rate--distortion, lossless reinvestment, sigma--delta, and SRR breadth.
set -euo pipefail

GPU_IDS="${1:?usage: run_round13.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
BUILD_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND13_PYTHON:-$(command -v python)}"
ROUND="r13_discrete_allocation"
ROUND_DIR="experiments/rounds/${ROUND}"
LOG_DIR="$ROUND_DIR/logs"
RUNNER_LOG="$LOG_DIR/runner.log"
export EAIMATH_LOG_DIR="$LOG_DIR"
STATE_DIR=".round13"
SHORT_SOURCE="checkpoints/r13_train_short2500"
ORIG_SENSITIVITY="checkpoints/r13_sensitivity_original.pt"
SHORT_SENSITIVITY="checkpoints/r13_sensitivity_short2500.pt"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR"
exec > >(tee "$RUNNER_LOG") 2>&1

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
  local model="$1" run_name="$2" datasets="$3" limit="$4" vocab_mode="${5:-none}"
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] evaluation exists: $run_name"
    return
  fi
  local limit_args=() vocab_args=()
  if [[ "$limit" != "all" ]]; then limit_args=(--limit "$limit"); fi
  if [[ "$vocab_mode" == fixed:* ]]; then
    vocab_args=(--vocab-keep-file "${vocab_mode#fixed:}")
  fi
  ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm --model "$model" --datasets "$datasets" \
    "${limit_args[@]}" --max-new-tokens 32768 --batch-size 2 \
    --repetition-penalty 1.20 "${vocab_args[@]}" \
    --round "$ROUND" --run-name "$run_name"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$run_name"
}

run_band() {
  local model="$1" tag="$2" band="$3" vocab_mode="${4:-none}"
  local signal="$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json"
  local gate="$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json"
  eval_sharded "$model" "${tag}_signal_n30_t32768_rp120" gate 30 "$vocab_mode"
  local signal_floor gate_floor
  case "$band" in
    A) signal_floor=.08; gate_floor=.20 ;;
    B) signal_floor=.55; gate_floor=.74 ;;
    C) signal_floor=.75; gate_floor=.88 ;;
    *) return 2 ;;
  esac
  if ! metric_at_least "$signal" accuracy "$signal_floor"; then
    echo "$tag stopped at n=30 below $band floor $signal_floor"
    return
  fi
  eval_sharded "$model" "${tag}_gate_t32768_rp120" gate all "$vocab_mode"
  if metric_at_least "$gate" accuracy "$gate_floor"; then
    eval_sharded "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all "$vocab_mode"
  else
    echo "$tag stopped at n=100 below $band floor $gate_floor"
  fi
}

run_a() {
  local model="$1" tag="$2" keep="$3"
  local screen="$ROUND_DIR/${tag}_screen_n12_t32768_rp120/summary.json"
  eval_sharded "$model" "${tag}_screen_n12_t32768_rp120" gate 12 "fixed:$keep"
  if ! "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; ok=m["accuracy"]>=.08 or (m["parse_rate"]>=.65 and m["truncation_rate"]<=.85); raise SystemExit(0 if ok else 1)' "$screen"; then
    echo "$tag stopped at n=12: no coherent signal"
    return
  fi
  run_band "$model" "$tag" A "fixed:$keep"
}

echo "ROUND 13 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 90
if [[ -f "$STATE_DIR/round.complete" ]]; then
  echo "[resume] Round 13 is already complete"
  "$PYTHON" scripts/32_collect_round13.py
  exit 0
fi

echo ""
echo "ROUND 13 / PHASE 0: reproduce Round-12 short-chain winner once"
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py \
    --traces "$TRACES" --out "$SHORT_SOURCE" --epochs 1 --batch-size 1 \
    --grad-accum 16 --lr 5e-5 --lora-rank 16 --lora-alpha 32 \
    --max-length 4096 --max-trace-tokens 2500 --seed 6013 --device cuda:0
fi
cp "$SHORT_SOURCE/training_report.json" "$ROUND_DIR/live-short2500-training.json"

echo ""
echo "ROUND 13 / PHASE 1: original and short-source activation sensitivity"
for row in "Qwen/Qwen3.5-4B:$ORIG_SENSITIVITY:original" "$SHORT_SOURCE:$SHORT_SENSITIVITY:short2500"; do
  model="${row%%:*}"
  remainder="${row#*:}"
  cache="${remainder%%:*}"
  label="${remainder#*:}"
  if [[ ! -f "$cache" ]]; then
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
      --model "$model" --traces "$TRACES" --num-samples 32 \
      --max-length 2048 --device cuda:0 --out "$cache"
  fi
  cp "${cache}.json" "$ROUND_DIR/live-sensitivity-${label}.json"
done

echo ""
echo "ROUND 13 / PHASE 2: Bucket C depth x allocation controls"
for row in \
  "Qwen/Qwen3.5-4B:$ORIG_SENSITIVITY:orig" \
  "$SHORT_SOURCE:$SHORT_SENSITIVITY:short"; do
  source="${row%%:*}"
  remainder="${row#*:}"
  sensitivity="${remainder%%:*}"
  source_tag="${remainder#*:}"
  for objective in activation weight; do
    tag="${source_tag}_c_${objective}"
    c_model="checkpoints/r13_${tag}"
    if [[ -f "$STATE_DIR/${tag}.done" ]]; then
      echo "[resume] completed candidate: $tag"
      continue
    fi
    if [[ ! -f "$c_model/adaptive_report.json" ]]; then
      clean_path "$c_model"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/31_build_adaptive_c.py \
        --model "$source" --sensitivity-cache "$sensitivity" \
        --objective "$objective" --budget 3350000000 --group-size 128 \
        --device cuda:0 --out "$c_model"
    fi
    cp "$c_model/adaptive_report.json" "$ROUND_DIR/live-${tag}-build.json"
    run_band "$c_model" "$tag" C none
    checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
    if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .916001; then
      clean_path "$c_model"
    fi
    touch "$STATE_DIR/${tag}.done"
  done
done

echo ""
echo "ROUND 13 / PHASE 3: Bucket B physical entropy reinvestment"
build_b_gptq() {
  local config="$1"
  local source_config
  case "$config" in
    m3l3a8e8|m3l4a8e8) source_config=m16l16a8e8 ;;
    m3l4a6e4) source_config=m16l16a6e4 ;;
    *) echo "unsupported Round-13 B config: $config" >&2; return 2 ;;
  esac
  local source_model="checkpoints/r13_short_source_${source_config}"
  local gptq_model="checkpoints/r13_short_gptq_${config}"
  if [[ ! -f "$source_model/size_report.json" ]]; then
    clean_path "$source_model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --model "$SHORT_SOURCE" --config "$source_config" --group-size 128 \
      --quant-device cuda:0 --out "$source_model"
  fi
  if [[ ! -f "$gptq_model/experiment_config.json" ]]; then
    clean_path "$gptq_model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py \
      --model "$source_model" --calibration "$TRACES" --config "$config" \
      --gptq-components mlp linear_attn --num-samples 128 \
      --max-calibration-tokens 4096 --group-size 128 \
      --activation-order gar --device cuda:0 --out "$gptq_model"
  fi
}

for row in \
  "m3l3a8e8:i60e4:60000:4" \
  "m3l3a8e8:i100e3:100000:3" \
  "m3l4a6e4:body::" \
  "m3l4a8e8:body::"; do
  config="${row%%:*}"
  remainder="${row#*:}"
  variant="${remainder%%:*}"
  remainder="${remainder#*:}"
  input_vocab="${remainder%%:*}"
  extension_bits="${remainder#*:}"
  tag="short_b_${config}_${variant}_token_zlib"
  artifact="checkpoints/r13_${tag}.ptz"
  restore="checkpoints/r13_${tag}_hf"
  if [[ -f "$STATE_DIR/${tag}.done" ]]; then
    echo "[resume] completed candidate: $tag"
    continue
  fi
  build_b_gptq "$config"
  gptq_model="checkpoints/r13_short_gptq_${config}"
  if [[ ! -f "$artifact" ]]; then
    clean_path "$artifact"
    clean_path "${artifact}.json"
    clean_path "${artifact}.keep_ids.json"
    extension_args=()
    if [[ -n "$input_vocab" ]]; then
      extension_args=(--input-vocab-size "$input_vocab" --input-extension-bits "$extension_bits")
    fi
    set +e
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$gptq_model" --vocab-corpus "$TRACES" \
      --vocab-size 30000 "${extension_args[@]}" \
      --vocab-strategy problem-first --group-size 128 \
      --embedding-predictor token272 --predictor-device cuda:0 \
      --lossless-codec zlib --zlib-level 6 --out "$artifact"
    pack_status=$?
    set -e
    if (( pack_status != 0 )); then
      # An over-ceiling candidate is expected evidence. Any other pack failure
      # is real and must stop instead of being hidden by a done marker.
      if [[ ! -f "${artifact}.json" ]] || ! "$PYTHON" -c \
        'import json,sys; r=json.load(open(sys.argv[1])); raise SystemExit(0 if r["disk_bytes"]>=1682400000 else 1)' \
        "${artifact}.json"; then
        echo "ABORT: artifact construction failed for $tag (status $pack_status)" >&2
        exit "$pack_status"
      fi
      echo "SIZE-REJECTED: $tag did not produce an in-band physical artifact"
      cp "${artifact}.json" "$ROUND_DIR/live-${tag}-artifact.json"
      clean_path "$artifact"
      clean_path "${artifact}.json"
      clean_path "${artifact}.keep_ids.json"
      touch "$STATE_DIR/${tag}.done"
      continue
    fi
  fi
  "$PYTHON" scripts/17_validate_artifact.py \
    --artifact "$artifact" --keep-ids "${artifact}.keep_ids.json" \
    --expected-vocab-size 30000 --expected-recipe "$config"
  cp "${artifact}.json" "$ROUND_DIR/live-${tag}-artifact.json"
  clean_path "$restore"
  "$PYTHON" scripts/15_restore_submission.py \
    --model "$SHORT_SOURCE" --artifact "$artifact" --embedding-fill token --out "$restore"
  run_band "$restore" "$tag" B "fixed:${artifact}.keep_ids.json"
  clean_path "$restore"
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .834; then
    clean_path "$artifact"
    clean_path "${artifact}.json"
    clean_path "${artifact}.keep_ids.json"
  fi
  touch "$STATE_DIR/${tag}.done"
done
clean_path "checkpoints/r13_short_gptq_m3l3a8e8"
clean_path "checkpoints/r13_short_gptq_m3l4a6e4"
clean_path "checkpoints/r13_short_gptq_m3l4a8e8"
clean_path "checkpoints/r13_short_source_m16l16a8e8"
clean_path "checkpoints/r13_short_source_m16l16a6e4"

echo ""
echo "ROUND 13 / PHASE 4: Bucket A depth x new low-bit mechanisms"
for row in \
  "Qwen/Qwen3.5-4B:$ORIG_SENSITIVITY:aw_ternary_mlp_binary_gdn:orig_a_aw" \
  "$SHORT_SOURCE:$SHORT_SENSITIVITY:aw_ternary_mlp_binary_gdn:short_a_aw" \
  "$SHORT_SOURCE:$SHORT_SENSITIVITY:sigma_ternary_mlp_binary_gdn:short_a_sigma" \
  "$SHORT_SOURCE:$SHORT_SENSITIVITY:srr4_ternary_mlp:short_a_srr4" \
  "$SHORT_SOURCE:$SHORT_SENSITIVITY:srr8_ternary_mlp:short_a_srr8"; do
  source="${row%%:*}"
  remainder="${row#*:}"
  sensitivity="${remainder%%:*}"
  remainder="${remainder#*:}"
  preset="${remainder%%:*}"
  tag="${remainder#*:}"
  model="checkpoints/r13_${tag}"
  if [[ -f "$STATE_DIR/${tag}.done" ]]; then
    echo "[resume] completed candidate: $tag"
    continue
  fi
  if [[ ! -f "$model/extreme_report.json" ]]; then
    clean_path "$model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/22_build_extreme.py \
      --model "$source" --preset "$preset" --stored-vocab-rows 30000 \
      --vocab-corpus "$TRACES" --sensitivity-cache "$sensitivity" \
      --device cuda:0 --out "$model"
  fi
  cp "$model/extreme_report.json" "$ROUND_DIR/live-${tag}-build.json"
  run_a "$model" "$tag" "$model/keep_ids.json"
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .08; then
    clean_path "$model"
  fi
  touch "$STATE_DIR/${tag}.done"
done

clean_path "$SHORT_SOURCE"
touch "$STATE_DIR/round.complete"
echo ""
echo "ROUND 13 / FINAL EVIDENCE"
"$PYTHON" scripts/32_collect_round13.py
echo "Paste the ROUND 13 EVIDENCE block into Codex."
