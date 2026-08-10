#!/usr/bin/env bash
# Round 13 initial independent portfolio: activation-aware/SRR Bucket A,
# asymmetric-vocabulary Bucket B, and per-tensor rate--distortion Bucket C.
set -euo pipefail

GPU_IDS="${1:?usage: run_round13.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
BUILD_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND13_PYTHON:-$(command -v python)}"
ROUND="r13_discrete_allocation"
ROUND_DIR="experiments/rounds/${ROUND}"
RUNNER_LOG="experiments/logs/${ROUND}_runner.log"
SENSITIVITY="checkpoints/r13_sensitivity.pt"
STATE_DIR=".round13"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p experiments/logs "$ROUND_DIR" "$STATE_DIR"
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
  --min-free-disk-gb 40 --recommended-free-disk-gb 65

echo ""
echo "ROUND 13 / PHASE 1: capture train-only activation sensitivity"
if [[ ! -f "$SENSITIVITY" ]]; then
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model Qwen/Qwen3.5-4B --traces "$TRACES" --num-samples 32 \
    --max-length 2048 --device cuda:0 --out "$SENSITIVITY"
fi
cp "${SENSITIVITY}.json" "$ROUND_DIR/live-sensitivity.json"

echo ""
echo "ROUND 13 / PHASE 2: Bucket C per-tensor rate--distortion allocation"
for objective in activation weight; do
  c_model="checkpoints/r13_adaptive_c_${objective}"
  tag="adaptive_c_${objective}"
  if [[ -f "$STATE_DIR/${tag}.done" ]]; then
    echo "[resume] completed candidate: $tag"
    continue
  fi
  if [[ ! -f "$c_model/adaptive_report.json" ]]; then
    clean_path "$c_model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/31_build_adaptive_c.py \
      --model Qwen/Qwen3.5-4B --sensitivity-cache "$SENSITIVITY" \
      --objective "$objective" --budget 3350000000 --group-size 128 \
      --device cuda:0 --out "$c_model"
  fi
  cp "$c_model/adaptive_report.json" "$ROUND_DIR/live-${tag}-build.json"
  run_band "$c_model" "$tag" C none
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .905001; then
    clean_path "$c_model"
  fi
  touch "$STATE_DIR/${tag}.done"
done

echo ""
echo "ROUND 13 / PHASE 3: Bucket B asymmetric input/output vocabularies"
GPTQ_SOURCE="checkpoints/r08_gptq_m3l3a8e8"
TEMP_SOURCE="checkpoints/r13_source_a8e8"
TEMP_GPTQ="checkpoints/r13_gptq_m3l3a8e8"
if [[ ! -f "$GPTQ_SOURCE/experiment_config.json" ]]; then
  GPTQ_SOURCE="$TEMP_GPTQ"
  if [[ ! -f "$TEMP_SOURCE/size_report.json" ]]; then
    clean_path "$TEMP_SOURCE"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --model Qwen/Qwen3.5-4B --config m16l16a8e8 --group-size 128 \
      --quant-device cuda:0 --out "$TEMP_SOURCE"
  fi
  if [[ ! -f "$TEMP_GPTQ/experiment_config.json" ]]; then
    clean_path "$TEMP_GPTQ"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py \
      --model "$TEMP_SOURCE" --calibration "$TRACES" --config m3l3a8e8 \
      --gptq-components mlp linear_attn --num-samples 128 \
      --max-calibration-tokens 4096 --group-size 128 \
      --activation-order gar --device cuda:0 --out "$TEMP_GPTQ"
  fi
fi

for spec in i40_e4 i44_e3; do
  if [[ "$spec" == "i40_e4" ]]; then input_vocab=40000; extension_bits=4; else input_vocab=44000; extension_bits=3; fi
  artifact="checkpoints/r13_b_asym_o30_${spec}.pt"
  restore="checkpoints/r13_b_asym_o30_${spec}_hf"
  tag="b_asym_o30_${spec}"
  if [[ -f "$STATE_DIR/${tag}.done" ]]; then
    echo "[resume] completed candidate: $tag"
    continue
  fi
  if [[ -f "$artifact" ]] && ! "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1]+".json")); raise SystemExit(0 if r.get("output_vocab_size")==30000 and r.get("input_vocab_size")==int(sys.argv[2]) and r.get("input_extension_bits")==int(sys.argv[3]) else 1)' "$artifact" "$input_vocab" "$extension_bits"; then
    echo "stale or mismatched asymmetric artifact; rebuilding $artifact"
    clean_path "$artifact"
    clean_path "${artifact}.json"
    clean_path "${artifact}.keep_ids.json"
  fi
  if [[ ! -f "$artifact" ]]; then
    clean_path "$artifact"
    clean_path "${artifact}.json"
    clean_path "${artifact}.keep_ids.json"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$GPTQ_SOURCE" --vocab-corpus "$TRACES" \
      --vocab-size 30000 --input-vocab-size "$input_vocab" \
      --input-extension-bits "$extension_bits" --vocab-strategy problem-first \
      --group-size 128 --out "$artifact"
  fi
  "$PYTHON" scripts/17_validate_artifact.py \
    --artifact "$artifact" --keep-ids "${artifact}.keep_ids.json" \
    --expected-vocab-size 30000
  cp "${artifact}.json" "$ROUND_DIR/live-${tag}-artifact.json"
  clean_path "$restore"
  "$PYTHON" scripts/15_restore_submission.py \
    --model Qwen/Qwen3.5-4B --artifact "$artifact" --embedding-fill zero --out "$restore"
  run_band "$restore" "$tag" B "fixed:${artifact}.keep_ids.json"
  clean_path "$restore"
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .787; then
    clean_path "$artifact"
    clean_path "${artifact}.json"
    clean_path "${artifact}.keep_ids.json"
  fi
  touch "$STATE_DIR/${tag}.done"
done
clean_path "$TEMP_GPTQ"
clean_path "$TEMP_SOURCE"

echo ""
echo "ROUND 13 / PHASE 4: Bucket A activation-aware and structured-residual ternary"
for row in aw_ternary_mlp_binary_gdn:a_aw_ternary srr4_ternary_mlp:a_srr4 srr8_ternary_mlp:a_srr8; do
  preset="${row%%:*}"
  tag="${row#*:}"
  model="checkpoints/r13_${tag}"
  if [[ -f "$STATE_DIR/${tag}.done" ]]; then
    echo "[resume] completed candidate: $tag"
    continue
  fi
  if [[ ! -f "$model/extreme_report.json" ]]; then
    clean_path "$model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/22_build_extreme.py \
      --model Qwen/Qwen3.5-4B --preset "$preset" --stored-vocab-rows 30000 \
      --vocab-corpus "$TRACES" --sensitivity-cache "$SENSITIVITY" \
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

echo ""
echo "ROUND 13 / FINAL EVIDENCE"
"$PYTHON" scripts/32_collect_round13.py
echo "Paste the ROUND 13 EVIDENCE block into Codex."
