#!/usr/bin/env bash
# Round 14: local block allocation for C, entropy reinvestment for B, and
# pinned full-body GSQ/Reasoning-QAT for A. Every expensive phase is resumable.
set -euo pipefail

GPU_IDS="${1:?usage: run_round14.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
BUILD_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND14_PYTHON:-$(command -v python)}"
ROUND="r14_refinement_gsq"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".round14"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
SENSITIVITY="checkpoints/r14_short_sensitivity.pt"
GSQ_SOURCE="$STATE_DIR/GSQ"
GSQ_ROOT="$(pwd)/$STATE_DIR/gsq_runs"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$GSQ_ROOT"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

clean_path() {
  local target="$1"
  [[ ! -e "$target" ]] || "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
}
clean_artifact() {
  local artifact="$1"
  clean_path "$artifact"
  clean_path "$artifact.json"
  clean_path "$artifact.keep_ids.json"
}
metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}
eval_sharded() {
  local model="$1" tag="$2" data="$3" limit="$4" keep="${5:-none}"
  [[ ! -f "$ROUND_DIR/$tag/summary.json" ]] || return
  local lim=() vocab=()
  [[ "$limit" == all ]] || lim=(--limit "$limit")
  [[ "$keep" != fixed:* ]] || vocab=(--vocab-keep-file "${keep#fixed:}")
  ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$data" "${lim[@]}" --max-new-tokens 32768 --batch-size 2 \
    --repetition-penalty 1.20 "${vocab[@]}" --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
}
run_band() {
  local model="$1" tag="$2" band="$3" keep="${4:-none}"
  eval_sharded "$model" "${tag}_signal_n30_t32768_rp120" gate 30 "$keep"
  local signal="$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" floor gate_floor
  case "$band" in B) floor=.70; gate_floor=.82;; C) floor=.80; gate_floor=.90;; *) return 2;; esac
  metric_at_least "$signal" accuracy "$floor" || { echo "$tag stopped at n=30"; return; }
  eval_sharded "$model" "${tag}_gate_t32768_rp120" gate all "$keep"
  local gate="$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json"
  metric_at_least "$gate" accuracy "$gate_floor" || { echo "$tag stopped at n=100"; return; }
  eval_sharded "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all "$keep"
}
run_a() {
  local model="$1" tag="$2" keep="$3"
  eval_sharded "$model" "${tag}_screen_n12_t32768_rp120" gate 12 "fixed:$keep"
  local screen="$ROUND_DIR/${tag}_screen_n12_t32768_rp120/summary.json"
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; ok=m["accuracy"]>=.08 or (m["parse_rate"]>=.65 and m["truncation_rate"]<=.85); raise SystemExit(0 if ok else 1)' "$screen" || { echo "$tag stopped at n=12"; return; }
  eval_sharded "$model" "${tag}_signal_n30_t32768_rp120" gate 30 "fixed:$keep"
  metric_at_least "$ROUND_DIR/${tag}_signal_n30_t32768_rp120/summary.json" accuracy .08 || return
  eval_sharded "$model" "${tag}_gate_t32768_rp120" gate all "fixed:$keep"
  metric_at_least "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" accuracy .20 || return
  eval_sharded "$model" "${tag}_checkpoint_t32768_rp120" checkpoint all "fixed:$keep"
}

echo "ROUND 14 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 120
if [[ -f "$STATE_DIR/round.complete" ]]; then "$PYTHON" scripts/35_collect_round14.py; exit; fi

echo "ROUND 14 / PHASE 0: reproduce the short-chain source"
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py --traces "$TRACES" \
    --out "$SHORT_SOURCE" --epochs 1 --batch-size 1 --grad-accum 16 --lr 5e-5 \
    --lora-rank 16 --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 \
    --seed 6013 --device cuda:0
fi
if [[ ! -f "$SENSITIVITY" ]]; then
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 32 --max-length 2048 \
    --device cuda:0 --out "$SENSITIVITY"
fi

echo "ROUND 14 / PHASE 1: block-adaptive Bucket C"
for block in 64 16 4; do
  tag="short_c_block${block}_activation"; model="checkpoints/r14_$tag"
  if [[ ! -f "$STATE_DIR/$tag.done" ]]; then
    if [[ ! -f "$model/block_adaptive_report.json" ]]; then
      clean_path "$model"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/33_build_block_adaptive_c.py \
        --model "$SHORT_SOURCE" --sensitivity-cache "$SENSITIVITY" --objective activation \
        --budget 3350000000 --row-block "$block" --group-size 128 --device cuda:0 --out "$model"
    fi
    cp "$model/block_adaptive_report.json" "$ROUND_DIR/live-$tag-build.json"
    run_band "$model" "$tag" C
    checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
    [[ -f "$checkpoint" ]] && metric_at_least "$checkpoint" accuracy .923 || clean_path "$model"
    touch "$STATE_DIR/$tag.done"
  fi
done

echo "ROUND 14 / PHASE 2: Bucket B reinvestment boundary"
build_b() {
  local config="$1" source_config="m16l16a${config#*a}"
  local source="checkpoints/r14_short_source_$source_config" gptq="checkpoints/r14_short_gptq_$config"
  if [[ ! -f "$source/size_report.json" ]]; then
    clean_path "$source"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py --model "$SHORT_SOURCE" \
      --config "$source_config" --group-size 128 --quant-device cuda:0 --out "$source"
  fi
  if [[ ! -f "$gptq/experiment_config.json" ]]; then
    clean_path "$gptq"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py --model "$source" \
      --calibration "$TRACES" --config "$config" --gptq-components mlp linear_attn \
      --num-samples 128 --max-calibration-tokens 4096 --group-size 128 \
      --activation-order gar --device cuda:0 --out "$gptq"
  fi
}
for row in \
  "m3l4a8e8:i60e4:60000:4" "m3l4a8e8:i100e3:100000:3" \
  "m3l4a8e8:i160e2:160000:2" "m3l4a9e8:body::" \
  "m3l4a10e8:body::" "m3l4a11e8:body::"; do
  config="${row%%:*}"; rem="${row#*:}"; variant="${rem%%:*}"; rem="${rem#*:}"
  input_vocab="${rem%%:*}"; extension_bits="${rem#*:}"
  tag="short_b_${config}_${variant}_token_zlib"; artifact="checkpoints/r14_$tag.ptz"
  restore="checkpoints/r14_${tag}_hf"
  [[ ! -f "$STATE_DIR/$tag.done" ]] || continue
  build_b "$config"; gptq="checkpoints/r14_short_gptq_$config"
  if [[ ! -f "$artifact" ]]; then
    extension=(); [[ -z "$input_vocab" ]] || extension=(--input-vocab-size "$input_vocab" --input-extension-bits "$extension_bits")
    set +e
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py --gptq-model "$gptq" \
      --vocab-corpus "$TRACES" --vocab-size 30000 "${extension[@]}" \
      --vocab-strategy problem-first --group-size 128 --embedding-predictor token272 \
      --predictor-device cuda:0 --lossless-codec zlib --zlib-level 6 --out "$artifact"
    status=$?; set -e
    if (( status != 0 )); then
      if [[ ! -f "$artifact.json" ]] || ! "$PYTHON" -c \
        'import json,sys; r=json.load(open(sys.argv[1])); raise SystemExit(0 if r["disk_bytes"]>=1682400000 else 1)' \
        "$artifact.json"; then
        echo "ABORT: artifact construction failed for $tag (status $status)" >&2
        exit "$status"
      fi
      cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
      clean_artifact "$artifact"; touch "$STATE_DIR/$tag.done"; continue
    fi
  fi
  "$PYTHON" scripts/17_validate_artifact.py --artifact "$artifact" \
    --keep-ids "$artifact.keep_ids.json" --expected-vocab-size 30000 --expected-recipe "$config"
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  clean_path "$restore"
  "$PYTHON" scripts/15_restore_submission.py --model "$SHORT_SOURCE" --artifact "$artifact" \
    --embedding-fill token --out "$restore"
  run_band "$restore" "$tag" B "fixed:$artifact.keep_ids.json"
  clean_path "$restore"
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  [[ -f "$checkpoint" ]] && metric_at_least "$checkpoint" accuracy .879 || clean_artifact "$artifact"
  touch "$STATE_DIR/$tag.done"
done

echo "ROUND 14 / PHASE 3: learned GSQ Bucket-A representations"
for kind in 2bit ternary binary; do
  tag="gsq_${kind}_a"; model="checkpoints/r14_$tag"; root="$GSQ_ROOT/$kind"
  if [[ ! -f "$STATE_DIR/$tag.done" ]]; then
    config="$(pwd)/$ROUND_DIR/gsq_${kind}.yaml"
    export EAIMATH_GSQ_MODEL="$(pwd)/$SHORT_SOURCE" EAIMATH_GSQ_ROOT="$GSQ_ROOT" EAIMATH_TRACES="$(pwd)/$TRACES"
    export PYTHONPATH="$(pwd)/$GSQ_SOURCE" GSQ_SKIP_DIST_DESTROY=1
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" "$GSQ_SOURCE/main.py" --config "$config" --resume --max-layers 1
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" "$GSQ_SOURCE/main.py" --config "$config" --resume
    run_dir="$($PYTHON -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); rows=[q.parent for q in p.glob("*/progress.json")]; print(max(rows,key=lambda q:q.stat().st_mtime))' "$root")"
    group_size=128
    [[ "$kind" != ternary ]] || group_size=256
    clean_path "$model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/34_export_gsq_dense.py \
      --gsq-source "$GSQ_SOURCE" --run-dir "$run_dir" --model "$SHORT_SOURCE" \
      --kind "$kind" --traces "$TRACES" --group-size "$group_size" \
      --predictor-device cuda:0 --out "$model"
    cp "$model/gsq_a_report.json" "$ROUND_DIR/live-$tag-build.json"
    run_a "$model" "$tag" "$model/gsq_a_keep_ids.json"
    screen="$ROUND_DIR/${tag}_screen_n12_t32768_rp120/summary.json"
    if ! "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if m["accuracy"]>=.08 or (m["parse_rate"]>=.65 and m["truncation_rate"]<=.85) else 1)' "$screen"; then
      clean_path "$model"; clean_path "$root"
    fi
    touch "$STATE_DIR/$tag.done"
  fi
done

touch "$STATE_DIR/round.complete"
"$PYTHON" scripts/35_collect_round14.py
echo "ROUND 14 COMPLETE"
