#!/usr/bin/env bash
# Round 15: robust block allocation for C and reasoning-position-aware
# quantized-source recovery for the physical B frontier.
set -euo pipefail

GPU_IDS="${1:?usage: run_round15.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
IFS=',' read -ra GPU_ARRAY <<<"$GPU_IDS"
BUILD_GPU="${GPU_ARRAY[0]}"
AUX_GPU="${GPU_ARRAY[1]:-${GPU_ARRAY[0]}}"
PYTHON="${ROUND15_PYTHON:-$(command -v python)}"
ROUND="r15_reasoning_aware"
ROUND_DIR="experiments/rounds/$ROUND"
LOG_DIR="$ROUND_DIR/logs"
STATE_DIR=".work/r15"
CHECKPOINT_ROOT="checkpoints/r15"
SENSITIVITY_ROOT="$CHECKPOINT_ROOT/sensitivity"
ARTIFACT_ROOT="$CHECKPOINT_ROOT/artifacts"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
HISTORICAL_B_ARTIFACT="checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"
B_REBUILT_ARTIFACT="$CHECKPOINT_ROOT/source/b_frontier.ptz"
B_BASE_RESTORE="$CHECKPOINT_ROOT/source/b_frontier_restored"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$LOG_DIR" "$STATE_DIR" "$SENSITIVITY_ROOT" "$ARTIFACT_ROOT" "$CHECKPOINT_ROOT/source"
exec > >(tee "$LOG_DIR/runner.log") 2>&1

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible intermediate: $target"
  fi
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
  [[ ! -f "$ROUND_DIR/$tag/summary.json" ]] || { echo "[resume] evaluation exists: $tag"; return; }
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

echo "ROUND 15 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 55 --recommended-free-disk-gb 90
if [[ -f "$STATE_DIR/round.complete" ]]; then "$PYTHON" scripts/48_collect_round15.py; exit; fi

echo "ROUND 15 / PHASE 0: verify the retained short source and B frontier"
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py --traces "$TRACES" \
    --out "$SHORT_SOURCE" --epochs 1 --batch-size 1 --grad-accum 16 --lr 5e-5 \
    --lora-rank 16 --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 \
    --seed 6013 --device cuda:0
fi

B_ARTIFACT="$HISTORICAL_B_ARTIFACT"
if [[ ! -f "$B_ARTIFACT" || ! -f "$B_ARTIFACT.json" || ! -f "$B_ARTIFACT.keep_ids.json" ]]; then
  B_ARTIFACT="$B_REBUILT_ARTIFACT"
  if [[ ! -f "$B_REBUILT_ARTIFACT" || ! -f "$B_REBUILT_ARTIFACT.json" || ! -f "$B_REBUILT_ARTIFACT.keep_ids.json" ]]; then
    echo "Retained R13 B artifact or a required sidecar is absent; rebuilding it once."
    base_source="$CHECKPOINT_ROOT/source/b_frontier_prequant"
    base_gptq="$CHECKPOINT_ROOT/source/b_frontier_gptq"
    if [[ ! -f "$base_source/size_report.json" ]]; then
      clean_path "$base_source"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
        --model "$SHORT_SOURCE" --config m16l16a8e8 --group-size 128 \
        --quant-device cuda:0 --out "$base_source"
    fi
    if [[ ! -f "$base_gptq/experiment_config.json" ]]; then
      clean_path "$base_gptq"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py \
        --model "$base_source" --calibration "$TRACES" --config m3l4a8e8 \
        --gptq-components mlp linear_attn --num-samples 128 \
        --max-calibration-tokens 4096 --group-size 128 --activation-order gar \
        --device cuda:0 --out "$base_gptq"
    fi
    clean_artifact "$B_REBUILT_ARTIFACT"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$base_gptq" --vocab-corpus "$TRACES" --vocab-size 30000 \
      --vocab-strategy problem-first --group-size 128 --embedding-predictor token272 \
      --predictor-device cuda:0 --lossless-codec zlib --zlib-level 6 \
      --out "$B_REBUILT_ARTIFACT"
    clean_path "$base_source"
    clean_path "$base_gptq"
  fi
fi
"$PYTHON" scripts/17_validate_artifact.py --artifact "$B_ARTIFACT" \
  --keep-ids "$B_ARTIFACT.keep_ids.json" --expected-vocab-size 30000 \
  --expected-recipe m3l4a8e8

echo "ROUND 15 / PHASE 1: bootstrap and position-conditioned sensitivity"
capture_sensitivity() {
  local gpu="$1" out="$2" samples="$3" seed="$4" region="$5"
  [[ -f "$out" && -f "$out.json" ]] && return
  clean_path "$out"; clean_path "$out.json"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples "$samples" \
    --max-length 4096 --seed "$seed" --position-region "$region" \
    --completion-window 512 --device cuda:0 --out "$out"
}
capture_pair() {
  set +e
  capture_sensitivity "$1" "$2" "$3" "$4" "$5" &
  local pid_a=$!
  capture_sensitivity "$6" "$7" "$8" "$9" "${10}" &
  local pid_b=$!
  wait "$pid_a"; local status_a=$?
  wait "$pid_b"; local status_b=$?
  set -e
  if (( status_a != 0 || status_b != 0 )); then
    echo "ABORT: parallel sensitivity capture failed; both processes were reaped" >&2
    return 1
  fi
}
if (( ${#GPU_ARRAY[@]} >= 2 )); then
  capture_pair \
    "$BUILD_GPU" "$SENSITIVITY_ROOT/seq_seed1501.pt" 96 1501 sequence \
    "$AUX_GPU" "$SENSITIVITY_ROOT/seq_seed1502.pt" 96 1502 sequence
  capture_pair \
    "$BUILD_GPU" "$SENSITIVITY_ROOT/head_seed1503.pt" 64 1503 completion_head \
    "$AUX_GPU" "$SENSITIVITY_ROOT/tail_seed1504.pt" 64 1504 completion_tail
else
  capture_sensitivity "$BUILD_GPU" "$SENSITIVITY_ROOT/seq_seed1501.pt" 96 1501 sequence
  capture_sensitivity "$BUILD_GPU" "$SENSITIVITY_ROOT/seq_seed1502.pt" 96 1502 sequence
  capture_sensitivity "$BUILD_GPU" "$SENSITIVITY_ROOT/head_seed1503.pt" 64 1503 completion_head
  capture_sensitivity "$BUILD_GPU" "$SENSITIVITY_ROOT/tail_seed1504.pt" 64 1504 completion_tail
fi

if [[ ! -f "$SENSITIVITY_ROOT/seq_consensus.pt" || ! -f "$SENSITIVITY_ROOT/seq_consensus.pt.json" ]]; then
  clean_path "$SENSITIVITY_ROOT/seq_consensus.pt"
  clean_path "$SENSITIVITY_ROOT/seq_consensus.pt.json"
  "$PYTHON" scripts/47_merge_sensitivity.py \
    --input "$SENSITIVITY_ROOT/seq_seed1501.pt" \
    --input "$SENSITIVITY_ROOT/seq_seed1502.pt" \
    --out "$SENSITIVITY_ROOT/seq_consensus.pt"
fi
if [[ ! -f "$SENSITIVITY_ROOT/boundary_blend.pt" || ! -f "$SENSITIVITY_ROOT/boundary_blend.pt.json" ]]; then
  clean_path "$SENSITIVITY_ROOT/boundary_blend.pt"
  clean_path "$SENSITIVITY_ROOT/boundary_blend.pt.json"
  "$PYTHON" scripts/47_merge_sensitivity.py \
    --input "$SENSITIVITY_ROOT/seq_consensus.pt" --weight 2 \
    --input "$SENSITIVITY_ROOT/head_seed1503.pt" --weight 1 \
    --input "$SENSITIVITY_ROOT/tail_seed1504.pt" --weight 1 \
    --out "$SENSITIVITY_ROOT/boundary_blend.pt"
fi
for name in seq_seed1501 seq_seed1502 head_seed1503 tail_seed1504 seq_consensus boundary_blend; do
  cp "$SENSITIVITY_ROOT/$name.pt.json" "$ROUND_DIR/live-sensitivity-$name.json"
done

echo "ROUND 15 / PHASE 2: six Bucket-C robustness and position-allocation arms"
for row in \
  "c_seq_seed1501_b64:seq_seed1501.pt:64" \
  "c_seq_seed1502_b64:seq_seed1502.pt:64" \
  "c_seq_consensus_b64:seq_consensus.pt:64" \
  "c_seq_consensus_b32:seq_consensus.pt:32" \
  "c_seq_consensus_b128:seq_consensus.pt:128" \
  "c_boundary_blend_b64:boundary_blend.pt:64"; do
  tag="${row%%:*}"; rem="${row#*:}"; cache="${rem%%:*}"; block="${rem#*:}"
  model="$CHECKPOINT_ROOT/candidates/$tag"
  [[ ! -f "$STATE_DIR/$tag.done" ]] || continue
  if [[ ! -f "$model/block_adaptive_report.json" ]]; then
    clean_path "$model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/33_build_block_adaptive_c.py \
      --model "$SHORT_SOURCE" --sensitivity-cache "$SENSITIVITY_ROOT/$cache" \
      --objective activation --budget 3350000000 --row-block "$block" \
      --group-size 128 --device cuda:0 --out "$model"
  fi
  cp "$model/block_adaptive_report.json" "$ROUND_DIR/live-$tag-build.json"
  run_band "$model" "$tag" C
  clean_path "$model"
  touch "$STATE_DIR/$tag.done"
done

echo "ROUND 15 / PHASE 3: four quantized-source reasoning-recovery arms"
if [[ ! -f "$B_BASE_RESTORE/artifact_restore.json" ]]; then
  clean_path "$B_BASE_RESTORE"
  "$PYTHON" scripts/15_restore_submission.py --model "$SHORT_SOURCE" \
    --artifact "$B_ARTIFACT" --embedding-fill token --out "$B_BASE_RESTORE"
fi

for profile in uniform early tail boundary; do
  tag="b_qadapt_${profile}"
  trained="$CHECKPOINT_ROOT/candidates/${tag}_trained"
  prequant="$CHECKPOINT_ROOT/candidates/${tag}_prequant"
  gptq="$CHECKPOINT_ROOT/candidates/${tag}_gptq"
  artifact="$ARTIFACT_ROOT/${tag}.ptz"
  restore="$CHECKPOINT_ROOT/candidates/${tag}_restored"
  [[ ! -f "$STATE_DIR/$tag.done" ]] || continue
  if [[ ! -f "$trained/training_report.json" ]]; then
    clean_path "$trained"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py \
      --model "$B_BASE_RESTORE" --traces "$TRACES" \
      --vocab-keep-file "$B_ARTIFACT.keep_ids.json" --out "$trained" \
      --epochs 1 --batch-size 1 --grad-accum 16 --lr 2e-5 \
      --lora-rank 16 --lora-alpha 32 --max-length 4096 --max-trace-tokens 2500 \
      --loss-profile "$profile" --focus-tokens 512 --focus-weight 2 \
      --seed 1505 --target-profile full --device cuda:0
  fi
  cp "$trained/training_report.json" "$ROUND_DIR/live-$tag-training.json"
  if [[ ! -f "$prequant/size_report.json" ]]; then
    clean_path "$prequant"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --model "$trained" --config m16l16a8e8 --group-size 128 \
      --quant-device cuda:0 --out "$prequant"
  fi
  if [[ ! -f "$gptq/experiment_config.json" ]]; then
    clean_path "$gptq"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py \
      --model "$prequant" --calibration "$TRACES" --config m3l4a8e8 \
      --gptq-components mlp linear_attn --num-samples 128 \
      --max-calibration-tokens 4096 --group-size 128 --activation-order gar \
      --device cuda:0 --seed 1505 --out "$gptq"
  fi
  if [[ ! -f "$artifact" ]]; then
    clean_artifact "$artifact"
    set +e
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$gptq" --vocab-corpus "$TRACES" --vocab-size 30000 \
      --vocab-strategy problem-first --group-size 128 --embedding-predictor token272 \
      --predictor-device cuda:0 --lossless-codec zlib --zlib-level 6 --out "$artifact"
    pack_status=$?
    set -e
    if (( pack_status != 0 )); then
      if [[ -f "$artifact.json" ]] && "$PYTHON" -c \
        'import json,sys; r=json.load(open(sys.argv[1])); raise SystemExit(0 if r["disk_bytes"]>=1682400000 else 1)' \
        "$artifact.json"; then
        echo "SIZE-REJECTED: $tag changed code entropy enough to exceed Bucket B"
        cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
        clean_artifact "$artifact"
        clean_path "$trained"; clean_path "$prequant"; clean_path "$gptq"
        touch "$STATE_DIR/$tag.done"
        continue
      fi
      echo "ABORT: artifact construction failed for $tag (status $pack_status)" >&2
      exit "$pack_status"
    fi
  fi
  "$PYTHON" scripts/17_validate_artifact.py --artifact "$artifact" \
    --keep-ids "$artifact.keep_ids.json" --expected-vocab-size 30000 \
    --expected-recipe m3l4a8e8
  cp "$artifact.json" "$ROUND_DIR/live-$tag-artifact.json"
  clean_path "$restore"
  "$PYTHON" scripts/15_restore_submission.py --model "$trained" --artifact "$artifact" \
    --embedding-fill token --out "$restore"
  run_band "$restore" "$tag" B "fixed:$artifact.keep_ids.json"
  clean_path "$restore"
  checkpoint="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$checkpoint" ]] || ! metric_at_least "$checkpoint" accuracy .879; then
    clean_artifact "$artifact"
  fi
  clean_path "$trained"; clean_path "$prequant"; clean_path "$gptq"
  touch "$STATE_DIR/$tag.done"
done
clean_path "$B_BASE_RESTORE"

touch "$STATE_DIR/round.complete"
"$PYTHON" scripts/48_collect_round15.py
echo "ROUND 15 COMPLETE"
