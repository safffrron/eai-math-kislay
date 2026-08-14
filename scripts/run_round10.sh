#!/usr/bin/env bash
# Round 10: optimize the physical Bucket-B artifact and measure whether
# low-rank layer deltas preserve enough identity to reopen Bucket A.
#
#   ./scripts/run_round10.sh 2,3 data/traces.jsonl
set -euo pipefail

GPU_IDS="${1:?usage: run_round10.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
QUANT_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND10_PYTHON:-$(command -v python)}"
ROUND="r10_extensive_ab"
ROUND_DIR="experiments/rounds/${ROUND}"
LOG_DIR="$ROUND_DIR/logs"
GPTQ_SOURCE="checkpoints/r08_gptq_m3l3a8e8"
RUNNER_LOG="$LOG_DIR/runner.log"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi

mkdir -p "$LOG_DIR"
# Start a clean log on every invocation. Individual run summaries make the
# experiment resumable; stale tracebacks from an earlier attempt are not evidence.
exec > >(tee "$RUNNER_LOG") 2>&1

echo "ROUND 10 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" \
  --calibration "$TRACES" \
  --min-free-disk-gb 30 \
  --recommended-free-disk-gb 45

if [[ ! -f "$GPTQ_SOURCE/experiment_config.json" ]]; then
  echo "Round 10 requires checkpoints/r08_gptq_m3l3a8e8 from the completed Round 8." >&2
  echo "Run ./scripts/run_round9.sh $GPU_IDS $TRACES once to rebuild it." >&2
  exit 1
fi

eval_sharded() {
  local model="$1"
  local run_name="$2"
  local datasets="$3"
  local limit="$4"
  local penalty="$5"
  local keep_ids="${6:-}"
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] merged evaluation exists: $run_name"
    return
  fi
  local limit_args=()
  if [[ "$limit" != "all" ]]; then
    limit_args=(--limit "$limit")
  fi
  local vocab_args=()
  if [[ -n "$keep_ids" ]]; then
    vocab_args=(--vocab-keep-file "$keep_ids")
  fi
  ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend vllm \
    --model "$model" \
    --datasets "$datasets" \
    "${limit_args[@]}" \
    --max-new-tokens 32768 \
    --batch-size 2 \
    --repetition-penalty "$penalty" \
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
    echo "deleted reproducible intermediate: $target"
  fi
}

clean_artifact_bundle() {
  local artifact="$1"
  clean_checkpoint "$artifact"
  clean_checkpoint "${artifact}.json"
  clean_checkpoint "${artifact}.keep_ids.json"
}

restore_artifact() {
  local artifact="$1"
  local out="$2"
  if [[ -f "$out/artifact_restore.json" ]]; then
    echo "[resume] restore exists: $out"
    return
  fi
  if [[ -e "$out" ]]; then
    echo "discarding incomplete, reproducible restore: $out"
    clean_checkpoint "$out"
  fi
  "$PYTHON" scripts/15_restore_submission.py \
    --artifact "$artifact" \
    --out "$out" \
    --embedding-fill zero
}

build_b_artifact() {
  local tag="$1"
  local vocab_size="$2"
  local artifact="$3"
  local keep_ids="${artifact}.keep_ids.json"
  if [[ ! -f "$artifact" \
      && -f "$ROUND_DIR/${tag}_gate_t32768_rp115/summary.json" \
      && -f "$ROUND_DIR/${tag}_gate_t32768_rp120/summary.json" \
      && -f "$ROUND_DIR/${tag}_gate_t32768_rp125/summary.json" \
      && -f "$ROUND_DIR/${tag}_artifact_report.json" \
      && -f "$ROUND_DIR/${tag}_vocab_coverage.json" ]]; then
    echo "[resume] all $tag gates and compact reports exist; artifact need not be rebuilt"
    return
  fi
  if [[ ! -f "$artifact" ]]; then
    "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$GPTQ_SOURCE" \
      --vocab-corpus "$TRACES" \
      --vocab-size "$vocab_size" \
      --vocab-strategy problem-first \
      --out "$artifact"
  else
    echo "[resume] artifact exists: $artifact"
  fi
  "$PYTHON" scripts/17_validate_artifact.py \
    --artifact "$artifact" \
    --keep-ids "$keep_ids" \
    --expected-vocab-size "$vocab_size"
  "$PYTHON" scripts/16_vocab_coverage.py \
    --keep-ids "$keep_ids" \
    --datasets gate checkpoint \
    --out "$ROUND_DIR/${tag}_vocab_coverage.json"
  cp "${artifact}.json" "$ROUND_DIR/${tag}_artifact_report.json"
}

gate_b_artifact() {
  local tag="$1"
  local artifact="$2"
  local penalty="$3"
  local penalty_tag="$4"
  local keep_ids="${artifact}.keep_ids.json"
  local restored="checkpoints/r10_${tag}_zero_hf"
  local run_name="${tag}_gate_t32768_rp${penalty_tag}"
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] merged evaluation exists: $run_name"
    clean_checkpoint "$restored"
    return
  fi
  restore_artifact "$artifact" "$restored"
  eval_sharded "$restored" "$run_name" gate all "$penalty" "$keep_ids"
  clean_checkpoint "$restored"
}

echo ""
echo "ROUND 10 / PHASE 1: problem-first physical Bucket-B artifacts"
B1_ARTIFACT="checkpoints/r10_b1_pf30000.pt"
B2_ARTIFACT="checkpoints/r10_b2_pf36000.pt"
build_b_artifact b1_pf30 30000 "$B1_ARTIFACT"
build_b_artifact b2_pf36 36000 "$B2_ARTIFACT"

echo ""
echo "ROUND 10 / PHASE 2: 2 x 3 physical vocabulary/decoding grid"
for penalty_spec in "1.15:115" "1.20:120" "1.25:125"; do
  penalty="${penalty_spec%%:*}"
  penalty_tag="${penalty_spec##*:}"
  gate_b_artifact b1_pf30 "$B1_ARTIFACT" "$penalty" "$penalty_tag"
  gate_b_artifact b2_pf36 "$B2_ARTIFACT" "$penalty" "$penalty_tag"
done

echo ""
echo "ROUND 10 / PHASE 3: n=560 for the automatically selected B winner"
BEST_B_RUN="$("$PYTHON" scripts/20_collect_round10.py --select-best)"
case "$BEST_B_RUN" in
  b1_pf30_gate_t32768_rp115) BEST_TAG=b1_pf30; BEST_ARTIFACT="$B1_ARTIFACT"; BEST_RP=1.15; BEST_RP_TAG=115 ;;
  b1_pf30_gate_t32768_rp120) BEST_TAG=b1_pf30; BEST_ARTIFACT="$B1_ARTIFACT"; BEST_RP=1.20; BEST_RP_TAG=120 ;;
  b1_pf30_gate_t32768_rp125) BEST_TAG=b1_pf30; BEST_ARTIFACT="$B1_ARTIFACT"; BEST_RP=1.25; BEST_RP_TAG=125 ;;
  b2_pf36_gate_t32768_rp115) BEST_TAG=b2_pf36; BEST_ARTIFACT="$B2_ARTIFACT"; BEST_RP=1.15; BEST_RP_TAG=115 ;;
  b2_pf36_gate_t32768_rp120) BEST_TAG=b2_pf36; BEST_ARTIFACT="$B2_ARTIFACT"; BEST_RP=1.20; BEST_RP_TAG=120 ;;
  b2_pf36_gate_t32768_rp125) BEST_TAG=b2_pf36; BEST_ARTIFACT="$B2_ARTIFACT"; BEST_RP=1.25; BEST_RP_TAG=125 ;;
  *) echo "unexpected B selection: $BEST_B_RUN" >&2; exit 1 ;;
esac
BEST_KEEP="${BEST_ARTIFACT}.keep_ids.json"
BEST_RESTORE="checkpoints/r10_${BEST_TAG}_zero_hf"
BEST_CHECKPOINT_RUN="${BEST_TAG}_checkpoint_t32768_rp${BEST_RP_TAG}"
restore_artifact "$BEST_ARTIFACT" "$BEST_RESTORE"
eval_sharded "$BEST_RESTORE" "$BEST_CHECKPOINT_RUN" checkpoint all "$BEST_RP" "$BEST_KEEP"
clean_checkpoint "$BEST_RESTORE"

build_and_eval_delta() {
  local factor="$1"
  local rank="$2"
  local tag="f${factor}_r${rank}"
  local out="checkpoints/r10_a_delta_${tag}"
  local report="$ROUND_DIR/a_delta_${tag}_build.json"
  local n30_run="a_delta_${tag}_n30_t32768_rp120"
  local gate_run="a_delta_${tag}_gate_t32768_rp120"
  if [[ -f "$ROUND_DIR/$n30_run/summary.json" ]]; then
    echo "[resume] A diagnostic exists: $n30_run"
    clean_checkpoint "$out"
    return
  fi
  if [[ ! -f "$out/delta_share_report.json" ]]; then
    if [[ -e "$out" ]]; then
      echo "discarding incomplete, reproducible delta checkpoint: $out"
      clean_checkpoint "$out"
    fi
    CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/19_build_delta_shared.py \
      --share-factor "$factor" \
      --rank "$rank" \
      --device cuda:0 \
      --niter 1 \
      --out "$out"
  fi
  cp "$out/delta_share_report.json" "$report"
  eval_sharded "$out" "$n30_run" gate 30 1.20
  local n30_summary="$ROUND_DIR/$n30_run/summary.json"
  if [[ "$factor" == "8" ]] && "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(m["accuracy"] < .20)' "$n30_summary"; then
    echo "$tag cleared the 0.20 signal threshold; expanding it to the full gate."
    eval_sharded "$out" "$gate_run" gate all 1.20
  else
    echo "$tag stays at n=30; it did not qualify for a full gate."
  fi
  clean_checkpoint "$out"
}

echo ""
echo "ROUND 10 / PHASE 4: Bucket-A low-rank layer-identity capacity curve"
build_and_eval_delta 2 64
build_and_eval_delta 8 64
build_and_eval_delta 8 32
build_and_eval_delta 8 16

echo ""
echo "ROUND 10 SUMMARY"
"$PYTHON" scripts/20_collect_round10.py
if [[ "$BEST_ARTIFACT" == "$B1_ARTIFACT" ]]; then
  clean_artifact_bundle "$B2_ARTIFACT"
else
  clean_artifact_bundle "$B1_ARTIFACT"
fi
echo "Retained for later: $GPTQ_SOURCE and selected artifact $BEST_ARTIFACT"
echo "Complete runner log: $RUNNER_LOG"
echo "Paste the ROUND 10 EVIDENCE block above into Codex."
