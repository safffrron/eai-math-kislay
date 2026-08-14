#!/usr/bin/env bash
# Round 12: learn one zero-byte brevity prior, then test whether it survives the
# exact A/B/C compression paths.  The job is resumable and keeps at most one
# useful B artifact and one useful C checkpoint.
#
#   ./scripts/run_round12.sh 2,3 data/traces.jsonl
set -euo pipefail

GPU_IDS="${1:?usage: run_round12.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
BUILD_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND12_PYTHON:-$(command -v python)}"
ROUND="r12_learned_cross_band"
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

echo "ROUND 12 PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" \
  --calibration "$TRACES" \
  --min-free-disk-gb 45 \
  --recommended-free-disk-gb 70
"$PYTHON" -c 'import peft; print("  peft", peft.__version__)'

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

metric_at_least() {
  local summary="$1"
  local field="$2"
  local threshold="$3"
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0) >= float(sys.argv[3]) else 1)' "$summary" "$field" "$threshold"
}

clean_path() {
  local target="$1"
  if [[ -e "$target" ]]; then
    "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
    echo "deleted reproducible intermediate: $target"
  fi
}

clean_losing_c_checkpoint() {
  local model="$1"
  local tag="$2"
  local winner_summary="$ROUND_DIR/${tag}_checkpoint_t32768_rp120/summary.json"
  if [[ ! -f "$winner_summary" ]] || ! metric_at_least "$winner_summary" accuracy .905001; then
    clean_path "$model"
  else
    echo "retaining measured C improvement: $model"
  fi
}

run_band_tiers() {
  local model="$1"
  local tag="$2"
  local band="$3"
  local vocab_mode="${4:-none}"
  local signal_name="${tag}_signal_n30_t32768_rp120"
  local gate_name="${tag}_gate_t32768_rp120"
  local checkpoint_name="${tag}_checkpoint_t32768_rp120"

  eval_sharded "$model" "$signal_name" gate 30 "$vocab_mode" || return 1
  local signal="$ROUND_DIR/$signal_name/summary.json"
  local signal_floor
  local gate_floor
  case "$band" in
    A) signal_floor=.08; gate_floor=.20 ;;
    B) signal_floor=.55; gate_floor=.74 ;;
    C) signal_floor=.75; gate_floor=.88 ;;
    *) echo "unknown band: $band" >&2; return 2 ;;
  esac
  if ! metric_at_least "$signal" accuracy "$signal_floor"; then
    echo "$tag stopped at n=30: accuracy below the $band signal floor $signal_floor."
    return
  fi

  eval_sharded "$model" "$gate_name" gate all "$vocab_mode" || return 1
  local gate="$ROUND_DIR/$gate_name/summary.json"
  if metric_at_least "$gate" accuracy "$gate_floor"; then
    echo "$tag cleared the $band gate; validating all 560 checkpoint problems."
    eval_sharded "$model" "$checkpoint_name" checkpoint all "$vocab_mode" || return 1
  else
    echo "$tag stopped at n=100: accuracy below the $band checkpoint floor $gate_floor."
  fi
}

run_a_tiers() {
  local model="$1"
  local tag="$2"
  local keep_file="$3"
  local screen_name="${tag}_screen_n12_t32768_rp120"
  eval_sharded "$model" "$screen_name" gate 12 "fixed:$keep_file" || return 1
  local screen="$ROUND_DIR/$screen_name/summary.json"
  if ! "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; ok=m["accuracy"]>=.08 or (m["parse_rate"]>=.65 and m["truncation_rate"]<=.85); raise SystemExit(0 if ok else 1)' "$screen"; then
    echo "$tag stopped at n=12: no coherent Bucket-A signal."
    return
  fi
  run_band_tiers "$model" "$tag" A "fixed:$keep_file"
}

a_recovery_rank() {
  case "$1" in
    ternary_mlp_binary_gdn) echo 8 ;;
    vq15_uniform|vq1_mlp_protect_gdn) echo 16 ;;
    *) echo 0 ;;
  esac
}

echo ""
echo "ROUND 12 / PHASE 0: choose diverse A branches from Round 11"
if [[ -n "${ROUND12_A_PRESETS:-}" ]]; then
  A_PRESET_CSV="$ROUND12_A_PRESETS"
  echo "using operator override: $A_PRESET_CSV"
  "$PYTHON" -c 'import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({"selection_source":"ROUND12_A_PRESETS override","selected":sys.argv[2].split(",")},indent=2))' "$ROUND_DIR/live-a-selection.json" "$A_PRESET_CSV"
else
  A_PRESET_CSV="$("$PYTHON" scripts/25_select_round11.py --top 3 --shell --json-out "$ROUND_DIR/live-a-selection.json")"
  echo "automatic A selection: $A_PRESET_CSV"
fi
"$PYTHON" -c 'import runpy,sys; known=runpy.run_path("scripts/22_build_extreme.py")["PRESETS"]; requested=[x for x in sys.argv[1].split(",") if x]; bad=[x for x in requested if x not in known]; assert requested and not bad, f"invalid ROUND12_A_PRESETS: {bad or sys.argv[1]}"' "$A_PRESET_CSV"
IFS=',' read -ra A_PRESETS <<<"$A_PRESET_CSV"

echo ""
echo "ROUND 12 / PHASE 1: exact Qwen3.5 PARO INT4 control"
if [[ "${ROUND12_SKIP_PARO:-0}" == "1" ]]; then
  echo "skipped by ROUND12_SKIP_PARO=1"
elif "$PYTHON" -c 'import paroquant' >/dev/null 2>&1; then
  if ! run_band_tiers "z-lab/Qwen3.5-4B-PARO" "paro_int4" C none; then
    echo "WARNING: isolated PARO control failed; learned cross-band phases continue."
  fi
else
  echo "WARNING: paroquant is absent; run ./scripts/setup_round12.sh to enable this isolated control."
fi

echo ""
echo "ROUND 12 / PHASE 1B: fixed-transform codec kill gate"
if [[ "${ROUND12_SKIP_TRANSFORM:-0}" == "1" ]]; then
  echo "skipped by ROUND12_SKIP_TRANSFORM=1"
else
  TRANSFORM_MODEL="checkpoints/r12_hadamard_c_m5l6a8e4"
  TRANSFORM_CHECKPOINT="$ROUND_DIR/hadamard_c_m5l6a8e4_checkpoint_t32768_rp120/summary.json"
  if [[ -f "$TRANSFORM_CHECKPOINT" ]]; then
    echo "[resume] completed fixed-transform checkpoint evaluation exists"
  else
    if [[ ! -f "$TRANSFORM_MODEL/transform_codec_report.json" ]]; then
      clean_path "$TRANSFORM_MODEL"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/27_build_transform_codec.py \
        --model Qwen/Qwen3.5-4B \
        --config m5l6a8e4 \
        --group-size 128 \
        --device cuda:0 \
        --out "$TRANSFORM_MODEL"
    fi
    cp "$TRANSFORM_MODEL/transform_codec_report.json" "$ROUND_DIR/live-hadamard-c-build.json"
    if ! run_band_tiers "$TRANSFORM_MODEL" "hadamard_c_m5l6a8e4" C none; then
      echo "WARNING: transform-codec evaluation failed; learned branches continue."
    fi
    # This is a representation kill gate, not a checkpoint candidate: its source
    # is fixed and it must beat the already-recorded C anchor before refinement.
    clean_path "$TRANSFORM_MODEL"
  fi
fi

train_and_fan_out() {
  local tag="$1"
  local max_trace_tokens="$2"
  local max_length="$3"
  local rank="$4"
  local alpha="$5"
  local enable_a_recovery="$6"
  local trained="checkpoints/r12_train_${tag}"
  local done_marker="$ROUND_DIR/live-${tag}-complete.json"
  local failure_marker="$ROUND_DIR/live-${tag}-failed.json"
  local branch_failed=0

  if [[ -f "$done_marker" ]]; then
    echo "[resume] complete learned branch: $tag"
    clean_path "$trained"
    return
  fi

  echo ""
  echo "ROUND 12 / LEARNED BRANCH: $tag"
  if [[ ! -f "$trained/training_report.json" ]]; then
    clean_path "$trained"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py \
      --traces "$TRACES" \
      --out "$trained" \
      --epochs 1 \
      --batch-size 1 \
      --grad-accum 16 \
      --lr 5e-5 \
      --lora-rank "$rank" \
      --lora-alpha "$alpha" \
      --max-length "$max_length" \
      --max-trace-tokens "$max_trace_tokens" \
      --seed 6013 \
      --device cuda:0
  fi
  cp "$trained/training_report.json" "$ROUND_DIR/live-${tag}-training.json"

  echo "[$tag] BF16 learned-prior sanity control"
  eval_sharded "$trained" "${tag}_bf16_signal_n30_t32768_rp120" gate 30 none

  echo "[$tag] Bucket C: established m5l6a8e4 recipe"
  local c_model="checkpoints/r12_${tag}_c_m5l6a8e4"
  if [[ ! -f "$c_model/size_report.json" ]]; then
    clean_path "$c_model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --model "$trained" \
      --config m5l6a8e4 \
      --group-size 128 \
      --quant-device cuda:0 \
      --out "$c_model"
  fi
  cp "$c_model/size_report.json" "$ROUND_DIR/live-${tag}-c-build.json"
  local c_failed=0
  if ! run_band_tiers "$c_model" "${tag}_c_m5l6a8e4" C none; then
    echo "WARNING: $tag Bucket-C evaluation failed; continuing."
    branch_failed=1
    c_failed=1
  fi
  if [[ "$c_failed" == "0" ]]; then
    clean_losing_c_checkpoint "$c_model" "${tag}_c_m5l6a8e4"
  fi

  echo "[$tag] Bucket C: zero-byte exact MLP gauge preconditioner"
  local gauge_source="checkpoints/r12_${tag}_gauge_source"
  local gauge_c_model="checkpoints/r12_${tag}_gauge_c_m5l6a8e4"
  if [[ ! -f "$gauge_source/gauge_report.json" ]]; then
    clean_path "$gauge_source"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/28_gauge_precondition.py \
      --model "$trained" \
      --device cuda:0 \
      --out "$gauge_source"
  fi
  cp "$gauge_source/gauge_report.json" "$ROUND_DIR/live-${tag}-gauge-build.json"
  if [[ ! -f "$gauge_c_model/size_report.json" ]]; then
    clean_path "$gauge_c_model"
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
      --model "$gauge_source" \
      --config m5l6a8e4 \
      --group-size 128 \
      --quant-device cuda:0 \
      --out "$gauge_c_model"
  fi
  cp "$gauge_c_model/size_report.json" "$ROUND_DIR/live-${tag}-gauge-c-build.json"
  local gauge_c_failed=0
  if ! run_band_tiers "$gauge_c_model" "${tag}_gauge_c_m5l6a8e4" C none; then
    echo "WARNING: $tag gauge-C evaluation failed; continuing."
    branch_failed=1
    gauge_c_failed=1
  fi
  if [[ "$gauge_c_failed" == "0" ]]; then
    clean_losing_c_checkpoint "$gauge_c_model" "${tag}_gauge_c_m5l6a8e4"
  fi
  clean_path "$gauge_source"

  echo "[$tag] Bucket B: physical m3l3a8e8 + 30k-row artifact"
  local b_source="checkpoints/r12_${tag}_b_source_a8e8"
  local b_gptq="checkpoints/r12_${tag}_b_gptq_m3l3a8e8"
  local b_artifact="checkpoints/r12_${tag}_b_v30000.pt"
  local b_restore="checkpoints/r12_${tag}_b_zero_hf"
  local b_token_restore="checkpoints/r12_${tag}_b_token_hf"
  if [[ -f "$b_artifact" ]] && ! "$PYTHON" -c 'import sys,torch; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False); raise SystemExit(0 if p.get("embedding_predictor") else 1)' "$b_artifact"; then
    echo "legacy artifact has no token predictor; rebuilding it"
    clean_path "$b_artifact"
    clean_path "${b_artifact}.json"
    clean_path "${b_artifact}.keep_ids.json"
  fi
  if [[ ! -f "$b_artifact" || ! -f "${b_artifact}.json" || ! -f "${b_artifact}.keep_ids.json" ]]; then
    clean_path "$b_artifact"
    clean_path "${b_artifact}.json"
    clean_path "${b_artifact}.keep_ids.json"
    if [[ ! -f "$b_source/size_report.json" ]]; then
      clean_path "$b_source"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
        --model "$trained" \
        --config m16l16a8e8 \
        --group-size 128 \
        --quant-device cuda:0 \
        --out "$b_source"
    fi
    if [[ ! -f "$b_gptq/experiment_config.json" ]]; then
      clean_path "$b_gptq"
      CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/10_build_gptq.py \
        --model "$b_source" \
        --calibration "$TRACES" \
        --config m3l3a8e8 \
        --gptq-components mlp linear_attn \
        --num-samples 128 \
        --max-calibration-tokens 4096 \
        --group-size 128 \
        --activation-order gar \
        --device cuda:0 \
        --out "$b_gptq"
    fi
    CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/14_pack_submission.py \
      --gptq-model "$b_gptq" \
      --vocab-corpus "$TRACES" \
      --vocab-size 30000 \
      --vocab-strategy problem-first \
      --group-size 128 \
      --embedding-predictor token272 \
      --predictor-device cuda:0 \
      --out "$b_artifact"
  fi
  cp "$b_artifact.json" "$ROUND_DIR/live-${tag}-b-artifact.json"
  if [[ ! -f "$ROUND_DIR/live-${tag}-b-entropy.json" ]]; then
    "$PYTHON" scripts/29_entropy_audit.py \
      --artifact "$b_artifact" \
      --out "$ROUND_DIR/live-${tag}-b-entropy.json"
  fi
  clean_path "$b_restore"
  "$PYTHON" scripts/15_restore_submission.py \
    --model "$trained" \
    --artifact "$b_artifact" \
    --embedding-fill zero \
    --out "$b_restore"
  if ! run_band_tiers "$b_restore" "${tag}_b_m3l3a8e8_v30" B none; then
    echo "WARNING: $tag Bucket-B evaluation failed; continuing."
    branch_failed=1
  fi
  clean_path "$b_restore"

  echo "[$tag] Bucket B: tokenizer-predictive omitted-row fill"
  clean_path "$b_token_restore"
  "$PYTHON" scripts/15_restore_submission.py \
    --model "$trained" \
    --artifact "$b_artifact" \
    --embedding-fill token \
    --out "$b_token_restore"
  if ! run_band_tiers "$b_token_restore" "${tag}_b_m3l3a8e8_v30_token" B none; then
    echo "WARNING: $tag predictive Bucket-B evaluation failed; continuing."
    branch_failed=1
  fi
  clean_path "$b_token_restore"
  clean_path "$b_gptq"
  clean_path "$b_source"

  echo "[$tag] Bucket A: physical cold controls and charged recovery adapters"
  local preset
  for preset in "${A_PRESETS[@]}"; do
    local a_model="checkpoints/r12_${tag}_a_${preset}"
    local keep_a_base=0
    if [[ ! -f "$a_model/extreme_report.json" || ! -f "$a_model/keep_ids.json" ]]; then
      clean_path "$a_model"
      if ! CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/22_build_extreme.py \
        --model "$trained" \
        --preset "$preset" \
        --stored-vocab-rows 30000 \
        --vocab-corpus "$TRACES" \
        --device cuda:0 \
        --out "$a_model"; then
        echo "WARNING: $tag/$preset build failed; continuing."
        branch_failed=1
        clean_path "$a_model"
        continue
      fi
    fi
    cp "$a_model/extreme_report.json" "$ROUND_DIR/live-${tag}-a-${preset}-cold-build.json"
    if ! run_a_tiers \
      "$a_model" \
      "${tag}_a_${preset}_cold" \
      "$a_model/keep_ids.json"; then
      echo "WARNING: $tag/$preset evaluation failed; continuing."
      branch_failed=1
    fi

    local recovery_rank
    recovery_rank="$(a_recovery_rank "$preset")"
    if [[ "$enable_a_recovery" == "1" && "$recovery_rank" != "0" ]]; then
      local recovered="checkpoints/r12_${tag}_a_${preset}_recovery_hf"
      local adapter="checkpoints/r12_${tag}_a_${preset}_adapter"
      if [[ ! -f "$recovered/training_report.json" ]]; then
        clean_path "$recovered"
        clean_path "$adapter"
        if ! CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py \
          --model "$a_model" \
          --traces "$TRACES" \
          --out "$recovered" \
          --epochs 1 \
          --batch-size 1 \
          --grad-accum 16 \
          --lr 1e-4 \
          --lora-rank "$recovery_rank" \
          --lora-alpha "$((recovery_rank * 2))" \
          --target-profile mlp \
          --adapter-out "$adapter" \
          --base-representation-report "$a_model/extreme_report.json" \
          --representation-ceiling 840000000 \
          --vocab-keep-file "$a_model/keep_ids.json" \
          --max-length 8192 \
          --max-trace-tokens 6000 \
          --seed 6013 \
          --device cuda:0; then
          echo "WARNING: $tag/$preset charged recovery failed; continuing."
          branch_failed=1
          clean_path "$recovered"
          clean_path "$adapter"
          clean_path "$a_model"
          continue
        fi
      fi
      cp "$recovered/training_report.json" \
        "$ROUND_DIR/live-${tag}-a-${preset}-recovery-build.json"
      if ! run_a_tiers \
        "$recovered" \
        "${tag}_a_${preset}_recovery" \
        "$recovered/keep_ids.json"; then
        echo "WARNING: $tag/$preset recovery evaluation failed; continuing."
        branch_failed=1
      fi
      local recovery_checkpoint="$ROUND_DIR/${tag}_a_${preset}_recovery_checkpoint_t32768_rp120/summary.json"
      if [[ ! -f "$recovery_checkpoint" ]] || \
        ! metric_at_least "$recovery_checkpoint" accuracy .20; then
        clean_path "$adapter"
      else
        echo "retaining measured Bucket-A recovery adapter: $adapter"
        # The adapter is defined relative to this exact expanded reconstruction.
        # Keep that one base until a physical compact packer is built; the final
        # pruner retains only the best A pair.
        keep_a_base=1
      fi
      clean_path "$recovered"
    fi
    if [[ "$keep_a_base" == "0" ]]; then
      clean_path "$a_model"
    else
      echo "retaining exact Bucket-A adapter base: $a_model"
    fi
  done

  echo "[$tag] Bucket A: fixed-transform coefficient controls"
  local transform_preset
  for transform_preset in hadamard_ternary_protect_attn hadamard_sparse2_protect_attn; do
    local transform_a_model="checkpoints/r12_${tag}_a_${transform_preset}"
    if [[ ! -f "$transform_a_model/extreme_report.json" || ! -f "$transform_a_model/keep_ids.json" ]]; then
      clean_path "$transform_a_model"
      if ! CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/22_build_extreme.py \
        --model "$trained" \
        --preset "$transform_preset" \
        --stored-vocab-rows 30000 \
        --vocab-corpus "$TRACES" \
        --device cuda:0 \
        --out "$transform_a_model"; then
        echo "WARNING: $tag/$transform_preset build failed; continuing."
        branch_failed=1
        clean_path "$transform_a_model"
        continue
      fi
    fi
    cp "$transform_a_model/extreme_report.json" \
      "$ROUND_DIR/live-${tag}-a-${transform_preset}-build.json"
    if ! run_a_tiers \
      "$transform_a_model" \
      "${tag}_a_${transform_preset}" \
      "$transform_a_model/keep_ids.json"; then
      echo "WARNING: $tag/$transform_preset evaluation failed; continuing."
      branch_failed=1
    fi
    clean_path "$transform_a_model"
  done

  if [[ "$branch_failed" == "0" ]]; then
    clean_path "$trained"
    clean_path "$failure_marker"
    "$PYTHON" -c 'import json,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(json.dumps({"branch":sys.argv[2],"completed_at":time.time()},indent=2))' "$done_marker" "$tag"
  else
    echo "WARNING: $tag had an evaluation failure; retaining its trained source for a resumable retry."
    "$PYTHON" -c 'import json,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(json.dumps({"branch":sys.argv[2],"failed_at":time.time()},indent=2))' "$failure_marker" "$tag"
  fi
}

echo ""
echo "ROUND 12 / PHASE 2: short-chain prior (strong termination pressure)"
if [[ "${ROUND12_SKIP_SHORT:-0}" != "1" ]]; then
  train_and_fan_out short2500 2500 4096 16 32 "${ROUND12_RECOVER_SHORT:-0}"
fi

echo ""
echo "ROUND 12 / PHASE 3: balanced-chain prior (more reasoning coverage)"
if [[ "${ROUND12_SKIP_BALANCED:-0}" != "1" ]]; then
  local_recovery=1
  if [[ "${ROUND12_SKIP_A_RECOVERY:-0}" == "1" ]]; then
    local_recovery=0
  fi
  train_and_fan_out balanced6000 6000 8192 32 64 "$local_recovery"
fi

echo ""
echo "ROUND 12 / FINALIZE: retain only measured winners"
"$PYTHON" scripts/26_collect_round12.py --prune-checkpoints
echo "Complete runner log: $RUNNER_LOG"
echo "Paste the ROUND 12 EVIDENCE block above into Codex."
