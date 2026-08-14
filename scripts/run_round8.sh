#!/usr/bin/env bash
# Extensive Round 8 campaign: calibrated GPTQ for bucket B, a corrected
# vocabulary curve, and clean high-precision sharing controls for bucket A.
#
#   ./scripts/run_round8.sh 0,1,2,3 data/traces.jsonl
#
# The first physical GPU builds checkpoints. All listed GPUs evaluate disjoint
# shards in parallel. Any inherited CUDA_VISIBLE_DEVICES is deliberately unset
# so the ids above always mean physical nvidia-smi ids.
set -euo pipefail

GPU_IDS="${1:?usage: run_round8.sh <gpu-ids, e.g. 0,1,2,3> [calibration.jsonl]}"
CALIBRATION="${2:-data/traces.jsonl}"
QUANT_GPU="${GPU_IDS%%,*}"
PYTHON="${ROUND8_PYTHON:-$(command -v python)}"
ROUND="r08_extensive_ab"
ROUND_DIR="experiments/rounds/${ROUND}"
LOG_DIR="$ROUND_DIR/logs"
RUNNER_LOG="$LOG_DIR/runner.log"
export EAIMATH_LOG_DIR="$LOG_DIR"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi

mkdir -p "$LOG_DIR"
exec > >(tee -a "$RUNNER_LOG") 2>&1

if ! "$PYTHON" -c "import gptqmodel, vllm" >/dev/null 2>&1; then
  echo "ERROR: the current environment is not ready for Round 8." >&2
  echo "Run once: ./scripts/setup_round8.sh" >&2
  exit 1
fi

# Do not spend an hour generating traces before discovering a damaged package
# set, a filtered CUDA view, or a busy/invalid GPU selection.
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS"

if [[ ! -f "$CALIBRATION" ]]; then
  echo "Calibration traces not found; generating the Round 8 calibration pool first."
  ROUND8_PYTHON="$PYTHON" ./scripts/prepare_round8_traces.sh "$GPU_IDS" "$CALIBRATION"
fi

"$PYTHON" scripts/12_round8_preflight.py \
  --gpus "$GPU_IDS" \
  --calibration "$CALIBRATION"

mkdir -p "$ROUND_DIR"
echo "Round 8 may retain roughly 75-90 GB of checkpoints for resume safety."
echo "Expected two-GPU wall time: roughly 19-32 h on RTX 6000 Ada including trace generation."
echo "Selected physical GPUs: $GPU_IDS (checkpoint builds use physical GPU $QUANT_GPU)."
echo "Complete runner log: $RUNNER_LOG"
nvidia-smi -i "$GPU_IDS" --query-gpu=index,name,memory.used,memory.total \
  --format=csv,noheader || true

build_rtn() {
  local config="$1"
  local out="$2"
  local share="${3:-1}"
  local init="${4:-mean}"
  if [[ -f "$out/size_report.json" ]]; then
    echo "[resume] RTN checkpoint exists: $out"
    return
  fi
  CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/07_make_checkpoint.py \
    --config "$config" \
    --out "$out" \
    --quant-device cuda:0 \
    --share-mlp "$share" \
    --share-init "$init"
}

build_gptq() {
  local source="$1"
  local config="$2"
  local components="$3"
  local activation_order="$4"
  local out="$5"
  if [[ -f "$out/experiment_config.json" ]]; then
    echo "[resume] GPTQ checkpoint exists: $out"
    return
  fi
  # Word splitting is intentional for the space-separated component list.
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/10_build_gptq.py \
    --model "$source" \
    --config "$config" \
    --gptq-components $components \
    --calibration "$CALIBRATION" \
    --out "$out" \
    --num-samples 128 \
    --max-calibration-tokens 4096 \
    --activation-order "$activation_order" \
    --device cuda:0
}

eval_sharded() {
  local backend="$1"
  local model="$2"
  local run_name="$3"
  shift 3
  if [[ -f "$ROUND_DIR/$run_name/summary.json" ]]; then
    echo "[resume] merged evaluation exists: $run_name"
    return
  fi
  ./scripts/run_sharded.sh "$GPU_IDS" \
    --backend "$backend" \
    --model "$model" \
    --datasets gate \
    --max-new-tokens 32768 \
    --batch-size 2 \
    --repetition-penalty 1.20 \
    --round "$ROUND" \
    --run-name "$run_name" \
    "$@"
  "$PYTHON" scripts/03_merge_shards.py \
    --experiments-dir "$ROUND_DIR" \
    --prefix "$run_name"
  echo "Diagnostics captured for $run_name:"
  if command -v rg >/dev/null 2>&1; then
    rg -n "WARNING|ERROR|fallback|Fallback|Traceback" \
      "$LOG_DIR"/"${run_name}"*shard*.log || true
  else
    grep -nE "WARNING|ERROR|fallback|Fallback|Traceback" \
      "$LOG_DIR"/"${run_name}"*shard*.log || true
  fi
}

smoke_gptq() {
  local model="$1"
  local tag="$2"
  if [[ -f "$ROUND_DIR/smoke_${tag}_n2_t512/summary.json" ]]; then
    return
  fi
  CUDA_VISIBLE_DEVICES="$QUANT_GPU" "$PYTHON" scripts/02_baseline_eval.py \
    --backend vllm \
    --model "$model" \
    --datasets gate \
    --limit 2 \
    --max-new-tokens 512 \
    --batch-size 1 \
    --repetition-penalty 1.20 \
    --round "$ROUND" \
    --run-name "smoke_${tag}_n2_t512"
}

echo ""
echo "ROUND 8 / PHASE 1: Math-CoT GPTQ builds and immediate loader checks"
PHASE_STARTED=$SECONDS
build_gptq Qwen/Qwen3.5-4B m3l16a16e16 "mlp" gar \
  checkpoints/r08_gptq_mlp3_gar
smoke_gptq checkpoints/r08_gptq_mlp3_gar gptq_mlp3_gar
build_gptq Qwen/Qwen3.5-4B m3l16a16e16 "mlp" desc_act \
  checkpoints/r08_gptq_mlp3_descact
smoke_gptq checkpoints/r08_gptq_mlp3_descact gptq_mlp3_descact
build_rtn m16l16a8e8 checkpoints/r08_source_a8e8
build_gptq checkpoints/r08_source_a8e8 m3l4a8e8 "mlp linear_attn" gar \
  checkpoints/r08_gptq_m3l4a8e8
smoke_gptq checkpoints/r08_gptq_m3l4a8e8 gptq_m3l4a8e8
build_rtn m16l16a6e4 checkpoints/r08_source_a6e4
build_gptq checkpoints/r08_source_a6e4 m3l4a6e4 "mlp linear_attn" gar \
  checkpoints/r08_gptq_m3l4a6e4
smoke_gptq checkpoints/r08_gptq_m3l4a6e4 gptq_m3l4a6e4
build_gptq checkpoints/r08_source_a8e8 m3l3a8e8 "mlp linear_attn" gar \
  checkpoints/r08_gptq_m3l3a8e8
smoke_gptq checkpoints/r08_gptq_m3l3a8e8 gptq_m3l3a8e8
echo "Phase 1 wall time: $(((SECONDS - PHASE_STARTED) / 60)) min"

echo ""
echo "ROUND 8 / PHASE 2: calibrated GPTQ gate evaluations"
PHASE_STARTED=$SECONDS
eval_sharded vllm checkpoints/r08_gptq_mlp3_gar \
  gptq_mlp3_mathcot_gar_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_gptq_mlp3_descact \
  gptq_mlp3_mathcot_descact_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_gptq_m3l4a8e8 \
  gptq_m3l4a8e8_mathcot_gar_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_gptq_m3l4a6e4 \
  gptq_m3l4a6e4_mathcot_gar_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_gptq_m3l3a8e8 \
  gptq_m3l3a8e8_mathcot_gar_gate_t32768_rp12
echo "Phase 2 wall time: $(((SECONDS - PHASE_STARTED) / 60)) min"

echo ""
echo "ROUND 8 / PHASE 3: corrected vocabulary curve on healthy C"
PHASE_STARTED=$SECONDS
build_rtn m5l6a8e4 checkpoints/r08_vocab_healthy_c
for vocab in 65536 49152 32768 30000; do
  eval_sharded vllm checkpoints/r08_vocab_healthy_c \
    "vocab_c_${vocab}_gate_t32768_rp12" \
    --vocab-size "$vocab" \
    --vocab-corpus "$CALIBRATION"
done
echo "Phase 3 wall time: $(((SECONDS - PHASE_STARTED) / 60)) min"

echo ""
echo "ROUND 8 / PHASE 4: clean BF16 sharing controls for bucket A"
PHASE_STARTED=$SECONDS
build_rtn w16 checkpoints/r08_share2_mean 2 mean
build_rtn w16 checkpoints/r08_share2_first 2 first
build_rtn w16 checkpoints/r08_share4_mean 4 mean
eval_sharded vllm checkpoints/r08_share2_mean \
  share_bf16_sh2_mean_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_share2_first \
  share_bf16_sh2_first_gate_t32768_rp12
eval_sharded vllm checkpoints/r08_share4_mean \
  share_bf16_sh4_mean_gate_t32768_rp12
echo "Phase 4 wall time: $(((SECONDS - PHASE_STARTED) / 60)) min"

echo ""
echo "ROUND 8 COMPLETE"
echo "Total runner wall time: $((SECONDS / 3600))h $(((SECONDS % 3600) / 60))m"
"$PYTHON" scripts/11_summarize_round.py "$ROUND_DIR" \
  gptq_mlp3_mathcot_gar_gate_t32768_rp12 \
  gptq_mlp3_mathcot_descact_gate_t32768_rp12 \
  gptq_m3l4a8e8_mathcot_gar_gate_t32768_rp12 \
  gptq_m3l4a6e4_mathcot_gar_gate_t32768_rp12 \
  gptq_m3l3a8e8_mathcot_gar_gate_t32768_rp12 \
  vocab_c_65536_gate_t32768_rp12 \
  vocab_c_49152_gate_t32768_rp12 \
  vocab_c_32768_gate_t32768_rp12 \
  vocab_c_30000_gate_t32768_rp12 \
  share_bf16_sh2_mean_gate_t32768_rp12 \
  share_bf16_sh2_first_gate_t32768_rp12 \
  share_bf16_sh4_mean_gate_t32768_rp12

echo ""
echo "Paste the final table plus all ERROR/WARNING/fallback lines back into Codex."
