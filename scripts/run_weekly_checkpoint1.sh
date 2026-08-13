#!/usr/bin/env bash
# Week-1 Track-1_40 finalization: physical artifact, integrity eval, sealed holdout.
set -euo pipefail

GPU_IDS="${1:?usage: run_weekly_checkpoint1.sh <gpu-ids, e.g. 2,3> [traces.jsonl]}"
TRACES="${2:-data/traces.jsonl}"
BUILD_GPU="${GPU_IDS%%,*}"
PYTHON="${WEEKLY_PYTHON:-$(command -v python)}"
ROUND="weekly_w01_track1_40"
ROUND_DIR="experiments/rounds/$ROUND"
STATE_DIR=".weekly-w01"
SHORT_SOURCE="checkpoints/r14_qwen3.5_short2500"
SENSITIVITY="checkpoints/r14_short_sensitivity.pt"
EXPANDED="checkpoints/r14_short_c_block64_activation"
ARTIFACT="checkpoints/week01_track1_40_block64.pt"
RESTORED="checkpoints/week01_track1_40_block64_restored"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Clearing inherited CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'."
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p experiments/logs "$ROUND_DIR" "$STATE_DIR"
exec > >(tee "experiments/logs/${ROUND}_runner.log") 2>&1

clean_path() {
  local target="$1"
  [[ ! -e "$target" ]] || "$PYTHON" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]); shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()' "$target"
}
metric_at_least() {
  "$PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["overall"]; raise SystemExit(0 if float(m.get(sys.argv[2]) or 0)>=float(sys.argv[3]) else 1)' "$1" "$2" "$3"
}
eval_sharded() {
  local model="$1" tier="$2"
  local tag="physical_block64_${tier}_t32768_rp120"
  [[ ! -f "$ROUND_DIR/$tag/summary.json" ]] || { echo "[resume] $tag"; return; }
  ./scripts/run_sharded.sh "$GPU_IDS" --backend vllm --model "$model" \
    --datasets "$tier" --max-new-tokens 32768 --batch-size 2 \
    --repetition-penalty 1.20 --round "$ROUND" --run-name "$tag"
  "$PYTHON" scripts/03_merge_shards.py --experiments-dir "$ROUND_DIR" --prefix "$tag"
}

echo "WEEK 1 FINALIZATION / PREFLIGHT"
"$PYTHON" scripts/12_round8_preflight.py --gpus "$GPU_IDS" --calibration "$TRACES" \
  --min-free-disk-gb 25 --recommended-free-disk-gb 40

echo "[1/7] reproducing the selected expanded checkpoint if needed"
if [[ ! -f "$SHORT_SOURCE/training_report.json" ]]; then
  clean_path "$SHORT_SOURCE"
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/09_brevity_sft.py \
    --traces "$TRACES" --out "$SHORT_SOURCE" --epochs 1 --batch-size 1 \
    --grad-accum 16 --lr 5e-5 --lora-rank 16 --lora-alpha 32 \
    --max-length 4096 --max-trace-tokens 2500 --seed 6013 --device cuda:0
fi
if [[ ! -f "$SENSITIVITY" ]]; then
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/30_capture_sensitivity.py \
    --model "$SHORT_SOURCE" --traces "$TRACES" --num-samples 32 --max-length 2048 \
    --device cuda:0 --out "$SENSITIVITY"
fi
if [[ ! -f "$EXPANDED/block_adaptive_report.json" ]]; then
  clean_path "$EXPANDED"
  CUDA_VISIBLE_DEVICES="$BUILD_GPU" "$PYTHON" scripts/33_build_block_adaptive_c.py \
    --model "$SHORT_SOURCE" --sensitivity-cache "$SENSITIVITY" \
    --objective activation --budget 3350000000 --row-block 64 --group-size 128 \
    --device cuda:0 --out "$EXPANDED"
fi

echo "[2/7] packing the actual compressed object"
if [[ ! -f "$ARTIFACT" ]]; then
  "$PYTHON" scripts/36_pack_block_adaptive_c.py --model "$SHORT_SOURCE" \
    --reference-model "$EXPANDED" \
    --allocation-report "$EXPANDED/block_adaptive_report.json" --out "$ARTIFACT"
fi
"$PYTHON" scripts/38_validate_block_adaptive_c.py --artifact "$ARTIFACT"

echo "[3/7] restoring the artifact through the submitted path"
if [[ ! -f "$RESTORED/block_adaptive_restore.json" ]]; then
  clean_path "$RESTORED"
  "$PYTHON" scripts/37_restore_block_adaptive_c.py --model Qwen/Qwen3.5-4B \
    --artifact "$ARTIFACT" --out "$RESTORED"
fi

echo "[4/7] physical gate integrity run"
eval_sharded "$RESTORED" gate
metric_at_least "$ROUND_DIR/physical_block64_gate_t32768_rp120/summary.json" accuracy .88 || {
  echo "ABORT: physical restore failed the .88 gate integrity floor; holdout remains sealed" >&2
  exit 1
}

echo "[5/7] physical checkpoint integrity run"
eval_sharded "$RESTORED" checkpoint
metric_at_least "$ROUND_DIR/physical_block64_checkpoint_t32768_rp120/summary.json" accuracy .91 || {
  echo "ABORT: physical restore failed the .91 checkpoint integrity floor; holdout remains sealed" >&2
  exit 1
}
"$PYTHON" scripts/39_collect_weekly_checkpoint1.py --allow-missing
"$PYTHON" -c 'import json,sys; e=json.load(open(sys.argv[1])); p=e["physical_selected"].get("paired_vs_expanded_checkpoint");
if not p: raise SystemExit("ABORT: selected expanded raw generations are missing; cannot unseal holdout")
net=p["selected_only_correct"]-p["candidate_only_correct"]
print(f"physical-vs-expanded paired net loss: {net} ({p})")
raise SystemExit(0 if net <= 6 else "ABORT: physical restore loses more than six paired answers; holdout remains sealed")' \
  experiments/weekly/week01/evidence.json

echo "[6/7] one-time sealed holdout for the precommitted winner"
eval_sharded "$RESTORED" holdout

echo "[7/7] immutable evidence manifest"
"$PYTHON" scripts/39_collect_weekly_checkpoint1.py
touch "$STATE_DIR/complete"
echo "WEEK 1 TRACK 1_40 FINALIZATION COMPLETE"
