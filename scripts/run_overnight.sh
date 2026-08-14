#!/usr/bin/env bash
# Overnight sweep for buckets A and B. ~11 h on one GPU, resumable, ordered so
# that a partial night still answers the most important question.
#
#   bash scripts/run_overnight.sh 0            # GPU 0
#   bash scripts/run_overnight.sh 0 1          # split phases across two GPUs
#   bash scripts/run_overnight.sh              # the GPUs CUDA_VISIBLE_DEVICES already gives us
#
# Survives a dead terminal:
#   nohup bash scripts/run_overnight.sh > /dev/null 2>&1 &
#
# Every phase is skipped if its runs already have a summary.json, so re-running
# after a crash picks up where it stopped. Console shows results only; the full
# subprocess output goes to experiments/rounds/<round>/logs/, and the console
# transcript is teed to experiments/rounds/overnight_<timestamp>.log.
#
# WHY THESE PHASES
#
# `plan_configs.py --bucket B --min-attn 8` says every recipe that fits in
# bucket B sits at mlp@2-3 and lin@2-3. mlp@2 is our one total failure
# (gibberish, 0% parse). So bucket B reduces to a single question: does 3-bit
# MLP work when it is not confounded with a damaged attention stack and is
# decoded at the right penalty? Every mlp@3 row we own was measured with
# full_attn@4 and rp=1.10 -- both since shown to be wrong. Phase 1 settles it,
# and phases 2-4 are only worth their GPU time depending on the answer.
#
# Bucket A cannot be reached with bits at all (`--bucket A --min-attn 8` is
# empty without sharing), so phase 5 measures the raw cost of the structural
# lever instead.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

# GPU ids here are PHYSICAL ids. Each phase runs with CUDA_VISIBLE_DEVICES set to
# one of them, which REPLACES whatever the calling shell had -- the masking does
# not nest, because CUDA re-reads the variable against the full device list in
# every new process. On a shared box that is how you take a labmate's GPU by
# accident, so an inherited value is honoured rather than silently overridden.
INHERITED="${CUDA_VISIBLE_DEVICES:-}"
GPUS=("$@")

if [ ${#GPUS[@]} -eq 0 ]; then
    if [ -n "$INHERITED" ]; then
        IFS=',' read -ra GPUS <<< "$INHERITED"
        echo "[overnight] no GPU argument; using inherited CUDA_VISIBLE_DEVICES=$INHERITED"
    else
        GPUS=(0)
    fi
elif [ -n "$INHERITED" ]; then
    for g in "${GPUS[@]}"; do
        case ",$INHERITED," in
            *",$g,"*) ;;
            *)
                echo "REFUSING: asked for physical GPU $g, but this shell has"
                echo "  CUDA_VISIBLE_DEVICES=$INHERITED"
                echo ""
                echo "Setting CUDA_VISIBLE_DEVICES=$g would replace that, not narrow it,"
                echo "so this would run on physical GPU $g -- which you may not own."
                echo ""
                echo "  to use the GPUs you already have:  bash $0"
                echo "  to really use GPU $g:              CUDA_VISIBLE_DEVICES= bash $0 $g"
                exit 2
                ;;
        esac
    done
fi

PRIMARY="${GPUS[0]}"
SECONDARY="${GPUS[1]:-}"

# Tee the console to disk. A tmux server that dies takes its scrollback with it,
# and an 11-hour run is not something to watch live -- so the transcript has to
# survive the terminal that started it.
mkdir -p experiments/rounds
CONSOLE_LOG="experiments/rounds/overnight_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$CONSOLE_LOG") 2>&1
echo "[overnight] console transcript -> $CONSOLE_LOG"

echo "[overnight] physical GPUs: ${GPUS[*]}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total \
    --format=csv,noheader -i "$(IFS=,; echo "${GPUS[*]}")" 2>/dev/null || true

# Orphaned vLLM engines hold VRAM until killed. A bare Ctrl-C leaves them
# because POSIX gives background commands in non-interactive shells SIGINT=ignore.
cleanup() {
    echo ""
    echo "[overnight] interrupted — terminating children"
    pkill -P $$ 2>/dev/null
    sleep 2
    pkill -9 -P $$ 2>/dev/null
    exit 130
}
trap cleanup INT TERM

phase() {
    local label="$1"; shift
    local gpu="$1"; shift
    echo ""
    echo "###############################################################"
    echo "# $label   (GPU $gpu, started $(date +%H:%M))"
    echo "###############################################################"
    CUDA_VISIBLE_DEVICES="$gpu" python scripts/06_quant_sweep.py \
        --quant-device cuda:0 "$@"
    local status=$?
    if [ $status -ne 0 ]; then
        echo "[overnight] $label exited $status — continuing to the next phase"
    fi
}

START=$(date +%s)
echo "[overnight] starting $(date)  GPUs: ${GPUS[*]}"

# ---------------------------------------------------------------------------
# PHASE 1 (~2.5 h) — the linchpin. Is 3-bit MLP salvageable?
# m3l6a8e8 isolates mlp@3 with a healthy attention stack and embedding.
# m3l3a8e8 is the bucket-B recipe itself at full vocabulary (2.23 GB; 1.67 GB
# once trimmed), so its accuracy is bucket B's accuracy modulo the embedding.
# ---------------------------------------------------------------------------
phase "P1  3-bit MLP probe @ rp=1.20" "$PRIMARY" \
    --preset mlp3_probe --repetition-penalty 1.20

# ---------------------------------------------------------------------------
# PHASE 2 (~3 h) — the penalty frontier at high damage.
# Our only bucket-B entry scores 0.000 and was measured at rp=1.10. The penalty
# law says the optimum RISES with compression (bf16 1.10 -> quantized 1.20) and
# we have never tested past 1.20 on a badly damaged model. Zero bytes.
# ---------------------------------------------------------------------------
for RP in 1.30 1.40 1.50; do
    phase "P2  all3 @ rp=$RP" "${SECONDARY:-$PRIMARY}" \
        --preset bucketB_decoding --repetition-penalty "$RP" \
        --round r07_bucketB_decoding
done

# Also re-measure mlp@3 at a higher penalty, since it is more damaged than
# anything the 1.20 optimum was fitted on.
phase "P2b m3l6a8e8 @ rp=1.35" "$PRIMARY" \
    --configs m3l6a8e8 --repetition-penalty 1.35 --round r07_mlp3_probe

# ---------------------------------------------------------------------------
# PHASE 3 (~2 h) — what a trimmed vocabulary actually costs.
# 285 MB is 34% of bucket A and is what lets bucket B keep full_attn at 8 bits
# instead of 3. This measures the accuracy cost with no tokenizer surgery.
# Skips itself cleanly if this vLLM build lacks allowed_token_ids.
# ---------------------------------------------------------------------------
for V in 32768 65536; do
    phase "P3  m5l6a8e4 with vocab restricted to $V" "${SECONDARY:-$PRIMARY}" \
        --configs m5l6a8e4 --repetition-penalty 1.20 --vocab-size "$V" \
        --round r07_vocab_probe
done

# ---------------------------------------------------------------------------
# PHASE 4 (~1.5 h) — group size at 3 bits.
# g=64 was rejected at 4-6 bits, where scale overhead is relatively expensive
# and the error is already small. At 3 bits both of those flip. Round 5 is the
# standing warning against transferring a result across operating points.
# ---------------------------------------------------------------------------
phase "P4  m3l3a8e8 @ g=64" "$PRIMARY" \
    --preset groupsize3 --repetition-penalty 1.20 --group-size 64

# ---------------------------------------------------------------------------
# PHASE 5 (~2 h) — MLP sharing, the bucket-A lever.
# No recovery training, so this is the RAW damage: the number the LoRA and
# distillation budget has to be sized against. Expect it to look bad; a 2x that
# is merely poor and a 4x that is catastrophic tells us something quite
# different from both being catastrophic.
# ---------------------------------------------------------------------------
for SHARE in 2 4; do
    phase "P5  m4l6a8e4 with ${SHARE}x MLP sharing" "${SECONDARY:-$PRIMARY}" \
        --preset sharing_probe --repetition-penalty 1.20 --share-mlp "$SHARE" \
        --round r07_sharing_probe
done

# ---------------------------------------------------------------------------
echo ""
echo "###############################################################"
echo "# DONE  ($(( ($(date +%s) - START) / 3600 )) h $(( (($(date +%s) - START) % 3600) / 60 )) min)"
echo "###############################################################"
python scripts/results.py | tail -20
echo ""
echo "Round summaries:"
for f in experiments/rounds/r07_*/ROUND.md; do
    [ -f "$f" ] && echo "  $f"
done
echo ""
echo "Commit with:"
echo "  python scripts/results.py && git add -A && git commit -m 'Round 7: buckets A and B' && git push"
