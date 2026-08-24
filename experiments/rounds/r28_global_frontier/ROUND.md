# Round 28 — global frontier campaign

Status: **COMPLETE — 92/92 stages in 7h57m; no frontier moved**

## Final result

Round 28 rejects the tested full-grid QAD premise. All eight artifacts fit the
historical Bucket-B ceiling, restore exactly, and pass the n=30 coherence gate,
but the deployed integer maps do not learn. The four matrix-wise arms change
`0`, `1,587`, `3`, and `1` of 3,271,557,120 codes respectively. All four
sequence-global arms select step zero: **zero deployed codes change and
held-out grouped JSD is unchanged to the reported precision**. Their different
generation scores therefore measure execution variance around the R13 model,
not effects of training.

The repeated n=560 comparison correctly reverses the small-gate selection:

| physical model | run A | run B | pooled mean | parse mean | truncation mean |
|---|---:|---:|---:|---:|---:|
| R13 control | .8821 | .8607 | **.8714** | **.9563** | **.0500** |
| global Fourier | .8571 | .8625 | .8598 | .9563 | .0634 |
| global confidence-Fourier | .8643 | .8732 | .8688 | .9509 | .0571 |

Across 1,120 repeated rows R13 records 976 correct answers, confidence-Fourier
973, and uniform Fourier 963. Confidence-Fourier is the frozen winner *among
QAD candidates*, but it is not a project frontier: it loses three pooled
answers to the unchanged R13 control and is worse on parse and truncation. Its
65k diagnostic scores `.483` on 60 hard problems with `.150` truncation. Since
the artifact has zero physical code motion and Round 28 has no same-invocation
R13 65k control, the two-answer increase over Round 27's `.450` cannot be
attributed to QAD.

The funnel exposes the winner's-curse mechanism directly. R13 itself moves
`.900→.850` at n=100 and `.882→.861` at n=560. Confidence-Fourier moves
`.850→.930` at n=100 despite an unchanged physical grid. Its `.890` n=100 mean
then falls to `.8688` at n=560. Small generation gates are useful coherence
filters, not estimators of one- or two-point B improvements.

## Physical training evidence

| arm | charged bytes | margin | code motion | selected proxy change | verdict |
|---|---:|---:|---:|---:|---|
| scale | 1,626,441,257 | 55,958,743 | 0 | weighted MSE -1.75% | scale-only proxy gain; no promotion |
| STE | 1,626,425,944 | 55,974,056 | 1,587 (`.0000485%`) | weighted MSE -0.071% | effectively unchanged |
| Fourier | 1,626,428,142 | 55,971,858 | 3 | weighted MSE -0.0016% | unchanged |
| Fourier + scale | 1,626,447,412 | 55,952,588 | 1 | weighted MSE -1.75% | scale-only effect |
| global STE | 1,626,429,579 | 55,970,421 | 0 | JSD `.026595→.026595` | step-zero endpoint |
| global confidence-STE | 1,626,434,283 | 55,965,717 | 0 | JSD `.020516→.020516` | step-zero endpoint |
| global Fourier | 1,626,433,541 | 55,966,459 | 0 | JSD `.031206→.031206` | step-zero endpoint |
| global confidence-Fourier | 1,626,436,371 | 55,963,629 | 0 | JSD `.022243→.022243` | step-zero endpoint |

This is a parameterization/optimization failure under the frozen test, not a
packing failure. Exact-grid registration, gradient execution, repacking,
lossless coding, restore, and vLLM generation all complete. Reopening the
branch requires a mechanism that demonstrably crosses code thresholds and
improves a held-out behavioral objective; more seeds, estimators, or small-gate
selection on the same step-zero grid are closed.

## Breadth-screen decisions

Four representative real-Qwen screens earn one physical promotion each:

| premise | activation NMSE | relative MSE change | decision |
|---|---:|---:|---|
| ASTC 6×6 fixed blocks | .03130 | **+57.35%** | build an exact whole-model codec |
| coupled structured pruning | .03085 | **+45.51%** | build a coherent BF16 subnet before KD/W4 |
| SLiM 2:4 plus correction | .05586 | **+12.98%** | charge sparse layout and correction physically |
| independent tile entropy | .06381 | +0.00% | storage-only promotion; never an accuracy claim |

Function-preserving signs (`.06381`, no improvement), LiftQuant-style binary
lifting (`.09027`, MSE 83.23% worse), Schur/prefix residual (`.22727`, MSE
199.36% worse), and the tested super-weight rule (`.06193`, only 1.78% better)
fail their frozen representative gates. These results close the project-native
bounded formulations, not every canonical implementation sharing a paper name.

## Decisions

1. Retain R13 as the Bucket-B research control; retain no Round-28 QAD artifact.
2. Close fixed-grid all-body STE/Fourier/sign-step training at this
   parameterization. Zero code motion is a negative result even when a noisy
   generation run ranks first.
3. Require repeated matched controls for every B promotion. Record candidate
   count and completed generations separately from weighted progress.
4. Promote ASTC, structured pruning, SLiM and tile entropy into genuinely
   physical experiments. Round 28's breadth screens are not model results.
5. After this checkpoint, delete the eight reproducible QAD artifacts and
   restores; keep compact reports, selections, and generations.

The durable machine-readable evidence is `archived-summary.json`; the research
freeze is `docs/checkpoints/CHECKPOINT-10.md`.

## Original design

Round 28 is the first compression campaign after the Round-27 measurement
reset. It is intentionally a multi-day, mostly-breadth round with one deep
premise: optimize the physical Bucket-B grid rather than another adapter or
static post-training proxy. The round is checkpointed after evidence arrives.

## Frozen questions

Eight bounded real-Qwen screens close or promote the strongest remaining
representation premises: causal super-weights, binary dimensional lifting,
quantized-prefix residual optimization, ASTC-style 6x6 blocks,
function-preserving signs, SLiM 2:4 plus low-rank correction, coupled
structured pruning, and independently decodable tile entropy. These are
diagnostics. No screen is called a submission artifact.

The depth experiment begins from the exact R13 `m3l4a8e8` artifact. Every one
of its 168 GPTQ matrices is assigned to exactly one GPU shard. For one matrix at
a time, a floating code field is optimized against train-only activation and
completion-Fisher fields, while the forward value is always the exact
rounded/clamped code, fixed zero point, and physical scale. Four arms isolate:

1. scale-only recovery with fixed codes;
2. fixed-scale full code fields with STE;
3. fixed-scale full code fields with a one-harmonic Fourier surrogate; and
4. joint code-plus-scale Fourier training.

Those four matrix-wise arms are controls and scalable warm-start evidence. Four
additional arms in a 2×2 design are genuinely sequence-global: every physical code is
exposed to grouped teacher-distribution JSD through the whole restored model,
crossing STE/Fourier estimators with uniform/teacher-confidence weighting.
They use sign-normalized, state-free code
updates because Adam moments for all 3.5B body codes exceed one Ada card and
ordinary BF16 SGD steps vanish below a code quantum.

Unlike Round 25, there is no low-rank proposal. Every deployed code can move,
and all shadow fields, gradients, and optimizer moments are discarded. The
physical artifact is repacked and zlib-charged before any generation.

## Compute and promotion

All GPU IDs passed to the runner are used. During matrix-wise QAD, each GPU runs one shard
from every arm concurrently; this is deliberate multi-lane occupancy on the
48 GB Ada cards. Each completed matrix has an atomic resume checkpoint. The
global arms run one full model per GPU in bounded waves (four arms occupy four
cards in one wave). During
generation, examples are sharded across all GPUs and vLLM defaults to 0.90
memory utilization. That reservation is for useful model/KV-cache work, not
synthetic allocation.

Each size-valid artifact runs n=30. Coherent arms run two independent n=100
replicates. At most two reach two n=560 replicates, alongside two same-run R13
controls. The winner receives a separate 65k termination diagnostic. Selection
settings remain the frozen 32k, temperature-zero, repetition-penalty-1.20
protocol; a higher cap is never mixed into the selection score.

## Primary-source lineage

The mathematical design is informed by Nota Qwen3.5 fixed-grid QAD, NVIDIA
QAD, StableQAT, LiftQuant, SLiM, ASTC, SchurQuant, CKA-QAD, ReQAT, and hybrid
model pruning. No foreign package is installed into the verified `eai`
environment. StableQAT's Fourier surrogate is independently expressed from
the paper/repository formula; upstream source is not vendored.

## Falsifiers

- An arm outside 1,682,400,000 bytes is rejected before restore.
- Zero or negligible code motion is a negative result, not recovery.
- Local weighted-MSE improvement cannot promote past n=30 by itself.
- A single favorable B generation run is insufficient after R27; n=100 and
  n=560 decisions use repeated same-invocation measurements.
- Breadth screens need a real physical writer in a later round before they can
  make a model-level claim.
