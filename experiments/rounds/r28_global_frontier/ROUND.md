# Round 28 — global frontier campaign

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
