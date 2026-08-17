# Round 17 — gradient-aware physical allocation and capacity reinvestment

**Status:** complete — all four candidates reached n=560 in 3h38m

**Command:** `./scripts/run_round17.sh 2,3 data/traces.jsonl`

**Scale:** one completion-loss Fisher capture and four physical Bucket-C
candidates. Every surviving candidate follows n=30 → n=100 → n=560.

## Final result

Round 17 does **not** move the physical C frontier. Round 16 raw block64 remains
best at `.932`; all four new physical artifacts score `.909–.925` and were
correctly deleted by the retention policy.

The strongest new row is full Fisher at the larger budget: `.925`, with the
best parse (`.961`) and truncation (`.041`) in the round. Against Round 16 it
loses 17 paired examples and wins 13 (exact McNemar p=.585), so it is
statistically compatible with the baseline but supplies no evidence of an
improvement. Its lower `acc|finished` (`.965` versus `.981`) exactly offsets
the termination improvement: completion gradients moved the failure mode but
did not increase total correctness.

Blindly spending the extra bytes is actively unsafe. Re-running the proven
activation objective at 3.359 GB falls from `.932` to `.909`; Round 16 wins 23
paired examples and the new row only 10 (p=.035). A larger global knapsack can
swap bit assignments rather than merely upgrade the old representation, and
the imperfect activation proxy prefers a lower-generation-accuracy solution.
“More precision” is not monotonic when the whole allocation is reoptimized.

Fisher changes that interaction in a useful but non-frontier way. At the same
3.359 GB budget it scores `.925` versus activation's `.909`; at 3.350 GB it
scores only `.912`. These are descriptive comparisons because the evidence
block does not contain direct candidate-to-candidate paired flips. They show
that output gradients make better use of added capacity than the activation
proxy, not that Fisher beats the existing model. Square-root tempering reaches
`.921`, below raw Fisher, so the tested shrinkage is not preferred.

| candidate | disk bytes | accuracy | parse | truncation | acc\|finished | paired p vs R16 |
|---|---:|---:|---:|---:|---:|---:|
| `c_act_b3359` | 3,359,383,872 | .909 | .952 | .052 | .957 | **.035** |
| `c_fisher_b3350` | 3,350,467,711 | .912 | .945 | .059 | .970 | .108 |
| `c_fisher_b3359` | 3,359,471,759 | **.925** | **.961** | **.041** | .965 | .585 |
| `c_fisher_sqrt_b3359` | 3,359,416,740 | .921 | .950 | .052 | **.970** | .392 |

The capture is technically healthy: 32 train traces, 32,377 positions, 29,362
supervised tokens, all 248 text Linears, and all 200 adaptive tensors with both
input and output statistics. Every artifact is below the physical ceiling; the
tightest disk margin is 528,241 bytes. There are no critical diagnostics. The
collector printed 22/23 because it runs before marking its own stage complete;
the final persisted state is 23/23.

## Decisions

1. Keep Round 16 raw physical C at `.932`; retain no Round-17 artifact.
2. Close fresh global allocation as a way to spend C's final bytes. The old
   selection must be frozen before any enhancement is added.
3. Close 32-trace diagonal completion-Fisher as a replacement objective for
   global bit allocation. More traces or a full matrix are not justified by
   this result alone.
4. Keep Fisher available only as a **secondary ranking signal** for monotonic,
   upgrade-only corrections: start from the exact Round-16 bits and add bytes
   without downgrading or swapping any existing block.
5. The next major gain should come from a new representation/training premise,
   not another activation/Fisher mixture or another 3.35–3.359 GB knapsack.

## Why this is the next global step

Round 16 establishes two facts that change the search. First, the raw physical
block-64 artifact scores `.932`, so physical packing itself is healthy. Second,
the actual file is 3,350,409,198 bytes, leaving 9,590,802 bytes below the exact
3.36 GB target. The next round should spend that real headroom rather than keep
optimizing a 3.35 GB proxy.

Rounds 13–16 rank quantization error using only Linear input activations. That
answers which input directions are common, but not which output rows change the
completion loss. Round 15's first/last-position activation proxy failed; a
backpropagated completion-loss gradient is a materially different signal. It
includes the entire causal path from reasoning tokens to later answer tokens
instead of assigning importance from position alone.

This round crosses the two open variables:

| candidate | importance | tensor budget | causal question |
|---|---|---:|---|
| `c_act_b3359` | proven seed-1501 input activation | 3,359,000,000 | does simply spending physical headroom help? |
| `c_fisher_b3350` | input moment × output-gradient moment | 3,350,000,000 | does Fisher beat activation at matched capacity? |
| `c_fisher_b3359` | full Fisher | 3,359,000,000 | do the new signal and extra capacity interact? |
| `c_fisher_sqrt_b3359` | square-root-tempered output gradient | 3,359,000,000 | is raw Fisher too concentrated/noisy? |

The Round-16 raw physical artifact is the paired baseline and is not rerun.
The activation-at-3.35 cell already exists as that baseline, so the matrix adds
only three genuinely missing cells plus one robustness arm.

## Fisher statistic

On 32 shuffled, verified MATH-train traces (seed 1701, at most 1,024 tokens),
`scripts/51_capture_fisher_sensitivity.py` teacher-forces the known completion
and minimizes completion-only cross entropy. For each text Linear it stores:

```
input importance  = E[x_j²]
output importance = E[(d completion_loss / d y_i)²]
block distortion  = Σ_i,j output_i × input_j × (W_ij - Q(W)_ij)²
```

The cache stores only diagonal moments and audit metadata, not token
activations or evaluation data. Full Fisher clamps normalized output leverage
at 100×. The tempered arm takes its square root and renormalizes; it preserves
ordering while reducing variance. Both use the same physical code choices,
row block 64, group size 128, and raw FP16 scales.

## Physical and statistical gates

1. Every allocation report must account for selectors, codes, scales, and all
   protected tensors below its tensor budget.
2. Every packed artifact must be below 3,360,000,000 bytes both as tensor
   payload and on disk.
3. Fisher captures must cover at least 100 text Linears and every report states
   both input- and output-sensitivity hit counts.
4. Promotion is n=30 accuracy ≥.80, n=100 ≥.90, then n=560.
5. Selection uses physical n=560 accuracy and paired flips against Round 16;
   allocation distortion alone cannot promote a candidate.
6. A small unpaired improvement over `.932` is reported as provisional unless
   paired evidence supports it. The BF16 `.940` remains the accuracy ceiling.

## Interpretation matrix

- activation-3359 wins: the proven allocator was capacity-limited; continue
  physical byte reinvestment before changing objectives;
- Fisher-3350 beats the `.932` baseline: output gradients improve allocation
  even without extra bytes;
- only Fisher-3359 wins: gradient importance and spare capacity interact;
- tempered beats raw Fisher: the diagonal gradient estimate is useful but
  needs robust shrinkage/more traces;
- all rows tie or lose: physical C is within the evaluation noise of BF16;
  stop local allocation and move to quantization-aware correction/distillation.

## Progress, runtime, and storage

The runner has 23 weighted stages and persists them in
`.work/r17/progress.json`. Milestone updates remain immediate, but long-command
heartbeats now default to **once every 10 minutes**, not once per minute. Change
it only if desired:

```bash
ROUND17_HEARTBEAT_SECONDS=900 ./scripts/run_round17.sh 2,3 data/traces.jsonl
```

Show status at any time from another terminal:

```bash
python scripts/49_round_progress.py show --state .work/r17/progress.json
```

Expected wall time is roughly 8–16 hours on two RTX 6000 Ada GPUs, calibrated
from Round 16's measured 6h36m rather than its pessimistic old manifest. The
Fisher backward pass and four full evaluations add uncertainty. Evaluations
use every listed GPU; capture, allocation, packing, and restoration use the
first GPU or CPU.

Minimum/recommended free disk is 35/55 GB. Only one restored model is live at a
time. Allocation reports and the Fisher cache remain; restored checkpoints are
deleted after evaluation. At completion, only a new artifact that meets or
beats `.932` is retained, and only the best such artifact survives.

## What to paste

```bash
python scripts/52_collect_round17.py
python scripts/49_round_progress.py show --state .work/r17/progress.json
```

Paste the full evidence and diagnostics block. Extra logs are needed only if a
stage aborts.
