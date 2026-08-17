# Technique retrospective after Round 17

This is the mechanism-level view of rounds 1–17. It complements the chronological
round records: a method is counted as working only when generation accuracy or a
required physical constraint improved, not when weight error or perplexity moved.

## What worked

| mechanism | strongest evidence | decision |
|---|---|---|
| repetition penalty 1.20 | BF16 .620 → .940 in the original sweep | fixed evaluation baseline; do not increase blindly |
| calibrated GPTQ | exact `m3l3a8e8` RTN .000 → GPTQ .860 | foundation of Bucket B |
| short2500 completion adaptation | C .905 → .916; physical B .787 → .834 | keep as the learned source prior |
| token-string embedding prediction | matched B .814 → .834 for 701,760 bytes | keep in physical B |
| exact lossless code storage | 164.46 MB funded the R13 W3/W4/W8 artifact | codec is an enabling storage layer |
| activation-aware byte allocation | R13 per-tensor C .923 vs weight-MSE .914 | task-aware distortion beats weight error |
| moderate block-local allocation | R14/R15 .929/.930/.927 expanded; R16 **.932 physical** | adopted physical C mechanism |
| strict generation funnel | repeatedly rejected attractive low-MSE A objects | retain n=12 → 30 → 100 → 560 |

The common feature is that each winner changes a measured failure mode: GPTQ
preserves low-bit reasoning, short2500 reduces token inflation, predictive rows
repair omitted-token inputs, and activation allocation spends bytes where real
calibration activations make errors consequential.

## What worked only as infrastructure or diagnosis

| mechanism | result | interpretation |
|---|---|---|
| vocabulary restriction | output masking showed no detectable loss down to 30k | essential capacity enabler, but physical omission needs reconstruction |
| more retained input rows | 30k→36k moved .786→.787; R14 60k/160k remained below .879 | coverage is no longer the limiting variable |
| GSQ four-level learning | parse .583/trunc .667 versus much weaker cold 2-bit controls | local learning improves coherence, but not correctness or size |
| entropy headroom | makes higher-precision physical artifacts fit | saved bytes help only if spent on a useful component |
| finer block allocation | row16 .925 and row4 .921 | confirms locality, but exposes sensitivity-estimation noise |
| position-weighted recovery loss | R15 early/tail/boundary arms trade parse, truncation, and `acc|finished` | useful diagnosis, but no accuracy gain |
| completion-gradient Fisher | R17 Fisher-3359 .925 versus activation-3359 .909 | gradients mitigate a bad larger-budget allocation, but do not beat the .932 frontier |

## What failed under the tested premise

| family | rounds | evidence | status |
|---|---:|---|---|
| RTN at 3 bits | 2–8 | exact B recipe scored .000 | closed; use calibrated quantization |
| hard MLP sharing | 7–8 | factor 2 and 4 BF16 controls scored .000 | closed |
| shared anchors + low-rank deltas | 10 | all factor/rank probes scored 0/30 | closed without progressive global training |
| uniform/cold sub-2-bit scalar quantization | 11 | all ternary/binary rows 0/12 | closed |
| sparse residual and vector-codebook PTQ | 11 | all A rows 0/12, including mostly finished VQ | closed as training-free methods |
| ordinary post-projection MLP LoRA | 12 | every A recovery row 0/12 and zero parse | closed; it did not train the global discrete model |
| Hadamard, gauge and Paro controls | 12 | none beat their matched C/B controls; A remained zero | closed in tested form |
| sigma-delta and structured low-rank residual | 13 | all A rows 0/12 and zero parse | closed |
| more B vocabulary/attention precision | 14 | best R14 .868 versus R13 .879; three rows size-rejected | capacity-only B search closed |
| local GSQ binary/ternary | 14 | both in-band rows 0/12, zero parse, full truncation | close local layer-MSE objective for A |
| raw sensitivity consensus / boundary blending | 15 | consensus block64 .920; block32/128 .918; boundary blend .912 | close equal-mean consensus and first/last activation proxy as tested |
| short hard-target B adaptation | 15–16 | .879 before GPTQ, .841 after; paired p=.011 | reject merge-then-re-GPTQ; use QAT or a charged correction stream |
| power-of-two scale normalization | 16 | .923 versus raw physical .932; identical max scale error | reject tested same-byte block-floating codec |
| fresh global C headroom allocation | 17 | activation-3359 .909; paired p=.035 versus .932 | closed; freeze the base before spending residual bytes |
| diagonal Fisher as global allocator | 17 | .912 at 3.350 GB, .925 at 3.359 GB | closed as replacement objective; possible secondary upgrade rank only |

“Closed” is premise-specific. For example, global distillation with bit
annealing is not the same experiment as local GSQ, and progressive
permutation-aligned sharing is not the same experiment as mean-merging layers.

## Current frontiers

| bucket | candidate | physical/charged size | accuracy | remaining gap |
|---|---|---:|---:|---|
| A | none | ≤0.840 GB required | .000 best | representation must be learned end-to-end |
| B | R13 W3/W4/W8 + short2500 + predictor + zlib | 1.626481790 GB | **.879** | 6.1 points to BF16; more bytes did not help |
| C (physical) | R16 raw seed-1501 block-64 artifact | 3.350409198 GB on disk | **.932** | 0.008 below BF16; global headroom spending failed |

The independent R15 sensitivity seeds bracket the R14 result (.930 and .927),
and Round 16 converts the seed-1501 allocation into a `.932` physical artifact.
Physical packing is therefore not the generic cause of the Week-1 `.914`
score. Power-of-two normalization scores .923 with the same tensor bytes and
identical maximum scale error. The creative transplant was falsifiable and is
now closed rather than retained because it sounded novel.

Round 17 then shows that nominal precision is not monotonic under a fresh
global allocation. Spending almost all remaining C bytes with the same
activation objective drops `.932→.909` (paired p=.035), because the knapsack
can exchange old bit assignments rather than simply add precision. Full
completion Fisher improves that larger-budget failure to `.925` and cuts
truncation to `.041`, but lowers conditional correctness and does not beat the
baseline. Any later use of those bytes must be successive refinement: freeze
the exact Round-16 codes/widths and add only upgrades or a charged residual.

## Next A hypothesis, if that band is revisited

The next major experiment should share one new principle across the bands:
**train the quantized behavior against the teacher's reasoning distribution**,
instead of minimizing a local weight or layer-output error.

For A, start from the learned four-level GSQ control because it is the first
sub-2-bit family to regain visible coherence. Run global sequence/token
distillation on the verified math traces. Do not construct an in-band model
until that out-of-band control answers at least one n=12 problem correctly. If
it does, anneal the least-sensitive blocks to binary under the same objective.
Linear interpolation of the measured representations permits about **56% of the
binary body to remain four-level** under 840 MB, subject to exact accounting.
This is materially different from both cold mixed precision and local GSQ.

Round 15 completed that lower-risk precursor. C's independent block-64 seeds
score .930/.927, confirming robustness, while equal-mean consensus (.920),
block32/128 (.918), and boundary blending (.912) lose. B's four hard-target
adaptation profiles score .832–.841 and are rejected. Tail weighting has the
best `acc|finished` (.955) but the worst truncation (.120); boundary weighting
has the best truncation (.093) but weakest `acc|finished` (.921). This shows a
real behavioral trade, not a frontier gain.

Round 16 isolates why B regressed. Seed1505 improves the unchanged rebuild
from .857 to .870, so calibration seed is not the culprit. Adaptation ties the
.879 frontier before GPTQ and falls to .841 after seed-0 GPTQ; paired p=.011.
Reprojection onto the old three/four-bit grid erases useful small updates.
Soft-logit QAT or a physically charged correction stream is now justified;
another hard-label merge-then-GPTQ arm is not.

The promotion order is deliberate:

1. freeze the `.932` physical C artifact; if its headroom is revisited, use an
   upgrade-only successive-refinement stream rather than global reallocation;
2. stop activation/Fisher mixture sweeps and build a physical quantization-aware
   correction/distillation path;
3. implement fake-quantized KL/generalized-JSD teacher distillation on the
   canonical B artifact with an unchanged-base control;
4. recover out-of-band 2-bit A correctness only after that objective is proven;
5. then anneal to an exact mixed 1/2-bit A representation;
6. if global 2-bit A still scores zero, move to architecture-changing learned
   codebooks or progressively trained, permutation-aligned recurrence.

A later TA clarification superseded the one-band interpretation: Week 1
submitted B/20% and C/40% to both tracks. That changes submission coverage
without changing the technical diagnosis: harden C, improve the physical B
frontier through global quantization-aware training, and pause A until a
nonzero precursor makes its extreme compression strategically credible.
