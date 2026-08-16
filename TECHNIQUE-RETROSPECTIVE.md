# Technique retrospective after Round 15

This is the mechanism-level view of rounds 1–15. It complements the chronological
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
| moderate block-local allocation | R14 row-64 C .929; independent R15 row-64 seeds **.930/.927** | reproducible expanded-model mechanism; exact physical equivalence still open |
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
| short hard-target B adaptation | 15 | all four arms .832–.841 versus physical .879 | reject candidates; causal mechanism remains confounded with GPTQ calibration seed |

“Closed” is premise-specific. For example, global distillation with bit
annealing is not the same experiment as local GSQ, and progressive
permutation-aligned sharing is not the same experiment as mean-merging layers.

## Current frontiers

| bucket | candidate | physical/charged size | accuracy | remaining gap |
|---|---|---:|---:|---|
| A | none | ≤0.840 GB required | .000 best | representation must be learned end-to-end |
| B | R13 W3/W4/W8 + short2500 + predictor + zlib | 1.626481790 GB | **.879** | 6.1 points to BF16; more bytes did not help |
| C (expanded) | R15 short2500 block-64, sensitivity seed 1501 | 3.349982464 GB charged | **.930** | one problem above R14; replicate seed scored .927 |
| C (physical) | Week-1 R14 block-64 artifact | 3.350387629 GB on disk | **.914** | exact-code export/evaluation gap must be resolved |

The independent R15 sensitivity seeds bracket the R14 result (.930 and .927),
so the moderate block-64 allocation mechanism is reproducible. The one-problem
lead of seed 1501 is not evidence that this seed is intrinsically better. More
importantly, the currently tested physical artifact scored .914, not .929/.930.
The next C experiment must capture and restore the exact selected codes/scales
and evaluate that physical object before treating .930 as a submission gain.

The physical audit sharpened the mechanism: the expanded grid applies FP32
group scales and saves BF16 weights, whereas the artifact reconstructs from
stored FP16 scales. Its measured max mismatch was .0185546875. Round 16 tests
ordinary physical FP16 scales against same-byte power-of-two-normalized FP16
scales. This is a block-floating source-coding experiment, not another local
bit-allocation sweep, and both candidates are evaluated only after restoration
from the physical artifact.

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

Round 15 did not isolate why B regressed. Every arm was re-GPTQ calibrated with
seed 1505, while the .879 Round-13 frontier used the default seed, and no
zero-update seed-1505 control was run. The next B work therefore starts with a
small causal matrix: reproduce the base at seed 0, re-GPTQ it unchanged at seed
1505, and adapt with seed 0. It must also evaluate the merged BF16 adapter before
re-GPTQ and record code-change fractions/layerwise divergence. Only then is
soft-logit QAT justified.

The promotion order is deliberate:

1. physicalize the exact seed-1501 C codes/scales and require restore equality;
2. isolate B calibration-seed variance from the adaptation effect;
3. if hard-target adaptation is truly negative, implement fake-quantized
   KL/generalized-JSD teacher distillation with an unchanged-base control;
4. recover out-of-band 2-bit A correctness only after that objective is proven;
5. then anneal to an exact mixed 1/2-bit A representation;
6. if global 2-bit A still scores zero, move to architecture-changing learned
   codebooks or progressively trained, permutation-aligned recurrence.

A later TA clarification superseded the one-band interpretation: Week 1
submitted B/20% and C/40% to both tracks. That changes submission coverage
without changing the technical diagnosis: harden C, improve the physical B
frontier through global quantization-aware training, and pause A until a
nonzero precursor makes its extreme compression strategically credible.
