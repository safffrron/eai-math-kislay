# Technique retrospective after Round 14

This is the mechanism-level view of rounds 1–14. It complements the chronological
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
| moderate block-local allocation | R14 row-64 C **.929**, versus per-tensor .923 | empirical frontier; paired confirmation pending |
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

“Closed” is premise-specific. For example, global distillation with bit
annealing is not the same experiment as local GSQ, and progressive
permutation-aligned sharing is not the same experiment as mean-merging layers.

## Current frontiers

| bucket | candidate | physical/charged size | accuracy | remaining gap |
|---|---|---:|---:|---|
| A | none | ≤0.840 GB required | .000 best | representation must be learned end-to-end |
| B | R13 W3/W4/W8 + short2500 + predictor + zlib | 1.626481790 GB | **.879** | 6.1 points to BF16; more bytes did not help |
| C | R14 short2500 block-64 activation allocator | 3.349966080 GB | **.929** | 1.1 points / about six problems to BF16 |

C's +.006 over the prior allocator is smaller than an unpaired n=560 confidence
interval. It is the best observed score and a sensible selected candidate, but
we should not call the mechanism statistically settled until paired flips or a
repeat sensitivity seed agrees.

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

Round 15 now implements the lower-risk precursor on the live bands. For B it
starts from the restored physical W3/W4/W8 frontier, adapts verified short
completions with uniform/early/tail/boundary token weighting, and requires the
gain to survive re-GPTQ plus physical packing. For C it uses two independent
96-trace fields, their consensus, block 32/64/128, and a first/last-completion
activation blend. This is hard-target quantized-source adaptation, not yet
soft teacher-distribution QAT.

The promotion order is deliberate:

1. confirm or reject C's block-64 mechanism across sensitivity seeds;
2. test whether PTQ-initialized hard-target adaptation moves physical B;
3. if B does not move, implement soft KL/generalized-JSD teacher distillation;
4. recover out-of-band 2-bit A correctness only after that objective is proven;
5. then anneal to an exact mixed 1/2-bit A representation;
6. if global 2-bit A still scores zero, move to architecture-changing learned
   codebooks or progressively trained, permutation-aligned recurrence.

A later TA clarification superseded the one-band interpretation: Week 1
submitted B/20% and C/40% to both tracks. That changes submission coverage
without changing the technical diagnosis: harden C, improve the physical B
frontier through global quantization-aware training, and pause A until a
nonzero precursor makes its extreme compression strategically credible.
