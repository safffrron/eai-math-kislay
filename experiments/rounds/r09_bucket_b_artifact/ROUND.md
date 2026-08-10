# Round `r09_bucket_b_artifact`

- finished: 2026-08-10
- suite: `gate` n=100, conditional `checkpoint` n=560, controls n=30
- decoding: greedy, repetition penalty 1.20, 32,768-token cap
- hardware: 2 × RTX 6000 Ada for data-parallel evaluation
- status: **complete — Bucket B has a physical, submission-valid candidate**

## Questions and answers

1. **Does the composition physically fit? Yes.** The self-contained artifact is
   1,664,393,290 bytes (1.664393 GB), leaving 18,006,710 bytes below the
   conservative 1.6824 GB ceiling.
2. **Did converting the calibrated checkpoint change its values? Negligibly.**
   GPTQ integer-code capture error is exactly 0; maximum error from packing the
   remaining tensors is 0.001953125.
3. **Is B0 viable after real compression/decompression? Yes.** It scores 0.780
   on the 100-problem gate and 0.786 on the 560-problem checkpoint tier.
4. **Do omitted input rows matter? Probably, but the control is small.** Restoring
   original base rows moves the same first-30 diagnostic from 0.767 to 0.833
   (two problems). Zero and mean fill tie exactly. Base fill is not a valid
   submission because it imports omitted information from outside the artifact.

## Artifact integrity

| quantity | value |
|---|--:|
| file bytes | 1,664,393,290 |
| tensor bytes | 1,664,048,192 |
| Bucket-B margin | 18,006,710 bytes |
| effective bits / original text parameter | 3.16594 |
| captured GPTQ linears | 168 |
| GPTQ capture error | 0.0 |
| maximum repack error | 0.001953125 |
| evaluation-prompt token coverage | 99.2508% |
| prompts with every input token retained | 542 / 660 |

The keep-set was built only from the disjoint MATH-training trace corpus. The
evaluation prompts were used solely to measure coverage after the keep-set was
fixed.

## Results

| experiment | valid submission? | n | accuracy | parse | truncation | acc \| finished | mean tokens |
|---|:---:|--:|--:|--:|--:|--:|--:|
| zero fill, fixed output keep-set | yes | 100 | **0.780** | 0.870 | 0.150 | 0.918 | 13,539 |
| zero fill, no explicit vLLM keep-set | yes | 30 | 0.767 | 0.800 | 0.233 | 1.000 | 15,364 |
| mean fill, fixed keep-set | yes | 30 | 0.767 | 0.800 | 0.233 | 1.000 | 15,594 |
| original base fill, fixed keep-set | **no** | 30 | **0.833** | 0.833 | 0.167 | 1.000 | 14,164 |
| zero fill, fixed keep-set, checkpoint tier | yes | 560 | **0.786** | 0.873 | 0.198 | 0.971 | 12,918 |

The 560-problem result is the number to plan around. Its
`(1 - truncation) × accuracy_when_finished = 0.779`, very close to the measured
0.786: after calibrated 3-bit compression, Bucket B has returned to the
project's usual termination-dominated failure mode rather than the zero-accuracy
reasoning collapse seen under 3-bit RTN.

## What this round establishes

1. **Bucket B is no longer artifact-pending.** B0 is a real byte-counted object,
   restores through the course-shaped interface, and survives a broad n=560 run.
2. The joint artifact loses eight gate points against the 2.232 GB GPTQ precursor
   (0.860 → 0.780). Exact GPTQ capture rules out body-code corruption as the
   explanation.
3. The strongest measured loss hypothesis is input embedding omission: 118/660
   evaluation prompts contain at least one omitted token, and restoring original
   rows wins two of 30 paired control problems. This is direction, not proof;
   n=30 has a wide noise interval.
4. Mean fill offers no advantage over zero fill. Future valid attempts should
   spend bytes on retaining useful rows or an explicitly stored reconstruction,
   not another constant fill.
5. The artifact still has 18.0 MB of usable headroom. At 8-bit row storage this
   is enough for roughly 6,000–7,000 more 2,560-dimensional embeddings, making a
   36k problem-prioritized vocabulary the first Round 10 candidate.
6. The old 10-vs-12 traceback in the appended runner log belongs to the failed
   first attempt. The successful run later captured all 168 GPTQ modules with
   zero error; other vLLM/HF warnings were non-fatal.

## Round 10 gate

Round 10 should first compare 30k and 36k **problem-prioritized** keep-sets: keep
every token observed in training problem statements before spending remaining
rows on completion frequency. This is train-only selection and directly targets
the measured input-row weakness. It should then retune repetition penalty around
1.20 on the strongest physical artifact and use the n=560 tier only for the
winner.

For Bucket A, raw tying remains closed. The next structural probe preserves
layer identity with a shared MLP plus low-rank per-layer deltas (DeltaLLM-style),
testing a capacity curve before any expensive recovery training.
