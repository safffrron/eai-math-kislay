# Round 13 — short-source depth and representation breadth

**Status:** complete — all 13 arms collected at final evidence

**Command:** `./scripts/run_round13.sh 2,3 data/traces.jsonl`

**Expected duration:** roughly 45–130 hours, promotion dependent

## Final result

Round 13 established new frontiers in both viable bands. `short_c_activation`
scored **0.923** at n=560 (parse .961, truncation .041), while its matched
weight-MSE allocation scored .914. Activation allocation only helped after the
short-chain adaptation: it scored .902 on original Qwen versus .907 for weight
MSE. This interaction—not activation weighting alone—is the C result.

`short_b_m3l4a8e8_body_token_zlib` scored **0.879** at n=560 (parse .970,
truncation .037) in a 1,626,481,790-byte physical artifact. Its 164,461,394
bytes of measured lossless savings leave 55,918,210 bytes below the B ceiling.
The asymmetric-input W3 controls (.823 at 60k and .845 at 100k) show that more
input rows help, but less than buying GDN W4 and retaining full attention W8.

All five Bucket-A mechanisms failed the n=12 coherence gate. Activation
weighting, sigma-delta, and rank-4/rank-8 structured residuals did not recover a
training-free ternary/binary body. Small weight-error improvements from SRR
were therefore rejected as non-predictive. Round 14 moves A to learned discrete
weights rather than another cold reconstruction heuristic.

## Why this round changed

The initial design was intentionally independent while Round 12 was running.
Round 12 then produced two decisive facts: short2500 is the new source frontier
for both B and C, and real zlib coding frees about 101 MB in B. The final design
therefore combines new mechanisms with the measured winner rather than throwing
away depth. Original-Qwen controls remain wherever they isolate the source
effect.

Round 13 has **13 quality arms**: four C, four B, and five A. The short2500
adapter is trained once with the exact Round-12 recipe and reused. All data is
the same 685 verified, disjoint training traces. Evaluation stays greedy,
repetition penalty 1.20, 32,768-token cap.

## Candidate matrix

| candidate family | arms | new mechanism | inherited depth |
|---|---:|---|---|
| C allocation | 4 | activation-vs-weight per-tensor byte allocation | original and short2500 sources |
| B physical reinvestment | 4 | zlib-coded artifact; body precision or asymmetric input vocabulary | short2500 + token predictor |
| A compact screens | 5 | activation weighting, sigma-delta error feedback, structured residual | original/short2500 attribution |

## Phase 0 — reproduce the winning learned source

Train completion-only LoRA r16/alpha32 for one epoch at `5e-5`, batch 1,
accumulation 16, maximum trace completion 2,500 and sequence length 4,096.
This exactly reproduces Round 12's winning source rather than copying an 83 GB
expanded checkpoint. The merged source is retained only while the round needs
it and is deleted at successful completion.

## Phase 1 — matched train-only sensitivity

Capture diagonal second moments from 32 verified traces at length 2,048 for both
original Qwen and short2500. The two caches support source-matched C and A
allocation. They are small, retained, and contain reduced statistics rather
than evaluation data.

## Phase 2 — Bucket C: source x allocation objective

| tag | source | allocator objective |
|---|---|---|
| `orig_c_activation` | original | expected activation-output distortion |
| `orig_c_weight` | original | plain weight MSE control |
| `short_c_activation` | short2500 | expected activation-output distortion |
| `short_c_weight` | short2500 | plain weight MSE control |

The exact 3.35 GB monotone allocator offers MLP 4/5/6/8, GDN 5/6/8, and full
attention 8/12/16 bits per tensor; embeddings remain 4-bit and recurrent/tiny
parameters BF16. Each upgrade is bought by distortion reduction per physical
byte. Crossing source and objective tells us whether any gain comes from the
learned prior, task-aware allocation, or their interaction.

C runs n=30 -> 100 -> 560 and an expanded checkpoint is retained only if its
n=560 accuracy strictly exceeds the Round-12 .916 frontier.

## Phase 3 — Bucket B: physical entropy reinvestment

All four candidates start from short2500, calibrated GPTQ-GAR on 128 traces,
30k problem-first output rows, and the 701,760-byte token-string predictor.
Unlike Round 12's audit, the whole Torch artifact is now physically compressed
with streaming zlib and transparently restored by the local loader; the final
submission decoder can use the same Python-standard-library path.
The measured file—not an entropy estimate—must remain below 1,682,400,000 bytes.

| tag suffix | body recipe | vocabulary experiment |
|---|---|---|
| `m3l3a8e8_i60e4` | established W3/W3/W8 | 30k output, 60k input; extra rows W4 |
| `m3l3a8e8_i100e3` | established W3/W3/W8 | 30k output, 100k input; extra rows W3 |
| `m3l4a6e4_body` | W3/W4/W6, embedding W4 | spend entropy capacity on body balance |
| `m3l4a8e8_body` | W3/W4/W8, embedding W8 | high-quality physical boundary probe |

Every recipe derives its storage widths from the matching checkpoint metadata;
the packer no longer labels a non-W3 recipe as `m3l3a8e8`. GPTQ integer codes
and scales are captured exactly. Lossless artifacts report raw bytes, physical
bytes, saving, recipe, and input/output vocabulary sizes. A candidate whose
actual compressed file exceeds B is marked `SIZE-REJECTED` without evaluation.

B runs n=30 -> 100 -> 560. Only candidates matching or exceeding the new .834
n=560 frontier keep their physical artifact.

## Phase 4 — Bucket A: five cheap mechanism screens

| tag | source | compact mechanism |
|---|---|---|
| `orig_a_aw` | original | activation-weighted ternary MLP |
| `short_a_aw` | short2500 | matched learned-source control |
| `short_a_sigma` | short2500 | first-order activation-ordered sigma-delta ternary |
| `short_a_srr4` | short2500 | rank-4 BF16 MLP subspace + ternary residual |
| `short_a_srr8` | short2500 | rank-8 BF16 MLP subspace + ternary residual |

Sigma-delta visits low-energy coordinates first and carries quantization residue
forward toward higher-energy coordinates. The saved codes are still ordinary
ternary in original coordinate order, so it costs exactly the matched ternary
representation and requires no stored permutation. SRR factors are fully
charged. All candidates store only 30k embedding rows and evaluate using the
same output keep-set.

Round 12 closed cold projection plus ordinary LoRA recovery, so A remains behind
the strict n=12 coherence gate. A row proceeds only with accuracy >=.08 or parse
>=.65 and truncation <=.85; otherwise its expanded model is immediately deleted.

## Resumability and storage

- `.round13/<candidate>.done` prevents completed rejected arms from rebuilding.
- Existing summaries, build reports, and physical artifacts resume safely.
- A final `round.complete` marker prevents the deleted short source from being
  retrained when the collector is rerun.
- Temporary restores, RTN sources, GPTQ constructions, failed A/C checkpoints,
  and sub-frontier B artifacts are deleted automatically.
- Original Round-8/10 artifacts are never touched.

Preflight requires 55 GB free and recommends 90 GB. Construction uses the first
requested physical GPU; evaluation shards over every GPU in the supplied list.
Two GPUs are recommended; three are valid and will create three independent
evaluation shards.

## What to paste

The runner ends with a complete 13-row `ROUND 13 EVIDENCE` block. Regenerate it
without rerunning models via:

```bash
python scripts/32_collect_round13.py
```
