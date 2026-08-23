# Checkpoint 4 — calibrated GPTQ ships Bucket B; training-free sharing closes for A

> Internal working documentation, not the submitted report. The course forbids
> AI involvement in the report PDF; this file preserves measured facts so the
> report can be written independently. Checkpoints 1–3 are frozen prior states.
> This checkpoint covers rounds 8–10.

> **PINNED.** All submission scores below come from generation-based evaluation
> with a 32,768-token cap. Gate differences of a few points are not treated as
> improvements unless they survive the n=560 checkpoint tier.

---

## 1. Frontier at this checkpoint

| Bucket | Band | candidate | physical size | gate | checkpoint n=560 | verdict |
|---|---|---|--:|--:|--:|---|
| **A** | ≤0.84 GB | — | — | — | — | no viable candidate |
| **B** | 0.84–1.68 GB | `b2_pf36`, rp=1.20 | **1.680036 GB** | **0.810** | **0.787** | physical candidate, plateaued |
| **C** | 1.68–3.36 GB | `m5l6a8e4`, rp=1.20 | **2.86 GB** | **0.950** | **0.905** | solved |

Bucket B now has a real compressed object, not a projected recipe. B2 is only
2.364 MB below the conservative ceiling; Round 9 B0 is the safer fallback at
1.664393 GB / 0.786 on n=560. Their one-problem accuracy difference is not
evidence that B2 is better, so the first evaluation's exact size accounting can
decide which margin is prudent.

---

## 2. Round 8 — the largest controlled gain in the project

Round 7 concluded that `m3l3a8e8` was dead because RTN scored 0.000. Round 8
changed only the quantizer and falsified that conclusion:

| recipe | method | size before vocab trim | gate accuracy |
|---|---|--:|--:|
| `m3l3a8e8` | RTN | 1.65 GB analytic | **0.000** |
| `m3l3a8e8` | GPTQ GAR | 2.232 GB physical precursor | **0.860** |
| `m3l4a8e8` | GPTQ GAR | 2.36 GB | **0.910** |

The 86-point within-recipe recovery proves the 3-bit cliff was quantizer-induced,
not an architectural limit. GPTQ code/scale preservation therefore became a hard
artifact requirement: dequantizing and applying RTN again would destroy the
property the experiment had just recovered.

GAR and desc_act tied at 0.870 on MLP-only GPTQ, so GAR remains the simpler
default. The corrected output-mask curve at 65k/49k/32k/30k scored
0.920/0.920/0.930/0.950—no detectable output-vocabulary cost down to 30k.

### Calibration and recovery data

Round 8 also generated 685 verified, disjoint MATH-training traces from 763
problems: 89.8% yield, mean 4,976 tokens, about 3.41M tokens total. The selected
answer is the shortest correct response among four samples and averages 40%
shorter than the longest sample for the same problem. This dataset is sufficient
for calibration and a first adapter pilot; it is smaller than the 30–40M-token
recovery regime reported by DeltaLLM.

---

## 3. Round 9 — Bucket B becomes a submission artifact

Round 9 stores exact GPTQ codes/scales plus 30,000 selected original-id embedding
rows and restores them to the original tokenizer shape with zero omitted-row
fill.

| integrity quantity | result |
|---|--:|
| artifact bytes | **1,664,393,290** |
| conservative B margin | **18,006,710 bytes** |
| GPTQ code-capture error | **0.0** |
| maximum repack error | **0.001953125** |
| prompt-token coverage | **99.2508%** |
| prompts fully covered | **542/660** |

| evaluation | n | accuracy | parse | truncation | acc \| finished |
|---|--:|--:|--:|--:|--:|
| physical B0 gate | 100 | 0.780 | 0.870 | 0.150 | 0.918 |
| physical B0 checkpoint | 560 | **0.786** | 0.873 | 0.198 | **0.971** |

`(1 − 0.198) × 0.971 = 0.779`, close to measured accuracy. Calibrated 3-bit B
has returned to the termination-dominated regime; the RTN finding that brevity
could not help B no longer applies.

Zero and mean omitted-row fill tie at 0.767 on the first 30 problems. Restoring
the original omitted rows—invalid for submission—scores 0.833. That two-problem
direction and 118 affected prompts motivated Round 10, but were not strong enough
to claim input rows caused all eight points lost from the GPTQ precursor.

---

## 4. Round 10 — B's row/decoding plateau

Two physical artifacts were crossed with repetition penalties 1.15/1.20/1.25:

| stored rows | bytes | coverage | fully covered prompts |
|--:|--:|--:|--:|
| 30,000 problem-first | 1,664,388,274 | 99.2508% | 542/660 |
| 36,000 problem-first | 1,680,036,274 | 99.3803% | 552/660 |

| artifact | rp | gate accuracy | truncation | acc \| finished |
|---|--:|--:|--:|--:|
| 30k | 1.15 | 0.790 | 0.210 | 1.000 |
| 30k | **1.20** | **0.800** | 0.180 | 0.976 |
| 30k | 1.25 | 0.670 | 0.240 | 0.882 |
| 36k | 1.15 | 0.760 | 0.210 | 0.962 |
| 36k | **1.20** | **0.810** | 0.180 | 0.988 |
| 36k | 1.25 | 0.740 | 0.140 | 0.860 |

The gate selected 36k/rp=1.20. On n=560 it scores **0.787**, versus Round 9's
0.786: one additional correct answer. Adding 15.648 MB and covering ten more
prompts did not produce a measurable aggregate gain.

The penalty result is stronger. rp=1.25 lowers B2 truncation 0.18 → 0.14 but
damages completed answers: `acc|finished` falls 0.988 → 0.860. rp=1.20 is the
final default; pushing it higher is not a brevity strategy.

Round 10 changed input storage and output allow-list together. One cheap
isolation remains for Round 11: 36k stored input rows with the 30k output set.
After that, vocabulary capacity is closed.

---

## 5. Round 10 — Bucket A's second structural failure

Hard sharing had already scored zero at BF16 for factor 2 and factor 4. Round 10
kept one full group anchor and approximated each follower as the anchor plus a
low-rank SVD of its weight difference.

| factor | rank | represented dense-MLP fraction | mean relative weight error | result |
|--:|--:|--:|--:|---|
| 2 | 64 | 0.5765 | 1.3627 | 0/30; 56.7% truncation |
| 8 | 64 | 0.2437 | 1.3561 | 0/30; 100% truncation |
| 8 | 32 | 0.2312 | 1.3746 | 0/30; 100% truncation |
| 8 | 16 | 0.2250 | 1.3843 | 0/30; 100% truncation |

Factor 2/rank 64 is the decisive control: the model finishes 43% of problems and
gets none correct. Its reasoning is broken, not merely its termination. At
factor 8, quadrupling rank barely improves weight error and changes no output
behavior. Raw MLP differences have a slowly decaying spectrum in their current
neuron coordinates.

This closes **training-free** hard sharing and anchor-plus-low-rank-delta sharing.
It does not prove a trained, permutation-aligned recurrent model impossible.
However, any retry must start at factor 2 with progressive replacement; factor 8
is forbidden until recovery is measured. DeltaLLM's 12–24% parameter reductions
do not establish recoverability at the much more aggressive A target.

---

## 6. What changed in the strategy

1. **B is no longer a compression-mechanism problem.** Exact GPTQ and physical
   packing work. Rows and rp are plateaued; verbosity/recovery training is next.
2. **Brevity is valid again for B.** The “dead lever” result belonged to broken
   RTN. Physical GPTQ B has `acc|finished ≈ 0.96`.
3. **A cannot assume structural compression is cheaper than low bits.** Two
   training-free sharing families score zero, so extreme low-bit PTQ/QAT must be
   screened rather than dismissed on theory alone.
4. **n=100 selects; n=560 decides.** The 0.810 gate suggested a three-point B
   gain that became 0.001 on the checkpoint tier.
5. **Retain evidence, not expanded checkpoints.** Keep the calibrated GPTQ source
   and selected artifact; regenerate expanded restores and diagnostic models.

---

## 7. Round 11, in priority order

### B1 — attribution without generation

Pair Round 9 and Round 10 raw predictions and inspect the ten prompts newly
covered by 36k. This costs no GPU time and tells us whether rows helped specific
examples while hurting others.

### B2 — decouple input and output vocabulary

Restore 36k input rows but restrict generation to the 30k output allow-list, all
at rp=1.20. This is the last vocabulary experiment. Gate once; use n=560 only if
paired flips or termination improve materially.

### B3 — termination oracles, then learned brevity

Test forced `</think>` at roughly 24k and 28k plus a small hesitation-marker
penalty sweep. These are diagnostic upper-bound experiments: if they cannot
recover truncations, do not train them. If they work, byte-audit a rank-4 LoRA
adapter against B0's 18 MB margin and train a short pilot directly on the
restored GPTQ model using the 685 verified short traces. Store the adapter in the
compressed artifact and merge it only during restoration.

This follows the reasoning-aware QAT findings: use a viable PTQ cold start,
domain-aligned data, and knowledge distillation rather than generic SFT alone
([arXiv 2601.14888](https://arxiv.org/abs/2601.14888)).

### A1 — extreme low-bit feasibility screen

Do not begin with a long QAT run. First test whether one implementation can load
Qwen3.5/Gated DeltaNet in the existing environment and emit coherent generations:

- AQLM additive codebooks and block-output reconstruction
  ([arXiv 2401.06118](https://arxiv.org/abs/2401.06118));
- VPTQ vector PTQ below two bits
  ([arXiv 2409.17066](https://arxiv.org/abs/2409.17066)).

Run MLP-only and then MLP+GDN 2-bit component screens. A pure 2-bit body still
does not fit A; this only establishes a cold start. If generation remains
coherent, reasoning-aware KD/QAT can push lower. If it collapses, stop before
spending training compute. ParetoQ's transition below 3 bits means this branch
may ultimately need far more data than the current 3.41M-token pool.

### A2 — trained sharing fallback

Only after changing the initializer: factor 2, permutation/activation alignment,
progressive module replacement, and a small token pilot. No factor-8 build until
factor 2 produces nonzero generation-based math accuracy.

---

## 8. Current submission recommendation

- **C:** `m5l6a8e4`, 2.86 GB, rp=1.20.
- **B:** B2 36k/rp=1.20 if the evaluator weighs the exact compressed artifact;
  B0/B1 30k is the margin-safe fallback with indistinguishable n=560 accuracy.
- **A:** no honest submission candidate yet. A zero-accuracy artifact is not a
  frontier merely because it fits.

The next checkpoint should wait for a material Round 11 branch result or a
course-evaluation fact that changes submission validity—not merely another gate
tie.
