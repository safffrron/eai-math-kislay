# Checkpoint 10 — Round 28 full-grid QAD closure

Date: 24 August 2026

Scope: first post-reset global-training campaign, repeated Bucket-B measurement,
and promotion freeze for the remaining architecture-changing breadth premises

Model: `Qwen/Qwen3.5-4B`

## Outcome

Round 28 completed 92/92 stages in 7h57m on two RTX 6000 Ada GPUs. It built
eight physical Bucket-B artifacts, restored and generated from each, used a
frozen n=30→repeated-n=100→repeated-n=560 funnel, and ran a separate 65k
termination diagnostic. No stage failed and every artifact was below the
1,682,400,000-byte historical ceiling.

No compression frontier moved. More strongly, the tested global QAD mechanism
did not alter the submitted representation. All four sequence-global arms
selected the initial checkpoint: zero deployed integer codes changed and
held-out grouped JSD was identical before and after selection. Their differing
generation scores are therefore direct evidence of Bucket-B runtime variance,
not learned effects.

## Authoritative repeated checkpoint

| model | replicate A | replicate B | pooled correct | pooled accuracy | parse | truncation |
|---|---:|---:|---:|---:|---:|---:|
| R13 physical control | .8821 | .8607 | **976/1120** | **.8714** | **.9563** | **.0500** |
| global Fourier | .8571 | .8625 | 963/1120 | .8598 | .9563 | .0634 |
| global confidence-Fourier | .8643 | .8732 | 973/1120 | .8688 | .9509 | .0571 |

The funnel labels confidence-Fourier the n=560 winner because selection ranks
QAD candidates only. It is not the project winner. R13 leads it by three
answers across the repeated 1,120 rows and is healthier on both parse and
termination. Uniform Fourier trails R13 by thirteen answers.

No significance claim is made without pasted per-row paired flips. It is not
needed for the decision: confidence-Fourier has the same physical codes as
R13 and a lower point estimate. The null mechanism plus the matched control is
decisive evidence against promotion.

## Why the small gates appeared positive

All eight artifacts were coherent at n=30. The top four were local STE, global
STE, global Fourier and global confidence-Fourier. Their repeated n=100 means
were `.850/.840/.890/.890`; the two Fourier arms advanced over the R13 control
mean `.875`.

That ranking was winner's curse acting on a non-exact evaluator:

- R13 itself moved `.900→.850` at n=100 and `.882→.861` at n=560.
- Confidence-Fourier moved `.850→.930` at n=100 while its physical grid was
  unchanged.
- The apparent +1.5-point n=100 advantage became a -0.27-point repeated n=560
  difference relative to R13.

The existing funnel remains useful for killing incoherent models. It is not a
precision instrument for selecting small B deltas. Future progress reporting
must distinguish pipeline stages, physical candidates, and generated examples;
Round 28's weighted percentage also jumped when grossly overestimated training
stages completed concurrently.

## Mechanism audit

| arm | charged bytes | realized motion | selected proxy outcome |
|---|---:|---:|---|
| local scale | 1,626,441,257 | 0 code changes | weighted MSE -1.75% through scales |
| local STE | 1,626,425,944 | 1,587 / 3.272B codes | weighted MSE -0.071% |
| local Fourier | 1,626,428,142 | 3 codes | no meaningful MSE change |
| local Fourier + scale | 1,626,447,412 | 1 code | weighted MSE -1.75% through scales |
| global STE | 1,626,429,579 | 0 codes | JSD `.026595→.026595` |
| global confidence-STE | 1,626,434,283 | 0 codes | JSD `.020516→.020516` |
| global Fourier | 1,626,433,541 | 0 codes | JSD `.031206→.031206` |
| global confidence-Fourier | 1,626,436,371 | 0 codes | JSD `.022243→.022243` |

The infrastructure passes: code-grid registration, backward execution,
physical packing, zlib charging, restore and vLLM generation all work. The
failure lies in the tested optimization object. Matrix-local updates almost
never cross integer thresholds. Sequence-global training finds no held-out
improvement and correctly retains step zero. A later return requires a changed
parameterization, demonstrable held-out improvement, and substantial realized
motion—not another estimator/seed sweep over this grid.

## Termination evidence

The nominal confidence-Fourier winner scores `.483` on the 60-problem 65k
diagnostic, with `.850` parse, `.150` truncation and 25,363 mean tokens. Round
27's R13 result was `.450` with the same `.150` truncation. The Round-28 model
has zero changed codes and no same-invocation R13 65k control, so the two-answer
difference is non-causal and is retained only as another variance observation.

## Breadth promotion freeze

Round 28 also ran eight representative real-Qwen premise screens. Four earn
one exact physical promotion:

| family | NMSE | relative MSE result | next required evidence |
|---|---:|---:|---|
| ASTC 6×6 | .03130 | +57.35% | exact whole-model blocks, headers and decoder |
| coupled structured pruning | .03085 | +45.51% | coherent BF16 subnet, then KD and W4 |
| SLiM 2:4 + correction | .05586 | +12.98% | legal sparse layout plus charged correction |
| independent tile entropy | .06381 | neutral error | exact storage savings on a quality artifact |

The bounded function-preserving sign, LiftQuant-like binary lifting,
Schur/prefix-residual and super-weight screens fail. This closes the
project-native formulations only; it does not claim to reproduce or falsify
every canonical implementation.

## Frozen state

| bucket | retained reference | checkpoint conclusion |
|---|---|---|
| A / 10% | none | known local/PTQ candidates remain zero-correct |
| B / 20% | R13, 1,626,481,790 bytes | robust control; repeated Round-28 mean `.8714` |
| C / 40% | R18 physical artifact | unchanged; `.916` on the Round-27 frozen reset |

Retain the compact Round-28 reports, selections, generations and
`archived-summary.json`. All eight QAD artifacts and expanded restores are
reproducible losers and may be deleted after this freeze. The next round must
physicalize breadth rather than count proxy screens as model experiments.

Detailed evidence: `experiments/rounds/r28_global_frontier/ROUND.md`.
