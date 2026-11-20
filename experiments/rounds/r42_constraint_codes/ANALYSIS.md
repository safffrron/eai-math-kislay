# Round 42 review — an eligible B contender; A continuation fails to transfer

Reviewed 22 September 2026. **COMPLETE: 121/121 stages, 102.3 hours** of
reported runner elapsed time, not measured GPU-hours.
No rerun, upload or narrative checkpoint is requested by this review.
Inputs: [exact evidence](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/reviewed-evidence.json),
[independent count/paired review](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/reviewed-response-metrics.json), and
[selected supplied failure excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/reviewed-failure-excerpts.json).
The original three attachments are SHA256-fingerprinted in the review record.

## Bottom line

1. **B whole-matrix budgeting is a useful engineering result:** x_gdn now has
   an eligible derivative at **1,716,313,745 bytes**, with **515/560 (91.96%)**
   main accuracy versus Week5's matched **507/560 (90.54%)**. This is the best
   observed eligible main score in this matched panel, not established global
   superiority: fresh confirmation and dev favor Week5.
2. **No new A frontier.** Fixed-code constraint learning ties its parent on
   main, but loses confirmation and clean composition transfer. Persistent
   assignment updates collapse to 1/560 for both treatments.
3. **The training signal is not the deployment objective.** Fixed-code losses
   improve while generalization/termination worsen; movable-code loss already
   diverges during training. These are different failure modes.
4. **Confirmation scoring has a documented semantic mismatch.** Some numeric
   DeepMath labels accompany yes/no questions. Correct boxed “Yes” responses
   can count as wrong. Do not silently revise scores or promote a favorite
   using hand-corrected excerpts. The clean formal failures independently
   establish substantial A reasoning damage/headroom.

## Completion and measurement audit

- 74 reported run entries; **70 distinct generation runs**, plus four reused
  `a_selected` aliases. 19,904 generated responses; 1,200 reused rows excluded
  from compute totals; **273,998,667 output tokens**.
- All supplied summary counts, wrong-answer taxonomies, paired net changes and
  alias receipts reconcile. Question-cluster bootstrap intervals were reproduced
  from paired IDs. This is not a rescore of unsupplied full generations.
- Seven new experimental arms, eight A snapshot packages and three B packages;
  all fit their current conservative full-file ceilings. x_gdn control remains
  over B's ceiling. Packaging reports exact lossless round trips.
- Cleanup completed: only R42 expanded restores/optimizer intermediates removed;
  raw/packed contenders, training data and evidence retained by the runner.
- Research policy: full-vocabulary BF16, thinking, T1/p.95/k20/pp1.5/rp1,
  32,000 tokens **per response**, existing vLLM0.19.1. No official eval.sh
  certification or submission is implied.
- The repaired audit is **fresh numeric DeepMath256, difficulty6.5–8.5**, not
  R41 Omni200. 11,243 numeric pool entries; 207 overlapping candidates skipped
  before reserving256. Train/dev exclusion is unchanged, but source overlaps
  training and pretraining contamination is unknown. Compare same-run controls.
- Main560 is repeatedly exposed; two audit seeds reuse the same256 questions,
  not512 independent problems. Each training arm has one seed. Intervals below
  are exploratory and not corrected for multiple comparisons.

## A / 10% — matched final endpoints

Audit means average seeds4220/4230; formal is128 untrained-composition problems.
Main truncation includes correct-but-budget-exhausted responses, where present.

| Candidate | Main /560 | Audit /256 by seed | Audit mean | Formal /128 | Main truncation |
|---|---:|---:|---:|---:|---:|
| R40 CE parent |222 (39.64%)|103 /108|41.21%|73 (57.03%)|9.29%|
| R41 hidden8 |215 (38.39%)|108 /109|42.38%|85 (66.41%)|12.86%|
| R42 fixed |210 (37.50%)|79 /86|32.23%|56 (43.75%)|22.32%|
| R42 fixed + constraint |222 (39.64%)|90 /95|36.13%|67 (52.34%)|16.96%|
| R42 movable |1 (0.18%)|8 /6|2.73%|1 (0.78%)|64.82%|
| R42 movable + constraint |1 (0.18%)|3 /2|0.98%|0|88.75%|
| BF16 teacher, not A-sized |523 (93.39%)|222 /219|86.13%|127 (99.22%)|1.61%|

The selected new A is `a_fixed_constraint_s6144`, dev52/128. It is an alias
of the evaluated endpoint, not another independent success. R41 hidden8 has
dev53/128 but was not in the new-arm nomination pool. Parent dev42/128 shows
that dev gain alone was not enough to predict transfer.

Fixed+constraint loses69 parent-correct and gains69 parent-wrong main answers:
the tie hides **138 flips**. On audit it loses13 net at each seed, mean−5.08pp,
question-bootstrap95% [−9.96,−0.39]pp. It also loses32/gains26 formal answers.
Do not replace the parent on the strength of the main tie.

### What the factorial comparison actually says

All comparisons use final6144 steps, not unequal best-step snapshots:

- Constraint vs fixed: +12 main answers, +11 formal, audit+3.91pp,
  interval[−0.59,+8.40]pp. A possible mitigation of harmful continuation,
  **not a gain over the unmodified parent**.
- Movable vs fixed: audit−29.49pp [−34.38,−24.61].
- Constraint vs movable: audit−1.76pp [−3.32,−0.20].
- Interaction:−5.66pp [−10.35,−1.17]. The contrast does not stabilize this
  assignment-update recipe. Wave2 policy data differs by treatment, so these
  are effects of complete adaptive recipes, not isolated local gradients.

### Training diagnoses

Both fixed arms improve first-reported(step256) to final teacher-forced
validation: .4570→.4065 and .4561→.4072, roughly11% reductions. Nevertheless,
both lose audit accuracy and worsen truncation. The constraint score gap
increases .215→2.313 in the logged mixed-batch mean; fixed control .093→.118.
The model learns the provided distinction without reliably applying it to
long, unseen solutions. Gap means include zero on non-constraint batches.

Movable validation instead worsens **.5816→2.0753** and **.5905→2.1745**.
Damage is visible by step512 and severe at3072: dev0/128 and1/128;
midpoint rollout has0 and4 **finished-correct** outputs out of512. The latter
has9 scorer-correct responses, five truncated: do not conflate9 with4 usable
CE labels. Wave2 consequently feeds mainly broken student prefixes to teacher
KL, although complete natural and symbolic gold paths remain present.

The masters really moved: 800.63M /821.41M cumulative assignment changes,
3.743% /3.840% of 21.391B parameter-visits, almost all changing decoded values.
These are **not unique-ever-changed weight fractions**. Packed files grow
to856.39/856.61MB and still fit. This rejects the “assignments never updated”
explanation from earlier weak experiments, not the whole field of code learning.

Code inspection: one layer's master/moments is active at a time; global
centroids keep updating; latent offsets/moments survive six visits. The STE
sends gradients to both master and selected centroid. Constant unscaled master
LR3e−4, no trust-region or acceptance criterion, and no early degradation gate
are plausible sources of destructive moves. Training loss worsening before
export favors optimization damage over packaging as the main cause. Tiny
native tests and exact payload round trips do not independently prove full4B
train/export forward equivalence; root cause is not experimentally isolated.

Every arm visits the same counts: 2,436 natural updates/1,713 unique IDs,
636 student updates/435 IDs, 3,072 synthetic updates/1,918 IDs. Half the steps
are short symbolic tasks, not half the tokens. There is no new natural-only
continuation arm, so do not uniquely blame synthetic data or OPD from this
round alone. Train controls change data, curriculum and duration together
relative to the frozen parent.

Movable arms consumed101.93M completed-generation tokens (**37.2%** of all
output). They were already catastrophically weak at midpoint. Continuing
to full main/audit established a negative result but was an avoidable use of
the multi-day budget. Future experiments should stop collapsed treatments on
predeclared validation/generation gates, not after scoring final holdouts.

Initial training-only successes: two parent samples cover265/512, parent plus
hidden covers272, all three299; hidden adds34 over both parent samples. This
is useful path diversity, not a deployable ensemble score. Fixed midpoints
reach224/220 finished-correct on their rollout training questions; that is not
independent generalization and did not carry over to the confirmation set.

## B / 20% — physical compliance succeeds, accuracy is a trade-off

| Candidate | Complete bytes | Main /560 | Dev /128 | Audit mean | Formal /128 |
|---|---:|---:|---:|---:|---:|
| Week5 protect-down (submitted) |1,709,568,252 repack|507 (90.54%)|108|83.98%|128|
| x_gdn (over20%) |1,796,857,816|513 (91.61%)|106|82.62%|127|
| **R42 whole-weight** |**1,716,313,745**|**515 (91.96%)**|97|81.25%|127|
| R42 tile-weight |1,715,523,389|508 (90.71%)|104|82.23%|128|
| R42 tile-activation |1,715,373,841|499 (89.11%)|103|80.86%|127|

All new B variants pass1.728GB without generation-guided size retries. Whole
has11,686,255 bytes spare and measured size_frac .198348. It removes80.54MB
from x_gdn via36 MLP matrices (26up/10gate). Tile-weight chooses1,313 tiles
(937up/376gate); activation chooses1,312 (691up/621gate). No down/GDN/full
attention/embedding cuts. The activation treatment chooses a different mixture,
not merely a better ordering of identical modules.

Whole vs Week5 main:18 wins/10 losses, +8 answers (+1.43pp), exact paired
McNemar p=.185; bootstrap95% [−0.36,+3.21]pp. Main mean length falls6,220→5,733
tokens (~7.8%); that is not a measured CUDA throughput improvement.

Whole vs Week5 audit:−2.73pp [−5.86,+0.39], dev−11 answers. Tile-weight audit
−1.76pp [−4.88,+1.37]; tile-activation−3.13pp [−6.45,+0.20]. None demonstrates
overall dominance. Against actual x_gdn, whole audit−1.37pp [−4.49,+1.76],
tile-weight−0.39pp [−3.52,+2.73]. This is evidence of largely retained quality
under the stricter budget, not statistical proof of equivalence.

Retain whole as the **main-strong eligible challenger**, tile-weight as the
more balanced new alternative, and Week5 as the stronger same-run held-out
control. Do not select whole post hoc on repeatedly exposed main and call
the fresh test successful. Replicate/validate on a preregistered, question-
compatible holdout before deciding which is strongest for a new submission.

## Failure implications and next decisions

See [failure review](FAILURE-REVIEW.md) for exact IDs. Clean A errors include
14 choose2=65, −3+2=1, and discarding the second affine operation. These are
not solved by more output budget. The movable models emit repeated symbols
and malformed statements. B still loses basic givens: special-face
probabilities summed to2/3 instead of1/3, points treated as grid cells.

1. **Do not repeat R42 movable training at the same schedule.** If revisited,
   test short, layer-local loss-accepted discrete moves or normalized bounded
   updates, with parent-preservation and early generation gates. This is a
   hypothesis to test, not a claimed fix or new built round.
2. **Separate arithmetic/condition fidelity from easy contrast discrimination.**
   Prefer equivalent-value and paraphrase controls, recomputed intermediate
   checks, and complete on-policy solutions over repeating the same short
   templates at50% of steps. A natural-only anchor would identify the curriculum
   effect currently confounded with long continuation.
3. **B's immediate bottleneck is no longer size feasibility.** Verify whole-
   weight/tile-weight/Week5 on a frozen clean holdout and current official
   runtime before pouring more training into a marginal main winner.
4. **Audit question semantics before scores.** Numeric answers do not guarantee
   numeric questions. Keep R42 frozen; create an outcome-blind labeled data
   quality audit across the entire population and replay controls on any new
   filtered panel. Never selectively remove only candidate losses.

No A saturation: teacher86.13% vs parent41.21% on this noisy audit, and
teacher essentially solves all clean formal tasks. B is nearer the teacher,
but score noise, precision allocation and genuine reasoning errors still
matter. There is useful progress in eligible B options, no new demonstrated
general-accuracy frontier or algorithmic novelty from this round.
