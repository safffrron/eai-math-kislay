# Historical research plan — post-midterm through R52 startup

## R52 final campaign implemented — 17 November 2026

[Executable contract](../../experiments/rounds/r52_final_frontier/ROUND.md):
eight entropy/AQLM PTQ starts, two B residual interpolations, eight conditional
deletion/output-recovery trajectories. This implements the priorities below;
it does not declare unrun methods exhausted. Keep matched retained parents and
the sparse32 challenger. HMMT generation selects; physical bytes qualify;
confirmation remains separate. No measured R52 result or submission change yet.

## R51 reviewed; final-round priorities — 17 November 2026

[R51 analysis](../../experiments/rounds/r51_dense_contest/ANALYSIS.md) is
complete. Twenty trajectories produced 64 new size-valid exports and 91
evaluation panels. B sparse step 32 ties its QTIP-out4 parent at 93/189 dev
responses, with small Nov/transfer gains; no robust winner is established.
A's parent remains at 4/189, with worse new nominees. Preserve both B
contenders and the A fallback. None of these results changes a submission.

At the time of this review, the user's final round was not yet implemented. The design priorities were to use
the remaining time before 23 November for distinct, testable mechanisms:

1. **A: change the starting representation.** Prioritize a byte-accounted
   variable-rate/error-compensated low-bit method over more dense CE on a
   collapsed parent. B-AQLM's 27 degraded projection fits also warrant a
   bounded best-iterate initialization test, not another blind recovery run.
2. **B: preserve capability while improving hard reasoning.** Light adaptation
   has a closer contender than dense imitation. Investigate output-aware /
   entropy-aware methods from the November 12 audit rather than repeating
   longer versions of the same CE schedule. Novelty and compatibility remain
   hypotheses until checked against the actual implementation.
3. **Compare retained contenders fairly.** Include the submitted B tile and
   older R46 contender on the same HMMT policy before final selection. Do not
   mix old main/GSM scores or mixed AIME/HMMT panels into this ranking.
4. **Use early generation evidence.** Lower validation CE, lower local MSE,
   and fewer unfinished answers all failed as stand-alone improvement signals
   in R51. The long arms reached only 19,478 input tokens, not 30k. Freeze
   evaluation/selection rules and report actual exposure, not just caps.
5. **Reserve deployment time.** Keep fallbacks intact, verify complete charged
   bytes and offline restoration, and run the official evaluator before the
   deadline. Do not spend every remaining day on unverified experiments.

The prior dated entries below preserve decision history and are superseded
by this review. Implementation status is now given by the R52 entry above.

## Finalized next run — R51, 8 November 2026

[R51](../../experiments/rounds/r51_dense_contest/ROUND.md) now implements the
R50 response:20 A/B trajectories, up to66 new physical candidates. Matched
parent-anchored versus unanchored dense learning, a bounded initial native HF
probe, then full step32 HMMT generation before128/384 continuation. Severe
regressions stop with evidence retained; this is a compute-futility rule, not
proof of irrecoverability. Existing started training retains its old schedule.

No rebase to failed R50 models. Existing frozen R51 data, AQLM projection caches,
packages and completed evaluations remain usable. Preserve the breadth already
built: dense/sparse and8k/30k, native protected dynamics, learned B LUT, author
AQLM/PV, and all32-layer1/4-window Block-AP. HMMT only nominates; independent
hard confirmation measures transfer. No C work for finals. Stop adding scope
until this campaign produces evidence; reserve final days for deployment.
The earlier recommendation below is now operationally implemented in this
bounded form, not a promise that dense labels or regularization will win.

## R50 reviewed: preserve capability before scaling learning — 8 November 2026

[Evidence and diagnosis](../../experiments/rounds/r50_stronger_teacher/ANALYSIS.md).
All eight trajectories regress despite physical eligibility and finite loss.
Keep R44 A/R49 B parents; no R50 candidate replaces them. The9B teacher did
not beat our adapted4B on the measured contest slice (34 versus43/63).
Long prefixes were actually used; sparse ending-biased labels are not dense
reasoning supervision. Neither a long horizon nor declining CE predicts a win.

R51's already queued source-HMMT/AQLM work remains useful and unchanged.
Before committing GPU days to the full learning matrix, prioritize:

1. Full-size step-zero train/export/runtime agreement, then early8/16/32-step
   generation against the parent to locate the quality cliff.
2. One matched dense hard-demonstration pilot versus sparse control, preserving
   correct parent behaviour. R1/QwQ/dense labels change the premise; none
   guarantees improvement. Use HMMT development, not MATH/GSM composite gains.
3. Independent hard confirmation of an actual improvement, and consistent
   offline auditing of answer-equivalence defects. No live scorer changes,
   test-derived supervision, or selective corrected scores.

This is a recommendation from completed R50, not an operational change to
the active R51 contract. The older running/unmeasured entries below are
decision-time history, superseded by this review. No new C sweep for finals.

## Built next: R51 dense contest learning — 6 November2026

[Executable scope](../../experiments/rounds/r51_dense_contest/ROUND.md):18 A/B
trajectories,36 early/late exports +6 AQLM/block starts; stronger offline teacher solutions and
dense direct labels, matched sparse and8k controls, A protected-state recovery,
B full expanded trellis tables/SU/SV, actual upstream additive quantization
followed by dense codebook/scale training in A/B. Added actual global PV with
fixed-code8k controls and full32-layer Block-AP→E2E (1/4-layer windows).
Pure HMMT selection, repeated-seed means,
separate Nov/Omni confirmation. No claim of improvement before measured runs.
R50 remains frozen/running. Prepare R51 on CPU now; bind a reviewed R50 parent
before first GPU work if justified. Do not silently change an active contract.
This implements data/label-density and learned-representation directions from
the literature audit; official HYB, YAQA and other unported families remain open.
The AQLM native adapter is built, unmeasured; see the scope/remaining-method
[matrix](../research/R51-COVERAGE-DECISION.md). No more C research for final submission.

## Final target — supersedes older A/B/C submission priorities

User-relayed announcement (5 November 2026): final model deadline is
**23 November 2026, 11:59 pm** (timezone not stated); **Track 1, 10% and 20% only**.
Evaluation is on an **HMMT-level dataset, not necessarily HMMT**.

For the next round, concentrate on A/B hard-reasoning gains and transfer across
contest sources. **User decision: HMMT is the primary evaluation and selection
metric**, not the old main/GSM-weighted composite. The existing contest63 panel
mixes AIME and HMMT; do not label its aggregate as HMMT accuracy.

- Build an explicit HMMT development panel across available editions, auditing
  prior exposure and training overlap before freezing membership. Historical
  inspected questions are development evidence, not a new untouched holdout.
- Evaluate all eligible A/B contenders on that panel; confirm finalists on
  disjoint hard-contest questions to check transfer beyond repeatedly inspected
  HMMT. The final dataset is not promised to be HMMT itself.
- Rank by accuracy with matched sampling and question IDs. Repeat finalist
  seeds to assess sampling noise; report mean single-attempt accuracy, not
  best-of-N/voting. Repeated seeds do not create new independent questions.
- Inspect wrong answers, truncation and parsing separately. Keep optional
  main/GSM regression checks for finalists only, not full suites for every arm
  or a promotion criterion that overrides the hard-reasoning objective.
- Keep evaluation questions/solutions out of calibration, distillation and
  training; use separate hard training sources. Freeze next-round panels and
  selection rules before seeing candidate results.

No further C submission sweep or Track 2 kernel work; use C only for a specific
teacher/control hypothesis that benefits A/B. Keep working fallbacks and budget
the last few days for physical-size/offline/evaluator checks, not a last-minute
unverified candidate. Exact next-round arms depend on R50 evidence. Do not alter
the frozen R50 protocol mid-run or treat these requirements as experimental results.

## Research queue after R50 — 5 November 2026

[Wide literature audit](../research/FINAL-AB-LITERATURE-AUDIT-2026-11-05.md):
faithful QTIP learning/YAQA, AQLM/PV or real staged low-bit training, and
larger hard-math teacher data/direct-label exposure remain important omissions.
New WISD/OnQ, CAT-Q/ScaleQ and LLVQ leads have explicit code/size/export caveats.
This is research, not a built round or a promise to run every method. First
establish HMMT parent/source/teacher gaps, then choose a few substantive A/B
experiments using R50 evidence and measured resource costs. Keep independent
hard-contest confirmation and a submission-verification buffer. Do not alter
R50 mid-run or treat a cited method as a completed experiment.

## Current: R50 stronger teacher — built, unmeasured,5 November2026

[R50 executable contract](../../experiments/rounds/r50_stronger_teacher/ROUND.md).
Use the successful B/C representations and functioning A parent, not new cold
starts. Eight matched learning trajectories,128/384-step physical exports,
verified9B solutions,25% canonical anchors,30k training horizon with matched8k
B control, generation-based selection. Reserve new hard MATH confirmation.
Measure the teacher against our adapted4B source rather than assuming it wins.
No inference-time teacher and no test-answer supervision.

[R49 review](../../experiments/rounds/r49_precision_recovery/ANALYSIS.md) supports
out4 as B challenger, complementary C leaders, no new A. Do not describe gain
recovery as full QTIP tuning or close CE based on a KL-selected identity export.
The older plans below are historical, not instructions to rerun them.

Updated **2 November2026**. [R48 reviewed](../../experiments/rounds/r48_canonical_frontier/ANALYSIS.md).
QTIP establishes a B main/GSM/fresh gain; contest is still weak. C has useful
headroom and complementary winners; cold A recipes fail. Prior literature
coverage was incomplete, not exhausted; this is not just benchmark saturation.

## Next: R49 precision/recovery — built, unmeasured

[Executable contract](../../experiments/rounds/r49_precision_recovery/ROUND.md).
16 new configurations: A4/B6/C6,7 controls. Spend QTIP byte headroom on
recurrent outputs/attention/MLP-down; C cross-codec6bit donors, embedding8,
and native GPTAQ4/8. Compare channel-gain recovery on the successful QTIP
representation, including a matched B CE control. Two targeted A precision
upgrades each get one learned recovery attempt, even after a cold screen failure.

Do not spend confirmation tokens on zero-accuracy candidates. Require dev32
correctness/parses, then main/GSM/two contest seeds. Nomination weighs contest
equally to main and GSM; frozen best1A/best2B/best2C plus7 controls get new
reserved1024. Preserve public-TRAIN/exposed/clustered-data caveats and raw
failure mechanisms. No official score extrapolation or novel-algorithm claim.

R48 QTIP was untuned; R49 is our limited diagonal recovery, not its full
published finetuning. YAQA, AWQ, AQLM/PV/VPTQ and full-parameter learning are
still open. If QTIP gain tuning selects identity or hurts generation, close
that recipe, not the learned-representation family. If A remains0, do not
reopen a near-identical cold bit-width sweep without a stronger premise.

## Historical R47→48 plan

As of **26 October2026**, [R47 reviewed](../../experiments/rounds/r47_outcome_learning/ANALYSIS.md):
outcome RL beats harmful canonical CE but both lose to retained parents.
Shortening and lower training loss do not imply mathematical improvement.
Historical scores and checker defects are preserved. No submission/checkpoint.

## Completed R48 — original design below

[Coverage audit](../research/PTQ-COVERAGE-AUDIT-2026-10-25.md) found important
missing faithful controls: QTIP/YAQA, AQLM/PV-Tuning, GPTAQ/Qronos and simple
AWQ/HQQ among others. R24 parity lattice was not QTIP; a GPTQ_V2 file is not
the GPTAQ algorithm. Reopen those families without erasing proxy failures.

[R48 executable contract](../../experiments/rounds/r48_canonical_frontier/ROUND.md):
33 configurations, A6/B14/C13, plus three incumbent replays. Breadth is five
actual compressor cores and two attributed author sources; depth is finer
groups, protected GDN, higher C body precision, longer GPTQ/GPTAQ contexts and
QTIP L12/L16. Four QUASAR recompressions test transfer of learned source weights.
QTIP runs full-Hessian LDLQ/3INST/V1 without fine-tuning; author models are not
our training or controlled same-data reproductions. Reserved fresh1024 and
second-seed contest confirmation follow frozen top2-new-per-band selection.

The old56-slot wish list is historical backlog, not56 implemented algorithms.
AWQ/Qronos/YAQA/EXL3/AQLM/PV/VPTQ and original full-parameter training still
need implementation. No claim that all strategies are exhausted. Current
helpers preserve exact representations and use independent candidate workers;
new standalone packages replace reproducible build caches, not old evidence.

## Completed Round47 — decision and historical plan

[R47](../../experiments/rounds/r47_outcome_learning/ANALYSIS.md) is reviewed:
B final RL500/560,326/400,230/256 versus parent508/342/239;
C508/350/239 versus525/372/248. All four final treatments rejected for promotion.
Keep B matched-CE/C witness-JSD alternatives. A not tested. Below was the plan:
Four arms: B tile and C uniform6, each with matched canonical CE versus
clipped RLOO outcome gradients + trust/solution anchors. Three genuine
packaged-policy refreshes; up to256mixed-outcome questions per band/wave.
Fresh MATH/GSM TRAIN pools, exact numeric rewards, broader completion-token
coverage and withheld256question confirmation. No lengths-as-rewards,
teacher-witness inference context, new quantizer or A retraining. Confirm all
four final models alongside five retained controls. The experiment tests a
different information/objective premise, not another calibration-loss tweak.

## Historical Round46 plan

1. Confirm retained B verified-CE and C witness-JSD on all panels, not another
   dev tie-break. Include C uniform6 as a retained alternative.
2. Reproduce C CE's original seed/order/1024-step learning-rate horizon but
   export step256. R45 validation loss was best there, before sustained drift.
3. Generate actual continuations from failed student prefixes, with blind and
   training-only witness-conditioned teachers. Compare their first attempts
   at equal budget; separately report best-of-two witness yield.
4. Train two pairs: canonical solutions vs accepted continuations on exactly
   the same questions, matched ranks/steps/anchors. Wrong-prefix CE is masked.
   Require64 distinct training repairs after the question-level holdout split.
5. Confirm every eligible contender: main560, GSM400, contest63 twice, plus
   dev176. Reuse compatible R45 controls with provenance; one logical shard
   per model, parallel models across GPUs. Keep failures and paired flips.

This tests the missing information/trajectory premise rather than another
quantizer knob sweep. It does not certify repaired proofs or claim a novel
algorithm. Main/dev are exposed, GSM is family-clustered, and two contest
seeds are not126 independent questions. Preserve A's R44 gain unchanged.

## Historical Round45 plan

1. Compare original Qwen with retained short2500 under current TA-style policy;
   use matched full-vocab6-bit controls for the source-change question.
2. B source embedding/head swap is an **ineligible** diagnostic. Only a >=3dev
   answer gain triggers a charged1536-row training-frequency repair.
3. Two scaled R44 B updates are bounded salvage probes, not a new sweep.
4. Four B/C training arms compare verified-reference CE with privileged witness
   JSD on the same distinct failed training questions and correct-student anchors.
   Require128distinct failures. No wrong-answer CE; full<=16k prefix, not a
   context-free tail. Charge all rank2/16 residuals in the deployed package.
5. Dev-only one nominee/band, paired main/GSM/contest confirmation and repeated
   GSM/contest seeds. Preserve raw labels, failures and actual shard runtime.

R45 completed; its nomination bottleneck and early-CE overfit motivate R46.
The remaining sections preserve decision history, not instructions to rerun it.
Current source inputs and commands are in the R48 ROUND.md.

## Starting point

Research is complete through [R43](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md).
Week08 chose A hidden8, B tile-weight and the exact Week2 nested-tail C model.
[Release status](../operations/MIDSEM-SUBMISSION.md) separates actual runtime
receipts from owner-reported verification and unknown hidden scores.

- **A:** coherent learned low-bit models exist, but accuracy remains far below
  the teacher. Hidden-state transfer has useful GSM evidence. R42 movable
  assignments collapsed; R43 local acceptance avoided collapse but still lost
  mathematical accuracy. Do not repeat those schedules unchanged.
- **B:** physical mixed-precision budgeting works. Tile-weight, KL exchange and
  Week5 protect-down are complementary, with no proven all-panel winner.
  Improvements on MATH500 alone do not establish a contest-math advantage.
- **C:** owner reopens this bucket after reporting classmates' leaderboard10s.
  Replay the known model, add full-vocabulary uniform6-bit compression and
  matched recovery. Leaderboard10 does not imply100% on our benchmarks.

## Round44 decision

Four treatments per bucket: reference-prefix JSD, fixed student-prefix JSD,
refreshed student-prefix JSD, refreshed reverse KL. Use physically charged
merged-BF16 low-rank corrections (A4/B2/C16), same questions/optimizer schedule,
and common reference anchors. Reuse identical first-pass controls. Confirm
up to two nominees per bucket against same-run parents/BF16, including recent
contest math and two GSM seeds with family clustering.

This changes trainable capacity and prefix refresh relative to R42/R43; it
does not claim to invent on-policy distillation or exhaust published methods.
[Evidence and research basis](../research/ROUND44-PREFIX-RECOVERY.md).
Maintain the172-stage run's physical packages, raw failures and learning curves;
checkpoint only after a genuine advance is established, per owner preference.

## Requirements for the next proposal

1. State a materially changed premise and consult the
   [technique retrospective](../research/TECHNIQUE-RETROSPECTIVE.md),
   [cross-domain tree](../research/out-of-the-box.md) and experiment lookup.
2. Specify the causal control, full deployed representation and actual byte
   budget before training. No uncharged masters/adapters/reconstruction assets.
3. Separate objective improvement from free-running mathematical correctness.
   Examine condition preservation, arithmetic, termination and verifier defects.
4. Use matched decoding, paired IDs and appropriate seed/family uncertainty.
   Main560 is exposed; post-hoc diagnostic179 is not a new holdout.
5. Preserve strong alternatives and all failure evidence; no selective rescoring.
   New mechanisms need more than a renamed proxy or another small knob sweep.

The [post-R40 review](../research/POST-R40-GLOBAL-RETROSPECTIVE.md),
[R43 rationale](../research/ROUND43-ACCEPTED-DISCRETE.md) and
[R43 failures](../../experiments/rounds/r43_accepted_discrete/FAILURE-REVIEW.md)
are the starting research material, not evidence that all published methods
have been exhausted.

## Historical decisions

The full previous plan, including every round's changed premises and closure
decisions, is preserved in
[PLAN-THROUGH-MIDSEM.md](../history/PLAN-THROUGH-MIDSEM.md).
Current candidates: [shortlist](../planning/CANDIDATE-SHORTLIST.md).
Storage inventory: [midterm status](../planning/MIDSEMESTER-STATUS.md).
