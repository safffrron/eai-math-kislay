# Research plan — post-midterm

Updated **21 October 2026**. [R44 reviewed](../../experiments/rounds/r44_prefix_recovery/ANALYSIS.md):
A offline-JSD advances; no broad B/C improvement. The owner authorized
[Round45](../../experiments/rounds/r45_verified_repair/ROUND.md), now built but
unmeasured. No submission or checkpoint implied.

## Active Round45 plan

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

The remaining sections preserve the R44 decision history, not instructions to
rerun it. Current source inputs and commands are in the R45 ROUND.md.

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
Current candidates: [shortlist](CANDIDATE-SHORTLIST.md).
Storage inventory: [midterm status](MIDSEMESTER-STATUS.md).
