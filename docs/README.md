# Project documentation

This directory contains durable human-readable project state. Raw logs,
generations, expanded restores, and model artifacts remain machine-local; a
tracked `ROUND.md`, `archived-summary.json`, checkpoint, or weekly freeze is the
source of truth.

## Navigation

Current: [mid-semester pause and cleanup](planning/MIDSEMESTER-STATUS.md),
4 October2026. [R43 analysis](../experiments/rounds/r43_accepted_discrete/ANALYSIS.md)
and [failure review](../experiments/rounds/r43_accepted_discrete/FAILURE-REVIEW.md)
record65 runs/19,617 responses. Retained A hidden8 gains fresh GSM transfer;
B tile/KL are eligible complementary contenders, not a proven global frontier.
No next round or submission until the TA contract is reviewed.
[Completed R43 design](../experiments/rounds/r43_accepted_discrete/ROUND.md),
six treatments/117 scheduled stages; [research rationale](research/ROUND43-ACCEPTED-DISCRETE.md).
[R42 question audit](../experiments/rounds/r42_constraint_codes/QUESTION-AUDIT.md)
reviews all256 rows, flags77, and preserves every historical score.

Previous: [R42 completed analysis](../experiments/rounds/r42_constraint_codes/ANALYSIS.md),
121 stages/102.3h. B whole-weight fits20% and scores515/560, but fresh audit
favors Week5. A code updates collapse; fixed+constraint fails to improve its
parent overall. [Failure review](../experiments/rounds/r42_constraint_codes/FAILURE-REVIEW.md)
identifies condition/arithmetic damage and question/answer semantic mismatches.
Exact evidence/selected excerpts archived; no upload or narrative checkpoint.
Earlier [R41 analysis](../experiments/rounds/r41_solution_transfer/ANALYSIS.md)
and raw-evidence review remain available with their original Omni population.

Previous review: [Round 40](../experiments/rounds/r40_assignment_data_frontier/ROUND.md),
eight completed training arms/49 evaluations. A solution-CE38.83% and hidden
KD35.33% beat the matched parent22.17% on fresh numeric DeepMath; B unchanged.
New packages require current TA-size measurement. Supplied failures are
[reviewed](../experiments/rounds/r40_assignment_data_frontier/FAILURE-REVIEW.md).
[R1–40 global retrospective](research/POST-R40-GLOBAL-RETROSPECTIVE.md) identifies
the productive learned-A direction and remaining data/objective limitations.
Completed suite: [Round 41](../experiments/rounds/r41_solution_transfer/ROUND.md),
six learning arms, actual-size audits and independent transfer.
No new narrative checkpoint.

- [Midsem release commands/status](operations/MIDSEM-SUBMISSION.md): selected
  A/B packages (owner reports verification success), exact Week2 C repack,
  offline releases and unmodified Week08 official verification. C remains pending.
- [AI-generated internal technical reference](research/MIDSEM-TECHNICAL-REFERENCE.tex):
  five method families per bucket, measured tables and prospective Track2
  applicability. **Not the no-AI assessed report; do not submit or paraphrase
  it into that report without instructor permission.**
- [`HANDOFF.md`](HANDOFF.md): current factual handoff and retained frontier.
- [Week 5 submission compatibility](operations/WEEK05-SUBMISSION-COMPATIBILITY.md):
  new TA entrypoints, offline reconstruction, text-only size accounting and
  serving-policy differences; A R39 long-KD/B budget protect-down uploaded and
  official sample verified. AutoRound-200 was size-rejected; form receipt is
  not confirmed. The submission files remain frozen.
- [Candidate shortlist](planning/CANDIDATE-SHORTLIST.md): per-bucket top-model
  watchlists, evaluation contexts, reserves/trial alternatives and submissions;
  maintained after every round, without padding lists or mixing policies.
- [`checkpoints/`](checkpoints/): frozen research checkpoints 1–17.
- [`weekly/`](weekly/): immutable Week-1 and Week-2 submission records.
- [`planning/`](planning/): the current experiment plan and decision log, plus
  the historical Week-3 closure campaign (Week 3 had no submission).
- [`research/`](research/): technique retrospective, cross-domain tree, and the
  [2026-08-23 frontier survey](research/FRONTIER-SURVEY-2026-08-23.md) plus the
  [Round-32 OPD reliability survey](research/OPD-RELIABILITY-SURVEY-2026-08-27.md)
  and [Round-33 outcome-preference survey](research/OUTCOME-PREFERENCE-SURVEY-2026-08-27.md).
  The [Week-4 frontier survey](research/WEEK4-FRONTIER-SURVEY-2026-08-31.md)
  explains Round 34's explicit HF-weight denominator and precision reinvestment,
  while keeping corrected large-population learning open.
  The [paired-state survey](research/PAIRED-STATE-SURVEY-2026-08-31.md)
  motivates Round 35 and distinguishes canonical methods, new project
  hypotheses and genuine algorithmic novelty claims.
  The [Qwen3.5 architecture delta](research/QWEN35-ROUND36-ARCHITECTURE-NOTE.md)
  records the recurrent/full-attention consequence used by Round 36, and the
  [Round-35 frontier diagnosis](research/ROUND35-FRONTIER-DIAGNOSIS-2026-09-01.md)
  covers saturation, failures and the changed-premise research queue.
  The [post-Round-36 frontier audit](research/POST-R36-FRONTIER-AUDIT-2026-09-03.md)
  distinguishes local saturation from a universal SOTA claim, resolves the
  outer-ZIP question, and specifies the lookahead/GDN/HART-Q research ladder.
  The [Round-37 construction audit](research/ROUND37-CONSTRUCTION-AUDIT-2026-09-07.md)
  documents the cache-backward fix, exact-token training, matched controls,
  BF16 merge diagnostics and hard-first replicated selection in revision 2.
  The [Round-38 research decision](research/ROUND38-LEARNED-REPRESENTATION.md)
  motivates actual-weight A learning and sufficiently populated matched B
  repair, with published precedents and explicit novelty limitations.
- [`operations/`](operations/): naming, retention, and workspace conventions.
- `generated/`: ignored reproducible views produced from tracked records and
  topology (`RESULTS.md` and `EXPERIMENTS.md`).

## Rebuild generated views

From the repository root:

```bash
python scripts/results.py
python scripts/render_tree.py
python scripts/render_out_of_box.py
```

Before adding a candidate or calling a premise new, search all durable layers:

```bash
python scripts/experiment_lookup.py "name or mechanism"
```

The command covers exact records, method-tree decisions, round archives, round
briefs, and checkpoints. Closed matches require an explicit changed premise;
exact configurations must not be repeated accidentally.

Latest review: [Round 38](../experiments/rounds/r38_learned_representation/ROUND.md)
completed. Direct A is a 900.751 MB nonzero feasibility lead (13/100 gate,
29/300 fresh audit, 84% truncation). Existing x_gdn confirms +18/300 over R34
on both fresh Omni audit seeds; R34 retains the Qwen-policy edge. B repair
did not train (36 matched pairs versus 128 required). The
[reviewed metrics](../experiments/rounds/r38_learned_representation/reviewed-evidence.json)
are searchable by the experiment lookup. No new narrative checkpoint or
submission was created. Supplied [failure excerpts](../experiments/rounds/r38_learned_representation/FAILURE-REVIEW.md)
are now reviewed: constraint/algebra failures coexist with verifier false
negatives and malformed prompts. Full trajectories remain on Pandu; frozen
scores are unchanged pending a uniform scoring/data audit.

Current frozen state: [Checkpoint 17](checkpoints/CHECKPOINT-17.md) records
Round 36. [Round 37](../experiments/rounds/r37_hart_checkpoint/ROUND.md) is complete:
x_gdn gains +27/+16 RIMO and +6/+4 contest answers across seeds under neutral T1,
but misses the secondary-policy safety margin. Keep it alongside R34 as a
policy-conditional hard-math challenger. The recovery ladder was underpowered
with nine distinct failed training examples. No new narrative checkpoint or
submission was made. [Reviewed metrics](../experiments/rounds/r37_hart_checkpoint/reviewed-evidence.json)
are indexed by the experiment lookup without colliding with server output files.
The prior nominated early-depth graft scores
129/335 versus R34's 149/335 on post-nomination RIMO, losing 20 paired answers
(`p=.01193`) through substantially worse termination. The full
[Round-36 analysis](../experiments/rounds/r36_policy_architecture_frontier/ROUND.md)
also records the three-policy matrix, historical recheck and the untested
fresh-audit boundary around the neutral-T1 `x_gdn` result.

The first two outputs are intentionally ignored because GPU and local machines
can regenerate them independently. The cross-domain tree is tracked because it
contains the maintained research topology.
