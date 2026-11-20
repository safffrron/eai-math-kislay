# R42 full question/answer-contract audit

Reviewed all256 rows supplied on22 September2026. Source SHA-256:
`5c6660e6e00d912af85a92467da6131b32f5a37285d3fdc8a0e64ee41328523c`.
The complete per-question ledger, reasons, original questions/answers, and
paired-flip calculations are in [reviewed-question-audit.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/reviewed-question-audit.json).
Reproduce with `python scripts/209_audit_round42_questions.py data/r42/audit256.jsonl`.

This is **post-hoc triage after seeing R42 failure excerpts**, not a blinded
proof audit. All questions were read for answer-type compatibility and missing
premises. The179 unflagged questions are **not independently gold-certified**.
The original scores, parser, labels and archived evidence remain unchanged.

## Findings

77 questions need quarantine or review:31 answer-type mismatches,21 missing
premises,9 ambiguities,6 mathematical-review cases,5 nonunique-answer requests,
2 contradictory statements,2 suspect labels with counterexamples, and1 question
that prints its answer. These categories do not mean all77 mathematical claims
are false: many are valid questions paired with an unsuitable scalar label.

Examples requiring no model-response interpretation:

- `deepmath:4699`: the constant function f(x)=e+1 satisfies the condition, but
  does not give the reference f(log2)=3. The stated premises do not force gold.
- `deepmath:13936`: lim exp(At) is not universally zero. A=0 gives identity;
  A=I diverges. Matrix stability was omitted.
- Row58: f(0)=0 and f(x)f(1-x)=exp(x²-x) contradict each other at x=0.
- `deepmath:83038`: cubic-cellulation equations fix four12-gons, not eight
  hexagons: with h hexagons and d12-gons, Euler characteristic equals −d.
- `deepmath:43656`,11506,36171: questions ask *whether* a quantity is zero;
  correct “yes” plus proof can fail a numeric-zero comparison.
- Row59: zero for the integral of 1/(2sinh x) requires a principal value;
  ordinary improper integration across its singularity does not converge.

## Does this overturn R42?

No. It weakens the claimed B audit regression and leaves the A damage clear.
The table sums paired net wins over the two seeds on the same questions;
the358 responses are **179 question clusters, not358 independent examples**.

| Candidate vs its A/B parent | Original net /512 responses | Unflagged net /358 | Unflagged mean delta |
|---|---:|---:|---:|
| A hidden8 |+6|+2|+0.56pp|
| A fixed |−46|−30|−8.38pp|
| A fixed+constraint |−26|−12|−3.35pp|
| A movable |−197|−126|−35.20pp|
| A movable+constraint |−206|−128|−35.75pp|
| B whole-weight |−14|−2|−0.56pp|
| B tile-weight |−9|−6|−1.68pp|
| B tile-activation |−16|−7|−1.96pp|
| Oversize x_gdn |−7|+1|+0.28pp|

12 of B whole-weight's14 net losses occur on flagged questions. This is grounds
for independent confirmation, **not selective rescoring into a winner**. Its
515/560 main result remains the strongest size-eligible B result in the matched
R42 panel; the exposed main test alone still does not establish superiority.

R43 keeps the unflagged subset only as a labelled diagnostic and introduces
an external GSM-Symbolic base/P2 transfer panel. No audit example, edited label,
GSM question, or solution enters R43 training or transaction acceptance.
