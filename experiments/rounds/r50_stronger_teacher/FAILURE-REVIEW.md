# Round 50 — checked failure examples

Reviewed8 November2026 from the supplied failure JSON. The original file has
691 excerpts across89 panels; each panel supplies at most eight wrong answers.
The [selected19 excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/reviewed-failure-excerpts.json) retain question IDs,
reference answers, predictions, output prefixes/suffixes and Pandu raw-file
paths. Long outputs are excerpts, not full reasoning traces. No frequencies
below are inferred from this nonrandom sample. Frozen checker scores remain
unchanged; this is analysis, not test-derived training data.

## Genuine errors introduced or exposed by training

### Arithmetic after a correct formula

`r50:math:prealgebra:1010`: ten numbers average85; remove70 and76.
The new average is `(10*85 -70 -76)/8 =704/8 =88`.

- B canonical384 writes the right formula but answers89.375.
- C uniform teacher384 answers78.25.
- A teacher128 counts nine remaining numbers and answers78.4.

These are arithmetic/count errors, not missing boxes or an answer-equivalence
problem. Training failed to preserve even easier prerequisite skills.

### Dropping a constraint or changing the problem

`r50:math:algebra:353`: if the domain of `f` is[-8,4], then the domain of
`f(-2x)` satisfies `-8 <= -2x <=4`, hence `-2 <=x <=4`.
B canonical384 predicts[-2,2], losing the correct upper endpoint.

`r50:math:algebra:1584`: the locus
`x^2 -14x +3y +70 =21 +11y -y^2` becomes
`(x-7)^2 +(y-4)^2 =16`. The line `y=x-3` passes through its centre, so the
requested half-disc area is `8*pi`. B teacher30k384 drops the `y^2` term,
treats the boundary as a parabola, and ends at0. This is a substantive
transcription/algebra error. More tokens cannot rescue a solution to the
wrong equation unless the model learns to check the original constraints.

`gsm43:main:41:3`: two orange objects, eight times as many green objects,
33 total. Green16 and white15. B canonical384 instead uses `2 +8*8 =66`
and returns33. The answer is fluently stated but the multiplicative relation
was not respected.

### Unsupported geometric equalities

`hmmt_feb26:28`, C teacher30k384: the trace goes from a valid equal-tangent
fact `IE=IF` to unjustified `IB=IC`, then a contradiction of the form
`5+AI=7+AI`, and nevertheless asserts a numeric answer. This is not evidence
that the geometry was solved but the parser failed.

The retained B parent fails the same problem differently: it uses the full
32,000-token allowance, repeatedly restarting geometric approaches, and has
no completed answer. At the panel level,40 of its50 wrong contest responses
truncate. A useful improvement must turn such searches into correct solutions
within the allowed budget, not merely force a premature numeric answer.

### More thinking without reliable reasoning

`hmmt_feb26:6`, A teacher30k128: a32,000-token failure with changing
constraints and unsuccessful algebra. The parent also has a wrong response
on this question. At panel level the teacher arm has66 truncated wrong
contest responses and0 correct, versus13 truncated wrong and3 correct for
the parent. A's problem is not simply an output budget below30k.

### Correct local work, wrong global conclusion in a retained control

`r50:math:number_theory:116`, C QTIP fresh: Lucas numbers modulo8.
The trace correctly lists residues
`1,3,4,7,3,2,5,7,4,3,7,2,1,3` and notices that the pair at indices13/14
matches1/2. It calls the period13 rather than `13-1=12`.
Thus it uses `100 mod13=9` and answers4; the correct residue is
`L_100 = L_4 (mod8) =7` because `100 mod12=4`.

This illustrates a precise target for better reasoning: verify the inference
connecting correct intermediate work to the final result. Length and confident
self-checking did not catch the off-by-one error.

## Five answer-equivalence false negatives in C-QTIP fresh excerpts

These are five of the **eight supplied excerpts**, not five of every failure
in the round. They are mathematically correct final answers under the question
semantics, although some traces contain incidental imprecise prose. We do
not certify every intermediate line or revise the published246/256 score.

| Question ID suffix | Reference | Model answer | Check |
|---|---|---|---|
| counting_and_probability:484 | `0.56 = 56%` | `56` | Question asks for a percent; explanation explicitly states56% |
| intermediate_algebra:62 | `[8,infinity)` | `x >=8` | Same solution set |
| intermediate_algebra:637 | Real line excluding `-4/3` in interval notation | `k != -4/3` | Same allowed parameters |
| intermediate_algebra:242 | `(3/4,infinity)` | `p >3/4` | Same allowed parameters |
| counting_and_probability:582 | `0.20` | `C` | Prompt explicitly requests the letter; option C is0.20 |

Independent checks:

1. Picnic probability: `.4*.2 + .6*.8 = .56 =56%`. The output explains this
   and boxes56, complying with the requested percentage unit. Other retained
   models also have this question marked wrong despite correct percentage text.
2. Radical equation: put `u=sqrt(x-4)>0`. It reduces to
   `|u-2|+2=u`, equivalent to `u>=2`, or `x>=8`.
3. Self-inverse Möbius map `(2x+3)/(kx-2)`: solving for the inverse gives
   the same expression whenever its determinant `-4-3k` is nonzero. Exclude
   only `k=-4/3`; at that value the function is constant and not invertible.
4. Reciprocal quartic: divide by `x^2`, put `y=x+1/x`, giving
   `y^2+2py-1=0`. The negative root `-p-sqrt(p^2+1)` must be below-2 for
   two distinct negative roots of the original equation, equivalent to
   `p>3/4`. Equality gives only the repeated root `x=-1`.
5. Moving objects: they can meet after six steps. Total rightward steps of A
   plus leftward steps of B must equal5, with probability
   `C(12,5)/2^12 =99/512`, closest to0.20. The question specifically says
   “Type the letter that corresponds to your answer”; C is correct.

This warrants a **uniform, problem-aware offline audit**, not permissively
accepting arbitrary percentages/letters/inequalities or manually boosting
one preferred candidate. Keep strict algebra and unit semantics; distinguish
reference defects from model errors. The supplied samples do not support a
complete corrected ranking or an official-score prediction.

## Research implications

- The large R50 regression is genuine; several checker defects do not account
  for losing188 previously solved fresh questions with zero gains in B8k.
- Easier MATH accuracy is partly limited by grading conventions for retained
  models. HMMT-level reasoning still has substantial real headroom.
- Shorter answers, valid boxes and low CE are diagnostics, not substitutes for
  correct complete reasoning. Preserve the parent's arithmetic/constraint
  following while learning from genuinely useful harder demonstrations.
- The next useful evidence is full-size train/export/runtime agreement and
  early generation quality, followed by explicit HMMT confirmation of the
  new representation/data premise. Do not tune on these inspected failures.
