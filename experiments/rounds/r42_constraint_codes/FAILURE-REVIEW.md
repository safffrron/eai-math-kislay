# Round 42 failure review

22 September2026. Based on supplied head/tail and paired excerpts, not complete
responses. [Selected originals](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r42_constraint_codes/reviewed-failure-excerpts.json) retain exact
IDs, questions and model outputs. Examples are stratified samples of recorded
errors/wins; no prevalence estimate or scorer adjustment follows from them.

## A: mathematical state is still unreliable

- **Parent / formal `constraint42:8770f4bc57aa38100d5d`:**14 balls,3 marked,
  draw2 without replacement. Model knows the combination ratio but writes
  14×13/2=65, choosing3/65 rather than3/91. It explicitly considers and rejects
  the correct3/91 earlier in the supplied tail. Longer reflection does not
  preserve a correct intermediate.
- **Constraint / formal `constraint42:4b4fdfcc201720e24c2d`:** two operations
  17t+43 then10s−17 give2113. Correct inversion gives10. Model dismisses the
  second operation as extraneous, and chooses120, also miscomputing its
  proposed first equation. `constraint42:a75fb1d62460bbfc96fa` similarly gives83
  instead of26 by dropping the second operation. This looks like applying the
  trained one-equation template to an unseen composition; it is not proof of
  the causal mechanism without a matched curriculum control.
- **Constraint / formal `constraint42:e445c1932c973ca7aeed`:**26 balls,7 marked;
  answer21/325 becomes21/325000. The inspected tail supports corrupted arithmetic
  or final-number emission, not a verifier equivalence issue.
- **Constraint / `math500:84`:** derives a=−3,b=2 and verifies polynomial
  coefficients, then writes −3+2=1. Correct answer−1. Verified-looking long
  solutions can fail at the last elementary arithmetic step.
- **Constraint / `math500:269`:** arranging two medals of each of two types
  should give6. The 32k tail repeats “HMmm”. Truncation here is degeneracy,
  not an indication the model simply needs a higher cap.
- **Movable / `math500:142`:** the seating question becomes unrelated talk
  about constants, then thousands of zeros. Movable+constraint `math500:346`
  rewrites the cube-root problem into malformed expressions and answers8/4;
  `math500:277` cannot preserve the already simplest expression sqrt(53).
  These are broad capability collapses, not a few difficult competition tasks.

Main parent:286 finished parsed errors,52 wrong truncations, no unparsed errors.
Fixed+constraint:240 finished parsed errors,95 wrong truncations,3 unparsed;
same222 correct. The error mix shifted toward nontermination, not simply more
correct answers. Movable has363 wrong truncations/148 finished-wrong/48 unparsed;
movable+constraint496/49/14. Some truncated answers are scored correct; taxonomy
counts cover wrong outputs only.

## B: genuine improvements and regressions coexist

- **Whole-weight loses `math500:475`:** four ordinary faces have total mass2/3,
  leaving1/3 for the special opposite pair. It instead sets their sum to2/3,
  then makes a further discriminant error and returns13 rather than29. Week5
  derives29 correctly. This is probability-mass/constraint preservation damage.
- **Loses `math500:168`:** interprets a3×n grid of points as3×n cells, returning8
  instead of19. Week5 keeps the correct two-unit vertical extent.
- **Wins `math500:74`:** Week5's tail degenerates into repeated escaped newlines;
  whole-weight uses sec=1/cos and1−sin²=cos² to return cot(x). This is a real
  inspected gain rather than an obvious equivalent-answer scoring disagreement.
- **Wins `math500:246`:** whole gives8 meals, Week5 gives12. Both discuss an
  imagined garbling of the clean word “Twelve” in the attached question.
  The correct answer is8, but a win is not proof of a clean reasoning trace.
  Input-embedding reconstruction versus model hallucination cannot be separated
  from these output excerpts; do not assert tokenizer corruption as established.

## Evaluation noise is real and must be handled separately

Whole-weight seed4230 has these recorded misses:

- `deepmath:43656`: asks whether the intersection of the stated polynomial
  ideals is zero. The output correctly explains zero intersection and boxes
  **Yes**; numeric gold is **0**. Semantic answer-format mismatch.
- `deepmath:11506`: asks whether an integral involving sqrt(f) converges to0.
  Model proves it using Cauchy–Schwarz and vanishing nonnegative-integral tails,
  then boxes **Yes**; gold **0**. Correct response to the question, frozen
  numeric scorer failure.
- `deepmath:36171`: asks whether a ratio converges to zero; model answers
  **Yes**, gold **0**. Same format risk; this review does not independently
  prove the enumerative theorem or settle labelled/unlabelled ambiguity.
- `deepmath:35037` (paired seed4220): reversible compression “rate” is undefined
  between retained-size fraction1 and saved-size fraction0. Week5 picks1,
  whole picks0. Both invoke information conservation. This is not a clean
  case for attributing a paired loss to mathematical damage.
- `deepmath:32644` asserts equal lengths “due to cyclic nature” in a geometry
  problem. Concyclicity alone does not imply those lengths equal. Responses
  introduce unsupported identities. Treat as a question-review flag, not a
  confidently corrected label based solely on these excerpts.
- BF16 formal `constraint42:985fc892210b6a72b7af`: reaches t=33 correctly but
  omits a final boxed answer. Its one formal miss is an output-protocol failure,
  not a failed inversion; frozen score remains127/128, not manually promoted.

These cases expose a limitation of filtering on *answer shape* rather than
*question/answer semantics*. They do not justify adding “Yes means0” to the
scorer, changing official evaluation, or selectively awarding favorable points.
For a systematic rate and any new clean-panel re-evaluation, obtain the entire
`data/r42/audit256.jsonl` and full generations, label question validity before
viewing model identity/outcomes, and replay every comparison on the same panel.
Keep R42's original scores for reproducibility.
