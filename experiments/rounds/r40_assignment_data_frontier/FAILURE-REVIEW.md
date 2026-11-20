# R40 failure review — mathematical errors, source defects and stopping

Reviewed15 September2026. Headline grades remain frozen. Sources are the user's
49-run `failure-examples.json`, its hash in
[reviewed-response-metrics.json](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r40_assignment_data_frontier/reviewed-response-metrics.json), and retained
[selected excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r40_assignment_data_frontier/reviewed-failure-excerpts.json). These are stratified heads
and tails, not complete trajectories or a random prevalence sample. The review
does not infer a failure mechanism for every response from a few examples.

## Genuine errors survive improved termination

The new A CE model emits233 verifier-correct responses across two300-question
seeds versus133 for its parent. Nevertheless,284 are parsed finished wrong,
16 unparsed finished, and67 wrong truncated. One of233 correct responses also
hit the cap. This is not a near-saturated reasoning benchmark.

| Example / new A CE | Observed error | Independent check / implication |
|---|---|---|
| `deepmath:2255`, seed4010 | Answers13; sets z=0, drops the32-distance term and asserts all distances increase away from zero | Rotate by e^(-ix) and project onto the real line. A median of0,1,5,7,32 minimizes absolute distances: z=5e^(ix), value5+4+0+2+27=38. This is constraint/term loss, not parsing. |
| `deepmath:62068`, seed4020 | Wiener-process quadratic moment answered36, assuming cross terms vanish | Cov(X_s,X_t)=min(s,t). Diagonal36 plus cross terms4+6+24 yields70. Independent increments do not imply independent process values. |
| `deepmath:9792`, seed4020 | Chooses option3 instead of2 after swapping V2 and V3 | The prompt explicitly maps V1 to negative discriminant, V2 to zero, V3 to positive. Strict-sign preimages of a continuous discriminant are open. An elementary label-binding failure. |
| `deepmath:65208`, seed4010 | Replaces integral interval[-1,2021] with a symmetric one and asserts cancellation | The written conclusion does not follow from symmetry on a different interval. This review diagnoses that invalid step; it does not independently certify the gold functional-equation solution. |

More tokens alone do not correct these: the median example uses30,142 tokens,
Brownian example7,526 and PDE example9,919. A coherent boxed ending is not a
certificate that constraints survived the reasoning chain. Conversely, R40's
130 new successes include19 previously finished wrong answers; the improvement
is not exclusively a formatting/termination effect.

## A correct final label can conceal a bad proof

`deepmath:40762` asks for a Sylow-subgroup multiple-choice index. New A returns
the accepted option4, while justifying1225 as the sum of1 through50, which is
actually1275. The prompt also gives a suspect total group order. Regardless of
the accepted index, this excerpt cannot be used as verified reasoning data.
Answer checking verifies the output label, not every generated step.

This matters for R40's “verified complete solution” CE. The training filter
checks answer/termination/length, not proof validity. A good next training
population must not amplify answer-correct but internally contradictory traces.
The audit cases themselves are excluded from future training.

## Source and verifier defects, without favorable rescoring

- `deepmath:12180` asks whether a specified limit holds. New A says boxed“Yes”,
  whereas gold is1; the reference's numeric1 wins. This is an answer-format
  ambiguity, not automatically a mathematical failure. Do not globally map
  Yes to1: the dataset mixes yes/no, numeric values and option numbers. The
  supplied A proof is also speculative, so equivalence of labels alone does
  not certify its reasoning.
- `deepmath:60931` asks convergence of(f_m) in(X,d1) without defining any of
  them. A unique numeric limit0 cannot be inferred from that question. A
  reference may receive credit by inventing omitted definitions.
- `deepmath:49102` literally includes `\\boxed{4}` in its question. The gold
  answer is exposed in the input. Excluding train/audit ID duplicates does
  not detect this kind of source defect.
- `deepmath:14895` asks det(ab^T+11^T) without restricting n. Rank≤2 gives0
  for n≥3, but n=1 gives a1*b1+1 and n=2 gives(a1−a2)(b1−b2). A piecewise
  correct reference loses against gold0 while a candidate boxes0. This is a
  scoring/statement limitation, not proof of better mathematics.
- `deepmath:26235` has inner limit (sin x)^x/3 wherever real-defined. Along
  x=pi/2+2k*pi it is1/3; along x=2k*pi it is0. Thus even restricting to
  nonnegative sine, the outer real limit does not exist. Gold0 and the model's
  instruction to ignore the peaks are not a valid ordinary-limit solution.
- `deepmath:3285` includes a reference with a backspace character before
  `oxed{1}` and predicted=None, while the candidate writes a proper box. This
  is a formatting-sensitive flip, not automatically a reasoning improvement.

These examples establish that the source/scorer is imperfect. They do **not**
estimate its defect rate, invalidate all paired gains, or justify cherry-picked
score corrections. A future benchmark-quality pass must apply fixed rules to
all questions without knowing which model benefits. Preserve the original
300-question results and publish a separately versioned clean population.

## Unparsed early endings and repeated token lengths

Some excerpts end at exactly52 tokens (e.g. A CE seed4020 `deepmath:19643`,
`49102`); others stop abruptly at30,448 tokens before the32,768 cap (e.g.
seed4010 `90497`). They are marked finished but unparsed. “Finished” here only
means the backend did not report `finish_reason == length`; it does not mean
a final answer was produced.

Code inspection of `vllm_backend.generate_vllm` finds per-request token length
and per-request finish status, not a reused batch-level token count. The
collector copies those row fields and all aggregate taxonomy identities pass.
The excerpts alone cannot distinguish sampled early stop tokens from another
non-length stop reason; they omit the raw finish/stop reason. Repeated lengths
are a diagnostic flag, not evidence that questions were skipped or that the
whole run must be repeated. Retained `generated_token_ids` can check the last
tokens for these cases; future collection should retain finish/stop reasons
explicitly. No backend behavior or historical results were changed here.

## Interpretation and next evidence

The supplied files are sufficient to record completion, comparative accuracy,
training mechanisms, size status and the bounded A gain. No more evidence is
required to finish this review. If investigating short stops next, retrieve the
raw generation rows for the above IDs (including token IDs) and their shard
logs—not another whole-round run. Full trajectories are needed for locating
the first divergence; head/tail excerpts cannot establish that location.

The next scientific target is preserving problem constraints and correct
solution structure **while keeping** the new termination improvement. Evidence
for a paper would need a controlled new mechanism, independently audited
generalization and exact current-budget baselines—not just a higher label score
on this noisy, now-exposed population.
