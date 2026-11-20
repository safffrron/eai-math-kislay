# R41 response review — correctness, not just completion

17 September 2026. The owner supplied exact `evidence.json` and
`failure-examples.json` after the terminal review. No rerun is required.

## Evidence and scope

- [Exact evidence archive](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r41_solution_transfer/reviewed-evidence.json): all 53 run summaries,
  paired flip IDs, training histories, package reports and nomination receipt.
- [Independent numerical review](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r41_solution_transfer/reviewed-response-metrics.json): source
  SHA256s, count reconciliation, question-cluster bootstrap and arithmetic checks.
- [Selected failure excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r41_solution_transfer/reviewed-failure-excerpts.json): 12 concrete cases
  retained with problem, response excerpts and reference provenance.

The supplied failure file contains 423 stratified individual excerpts and 249
paired excerpt records, **not all full trajectories**. Aggregate categories
cover all 15,708 responses; mathematical diagnoses below concern inspected
examples, not estimated population frequencies. Exact generated-token total is
175,579,555. All 53 category totals and all paired count differences reconcile.
Nominees are confirmed: A hidden8/CE16, B uniform/balanced.

Independent 100,000-resample question bootstraps reproduce the substantive
conclusion: every new-arm audit interval crosses zero. Sampling differs from
the collector's 50,000 multinomial draws; some endpoints differ by 0.25pp.
Two seeds share 200 questions, not 400 independent questions. Full source ID
matching and model-file SHA256s cannot be independently verified from summaries;
the package hashes and exact-roundtrip checks are reported runtime evidence.

## Most wrong answers now finish

Same main560, full vocabulary, TA-style T1/32000, BF16 restored evaluation:

| Model | Correct | Finished wrong, parsed | Unparsed wrong | Wrong at budget |
|---|---:|---:|---:|---:|
| R39 parent |211|143|2|204|
| R40 CE |232|272|0|56|
| R41 hidden8 |231|266|1|62|
| Week5 B |505|47|1|7|
| x_gdn |512|47|0|1|
| R41 B uniform |492|65|0|3|
| R41 B balanced |498|60|0|2|
| short2500 BF16 teacher |526|27|0|7|

R39 has one correct-but-truncated response; B balanced also has one. They
are counted as correct, not in the wrong-at-budget column.

R40 CE has **272/328 =82.9% of errors in finished parsed answers**. Even
magically fixing every one of its 56 truncated failures would yield only
288/560=51.43%, far below the BF16 teacher's93.93%. More output tokens cannot
be the main A strategy. B training cuts wrong truncations7→3/2 but increases
finished wrong47→65/60. Shorter, more confidently completed work can be worse.

## Concrete mathematical mechanisms

These are falsifiable examples rather than deductions from aggregate loss.
The benchmark grades remain unchanged; none of these examples becomes training
data or a template for targeted benchmark near-duplicates.

| Run / ID | Observed failure | Independent check |
|---|---|---|
| R40 CE / math500:119 | Changes signs and drops terms while supposedly only inserting parentheses; outputs−2. | `1+2+3-(4+5+6)=-9`. The positive prefix cannot be negated by the only minus sign; this is the minimum. |
| R40 CE / math500:92 | Recognizes binomial reasoning but changes failure probability4/5→3/5, multiplies35×27 as935 and makes invalid simplifications. | `C(7,4)(1/5)^4(4/5)^3=448/15625`. |
| R40 CE / math500:450 | Starts with appropriate modular reasoning, then loops through false arithmetic, including532−500=332. | Solutions in1…100 are39,89; requested average64. |
| A CE16 / deepmath:54531 | Loses signs/variables in a nonzero-solution linear-system argument, introducing an absent `d`; reaches budget. | Determinant is `1-a²-b²-c²-2abc=0`, so answer1. |
| Week5 B / math500:242 | Correctly derives compound-interest expression but evaluates the power incorrectly. | `24000×1.01^30=32348.373967…`, rounds32348, not32322. |
| Week5 B / aime25:14 | Treats divisibility by3 as sufficient and ignores the remaining cubic congruence. | `(3,3,3)` already refutes sufficiency. Residue-frequency enumeration gives885735 triples, remainder735. |
| Week5 B / math500:473 | Reads four grid lines as four cells, constructs a4×4 magic square and invents invariants. | Asymptote describes3×3. Top sum2n+1 equals middle3n−6, hence n=7. |
| B uniform / aime25:15, lost | Replaces given **DG=30** with **EG=30**, then rounds an unjustified radical to579. Parent is correct. | CoordinatesB18,C26,D40,E57; G has x58, height24, area468. |
| B uniform / aime25:21, lost | Correctly counts favourable subsets but incorrectly conditions the sample space on nonempty subsets. Parent is correct. | Probability27904/32768=109/128, requested237; empty subset is simply unfavourable. |
| B uniform / hmmt_feb25:5, lost | Abandons a fractional answer because it assumes a contest must expect an integer, guesses0. | Problem explicitly requests a ratio; parent returns accepted1311/2017. This diagnosis needs no claim that every intermediate parent step is valid. |

Input quality is a separate category: math500:400 refers to a geometry figure
without supplying an image or Asymptote in the received problem. That is a
missing-input risk, unlike math500:473 whose full diagram code is present.
Do not excuse all diagram failures as missing data, or infer hallucinated
typos in responses were present in the supplied prompt. Uniformly review any
new evaluation set before seeing model outcomes; do not selectively remove
questions to improve scores.

## Capabilities are moving, not simply disappearing

Hidden8 loses70 of R40 CE's correct main answers and gains69. Their oracle
union is301/560=53.75%, intersection162. Week5 B and balanced have union522/560
=93.21%; balanced gains17 but loses24. Week5 B and x_gdn also have union522,
gaining17/losing10 relative to Week5.

These unions are **not measured ensemble scores**, deployable single-model
accuracies, or proof of stable specialist skills. They use correctness labels
unavailable at inference and double model/sampling resources. At T1, part of
the complementarity may be sampling noise. First compare two independent
rollouts of the same parent on training-only questions. If different models
add coverage beyond that control, consolidate their verifier-correct training
solutions into one charged model; do not deploy an oversized ensemble or
distill exposed evaluation answers.

## Diagnosis and decision

1. **Not A saturation:** teacher93.5% versus A55% on matched audit. Basic
   arithmetic, premise binding and logical validity remain badly damaged.
2. **Not merely too few B failures:**506 hard training IDs exist. The new
   objective improves teacher-forced validation while losing generation.
3. **Not exhaustion of QAT or outcome learning:** R41 updates centroids at
   fixed assignments; B updates rank2 factors. R40 rotating-master treatment
   barely changed MLP/GDN codes; R33 preference training had one usable pair.
4. **Do not equate the small hidden/relational loss with preserved reasoning.**
   Final-vector geometry and token imitation are not checks of the equations
   or givens a solution must obey.

Keep R40 CE as default next A candidate, hidden8/hiddenKD as alternatives, and
Week5 B as strongest eligible main reference. x_gdn needs68,857,816B removed
before it can compete at20%. Official Week5 A's0 remains unexplained: obtain
TA feedback and compare representative evaluation under their actual runtime;
the earlier2-question official smoke is not an accuracy validation. No uploads,
new round or narrative checkpoint were performed in this review.

The forward decision is recorded in the
[post-R41 strategy](../../../docs/research/POST-R41-FRONTIER-STRATEGY.md).
