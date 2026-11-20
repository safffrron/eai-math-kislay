# R39 response-level review — 12 September 2026

The supplied `evidence.json` and failure-excerpt file are now inspected.
[Exact response metrics and paired IDs](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r39_horizon_residual/reviewed-response-metrics.json) preserve
the original scores; [six diagnostic excerpts](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r39_horizon_residual/reviewed-failure-excerpts.json)
preserve selected cases and the source hash. The full supplied file contains227
selected excerpts across27 runs, not complete trajectories or a random sample.
This review neither edits scoring nor introduces inspected questions into training.

## A's gain survives question-clustered analysis

The two audit seeds share300 questions. Nine gains repeat across both seeds;
no loss repeats, while three questions reverse direction. Using each question's
mean paired correctness change across the two seeds, bootstrap20,000 resamples
of300 question clusters (NumPy default_rng seed4000) gives mean **+6.333pp**,
percentile95% interval **+3.50 to+9.33pp**. This interval conditions on the two
observed seeds and selected audit; it is not broad-benchmark or seed-universal
certainty. B's corresponding mean is+2.333pp, interval−0.333 to+5.167pp. Only
three B gains repeat; none of its losses repeat and three reverse. B remains
mixed/inconclusive, not a promoted frontier.

| Two-seed A totals | R38 parent replay | R39 long KD |
|---|---:|---:|
| Correct, all termination outcomes |97|135|
| Correct but truncated |7|2|
| Correct and finished |90|133|
| Wrong and truncated |464|392|
| Wrong, finished and parsed |37|72|
| Wrong, finished and unparsed |2|1|

Completion grows129→206 responses;43 additional correct finished and34
additional incorrect finished responses accompany it. Accuracy conditional on
finishing decreases90/129=69.77% to133/206=64.56%. These are aggregate changes,
not individual transition counts: the supplied paired IDs contain correctness
changes but not each winning/losing response's finished status. Thus **better
termination is important, yet termination alone is not mathematical recovery**.
Additional output budget is not the next intervention; generation remains32k.

The original gate-only horizon comparison is also weaker than the parent gain:
long versus short KD wins12/loses7 gate questions (+5), but wins2/loses6 dev
questions (−4). Both are exposed small populations. Confirm short, long and CE
on a new common audit instead of declaring the longer context causal already.

## Concrete mathematical failure mechanisms

1. **Constraint loss — `omni2:104`, A long KD.** The prompt states
   `M <= a < b <= c < d <= M+49`; the initial restatement drops `M <= a`
   and changes `b <= c` to strict inequality. The tail tries `(1,2,3,6)` for
   arbitrary M, then repeatedly rediscovers the missing condition. That tuple
   plainly cannot satisfy `a >= M` for M>1. This is a real reasoning failure,
   independently of the answer parser. The prompt also asks for *two* numbers
   while the stored gold is only576: numeric gold filtering did not certify a
   single-answer task. Keep both data-quality and model faults visible.
2. **Counting descriptions instead of distinct objects — `omni2:102`, A.**
   The response puts all7 points on one circle and treats their4-point subsets
   as different circles. They define the same circle. It additionally changes
   the35 subsets into21 in its conclusion. No new decoder setting fixes this.
3. **Unsupported theorem / missed counterexample — `omni2:233`, A.** The answer
   asserts at most4 non-obtuse points in3D. The8 binary cube vertices immediately
   contradict it: at any vertex, corresponding coordinate differences to two
   other vertices have nonnegative products, so their dot product is nonnegative.
   No three cube vertices are collinear. This disproves4 without relying on the
   supplied gold8 or claiming a proof of the upper bound.
4. **Feasible construction mistaken for an optimum — `omni2:243`, A.** One row
   with1993 points is offered as a maximum square-free set. Add just one point
   from another row: no square can be formed, so1994 is already possible. The
   claimed optimum fails an elementary counterexample; we do not independently
   certify the stored5183 here.
5. **Graph property confusion — `omni2:11`, A.** The tail says `K_{5,5}` contains
   `K_5`. A bipartite graph contains no triangle, hence cannot contain `K_5`.
   Long deliberation is not maintaining the required graph invariants.
6. **Unjustified restriction of the hypothesis class — `omni2:20`, B full.**
   An arbitrary fixed-point-free function is replaced by a permutation/cycle
   partition. The final answer66 assumes extremality transfers to non-bijective
   functions without proof. The excerpt diagnoses the gap but does not itself
   prove the supplied69. It supports better hard-example learning, not an
   assertion that all B failures arise from recurrent-state corruption.

The selected failures are not evidence that these frequencies apply to all
questions. Head/tail excerpts can omit an intermediate repair or derivation.
Correctness-only paired lists do not contain all successful responses, so we
cannot yet inspect the mathematical mechanisms of every new win. R40 collects
paired reference/candidate excerpts for wins and losses plus termination
transitions automatically to remove that avoidable evidence gap.

## Research consequence

A is now coherent enough that new data and genuine changes in its quantized
assignments are worth testing. R38 local reconstruction and R39 frozen-assignment
KD did not exhaust global full-weight learning. R40 therefore rotates one native
decoder layer's latent weights through the global loss while all centroids remain
trainable. A separate normalized final-hidden-state objective tests whether richer
teacher supervision helps. Neither is a claimed theorem about constraint retention.
Matched continued-KD/new-data controls distinguish these from more updates alone.

B's bottleneck remains the matching/length/anchor pipeline described in the round
review. Reuse existing expensive teacher attempts, assemble full-only and repair-only
populations independently, compare hard-balanced versus uniform sampling on the
same full pool, and validate hard and anchor strata separately. Keep the16k cap
explicit; longer full-context repair learning remains untested rather than claimed
exhausted. We do not manufacture EOS on truncated targets or splice out failed
prefixes to force eligibility. A larger teacher retry campaign is not scheduled.

Scores/submissions unchanged. Long-KD remains a provisional A reference; x_gdn
remains B's reserve. [R40 construction](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r40_assignment_data_frontier/ROUND.md)
follows these findings; no narrative checkpoint is created.
