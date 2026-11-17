# R51 failure review — 17 November 2026

Inputs contain10 deterministic sampled wrong excerpts per panel:910 excerpts,
not910 independent questions. Full generation middles are absent. The cases
below are retained in `reviewed-failure-excerpts.json`; scores remain frozen.
These inspected examples establish failure modes, not their whole-dataset
prevalence. Aggregate finished/truncated counts come from supplied summaries.

## A: incorrect mathematics, not principally missing final answers

Across three dev seeds A parent has185 wrong responses:26 truncated and159
finished. Its0/30 Nov and17/128 transfer reinforce the hard-reasoning weakness.

- **Feb2026:8, modular recurrence.** A parent claims the inverse of4 modulo397
  is96; it is298 since4×298=3×397+1. It then claims97²=9449 (actually9409)
  and infers cancellation from a guessed pattern. Direct recurrence evaluation
  gives sum279 modulo397, matching the expected answer, not the predicted0.
  This is a real reasoning/arithmetic failure after22,661 tokens.
- **Feb2025:1, divisors of9!.** A parent answers1. Exact enumeration gives
  qualifying divisors1,21,81 and sum103. Long text is not evidence of useful
  reasoning; merely enforcing a final boxed answer cannot repair this.

## B parent: unresolved search and some unsupported conclusions

Across dev seeds B parent has96 wrong responses:73 truncated,23 finished.
This failure profile differs sharply from A's. It does not establish that
extra output budget would solve the truncated questions.

- **Feb2026:17, decagonal prism.** Parent runs out of32,000 tokens while
  reasoning about compatible planar cuts; no final prediction is extracted.
- **Feb2026:10, central-binomial sum.** Parent finishes with1, generalizing
  a small-prime pattern without establishing it. Independent integer summation
  modulo2027 gives289, matching the reference. The uncompressed adapted source
  also finishes with1 in its supplied sample: not all hard failures originate
  in compression.
- **Nov2025:26, concave quadrilateral.** Sparse32 still runs out of budget
  while revisiting two candidate roots and geometry constraints. Its improved
  Nov total does not mean the underlying termination problem is solved.

## Dense learning: better-looking final answers, worse correctness

At seed5101 B dense30k step384 has44 finished-wrong responses and only1
truncated-wrong response, versus8 and26 for parent.

- **Feb2026:17.** The dense model cites an unsupported formula2^n+1,
  computes1025, then boxes56. The trellis-trained model instead argues that
  tenfold rotational symmetry permits exactly10 sets. Neither is a parsing
  issue; confident termination hides a missing combinatorial argument.
- **Feb2026:22, pentagon area.** Dense output obtains184, adds76 to get260,
  and then asserts the answer is200 without a valid correction (reference191).
  Optimizing for a fluent final exposition is not the same as repairing the proof.

## Additive initialization: genuine language degradation

Cold B-AQLM's Feb2025:1 excerpt is a long stream of repeated isolated letters,
punctuation and fragments rather than a mathematical solution. This agrees with
its0/63 and validation CE near4. Training later restores fluent text without
recovering most contest answers. Inspect calibration/representation quality
before interpreting this as a failure of every additive-code method.

## One confirmed extraction false negative; no selective score correction

**B dense30k step384, Feb2025:10:** the expected answer contains both
(-1+sqrt17)/2 and(-1-sqrt17)/2. The response ends with the two correct values
in separate boxes. The stored prediction contains only the last box, and is
marked incorrect. The final answer matches the supplied reference even though
the displayed derivation includes questionable intermediate algebra.

Do not change18/63 to19/63 selectively. A fair correction requires the same
question-aware extraction rule applied to all candidates' complete raw outputs,
with a separate versioned score table. This one case cannot explain the large
dense-learning regression. No full regrade was possible from sampled excerpts.

## Independent checks retained in review tests

1. Enumerate positive divisors of9! ending in1: [1,21,81], sum103.
2. Iterate a_next=a×inverse((a+1)^2) modulo397 for2026 steps, starting at1:
   the final term is9 and total sum modulo397 is279.
3. Sum k×binomial(2k,k)×2^k for k=0..2026 modulo2027:289.

No sampled failed question is added to training. These are diagnostic checks,
not a hidden-benchmark claim or proof that the entire grader is correct.
