# R1–40 global retrospective — are we moving in the right direction?

15 September2026. Repository/evidence retrospective, not a new literature
survey or a universal state-of-the-art claim. Read alongside the maintained
[archived experiment records used to render the tree](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/records),
[cross-domain tree](out-of-the-box.md),
[Week3 history](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/docs/planning/WEEK3-PLAN.md),
[post-R36 audit](POST-R36-FRONTIER-AUDIT-2026-09-03.md), and
[R40 review](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r40_assignment_data_frontier/ROUND.md).

## Verdict

**Yes: the current A direction is materially more promising than the earlier
local compression search. No: we have not exhausted compression research or
established a new algorithm. B recovery remains bottlenecked by our experimental
population and objective, not a demonstrated global capacity limit.**

R40 A solution-CE achieves38.83% versus its same-run parent22.17% on a new
numeric DeepMath audit; hidden KD35.33%. Both gains survive question-clustered
intervals and agree in direction across seeds. R38/39/40 audit percentages
cannot form one learning curve because populations changed. The legitimate
chain is **matched within-round improvements**, not an inflated cross-dataset
9.67→22.50→38.83 progression. Gate regressions, source effects and unmeasured
current-budget packaging prevent a universal/submission-frontier claim.

## What the broad search actually established

| Phase | What was tested | Durable lesson / unresolved boundary |
|---|---|---|
| R1–7: component/decoding diagnosis | RTN bit ladders, MLP/GDN/full-attention/embedding trade-offs, group size, repetition policy, sharing | Sensitivity is architecture-dependent and interacting. The apparent three-bit limit was not universal; GPTQ later overturned it. Historical greedy/penalty optima do not override TA temperature1. |
| R8–14: workable compressed representations | Calibrated GPTQ, vocabulary/predictive side information, short-solution adaptation, zlib, mixed/block-adaptive C allocation; several cold A codecs and learned GSQ | Quantization calibration, source behavior and physical byte reinvestment produced useful B/C models. Cold extreme compression repeatedly destroyed A. Local learned reconstruction alone was insufficient. |
| R15–23: refinement and weekly selection | Sensitivity seeds/Fisher, scales, monotonic upgrades, post-quant adapters, rank/region/best-step controls, fixed-grid and adaptive-codebook refinements | Some useful candidates, but many small headline gains were not replicated. More precise allocation and lower local loss are not automatically better free-running math. Weekly integration and research ranking are different evidence. |
| R24–30: cross-domain closure campaign | Trellis/binary factors, butterfly/KLT/OPQ, sparse residuals, depth/tensor decomposition, dictionary/predictor/entropy codes, real A promotions; frozen-grid QAD, pruning and recovery | Many proxy gains failed whole-model generation. Some nominal QAD treatments changed almost no codes or selected step0. Real structured recovery lowered teacher loss but hurt answers. These close the tested small-budget ports, not entire published method families. |
| R27/33: measurement resets | Immutable references, repeated seeds, deterministic-mode/runtime comparison, raw trajectory audit | Some old frontier claims were invocation noise. Single-process non-eager greedy replay repaired one setting, not all stochastic uncertainty. Keep same-run controls and paired questions. |
| R31–33: behavioral adaptation | On-policy teacher losses, reliability weighting, refresh/rescue, preference/unlikelihood variants | R31's initial positive did not become a robust retained gain. Policy/context mismatch and R33's one training preference pair made broad method-level failure claims unjustified. |
| R34–37: revised budgets and native architecture | Precision reinvestment, AutoRound controls, GDN crossover, paired-state/lookahead/readout recovery | x_gdn earned replicated neutral hard-math gains; R34 retains a different policy trade-off. Not all gains were from a new algorithm or equal bytes. HART recovery had9 hard training IDs, not a serious broad failure-learning test. |
| R38–40: learn the low-bit representation and change supervision | Native hybrid-group learning, global centroid KD, longer completion-aware continuation, fresh2048-example data, hidden-state/solution CE and one-pass assignment learning | A has a nonzero learned path and now a strong matched audit improvement. B independent-pool assembly helps yield but still supplies only27/28 hard training IDs. The latest raw research artifacts are not yet certified under the stricter TA denominator. |

The tree records project-native adaptations as well as upstream baselines.
An evocative field label—physics, control, tensor networks, coding theory—is
not itself an independent algorithm or evidence of an exhaustive treatment.

## Where our process went wrong

1. **We sometimes optimized a convenient proxy instead of the delivered model.**
   Weight NMSE, activation error and teacher-forced loss were useful diagnostics,
   but repeatedly ranked worse reasoners above better ones. R30 lowered teacher
   loss37.3% and still regressed generation. R40 CE has worse KL than plain
   diverse KD yet earns the strongest measured audit score. Lower proxy loss
   cannot substitute for answer and failure analysis.
2. **Many treatments were too weak to test their names.** R28 retained step0;
   R33 preference arms trained on one pair; R37 HART had9 hard IDs; R38 repair
   did not train; R39 full used16 hard examples; R40 uniform performs only10
   hard updates. R40 block QAT changes about0.012% of MLP/GDN assignments by
   unweighted matrix means. Calling these global-QAT/RL/repair limits would be
   a category error. Reopen only with a materially stronger treatment, not a
   different name for the same weak experiment.
3. **Breadth sometimes displaced depth.** Large suites helped reject cold
   representations, but stage count and GPU hours did not measure information
   gained. Once a learned A path emerged, distinct high-quality data and loss
   ablations became more valuable than another catalog of codecs. R40's
   missed plain-diverse-KD audit is an example where one small causal control
   is now worth more than ten new branches.
4. **Small/exposed gates and moving contracts distorted “frontier” language.**
   Gate100 overlaps main; repeated seeds share questions; different audit
   sources, masks, decoding and size denominators cannot be mixed. Selection
   of R40's two A nominees is legitimate, but the new audit is no longer fresh
   for future design. Freeze a new independent confirmation set rather than
   repeatedly optimizing these exact300 questions.
5. **Answer verification was mistaken for solution verification.** The current
   excerpts include dropped terms, wrong independence assumptions and a
   correct multiple-choice label justified by false arithmetic. Some questions
   omit definitions or contain their own answer. A noisy answer-only filter
   cannot guarantee a useful teacher trajectory or a clean benchmark.

These are research-design problems as much as implementation problems. The
lesson is not to add hundreds of checks; it is to make each costly experiment
answer one meaningful question with actual treatment exposure and a matched
generation comparison.

## What is working now

### A: learned, data-dependent recovery is the leading direction

R40's CE and hidden recipes make materially more correct responses than the
same parent. The gain is mostly associated with escaping budget exhaustion,
but CE also repairs19 previously finished-wrong responses across the two seeds.
This is more useful than merely forcing an answer marker. However,300/600 CE
responses still finish incorrectly or unparsed; only38.83% score correct.
There is ample capability headroom, and no evidence of benchmark saturation.
The same-audit BF16 ceiling has not been measured, so the residual quantization
gap itself is not yet quantified.

R40 does **not** isolate whether fresh-source data, CE, hidden loss, or their
interaction produces the gain. Repeat KD fails to reproduce it on gate/dev,
and new-data KD has better validation and dev, but lacks fresh-audit evaluation.
Hidden versus CE is also unresolved statistically. Keep both high-performing
recipes and make the next causal comparison small and clear.

### B: retain precision/crossover gains; change acquisition before the sampler

x_gdn's R37 gains on hard math and R40's retained audit lead are real reasons
to keep the model. They are not proof that another low-rank recovery arm will
improve it. Rebalancing27 hard examples harms this audit; uniform learning
hardly visits that pool. Selection on4/6 hard validation questions is noisy.
The next substantive B premise is a larger, diverse, useful supervision
population and/or a better matched learnable representation—not another
rank/alpha/seed sweep on these same retained attempts.

The current A learned-centroid successes are a reason to consider a physically
budgeted B learned-codebook continuation as a changed premise. That transfer
has not been established by R40's B LoRA arms; it needs a matched baseline and
real decoded updates, not a claimed win by analogy.

## What remains open, rather than falsely “exhausted”

- More varied, complete and internally checked solution data, with disjoint
  independent test sources; current A uses2,048 unique new problems, not a
  large-scale reasoning adaptation corpus.
- Genuine late-trajectory/on-policy corrective learning: A context is8,192,
  only256 completion positions are scored; B excludes260 verified attempts
  beyond16,384. Neither reproduces full32k rollout-level credit assignment.
- Adequately populated preference or verifier-grounded online learning:
  earlier tiny-population ports are not a faithful rejection of those methods.
- Function-preserving progressive precision and substantial discrete-code
  training: R38 progressive reinitialized codebooks and reduced final-rate
  adaptation time; R40's narrow moving-master treatment is not whole-model QAT.
- Native recurrent-state/constraint fidelity beyond final-hidden cosine, but
  only if a specific measured failure justifies it; do not reopen the same
  failed low-rank boundary proxy under a new control-theory name.
- Conditional entropy models and exact current-budget packaging. Lossless
  coding is already used, including Week5 A; it buys bytes, not accuracy by
  itself. Test on actual retained symbols, then decide what useful capability
  those bytes buy. Re-zipping an already compressed payload is not novelty.

The existing tree's “closed” labels apply to the tested port, signal and budget.
No finite collection of these experiments demonstrates global optimality or
that all published methods are worse. This review does not refresh external
paper claims; the prior survey explicitly rejects an unmatched universal-SOTA
claim. A novel algorithm needs more than combining familiar KD/CE/QAT terms.

## Recommended sequence after logging R40

1. **Separate delivery from discovery.** Measure exact lossless packages for
   R40 CE/hidden and size-unchecked B reserves under current TA rules. Do not
   prune a good model before testing its already-used lossless path. Keep
   submitted Week5 files frozen and historical research scores unchanged.
2. **Resolve the smallest important uncertainty.** Audit plain diverse KD
   against CE/hidden/parent on the now-exposed R40 set, then use a new,
   source-independent quality-audited set for confirmation. Include matched
   BF16 to measure the actual capability ceiling; full-vocabulary TA policy
   separates representation quality from research masking.
3. **Spend most new training compute on the promising premise.** Prioritize
   varied solution/constraint learning for A; for B first obtain substantially
   more distinct successful hard targets than27. Predeclare distinct train/
   validation counts and actual visited/scored tokens. More repeats are not
   more data. Do not use the inspected audit cases for training.
4. **Give a novel branch a real treatment and a stop rule.** One substantial
   assignment/trajectory mechanism, an ablation removing that mechanism, and
   an equal-compute learned-centroid baseline are more informative than many
   lightly exercised ports. Promotion requires generation, physical bytes and
   transfer—not just changed parameters or lower NMSE.

In short: **keep the new learned-A direction; stop equating more branches with
more progress.** The project now has evidence to justify deeper research on
data, reasoning fidelity and learned quantization. It has not reached a global
limit, and there is no reason to return to broad cold-codec sweeps by default.
