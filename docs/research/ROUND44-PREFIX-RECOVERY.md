# R44 research decision: revisit recovery, not another codec search

13 October2026. Built, not measured. [Executable contract](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r44_prefix_recovery/ROUND.md).

## What changed in the evidence

R43 retained A hidden8 achieves230/560 main and30% GSM. Finished-wrong answers
matter more than simply forcing termination. Locally accepted code/center
updates improved proxy losses but lost mathematics. B tile reaches515/560,
close to the same-round BF16 teacher522/560 on main, yet its84.875% GSM is
below the teacher92.875%. Main alone obscures available transfer headroom.
C's last submission is old and has no current-policy matched replay. Its
competitors' reported leaderboard scores reveal neither their methods nor
their public-benchmark accuracy.

Hypothesis: a correction that helps on a correct reference prefix can fail
when compression sends the model down another prefix. We can now test this
from coherent, physically valid parents rather than cold collapsed A codecs.
This is a hypothesis about our errors, not a demonstrated causal explanation.

## Relevant primary research

- [Train Where the Quantized Model Goes](https://arxiv.org/abs/2609.26708)
  (22Sep2026) attributes low-bit reasoning degradation partly to exposure bias.
  It trains on deployed student trajectories using teacher guidance and
  verifier rewards. This motivates a matched prefix-distribution comparison;
  it does not establish Qwen3.5-4B performance at our actual byte budgets.
- [OnlineQAT](https://arxiv.org/abs/2610.09346) (7Oct2026) uses a usable
  blockwise-QAT initialization followed by student-prefix distillation with a
  sampled reverse-KL signal on Qwen3-1.7B. R44's full-distribution reverse KL,
  frozen bases and stored corrections are **not a faithful reproduction** of
  its estimator or representation.
- [What Makes Low-Bit QAT Work for Reasoning LLMs?](https://arxiv.org/abs/2601.14888)
  (21Jan2026) supports distillation, viable initialization and calibration/training
  domain alignment. It reinforces starting from a coherent parent, not reopening
  the same zero-accuracy cold-start recipes.

## Why this is not an identical rerun

R31/R32 already explored on-policy guidance; R33 exposed insufficient preference
data; R37 exposed prefix/kernel and support problems; R42 used student prefixes
with centroid/discrete updates. We have not exhausted those broad ideas.

R44 changes the **learnable representation** to explicitly charged BF16
low-rank corrections over the final reconstructed bases. Its merged-weight
forward uses the same rounding convention as deployment. The four-way comparison
holds parent, rank, questions, update count, anchors and optimizer continuation
fixed while changing reference/static/refreshed prefixes or divergence.
Sharing the identical first JSD pass isolates refresh with no duplicated compute.
This is an engineering/research combination of established ideas, not an
invented-algorithm claim. It still cannot isolate benefits of correction capacity
from a separately trained centroid learner without a future matched comparison.

For A the question is whether small continuous capacity can repair reasoning
without destabilizing its learned discrete initialization. For B it is whether
the remaining conservative byte margin buys useful correction, rather than more
local precision swaps. For C, replay plus full-vocabulary6-bit compression tests
whether the old allocation remains worthwhile before investing in new selectors.
The same recovery treatments then test if C's remaining error is learnable.

## Interpretation rules

1. Physical eligibility precedes generation; every correction and decoding asset
   is counted. No answer-routing ensembles, external teacher at inference or
   best-of-N evaluation.
2. Better validation divergence is not better mathematical accuracy. Compare
   free-running answers, paired wins/losses, contest math and wrong-answer examples.
3. Training remains bounded to the first8k even though rollout/evaluation permits32k.
   A failed run does not falsify full-horizon on-policy learning or reward-based RL.
4. Two GSM seeds and family clustering improve uncertainty accounting; they do
   not make the previously exposed benchmarks new. Use dev only for nomination.
5. If offline and student-prefix arms fail together, do not launch another small
   loss/seed sweep. Inspect whether physical BF16 updates happened and whether
   teacher feedback repairs or merely follows incorrect prefixes. A next premise
   would need new verified correction data or genuinely different trainable
   capacity, supported by these failures.
6. Preserve finalists and failures; no victory/perfect-score promise. A few
   additional main answers without contest/transfer support is not an uncontested
   frontier or evidence of superiority to all published compressors.
