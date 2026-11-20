# Outcome-preference and deterministic-evaluation survey — 27 August 2026

## Repo-level conclusion

The project has not run out of quantizers; it has reached the point where more
compression-local search is low-value. Round 32 shows that prefix reverse-KL,
data scale, early/late reliability weights, confidence filtering, teacher
rescue, and a second policy iteration all converge to the same accuracy band.
Raw failures are instead trajectory-level: long repetitive attractors and
finished wrong arguments. Separately, nominally greedy repeated evaluation
changes dozens of outputs. The next useful experiment must isolate measurement
drift and change the learning target.

## Primary-source findings

- The [vLLM reproducibility documentation](https://docs.vllm.ai/en/v0.15.0/usage/reproducibility/)
  recommends offline use with V1 multiprocessing disabled for reproducibility,
  while explicitly limiting guarantees to the same hardware and software.
  Round 33 measures this against default, eager, serialization, and seed-only
  controls rather than treating the environment variable as proof.
- [DPO](https://arxiv.org/abs/2305.18290) shows that a preference objective can
  be optimized directly without an online reward-model/RL loop.
- [SimPO](https://arxiv.org/abs/2405.14734) uses the policy's average sequence
  log probability and does not require a reference model. That removes the
  second 4B model that would otherwise dominate the Pandu memory budget.
- [ORPO](https://arxiv.org/abs/2403.07691) motivates a causal comparison between
  pure preference pressure and preference plus chosen-response likelihood.
- [Unlikelihood training](https://arxiv.org/abs/1908.04319) directly penalizes
  undesirable repeated tokens. It is a closer intervention for the observed
  32k loops than global repetition penalties or more prefix KL.
- [DAPO](https://arxiv.org/abs/2503.14476) treats overlong generation as an
  optimization signal. The project does not import its RL stack, but uses the
  same broad lesson to route truncated loops separately from finished wrong
  reasoning.

## Deliberate exclusions

This round does not add PPO/GRPO infrastructure, a learned reward model, a
reference policy, or another compression sweep. Those changes would confound
the newly identified outcome signal and make failures hard to attribute. It
also does not claim true 32k preference training: the first bridge scores up to
8,192 tokens to remain safe on the verified two-GPU setup. If the boundary or
loop-aware arms move generation, full-context scoring becomes earned depth.

The executable contract is in
[`experiments/rounds/r33_outcome_preference/ROUND.md`](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r33_outcome_preference/ROUND.md).
