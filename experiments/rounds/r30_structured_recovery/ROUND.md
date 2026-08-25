# Round 30 — structured-subnet behavioral recovery

Status: **READY — five physical recovery arms, 63 resumable stages**

Round 29 found the first representation below R13 that remains behaviorally
coherent: one coupled 7,296-channel SwiGLU subnet per layer. It frees 88.7 MB
but loses 50 of 1,120 matched checkpoint answers. Round 30 changes the premise
from post-training selection to *training the surviving subnet itself*. It is
not another width, rank, seed, or decoding sweep.

## Research decision

Three primary-source results determine the roster.

1. NVIDIA Minitron finds width pruning preferable to depth at these scales and
   recommends logit-only forward KL when depth is unchanged. Its ablations also
   find temperature 1 best, low top-k (at most 100) harmful, and cosine
   representation alignment the most useful intermediate loss. It also warns
   that pruned-candidate rankings can change after recovery training. See
   [Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/abs/2407.14679)
   and the [Minitron practice report](https://arxiv.org/abs/2408.11796).
2. RED diagnoses reasoning collapse as hidden-representation effective-rank
   collapse and avoids a random projection start with activation-aware channel
   selection. Round 29 already supplies that identity-like selected-channel
   start; Round 30 adds an explicit late-layer token-geometry/eRank guard. This
   is RED-inspired, not a faithful reproduction: RED reduces the residual
   hidden dimension, while this project removes SwiGLU intermediate channels.
   See [Reasoning-preserved Efficient Distillation](https://arxiv.org/abs/2605.29327).
3. Recent offline-KD work reports that cached top-k teacher supervision can
   match online KD while removing the teacher from training memory, and uses
   forward KL at temperature 1. Round 30 caches top 256—above Minitron's known
   fragile range—and records retained probability mass rather than assuming
   the truncation is harmless. See
   [Efficient Knowledge Distillation for LLMs](https://arxiv.org/abs/2608.03796).

Two additional changed-premise controls come from conflicting evidence.
[SlimQwen](https://arxiv.org/abs/2605.08738) reports that combined KD/LM loss
and progressive pruning help at very large MoE pretraining scale, whereas
Minitron favors one-shot pruning within a dimension. Round 30 tests both claims
under the actual small-data dense-Qwen setting. A continuous-then-repack arm
uses the generalized-JSD lineage of
[Unified Progressive Quantization](https://arxiv.org/abs/2506.09104) to test
whether the exact-grid threshold, rather than representational capacity, is the
recovery bottleneck.

Published recovery budgets range from billions to hundreds of billions of
tokens. This project has 685 generated traces. The round is therefore a
bounded, falsifiable transfer—not a claim that the published recipes were
reproduced at scale.

## Five physical arms

Every arm ends as the same project-native structured-axis artifact: the
selected MLP rows/columns are W4, removed channels are exactly zero, indices,
scales, embeddings, and all other tensors are charged, and the on-disk file
must remain below 1,682,400,000 bytes.

| arm | changed causal premise |
|---|---|
| `code_kl` | low-rank proposals move the **actual stored W4 codes** under top-256 forward KL, tau=1 |
| `code_mixed` | the same physical codes use 95% KL plus 5% hard-label CE |
| `code_geometry` | KL is augmented by cosine alignment at the last two cached hidden horizons; validation reports student/teacher eRank ratio |
| `continuous_jsd` | surviving values learn continuously under grouped JSD, then are physically repacked to W4; this isolates code-threshold failure |
| `progressive_kl` | nested 8,064→7,680→7,296 subnets each receive recovery before the next removal; the final report counts cumulative motion against an untrained 7,296 baseline |

The proposal factors, gradients, optimizer moments, teacher logits, and hidden
caches are discarded. They are never counted as deployment state because they
are not needed to reconstruct or run the final artifact.

## Training and falsifiers

The cache uses every usable trace up to 32k recorded tokens, truncates training
sequences at 4,096, stores top-256 probabilities at temperature 1, and samples
32 completion positions at hidden horizons 8/16/24/32. One-shot arms run three
epochs; the progressive arm runs one, one, and two epochs across its stages.
Independent arms occupy separate supplied GPUs. Progress is persisted and
shown every 30 minutes by default.

Before generation, a one-shot artifact must:

- fit the conservative Bucket-B ceiling;
- select a nonzero training step;
- improve its held-out objective by at least 0.2%; and
- physically change at least one part per million of its retained codes.

The progressive arm uses cumulative motion against the untrained 7,296 model,
because a later stage may legitimately retain an earlier stage's best state.
Failure at this gate is evidence, not a reason to silently relax the threshold.

## Matched evaluation

Proxy-valid artifacts run n=30. The best three coherent mechanisms receive two
n=100 seeds. The best two then receive two n=560 checkpoint seeds alongside
both R13 and the unrecovered 7,296-wide control. A candidate must beat the
width control to demonstrate recovery and R13 to move the project frontier.
The repeated winner alone receives the independent 65k termination diagnostic.
All selection tiers use 32k, greedy decoding, and repetition penalty 1.20.

The final evidence preserves teacher probability mass, held-out KL/hard/JSD,
geometry loss, eRank ratio, selected step, physical code motion, exact disk
bytes, all generation metrics, frozen selections, and diagnostics. This makes
three distinct negative conclusions possible: insufficient teacher support,
optimizer/grid failure, or a real capacity limit of the 7,296-wide subnet.
