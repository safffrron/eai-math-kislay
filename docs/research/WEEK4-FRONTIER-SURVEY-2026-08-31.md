# Week-4 frontier survey — 31 August 2026

This survey was performed after Round 33 and checked against the experiment
lookup, both maintained trees, every round archive, and the frozen reset
provenance. It separates missed executable work from ideas already represented
by a local proxy.

## Round-34 evidence addendum (31 August)

The proposed eight-arm capacity suite has now finished its GPU work; only
report/cleanup finalization remains after the excerpt collector error.
`mlp4_v24k` reaches 507/560 vs R13's 493/560, and 34/60 vs 29/60 at 65k.
Its 1,776,135,539 bytes fit the explicit resolved-weight B ceiling but exceed
the historical one. This is a promising joint MLP/embedding/vocabulary change,
not a novel algorithm or independently confirmed generalization gain
(paired p=.0649, hard p=.2668). Full evidence and caveats are in
[Round 34](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r34_resolved_precision/ROUND.md).

Attention W10/W11 lose the gate; activation top64 scores 501, Fisher top64 500,
and Fisher top72 493. Do not equate these coarse moment rankings with a faithful
ScaleBITS test. First freeze and independently confirm the new candidate;
controlled depth can then test fixed MLP4 with vocab24k/30k × embeddingW4/W8,
measuring actual size. The original AutoRound and larger-population true-tail
learning proposals below remain untested, not exhausted by this round.
The rest of this document preserves the pre-run research rationale.

## Highest-priority missed lever: the physical denominator

The official [`Qwen/Qwen3.5-4B` frozen repository](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)
contains two BF16 weight shards. Round 27 froze their exact combined size as
9,319,828,096 bytes and all repository files as 9,342,907,469 bytes. The TA's
later definition says that a target is the compressed checkpoint as a fraction
of the original checkpoint. The stricter of those two resolved HF readings is
therefore the weight-file denominator:

| target | exact ceiling | unused versus historical ceiling |
|---|---:|---:|
| 10% | 931,982,809 bytes | +91,982,809 |
| 20% | 1,863,965,619 bytes | +181,565,619 |
| 40% | 3,727,931,238 bytes | +367,931,238 |

This is an explicit accounting assumption, not a silent rewrite of historical
evidence. Round 34 records the upstream revision, both denominators, exact file
bytes, and the formula beside every candidate. Historical rounds retain their
original ceiling.

The immediate consequence is experimentally large. Round 14 built W10 and W11
full-attention artifacts of 1,716,200,619 and 1,753,661,569 bytes, then rejected
them before generation. They fit the resolved weight-file interpretation.

## Physical methods worth executing now

[`ScaleBITS`](https://arxiv.org/abs/2602.17698) argues for progressive
low-bit sensitivity and constrained mixed-precision allocation rather than
uniform precision. A faithful bidirectional reordering kernel is beyond this
week's scope, but its central allocation premise maps directly onto R13: leave
the W4 GDN and W8 attention stack intact, then promote selected W3 MLP
projections to W4 under the exact new byte ceiling. Round 34 includes uniform
component controls and nested sensitivity-ranked W3/W4 allocations. These are
project-native bridges, not claims to reproduce ScaleBITS.

Two canonical tools remain genuinely untested. AutoRound is declared as an
optional dependency but no round invokes it; llmcompressor is also unused.
Round 28's near-zero-motion homemade QAD does not falsify learned rounding.
Once the new bit allocation is chosen, the correct next representation test is
a faithful AutoRound realization on that exact layout, with its realized codes
packed through the existing physical path.

## Learning methods that remain open

[`Recover-LoRA`](https://arxiv.org/abs/2606.04238) is especially relevant:
it studies Qwen3-4B, applies LoRA selectively to quantized projections, and
uses logit distillation over roughly 10k synthetic samples. The project has
tested small fixed-trace LoRA/JSD variants, but not that scale, data source, or
projection restriction.

[`OXA`](https://arxiv.org/abs/2603.16206) selects learnable correct trajectories
using the current student's confidence and suppresses confident self-errors.
Round 33's one-pair SimPO run does not test this. A feasible bridge is to score
a deduplicated MATH/OpenR1 edge pool, compare confidence-selected correct MLE
against a same-count random control, and retain a KL trust region on prompts
R13 already solves.

[`TrajFusion`](https://arxiv.org/abs/2602.04391) interleaves an incorrect
attempt, reflection, and correct trajectory inside ordinary SFT. It is a useful
breadth arm after a larger failure pool exists. Its corrective suffix must be
preserved explicitly; prefix truncation would repeat Round 33's mistake.

Recent weight-space analysis of offline reasoning objectives
([paper](https://arxiv.org/abs/2606.23740)) reports that DPO occupies a
meaningfully different direction from SFT/RFT on Qwen3-4B math models. That
supports a correctly powered DPO control after the dataset repair; it does not
justify retuning DPO on 33 pairs.

[`AQLM`](https://arxiv.org/abs/2401.06118) is a useful scale warning: its
end-to-end recovery uses millions of tokens and thousands of sequences. The
project's repeated 685-trace campaigns should not be interpreted as evidence
against global post-quantization fine-tuning.

## Ordered program

1. Round 34: test the expanded physical precision budget under reproducible,
   deterministic generation.
2. Repack the winning layout with canonical AutoRound if Qwen3.5 compatibility
   passes without changing the verified environment.
3. Build a 2k–10k disjoint edge pool with stochastic K=4–8 student rollouts,
   verifier-selected correct paths, a shared <=20% validation split, and true
   final-window supervision.
4. Compare random RFT, Recover-LoRA-style selective KD, OXA-style selected MLE,
   corrected DPO, and TrajFusion under one frozen data split.
5. Only then consider quantized-policy RLVR or teacher trajectory rewriting;
   their infrastructure cost is not justified before the simpler corrected
   offline lane is measured.

This ordering favors a Week-4 submission opportunity while preserving a path
into genuinely new learning territory.
