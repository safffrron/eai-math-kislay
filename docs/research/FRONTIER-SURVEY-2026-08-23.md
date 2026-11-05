# Frontier survey — 2026-08-23

This is a primary-source scan performed after Round 27's measurement reset. It
cross-checks current compression, reasoning-model training, hybrid recurrent
architecture, and hardware-codec work against the implementations and failure
records already in this repository.

## Bottom line

The repository broadly exhausted its **local, post-training proxy search**. It
did not exhaust the global method space. The most important missing premise is
to train every deployed low-bit weight through the exact physical grid under a
teacher sequence objective. Rounds 18 and 25 are not this experiment: Round 18
trained a charged low-rank adapter around fixed quantized weights; Round 25
trained bounded low-rank code proposals while keeping GPTQ scales fixed. The
resulting all-body code movement was extremely small.

Three independent research streams converge on the same next direction:

1. full-weight quantization-aware distillation (QAD) on the exact R13 format;
2. internal-geometry and recurrent-state trajectory losses for Qwen's Gated
   DeltaNet layers; and
3. genuinely different physical representations for breadth—especially
   LiftQuant, SchurQuant, structured prune→distill→quantize, and ASTC-style
   fixed-block coding.

This invalidates the earlier statement that every remaining optimization leaf
was closed. What is closed is the bounded **static/local** tree.

## Priority 1 — exact-format full-weight QAD

Maintain BF16 shadow weights, but execute every student forward through the
actual `m3l4a8e8`, groupwise scale, 30K vocabulary, and predictive-embedding
representation that will be packed. Optimize all body weights with forward KL
from the BF16 teacher and serialize only the realized codes/scales. No adapter,
teacher cache, optimizer, or BF16 shadow weight is retained.

This is now supported both generally and for this exact model family:

- [Nota's Qwen3.5-4B fixed-grid QAD report](https://arxiv.org/abs/2607.04244)
  and [implementation](https://github.com/nota-github/adaptfm-quant-dflash)
  train all dequantized weights through a fixed deployment grid.
- [NVIDIA QAD](https://arxiv.org/abs/2601.20088) and its maintained
  [Model Optimizer examples](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_qat)
  establish forward-KL distillation as an accuracy-recovery path.
- [Reasoning-QAT](https://arxiv.org/abs/2601.14888) specifically targets the
  fragility of long reasoning under low precision.

Start with matched arms, not a single monolith:

1. zero-step identity control proving codes, scales, logits, and packed restore
   match R13;
2. scale-only QAD with fixed codes;
3. fixed-scale full-weight QAD;
4. learned-scale full-weight QAD; and
5. the strongest arm plus the architecture-aware objective below.

The physical schema adds zero inference bytes, but changed symbol frequencies
can change zlib size. Every selected step must therefore be packed and charged,
not assigned R13's historical size.

Promotion gates:

- all-body code-change fraction above `0.01%`;
- held-out teacher KL at least 20% below the zero-step control;
- no parse or truncation regression under the frozen 32K evaluator;
- directionally consistent improvement in two independent, same-invocation
  n=560 evaluations, or significant pooled paired flips; and
- exact restore plus actual disk size under the active ceiling.

A scale-only pilot is a few GPU-hours. A serious shortened full-weight pilot is
roughly 12–36 RTX 6000 Ada GPU-hours, depending on teacher placement and
sequence length. The published exact-Qwen recipe uses 440M tokens and at least
two 80-GB GPUs (eight preferred), so full reproduction is A100 territory. This
is the strongest Round-28 depth branch.

[StableQAT](https://arxiv.org/abs/2601.19320) and its
[official implementation](https://github.com/microsoft/StableQAT) provide one
bounded backward-estimator ablation. R25 used STE; StableQAT's rotated damped
Fourier surrogate changes gradient geometry without changing the deployed
grid. Compare it against STE at identical initialization, data, and LR—then use
it inside full QAD only if it improves code-transition balance and n=30.

## Priority 2 — internal geometry and GDN state trajectories

KL can match output distributions while internal reasoning geometry degrades.
[CKA-QAD](https://arxiv.org/abs/2606.05682) reports gains on
Qwen3-4B-Thinking with small measured training overhead. Separately,
[Ternary Mamba](https://arxiv.org/abs/2606.18114) shows why recurrent SSM errors
accumulate and why Transformer-style post-hoc correction is insufficient.

The project measured GDN recurrence drift in Round 24 but never trained against
the trajectory. Add matched objectives to exact-format QAD:

- layerwise CKA at 4–8 representative decoder depths;
- normalized GDN state-Gram alignment at 128/512/2048/8192-token boundaries;
- one-step and chunk-transition loss on student-generated prefixes; and
- dynamic balancing so state loss cannot overwhelm teacher KL.

The key falsifier is free-running behavior: reduce area-under-log-horizon state
drift by at least 25% without merely improving teacher-forced activations. This
is training-only and adds no checkpoint fields.

## Priority 3 — decision-aware and on-policy reasoning repair

[ReQAT](https://arxiv.org/abs/2606.15682) reports that quantized reasoning
failures concentrate at low-entropy symbolic decisions such as digits and
operators. [Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574)
finds early divergences that cascade through the answer. These are different
from the repository's position-, answer-tail-, Fisher-, and EOS-weighting:
importance is defined by teacher confidence and decision type, not token index.

A selective-entropy arm should report low-entropy symbol flips and the first
BF16/student divergence position. Require a 25% reduction in symbolic flips and
a 20% later median first divergence before whole-gate promotion.

If off-policy QAD succeeds, collect prefixes from the actual quantized student
and query an unprivileged BF16 teacher on those same contexts. This attacks
exposure bias directly. [DASD](https://arxiv.org/abs/2601.09088) and
[OPSD](https://arxiv.org/abs/2601.18734) support mixed-policy distillation, but
[Rethinking On-Policy Self-Distillation](https://arxiv.org/abs/2607.05184)
warns that privileged-answer teachers can suppress verification and harm
thinking models. The primary arm must not reveal the answer to the teacher.

Quantization-aware RL with verifiable rewards comes later, after exact QAD is
stable. [QaRL](https://arxiv.org/abs/2604.07853),
[QuRL](https://arxiv.org/abs/2602.13953), and
[QeRL](https://arxiv.org/abs/2510.11696) address grid-aligned rollouts,
sub-quantum optimizer updates, and quantization noise as exploration. This is
the first branch that can exceed rather than merely imitate the BF16 teacher,
but it justifies A100 time and should not be the next implementation step.

## Representation breadth that is genuinely new here

### LiftQuant

[LiftQuant](https://arxiv.org/abs/2606.04050) with its
[official implementation](https://github.com/Heliulu/LiftQuant) lifts short
weight vectors into larger binary sign vectors and projects them back through a
shared learned map. It is not the repository's NanoQuant low-rank binary basis.
The official project includes Qwen3.5 models and a BitBLAS execution path.

A 3-bpw body plus the trimmed 4-bit embedding is projected around 1.38 GB before
method metadata, leaving useful Bucket-B recovery headroom. Port the official
3-bit recipe faithfully; require a physical writer and n=12→30→100→560 funnel.

### SchurQuant

[SchurQuant](https://arxiv.org/abs/2608.15567) uses Schur-complement discrete
optimization, quantized-prefix reconstruction, residual-add targets,
reference-weight regularization, and teacher-decision weighting. Its reported
2-bit Qwen3-4B result is notable precisely because the paper finds that better
isolated-layer reconstruction need not mean better model behavior—our dominant
failure mode. No mature official implementation was found during this scan, so
first reproduce one complete block and watch for code release.

### Structured prune→distill→quantize

Instead of forcing a dense 3-bit model into Bucket B, prune roughly 20% of
low-importance **admissible coupled structures**, distill the resulting
architecture globally, then quantize the healthier retained network at 4 bits.
The byte identity is attractive: 80% × four bits is approximately the 20%
checkpoint target before metadata. This is not prior arbitrary depth pruning,
local sparse residuals, or untrained sharing. It requires a complete
architecture-aware student, global KD, and a valid physical format. GDN heads,
gates, convolutions, residual dimensions, and full-attention head geometry must
be pruned as coupled units.

Primary precedents are [Minitron-SSM](https://arxiv.org/abs/2504.11409),
NVIDIA's [hybrid pruning guide](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/README.md),
and its [Qwen3 pruning/KD example](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/minitron_vs_puzzletron/README.md).
First test 10/20/25% BF16 subnetworks and require a valid Transformers/vLLM
round trip plus roughly `.85` gate accuracy before spending on KD.

### ASTC fixed-block coding

Apple's [2025 foundation-model update](https://machinelearning.apple.com/research/apple-foundation-models-2025-updates)
reports 3.56-bit decoder weights using ASTC. A 6×6 tile occupies one 128-bit
block: 3.556 bits/weight. The formal block structure is documented by
[ARM's ASTC encoder](https://github.com/ARM-software/astc-encoder/blob/main/Docs/FormatOverview.md).
For this model, the non-embedding body plus a 4-bit 30K embedding projects near
1.625 GB before small metadata—inside historical B. Start with representative
MLP/GDN/attention tiles and ARM's reference encoder; do not claim CUDA speed
until a decoder-to-GEMM path is measured.

### Function-preserving and joint sparse transforms

[FPTQuant](https://arxiv.org/abs/2506.04985) includes RoPE-commuting Q/K
transforms, per-head V/O transforms, mergeable MLP channel transforms, and
RMSNorm-derived scaling that were not covered by plain Hadamard or gauge arms.
However, it remains close to the repository's transform branch. Apply only
mathematically valid full-attention symmetries **inside full QAD**, not as a new
standalone PTQ campaign.

[SLiM](https://research.nvidia.com/publication/2025-06_slim-one-shot-quantization-and-sparsity-low-rank-approximation-llm-weight)
jointly constructs hardware-valid 2:4 W4 weights and a saliency-derived low-rank
correction. It differs from unstructured sparse residuals and plain pruning;
its [official code](https://github.com/Paramathic/slim) provides the relevant
Sparse-Marlin path.

## Codec and hardware opportunities

- [Tile-rANS](https://arxiv.org/abs/2606.15789) is the unfinished version of
  the repository's context-rANS idea: entropy-code each GEMM tile, decode into
  shared memory, and overlap decompression with matrix multiplication. Run an
  R13 tile entropy audit first and proceed only for 20–40 MB beyond zlib.
- [HyperQuant](https://arxiv.org/abs/2606.23406) combines randomized transforms,
  optimal lattices, bit stripping, Rice coding, and tensor-core-oriented decode.
  The Round-24 parity-lattice arm was only a proxy, not this full pipeline.
- [MR-GPTQ](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b87bb4f6346d727b265088235e5bc389-Abstract-Conference.html)
  is the relevant way to revisit FP4; plain FP4 is only another grid. Native
  NVFP4 acceleration requires Blackwell, so Pandu can test accuracy, not speed.
- [LLM.265](https://arxiv.org/abs/2407.00467) and
  [MicroScopiQ](https://arxiv.org/abs/2411.05282) remain bounded, higher-risk
  breadth tests rather than immediate full rounds.

## Additional bounded ingredients

- Citation correction (5 November 2026):
  [Okoshi et al.'s ReasoningQAT implementation](https://github.com/yasu0001/ReasoningQAT)
  is for *Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs*,
  not [Lv et al.'s separate systematic study](https://arxiv.org/abs/2601.14888).
  The former uses blockwise
  mixed-domain QAT followed by global KD. Prior local proxies do not close it,
  but its W2 expansion belongs on A100 after B QAD infrastructure is proven.
- Apple's [2-bpw QAT report](https://arxiv.org/html/2507.13575) jointly learns
  clipping/scales, uses balanced four-level codes, EMA, low LR, and zero weight
  decay. This is a learned-scale QAD ingredient, not a separate round.
- Apple's [super-weight detector](https://machinelearning.apple.com/research/super-weight)
  is a cheap causal outlier audit. Preserve only coordinates whose BF16 ablation
  demonstrably collapses behavior, and charge indices plus values.
- [Minifinetuning](https://arxiv.org/abs/2506.15702) may limit overfitting when
  only the 685 local traces are available, but it is a small QAD target ablation,
  not a headline compression method.

## False novelty to avoid

- Plain Hadamard, QuaRot, SpinQuant, generic VQ/PQ, E8/QTIP proxies, low-rank
  adapters, untrained sharing, and static local sparse residuals are already
  represented by failed branches.
- Plain FP4, 2:4 sparsity, rANS, or another CUDA kernel is not an accuracy method.
  Reopen only with the distinct optimizer/representation named above.
- KV-cache quantization, speculative decoding, and activation-only compression
  do not reduce the submitted checkpoint.
- Local MSE, cosine, CKA, or recurrence gains are promotion diagnostics, not
  evidence of whole-model quality. Round 24–26 proved this repeatedly.

## Recommended sequence

1. Round 28 depth: zero-step identity, scale-only QAD, fixed-scale full-weight
   QAD, learned-scale QAD, and CKA/GDN-state QAD on exact R13.
2. Round 28 breadth: bounded LiftQuant representative/physical gates and a
   SchurQuant block reproduction if implementation detail permits; keep
   FPTQuant transforms as a QAD ablation.
3. Round 29: selective-entropy and unprivileged student-prefix QAD on the
   Round-28 winner.
4. In parallel, prototype structured prune→KD→W4 and ASTC on representative
   coupled structures; promote only a coherent whole-model construction.
5. Quantization-aware RL only after the exact QAD writer and repeatable
   evaluation are proven.
6. Bucket A last: progressively anneal a coherent QAD-trained B model through
   4→3→2→ternary, re-equilibrating after each transition. A direct cold jump is
   closed.

## Evaluation requirements inherited from Round 27

R13 is the robust B control (`.880` frozen n=560); R18's historical advantage
did not replicate. Bucket-B generation is nondeterministic under the current
runtime even with ostensibly greedy settings, so a 1–3 point single-run gain is
not causal evidence. Every serious B claim needs repeated matched controls and
paired response analysis. Keep 32K as the frozen submission-comparable
selection setting and use 65K as a separate termination diagnostic; Round 27
showed that changing the cap itself moves accuracy materially.
