# Learning beyond the current compression frontier

## Decision

Round 38 should test a different learnable object for A and a different
supervision population for B. Neither another cold codec screen nor another
six-way adapter-loss sweep addresses the strongest limitations exposed by the
project. The implemented round therefore pairs full-weight hybrid-group
quantization-aware learning with a controlled verified-prefix repair study.
It retains x_gdn and R34 as separate policy-dependent references.

This is a research recommendation, not a claim that a breakthrough has been
achieved. Published work already contains progressive QAT, block-wise weight
learning, learned codebooks and verified trajectory distillation. Any eventual
novelty must lie in a demonstrated mechanism or a justified new algorithmic
combination, not in renaming those components.

## What the project evidence actually says

[Round 37](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r37_hart_checkpoint/ROUND.md) is not simply
another zero-progress round. The unchanged x_gdn quantizer crossover improved
neutral-T1 main accuracy from 480 to 504 of 560, and improved exposed RIMO by
27 and 16 answers across two seeds. Contest gains were six and four answers.
Those results warrant retaining x_gdn, while its 510/560 Qwen-policy score
versus R34's 520 prevents a claim of uniform dominance. The frozen rule's
rejection and the empirical hard-math gain are simultaneously true.

The learned recovery experiment had a different outcome. Six loss variants
were trained, but the training set contained only nine distinct failures and
247 anchors. More windows or optimizer steps cannot turn those nine problems
into a broad failure distribution. The readout-based nominee lost 23 and 12
RIMO answers. This is evidence against that bounded recipe, not evidence that
all trajectory-based learning is exhausted.

For A, the history contains extensive cold starts, structural compression,
small local proxies, GSQ learning and adapter recovery. It does not establish
that a complete, physically charged learned low-bit representation has been
adequately optimized on the native hybrid architecture with a matched
precision curriculum and end-to-end follow-up. Reopening A requires those
material differences, not another format name on the same untrained weights.

## Prior art and the remaining gap

**ParetoQ** distinguishes local compensation at higher precision from larger
representation changes at extreme low bit widths. Its experiments also show
that training-token requirements depend strongly on precision; its reported
10B/30B saturation behavior is specific to its study, not a universal minimum.
The practical inference here is that frozen low-rank rescue is a restricted
test of A, and R38's much smaller budget can establish only feasibility or a
bounded failure—not exhaust low-bit QAT. [1]

**Bit-by-Bit**, published at ACL in July 2026, already introduces progressive
block-wise QAT, nested grids and outlier channel splitting. Therefore a
4→2→ternary schedule is not itself a novel contribution. R38 does not claim
to reproduce its full method or its kernel results. The question is whether
a curriculum helps this hybrid Qwen math model under a fixed final byte
budget and matched direct-training control. [2]

**EfficientQAT** separates block-wise optimization of weights and quantization
parameters from a global quantization-parameter pass. That decomposition
supports a tractable implementation on 48 GB GPUs without putting full-model
Adam state in memory. R38 adopts the broad decomposition, but uses four
native hybrid layers per group, learned scalar codebooks, student-prefix
inputs and a restricted-vocabulary global KL objective. These are explicit
adaptations, not an official EfficientQAT reproduction. [3]

For B, **Canvas privileged self-distillation** and **PAST** make clear that
using failed trajectories and verified continuation supervision is already
an active published research direction. Their privileged-teacher machinery
is not implemented in this round. In particular, a teacher producing a
correct solution does not establish that distillation will improve the
causal student's free-running policy. R38 first runs the smaller causal
question: does an unprivileged BF16 repair at the student's reached prefix
outperform a same-teacher full-solution control? [4,5]

These sources motivate concrete experiments but do not provide an
apples-to-apples external baseline for our Qwen3.5-4B math/physical-size
protocol. We cannot honestly assert that our system equals or exceeds every
published compression method. Different models, denominators, precision
formats, training data, temperatures and math suites prevent that conclusion.

## A: move the learnable representation, not just the residual

Qwen's periodic full-attention layer sits after three recurrent DeltaNet
layers. Compressing isolated matrices and scoring their local reconstruction
can miss accumulated residual-stream damage across that sequence. R38 uses
the entire four-layer group as its reconstruction unit. Actual FP32 latent
weights change assignments; centroid values learn as well. Cheap recurrence
parameters are retained in BF16 instead of forcing binary GDN merely to meet
the old conservative 840 MB threshold.

The resolved 10% ceiling is about 932 MB. A common final format uses ternary
MLP/GDN entries, eight-level full attention and the retained token-predictor
embedding representation. The final packed file determines eligibility.
Learned centroids are stored and simulated in BF16, so training does not rely
on uncharged high-precision reconstruction metadata. Three trits would not
fit into three bits: the actual codec packs five trits into one byte, and
charges all codebooks in addition to that 1.6-bit symbol stream.

The direct and progressive arms share data, initialization source, ordering,
optimizer settings, three full-model sweeps and final format. Direct training
uses the final levels throughout. Progressive training first learns a
16-level body, then a four-level body, then the three-level body. All groups
are moved to the current precision before any group is trained, preventing
an accidentally healthy high-precision prefix from disguising the problem.

Group targets are computed from the original BF16 model; inputs come from
the already compressed student. The distinction matters: learning only on
teacher inputs can understate accumulated errors. Native forwarding supplies
masks and rotary inputs, avoiding an invented approximation to Qwen's
recurrent API. The loss supervises residual-stream outputs at each of the
four layers; it does not claim to constrain the full internal recurrent
matrix or prove stability.

After group learning, a second pass updates codebooks through the complete
model using teacher-forced KL. This is the explicit global corrective step.
It preserves assignments, and is much cheaper in optimizer state than
full-model weight training. Keeping the before/after artifacts makes this
pass falsifiable: better training KL with worse generation would reject the
assumption that this objective tracks reasoning quality.

Important limitations remain. Contexts are truncated to 1,536 tokens; the
training corpus contains hundreds, not millions, of unique problems. The
global objective is teacher-forced rather than on-policy reinforcement
learning. A negative result does not establish an information-theoretic
barrier at 10%, and a positive 24-question result is only a coherence signal.

## B: test failure-conditioned supervision with adequate independent examples

**DeepMath-103K** supplies topic/difficulty information and three reasoning
solutions per question. Its official card has changed row counts over time
and documents a correction of answer-leaking prompts; source commits must
therefore be pinned. Its MIT license permits this use. R38 samples a bounded
new population rather than training on the evaluation suite. The dataset's
own decontamination claims do not replace local overlap checks. [6]

The first 1,024 frozen B training questions receive a single x_gdn rollout.
Failed questions then receive up to three same-teacher attempts: a fresh
solution, a continuation after 128 student tokens, and one after 512 student
tokens. No reference answer is injected into these prompts. Both full and
repair answers must verify and terminate before the question enters the
matched learning experiment. The earliest successful cut is chosen by a
fixed rule, not downstream model accuracy.

This design holds the teacher and problem population constant. The two
training arms see equal numbers of supervised retained-vocabulary tokens,
and identical anchors. Prefix tokens are context, not targets. The remaining
treatment is whether the learner conditions its decision on the student's
failed trajectory or starts from the original question. Supervision covers
the initial continuation decision, not every token of the long verified
solution; this scope is deliberate and must remain visible in interpretation.

At least 128 independently repaired questions and 32 anchors are required.
If the threshold is missed, the result is a repair-yield experiment. Training
does not silently continue on a tiny pool or inflate the count through
multiple windows. Four fixed epochs and one adapter rank replace loss-weight
and rank sweeps. The complete artifact-plus-adapter size is measured before
generation, including the actual serialized factor dtype.

## Evaluation as a discriminating experiment

The newly introduced **Omni-MATH-2** revises the earlier benchmark and tags
nonstandard questions, including proof/image/degenerate cases. Its official
card identifies 4,181 untagged cases before further local filtering and an
Apache-2.0 license. R38 uses answer-parseable untagged problems, rejects known
historical question overlaps, and freezes 100 development plus 300 audit
questions before generation. It is a newly used population for this harness,
not a certified unseen-pretraining benchmark or an error-free answer oracle.
[7]

The audit addresses two different questions. First, does unchanged x_gdn
replicate its advantage over R34 beyond the repeatedly exposed RIMO/contest
sets? Second, does a B learning treatment surpass x_gdn rather than merely
recover a weaker base? Development/main scores nominate a learned arm before
sealed evaluation. Two audit seeds are repeated measurements on 300 questions,
not 600 independent samples.

All generation retains temperature one, thinking and a 32k cap per response.
The neutral and Qwen sampling policies remain separate on the main suite
because only temperature, cap and thinking have been confirmed by the TA.
The round does not opportunistically choose a favorable undisclosed setting
and call it the official evaluation protocol.

Failure reporting includes budget exhaustion, completed-but-unparsed answers,
and completed wrong answers, plus actual problem/answer and response excerpts.
These mechanical categories locate cases for inspection; they cannot by
themselves explain a wrong algebraic transformation, mistaken theorem or
missing constraint. Full raw generations remain available for that work.

## Interpretation and follow-up decisions

| Observation | Supported conclusion | Next substantive direction |
|---|---|---|
| A progressive beats equal-budget direct after packing | Curriculum helps this bounded learned representation | Test more independent data and longer contexts before adding formats |
| A local gains disappear after global tuning | Current global teacher-forced objective is harmful | Examine wrong-answer and termination changes; do not expand that KL recipe |
| A two-bit bridge works but ternary collapses | A precision transition remains the bottleneck | Target recurrent allocation or trained additive representation at measured bytes |
| A both schedules collapse despite local NMSE gains | Local fit is still an inadequate behavioral proxy at this budget | Longer/global learning or new representation; not another cold-codec sweep |
| B repair beats same-teacher full solution on sealed audit | Conditioning on reached student states adds value | Expand independent verified failures; study where repair transfers |
| B both lose to x_gdn | This SFT objective/data regime damages the stronger base | Investigate verifier-guided on-policy or preference learning with explicit controls |
| Too few verified matched repairs | Teacher/prefix/data yield insufficient | Improve the repair teacher or failure selection; do not claim repair learning failed |
| x_gdn loses on new audit | Prior advantage was distribution/policy-specific | Reconsider a single global graft; inspect component failures before another selector |

The strongest potential paper direction remains an empirically demonstrated
connection between recurrent dynamics, ultra-low-bit representation learning
and reasoning termination. R38 creates a more informative test of that
direction. It does not establish novelty, guaranteed frontier movement, or
exhaustion of all existing methods.

## Sources

1. Liu et al., [ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization](https://arxiv.org/html/2502.02631v1), February 2025. Precision-dependent learning behavior and budget limitations.
2. Xu et al., [Bit-by-Bit: Progressive QAT Strategy with Outlier Channel Splitting for Stable Low-Bit LLMs](https://aclanthology.org/2026.acl-long.1020/), ACL, July 2026. Prior art for progressive block QAT; not a Qwen math reproduction.
3. Chen et al., [EfficientQAT: Efficient Quantization-Aware Training for Large Language Models](https://arxiv.org/html/2407.11062v1), July 2024. Block/global decomposition inspiration.
4. Canvas, [Privileged On-Policy Self-Distillation](https://www.canvas.inc/research/privileged-self-distillation), July 2026. Verified trajectory repair prior art in a different task setting.
5. [PAST: Privileged Adaptation from Complete Student Trajectories for On-Policy Self-Distillation](https://arxiv.org/html/2608.08726v1), August 2026. Privileged-teacher adaptation; not implemented as a claimed reproduction.
6. He et al., [DeepMath-103K official dataset card](https://huggingface.co/datasets/zwhe99/DeepMath-103K), released April 2025, current card inspected September 2026. Dataset schema, licensing, revisions and reasoning solutions.
7. Ballon et al., [Omni-MATH-2 official dataset card](https://huggingface.co/datasets/martheballon/Omni-MATH-2) and [Benchmarks Saturate When The Model Becomes Smarter Than The Judge](https://arxiv.org/abs/2601.19532), January 2026. Cleaned benchmark and remaining evaluation limitations.
