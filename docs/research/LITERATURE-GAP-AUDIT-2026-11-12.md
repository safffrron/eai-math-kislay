# Literature gaps and research-process correction — 12 November 2026

Scope: research audit, not a new runner. R51 is ongoing and unchanged. Final
submission is Track 1, 10% and 20%, on HMMT-level problems, due 23 November.
No method below is a measured improvement on our models unless explicitly stated.

## 1. What went wrong in our searches

The user's WaterSIC and Deletion Tuning questions exposed real omissions.
Searching the research/planning records, round descriptions, implementation and
reference directories found no previous named coverage of either, or of the
additional methods in section 2. This describes the repository evidence, not
an assertion about every prior conversation or an exhaustive bibliographic search.

The documentary evidence supports four process failures:

1. **Anchoring on familiar implementations.** Searches repeatedly returned to
   GPTQ, mixed precision, trellis codes and low-rank recovery. We did not
   consistently follow references and related work into entropy-constrained
   quantization, lattice overflow handling, or alternative gradient estimators.
   WaterSIC's references alone expose several of these connections.
2. **Family-level closure was too broad.** A tested ternary quantizer does not
   test every ternary training objective. A zlib container does not test a
   quantizer designed for entropy coding. A small proxy does not constitute
   a full-model reproduction. For example, the historical out-of-box tree
   checks off LiftQuant while R28 documents a bounded LiftQuant-style screen.
   That screen is evidence about its adaptation, not a rejection of LiftQuant.
3. **Discovery and feasibility became conflated.** A method that needs a native
   GDN port or a different offline decoder should remain a recorded open item,
   even when we choose not to spend deadline compute on it.
4. **Freshness checks were insufficient.** Deletion Tuning appeared after the
   November 5 audit. WaterSIC, HESTIA, Tequila and LFQ did not. Recency explains
   some omissions, but cannot excuse the older ones.

The October 25 and November 5 audits and the November 8 R51 coverage decision
already acknowledge many incomplete reproductions. That was progress, not proof
of comprehensive coverage. A large number of arms is not the same thing as a
large number of independent, adequately tested mechanisms.

Evidence: [October audit](PTQ-COVERAGE-AUDIT-2026-10-25.md),
[November audit](FINAL-AB-LITERATURE-AUDIT-2026-11-05.md),
[R51 coverage decision](R51-COVERAGE-DECISION.md),
[R28 design/results](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r28_global_frontier/ROUND.md).

## 2. Newly identified gaps: mechanisms, not just names

All rows are **reviewed, not implemented/tested here**. Author code availability
does not establish Qwen3.5 compatibility. Priorities are our deadline judgments,
not claims made by the papers. Sources were checked on November 12.

| Paper / identifier | What is distinct from our existing work | A/B relevance and limitation | Release checked |
|---|---|---|---|
| [WaterSIC, 2603.04956](https://arxiv.org/html/2603.04956v2) | Covariance-aware channel step sizes, successive error cancellation, and unbounded integer values intended for entropy coding. Not just fixed-width quantization followed by zlib. | High-priority representation test for A/B. Layer rate-distortion theory and reported entropy do not guarantee HMMT accuracy or a size-valid whole checkpoint. | [Author code](https://github.com/egorlifar/watersic) |
| [GPTQ-Babai / HPTQ / SSQR, 2507.18553](https://arxiv.org/html/2507.18553v4) | Lattice interpretation exposes clipping failures; overflow-tolerant representations use Huffman coding or sparse corrections. | Useful B comparator and diagnostic for WaterSIC. Charge every overflow, index and scale; vanilla GPTQ is not this treatment. | [Author code](https://github.com/IST-DASLab/GPTQ-Babai) |
| [EntQuant / Float8 at 2 Bits, 2601.22787](https://arxiv.org/html/2601.22787v2) | Shapes quantization for a low-entropy distribution of 8-bit values, then entropy-encodes it. | A genuinely different B storage direction. It is lossy quantization plus lossless coding, not lossless conversion of arbitrary BF16 to two bits. | [Author code](https://github.com/merantix-momentum/entquant); nvCOMP/CUDA dependencies mean portable offline export needs attention. |
| [LFQ, 2605.29756](https://arxiv.org/html/2605.29756v1) | Optimizes final-block quantization using the output distribution through the LM head rather than only hidden-state reconstruction. | High-priority bounded B experiment using the actual deployed head. Including the head in the objective does not mean the paper trains every head weight. | [Intel AutoRound integration](https://github.com/intel/auto-round/blob/main/docs/algorithm_combinations.md) documents `--enable_lfq`; not yet exercised in our pinned runtime. |
| [Deletion Tuning, 2611.10866](https://arxiv.org/html/2611.10866v1) | Learns which MLP gate-projection weights to zero while leaving surviving values unchanged. | A new recovery mechanism on a viable compressed B parent. The small mask is an adaptation, not a standalone 10%-size model; the base and mask both count. Training mask logits can be expensive. | [Author code](https://github.com/agentic-learning-ai-lab/deleting-weights), with GRPO/SFT/self-distillation paths. |
| [HESTIA, 2601.20745](https://arxiv.org/html/2601.20745v1) | Differentiable soft quantization hardens on tensor-specific schedules informed by Hessian traces. | Relevant A training mechanism; different from generic annealing. Main experiments use billions of training tokens, so a short port cannot reproduce or refute that result. | [Author code](https://github.com/hestia2026/Hestia) |
| [Tequila, 2509.23809](https://arxiv.org/html/2509.23809v2) | Gives ternary dead-zone weights a useful gradient path through a precomputable output-bias contribution. | Relevant to A's trainability, but bias-free Qwen projections require an exact compatible export. Do not silently drop the learned bias. Published training is much larger than our short recovery runs. | [Author code](https://github.com/Tencent/AngelSlim/tree/tequila/TernaryQuant) |
| [WinQ, 2605.17471](https://arxiv.org/abs/2605.17471) | Periodically interpolates latent weights toward quantized weights, with noise regularization, to improve low-bit QAT optimization. | A/B controlled optimizer change where full latent weights exist. The paper's speedup does not predict our server runtime or prove our plateau is an optimization saddle. | [Author code](https://github.com/facebookresearch/WinQ) |
| [GuidedQuant, 2505.07004](https://arxiv.org/abs/2505.07004) | Uses end-loss gradient information for quantization while retaining dependencies between weights. | Another task-sensitive quantizer, not equivalent to our diagonal Fisher allocation. Compare against the already-open YAQA direction before funding two similar ports. | [Author code](https://github.com/snu-mllab/GuidedQuant) |
| [SHq, 2611.02966](https://arxiv.org/html/2611.02966v1) | A compact learnable nonuniform grid changes spacing and asymmetry instead of using a fixed uniform grid. | Small independent scalar baseline for B; not a reason to repeat a huge bit-width sweep. No Qwen3.5/HMMT conclusion established here. | No official implementation verified in this audit. |

WaterSIC and GPTQ-Babai/HPTQ are related, not identical. Likewise, HESTIA,
Tequila and WinQ target different parts of training. Grouping them by
mechanism helps select useful controls; it must not mark unrun papers complete.

## 3. Additional leads and false positives

- [QuEST, 2502.05003](https://arxiv.org/abs/2502.05003) was also absent by name.
  It combines distribution normalization/fitting with a trust gradient estimator
  for very-low-bit training. [Author code](https://github.com/IST-DASLab/QuEST)
  is linked by the paper. Its training/scaling results are background evidence,
  not a ready-made low-cost conversion of our existing Qwen checkpoint.
- [NestQuant, 2502.09720](https://arxiv.org/abs/2502.09720) uses nested lattice
  quantization for weights and activations. This is another untested representation,
  with published emphasis on 4-bit matrix multiplication. Lower deadline priority
  than the storage-specific alternatives above. Do not confuse it with the
  unrelated integer-nesting DNN paper that shares the name.
- [BF16 weight sticking and stochastic rounding, 2611.13545](https://arxiv.org/html/2611.13545v1)
  suggests an inexpensive diagnostic: measure how often optimizer updates change
  the effective BF16 forward weights. FP32 master updates alone do not ensure
  the rounded forward values move. R51 already keeps FP32 trainable values;
  this is **not** evidence that it lacks master weights, nor an explanation of
  its CPU/CUDA initialization discrepancy. R22 stochastic rounding was a
  different, post-hoc quantization experiment.
- [Multiple Ticket Hypothesis, 2602.01599](https://arxiv.org/abs/2602.01599)
  motivates random sparse-weight training as a comparison for learned deletion.
  Sparse updates and weight deletion are different; neither avoids storing the
  base. A native training implementation was not audited here.
- [SteerDistill, 2611.13410](https://arxiv.org/abs/2611.13410) studies targeted
  teacher intervention in failed agent trajectories. It is adjacent to our
  earlier repair work, but agent results do not establish HMMT improvement.
- [StrataFlux, 2611.08363](https://arxiv.org/abs/2611.08363) is a useful
  counterexample to headline-driven selection: additional precision is streamed
  from host storage. Low GPU-resident bits are not the total checkpoint size.
  Its full representation must count under Track 1; custom runtime streaming
  is not the ordinary offline-BF16 submission interface.

## 4. Known and still open is not the same as missed

WISD, OnQ, QAOPD, YAQA, QuIP#, VPTQ, EXL3, CAT-Q/ScaleQ, ParetoQ and the
Reasoning-QAT systematic study were already in our records. They must not be
presented as new discoveries or as completed reproductions.

- [WISD](https://arxiv.org/html/2610.38681v1) is especially relevant because it
  reports Qwen3.5-4B HMMT gains. However, its improved student and evaluation
  policy do not demonstrate a size-valid 10%/20% model under our policy. The
  compressed adaptation remains an experiment, not a transferable score.
- [OnQ](https://arxiv.org/html/2610.29378v1) addresses quantized reasoning with
  student-generated prefixes, a dynamic KL objective and length scheduling.
  Prior ordinary JSD/RKL experiments do not exhaust that recipe. No author
  training repository was verified from the paper in this audit.
- [CAT-Q's current README](https://github.com/IntelChina-AI/BitTern/tree/main/projects/cat-q)
  still separates released checkpoints/inference/evaluation from training code
  to be released separately. A downloadable model is not proof that its native
  Qwen3.5 training pipeline is available. Its deployment also illustrates why
  nominal ternary entropy and actual packed bits must be distinguished.

The [R51 decision](R51-COVERAGE-DECISION.md) remains the implementation-status
reference: global PV, AQLM and full-block training are built adaptations awaiting
results, not literature-leading algorithms already demonstrated here.

## 5. What the evidence does and does not say about our plateau

There is evidence of incomplete algorithm coverage, limited faithful
reproduction, objective/metric mismatch, and repeated use of narrow recovery
parameterizations. There is **not** evidence that one newly found paper explains
every failed round, or that the benchmark is saturated.

Two especially valuable hypotheses are now distinguishable:

1. **Representation bottleneck:** an entropy-aware quantizer might preserve
   more useful information at the same complete artifact size.
2. **Learning/objective bottleneck:** a model with usable knowledge might need
   a different update path or output-aware objective, not another tile allocation.

Test these against unchanged compressed parents. Do not combine a new quantizer,
new data, new teacher and new optimizer in one arm and then infer which worked.
The deployed embedding/head representation matters for logit-aware experiments;
its being a bottleneck is a hypothesis, not an established failure diagnosis.

## 6. Deadline-aware recommendation, not another unbounded mega-round

After R51 evidence, prioritize:

1. **New rate-distortion direction:** WaterSIC with an overflow-tolerant
   HPTQ-style comparator; consider EntQuant if its decoder cost is manageable.
   Build actual artifacts before interpreting a nominal-bit accuracy advantage.
2. **Bounded B recovery:** LFQ on the deployed final-block/head path, and a
   separate Deletion Tuning arm on a viable parent. The latter must apply the
   learned mask to native weights exactly; zeroing trellis codes is not the same.
3. **One informed A training change:** choose a soft-to-hard schedule or WinQ
   based on R51's losses, assignment changes and effective-weight movement.
   Tequila is conditional on an exact supported bias export. Do not split the
   remaining time among several undertrained billion-token recipes.
4. **Keep one reasoning-specific open direction:** WISD or OnQ, selected by
   native implementation cost and the observed failure mode, not headline scores.

HMMT dev drives decisions; retain disjoint hard confirmation and report
per-question errors, truncation, repeats/seeds, policy and full bytes. Reserve
time for the exact submission artifact and official verification. No guaranteed
improvement, published-method dominance, or complete literature exhaustion is
claimed by this audit.

## 7. Minimal process change

For each future candidate, record the paper identifier, distinct mechanism,
source/code date, actual implementation status, matched baseline, architecture,
training-token budget, complete bytes and evaluation policy. Follow relevant
references and subsequent work instead of relying only on broad keyword search.

Use separate statuses: discovered → reviewed → code inspected → native port →
full physical evaluation. A failed adaptation stays a failed adaptation; it
does not close the whole research family. This document is a research ledger,
not a new automation layer or a change to the running R51 campaign.
