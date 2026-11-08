# R51 coverage decision — finalized 8 November 2026

**Finalized build, unmeasured:20 trajectories, up to66 new physical candidates.**
All known methods are not exhausted. In response to the breadth request,
R51 now adds global PV and full32-layer Block-AP rather than counting another
paper citation or small proxy as an implementation.
Success is a size-valid A/B improvement on HMMT and separate hard transfer.
R50 is complete: all eight learned trajectories regressed. No R50 parent
replacement; R51 keeps its original frozen harder corpus and A/B parents.
The finalization adds matched parent-KL arms and step32 HMMT screening before
long continuation. Existing AQLM builds/data/evaluations remain compatible;
already-started128/384 training retains that schedule.

## Literature → executable treatment

| Family | Actual coverage | R51 treatment / remaining gap |
|---|---|---|
| RTN, GPTQ/GPTAQ, HQQ, SINQ, mixed precision | R48 and earlier full physical models; not all rates/schedules | Do not repeat those frozen scalar sweeps. Retained parents are controls. |
| QTIP | R48 upstream numerical core; R49 fixed-code bounded gains | Expanded per-projection LUT+SU/SV dense training. Native adapter, not official HYB/Q9. |
| AQLM | R11 cold VQ was not this algorithm | **New A/B full models**: pinned author residual k-means, full-XTX continuous fit and beam reassignment, then dense task learning. |
| PV-Tuning / global discrete code updates | R43 scalar proposal test was not PV | **New A/B native ports of author StraightThroughAdamW**: all200 full-model gradients, latent masters, codebooks/scales and beam-updated integer assignments. Fixed-code8k controls. Built, unmeasured. |
| Dense reasoning distillation | Earlier sparse supervision, varied prefixes and teachers | **Matched sparse64 vs all-position CE;8k vs30k;1536 distinct stronger-teacher solutions once**. Exact full-vocabulary loss, no sampled-softmax approximation. |
| Capability-preserving learning | R47 had an anchored outcome objective; R50 CE still regressed | **Matched A/B dense30k + full-vocabulary parent-KL on64 uniform completion sites**. Same data/LR/capacity as unanchored controls. Known regularization, not claimed invention; measured at32 before continuation. |
| Hybrid recurrent dynamics | Native GDN tested extensively, but usually protected/frozen | **A joint centroids+small-state/norm/conv training** at charged unchanged precision. |
| YAQA / full-model-KL curvature | Diagonal Fisher/proxy tests are not YAQA | Open native-Qwen KL/Kronecker capture and optimization port. Do not label AQLM XTX as YAQA. |
| EfficientQAT / block QAT | R38/R40 adaptations were not a full published-pipeline reproduction | **New32-layer Block-AP→dense E2E**. Author affine core for B; explicitly adapted ternary-tree full-weight QAT for A. One/four-layer windows, every200 projection trained. Different data/objective from paper. |
| SliderQuant / LAQuant / ReasoningQAT | Prior inspired proposals are not faithful ports | Four-layer reconstruction tests cross-boundary training, not their exact rolling scheduler, lookahead quantizer or training recipe. Remain open as distinct reproductions. |
| WISD / OnQ / QAOPD | Prior JSD/RKL and RL do not close these objectives | Open. No contrastive weak-model or on-policy importance objective silently substituted into R51. |
| QuIP#, VPTQ, EXL3 | Related proxies/trellis work, not complete native ports | Open; different representations, calibration and offline BF16 inverses are required. |
| CAT-Q/ScaleQ/LLVQ and recent low-bit work | Research audit, qualified release/architecture support | No fictitious completed experiment. Recheck runnable release before allocating scarce deadline compute. |
| Sparse/low-rank/sharing/butterfly/entropy | Many concrete recipes failed; zlib/predictive embeddings are useful | Keep precise historical results. Failed local proxies do not prove a whole family impossible. Lossless container remains reused. |

The detailed search is in the [November audit](FINAL-AB-LITERATURE-AUDIT-2026-11-05.md).
This is a finite explicit coverage ledger, not an assertion that every paper
or every implementation in each family has been inspected or tested.

## What is genuinely different now

1. Optimize every completion token, not just64 positions from a long prefix.
   Sparse sampling was not proved wrong; the matched control tests that premise.
2. Spend GPU time on new published harder teacher demonstrations, not days
   generating another small pool before any student training begins.
3. Change the learnable B representation from tiny output corrections to full
   trellis tables; change both A/B representations via genuine additive codes.
4. Select only on HMMT dev, report repeated single attempts and confirmation.
   Old MATH/GSM improvements cannot masquerade as hard-contest progress.
5. Let every additive matrix change its integer assignments under global task
   gradients; directly compare fixed-code versus author PV optimization.
6. Train the full latent weights of every native block, including four-layer
   hybrid windows, before dense global quantization-parameter training.
7. Test whether preserving the initial compressed parent's policy prevents
   R50-like regressions, rather than assuming lower teacher CE means improvement.
   The actual-model512-token initial HF probe and32-step generation locate
   gross representation/training failures; neither proves full runtime parity.

The additive branch uses group16,3(A)/6(B)8-bit-index books per body vector,
4/8attention books. Source body=R14; embeddings/protected dynamics are inherited
from each bucket's retained parent. This changed mixture and bounded32×2048
calibration must be disclosed. Beam and codebook fitting are actual author
algorithms, but the full native-Qwen recipe is our adaptation. Not a new
algorithm claim; not evidence that the literature has been beaten.

## Stop/continue decisions

- Schedule matched trust/dense arms early; AQLM/window work can use another
  GPU while a required retained-parent control is still evaluating.
- New trajectories screen at32/128/384; stop after32 if the loss in HMMT63
  correct count is at least max(8,ceil(.4*immediate-parent-correct)). This is
  a declared compute-futility rule, not statistical significance or proof of
  irrecoverability. Keep step32 eligible and label later steps unrun.
- Zero A pre-training HMMT does not veto its planned codebook recovery.
- Oversize artifacts are labeled ineligible; no byte-accounting exceptions.
- Best checkpoint per trajectory, then top2 new trajectories/bucket plus
  retained parents receive the expensive confirmation suite.
- If a genuine gain emerges, deepen that mechanism; do not demand an unrelated
  method switch merely to make the next round sound novel.
- Reserve the final several days for the actual submission artifact and
  official eval.sh. More method names cannot compensate for missing that step.

## Primary sources checked

- [AQLM author repository](https://github.com/Vahe1994/AQLM), pin
  `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2`; Apache2.
  R51 calls its `QuantizedWeight`, residual k-means and full-XTX beam search.
- [PV-Tuning paper](https://arxiv.org/abs/2405.14852): the global discrete-training
  gap is distinct from codebook-only learning. R51 now calls its released
  optimizer in the pinned AQLM repository, with portable BF16 forward/decode.
- [EfficientQAT author repository](https://github.com/OpenGVLab/EfficientQAT),
  pin `39f37f3b6053681c9b1cd4c9dcaf692d8999459e`; native Block-AP/E2E adaptation.
- [QTIP author repository](https://github.com/Cornell-RelaxML/qtip): distinguish
  compute-generated codebooks, learned tables and full HYB training.
- [YAQA author repository](https://github.com/Cornell-RelaxML/yaqa-quantization):
  a separate KL/curvature-aware quantizer, not our AQLM adaptation.
- [OpenMathReasoning dataset](https://huggingface.co/datasets/nvidia/OpenMathReasoning):
  published stronger-teacher CoTs; final-answer matching is not proof checking.

## Why the remaining names are not marked exhausted

The YAQA author code uses two-sided KL/Kronecker Hessians and LDLQ2 feedback,
not just input XTX. Its Llama collection/kernel pipeline needs a separate native
GDN adaptation. WISD's released objective requires aligned original/weak-model
scores on fixed rollout support, not ordinary teacher CE. Neither is silently
approximated here. QuIP#/VPTQ/EXL3, true AWQ scaling, OnQ/QAOPD and the distinct
transform/sparse codecs also remain explicitly unported in this round. That is
a real remaining gap, not a claim they are impossible or covered by a cousin.
The current executable campaign closes the global-discrete and full-block
capacity gaps while preserving time for actual measurement and submission.
