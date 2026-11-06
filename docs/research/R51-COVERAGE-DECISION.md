# R51 coverage decision — 6 November 2026

**Built, unmeasured. All known methods are not exhausted.** The deadline makes
that an inappropriate success criterion: a faithful evaluation of one strong
new representation is more informative than naming many partial proxies.
Success is a size-valid A/B improvement on HMMT and separate hard transfer.
R50 remains unchanged; no job in this build reads its unfinished teacher output.

## Literature → executable treatment

| Family | Actual coverage | R51 treatment / remaining gap |
|---|---|---|
| RTN, GPTQ/GPTAQ, HQQ, SINQ, mixed precision | R48 and earlier full physical models; not all rates/schedules | Do not repeat those frozen scalar sweeps. Retained parents are controls. |
| QTIP | R48 upstream numerical core; R49 fixed-code bounded gains | Expanded per-projection LUT+SU/SV dense training. Native adapter, not official HYB/Q9. |
| AQLM | R11 cold VQ was not this algorithm | **New A/B full models**: pinned author residual k-means, full-XTX continuous fit and beam reassignment, then dense task learning. |
| PV-Tuning / global discrete code updates | R43 scalar proposal test was not PV | Still open. AQLM PTQ beam is not end-to-end PV; do not conflate them. |
| Dense reasoning distillation | Earlier sparse supervision, varied prefixes and teachers | **Matched sparse64 vs all-position CE;8k vs30k;1536 distinct stronger-teacher solutions once**. Exact full-vocabulary loss, no sampled-softmax approximation. |
| Hybrid recurrent dynamics | Native GDN tested extensively, but usually protected/frozen | **A joint centroids+small-state/norm/conv training** at charged unchanged precision. |
| YAQA / full-model-KL curvature | Diagonal Fisher/proxy tests are not YAQA | Open native-Qwen KL/Kronecker capture and optimization port. Do not label AQLM XTX as YAQA. |
| EfficientQAT / ReasoningQAT | R38/R40 adaptations, not full exposure/pipeline reproductions | Full-weight block QAT and global discrete updates remain open. Current codebook training is not their reproduction. |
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

The additive branch uses group16,3(A)/6(B)8-bit-index books per body vector,
4/8attention books. Source body=R14; embeddings/protected dynamics are inherited
from each bucket's retained parent. This changed mixture and bounded32×2048
calibration must be disclosed. Beam and codebook fitting are actual author
algorithms, but the full native-Qwen recipe is our adaptation. Not a new
algorithm claim; not evidence that the literature has been beaten.

## Stop/continue decisions

- Finish the main dense arms first; AQLM follows early, before minor controls.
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
  gap is distinct from codebook-only learning.
- [QTIP author repository](https://github.com/Cornell-RelaxML/qtip): distinguish
  compute-generated codebooks, learned tables and full HYB training.
- [YAQA author repository](https://github.com/Cornell-RelaxML/yaqa-quantization):
  a separate KL/curvature-aware quantizer, not our AQLM adaptation.
- [OpenMathReasoning dataset](https://huggingface.co/datasets/nvidia/OpenMathReasoning):
  published stronger-teacher CoTs; final-answer matching is not proof checking.
