# Published-method coverage audit — 25 October 2026

Status: **RESEARCHED — NOT EXPERIMENTAL RESULTS**

## Current-status pointer — 5 November

The dated tables below are historical. R48/R49 have since measured actual
HQQ/SINQ/GPTQ/GPTAQ and untuned QTIP. See the
[updated A/B literature audit](FINAL-AB-LITERATURE-AUDIT-2026-11-05.md) for
remaining faithful-method gaps and new sources; do not read the original
“QTIP remains untested” row as current status. R50 is ongoing and unchanged.

## Implementation update — 26 October

The table below preserves the 25October search. [R47 is now reviewed](../../experiments/rounds/r47_outcome_learning/ANALYSIS.md):
no broad gain from its frozen-base RL/CE recipes. [R48](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r48_canonical_frontier/ROUND.md)
now implements33 configurations (A6/B14/C13), not the entire56-slot proposal:
actual HQQ/SINQ/GPTQ/GPTAQ, QTIP's3INST/V1 full-Hessian LDLQ **without fine-tuning**,
long-calibration/deeper-rate controls, attributed QUASAR and Nota Qwen3.5 author
models and four QUASAR recompressions. Tiny native export/parity tests are not
full-model accuracy measurements. No new original full-parameter training,
YAQA, EXL3, AWQ, Qronos or faithful AQLM/PV/VPTQ implementation is implied.
Thus the coverage gap has narrowed in code, not yet in measured evidence.

## Original audit decision — 25 October (preserved)

**We have not exhausted modern compression.** The repository contains useful
physical models, but its number of rounds overstates its coverage of independent
algorithms. Some named methods were only inspirations for small proxies; other
negative results used little data or selected the unchanged initial model.
The next campaign should compare actual upstream algorithms before inventing
another variant of our mixed scalar grid plus low-rank correction.

[R48 proposal](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r48_canonical_frontier/ROUND.md) separates
fast B/C comparisons, expensive A representations, and substantive training.
At the time of this audit R47 was running/unmeasured; the implementation update
above supersedes that status. Neither published submissions nor historical
results are changed. This document is not a claim of beating the literature.

## What our records actually establish

| Claimed family | Evidence in this repository | Correct interpretation |
|---|---|---|
| QTIP / trellis | `frontier_closure.parity_lattice_quantize`; R24 local gains, then 0/30 | A parity-constrained small lattice proxy, not QTIP's trellis, incoherence processing and Hessian-aware rounding. The proxy failed; QTIP remains untested here. |
| AQLM / vector quantization | `extreme_quant.py` explicitly disclaims AQLM reproduction; R11 cold weight-only VQ | Not activation-aware additive codebook optimization with the published reconstruction/training procedure. |
| PV-Tuning | R43 accepted scalar-code/precision proposals | PV-inspired, not the published joint continuous/discrete additive-quantization optimizer. |
| GPTQv2 / GPTAQ | Historical logs print `FORMAT.GPTQ_V2` | A serialization conversion is not evidence of the asymmetric-calibration algorithm. No faithful recorded GPTAQ run found. |
| YAQA | R17 diagonal Fisher allocation | Not the layerwise Kronecker-factored full-model-KL Hessian used by YAQA. |
| SpQR / SqueezeLLM | R26 sparse residuals and earlier outlier ideas | Related design ingredients, not faithful implementations. |
| NanoQuant / TWLA | R24 source-pinned but project-native bounded tensor ports | Pinning upstream source did not make the executed proxy a full upstream pipeline. NanoQuant proxy scored0/12; TWLA proxy was size-rejected. Preserve those results, not universal family closure. |
| QuaRot / SpinQuant / FlatQuant | Hadamard/gauge/butterfly experiments and citations | Not enough to claim the published network-level transforms, calibration and training were tested. |
| EfficientQAT | R38 explicitly says adaptation; R40 rotates a subset of trainable latent weights | Not a complete reproduction of block-all-parameter training followed by end-to-end quantization-parameter training. |
| Full-weight QAD | R28 global arms selected step zero, changing no deployed codes | That schedule failed. It does not close persistent-optimizer, adequately trained full-parameter QAT. |
| GPTQ, AutoRound | Real quantization and physical generation in previous rounds | Tested families. New matched-budget runs are controls, not new discoveries. |
| R47 outcome learning | Rank2 B / rank16 C on frozen compressed bases, up to 768 selected questions/arm | A genuine objective change, not a test of unrestricted full-parameter RL or QAT. Await results. |

Read the original evidence, not just this table:
[R24](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r24_frontier_closure/ROUND.md),
[post-R40 retrospective](POST-R40-GLOBAL-RETROSPECTIVE.md),
[R43](../../experiments/rounds/r43_accepted_discrete/ANALYSIS.md),
[R46](../../experiments/rounds/r46_verified_continuations/ANALYSIS.md),
[R47](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r47_outcome_learning/ROUND.md).
Repository searches are evidence of what is recorded, not proof that no
unrecorded server experiment ever occurred.

## Primary-source search: important omissions

All links below were consulted on 25 October 2026. Availability is not a
Pandu compatibility test. Pin commits when implementing; retain attribution
and licenses, including upstream copyleft obligations where applicable.

| Method / source | Why it differs from what we ran | Implementation boundary |
|---|---|---|
| [QTIP](https://github.com/Cornell-RelaxML/qtip) | Incoherence processing, stateful trellis codes and Hessian-aware quantization | Port upstream algorithm to the native hybrid decoder; do not replace it with our parity proxy. |
| [YAQA](https://github.com/Cornell-RelaxML/yaqa-quantization) | Changes the curvature objective toward preserving full-model outputs; available QTIP-based code | Full-model-KL curvature collection is materially different from diagonal activation/Fisher allocation. Qwen3.5 port remains necessary. |
| [EXL3](https://github.com/turboderp-org/exllamav3) | Practical QTIP-derived codec; upstream explicitly lists Qwen3.5 support | Particularly promising integration path. It is not identical to canonical QTIP. Verify an ordinary-HF BF16 inverse export before treating it as a TA-compatible result. |
| [GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ) | Asymmetric calibration compensates errors accumulated in preceding quantized layers | Formerly called GPTQv2; upstream illustrates the algorithm flag `v2=True`. Inspect our pinned GPTQModel before assuming support; `GPTQ_V2` file format is unrelated evidence. |
| [Qronos](https://xilinx.github.io/brevitas/v0.12.1/papers/qronos.html) | Explicit correction and diffusion of preceding-layer and current-rounding errors | Official examples include 3/4-bit and extreme low-bit cases. Their old Transformers/ROCm recipe cannot be installed over our live stack. Port the numerical core. |
| [AWQ](https://github.com/mit-han-lab/llm-awq) | Activation-aware scaling/search, distinct from plain GPTQ | No dedicated recorded run found. PEFT's AWQ dispatcher is not an experiment. |
| [HQQ](https://github.com/dropbox/hqq) | Calibration-free half-quadratic optimization | Useful independent low-cost baseline with dequantization primitives. No dedicated recorded run found. |
| [SINQ](https://github.com/huawei-csl/SINQ) | Sinkhorn-style variance balancing before quantization | Not our R24 diagonal KronQ proxy. Verify native hybrid coverage and inverse scaling. |
| [AQLM + PV-Tuning](https://github.com/Vahe1994/AQLM) | Additive codebooks, activation reconstruction and joint code/continuous optimization | Strong A/B priority. A nominal two-bit model is not automatically a legal 10% checkpoint; count embeddings, scales and codebooks. |
| [VPTQ](https://github.com/microsoft/VPTQ) | Second-order vector quantization, residuals and outliers | Use its algorithm code, not just inference kernels or a fresh weight-only k-means proxy. |
| [NanoQuant](https://github.com/SamsungLabs/NanoQuant), [TWLA](https://github.com/Kishon-zzx/TWLA) | Upstream binary-factor reconstruction or ternary-weight pipeline, beyond R24's bounded ports | Include actual reconstruction/training where prescribed. TWLA's weight-only adaptation must not claim low-bit activation results; nominal ternary weights do not prove A eligibility. |
| [QuIP#](https://github.com/Cornell-RelaxML/quip-sharp) | Incoherence plus lattice codebooks and reconstruction | A separate B control; our small lattice experiments do not close it. |
| [SpQR](https://github.com/Vahe1994/SpQR), [SqueezeLLM](https://github.com/SqueezeAILab/SqueezeLLM) | Published dense/sparse quantization with sensitivity-aware protection | Charge exceptions/indices; compare whole models, not representative-matrix MSE alone. |
| [OmniQuant](https://github.com/OpenGVLab/OmniQuant) | Learned clipping and equivalent transformations | Native implementation is older; a Qwen port must preserve its optimization rather than reuse our previous gauge transform and rename it. |
| [QuaRot](https://github.com/spcl/QuaRot), [SpinQuant](https://github.com/facebookresearch/SpinQuant), [FlatQuant](https://github.com/ruikangliu/FlatQuant) | Fixed/learned rotations or invertible transforms | Their W/A/KV results do not transfer automatically to our weight-only, BF16-restored setting. Label the proposed variants as adaptations. |
| [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | Independent imatrix-assisted mixed-format engineering baseline | GGUF is a container, not one algorithm. Preserve exact format, per-tensor choices and inverse permutations in the BF16 export. |
| [Qwen3.5 NVFP4 recipe](https://docs.vllm.ai/projects/llm-compressor/en/latest/key-models/qwen3.5/) | A supported floating-point weight format baseline on this architecture | Evaluate W4A16 after BF16 reconstruction; do not require native FP4 acceleration on Ada or transfer W4A4 claims. |

### Training methods and a same-base external control

[QUASAR](https://github.com/vincentcounathe/quasar-qat) adjusts reconstruction
inside QAT using clipping search and optimizer-second-moment-weighted fitting.
Its code includes standard-QAT controls and a sharded trainer. This gives a
concrete alternative to our frozen-base residual training, not a guarantee of
better math accuracy.

The authors also publish
[Qwen3.5-4B QUASAR NVFP4 W4A16](https://huggingface.co/QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4).
The card identifies the Qwen3.5-4B parent, approximately 120M distillation
tokens, and quantization of 200 large decoder projections, retaining small
gates/norms and other components. It reports validation on a newer vLLM/H100
stack, not our stack. Inspect the files, provenance, charged size and BF16
inverse conversion before evaluation. Keep it an **attributed external
baseline**, not our algorithm or an automatically eligible submission.
Its reported scores use a different protocol; do not compare them numerically
with our main560 percentage.

A second same-base external control is
[Nota AI's Qwen3.5-4B QAD W4A16](https://huggingface.co/nota-ai/Qwen3.5-4B-QAD-W4A16).
The author's card identifies AWQ initialization and a QAD target separately
from speculative-drafter work. Evaluate the target alone. The inspected
[file listing](https://huggingface.co/nota-ai/Qwen3.5-4B-QAD-W4A16/tree/main)
shows a4.19GB weight file: **not C-eligible as uploaded**. Any legal text-only
repack must preserve the intended decoded model and be measured independently.
The existing R28 citation to this work is not evaluation of this trained model.
Its training data is gated; do not imply we downloaded or accepted its terms.

[EfficientQAT](https://github.com/OpenGVLab/EfficientQAT) warrants its actual
two-stage training control. [LAQuant](https://arxiv.org/abs/2605.08755)
motivates native one-layer-lookahead reconstruction on reasoning data.
[ReQAT](https://arxiv.org/abs/2606.15682) targets W4A4KV4 and combines several
ingredients. Testing selective entropy loss in our weight-only pipeline would
test an **adapted component**, not reproduce or exhaust ReQAT.

[OA-EM](https://arxiv.org/abs/2604.08118) specifically studies poor additive
codebook initialization that survives subsequent search/PV-Tuning. This is
relevant to A's repeated cold-start failures. No usable official implementation
was verified in this search: any paper-based implementation needs equation-level
review and an ordinary-initialization control before being called faithful.

## What may be keeping us in a narrow search region

1. **Representation lock-in.** Many B treatments start from the same scalar
   codes; small residuals cannot establish that another codec is inferior.
2. **Training-capacity and data restrictions we imposed ourselves.** Small
   ranks, repeated tiny failure pools, sparse prediction sites and short
   schedules are practical choices, not course rules. R47 relaxes some of
   them, but does not test full-model training at publication-scale exposure.
3. **Proxy-to-generation mismatch.** R24/R26 and later runs show that local
   MSE and teacher agreement alone cannot rank long mathematical trajectories.
4. **Incorrect closure labels.** “Our simplified implementation failed” was
   sometimes recorded as “this whole algorithm family is dead.” Correct that
   without erasing the measured negative result.
5. **C's source ceiling.** R45 short-BF16 main523/560 versus C-uniform6 525/560
   suggests little room from compression fidelity on that panel alone. B's
   508/560 leaves more compression loss. These are matched observations, not
   statistically established ceilings; train a better source as well.

None of these establish the sole cause of the plateau. Neither benchmark
saturation nor superiority to all published compressors has been demonstrated.

## Remaining tree ideas: explicit dispositions, not false exhaustion

The pre-edit lookup returned 33 OPEN nodes, including duplicate family nodes
and measured historical variants. They are not 33 independent ready algorithms.

| Tree family | Disposition for R48 |
|---|---|
| Lookahead, trace-aligned repair, genuine global QAT, better codebooks | Included as distinct depth comparisons. |
| Large-pool outcome/preference, OXA/Recover-LoRA/TrajFusion/SimPO, true late credit | R47 is the pending outcome-learning control. Do not launch five more frozen-base preference variants before reading it; keep distinct algorithms untested, not “covered by R47.” |
| CKA/direct GDN-state supervision, HART, progressive B→A homotopy | Deferred until a stronger representation/initialization is measured. Previous surrogates did not close direct state supervision or transported-codebook homotopy. |
| Semantic-context ANS | Still open. First compare actual bytes/restore time of existing lossless codecs on winning streams; a learned context model is a separate project, not an accuracy intervention by itself. |
| HyperQuant, VQRound, ADMM-Q, ReRound | Faithful implementations still not established here. Prioritize available upstream codecs; these remain explicitly deferred, not failed or silently replaced by generic rounding. |
| [Proteus](https://github.com/YZW-explorer/Proteus), [CurveTQ](https://arxiv.org/abs/2610.09212) | Proteus's inspected repo is a release-in-progress placeholder; no usable CurveTQ code was verified. Paper/release watchlist, not executable campaign arms. |
| KV-only compression, speculative decoding, attention kernels | Primarily a separate Track2 runtime question; cannot claim a Track1 weight-accuracy advance from them. |
| Previously measured pruning/sharing/low-rank/texture recipes | Preserve negatives; reopening needs changed data/architecture/training, not a different label. |

**Exhaustion means completing a named, versioned comparison under stated
budgets. It cannot mean proving all possible algorithms or all tree descendants
unhelpful.** The campaign's first deliverable is useful whole-model comparisons,
not a claim that 56 proposal slots are already implemented.
