# Final A/B literature audit — 5 November 2026

Status: **RESEARCHED — NOT IMPLEMENTED OR MEASURED**

## Decision in one minute

**We have not exhausted useful compression or reasoning-training methods.**
The strongest omissions are not another tiny bit-allocation sweep. They are:

1. A complete learned QTIP pipeline / YAQA for B, where untuned QTIP already
   helped us; EXL3 is a practical independent implementation control.
2. Real low-bit representation training for A: additive codebooks plus
   PV-Tuning, or staged block/full quantization training. Our fixed codes,
   small corrections and brief proxy runs do not close these families.
3. A materially larger, harder, decontaminated training distribution and more
   supervised positions. Long context alone is not dense long-reasoning training.
4. New reasoning objectives: **WISD**, **OnQ**, and **QAOPD** deserve attention,
   with explicit differences from our previous on-policy distillation.
5. New ultra-low-bit candidates **CAT-Q/ScaleQ** and **LLVQ**, but with serious
   release/port/budget qualifications. Do not promise turnkey implementations.

The final target is **Track 1, A10% and B20%, HMMT-level reasoning**, due
23 November 2026 at 11:59 pm (announcement does not state timezone).
C is now a teacher/control only. **R50 remains unchanged and ongoing.**
This audit starts no jobs, installs no packages, downloads no model weights,
and does not modify frozen submissions.

## Scope and evidence standard

Search covered scalar/vector/trellis/lattice quantization; learned rounding and
curvature; QAT and low-bit reasoning recovery; teachers/data/curricula; hybrid
recurrent architecture; sparse/low-rank/structural compression; entropy coding;
and evaluation/export constraints. Sources include original papers, author
repositories and dataset cards, with a late-October search refresh. University,
industrial and independent implementations were checked, not just lab blogs.

This is a broad audit, **not a claim to have read every paper or inspected every
line of every upstream repository**. Code availability below means a relevant
implementation was visible, not that it ran on Pandu. Papers and repositories
can change; pin exact revisions before implementation. Published accuracy is
not an estimate of our score unless model, artifact size, prompts, questions,
sampling, context budget and checker are matched.

Repository comparison uses the [October coverage audit](PTQ-COVERAGE-AUDIT-2026-10-25.md),
[post-R40 retrospective](POST-R40-GLOBAL-RETROSPECTIVE.md),
[cross-domain tree](out-of-the-box.md),
[R48 review](../../experiments/rounds/r48_canonical_frontier/ANALYSIS.md),
[R49 review](../../experiments/rounds/r49_precision_recovery/ANALYSIS.md), and
[R50 contract](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r50_stronger_teacher/ROUND.md).
“Open” means no faithful measured implementation was established by those
records; it does not assert that an unrecorded server experiment never happened.

## 1. What our own evidence actually says

### A useful codec change worked; proxy closure was misleading

R48's actual, untuned QTIP improved B main/GSM/fresh versus the old tile model.
The earlier failed parity-lattice proxy did not predict that outcome.
Nevertheless QTIP did not improve the mixed contest panel. R49 out4 then
improved contest responses 69→76/126, but **six extra successes were AIME and
only one was HMMT**, across two seeds of the same 63 questions. We must re-rank
on explicit HMMT rather than assume the aggregate winner is the new target's
winner. R49 out4 also lost five main answers versus QTIP; no universal dominance.

R49's cold A variants all scored 0/32. The functioning retained A scored
243/560 main but only 3/126 contest responses. That is not benchmark saturation:
the hard-reasoning problem remains largely unsolved at A's actual budget.

### The current training budget is smaller than the context length suggests

The executable [R50 trainer](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/scripts/267_train_round50.py) uses
384 optimizer steps, accumulation 4, and at most 64 next-token targets per
example. Therefore its final export sees at most:

`384 × 4 × 64 = 98,304 directly supervised token positions per trajectory`.

That is 1,536 example presentations, not 1,536 independent problems; its pool
has 1,024 questions. The 128-step export is on the same trajectory, not another
independent training run. Full preceding prefixes are processed and receive
backpropagated gradients, so **this is not training on isolated tokens**.
But a 30k prefix does not mean 30k direct prediction targets. Half the sampled
sites emphasize the last quarter of the available completion.

B updates rank16 residuals; A updates existing centroids/residuals with fixed
assignments. These are practical memory choices, not assignment restrictions.
Sparse target sampling can be a useful estimator; we have not proved that it
causes the plateau. We also have not tested it against adequately funded dense
or chunked-target training at matched compute. That comparison is now important.

### Distinguish failed recipes from untested methods

| Recorded experiment | What it does **not** establish |
|---|---|
| R48 QTIP 3INST/V1, full-Hessian LDLQ | No HYB/tunable-table study or complete published fine-tuning pipeline. |
| R49 input/output channel gains | Not the full QTIP optimization schedule; the implementation rescales decoded native weights, with fixed codes and clamped gains. |
| R11 cold VQ; R43 scalar code proposals | Not AQLM activation-aware additive quantization or published PV-Tuning. |
| R17 diagonal Fisher; R24 diagonal KronQ proxy | Not YAQA's full-model-KL Kronecker curvature. |
| R38/R40 grouped/rotating QAT adaptations | Not a complete EfficientQAT or ReasoningQAT reproduction with their exposure and optimization. |
| R44 JSD/RKL; R47 frozen-base RL | Genuine experiments, but not all on-policy objectives, full-weight learning, or large-pool RL. |
| R26 butterfly local error reduction, then generation collapse | Closes that recipe, not learned transforms or recurrence-aware training universally. |

## 2. Compression coverage ledger

Priority labels: **near** = plausible next-campaign candidate; **conditional** =
requires an explicit port/data/size feasibility decision; **reserve** = real
unexplored method, but not first use of the remaining deadline. These are research
judgments, not measured rankings. A method's nominal bit width never establishes
10% or 20% eligibility: charge embeddings, scales, codebooks, indices, residuals
and all required reconstruction data.

### A. Trellises, vector codebooks, lattices and curvature

| Method / primary source | Distinct opportunity and our coverage | Readiness / judgment |
|---|---|---|
| [QTIP](https://github.com/Cornell-RelaxML/qtip) | R48 ran 3INST/V1 without fine-tuning. Upstream also supplies HYB with tunable lookup tables and a quantize/fine-tune pipeline. Complete that comparison rather than calling our channel gains “full QTIP.” | Author code; native hybrid port needed. **Near, B.** Hold source/data/bytes fixed first. |
| [YAQA](https://github.com/Cornell-RelaxML/yaqa-quantization) | QTIP-compatible rounding guided by Kronecker-factored curvature of full-model KL, not just layer reconstruction. | Author code; Llama-oriented Hessian capture needs Qwen adaptation. **Near/conditional, B.** Proxy KL gain still requires generation. |
| [EXL3](https://github.com/turboderp-org/exllamav3) | Independent QTIP-derived practical codec. Upstream explicitly lists Qwen3.5 support. | Runnable upstream conversion is promising; exact ordinary-HF BF16 reconstruction for our evaluator remains unverified. **Near alternative B control**, not an independent mathematical family. |
| [AQLM / PV-Tuning](https://github.com/Vahe1994/AQLM) | Sum multiple codebook vectors, optimize activation reconstruction, then jointly update discrete assignments and continuous values. Different from weight-only k-means and our scalar-code proposals. | Author training code. **Conditional, high-value A/B.** Larger vector groups/lower code rate must fit physical A before expensive training. |
| [VPTQ](https://github.com/microsoft/VPTQ) | Second-order vector quantization with residual codebooks/outlier handling. | Algorithm is on a separate linked branch; repository marked archived October26. **Reserve**, not dead. Large-model sub2-bit results do not prove 4B A viability. |
| [QuIP#](https://github.com/Cornell-RelaxML/quip-sharp) | Incoherence processing, E8 lattice coding and reconstruction training. | Author code. Independent lattice baseline remains open; lower priority than finishing successful QTIP. |
| [LLVQ](https://arxiv.org/abs/2603.11021) | 24-dimensional Leech-lattice coding, implicit indexing and Hessian-aware error compensation; a genuinely different geometric representation. | No official implementation verified. [Tetra](https://github.com/pjmalandrino/llvq) is an **independent** Rust implementation, not Qualcomm's release. **Conditional B**, substantial port; not automatically A. |
| [Pyramid Vector Quantization](https://arxiv.org/abs/2410.16926) | Structured spherical codebook from classical source coding, avoiding giant explicit lookup tables. | Paper-backed reserve. **PVQ is not PV-Tuning.** No ready native-Qwen implementation verified here. |
| [Q-Palette](https://github.com/snu-mllab/Q-Palette) | Fractional-rate mixtures across scalar/vector/trellis quantizers. More general than our integer bit allocation. | Author code; nonlinear codec mixture increases export burden. Reserve until two strong codecs are available at matched bytes. |
| [Qronos](https://xilinx.github.io/brevitas/v0.12.1/papers/qronos.html) | Correct preceding-layer error while diffusing current rounding error. | Official Brevitas implementation. **Conditional B** after QTIP/YAQA; not another spelling of GPTQ or GPTAQ. |

### B. Scalar, outlier, rotation and factorization families

| Method / primary source | What remains open | Judgment |
|---|---|---|
| [AWQ](https://github.com/mit-han-lab/llm-awq) | Actual activation-aware scale/search procedure; a PEFT dispatcher or AWQ-initialized external model is not our own controlled AWQ run. | Cheap independent B baseline if native port is bounded; no large sweep. |
| HQQ, SINQ, GPTQ, GPTAQ | R48/R49 contain actual implementations and whole-model measurements. | **Covered**, not exhausted for all recipes, but repeating group-size grids is low priority. See [R48](https://github.com/safffrron/eai-math-kislay/tree/298a9c5455571aba7882b95fdfc51e1457af2a1f/experiments/rounds/r48_canonical_frontier/ROUND.md). |
| [SpQR](https://github.com/Vahe1994/SpQR), [SqueezeLLM](https://github.com/SqueezeAILab/SqueezeLLM) | Faithful sensitivity-aware dense/sparse representations, rather than our small outlier proxies. | Available code; charge exceptions/indices. Reserve B; nominal 3–4bit does not establish A viability. |
| [OmniQuant](https://github.com/OpenGVLab/OmniQuant), [FlatQuant](https://github.com/ruikangliu/FlatQuant), [SpinQuant](https://github.com/facebookresearch/SpinQuant) | Learned clipping/equivalent scaling or learned transformations, not plain Hadamard/gauge tests. | Preserve a weight-only exact inverse export. Their activation/KV-quantized results are not our deployment. Reserve; do not introduce unexportable online transforms. |
| [CALDERA](https://github.com/pilancilab/caldera) | Joint activation-aware optimization of a quantized base **and quantized low-rank factors**, unlike appending BF16 LoRA to frozen codes. | Author algorithm available; promising alternate A/B representation. Conditional after byte accounting. |
| [QERA](https://arxiv.org/abs/2410.06040) / [RILQ](https://ojs.aaai.org/index.php/AAAI/article/view/33990) | Analytically activation-aware residual initialization / model-level residual recovery, not arbitrary zero-initialized low rank. | Bounded residual-training controls, not the main next campaign. Keep exact residual bytes. |
| [NanoQuant](https://github.com/SamsungLabs/NanoQuant), [TWLA](https://github.com/Kishon-zzx/TWLA) | Full published factorization/training beyond earlier source-pinned proxy ports. | Prior records do not establish faithful negatives. Reserve A, with explicit size and adaptation boundaries. |

Sources already detailed in the October audit are retained rather than relabeled
new discoveries. This audit does not claim every linked legacy repository was
retested, or that all support Transformers5/Qwen3.5 out of the box.

## 3. Learned ultra-low-bit representations and reasoning QAT

| Method / primary source | Why it matters | What is actually available / priority |
|---|---|---|
| [EfficientQAT](https://github.com/OpenGVLab/EfficientQAT) | Block-wise **all-parameter** optimization followed by end-to-end quantization-parameter training; more freedom than our small fixed-code recovery. | Author code and recipes. **Near A/B training backbone**, but a nominal W2 implementation is an A-control unless its complete package fits. |
| [ReasoningQAT, Okoshi et al.](https://github.com/yasu0001/ReasoningQAT) | Mixed-domain block QAT followed by reasoning distillation. Published code exposes clipping/weight learning and end-to-end objectives. | Actual trainer/export scripts, not just an abstract. **Near/conditional**; adapt native hybrid blocks and predeclare training-token budget. |
| [Reasoning-QAT systematic study, Lv et al.](https://arxiv.org/abs/2601.14888) | Studies initialization, KD versus RL, and training/calibration distribution. | A **different paper** from the preceding repository. Useful evidence for experiment design; not an implementation citation for Okoshi's code. |
| [CAT-Q](https://arxiv.org/abs/2606.26650), [ScaleQ-1.58](https://arxiv.org/abs/2608.01078) | Learnable modulation/thresholds and soft-to-hard ternarization; reasoning-aware calibration at a much more relevant rate for A. | [BitTern](https://github.com/IntelChina-AI/BitTern) has releases, but full training is not verified; [training-code request](https://github.com/IntelChina-AI/BitTern/issues/3) remains open in the inspected version. **High-interest, conditional A**, not turnkey. |
| [TernaryQuench](https://github.com/penk/ternary-quench) | Independent CAT-Q-style trainer with overlapping windows and advertised Qwen hybrid support. | Explicitly **does not reproduce CAT-Q's unreleased hard-training phase**. A useful port reference; label it an adaptation. Its protected layers/embeddings must be charged, not copied under a “1.58bit” label. |
| [SliderQuant](https://github.com/deep-optimization/SliderQuant) | Overlapping depth-dependent reconstruction windows plus incremental within-window quantization. | Official training code available. **Conditional A/B**. A native 3-GDN+1-attention window is a testable adaptation, not a demonstrated theorem. |
| [LAQuant](https://arxiv.org/abs/2605.08755) | Look ahead into the next layer during reconstruction, with reasoning-aligned calibration. | Important data confound: reported AIME25 gain versus ParoQuant is 15.11points, but 1.93 against data-matched ParoQuant++. Use matched data; do not attribute all improvement to the loss. Conditional. |
| [RMSE / reconstruction-loss scale](https://arxiv.org/abs/2610.00983) | Normalizing reconstruction gradients across stages can change optimization even with the same quantizer. | [Author repository](https://github.com/IntelChina-AI/RMSE) says code/checkpoints coming soon. Cheap paper-based ablation inside a real trainer, not a new standalone campaign. |
| QUASAR, Nota QAD | We evaluated attributed author models/recompressions in R48; this is not original full-QAT reproduction at their training exposure. | Retain controls. Do not use third-party trained weights as evidence that our small adapter recipe tested their training method. |

The August survey accidentally linked Lv's arXiv study to Okoshi's repository.
That citation is corrected alongside this audit. A method name or “official”
repository title is not sufficient provenance.

## 4. Reasoning objectives: what is genuinely different from our OPD

### WISD — strongest new same-architecture lead, not a compressed-model result

[WISD (28 October)](https://arxiv.org/html/2610.38681v1) reports Qwen3.5-4B
HMMT2025 accuracy increasing from57.7% to70.5% for its pruning-based contrast.
**The trained student is BF16**, not the pruned/quantized weak scorer. Evaluation
uses Avg@32, temperature0.6 and a40,960-token output limit; HMMT also appears
in its construction sweeps. This is not a fair numeric comparison with our
temperature1/32k development results, nor proof of an A/B submission gain.

The [released implementation](https://github.com/jet-ai-projects/WISD) scores
the same prefixes with original and weakened models, then trains toward a
distribution tilted by their log-probability difference. It includes Qwen3.5
training adapters, but the full reference scoring workflow is ordinary Qwen3;
hybrid scorer coverage still needs a port. Its reference workflow uses an
eight-GPU distributed trainer, so it is not a two-GPU drop-in.

**Our proposed test, not the paper's established result:** use the contrast to
improve a source then compress, or constrain the student to an actual B
representation. Compare against ordinary teacher KD on identical prompts and
supervised positions. Do not call either adaptation a WISD reproduction.

### Other objective gaps

| Source | Distinct mechanism / caution | Priority |
|---|---|---|
| [OnQ: Right On Q](https://arxiv.org/abs/2610.29378) | Quantized-student rollouts with probability-dependent forward/reverse KL weighting, not our fixed JSD/RKL. Uses an increasing response-horizon curriculum. | New October lead. No usable official trainer verified here; equation-level implementation required. Conditional B after data/capacity control. |
| [QAOPD](https://arxiv.org/abs/2609.26708), [author code](https://github.com/MingZwhy/QAOPD) | Quantization-aware on-policy distillation from an already QAD-initialized student, with dense supervision/task learning. | The cheap recovery phase must not hide the substantial QAD initialization cost. R44 already tests the generic OPD idea; only changed representation/trainables/exposure/objective make this a new experiment. |
| [EdgeRazor](https://arxiv.org/abs/2605.04062) | Mixed ternary/4bit representation and reasoning-aware training. Relevant initialization for aggressive quantization. | Conditional; rates near1.9bits still need exact A accounting. No native4B training reproduction verified. |
| [TeacherGRPO](https://arxiv.org/abs/2609.33426) | Adapt the teacher to the student's learning rather than assume every strong teacher trace is equally useful. | Interesting but expensive teacher-training branch. Reserve before this deadline. |
| [Capacity-dependent distillation data](https://arxiv.org/abs/2608.13721) and [capacity-gap study](https://arxiv.org/abs/2604.08880) | Student-fit, training duration and teacher quality interact. Neither “always shortest” nor “always biggest teacher” is justified. | Cheap curriculum/data comparison; do not impose a weak-teacher restriction. |
| [SSOPD](https://arxiv.org/abs/2605.17497) | Contrast correct witnesses with erroneous student prefixes to supervise intermediate decisions. | Close to our R45/R46 repair branch; not automatically new. Only revisit with better witnesses, dense credit and a matched baseline. |
| [Routing-derived process supervision](https://arxiv.org/abs/2610.29498) | A strong MoE's routing can provide training-time step confidence. | Interesting external verifier/data filter; a new MoE scorer is costly. No inference-time verifier or reranking assumed under TA evaluation. |

We have run genuine outcome training. R47's low-rank, small selected pool does
not show that full-parameter RL cannot work. But another reward formulation on
the same tiny pool is less compelling than fixing training exposure and
representation first. Ground-truth answer agreement is also not proof that a
whole reasoning trace is sound.

## 5. Training data and stronger teachers: a practical missing dimension

R50's 9B teacher is a useful controlled experiment, not a maximum allowed
teacher. We can train the same small submission from better offline supervision.

| Primary source | Practical use | Necessary qualification |
|---|---|---|
| [NVIDIA OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) | Hard mathematical CoT from DeepSeek-R1/QwQ32B, with source and answer metadata. Select a bounded contest-level subset rather than generate everything locally. | Card reports306k distinct solved problems and3.2M CoTs, not3.2M independent problems. Choose plain CoT, not tool-dependent TIR/GenSelect. Some reference answers are consensus-derived. Upstream filtering does not replace our overlap audit. |
| [OpenThoughts3](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | Broad reasoning traces, including a large math component, useful for training/reconstruction mixtures. | Dataset rows are not guaranteed unique or HMMT-clean. Filter difficulty, correctness, response completeness and near-duplicate problem families. |
| [OpenR1-Math220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | Alternative solved math traces with generation/verification fields. | The name is not a unique-question count. Use flags and inspect actual rows; no blanket correctness claim. |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) or stronger externally generated traces | Challenge the9B teacher's quality ceiling without changing the submitted architecture. | BF16 weights alone are about54GB at27B; context adds more. Multi-GPU inference or existing traces, not an assumption it fits one48GB card. No paid API call is authorized by this audit. |

**Recommended next data experiment:** keep a fixed successful B representation,
compare the current small pool against a larger, difficulty-stratified hard-math
pool at a stated direct-label and compute budget. Increase prediction-site
coverage with chunked logit/loss computation while retaining real prefixes;
do not splice late reasoning onto a bare prompt. Calibrate on reasoning states
as well as ordinary text. Treat 4k/8k/long training as a curriculum question,
not an assumption that longer is always better or that every solution needs30k.

Before using public problem collections: exclude all known development and
confirmation questions/solutions; normalize text/math; inspect near duplicates
and provenance. Exact-hash filtering alone misses paraphrases. Deduplicate by
problem, not by completion. Unknown teacher pretraining contamination remains
an uncertainty; do not promise an uncontaminated corpus merely from a filter.

## 6. Architecture, structural alternatives and cross-domain ideas

### Qwen3.5 is not an ordinary Llama decoder

Our4B model has24 GDN and8 full-attention layers. Native ports must preserve
GDN gates/convolutions/state transitions, projection dimensions, tied embeddings
and the deployed tokenizer. Source-model changes and calibrated transformations
must be evaluated after the exact BF16 inverse export, not only in a custom
fake-quantization forward.

[Minima's GDN quantization study](https://arxiv.org/abs/2609.04098) on a larger
Qwen-family model questions a blanket “GDN is always the fragile part” premise.
It does not refute R49's measured output-projection improvement, but we should
measure sensitivity rather than protect every recurrent weight by habit.

[GGA/Pure-Write](https://arxiv.org/abs/2610.39931),
[DAMP](https://arxiv.org/abs/2608.27513),
[LeapQuant](https://arxiv.org/abs/2609.38166), and
[update-preserving state quantization](https://arxiv.org/abs/2610.15709)
primarily compress the **runtime recurrent state**, not the checkpoint. They
are useful architecture literature, but cannot be counted as new Track1 weight
compression arms. State-preservation losses inspired by them would be our
separately labeled hypothesis, not the published algorithms.

### Other fields and representation changes

| Direction / source | Relation to our tree | Decision |
|---|---|---|
| Information theory: [EntroLLM](https://arxiv.org/abs/2505.02380), [tile-rANS](https://arxiv.org/abs/2606.15789) | We already use real lossless coding after lossy coding. Entropy-aware fitting/context models are different from zipping a zip file. | Measure remaining conditional redundancy on winning streams. Lower byte count only improves accuracy if spent on a better representation or crosses a target. No promised10× saving. |
| Coding geometry: LLVQ/PVQ/QTIP | Error-correcting-code/lattice/trellis ideas are already serious source-coding algorithms, not just metaphors. | Actual LLVQ or complete QTIP is more valuable than another tiny “physics-inspired” matrix proxy. |
| Structural pruning + distillation: [SliceGPT](https://github.com/microsoft/TransformerCompression), [Minitron](https://research.nvidia.com/publication/2024-08_llm-pruning-and-distillation-practice-minitron-approach), [Minitron-SSM](https://arxiv.org/abs/2504.11409) | Smaller dense structure can trade parameter count for higher precision; untrained sharing/pruning did not exhaust trained structural compression. | Real alternate A path, but confirm permitted architecture/config and native BF16 evaluator loading. Do not invent a rule forbidding it or assume permission for an unrelated replacement model. High retraining/port cost. |
| Joint low-rank + low-bit approximation: CALDERA/QERA | Numerical linear algebra can allocate approximation rank to activation-sensitive directions, not raw weight SVD alone. | Conditional A/B; all low-rank factors count. Distinct from storing an uncharged source-plus-delta. |
| Predictive embedding coding / dictionaries / tensor networks | Existing token predictor is already a real instance; many tensor-train/MPO/hyperprior branches received bounded proxy tests. | Do not rerun identical failed proxies. Reopen only with actual end-to-end learning and a measured byte/quality advantage. |
| Successive refinement / rate-distortion | Our allocation work already used this logic. | Novelty would require a new useful representation or training mechanism, not renaming the same knapsack objective. |

Three **research hypotheses**, not claims of invention or ready algorithms:

1. **Compression-damage contrast:** build a teacher correction signal from the
   same successful parent and its weaker, budget-matched counterpart; test a
   WISD-inspired constrained student against ordinary KD. Avoid over-weighting
   arbitrary noise where the weak model has collapsed.
2. **Trajectory/state reconstruction:** train a native GDN+attention window to
   preserve state/output over real multi-step prefixes, then verify hard math.
   Local weight MSE alone missed this previously. Do not claim this replaces
   autoregressive evaluation or establishes stability.
3. **Entropy-constrained code learning:** optimize discrete assignment quality
   jointly with a measured coding-rate penalty; spend savings on the most useful
   codebooks/projections. This is more substantive than applying another archive
   format, but the decoder/model overhead can erase the savings.

These need related-work checks and controlled gains before any novelty claim.

## 7. What I would prioritize before the deadline

Do not translate this survey into fifty lightly trained arms. Wide literature
coverage and shallow experimental coverage are different things. The following
is a **provisional queue**, not a frozen next-round design; use R50 evidence first.

| Order | Experiment that would resolve a meaningful uncertainty | First useful outcome / stopping rule |
|---|---|---|
| 1 — shared | Explicit HMMT development plus disjoint hard-contest confirmation; matched parent/source/teacher replay. | Establish compression gap versus source gap. Stop ranking by old mixed main/GSM composites. |
| 2 — B depth | Complete upstream QTIP learning at the existing physical budget; unchanged untuned parent control. | Does learning the successful representation help HMMT? Keep actual early/late generation; no KL-selected identity verdict. |
| 3 — A breadth | Choose **one** viable additive-codebook/PV or learned-ternary/block-QAT recipe after full byte estimation. Use a clear B/2bit diagnostic only if needed to separate port failure from A-rate failure. | A physically legal model with noncollapsed contest generation; retain old A. A0 after a documented adequate training attempt closes that recipe, not every QAT method. |
| 4 — shared data/capacity | Harder external teacher traces and materially increased direct-label exposure, matched to an old-data control on the same representation. | Real learning curves and hard-generation gain, not only trainingCE or shorter output. Profile first; do not spend the whole deadline on an uncontrolled massive run. |
| 5 — B breadth | YAQA at matched QTIP rate, **or** EXL3 if its exact export is substantially easier. | A genuinely different quantization/implementation comparison. Avoid concurrently paying for both unless capacity allows. |
| 6 — exploratory | WISD-inspired compression-aware training, or OnQ if enough implementation time remains. | Improvement over ordinary KD with identical data/compute; account for BF16-source-to-compressed loss. No automatic transfer of paper scores. |

CAT-Q/ScaleQ, LLVQ, VPTQ, CALDERA, SliderQuant and structural distillation remain
explicit candidates, not forgotten or marked exhausted. Release availability,
measured training throughput and R50 results determine which one displaces an
item above. Before implementation, pin the numerical algorithm and all recipe
departures; preserve attribution rather than claiming an upstream adaptation
was invented here.

Budget the last few days for packaging, exact size and offline official-runtime
verification. Finishing a larger literature list is not worth missing submission.
No claimed GPU-hour estimate from another architecture/device is a Pandu timing.

## 8. Evaluation and eligibility guardrails that actually matter

- Follow the final announcement: single submitted model per required target,
  self-contained checkpoint, ordinary BF16 decompression and no inference-time
  internet/teacher/answer lookup. Check the current official procedure again
  when preparing releases; historical integration passes are not new-model passes.
- HMMT development drives selection. Public HMMT that has already been inspected
  is not untouched confirmation. Use disjoint hard-contest material for the
  final check because the hidden set is only promised to be HMMT-level.
- Freeze membership, prompts, temperature1/thinking/32k policy and the checker.
  Report average single-attempt correctness over matched seeds, paired changes,
  parse failures, truncations, finished-wrong answers, and algebra/geometry/
  number-theory/combinatorics slices. Do not use voting or best-of-N as accuracy.
- Multiple generations of one question are not independent questions. Keep
  uncertainty and selection bias visible; a few flips are not an uncontested win.
- Our failure examples include wrong problem modeling and arithmetic as well
  as looping. Longer output cannot fix every failure. Answer matching is not
  proof verification; preserve original evaluator scores when auditing errors.
- KV compression, speculative decoding, custom CUDA kernels and activation-only
  methods may speed our research, but do not reduce submitted weight bytes by
  themselves. W4A4 or state-quantized paper results are not W4A16 restore results.
- Do not remove options through invented constraints: stronger teachers,
  full-weight training, code reassignment and larger datasets are open. Hardware,
  remaining time, exact final bytes and confirmed assignment rules are the real
  limits. Any materially changed architecture needs a separate eligibility check.

## Bottom line

The evidence supports **incomplete faithful-method coverage and restricted
training as important open explanations**, not a proven single cause of the
plateau. It does not support “we matched all published compression methods” or
“hard math is saturated.” The next useful move is a small number of substantially
different, adequately trained, physically legal models, selected on the actual
hard-reasoning target—not another sprawling grid of the same frozen codes.
