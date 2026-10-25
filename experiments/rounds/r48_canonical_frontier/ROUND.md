# Round48 — canonical compressors and deeper learning

Status: **DESIGNED — NOT BUILT OR MEASURED**

25 October 2026. Research basis:
[published-method coverage audit](../../../docs/research/PTQ-COVERAGE-AUDIT-2026-10-25.md).
This is a large campaign specification, not runnable commands. R47 stays
unchanged. No installation, model download, GPU job or submission was performed
to create this proposal. Implementation must pin the listed upstream sources
and document architecture adaptations; a method name is not an implementation.

## Aim and size

Answer three questions: can a different compressor improve B/C immediately;
does a properly initialized learned representation improve A; and does a
better source/full-parameter training matter more than another small adapter?

**56 planned comparison slots:** 40 breadth configurations (including two
external models), 12 depth comparisons, four recompressions of newly trained
sources. These are not 56 independent algorithms, and not all are currently
integration-ready. Unsupported ports/oversize models remain explicit blockers.
Retained controls, repeats and intermediate learning-curve exports are extra
evaluations, not invented “new experiments.”

## Shared contract

- Qwen3.5-4B ancestry. Original and short2500 are separate sources; no hidden
  model-family substitution. Breadth uses short2500 unless the row is explicitly
  the external author checkpoint. Keep the original BF16 as a control.
- Conservative total package ceilings: A **864,000,000B**, B **1,728,000,000B**,
  C **3,456,000,000B**. Check actual official `size_frac` before submission;
  these are operating ceilings, not a redefinition of the TA denominator.
  Count codebooks, transforms, scales, exceptions, tokenizer and all required
  side information. Never label nominal two-bit weights as “10%” by themselves.
- Full vocabulary. Main scalar B comparison starts at W3 large projections,
  common W4 embedding/head; C at W4 large projections, BF16 embedding/head.
  Keep small gates, convolution parameters and norms BF16 in the common scope.
  Tied parameters are tied, not double charged. Actual size determines eligibility.
  The retained C uniform6 control tests whether spending more bits beats these
  lower-rate C alternatives. A vector/fractional recipes need a pre-generation
  byte allocation with codebook overhead, not an arbitrary universal bit width.
- Within a causal pair, freeze scope, group size, embedding treatment, source,
  data and serialized codec. Across incompatible format families, report both
  accuracy and measured size: they are frontier comparisons, not equal-rate
  algorithm ablations. Any extra mixed-bit budgeting is labeled an adaptation.
- Weight-only comparison, offline ordinary-HF BF16 restoration. Undo basis
  changes/permutations correctly. No inference-time teacher, voting, answer
  lookup, vocabulary mask or uncharged parent download. W/A/KV papers do not
  automatically retain their claims when only weights are compressed.
- Capture and optimize the actual hybrid decoder: 24 GDN and eight full-attention
  layers, all MLPs. Do not replace it with Llama forward passes. Avoid assuming
  that a residual rotation commutes with GDN gates, convolution or normalization.
- Existing `eai` core remains pinned. Prefer upstream numerical cores/native
  wrappers over installing conflicting whole stacks. An unavailable compatible
  port is `BLOCKED_INTEGRATION`, not a quiet fallback to our scalar quantizer.

## Breadth matrix — 40 slots

One row with B/C means two independent size-charged configurations. “Port”
means retaining the upstream numerical algorithm while adapting module discovery,
native forward/caches and export. No model-level compatibility is certified yet.

| IDs | Method | Buckets / slots | Purpose / dependency |
|---|---|---|---|
| M01 | GPTQ | B,C /2 | Recomputed matched control, not a new method. |
| M02 | AWQ | B,C /2 | Missing activation-aware scaling baseline. |
| M03 | HQQ | B,C /2 | Independent calibration-free optimization. |
| M04 | SINQ | B,C /2 | Row/column variance balancing. |
| M05 | GPTAQ | B,C /2 | Accumulated-error asymmetric calibration; verify actual algorithm flag. |
| M06 | Qronos | B,C /2 | Error correction/diffusion from quantized-prefix inputs. |
| M07 | AutoRound | B,C /2 | Real previously tested family, matched new-budget control. |
| M08 | QTIP | B,C /2 | Actual trellis/curvature/incoherence pipeline, not parity lattice. |
| M09 | YAQA–QTIP | B,C /2 | Same trellis, different curvature objective; pair with M08. |
| M10 | EXL3 | B,C /2 | QTIP-derived practical path with upstream Qwen3.5 support; inverse BF16 export still required. |
| M11 | AQLM | A,B /2 | Activation-aware additive codebooks and block reconstruction. |
| M12 | VPTQ | A,B /2 | Independent second-order vector representation. |
| M13 | QuIP# | B /1 | Actual lattice-codebook control. |
| M14 | SpQR | B /1 | Sensitivity-aware dense/sparse representation. |
| M15 | SqueezeLLM | B /1 | Independent nonuniform/outlier recipe. |
| M16 | OmniQuant | B /1 | Learnable clipping/equivalent-transform control. |
| M17 | GGUF IQ3 with imatrix | B /1 | Independent ecosystem baseline; fix exact subtype/allocation during build. |
| M18 | GGUF Q5_K with imatrix | C /1 | Practical higher-rate C comparator. |
| M19 | QuaRot + GPTQ, weight-only adaptation | C /1 | Static network transform; GDN equivalence must be established. |
| M20 | SpinQuant + GPTQ, weight-only adaptation | C /1 | Learned rotation, same export caveat. |
| M21 | FlatQuant, weight-only adaptation | C /1 | Learned invertible transforms, not a W4A4 reproduction. |
| M22 | NVFP4 W4A16 PTQ | C /1 | Floating-point rather than integer weight codec. |
| M23 | HQQ mixed extreme-bit allocation | A /1 | Simple whole-model comparator to learned vector models. |
| M24 | Qronos ternary/mixed allocation | A /1 | Error propagation at the actual A budget. |
| M25 | NanoQuant full binary-factor pipeline | A /1 | ADMM initialization plus prescribed reconstruction, not the R24 bounded proxy. |
| M26 | TWLA weight-only pipeline | A /1 | Real ternary-weight procedure; physical size may reject it. No low-bit-activation claim. |
| X01 | Author QUASAR Qwen3.5-4B NVFP4 | C-intended /1 | Attributed external baseline. Validate lineage/size/export; oversize remains diagnostic, not a C entry. |
| X02 | Author Nota AI Qwen3.5-4B QAD W4A16 | Diagnostic /1 | Target alone, no drafter. Uploaded4.19GB weights exceed C; evaluate provenance/export and a separately measured text-only repack before eligibility. |

No duplicate aliases count twice. No replacement of M11 with generic k-means,
M08 with parity lattice, M09 with diagonal Fisher, or M05 with GPTQ v2 file
serialization. Upstream reconstruction/finetuning is part of a recipe when
required; omitting it changes the method and must be reported.

### Execution priority, not a giant serial barrier

1. **Fast first:** M01–06, M10, M22 and X01–02 as each port becomes usable. Get
   actual B/C generation results without waiting for every integration.
2. **Core missing representations:** M08–09, M11–13 and M25–26, with M07 control.
3. **Remaining breadth:** M14–21 and M23–24. A blocker here must not prevent
   the preceding models from being evaluated or the deep jobs from starting.

Use one matched reasoning calibration manifest for calibrated methods:
512 distinct traces capped at4096 tokens (actual exposure reported). Retain
algorithm-specific required optimization rather than imposing equal iteration
counts on fundamentally different algorithms. Run a matched-budget comparison,
not a claim of equal construction FLOPs. Calibration-free methods stay so.

## Depth matrix — 12 slots, not another rank sweep

| ID | Treatment | Causal contrast / decision |
|---|---|---|
| D01 | Full-parameter BF16 math SFT from original Qwen | Can source learning lift C's apparent source ceiling? |
| D02 | Same SFT from short2500 | Same data/exposure; isolate starting source. |
| D03 | B standard full-parameter scalar QAT + distillation | Learn actual weights/scales with persistent optimizer, not a residual adapter. |
| D04 | B QUASAR QAT + same distillation | Match D03 source, rate/scope, data and schedule; change reconstruction rule only. |
| D05 | AQLM-A continuous parameters only | Fixed assignments; control from M11's exact same initialization. |
| D06 | AQLM-A + upstream PV-Tuning | Joint discrete/continuous learning versus D05. |
| D07 | Output-aware EM initialization + same PV-Tuning | Initialization versus search failure. Paper-based implementation, not upstream-certified; conditional on equation review and same legal byte budget. |
| D08 | B EfficientQAT full two-stage recipe | Block-all-parameter then end-to-end quantization-parameter training. Previous partial block training did not settle it. |
| D09 | B native one-layer-lookahead reconstruction | LAQuant-based objective, not low-rank hidden-state regression. Include GDN→GDN and GDN→attention boundaries. |
| D10 | D09 + selective low-entropy loss on aligned traces | ReQAT-inspired weight-only component ablation. Same traces/exposure as D09; not a reproduction of full W4A4KV4 ReQAT. |
| D11 | YAQA–QTIP B with long calibration | Same M09 budget and total calibration-token budget, longer contiguous sequences. |
| D12 | Qronos B with long calibration | Same M06 comparison; tests recurrent-history distribution, not just more samples. |

For D11/D12 use up to128 sequences of16k instead of512 of4k, match actual
token counts and topic/difficulty strata, report unavoidable length-selection
differences. Keep transform/rounding hyperparameters fixed within the pair.

Four further export slots: compress D01 and D02 to B and C using the strongest
eligible breadth recipe per band, selected on discovery data only. Reuse that
same recipe on both sources; compare with its untrained-source control. These
are derived models, not four extra algorithms. Keep their BF16 source scores
to separate source improvement from quantization recovery.

### Training scale and data

The purpose is to remove our self-imposed tiny-data/frozen-base restriction,
not merely rename another 15-step run. Target at least20,000 distinct accepted
training problems drawn from official MATH/GSM TRAIN and a deduplicated numeric
subset of [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K).
Cache resolved dataset revisions; exclude all historical evaluation IDs and
normalized/near-duplicate questions, including R47's new final256. Reserve
validation/final questions before any calibration or training. Repeated visits
do not increase the distinct-problem count.

DeepMath labels are not infallible: R46 found wrong gold answers and nonunique
constructions. Exclude proof/construction rewards, reject reference/answer
disagreements and audit a random sample plus disagreement cases. Checks verify
final-answer agreement, not every proof step. If the verified data quota cannot
be reached, report the shortfall; do not quietly run a tiny repeated dataset.

For global D01–07, plan32M processed-token pilots and up to128M total tokens
for healthy runs, with matched exposure within each causal pair. Count prompt,
completion and directly supervised tokens separately. Chunked logits must cover
all selected completion sites over an update, not repeatedly only64positions.
Stratify complete solutions across8k/16k/32k contexts; do not train truncated
reasoning as a complete answer. Frozen-parent KD and CE mixture/optimizer
hyperparameters must be specified during build before pilot results are read.

Only numerical collapse or a predeclared sustained training-validation
regression can stop a pilot early; a weak small generation screen cannot kill
one member of a matched training pair. D08–10 retain method-appropriate
layerwise schedules, with exposure and FLOPs reported rather than equated to
global training tokens. No unannounced sign-only optimizer, one-layer-only
training or LoRA substitution to make an OOM disappear. Use sharding/offload
or explicitly report the extra hardware requirement. Full4B training with
teacher and long contexts on2×48GB remains an implementation risk.

## Evaluation and evidence

- Retain A R44 offline-JSD, B tile and matched CE, C R18/uniform6/witness,
  original BF16 and short2500 BF16. R47's best final candidates are additional
  controls after its evidence arrives, not assumed winners now.
- Use fixed TA-style BF16/thinking/T1/p.95/k20/pp1.5/rp1 and32,000 new tokens
  per question, single attempt. Small official smoke success is integration,
  not a hidden-benchmark score. No per-model decoding tuning in this comparison.
- Every eligible successfully built breadth/final depth model gets dev176 and
  main560, not just the locally lowest-MSE nominee. A completely incoherent
  model may stop after a predeclared32-question collapse screen (zero parse
  and >=90% length truncation); mark the tested configuration as collapsed,
  not the entire method family as exhausted. Never abort for merely0/8correct.
- Discovery selection uses paired main/dev evidence plus actual bytes. Freeze
  two nominees per bucket before fresh final evaluation. Compare them and
  retained controls on new disjoint1024questions, GSM400 and contest63 with
  two common seeds. Report uncertainty at question/family level; two seeds
  are not twice as many independent problems. Main560 is exposed, not holdout.
- Design the new1024panel from unused TRAIN reserves before building models;
  numeric-answer strata, difficulty/domain balancing and disjointness checks
  are required. No claim that it is pretraining-unseen. If quotas fail, disclose
  a smaller panel rather than silently filling from exposed benchmarks.
- Preserve raw generations. Summarize condition loss, arithmetic, invalid
  inference, loops/truncation, parse errors and questionable references. Review
  stratified random failures and paired regressions, not only memorable cases.
- Record exact upstream commit, adaptation, tensor coverage, size breakdown,
  full training curves, optimizer state type, actual distinct data and tokens,
  changed-code fractions, source scores and BF16 round-trip deviations.
  KL/MSE, finishing rate and shortened answers are secondary diagnostics.

After a genuinely better model emerges, run the official-runtime bridge on
that model and its incumbent. Keep research and official version evidence
separate; never upgrade the running research environment merely to import a
new compressor. Checkpoint only after an established advance, as requested.

## Resource and operational plan

This is a **multi-day to multi-week campaign**, not an overnight promise. Fifty
configurations plus genuine full-parameter training may take weeks on two Ada
GPUs. AQLM/YAQA capture, long-context backwards and generation dominate. Measure
one real build/train/eval slice before publishing time estimates. Integration
time is additional; none of these recipes has been CUDA-certified here yet.

Use two independent GPU workers for single-GPU builders/evaluations; explicitly
reserve both for sharded training. Expose generation memory utilization (default
.90, configurable) and sequence concurrency. Training memory is separate. High
allocation is not evidence of useful compute; never occupy VRAM with dummy work
or touch labmates' jobs. Cache per-layer construction and decoded parents so
resume can return to GPU work without repeating completed CPU stages.

Only two disposable BF16 restores at a time; retain compressed contenders and
one latest resumable state per active trainer. Store curvature by layer rather
than retaining every dense Hessian simultaneously. Full optimizer states and
dozens of compressed packages can still require hundreds ofGB temporarily:
measure and preview storage, don't promise “tiny caches” or auto-delete old
parents. Progress should report phase/active job/completed models and30-minute
heartbeats, not a misleading equal-duration stage percentage every minute.

## Completion boundary

Every row must end with a genuine measured result, documented size rejection,
or an explicit integration/resource blocker. BLOCKED and PAPER_ONLY do not
count as experiments. The audit lists older open tree ideas deliberately
deferred; this campaign does not exhaust mathematics or all future variants.
Its priority is an informative, diverse set of real full-model results, with
the faster B/C comparisons delivered before the entire campaign completes.

There is no `run_round48.sh` yet. Do not stop R47 for this proposal. The next
implementation step is the first upstream-code/BF16-export tranche, not another
general harness rewrite or toy proxy suite.
