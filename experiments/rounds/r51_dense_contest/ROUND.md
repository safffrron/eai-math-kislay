# Round 51 — dense contest learning, trellises and additive quantization

Status: **COMPLETE AND REVIEWED**, 17 November 2026; no clear new frontier.
See [analysis](ANALYSIS.md), [failure review](FAILURE-REVIEW.md), and
[reviewed metrics](reviewed-metrics.json). All 64 new exports reportedly fit
their physical budgets; B sparse step 32 ties the parent on repeated HMMT,
while A does not improve. The design below is the frozen 8 November contract,
not a claim that every proposed snapshot ran or that the 30k cap was reached.

Final target: Track1 A10% and B20%, HMMT-level reasoning, deadline23 November.
No C sweep, no checkpoint/submission promotion without new evidence.

## Finalization after R50

[R50](../r50_stronger_teacher/ANALYSIS.md) rejects its tested learning recipe:
all eight trajectories regress, including B fresh54 versus parent242/256.
The9B teacher also loses the diagnostic to our adapted4B. Keep the original
R51 parents and the already frozen harder R1/QwQ corpus. Existing AQLM builds,
their projection caches, source4B evaluation and parent evaluations remain
compatible; no package/version/codec/data reset is required.

The finalized round adds two **parent-anchored dense-learning** arms and a
step32 generation checkpoint. The point is to distinguish learning useful new
reasoning from merely changing the model's output style, before spending the
entire budget. This is a hypothesis and a known regularization approach, not
a claim of a newly invented algorithm or a guaranteed frontier.

## Why this round is materially different

R50 exposes long prefixes but at most384×4×64=98,304 directly supervised next
tokens per trajectory. That is not evidence that its gradients ignore the
prefix; it is evidence of sparse direct supervision. R51 trains on **every
available completion label**, using exact full-vocabulary CE with a chunked,
frozen output head. Head workspace is128 positions at a time, not30k×248k
logits. All completion positions still contribute to the same model backward.
This is a memory implementation of dense CE, not sampled softmax or a new loss.

The teacher corpus changes to pinned, answer-checked high-school/olympiad CoTs
from **DeepSeek-R1 and QwQ-32B**, via [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning).
Use existing published solutions, not another multi-day teacher rollout job.
Upstream labels can be extracted/aggregated: answer agreement is not proof
verification or a guarantee every reasoning step is valid.

For B, retain the successful QTIP paths but **learn every entry in a per-matrix
expanded lookup table and SU/SV factors**, rather than only bounded channel
gains. R48 used a fixed3INST table; R49 was a limited gain experiment. The
[QTIP author code](https://github.com/Cornell-RelaxML/qtip) distinguishes
compute-code, LUT and HYB variants. R51 is our expanded3INST→LUT adaptation:
fixed paths, no fresh Viterbi, no HYB/Q9 reproduction, no YAQA rounding, no
claim of a novel published algorithm. Initially every BF16 weight equals its
parent. Analytic transform/gather gradients avoid retaining huge intermediate
Hadamard graphs. All learned tables/factors are charged in the final package.

For A, start from the functioning learned-centroid/residual representation,
not another collapsed cold codec. One arm also learns native protected
parameters: norms, convolution and small recurrent/gating parameters already
stored in BF16. FP32 masters avoid rounding every small optimizer update away;
forward/export remain BF16. Embeddings/output head remain frozen.

## Twenty trajectories, up to sixty-six new physical candidates

Each sees the **same1536 distinct training examples once**, same order and
384optimizer updates×4examples if continued. New trajectories export at32,
128 and384; a generation-based early rejection can stop a severely regressing
arm at32. Neither teacher-KL nor validation CE selects a checkpoint. The two
retained parents, two new AQLM starts and four block-trained starts are also
evaluated. At most60 learned snapshots plus six starts =66 new candidates,
not66 independent training runs. The block starts receive additional
reconstruction training specified below. Already-started training retains its
original128/384 schedule; an absent old step32 is explicitly NOT_SCHEDULED,
not fabricated from a later state.

| Arm | Learned representation | Direct labels | Maximum prefix |
|---|---|---|---:|
| a_sparse30k | Existing centroids/residuals |64 sampled/example|30,720|
| a_dense8k | Same |All completion positions|8,192|
| a_dense30k | Same |All completion positions|30,720|
| a_joint30k | Same + native protected dynamics |All|30,720|
| b_sparse30k | Rank16 correction |64 sampled/example|30,720|
| b_dense8k | Same |All|8,192|
| b_dense30k | Same |All|30,720|
| b_trellis30k | Full state LUT + SU/SV, fixed paths |All|30,720|
| a_trust30k | Same A representation as a_dense30k + parent-policy KL |All CE +64 uniform KL sites|30,720|
| b_trust30k | Same B representation as b_dense30k + parent-policy KL |All CE +64 uniform KL sites|30,720|
| a_aqlm_dense30k | New upstream AQLM representation, then learn books/scales |All|30,720|
| b_aqlm_dense30k | New upstream AQLM representation, then learn books/scales |All|30,720|
| a_aqlm_dense8k | Same A additive model, matched fixed-code PV control |All|8,192|
| b_aqlm_dense8k | Same B additive model, matched fixed-code PV control |All|8,192|
| a_pv8k | Author PV optimizer, full latent weights + integer codes + books/scales |All|8,192|
| b_pv8k | Same, B additive budget |All|8,192|
| a_block1_dense30k | All32 layers scalar-tree Block-AP, then centroid/residual CE |All|30,720|
| a_block4_dense30k | Same with4-layer GDN/attention reconstruction windows |All|30,720|
| b_block1_dense30k | EfficientQAT affine core, all32 layers Block-AP, then QP |All|30,720|
| b_block4_dense30k | Same with4-layer windows |All|30,720|

### Parent-anchored dense learning and early generation

The two trust arms are matched to `a_dense30k/b_dense30k` in data, order,
capacity, LR, warmup and context. Their objective is dense full-vocabulary CE
plus `1.0 * KL(parent || student)` at up to64 uniformly spaced completion
positions. This is **not** replacing dense CE with64 labels, a short canonical
anchor, or selecting whichever checkpoint stays closest to the teacher.
The HMMT result still determines usefulness. Parent KL can also constrain
desirable changes; the unanchored matched arms directly test that tradeoff.

The reference is the actual frozen compressed parent at initialization, not9B
or a future student state. A no-gradient functional forward substitutes only
the initial trainable tensors while sharing the frozen base. There is no
second GPU-resident4B model or inference-time teacher. KL logits are full
vocabulary and chunked; record CE, KL, direct CE labels and KL sites separately.
Reference parameters are restored before student backward/checkpoint recomputation.
Implementation follows [PyTorch's functional-call API](https://docs.pytorch.org/docs/2.10/generated/torch.func.functional_call.html).

Before the first update, a bounded512-token native HF probe compares restored
parent and installed training representation. Report hidden relative RMSE and
parent-to-wrapper logit KL; reject either above.02 or nonfinite. It allows
normal BF16/CPU-GPU rounding, is not an HF/vLLM parity proof, and does not
certify30k CUDA capacity. Tiny smoke checks remain separate.

For new trajectories, run the full frozen HMMT63 at step32. Stop continuation
only if the correct count has fallen by at least
`max(8, ceil(0.40 * parent_correct))` relative to that trajectory's immediate
parent, on the same panel/seed. This is a predeclared compute-futility rule,
not a significance test or proof that longer training could never recover.
Cold/weak A starts are not rejected merely for zero accuracy. Keep the32-step
package and failures; record later exports as EARLY_REJECTED_UNRUN, not zero
scores. If a trajectory improves early, step32 remains eligible for nomination.

Training saves at each boundary and exits to release GPU memory for vLLM,
then resumes the exact optimizer/RNG state. No replay of the first32/128 updates.
Keep the worker's decoded training copy between stages. A stopped PV optimizer
is retired after its measured step32 package/history are retained; reopening
that rejected trajectory would require optimizer recomputation. Other stopped
states remain resumable. Completed AQLM/window work is never reset.

### New representation branch: actual AQLM numerical core

Pin [AQLM](https://github.com/Vahe1994/AQLM) at
`e79a896ed6656fe4ed06193d42d004e7d0bbdbb2`. Use its residual k-means and
full-input-covariance beam search, not an independently named scalar proxy.
All200 native text projections are quantized from R14short2500. A uses3
8-bit-index codebooks per16weights (1.5body bits/weight),4books for attention;
B uses6books (3body bits/weight),8for attention. These figures exclude scales,
codebooks, embeddings and metadata: only the packaged bytes establish fit.
Inherit the corresponding retained parent's embedding/predictor and protected
small parameters. This hybrid native-Qwen adapter is not paper-identical
Llama quantization, nor an upstream whole-model pipeline reproduction.

Capture full XTX matrices for one decoder layer at a time, using32 training
examples capped2048tokens; no evaluation questions. Pure source-model prefixes,
not a diagonal approximation. GPU residual k-means20iterations/book (at most
256samples/centroid), then2epochs of12continuous Adam steps, LR1e-3, plus
beam4 discrete code reassignment. Save each finished projection, release
layer covariances; do not write another31GB Hessian cache. Measure exported
BF16 activation MSE and changed code counts. This is bounded calibration,
not evidence of convergence or of AQLM's best achievable accuracy.

Then train codebooks/scales end-to-end with dense CE, LR1e-4; integer codes
stay fixed during those control trajectories. The separate `a_pv8k/b_pv8k`
trajectories use the author's global master-weight/discrete-update optimizer.
The portable decoder needs no AQLM
installation or network and charges every codebook. Run full HMMT63 both
before and after learning; zero initial accuracy does not suppress recovery.
An oversize PTQ parent produces explicit PARENT_SIZE_REJECTED descendants;
it is not trained/evaluated as an eligible A/B model.

### Global PV-Tuning, not another local proposal test

`pv51.py` calls the pinned AQLM repository's **StraightThroughAdamW**, with
full-model completion-CE gradients on all200 projection weight matrices.
It updates codebooks/scales, FP32 latent full weights, and integer code choices
by author L2 beam search after the global gradient step. Beam2, at most1% of
vector groups eligible per step, delta-decay0, LR1e-4. This limit bounds each
update; it does not freeze a fixed1% subset of weights. Code selection order
is seeded and saved, unlike the upstream default `Random(None)`.

All200 physical BF16 matrices are refreshed after every step from the exact
portable decoder. FP32 latent masters and their Adam moments live on CPU;
Qwen forward/backward, codebook gradients and per-projection beam run on GPU.
This is the author numerical optimizer with a native BF16 representation adapter,
not the paper's model/data/training-scale reproduction. Global PV8k versus
fixed-code AQLM8k uses the same source/data/LR/context; clipping and optimization
geometry necessarily differ with parameterization. Record actual changed codes,
not merely a claim that the path supports code changes. HMMT still gets32k.

Only one PV worker runs at a time to avoid doubling the large host-memory and
optimizer-file footprint; another GPU can run non-PV work. Budget approximately
60–90GiB host RAM for a PV worker (not a CUDA-capacity certification). A completed
PV trajectory removes its own large optimizer cache after its scheduled
compressed exports exist (or the explicit early-stop decision above).
Interrupted trajectories retain their resumable state.

### Full Block-AP and four-layer reconstruction

All32 native decoder layers/all200 compressed projections receive full latent
weight training, not a few rotated layers or centroid-only fitting. One-layer
and nonoverlapping four-layer windows compare local reconstruction with joint
GDN/attention-boundary reconstruction. Each window uses64 training examples,
2048-token real prefixes,4 passes/256 updates. Eight separate validation examples
are diagnostic only. Student inputs come through the already-quantized/trained
prefix; targets and native masks/rotary arguments come from the frozen R14 source.
The four-layer objective measures every boundary, with the last weighted twice.

For **B**, use the actual [EfficientQAT quantizer](https://github.com/OpenGVLab/EfficientQAT)
at `39f37f3b6053681c9b1cd4c9dcaf692d8999459e`: uniform affine3-bit MLP/GDN,
4-bit attention, group128, initialization from source full-precision weights.
Train every latent weight plus scales/zero-points and small native block parameters.
FP32 masters; BF16 scale storage is simulated; codes/scales/zero-points are charged.
Weight LR1e-5, quantizer/protected LR1e-4. E2E stage freezes codes and trains
scale/zero-point parameters with dense CE, LR1e-5. This is a Qwen adaptation,
not an official full-pipeline reproduction (different data, budget and window
objective; the paper's E2E stage focuses on step sizes).

For **A**, open full latent weights beneath the existing learned ternary/binary
centroid tree and preserve its nested BF16 residual boundaries. Train centroids,
residuals and protected block parameters as well; weight LR2e-5, other LR1e-4.
This is **Block-AP-inspired ternary-tree QAT**, not author EfficientQAT, which
does not support that exact representation. Dense E2E then uses the existing
centroid/residual updater. No 2-bit oversize control is mislabeled A.

Save completed window entries and an active-window optimizer every16 updates;
resume reapplies completed windows before collecting the next student prefix.
No giant persistent activation cache. Record window losses, validation,
full-weight parameter counts and changed packed-code bytes. The block-only
start and scheduled dense-trained snapshots receive size-gated HMMT generation.

Long arms use8k for updates1–32,16k for33–96,30k for97–384. Sparse/dense long
arms have identical prefixes, order and schedules; only supervised positions
differ. Prefix truncation does not append fake EOS or splice late reasoning
onto an unrelated prompt. Complete source demonstrations must fit30,720.
Report **actual** labels/prefix lengths/teacher mix; maximum context is not the
average example length. Do not claim millions of labels before the collector
measures them. This is a single corpus pass, not large-scale pretraining.

AdamW, no weight decay, global norm clip1,16-update warmup then cosine to10%.
A centroids/residuals LR5e-6; added protected masters1e-4. B rank16 LR3e-5;
normalized trellis tables/factors1e-3; additive codebooks/scales1e-4. The representation comparison includes
different parameterizations/LRs; it does not isolate capacity alone. Fixed8
validation questions at8k provide dense-CE diagnostics at0 and each export;
validation loss is never the checkpoint selector.

Default parents: R44a_offline_jsd_p2 and R49b_qtip_out4. R50 did not produce
a replacement; keep both. Existing top-level residual factors are continued, not stacked with an
unnecessary second rank16. A must remain a centroid/residual tree, B must
retain QTIP leaves. A larger rebase may leave too little byte headroom for new
LUTs: actual packaging, not the parent score, decides eligibility.

## HMMT is the selection metric

- Development: all63 questions from pinned HMMT-Feb2025/Feb2026. These were
  historically inspected; explicitly exposed development, not untouched test.
- Every size-eligible export gets full dev63 with seed5101. No positive-score
  gate or32-example collapse screen hides an A candidate's result.
- Select the best checkpoint per trajectory on dev correct count, then smaller
  bytes, earlier step/name. Confirm **top2 distinct new trajectories per band
  and both parents**. No main/GSM weighting or training-loss selector.
  For AQLM this includes its pre-training PTQ start (step0): if task training
  hurts, the better starting model can still receive confirmation.
- These six nominees get dev seeds5102/5103, HMMT-Nov2025/30 and128 separate,
  previously unused hard Omni-MATH questions. Nov/history exposure is recorded;
  the different-source128 must exclude all indexed history. Confirmation
  panels do not choose the nominees or tune the round.
- Three seeds mean three single attempts/question, not voting/pass@3 and not
  189independent questions. Preserve per-question means and paired flips.
- The uncompressed R14source gets dev63 as a ceiling/teacher-gap diagnostic.
  It is not an eligible A/B candidate. Prior mixed contest63 is not HMMT63.

Policy remains local T1, thinking,32,000 output tokens/question, full vocabulary,
BF16,top-p.95/top-k20,presence1.5,repetition1; same instruction as previous
TA-aligned research. This is NOT certification against a future hidden official
dataset/runtime. The final test is HMMT-level, not promised to be HMMT itself.

## Data, exposure and physical contract

CPU prep reserves all HMMT/transfer questions before drawing training records.
Historical question text is cached per-file; exact/5-token-shingle70%containment
checks exclude old questions and new evaluation panels. This is heuristic
decontamination, not semantic equivalence or pretraining-clean certification.
Use only answered plain CoT records, excluding proof-converted, visual/diagram
tasks, HMMT references, incomplete thinking and final-answer mismatches.

Select1600 unique problems:1200 with upstream72B-TIR pass-rate≤.5 and400>.5;
stratified64validation leaves1536train. The pass-rate is only a difficulty
proxy, not our student's success rate. Streaming pins a repository revision,
caches accepted records/cursor, and stops after200k scanned records if quotas
cannot be met. That fails explicitly; it never silently reduces sample count
or substitutes evaluation data. All panel hashes/revisions/teacher counts and
rejections are in data/r51/manifest.json.

Standalone exact-code packages include full decoder inputs/tokenizer assets.
Charge every directory file against conservative864,000,000/1,728,000,000bytes.
Oversize exports are SIZE_REJECTED, never evaluated as eligible or silently
promoted to a different bucket. No inference teacher, external weight fetch,
answer retrieval, test-time ensembles, vocabulary mask or extra context budget.

## Pandu commands

Finish or stop any old standalone R51 command before pulling/running setup;
do not launch an overlapping runner on its GPU or output paths. Completed
AQLM projections/packages and evaluation batches are reused. Then prepare on
CPU (existing frozen data are reused; no environment upgrades):

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
./scripts/setup_round51.sh
./scripts/prepare_round51_cpu.sh
```

Setup fetches pinned AQLM and EfficientQAT source; it does not install a different
Torch/CUDA stack. The actual upstream tiny quantizer/optimizer and all five native
representation training/export paths are exercised before marking setup done.
Optional: `./scripts/prepare_round51_cpu.sh --prewarm` also decodes two shared
parents (~17GiB). Default prep avoids this extra disk cost. No teacher download
is needed. Streaming data preparation requires internet; frozen inputs and
local packages support offline training/evaluation afterward.

On genuinely free48GB GPUs:

```bash
unset CUDA_VISIBLE_DEVICES
./scripts/run_round51.sh 2,3 --gpu-memory-utilization 0.90
```

No traces-path argument: this round uses the newly frozen hard corpus. Use one
or more physical IDs. The memory fraction controls **vLLM only**, not training;
do not launch30k training on a partially occupied card expecting that flag to
cap it. No artificial VRAM reservations/spin loops block labmates.

Do not rebind to R50's learned models: the completed review rejected them.
The original frozen R51 parent choices remain in force.

Same run command resumes with changed GPU count/IDs. Save optimizer/RNG every
16updates (also first update and export boundaries); save evaluation every8
questions. Raw generations are saved atomically before grading, so a grading
failure is replayed without regenerating that batch. A partially generated
batch or unsaved update is redone. Failures are printed immediately,
already active workers may finish, then no later job starts. R50's lock/files
are not touched. CPU preparation takes only R51's lock. Successful packages and
generations are retained; restart never clears them. A worker transitions from
learning to its evaluations without a round-wide restore barrier.

Resume now removes completed jobs from the queue **before** launching workers.
It reads small summary/build receipts and checks matching evaluation contracts
and model file stats; it does not reopen multi-GB weights or scan completed
generation text. Unfinished workers skip already-built snapshots and measured
seeds. A cached successful data hash is reused only while path, size, mtime,
ctime, inode/device and expected digest match. Changed files are rehashed.
Setup is needed once after code changes, not on every interruption; neither
CPU data preparation nor old workers need rerunning on an ordinary resume.

```bash
python scripts/275_collect_round51.py
./scripts/run_round51.sh --plan
```

Send runtime/evidence.json, failure-examples.json, final-evidence.txt. Collector
includes actual CE/KL label exposure, BF16 trainable-value changes, optimizer/loss
history, initialization/validation diagnostics, early-stop decisions, physical
sizes, per-question seed means, paired regressions/improvements and raw failure
paths/excerpts. Deliberately unrun later exports are never counted as measured
zero-accuracy candidates.

## Runtime and research decision

### 9 November: trellis startup layout correction

`b_trellis30k` stopped before training with hidden RMSE0.0243052 versus the
0.02 guard, despite output KL0.000483281. The trainable inverse Hadamard left
weights column-major; offline reconstruction stores them row-major. A local
same-values BF16 projection reproduced a different GEMM result with that layout.
The wrapper now returns contiguous weights, including the nested-residual path.
This fixes the demonstrated layout inconsistency without changing the guard,
codes, model values, learning recipe, export format or unrelated trajectories.
It does not prove this was the only source of Pandu's hidden-state drift;
[PyTorch also documents CPU/GPU numerical differences](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html).
The full-size startup probe remains mandatory. Pull, rerun setup, resume the
same runner command; no deletion or restart from scratch is needed.
Validation:652 repository tests passed,9 skipped (two new skips require CUDA),
and the full tiny native smoke passed. No full4B GPU verification was run locally.

### Follow-up: distinguish weight inconsistency from device roundoff

The layout patch alone did NOT fix the full-size startup: Pandu still reported
hidden RMSE0.02412367 and KL0.000225691. The remaining cause is not proven from
that scalar log. Fresh trellis startup now measures every projection against
the loaded parent, before discarding that layer's original weight:

- CPU-decoded BF16 values must be exactly equal to the parent.
- CPU/device FP32 relative error must be<=1e-5, and maximum absolute error
  <=1e-5 times the CPU tensor's largest absolute value +1e-10.
- Final BF16 relative error must be<=0.001; weights must be finite/contiguous.
- All200 pure-trellis projections must pass. Only then can hidden RMSE<=0.05
  and output KL<=0.001 receive `VERIFIED_TRELLIS_ROUNDOFF` acceptance.

The old general0.02 probe limits remain for other methods. An audited weight
failure still aborts even if the global probe looks close. This is an explicit,
bounded numerical acceptance rule, not proof that generation is unchanged.
The native512-token probe is not full-model HF/vLLM parity certification.
Per-layer results are saved in `learning/b_trellis30k/initialization-weights.json`;
the aggregate/worst layers are embedded in initialization/export reports.
The audit runs once at new-trajectory startup, not each update/resume. No
extra persistent dense weights or changed training/export recipe is introduced.
Validation:661 repository tests passed,9 skipped; complete tiny native smoke,
shell syntax and runner plan passed. Full4B CUDA measurements remain pending.

### Resource planning and interpretation

Multi-day intended; no measured full-model time estimate yet. Worker logs
estimate training ETA from completed updates and warn the context curriculum
can slow later steps. Heartbeat20min, updates every16steps; no noisy per-second
round progress. With up to66 packages, resumable additive/window files, per-worker
decoded copies, a large active PV optimizer, temporary publication and generations,
plan roughly **175–240GiB incremental working space** with two workers if most
trajectories continue. Early rejection and already-completed compatible work
reduce this. This is a planning estimate, not a disk cap.
Optional prewarm adds~17GiB. Exact use is measured
on Pandu, not guaranteed by this planning range. Worker-owned decoded copies
are removed after use; compressed parents/evidence/submissions are never deleted.

Local tests cover dense-CE/reference gradients, circular path compatibility,
Hadamard adjoints, exact parent preservation, native24GDN+8attention backward,
protected masters, additive gradients/full-XTX capture, pinned upstream beam/PV
code changes, all-weight native four-layer reconstruction, offline BF16
export/reload and the actual trainer's state/publication/reuse path.
They do not establish full4B30k CUDA memory capacity.
Local smoke uses Torch2.8/Transformers5.14.1 on CPU; Pandu's existing
Torch2.10 CUDA stack is unchanged and setup reruns these small native checks.
Expansion validation6Nov:609repository tests passed,7skipped in the isolated
Transformers5.14.1 development runtime. Separate actual author PV resume/code
change test, all200-projection native PV trainer, five representation exports
and both A/B four-layer Block-AP tests passed. No full4B CUDA run has been made.

Finalization validation8Nov: **645 repository tests passed,7 skipped** in the
isolated Transformers5.14.1 development runtime. Native smoke also passed the
actual staged CE trainer, parent-KL trainer and resume, initialization probe,
PV trainer, representation exports and both four-layer block paths. Regression
tests cover exact KL gradients, no mutation by the parent reference, severe-only
futility, legacy schedules, dependency/PV scheduling and grading-error replay
without GPU regeneration. Shell syntax and the full runner plan pass. This
still does not certify full4B CUDA capacity or measured frontier improvement.

If dense succeeds but sparse fails, retain the data/supervision mechanism. If
LUT wins, deepen that learned representation; if joint A wins, inspect recurrent
stability and protected changes rather than launch a cold bit sweep. If all
lose, use the parent-vs-source HMMT gap and failures to choose a different
representation, not another tiny LR/bit-width sweep. If AQLM PTQ is coherent
and improves with learning, that is a concrete route to deepen rather than a
reason to restart low-bit scalar cold starts. If parent-anchored learning
beats the matched unanchored arm, retain that capability-preservation mechanism.
PV and full-weight block training are now bounded executable native adaptations;
YAQA and WISD/OnQ remain unported. No family is exhausted by this one configuration.
See the [coverage decision](../../../docs/research/R51-COVERAGE-DECISION.md).
Keep at least the final several days for best-package/eval.sh validation.

Background: [wide literature audit](../../../docs/research/FINAL-AB-LITERATURE-AUDIT-2026-11-05.md),
[QTIP](https://github.com/Cornell-RelaxML/qtip),
[AQLM/PV source](https://github.com/Vahe1994/AQLM),
[OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning),
[HMMT Feb2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025),
[Feb2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026),
[Nov2025](https://huggingface.co/datasets/MathArena/hmmt_nov_2025).
