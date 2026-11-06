# Round 51 — dense contest learning, trellises and additive quantization

Status: **BUILT — UNMEASURED**, 6 November 2026. R50 remains running and frozen.
Final target: Track1 A10% and B20%, HMMT-level reasoning, deadline23 November.
No C sweep, no checkpoint/submission promotion without new evidence.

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

## Ten full trajectories, twenty-two new physical candidates

Each sees the **same1536 distinct training examples once**, same order and
384optimizer updates×4examples. Export at128 and384; neither teacher-KL nor
validation CE vetoes generation. The two retained parents and the two new
pre-training AQLM packages are also evaluated. Twenty learned snapshots plus
two AQLM PTQ starts =22 new candidates, not22 independent training runs.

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
| a_aqlm_dense30k | New upstream AQLM representation, then learn books/scales |All|30,720|
| b_aqlm_dense30k | New upstream AQLM representation, then learn books/scales |All|30,720|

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
stay fixed during this phase. **This is not PV-Tuning**: no global master-weight
discrete-update mechanism is claimed. The portable decoder needs no AQLM
installation or network and charges every codebook. Run full HMMT63 both
before and after learning; zero initial accuracy does not suppress recovery.
An oversize PTQ parent produces explicit PARENT_SIZE_REJECTED descendants;
it is not trained/evaluated as an eligible A/B model.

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
validation questions at8k provide dense-CE diagnostics at0/128/384 only;
validation loss is never the checkpoint selector.

Default parents: R44a_offline_jsd_p2 and R49b_qtip_out4. If a reviewed R50
winner is chosen before R51 starts, the parent-binding command below accepts
it. Existing top-level residual factors are continued, not stacked with an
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

Prepare now while R50 runs (CPU only; no environment upgrades):

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
./scripts/setup_round51.sh
./scripts/prepare_round51_cpu.sh
```

Setup fetches the pinned AQLM source (Apache2); it does not install a different
Torch/CUDA stack. The actual upstream tiny quantizer and all four native
representation training/export paths are exercised before marking setup done.
Optional: `./scripts/prepare_round51_cpu.sh --prewarm` also decodes two shared
parents (~17GiB). Default prep avoids this extra disk cost. No teacher download
is needed. Streaming data preparation requires internet; frozen inputs and
local packages support offline training/evaluation afterward.

After R50 review, on genuinely free48GB GPUs:

```bash
unset CUDA_VISIBLE_DEVICES
./scripts/run_round51.sh 2,3 --gpu-memory-utilization 0.90
```

No traces-path argument: this round uses the newly frozen hard corpus. Use one
or more physical IDs. The memory fraction controls **vLLM only**, not training;
do not launch30k training on a partially occupied card expecting that flag to
cap it. No artificial VRAM reservations/spin loops block labmates.

Optional reviewed rebase, only before any R51 training/evaluation:

```bash
python scripts/271_prepare_round51.py parents --a checkpoints/r50/packages/REVIEWED_A --b checkpoints/r50/packages/REVIEWED_B
```

Those are placeholders, not nominated R50 models. Do not use the last step
automatically. Rewarming is optional after a rebase; cache names use content
hashes so old decoded weights cannot masquerade as the new parent.

Same run command resumes with changed GPU count/IDs. Save optimizer/RNG every
16updates (also first update and export boundaries); save evaluation every8
questions. A partial update/batch is redone. Failures are printed immediately,
already active workers may finish, then no later job starts. R50's lock/files
are not touched. CPU preparation takes only R51's lock. Successful packages and
generations are retained; restart never clears them. A worker transitions from
learning to its evaluations without a round-wide restore barrier.

```bash
python scripts/275_collect_round51.py
./scripts/run_round51.sh --plan
```

Send runtime/evidence.json, failure-examples.json, final-evidence.txt. Collector
includes actual label exposure, BF16 trainable-value changes, optimizer/loss
history, validation diagnostics, physical sizes, per-question seed means,
paired regressions/improvements and raw failure paths/excerpts.

## Runtime and research decision

Multi-day intended; no measured full-model time estimate yet. Worker logs
estimate training ETA from completed updates and warn the context curriculum
can slow later steps. Heartbeat20min, updates every16steps; no noisy per-second
round progress. With22 packages, resumable additive projection files, per-worker
decoded copies, optimizer states, temporary publication and generations, plan
roughly **80–110GiB incremental working space** with two workers.
Optional prewarm adds~17GiB. Exact use is measured
on Pandu, not guaranteed by this planning range. Worker-owned decoded copies
are removed after use; compressed parents/evidence/submissions are never deleted.

Local tests cover dense-CE/reference gradients, circular path compatibility,
Hadamard adjoints, exact parent preservation, native24GDN+8attention backward,
protected masters, additive gradients/full-XTX capture, pinned upstream beam
code changes, offline BF16 export/reload and the actual trainer's state/
publication/reuse path. They do not establish full4B30k CUDA memory capacity.
Local validation6Nov:605repository tests passed,7dependency-dependent skips;
pinned upstream AQLM tiny fit/beam and all four native export/backward paths
passed. Local smoke uses Torch2.8/Transformers5.14.1 on CPU; Pandu's existing
Torch2.10 CUDA stack is unchanged and setup reruns these small native checks.

If dense succeeds but sparse fails, retain the data/supervision mechanism. If
LUT wins, deepen that learned representation; if joint A wins, inspect recurrent
stability and protected changes rather than launch a cold bit sweep. If all
lose, use the parent-vs-source HMMT gap and failures to choose a different
representation, not another tiny LR/bit-width sweep. If AQLM PTQ is coherent
and improves with learning, that is a concrete route to deepen rather than a
reason to restart low-bit scalar cold starts. PV-Tuning, YAQA, genuine
full-weight block training and WISD/OnQ remain open; this round does not exhaust
them. See the [coverage decision](../../../docs/research/R51-COVERAGE-DECISION.md).
Keep at least the final several days for best-package/eval.sh validation.

Background: [wide literature audit](../../../docs/research/FINAL-AB-LITERATURE-AUDIT-2026-11-05.md),
[QTIP](https://github.com/Cornell-RelaxML/qtip),
[AQLM/PV source](https://github.com/Vahe1994/AQLM),
[OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning),
[HMMT Feb2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025),
[Feb2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026),
[Nov2025](https://huggingface.co/datasets/MathArena/hmmt_nov_2025).
