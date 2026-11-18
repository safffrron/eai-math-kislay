# Historical handoff — post-midterm through R52 startup

## R52 NumPy-2 ANS startup fix — 18 November 2026

Pandu stopped in CPU setup before full experiments: constriction raised
`TypeError: 'ndarray' object cannot be cast as 'ndarray'` at `encode_reverse`.
Reproduced unchanged code under isolated NumPy2.2.6: `np.unique` preserves
matrix shape in `return_inverse`, while the ANS binding requires rank1 int32.
Fix explicitly uses a C-order flat integer stream, preserving original shape
metadata, decoded values and legacy compressed bytes. No NumPy downgrade or
CUDA dependency change. Added matrix/transpose/stride/3D/scalar/constant
regressions and an early native codec smoke; setup identity now records NumPy.
Full repository suite:694 passed,9 skipped. R52's18 tests pass under both
NumPy1.26.4 and2.2.6. Native32-layer/200-projection CPU integration, offline
BF16 reconstruction, deletion/output-KL backward and staged resume pass under
both versions (isolated local dependencies; existing installs unchanged).
Full4B CUDA behavior remains a separate Pandu check.

User's CPU preparation succeeded after the setup failure. Keep its frozen
manifest/parents/data; pull, rerun setup, then run R52. Do not delete preparation
or rerun archived R51. User also confirmed62.21GiB cleanup, repo288G;
receipt `.work/retention/midsemester-7w8psa1q`. Removed44 losing weights and
R51 training/build state; no trash copy. R52 inputs and evaluation records kept.

## Pre-R52 server cleanup — 17 November 2026

User inventory:350G repo/322G checkpoints; R51 accounts86G, including75G
packages. Another128G is home vLLM compilation cache with active Ray/PPO/vLLM
processes: leave it alone, do not kill them. New stdlib
`scripts/289_cleanup_completed_r51.py` previews completed R51 scratch (~12GiB).
Explicit `--prune-r51` also discards44 lower-ranked learned exports (50.41GiB),
preserving top10 per band on seed5101, nominees, sparse32 and frozen R51/R52
inputs. Other rounds, all submissions/data/results/vendors/home caches stay.
Apply verifies reviewed/live completion, export hashes, symlinks and runner/
process safety; receipts preserve metadata. No trash; pruned weights and old
optimizer resume are sacrificed. User subsequently ran it successfully on
Pandu (see18 November entry above); no direct server access was used here.
[Commands and limitations](../operations/POST-MIDTERM-RETENTION.md).

## R52 final campaign built — 17 November 2026

[Contract/commands](../../experiments/rounds/r52_final_frontier/ROUND.md).
10 physical build arms (WaterSIC and block-prefix Qronos, HPTQ-style Babai,
best-BF16 AQLM for A/B, two sparse32 interpolations);8 conditional recovery
trajectories/18 snapshots (Deletion Tuning and last-block output-aware KL).
HMMT63 first; severe early regressions stop; top2 additional contenders/bucket plus
retained A/B/sparse32 receive repeated dev and Nov/old-hard/new-hard confirmation.
Real ANS streams and every mask/base/scale byte charged. No C work or submission
mutation. Native adapters are not paper-identical reproductions or measured gains.

New files282–288 and frontier52/entropy52/vendor52/ptq52/learning52. Setup adds
only constriction0.4.2, retains pinned CUDA stack. CPU prep freezes R51 corpus,
matches reusable control contracts and reserves new hard128. Run with1+ physical
GPUs; no traces argument. Resume receipt-only, per-projection/per8-update/per8-
question saves; old R51 outputs untouched. Real tiny CUDA cores run on Pandu
before full jobs. Final official offline verification remains a separate step.
Validation:676 repository tests passed,9 skipped; native32-layer/200-projection
CPU ANS restore, actual deletion/output-KL staged training and optimizer resume
passed under an isolated Transformers5.14.1 test install. Shell syntax, lint
and Markdown links passed. Real CUDA/Babai kernels and full4B memory capacity
are not established on this Mac; the first Pandu run executes a real CUDA smoke.
The dated R51 priorities below are historical; R52 now implements the selected
directions, not every open literature method.

## R51 complete and reviewed — 17 November 2026

[Analysis](../../experiments/rounds/r51_dense_contest/ANALYSIS.md),
[failure review](../../experiments/rounds/r51_dense_contest/FAILURE-REVIEW.md).
Four owner-supplied files agree:358 JSON archive members,64 size-valid exports,
91 evaluation panels,20 training trajectories and910 sampled wrong excerpts.
B-trellis stopped intentionally at32; later exports are unrun, not failed scores.
All required confirmation is present. Full checkpoints/raw generations remain
on Pandu; supplied hashes are not independently reverified here.

B out4 parent and sparse32 both93/189 HMMT dev responses (63questions,3seeds);
Nov13/30 versus15/30; transfer37/128 versus38/128. Keep both, no robust promotion.
Trust128 is80/189,13/30,42/128: transfer tradeoff, not HMMT winner.
A parent4/189,0/30,17/128; both nominees2/189 and0/30, with worse transfer.
Source4B36/63 at one seed. Frozen submissions unchanged; these are not TA scores.

Dense teacher CE falls while B correct answers fall29→18/63 and wrong-finished
rise8→44; parent KL partly protects capability, not a frontier. The30k-cap
arms actually reach19,478tokens, no>24k input. B-AQLM27/200 projections end
with worse reconstruction MSE than initialization; cold AQLM produces gibberish.
PV genuinely changes integer codes and all block windows improve local validation
NMSE, but neither delivers the best hard-math model. Trellis200-layer roundoff
audit passed; its accuracy early-stop occurred after actual training, not startup.
One two-box answer extraction false negative is documented; frozen labels retained.

Importer281 validates/archives evidence separately from runtime. Next round is
the user's FINAL round before23 November: prioritize genuinely different A
representation and bounded capability-preserving B changes using the November12
literature-gap audit. Do not repeat another broad dense-CE sweep or claim all
published algorithms exhausted. These were the design inputs for R52 above.

## R51 roundoff audit and direct resume — 9 November 2026

The layout patch below was insufficient on Pandu: hidden RMSE0.02412367,
KL0.000225691, again before any `b_trellis30k` optimizer update. Do not claim
the exact full-size cause has been reproduced locally. The runner now audits
all200 trellis projections once at fresh initialization: CPU reconstruction
must match the loaded parent BF16 values exactly; pre-rounding CPU/device
relative error<=1e-5 and max absolute error<=1e-5*max|CPU weight|+1e-10;
post-BF16 relative error<=0.001; finite values and contiguous layout required.
Only if ALL200 pass may hidden RMSE<=0.05 with KL<=0.001 use the explicit
`VERIFIED_TRELLIS_ROUNDOFF` exception. No unconditional threshold increase;
unverified/malformed/changed weights still abort, even with small output KL.
Full per-layer details persist in learning/b_trellis30k/initialization-weights.json;
the initial report includes worst layers and is propagated to learned exports.
No data, LR, codes, trained-parameter scope, decoder or completed result changed.
This exception currently requires pure QTIP/LUT parents (the actual frozen B
parent); it must not silently excuse nested residual arithmetic.

Resume now filters finished jobs from the queue using small completion/build
receipts and matching evaluation contracts/model file stats, before spawning
workers. It also skips completed training snapshots/evaluation seeds inside an
unfinished worker. Original completed evidence is reused without scanning long
generations or rehashing model weights. Successful frozen-data hashes are cached
against path/size/mtime/ctime/inode/device and expected digest; changed inputs
are rehashed and still rejected if wrong. Partial generation batches stay pending.
No --skip-checks or reset flag. Pull and run setup once for the patched code;
afterward ordinary interruptions require only the same run_round51.sh command.
The failed trellis job is the first remaining job if preceding workers finished.
Storage cleanup remains deferred until R51 review.
Validation:661 repository tests passed,9 skipped; full tiny native Qwen smoke,
shell syntax and runner plan passed. New tests cover non-power-of-two Hadamard
audits, BF16 boundary crossings, changed/nonfinite weights, the bounded probe
exception, receipt-only queue filtering, partial/early-stopped resume, frozen
data hash caching and changed model contracts. Full4B CUDA remains unverified
locally; the new measurements must come from Pandu.

## R51 trellis layout hotfix — 9 November 2026

Pandu stopped `b_trellis30k` before its first update: initial hidden relative
RMSE0.0243052 exceeded0.02; parent-to-wrapper KL0.000483281. Not an OOM.
Found a concrete layout mismatch: the inverse Hadamard ends with a transpose,
so the training weight had stride(1, rows), whereas the offline BF16 restore
uses contiguous stride(columns, 1). Identical BF16 values can consequently
take different GEMM/reduction paths. A deterministic local256x128 projection
reproduced5 differing outputs among512x256 values before the fix, none after.
This demonstrates the bug, not full-size reproduction of Pandu's exact drift.

Only learned-trellis forward outputs (including nested residuals) are now
contiguous. Codes, LUT/factors, decoder, analytic gradient, learning settings,
probe thresholds, data/contracts and all other trajectories are unchanged.
New CPU/optional-CUDA tests assert layout and same-value GEMM agreement; native
smoke checks all200 trellis projections. Rerun setup after pulling, then the
same round command. Do not delete/reset any packages, data or optimizer states:
the failed worker has not trained; completed workers are reused. Full4B CUDA
verification remains the retained startup probe on Pandu, not a local claim.
Validation:652 tests passed,9 skipped (including two new CUDA-only cases),
complete tiny native Qwen smoke passed, shell syntax and diff whitespace passed.
Broad storage cleanup remains deferred until the user sends R51 results.

## Concurrent cache cleanup — 8 November 2026

User reports527G home/318G checkpoints while R51 runs. New stdlib-only
`scripts/280_cleanup_completed_caches.py` previews, then `--apply` deletes
only completed R50 `restores/` and downloaded9B `teacher/`. Requires COMPLETE
runtime evidence, checks retained compressed-original hashes and teacher pin,
and protects frozen R51 parent paths. Keeps every package/training state,
R51/R14, data, results and submissions. Holds only R50's lock; permits recognized
R51 workers/descendants, refuses old R50 or unclassified vLLM consumers.
Do not start an R50 standalone worker during apply. Deletion receipt/metadata
are retained; BF16 copies can be decoded again and teacher redownloaded at the
saved revision. No model weights were deleted on Pandu by this local change.
Five targeted tests passed. This adds no file to R51's setup identity and changes
no running experiment code. Savings depend on which caches remain; inspect
the printed inventory, and request a size breakdown before broader cleanup.

## R51 finalized after R50 — 8 November 2026

[Executable contract](../../experiments/rounds/r51_dense_contest/ROUND.md):20 A/B
trajectories, up to60 learned snapshots +6 AQLM/block starts. Adds A/B
parent-anchored dense30k (same data/LR/capacity as unanchored controls), a bounded
native initialization probe and full HMMT63 at step32. A severe correct-count
loss stops later training; keep measured32 package/evidence, mark later
snapshots unrun. Otherwise resume exact state to128/384. Old started trajectories
retain128/384, and existing AQLM/data/source/control results remain reusable.
No R50 promotion, no C sweep, no claimed measured frontier.

R1/QwQ hard corpus, dense-vs-sparse/8k-vs30k, protected A, B trellis LUT,
author AQLM/PV and all32-layer1/4-window QAT remain. Retained-parent baselines
precede dependent training, but independent builders can use the other GPU.
Only one host-memory-heavy PV worker runs at once. Evaluation saves raw batches
before grading. Early decisions, CE/KL label counts and actual initialization
diagnostics reach collector275. Tiny native staged training/parent-KL resume,
five representation exports, actual PV and both block paths passed locally;
not a full4B30k CUDA capacity or HF/vLLM parity certification.

Let old standalone R51 work finish or stop it before pulling/setup; do not
overlap it with the full runner. Setup/CPU prep then run_round51.sh 2,3 (no
traces argument), or3 for one GPU. Existing packages are not deleted/rebuilt.
Default generation memory.90; it does not cap training. Plan175–240GiB
incremental disk if most arms continue, PV60–90GiB host RAM. Keep final days
for offline package and official eval.sh verification. Older notes below are
decision-time history, superseded where this section differs.

## R50 complete and reviewed — 8 November 2026

[Analysis](../../experiments/rounds/r50_stronger_teacher/ANALYSIS.md),
[failure review](../../experiments/rounds/r50_stronger_teacher/FAILURE-REVIEW.md).
All16 new exports fit; eight trained trajectories all regress. B teacher8k
main199/560 and fresh54/256 versus parent511/560 and242/256; paired fresh
losses188, gains0. A teacher main77/fresh26 versus243/87. C teacher177/52
versus527/241. No promotion or R51 parent rebind. Retained C-QTIP fresh246/256
is a new measurement of an old model, not a new method. Frozen submissions unchanged.

The9B teacher scores34/63 contest versus adapted4B43/63 at one seed. Long
training really reaches29,949 tokens, but384x4x64 gives at most98,304 direct
labels; this is not dense long-solution learning. B/C shorten drastically and
give fluent wrong answers; A still wanders. Falling training CE is not a fixed
validation result. Sparse ending-biased labels, narrow target styles and broad
unconstrained adaptation are plausible contributors, not isolated causes.
Tiny native smoke passes; full4B train/export/HF-vLLM parity remains unverified.

Five answer-equivalence false negatives are independently checked among eight
C-QTIP fresh failure excerpts. Keep frozen labels; any correction must be a
uniform problem-aware regrade, not a selective score increase. These do not
explain the large paired regressions. Reviewed files are separate from runtime
to avoid Pandu pull collisions. Importer279 validates counts/history/provenance.

User has queued R51 source4B HMMT and independent B/A AQLM workers on GPU3;
their results are not in these attachments. Do not interrupt, mutate their
contract or launch a second overlapping runner. AQLM tests a different
representation and can continue. Before a broad CE sweep, recommend a small
full-size parity/early-generation pilot; do not infer dense labels automatically
fix the failure. R51 operational code was not changed by this review.

## R50 grading/resume hotfix — 7 November 2026

User log: `c_uniform_teacher30k` finished a63-question generation batch, then
`answers._as_number` raised `OverflowError` converting a huge rational to float.
The vLLM/NCCL shutdown messages followed that exception; this is not evidence
of a GPU failure. Numeric fallback now catches overflow and rejects nonfinite
values; ordinary tolerance/symbolic checks and exact-string fallback remain.
LaTeX fractions divide exactly before float conversion to avoid inf/inf.

Shared evaluator251 now atomically saves the raw batch before any grading.
Resume grades that batch before model loading, handles a crash after result
commit idempotently, and preserves the dev32 stop. Unexpected grader errors
still surface with raw text retained; they are not silently scored incorrect.
Old failed batches had no such file and must regenerate once. Completed
training, teacher draws, panels and saved batches remain reusable; no reset,
package upgrade or new sampling/training policy. Stop an old live invocation
before pulling, then rerun the same run_round50.sh command. R50 setup identity
is unchanged by these shared-file edits. Full evidence still pending; partial
learned B/C results are poor, not a demonstrated new frontier or a reason to
replace R51 parents yet.

## R51 built alongside running R50 — 6 November2026

[R51 contract](../../experiments/rounds/r51_dense_contest/ROUND.md):18 A/B-only
trajectories,36 learned exports +6 AQLM/block-trained starts. Same1536 pinned answer-checked R1/QwQ hard
math demonstrations, sparse64 vs dense full-vocabulary labels,8k vs30k
curriculum, A native protected-dynamics learning, B expanded trainable trellis
LUT/SU/SV. Added actual pinned AQLM k-means/full-XTX beam at A1.5/B3body bpw,
then codebook/scale dense CE. Added actual author PV optimizer with all200
full-model gradients, CPU latent masters, GPU code beam, matched fixed-code8k
controls; one PV job at a time for host RAM. All32-layer Block-AP in1/4-layer
windows: author EfficientQAT affine core for B; ternary-tree adaptation for A;
then dense E2E-QP. Per-projection/window resume, layer-bounded covariances;
no31GB Hessian cache. These are native adapters, not paper-identical pipelines,
official HYB/YAQA, or a claim every published method is exhausted.
HMMT-Feb2025/26 dev63 alone selects top2 distinct trajectories/band; parents
and nominees get3 dev seeds, Nov30 and disjoint hard transfer128. No main/GSM
composite, no treating repeated seeds as new questions. Source4B is diagnostic.

CPU prep is independent of R50 and needs no new teacher model download:
setup_round51.sh, prepare_round51_cpu.sh; optional --prewarm adds~17GiB.
Then run_round51.sh 2,3 (no traces argument). R50 results can inform an explicit
parent rebind BEFORE R51 starts; existing residuals are continued, not blindly
stacked. Actual byte ceilings still gate every export. No submissions changed.
Collector275 reports actual supervised labels, training/validation diagnostics,
physical sizes, seed/question means and paired failures. Native tiny-model
tests do not certify full4B30k CUDA capacity. User-owned output/ and tmp/ kept.
[Coverage decision](../research/R51-COVERAGE-DECISION.md) explicitly keeps unported
methods open. No claim of exhausting all known methods or guaranteed rank1.
Budget140–200GiB incremental disk; PV~60–90GiB host RAM. Completed PV optimizer
cache is retired after both exports; interrupted state remains resumable.
Validation is recorded in ROUND.md; no full4B CUDA run on this development host.

## Literature audit — 5 November 2026

[Final A/B literature audit](../research/FINAL-AB-LITERATURE-AUDIT-2026-11-05.md)
compares published methods with executed coverage. R50 stays unchanged.
Highest-value gaps: complete QTIP learning/YAQA for B; genuine additive-codebook
PV or staged representation training for A; harder teacher data and substantially
more direct prediction targets. R50's384×4×64 budget is at most98,304 direct
labels per trajectory despite long prefixes; this is an open limitation, not
proof of the plateau's cause. New leads include WISD (same4B/HMMT, but final
student BF16 and different evaluation), OnQ, CAT-Q/ScaleQ and LLVQ. CAT-Q's
official full trainer was not verified; TernaryQuench/Tetra are independent
implementations. Do not call these built, tested, or automatic A/B improvements.
Use the audit's provisional queue after R50, not another indiscriminate sweep.

## Final-checkpoint requirements — user-relayed announcement, 5 November 2026

- Deadline: **23 November 2026, 11:59 pm**. The quoted announcement does not
  specify a timezone; do not silently assign one.
- **Track 1 only; both 10% (A) and 20% (B) targets.** No final C/40% or Track 2
  submission work is required under this announcement.
- Evaluation: **HMMT-level difficulty, not necessarily HMMT itself**. Prioritize
  transferable contest reasoning, not optimization for a particular public test.

Apply this to the next round: A/B receive the experimental budget; C is useful
only when it answers a specific A/B teacher/control question. User explicitly
wants **HMMT accuracy to drive evaluation/selection from the next round**:
an explicit HMMT development panel (not mixed AIME/HMMT contest63), with disjoint
hard-contest confirmation for finalists. Main/GSM become optional finalist
regression checks, not routine per-arm suites or a weighted promotion metric.
Use matched seeds, mean single-attempt accuracy and training-overlap audits;
do not call historically inspected questions untouched. Keep the
working A parent and B frontier as fallbacks. Reserve time before the deadline
for exact size checks, offline restore and official-evaluator verification.
This planning update does not change R50's frozen recipes, selection rules or
running jobs, and does not modify submitted releases.

## Current: 5 November2026, R49 reviewed / R50 built

[R49 analysis](../../experiments/rounds/r49_precision_recovery/ANALYSIS.md): complete,
all16 physical builds fit. B out4=511main/377GSM/76contest/990fresh against
QTIP516/370/69/984; useful challenger, not universal/statistically clear winner.
C HQQ527main/999fresh, uniform6 contest82/126, QTIP GSM383/400. New A all0/32;
keep R44 functioning A. CE-only learned but teacher-KL selection chose identity.
Do not repeat that selection as a verdict on CE generation quality.

[R50 contract](../../experiments/rounds/r50_stronger_teacher/ROUND.md):8 learning
trajectories,16 early/late physical exports,6 controls. New Qwen3.5-9B teacher,
two30k thinking draws per TRAIN question, answer-verified first-correct (not
shortest); matched canonical/teacher pairs, B8k/30k horizon comparison, B rank16
and C rank32 corrections, A existing centroids/residuals from functioning R44.
Selection uses dev generation, not KL; hard fresh256 never selects models.
Teacher/source diagnostic panels do not enter training. No official-runtime
pass/accuracy improvement/full4B30k CUDA capacity claimed. Frozen releases stay.

Run setup50/run50; changing GPU IDs/count on resume preserves teacher jobs,
optimizer states and completed responses. First9B download~19GB, no core-stack
upgrade. Keep R49out4, R48QTIP B/C,HQQ6, R44A/uniform6, source and R49 data.
No R48Hessians required. User-owned output/ and tmp/ untouched.

GPU-busy CPU prewarm: `./scripts/prepare_round50_cpu.sh` hides CUDA, runs setup,
freezes/downloads data and teacher, caches prompt/canonical token IDs and six
shared decoded parents (~50GiB extra; `--skip-restores` omits those). Later run50
reuses them across trajectories/controls; training cleanup preserves shared
copies. No experiment/sampling change. Teacher-output processing/new exports
still depend on GPU results. Local tests do not establish full CUDA capacity.

## Historical R48→R49 handoff

Updated **2 November2026**. [R48 reviewed](../../experiments/rounds/r48_canonical_frontier/ANALYSIS.md):
**real B frontier improvement, not a contest sweep**. QTIP L16 main516/560,
GSM370/400, fresh989/1024 versus tile507/343/949; two-seed contest69/126 vs71.
QTIP remaining main errors:33 truncated,11 finished. C HQQ6 main527 versus
uniform6's515, but both fresh995; QTIP C GSM383 leads, fresh990 loses5.
All new A models0; retain R44 offline-JSD p2 main243/GSM143/fresh565.
R48 reviewed-metrics and failure review preserve counts, hashes and checker
defects without changing scores. Never repeat zero-A full confirmations.

Next [R49](../../experiments/rounds/r49_precision_recovery/ROUND.md) is **built,
unmeasured:16 new arms (A4/B6/C6),7 controls**. Exact QTIP donor precision
splices; C HQQ embedding8 and native GPTAQ4/8; two A projection upgrades;
five fixed-code channel-gain recovery arms including matched B CE/KL.
Positive dev32 gate, full main/GSM/two contest seeds, frozen nomination then
new fresh1024. R48 controls reused only on matching identity/data/policy/runtime.
R49 gains are not full QTIP SU/SV tuning or a novel algorithm. AWQ/YAQA/AQLM/
PV/VPTQ/full-parameter training remain open. No submissions changed.

Run setup49 then run49 on free48GB GPUs; see ROUND.md. Keep R49's named R48
parent packages and full `hessians/short2500`. Default vLLM memory.9, max32 sequences; custom fraction does
not cap training. Native CPU200-projection backward and exact offline reload
pass, actual GPTQModel7.3.2 dynamic4/8 configuration tested; no full4B CUDA
capacity claim. Own regenerated caches evicted, standalone packages retained.

Pandu cleanup after R48: `python scripts/264_cleanup_after48.py` previews four
unused author cache paths (~32GiB); `--drop-rejected` also prunes the finite
R47/R48 losing/intermediate list (~37.18GiB weights + R47 training state).
Use `--while-round49 --apply` to clean concurrently without pausing R49; its
worker descendants are allowed, old/conflicting/unclassified workers still
block. Reviewed package hashes are verified before deletion.
All R49 inputs, all R48 C contenders, QTIP/GPTQ/GPTAQ B, submitted packages and
data/evidence stay. No `rg` dependency. Details and irreversible-pruning caveats:
[retention policy](../operations/POST-MIDTERM-RETENTION.md). No server deletion has
been performed locally; Pandu preview/apply determines actual savings.

[Midsem evaluator audit](../research/MIDSEM-EVALUATOR-AUDIT-2026-11-02.md) pins
lavinianongbri/cs6013 at `0a7f1840`. The nested midsem config's prompt/sampling
match R48/R49 exactly, and phase2 is BF16/offline. The upload is incomplete:
its math evaluation/ and pyproject are absent; the root evaluation/ is GPQA
and CLI-incompatible. Bundled HMMT50 has 17/17/16 questions from 2023/24/26,
but the actual run's dataset override/seed/checker/runtime remain unverified.
Do not replace the running round or import this public test set into training.

Professor's 1 November email (provided by user): B .40 joint second, C .48 second;
leaders .44/.50. Public MidSem CSV checked 2 November confirms A 2/100 (not 0),
B 40/100 and C 48/100 in both tracks; achieved sizes 9.7962/19.8255/36.6574%.
Presentation later; current work is research. Earlier10-point leaderboard
scores were scaled scores, not evidence of100% raw math accuracy.

### Historical R47→48 construction

As of **26 October2026**, the latest review was
[R47](../../experiments/rounds/r47_outcome_learning/ANALYSIS.md): **no broad frontier**.
B RL main500/GSM326/fresh230 versus parent508/342/239; C RL508/350/239
versus parent525/372/248. CE loses substantially more. RL beats this imitation
control, not the parents. All12 physical exports fit and change real weights.
18,432rollouts yield only310B/125C selected mixed groups; narrow adaptation,
small residual capacity and sparse preservation remain plausible limitations.
Checked failures include dropped quantities/units and elementary arithmetic,
not just difficult contest questions. An identity-matrix checker artifact is
annotated without changing old scores. A unchanged; R47 fresh256 now exposed.

Keep B tile/C uniform6 defaults, B R46 matched-CE contest alternative and
C R45 witness-JSD contender. No new upload or checkpoint promotion.

Next [R48](../../experiments/rounds/r48_canonical_frontier/ROUND.md) is **built,
unmeasured:33 configurations (A6/B14/C13) plus three incumbent replays**.
Actual HQQ/SINQ/GPTQ/GPTAQ and QTIP3INST/V1 full-Hessian LDLQ, higher C precision,
GDN-protected B, longer calibration, QTIP L12/L16 depth, attributed QUASAR/Nota
author models and four QUASAR A/B recompressions. QTIP has no fine-tuning;
QUASAR is a trained-weight BF16 reconstruction test, not its full W4A4 runtime.
No new original full-parameter training is claimed. AWQ/Qronos/YAQA/EXL3/
AQLM/PV/VPTQ still unbuilt; the original56-slot proposal is archived as backlog.

Every eligible model runs four panels; then frozen top2 new models per bucket
and incumbents get reserved fresh1024 and a second contest seed. Source/data
exclusions and real package bytes are recorded. Missing unseen rows block
confirmation explicitly, not independent build/evaluation. Exact-code exports,
tiny native32-layer reload/forward and resume checks pass locally; full4B CUDA
capacity/accuracy are not certified. Setup preserves the CUDA stack and adds
only the missing HQQ logging helper `termcolor` with `--no-deps`. Completed
per-tensor builds/Hessians and evaluation batches resume; parts/native/BF16
caches are evicted after their standalone package/evaluations. See ROUND.md
for memory/storage caveats and commands. Frozen submission repositories untouched.

R48 startup correction: GPTQModel7.3.2's metaclass hid its supported `gptaq`
field from class-signature inspection. Setup/build now use the same verified
real constructor; no GPTQ fallback or package upgrade. Failed/stale setup blocks
the runner before any data scan. Historical question exclusions now stream with
progress and per-file resume caches; frozen inputs/experiment recipes stay intact.

### Historical R45→46 transition

The prior reviewed research was
[R45](../../experiments/rounds/r45_verified_repair/ANALYSIS.md): B scale50 loses
main508→503/560 but gains GSM681→694/800; C uniform6 gains522→525/560 and
741→753/800. Neither establishes a robust all-panel frontier. C's R44/R45
ranking reverses. Keep both parents and useful challengers, not just nominees.
A remains R44 offline-JSD p2:252/560 and282/800, not replayed in R45.
The short2500 BF16 teacher scores523/560 in R45; it is adapted, not pristine.
[Round46](../../experiments/rounds/r46_verified_continuations/ROUND.md) was built to
fully confirm B verified-CE/C witness-JSD, recover the early C CE
step, and compare verified continuations with matched canonical-solution CE.
Seven challengers, three controls,68 stages. No A retraining this round.
R46 restoration now runs inside each independent worker before its GPU command:
parallel lossless CPU decode, unchanged tensor math, cached decoded copies and
per-parent locks. This removes the serial multi-model restore barrier, not the
initial CPU/disk work or the need for shared-server GPU reservations.
At that historical transition no midterm leaderboard results were supplied;
the later professor email is recorded at the top of this file.

## Models and evidence

| Target | Week08 selection | Evidence |
|---|---|---|
| A / 10% | R41 hidden8, R43 `a_hidden` | R43 main230/560 (41.07%), GSM30.00%; 847,700,737B |
| B / 20% | R42 tile-weight, R43 `b_tile` | R43 main515/560 (91.96%), GSM84.88%; 1,715,523,380B |
| C / 40% | Exact Week2 R18 nested-tail | Historical R23 main91.8%, holdout60.3%; new container3,171,971,637B |

A's fresh GSM gain supports hidden8, but main ranking changes across seeds.
B tile leads the historical R43 main panel, not every distribution: KL exchange has
stronger GSM, Week5 protect-down stronger diagnostic179. C has no R43 replay.
Read the [shortlist](../planning/CANDIDATE-SHORTLIST.md) before comparing scores.

## Release boundary

Week08 code/HF paths and hashes are in
[release operations](../operations/MIDSEM-SUBMISSION.md). A/B official verification
success is owner-reported. The pasted C receipt confirms unchanged official
`eval.sh`, status `PASS_OFFICIAL_RUNTIME`, exit0, size fraction0.366574 and
1/2 sample accuracy. That tiny sample is integration evidence only.

Decompression is local-only; downloading code/models and installing dependencies
requires network access or pre-provisioned files/caches. No air-gapped execution
test is claimed. All three have prospective Track2 kernel justifications;
the tested BF16 path is not a measured compressed-VRAM/speedup implementation.

**Do not mutate published CS6013/HF releases.** This repository refresh does
not republish them. Do not upload the AI-generated internal LaTeX reference as
the assessed course report.

## Next research boundary

R45's full embedding swap failed its causal screen; do not expand that branch
unchanged. C reference CE overfits after step256. A tie-break excluded strong
B/C treatments from confirmation, so R46 confirms every eligible challenger.
R45 witness-JSD did not verify actual teacher repairs. R46 generates and checks
continuations of real failed attempts; wrong-prefix tokens receive no CE loss.
Canonical/continuation arms use the same accepted questions and preservation
anchors. Fewer than64 accepted training questions rejects a pair explicitly.
R46 is now measured: continuation CE did not beat matched canonical CE;
C pairs were skipped for insufficient yield. R47 changed the learning signal
to sampled outcome gradients but still lost broadly. R48 changes representation
and source rather than repeating this residual-learning recipe unchanged.
Consult the
[current plan](../planning/PLAN.md), research trees and
`python scripts/experiment_lookup.py "premise"` before designing a treatment.
Keep matched policies and physical-size accounting; closed recipes need an
explicit changed premise. R43's new code/center updates did not beat retained
models, so better calibration loss alone is not a promotion criterion.

## Workspace

- Existing Pandu `eai` stack stays unchanged. Official verification uses its
  separate scratch environment, not a research-stack upgrade.
- Keep published models, distinct shortlist, parents/source, data and evidence.
  R48 needs R44 A offline-JSD p2/C uniform6, R43 B tile, short2500 source,
  frozen data/r45, data/r47/fresh.jsonl and source-revisions.json, and traces.
  Keep other distinct shortlisted models and all reviewed evidence as well.
  Do not apply older losing-model cleanup against these dependencies.
- `228_cleanup_postmidterm.py` previews exact-package deduplication;
  `--drop-rejected` also lists discarded losing models and old training caches.
  Only `--apply` deletes. Read the receipt: this deliberately ends exact resume
  of rejected old experiments. It never targets R44 outputs or published paths.
- `python scripts/99_workspace_audit.py` previews safe cache/log housekeeping;
  `--apply` performs it. This housekeeping is separate from checkpoint retention.
- [Script guide](../../scripts/README.md), [library map](../../src/eaimath/README.md),
  [audit and server commands](../operations/REPOSITORY-AUDIT-2026-10-13.md).

The previous long handoff is preserved as
[dated history](../history/HANDOFF-THROUGH-MIDSEM.md), not discarded.
