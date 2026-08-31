# Week 3 plan — close the known space, then cross the frontier

Status: **HISTORICAL CAMPAIGN — ROUND 33 COMPLETE; WEEK 3 SUBMISSION SKIPPED**

The user skipped Week 3 because no new robust model was available. Current work
is Round 34 for Week 4; see [`PLAN.md`](PLAN.md) and the
[Week-4 frontier survey](../research/WEEK4-FRONTIER-SURVEY-2026-08-31.md).
The chronology below preserves what the Week-3 campaign tested, not a claim
that every canonical method or large-data learning recipe is exhausted.

Round 33 closes the measurement question: single-process non-eager vLLM
replays all 100 greedy responses exactly, while default same-seed runs flip 18
answers. R13 remains best at 493/560, ahead of frozen R31's 484 and the selected
new candidate's 485. Its preference-learning negative is not valid at method
level: 33 unique negative pairs were reduced to one training pair by the
validation split, and 8k prefix cropping missed true failure tails. Checkpoint
15 records that limitation. Corrected larger-population learning stays open.

Round 34 first changes the physical budget premise. It uses the explicit
9,319,828,096-byte official BF16 weight-file denominator and a 1,863,965,619-byte
B ceiling, leaving all historical ceilings unchanged. Eight precision arms
test full-attention/embedding controls and nested module-moment W3/W4 MLP
allocation. Four gate survivors receive n=560; the top candidate and R13
receive 65k. No new learning/data lane is mixed into that comparison.

Implementation update: **ROUND 28 COMPLETE / CHECKPOINT 10 FROZEN.** The
92-stage runner built eight charged R13-grid challengers and completed repeated
n=100/n=560 selection. All global arms select step zero, and repeated n=560
means are R13 `.8714`, global Fourier `.8598`, and confidence-Fourier `.8688`.
The QAD branch is closed at this parameterization. ASTC, coupled structured
pruning, SLiM and tile entropy pass only proxy screens and now require exact
physical artifacts. See `experiments/rounds/r28_global_frontier/ROUND.md`.

Round 29 implemented that requirement as eight real artifacts rather than more
representative screens. It completed 78/78 stages in 12h58m. Selective
ASTC-20 is nearly neutral but trails matched R13 966/1120 to 968/1120 and has
worse termination. SLiM and PATCH rank-8/rank-32 ports fail n=30 coherence.
The 7296-wide coupled subnet remains coherent but scores 918/1120; the
6912-wide endpoint is worse at n=100. Exact C++ tile-rANS round-trips but costs
1,025,138 bytes more than zlib. No frontier moves. The only remaining depth
right is the step Round 28 originally specified but Round 29 did not execute:
behavioral distillation/recovery of the coherent structured subnet before W4.
See `experiments/rounds/r29_physical_frontier/ROUND.md` and
`docs/checkpoints/CHECKPOINT-11.md`.

Round 30 completes the earned recovery test. Exact-code KL, mixed and geometry
arms remain at step zero. Continuous JSD crosses the grid threshold and
improves held-out teacher loss 37.3%, but repeated generation is `.8268`, below
unrecovered width7296 `.8366` and R13 `.8616`; progressive KL is `.8107`.
The result closes this bounded prune→distill→W4 transfer and proves that the
current offline proxy cannot select a recovered reasoner. See
`experiments/rounds/r30_structured_recovery/ROUND.md` and
`docs/checkpoints/CHECKPOINT-12.md`.

## Round 31 result

The changed-signal reset produced one real positive. Identity-teacher
on-policy GKD scored 984/1120 (`.8786`) over two matched n=560 replicates,
versus R13's 960/1120 (`.8571`), and improved both replicates independently.
The difficulty-adaptive arm's `.967` n=30 result collapsed to `.8482` at full
scale, while concise reverse-KL, JSD, response-hidden alignment, and policy
refresh failed the funnel. The 65k diagnostic slightly reversed the identity
ordering (23/60 versus R13 25/60), so this is checkpoint evidence rather than a
new robust submission choice. Round 31 earns one narrow continuation:
independent identity-GKD replication using new student rollouts and a new
training seed. Exact evidence is in `docs/checkpoints/CHECKPOINT-13.md`.

## Round 32 built plan

Round 32 spends that single depth right while preserving causal breadth. One
arm exactly repeats the Round-31 identity recipe under a new population and
seed and cannot be screened out before repeated n=560. Six changed-premise
arms test all 685 traces, IW-style prefix reliability, the competing
late-position hypothesis, FiRe-style filtering and entropy weights,
verifier-correct teacher rescue, and a true second identity-policy iteration.
All results are physically charged R13-plus-rank8 packages.

Both R13 and the frozen Round-31 identity adapter are regenerated at every
promoted tier. The funnel is n=30, repeated n=100, repeated n=560, then matched
65k diagnostics. Offline loss may choose a checkpoint within an arm but cannot
rank arms. The 91-stage runner uses all supplied GPUs and is resumable. See
`../../experiments/rounds/r32_reliability_opd/ROUND.md` and
`../research/OPD-RELIABILITY-SURVEY-2026-08-27.md`.

## Round 32 result

Replication and frozen Round-31 identity both score 972/1120, versus R13 at
966/1120. The replication/R13 contrast is 59/53 paired flips (`p=.6368`), and
replication/frozen-R31 is exactly 53/53. Scaling to 685 records scores 970;
IW, late-prefix, FiRe, coarse rescue and refresh do not improve the frontier.

The round exposes a more consequential premise error: “on-policy” rollouts use
temperature 1, no repetition penalty and 8k, while deployed evaluation uses
greedy+rp1.20 at 32k/65k. Training then truncates those rollouts to 3,072
response tokens. Raw inspection confirms near-perfect repetition loops and a
separate class of finished invalid reasoning. Parsing is negligible. It also
finds 54–62 correctness flips per 560 examples between nominally greedy
invocations. The next work is therefore a determinism audit followed by
deployment-matched sparse loop/divergence/answer windows or full-outcome
preference credit—not another adapter or prefix-weight sweep.

Round 27 completed 34/34 stages in 18h 02m. Frozen n=560 scores are BF16
`.943`, R13 B `.880`, R18 B `.852`, and R18 C `.916`. C replay is exact. B
replay changes all 100 gate responses and moves `.860→.890`, so the historical
R18 adapter gain is not a robust frontier and small B deltas cannot yet select
a new method. The next campaign must pair genuinely new global training with a
small causal measurement lane that isolates the B vocabulary-mask/runtime
variance. The 65k hard arm remains mandatory because it raises B `.350→.450`
and C `.583→.650`.

Round 24 completed as one resumable suite. The upstream
source audit pins exact commits without installing foreign packages into the
verified `eai` environment. Its shared Qwen3.5 field cache feeds all seven
screens, the promotion file is frozen before generation, and at most one
candidate per band can enter the expensive funnel.

The first-pass family implementations are deliberately labelled
`project-native mathematical port`, not upstream reproductions. Their byte
figures are projections used only for promotion. Expanded BF16 candidates are
generation diagnostics and explicitly remain submission-ineligible until a
real compact writer reproduces the evaluated values. The R18 B/C artifacts are
the same-invocation physical controls. This distinction is enforced in the
reports and collector. NanoQuant A and trellis B passed the proxy selection,
then scored 0/12 and 0/30. No family moved a frontier.

Week 2 established valid 20% and 40% submissions. Week 3 is not another local
search around their ranks, seeds, or allocation thresholds. Its first purpose
is to close the strongest untested *premises* already present in the experiment
and cross-domain trees. Once those gates are resolved, compute moves to a new
globally trained discrete representation.

## Definition of “exhausted”

An idea family is exhausted for this project when:

1. its public implementation or mathematical primitive has been ported to one
   Qwen3.5 MLP, one full-attention projection, and one complete GDN block;
2. its physical bytes include codes, scales, tables, transforms, selectors,
   residuals, and outer-codec headers;
3. it fails its predeclared block-output, 16k-token recurrence, or byte gate;
   or, after passing those gates, fails the standard n=12→30→100→560
   generation funnel;
4. one control and one best serious configuration have been tested. A failed
   premise does not receive an open-ended alpha/rank/seed sweep.

This closes mechanisms, not paper names. Several implementations of the same
local reconstruction objective do not count as independent breadth.

## Campaign structure

### Stage 0 — one shared diagnostic harness

Build a representative-shape harness before any whole-model conversion. It
captures dense teacher inputs, outputs, output gradients, and long GDN state
trajectories once, then gives every family identical measurements:

- ordinary and activation-weighted reconstruction error;
- teacher-logit JSD and block-output cosine;
- GDN state drift at 2k, 8k, and 16k tokens;
- exact physical bytes and restore determinism;
- encode/decode time as a diagnostic, not a leaderboard claim.

This is the main speedup. Most ideas should die in minutes or hours instead of
creating a 9 GB restore and a long generation run.

### Stage 1 — close five known high-value families

| priority | family | bucket | changed premise | promotion gate |
|---:|---|---|---|---|
| 1 | TWLA asymmetric ternary manifold PTQ | A | ternary failure may be a bad coordinate system, not an impossible rate | exact ≤840 MB projection, nonzero n=12, stable GDN trajectory |
| 2 | NanoQuant ADMM binary factorization | A | learned binary factors may preserve global structure that scalar binary codes destroy | Qwen3.5/GDN portability, charged ≤840 MB, nonzero n=12 |
| 3 | Kronecker two-sided curvature | B/C | R17 used diagonal sensitivity; rotate/allocate with both input and output curvature | ≥15% matched-byte block/JSD improvement and ≥30% lower GDN drift |
| 4 | fractional trellis / E8 lattice codes | A/B | vector geometry and fractional rates may beat independent scalar groups | deterministic physical decoder and ≥15% matched-byte error improvement on MLP and GDN |
| 5 | ExTernD expanded-rank ternary factorization | C | an alternate factorized representation may preserve function better than mixed scalar bits | physically ≤3.36 GB and block/JSD win before n=30 |

Each family gets a portability audit, one representative control, and one best
candidate. Failed imports or silently skipped GDN tensors are failures, not
partial successes. The verified `eai` environment remains unchanged; foreign
implementations live in `.work/r24/` and export neutral artifacts.

### Stage 2 — finish the recurrent and codec premises

Only families surviving Stage 1 enter combinations. In parallel, run two
bounded tests that use infrastructure already researched:

- **recurrence-aware grouped ternary KD:** train a whole GDN group against
  teacher trajectories and explicitly monitor zero-ratio collapse;
- **permutation-aligned inter-layer predictive coding:** align MLP neurons
  before coding keyframes plus residuals, changing the failed mean-sharing
  premise while charging the permutation and residual stream.

The learned hyperprior, tokenizer graph, scale DPCM, and generic entropy codecs
remain supporting storage mechanisms. They are applied only after a quality
representation wins; storage savings alone never promote a model.

### Stage 3 — whole-model funnel and submissions

At most three new representations advance: the best A precursor, the best B
challenger, and the best C challenger. Incumbent R18 B/C artifacts run as
same-invocation controls. Generation uses the frozen evaluation settings and
records per-problem paired flips, termination, parse, token length, and
accuracy-when-finished.

Promotion requires:

- A: nonzero n=12 and exact ≤840 MB before any larger tier;
- B: exact ≤1.68 GB and checkpoint improvement over the matched R18 reference;
- C: exact ≤3.36 GB, checkpoint improvement, and no holdout robustness collapse;
- all: deterministic restore and complete physical accounting.

## The transition into unknown territory

The five Stage-1 families and two Stage-2 structural premises get one campaign,
not an indefinite series. If none advances, the literature-transfer phase is
declared closed and the next round becomes a genuinely new method:

**trajectory-constrained rate–distortion training.** Jointly optimize the
realized discrete codes, per-block bit allocation, and Qwen3.5 recurrent state
trajectory against a teacher sequence objective under an exact byte
Lagrangian. This combines three signals that have only been tested separately:

1. R18 showed that teacher-distribution matching can improve a physical model;
2. R21–R22 showed that optimizing local weight error does not select good
   discrete codes;
3. GDN recurrence makes single-layer reconstruction an incomplete objective.

Unlike post-hoc LoRA projection, the submitted codes themselves receive the
gradient. Unlike a fixed global allocator, the byte price is part of training.
Unlike local GSQ, the objective includes sequence logits and recurrent-state
drift. That is the project’s planned step beyond existing recipes.

## Order and time budget

1. **Day 1:** diagnostic harness and exact-byte adapters.
2. **Days 1–2:** parallel representative-block audits for all five families.
3. **Day 3:** recurrent/predictive structural gates and selection freeze.
4. **Days 3–4:** at most three whole-model funnels with incumbents.
5. **Day 5:** checkpoint the closures; either deepen a real winner or begin
   trajectory-constrained rate–distortion training.

## Round 25 implementation

Round 25 is expanded into the final boundary round. Before the Bucket-B depth
experiment, one shared real-Qwen cache drives 14 frozen gates covering every
distinct remaining experiment/out-of-box leaf: learned hyperpriors and scale
DPCM; butterfly/KLT transforms and balanced GDN pruning; succinct residuals
and OPQ; TT embeddings, depth Haar and MPO rank; LittleBit geometry; SwiGLU
factorization and a cross-component tile dictionary; and learned two-bit
annealing. Exact duplicates, conditional-only loop calibration and
evaluator-dependent marker tricks are documented as closed rather than padded
with misleading experiments. Every passing gate must be promoted to its next
required physical, recurrence or generation test before Round 25 closes.

Round 25 then implements the first exact version of the transition for Bucket B.
It begins with the retained physical `m3l4a8e8` artifact and registers a
bounded low-rank proposal over each selected GPTQ code matrix. Every forward
uses rounded and clamped integer codes through a straight-through estimator.
At held-out selection, those realized integers replace the original packed
stream; the proposal field and optimizer are discarded.

Four arms isolate the main causal questions: all-body versus attention/GDN
scope, uniform versus completion-tail trajectory weighting, and one-step
versus two-step code mobility. Each artifact is byte-validated before restore,
must pass n=30 coherence, and then receives an n=100 matched gate. The gate
winner is frozen before n=560 and compared with R18 in the same invocation.

The plan intentionally separates breadth from depth: every round introduces a
new premise, while only evidence-backed survivors receive expensive refinement.
After the 14 gates and the two Round-26 promotions are resolved, the bounded
proxy trees are exhausted under the definition above. The subsequent repo
audit inserts the Round-27 measurement reset before any new method.

## Round 25 result

The suite completed 45/45 stages in 18h 08m. Twelve bounded premises fail.
Butterfly and succinct sparse residuals pass their relative activation-MSE
gates by 39.43% and 61.18%, but absolute NMSE remains `.2112/.1177`; these are
promotion rights, not viable models.

Direct code QAT is physically successful and scientifically negative. The
GDN rank8/tail arm changes 1.15M submitted codes, has the best held-out JSD,
and wins n=100 at `.910`. At n=560 it falls to `.861` versus `.889` for R18.
Its finished-answer accuracy is slightly higher, while parse falls, truncation
rises and generations grow by 1,123 tokens. The low-rank STE proposal learned
a locally plausible but long-horizon-unstable GDN map.

The next bounded work is therefore fixed: build one exact charged butterfly
artifact and one exact charged binary-plus-sparse-residual artifact, apply the
existing n=12/30 early-stop funnel, and close either branch immediately if
coherence fails. No new rank/seed/radius sweep is allowed. Once these two leaves
resolve, the next round is the first genuinely new-method round.

## Round 26 implementation

Round 26 realizes that bounded work as one 41-stage resumable campaign. A
matched scalar control isolates the effect of the two promotions. Butterfly
gets uniform-loss and activation-weighted variants at identical scalar widths;
sparse residuals get magnitude and activation-weighted selectors at identical
8/256 exception bytes. A hybrid is conditional on both families achieving
nonzero n=12 correctness, so an interaction cannot consume time after either
premise has already failed.

The new `eaimath-a-promotion-v1` artifact is physical rather than analytic. It
stores base codes, FP16 scales, all butterfly angles, group-local exception
positions, int8 residuals, selected embedding rows, and the token predictor.
Artifact plus sidecar must remain below 840,000,000 bytes and must restore to
finite BF16 tensors before generation. The funnel requires one correct answer
at n=12, `.10` at n=30, and `.30` at n=100 before the sole n=560 run. After
collection, only a nonzero winner is retained; all other large artifacts are
reproducible from their sidecars and fixed seeds.

## Round 26 result

The suite completed 41/41 stages in 3h 49m. All five unconditional artifacts
were valid and below 840 MB: scalar `.8074` GB, butterflies `.8129/.8129` GB,
and sparse `.8145/.8242` GB. The representative held-out bridge improved local
activation MSE by 42.85% for butterfly and 68.95% for the best sparse codec.

None of that fidelity transferred to generation. The scalar control, both
butterfly objectives, and both sparse selectors each score 0/12 with zero parse,
100% truncation and 32,768 mean tokens. The hybrid precondition therefore fails,
no candidate reaches n=30, and no winner is retained. Equal tensor bytes but
9.75 MB different compressed size between the two sparse selectors also proves
that selector-induced entropy is physically material without being semantic.

This resolves the final two open leaves of the bounded proxy campaign. The
repository audit then exposed unresolved denominator, mutable-data,
termination, and reproducibility assumptions. Round 27 therefore introduces no
candidate: it cleans and archives the workspace, freezes exact revisions and
JSONL snapshots, tests deterministic replay and EOS handling, and reestablishes
matched BF16/R13/R18 baselines. Global long-horizon training begins only after
that reset passes.

## Frozen Round 24 implementation decisions

- Pin and audit TWLA, NanoQuant, KronQ, and QuIP# source commits without
  installing them into `eai`; ExTernD remains a paper-only transfer.
- Fix one shared roster covering MLP, full attention, the GDN affine boundary,
  a same-shaped MLP pair, inputs, and output gradients.
- Screen TWLA, NanoQuant, KronQ, parity-lattice trellis, ExTernD,
  recurrence-aware ternary, and predictive residual coding exactly once.
- Require both the predeclared quality gate and projected band fit, then freeze
  at most one promoted family per A/B/C band.
- Use n=12/30 signal gates and n=100 gates before any n=560 evaluation; run
  R18 physical incumbents only for bands that produce a challenger.
- Use a 30-minute progress heartbeat and make every completed stage resumable.

## Round 28 result

Round 28 completed 92/92 stages in 7h57m. The physical and evaluation harness
is healthy, but the full-grid learning premise fails its own falsifier. Local
scale/STE/Fourier arms change `0/1,587/3/1` of 3.27B codes. Every sequence-global
arm selects step zero and leaves held-out JSD unchanged. The apparent n=100
Fourier lead is therefore execution variance around the R13 function.

Repeated n=560 makes the decision robust: R13 scores `.8821/.8607` (pooled
`.8714`), global Fourier `.8571/.8625` (`.8598`), and confidence-Fourier
`.8643/.8732` (`.8688`). R13 leads the nominal winner by three correct answers
over 1,120 rows and has healthier parse/truncation. No Round-28 artifact is
retained as a frontier.

Round 29 completed the breadth queue. ASTC-20 is nearly neutral but loses to
matched R13; SLiM/PATCH fail coherence; tile-rANS loses to zlib; and coupled
width removal stays functional while losing 4.46 points. The physical campaign
therefore validates the promotion discipline and rejects the proxy winners as
frontiers. Only the omitted distillation stage of the structured-pruning
premise remains open. Future breadth must continue to count physical models
and generations explicitly rather than present proxy screens or weighted stage
minutes as experiment breadth.

## Round 30 frozen plan — structured recovery rather than another sweep

Round 30 is the only continuation earned by Round 29: train the coherent
7,296-wide coupled SwiGLU subnet and preserve its exact physical structure.
Primary-source review changes four historical defaults at once: temperature
falls from 2 to 1, teacher support rises from top-64 to top-256, forward KL is
the main loss, and recovery is judged against both the unrecovered subnet and
R13 under repeated controls. RED-inspired late-layer geometry/eRank alignment,
a KL+hard-label arm, progressive 8,064→7,680→7,296 pruning, and a
continuous-then-W4-repack control separate representation, training trajectory,
and code-threshold hypotheses.

All five outputs are real compressed artifacts. A held-out proxy improvement,
nonzero physical code motion, and exact disk eligibility are required before
generation. The 63-stage runner uses all supplied GPUs for independent training
arms, remains resumable, reports every 30 minutes, and culminates in repeated
n=100/n=560 comparisons plus one 65k termination diagnostic. See
`../../experiments/rounds/r30_structured_recovery/ROUND.md`.

## Round 30 result

The suite completed 63/63 stages in 15h33m with no diagnostics. The teacher
cache covers 2,082,640 supervised positions and retains `.999753` mean mass at
top-256, ruling out gross teacher-support truncation. All artifacts fit with
88.4–89.0 MB margin.

The three one-shot exact-code variants select the initial state and change no
code. Progressive training changes 3.01% cumulatively but retains the final
stage's step zero and does not improve the held-out objective. Continuous JSD
changes 3.40%, selects step 233, and improves the proxy 37.31%, establishing
that the discrete threshold can be crossed. It nevertheless loses repeated
n=560 accuracy to both matched controls: R13 965/1120, width7296 937/1120,
continuous 926/1120, progressive 908/1120.

This changes the global plan. The project is not waiting for a better local
optimizer on the same teacher cache; it needs a behavioral objective whose
training distribution includes student-visited prefixes and whose validation
measures long-horizon GDN/termination drift. Offline teacher KL/JSD remains a
cheap rejection signal, never a promotion signal by itself.

## Round 31 built plan — on-policy self-distillation

Round 31 acts on that diagnosis while retaining the strongest R13 physical
representation. Six first-pass rank-8 arms share 384 temperature-one R13
rollouts and isolate identity-teacher GKD, concise reverse-KL at published and
rank-adapted learning rates, difficulty-adaptive concision, JSD, and
response-aligned hidden trajectories. A seventh arm regenerates responses from
the updated concise model, refreshes the concise teacher, and continues the
same adapter. This is a true policy iteration, not another epoch on a frozen
cache.

All packages charge the R13 artifact, keep map, adapter, and metadata against
the Bucket-B ceiling. Offline validation may select a checkpoint within an
arm, but only generation promotes between arms. The funnel uses fresh matched
R13 controls at n=30, repeated n=100 and repeated n=560, followed by matched
65k termination runs for R13 and the frozen winner. Full rationale and exact
contracts are in
`../../experiments/rounds/r31_onpolicy_frontier/ROUND.md`.
