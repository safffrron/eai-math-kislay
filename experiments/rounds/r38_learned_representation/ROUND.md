# Round 38 — learn the representation, then test reasoning

Status: **complete; nonzero physical-A feasibility, fresh neutral-T1 x_gdn gain,
and an underpowered B repair experiment that did not train**.

## Reviewed result — 10 September 2026

Pandu reached the final completion line at 16.6 displayed hours on GPUs 2/3.
All 63 stages are accounted for: **38 done, 25 explicitly skipped**, not 63
executed experiments. Twenty generation runs produced 5,308 responses and
approximately 86.64 million output tokens. The repair branches and failed A
promotions explain why this finished sooner than the original 3–6 day estimate.
This is not a missing-worker failure. The earlier tokenizer/STE crashes were
resolved; every reported trained group now has exact repack error zero.

[Reviewed numerical evidence](reviewed-evidence.json) preserves every printed
artifact, group curve, generation row, paired comparison and stage disposition.
Integer counts are uniquely reconstructed from the printed rates and sample
sizes; token means and loss curves retain their printed precision. Raw
generations, repair-attempt details and file manifests were not attached.
Follow-up: the supplied `failure-examples.json` now provides 20 run taxonomies
and 126 selected head/tail excerpts, inspected in the [failure review](FAILURE-REVIEW.md)
and [reviewed failure record](reviewed-failures.json). These are not full
trajectories or a random sample. Frozen verifier scores below are unchanged.
No new submission or narrative checkpoint is created.

### 1. A is no longer uniformly zero, but it is not submission-ready

| Physical model | Stored bytes | Signal /24 | Gate /100 | Fresh audit /300 |
|---|---:|---:|---:|---:|
| Cold final representation | 900,746,443 | 0 | not promoted | not promoted |
| Direct, local reconstruction only | 900,754,091 | 1 | not promoted | not promoted |
| Progressive, local only | 900,757,527 | 1 | not promoted | not promoted |
| **Direct + global codebook KL** | **900,750,531** | **2** | **13** | **29** |
| Progressive + global codebook KL | 900,753,903 | 0 | not promoted | not promoted |
| Progressive two-bit bridge, **not A** | 1,077,115,407 | 4 | 23 | ineligible for A audit |

The direct endpoint fits the adopted **931,982,809-byte** A ceiling with
31,232,278 bytes of artifact headroom. This uses the resolved HF-weight-file
denominator, not the historical 840 MB definition, and is not fresh official
size acceptance. The matched cold artifact has effectively the same size.
That is a useful within-round feasibility observation beyond the previous
all-zero extreme-compression screens, not proof that training alone explains
every cross-round difference. The old codec, size cap, policy and populations
also differed.

**29/300 = 9.67%** on an operationally fresh harder population is worth
retaining. Its descriptive Wilson 95% interval is approximately **6.8–13.5%**.
However, cold/local/progressive did not receive this audit, the direct model
has only one audit seed, and the signal screen has just 24 questions. A change
from 1/24 local to 2/24 global is not a demonstrated causal global-KL gain.
Similarly, 0/24 does not prove true accuracy zero (one-sided 95% binomial upper
bound is about 11.7%). Do not close all progressive QAT from that screen.

The two-bit bridge is **145,132,598 bytes over A**. Its 23/100 shows partial
competence before final ternary conversion, but cannot be presented as a
10%-size result. It is already much weaker than a healthy model; this path
does not begin from a reliably competent two-bit teacher. The four-bit bridge
was stored at 2,094,237,711 bytes but not generation-tested. Stored bridges
are snapshots of the same runs, not extra independently trained experiments.

### 2. What A actually learned, and where the objective still falls short

Each learned arm uses 512 answer-verified problems / 783,376 retained sequence
token positions, **12,288 local updates** (three sweeps × eight native groups
× 512 updates), then 256 whole-model codebook-KL steps. These are not
12,288 unique problems or additional unique training tokens. Of 64 available
validation problems, the local reconstruction uses the first 32. Each group
contains three GDN layers followed by full attention; its loss averages
teacher boundary NMSE with double weight on the last boundary.

All 24 direct-group validation comparisons improve. Mean post-fit validation
NMSE across the eight groups is **.1631 → .1412 → .1332** across sweeps.
Group 1 improves .56161 → .06328 on the first sweep and ends at .04783;
group 8 ends at .18260. Late-group residual error remains much larger, and
late-group training/validation gaps are visible (.13165 versus .18260 for
direct group 8). These group measurements use different boundaries and
stage-specific captured upstream states; they are diagnostics, not a single
matched whole-network error curve or proof of recurrent instability.

Progressive final-stage validation is worse than direct for **every group**:
mean .1524 versus .1332, approximately 14.4% higher. Precision reduction erases
part of the previous fit: group-1 validation moves from .01302 at the end of
four-bit training to .63214 before two-bit fitting, and .04608 after two-bit
to .37896 before ternary fitting. Code inspection explains an important
limitation: when level count changes, centers are reinitialized from the
latent weights rather than transported through a function-preserving codebook
merge. Direct gets three sweeps at the deployed precision; progressive gets
only one. Total update count is matched, **final-rate adaptation time is not**.
This is a result about this schedule, not evidence against every homotopy.

Global training reduces direct KL **.21055 → .13601 (35.4%)** and progressive
KL **.32622 → .17975 (44.9%)**. The latter has the larger relative decrease but
worse final absolute KL and zero signal correctness. Both are training-window
statistics, not held-out KL; no global validation or best-step selection ran.
The global pass updates 23,756,800 centroids with fixed assignments and uses
only the first 256 training records, at at most 64 selected positions each
(16,384 positions total). It is not full-weight end-to-end QAT or rollout RL.

Most importantly, every A trace is **prefix-cropped at 1,536 tokens**. Verifying
a complete source solution before cropping does not guarantee its final answer
or termination survives the crop. Global positions come from the latter half
of that short crop, not the tail of a 32k reasoning trajectory. The direct audit
averages **30,448 output tokens**: a roughly twentyfold horizon mismatch.
This is a concrete restriction in the implemented learning signal, not an
exhausted reasoning benchmark or evidence that all A capacity is impossible.

### 3. Failure interpretation: strong symptoms, incomplete root causes

Direct A truncates **85/100 gate** and **252/300 audit** responses. Only 100/300
audit responses contain a parsed prediction; 29 are correct. Those sets
overlap: parsed/correct answers can occur in unfinished responses. Therefore
**29/48 is not a valid finished-only accuracy calculation**. The follow-up
taxonomy resolves the overlap: **247 wrong truncated, five correct truncated,
24 correct finished out of 48 finished**. Thus **91.1% of the 271 scorer errors**
are associated with truncation, and finished-only verifier accuracy is **50%**.
That makes long-horizon behavior a high-priority hypothesis, but does not prove
that extending the 32k cap would make those answers correct.

Cold A's zero truncation is **not healthy termination**: all 24 predictions
are unparsed and wrong despite shorter outputs. Local and global QAT change
this phenotype toward long-running partial competence. For progressive,
global KL raises signal truncation from 17/24 to 22/24 while correctness drops
1→0. This is a cautionary small-sample observation, not a significant harm
estimate. The supplied excerpts now establish concrete constraint/algebra
failures: A changes `2a_i+1` into `a_i+1`, and chooses real values for required
integer variables. B computes a polygon with two vertices swapped: the
requested order gives 588, while its altered order gives its answer 36.
Longer generation alone does not address these errors.

The [follow-up](FAILURE-REVIEW.md) also identifies multipart extraction loss,
equivalent-answer false negatives, a valid alternative construction, malformed
question text, and literal backspace-before-`oxed` parse failures. These require
a uniform, versioned verifier/data audit, not favorable manual score changes.
Their prevalence and effect on the model ranking are unknown from selected
wrong-answer excerpts. The same answer checker filters training/repair data,
so audit labels before treating every rejected repair as mathematical failure.

### 4. B: the new audit confirms a real policy-conditional control gain

| Same-run comparison | R34 correct | x_gdn correct | x_gdn net |
|---|---:|---:|---:|
| Existing main560, neutral T1 | 486/560 | **504/560** | +18 |
| Existing main560, Qwen T1 knobs | **517/560** | 511/560 | −6 |
| New Omni dev100, neutral T1 | 27/100 | 28/100 | +1 |
| New Omni audit300, seed3810 | 120/300 | **138/300** | +18 |
| Same audit300, seed3820 | 117/300 | **135/300** | +18 |

Fresh-audit mean accuracy rises **39.5% → 45.5%, +6 percentage points**.
At seed3810, x_gdn-only/R34-only flips are 31/13; at seed3820 they are 34/16.
Descriptive two-sided exact McNemar p-values are **.00956 / .01535**,
unadjusted for multiple comparisons. Neutral main is 27/9, p=.00393; Qwen
main favors R34 17/11, p=.34493. Non-significance does not establish equivalence.
The two audit seeds use the same 300 questions, not 600 independent problems;
question-clustered uncertainty requires response-level IDs across both seeds.

Both control audits were unconditional, rather than selected after seeing
their fresh outcomes. Together with R37's exposed RIMO/contest gains, this
is stronger evidence for x_gdn than another reused-main win. It remains the
**existing R36 GDN-only AutoRound/R34 crossover**, not a model trained by R38
or a newly invented quantizer. Prior evidence reports 1,802,225,536 artifact
bytes versus R34's 1,776,135,539; R38's pasted collector does not reprint those
base hashes/manifests. Do not claim equal-byte superiority or compare 45.5%
directly with 54.9% on R37's different RIMO population.

Audit truncation falls **265/600 → 156/600 response-seed rows** (44.2% → 26.0%,
41.1% relative reduction). Mean output length falls 23,651.5 → 20,935 tokens,
about 11.5%; parsed predictions rise 386→473. Extra completed/parsed responses
outnumber the 36 added correct rows. The pattern is consistent with better
termination, not proof that every avoided truncation was rescued correctly.
Qwen main is the counterexample: x_gdn truncates fewer answers (21 vs31) yet
gets six fewer correct. Keep R34 as the secondary-policy reference and x_gdn
as the primary **neutral-T1** B reference. TA temperature/thinking/32k are
confirmed; its remaining sampling knobs are still unknown. Fresh Qwen-policy
audit and a fresh Week-2 comparison were not run.

### 5. Why B repair did not train — another data-yield limitation

x_gdn solves 822/1,024 training rollouts, but only 820 both correct and finished.
Thus the 204 repair cases comprise **159 finished-wrong, 43 wrong-truncated and
two correct-but-truncated** responses. Unlike R37's nine failures, this is a
substantial negative population, and it is mostly finished-wrong, not loops.

Only **36/204 = 17.6%** become usable matched pairs; 36/1,024 = 3.52% of the
original source pool. A pair requires the same BF16 teacher to finish correctly
both from scratch and from a student prefix, plus sufficient usable labels.
There is at most one attempt at each cut 0/128/512, no retry budget, and the
teacher is restricted to x_gdn's retained vocabulary. At least 128 pairs were
required. The frozen runner correctly withheld both adapter trainings and
their evaluations; `winner:null` means **no trained B candidate**, not a failed
accuracy comparison between repair and full-solution learning.

The 18 anchors are selected as half the matched repairs, **not all available
correct examples**; 820 finished-correct source responses existed. At this
yield, the assembler splits 16 repair problems into validation, leaving only
20 for training (plus 14 train/four validation anchors). The printed 18,432
matched labels are 36×512, before splitting, not an optimizer budget actually
used. This prevents another misleading tiny-population loss ablation.

Reaching 128 pairs at the observed per-source yield would require roughly
**3,641 total source problems**, merely a planning extrapolation, not a promise.
Before scaling blindly, inspect the raw funnel: full-solution success, each
prefix-cut success, intersection, finishing and minimum-label exclusions.
The aggregate cannot tell whether the teacher lacks the mathematics, prefixes
are hard to recover, truncation dominates teacher failures, or matching itself
removes otherwise useful repairs. Also, cuts 128/512 need not reach the actual
mistake in a 13,733-token average rollout. The current experiment does not
test late failure-state repair even when the original response fails late.

### 6. Decisions and earned next work (not a new suite)

1. **Retain direct A and the two-bit bridge as research artifacts.** Do not
   label 9.67% a competitive submission or conclude global KL caused the gain
   from a 1→2 signal change. A follow-up should compare local/global endpoints
   on the same modest question set and inspect actual successful/failed math.
2. **Prioritize an A horizon/objective change over another cold-codec sweep.**
   The substantive next hypothesis is learning on student-visited long-prefix
   states with verified completion targets, while keeping actual deployed
   centroids/assignments trainable. Compare to the same short-prefix baseline
   under a declared token budget. Merely adding more local-NMSE sweeps is not
   justified by this evidence.
3. **If progressive compression returns, change its transition mechanism.**
   Warm-start a rate reduction by merging/transporting trained codebooks and
   test equal final-rate adaptation. Use measured physical headroom for targeted
   residual/protected-state capacity only if late-state diagnostics justify it;
   this is an untested proposal, not a claim of novelty or guaranteed benefit.
4. **Audit verifier/data quality, then repair B acquisition before new losses.**
   Check multipart/equivalent answers and malformed prompts uniformly across
   models, with negative controls and a separate scorer version. Keep frozen
   results intact. Then produce enough distinct verified pairs via a larger eligible pool or
   controlled teacher retries; report yield by cut and failure type. Do not
   lower the frozen R38 threshold or relabel an untrained arm as rejected.
5. **Use x_gdn as the neutral-T1 B baseline, preserve R34 for policy trade-offs.**
   There is ample headroom on fresh hard math (45–46%), so the broad task is not
   saturated. C was not tested. Frozen weekly submissions remain unchanged.

The supplied failure excerpts are now reviewed; no GPU rerun was needed.
Full trajectories and teacher-attempt rejection details remain necessary to
quantify grading effects and acquisition yield. Maintain the
[candidate shortlist](../../../docs/planning/CANDIDATE-SHORTLIST.md) after every
round: reserve references, optional trial alternatives and submitted models
must stay distinguishable, with no automatic submission.

## Original construction and runtime history

Research and prior-art review: [full note](../../../docs/research/ROUND38-LEARNED-REPRESENTATION.md).

Runtime update: Pandu completed setup, data freeze, shared extraction and both
B restores (5/63), then stopped before A construction/training because
`list(BatchEncoding)` inserted string keys into the token-ID sequence. The
fix reuses the existing exact-ID normalizer and adds a real, offline tokenizer
case to mandatory setup smoke. At that interruption no model results existed; the frozen data,
restores, experimental settings and completed stages remain valid. Resume
with the same runner command after pulling the patch; no cleanup is required.

September 9 follow-up: `learn_direct` reached group-1 steps 128/256/384/512
with logged training NMSE 0.167351/0.092344/0.074127/0.067455, then stopped
on forward/export mismatch `4.656612873077393e-10`. This is training loss,
not held-out accuracy or a frontier gain. Arithmetic straight-through
expressions suffered floating-point cancellation. Custom autograd forwards
now return the actual BF16 codebook values directly while preserving the
intended master and scaled-centroid gradients; the exact-export guard remains
unchanged. Near-zero-centroid regression coverage is included in mandatory
setup smoke as well as unit tests.

The runner previously buffered a parallel worker's failure until its sibling
finished. It now immediately prints the exit status, log path and traceback,
repeats failed-worker names in heartbeats, and records successful parallel
stages even when another worker fails. Independent workers can finish, but
the failed batch cannot advance. The failing first group was not saved and
must repeat its 512 updates; already committed groups and preprocessing are
reused. Stop an old active runner before launching the patched one. No artifact
deletion, changed training budget, or relaxed export tolerance is required.

## Questions and arms

The primary question is whether A failed because the representation cannot
support Qwen math, or because previous experiments largely compressed first
and attempted small repairs afterward. The secondary question is whether B
benefits from verified continuations at genuinely failed student prefixes.

| Arm | What changes | What stays fixed |
|---|---|---|
| A cold | Untrained learned-centroid-format initialization | Final code format and source |
| A direct-local | Train final ternary MLP/GDN and 3-bit full attention immediately | Three sweeps, 512 updates per four-layer group per sweep |
| A progressive-local | 4-bit → 2-bit body → ternary body; full attention 4 → 3 → 3 bits | Same examples, ordering, update count and final format as direct |
| A direct | Direct-local plus 256 end-to-end codebook-KL updates | No adapter; physical codebooks are updated |
| A progressive | Progressive-local plus identical global tuning | Same global objective/budget as direct |
| A 2-bit bridge | Progressive stage-two artifact, measured before final precision | Explicitly **not** claimed to fit A |
| B full-solution | Learn verified BF16 solutions from the original question | x_gdn base, rank-8 MLP/GDN adapter, four epochs |
| B prefix-repair | Learn verified BF16 continuations after exact failed student tokens | Same teacher, questions, anchors and supervised-token count |
| R34 and x_gdn | Unchanged physical references | Paired prompts, seeds and generation settings |

This is ten evaluated candidates/controls at maximum, including six A
variants/stage controls, two B learning arms and two retained B references.
The two B learning arms are skipped if the matched failure population is too
small. A generation advances through a coherence funnel; this is not ten
unconditional 560-question runs. Extra direct/progressive intermediate
artifacts are saved as training diagnostics, not additional tuned candidates.

## A implementation and budget

The unit is four native Qwen decoder layers: three Gated DeltaNet layers and
the next full-attention layer. Every eligible weight in that group has a
trainable FP32 latent value; assignments can change, and per-group centroid
values train too. Nearest-centroid assignments use a straight-through
gradient. All eligible layers across the model enter the current precision
stage before group training starts. Inputs are captured from the compressed
student prefix; targets come from the unchanged BF16 source on the same IDs.

Loss matches all four residual-stream boundaries, with double weight at the
last boundary. This is not direct recurrent-state supervision or a new
stability theorem. Native no-cache forwarding supplies the actual masks and
rotary arguments. The current group alone owns full-weight optimizer state.

Final body entries have three independently learned BF16 values per group
of 512 weights. Five ternary symbols occupy one physical byte (1.6 bits per
weight before codebooks). Full-attention entries have eight values and dense
3-bit codes. Small dynamics (`A_log`, `dt_bias`, convolution, `in_proj_a/b`),
norms and biases remain BF16. Input/output embeddings use the retained
30,000-row 8-bit plus token-predictor representation, applied **during
training**, not only at export. Every text tensor, alias, predictor, retained
ID and centroid is in the artifact; restoration cannot borrow omitted text
weights from the BF16 source.

After local training, global tuning fixes assignments and updates codebooks
through the entire model. It uses teacher-forced full sequences, 64 selected
later positions per update, and KL over the retained vocabulary. It is not
free-running RL. Preserve local and global artifacts to diagnose whether
global tuning changes actual generation quality.

Each learned arm has 8 groups × 3 sweeps × 512 local optimizer updates =
**12,288 local updates**, plus 256 global updates. Up to 512 distinct
answer-verified DeepMath problems are truncated to 1,536 tokens; at least 256
must survive verification. Validation uses 32 of the separately frozen 64
problems. Unique-token counts are reported separately from repeated
group/sweep exposure; these are not billions of distinct tokens.

The resolved A ceiling is **931,982,809 bytes**, not the historical 840 MB
conservative ceiling. Final eligibility uses serialized bytes, not just tensor
estimates. Forward/export BF16 equality is tested for each locally learned
entry. The two-bit bridge is an out-of-band diagnostic. A size rejection is
recorded as an experimental outcome, not an excuse to stop all other arms.

## B data and learning

Freeze 1,024 new DeepMath problems before rollouts, with topic/difficulty
stratification. Sample x_gdn once at neutral T1/32k, keeping exact prompt and
response IDs. For each failed problem, the same BF16 source tries a full
solution and continuations after 128 or 512 student-generated tokens. Each
attempt gets its own 32,768-new-token cap. No gold answer or hint is placed
in the teacher prefix. Final-answer agreement and normal termination are
required. This is a bounded unprivileged prefix rescue, **not an implementation
of PAST or Canvas PSD**.

Only questions with both a verified full solution and a verified repair enter
the paired comparison. Require at least **128 distinct matched failures** and
32 correct anchors. Anchors are capped at half the failure count (about a
third of records), preventing a repeat of R37's nine-failure/247-anchor pool.
Split by question, not by window. Each pair supervises the same 128–512 kept
tokens from the initial decision segment; failed prefix tokens have no label.
The complete reached prefix is replayed without a recurrent cache split.

Both arms use the same rank-8 MLP/GDN module list, LR 1e-5, four epochs,
gradient checkpointing and FP32 adapter factors. The complete base + adapter
+ retained-ID bundle must fit **1,863,965,619 bytes** before evaluation.
No same-data hyperparameter sweep or post-hoc epoch selection is included.

## Data isolation and evaluation

Data repositories are pinned to commit hashes on the first preparation run.
Historical local question snapshots and traces are excluded using normalized
five-token shingles with a conservative 70% containment cutoff. Training
examples are also rejected against the new audit pool and each other. This
is lexical near-duplicate filtering, **not certified semantic or pretraining
decontamination**.

Omni-MATH-2 supplies 400 untagged, answer-parseable questions: 100 development
and 300 sealed audit. Known AIME/HMMT/MATH500 sources and historical local
matches are filtered. The Hub split is named `train`, but we use it only as
an evaluation source. The population is frozen before any model score.

All generation uses thinking mode, temperature 1 and **32k per response**.
Both transparent policies from R37 remain: neutral (top-p 1, top-k disabled,
no presence/repetition penalty) and Qwen (top-p .95, top-k 20, presence 1.5).
The latter is a sensitivity check; TA penalties are still undisclosed.

- A: 24-question signal, then existing gate if at least 2/24 correct; final
  A variants reaching 10% gate accuracy get a 300-question Omni audit. This
  permissive gate asks whether A has become useful at all, not whether it
  already beats B. The bridge never earns an A promotion.
- B references and trained arms: Omni development plus 560-question main
  under both policies. Nominate at most one learned B arm before audit: at
  least two more development answers than x_gdn, neutral main loss no worse
  than two answers, Qwen main loss no worse than three.
- R34, x_gdn and the nominated B arm: sealed Omni audit at seeds 3810 and
  3820. Seeds reuse the same 300 questions; do not report 600 independent
  questions. Log per-seed paired flips and inspect failures, not only means.

No runtime candidate is declared a new frontier automatically. A failure
taxonomy and question/answer/head/tail excerpts are included in the collector.
The actual mathematical cause still needs human/assistant review of solutions.

## Execution

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round38.sh
./scripts/run_round38.sh 2,3 data/traces.jsonl
```

The runner records **63 stages**, with nested 24-group progress for each
learned A arm. One A training arm runs per physical GPU. With one GPU they run sequentially;
three GPUs are accepted but the two-arm learning phase cannot use all three.
Generation shards across all supplied GPUs at 92% vLLM memory utilization.
Training allocates what its tensors need rather than reserving useless memory.
Progress prints at phase/group boundaries, every 128 local updates and every
30-minute runner heartbeat. Details remain in per-worker logs.

Planning estimate on two 48 GB Ada GPUs: **roughly 3–6 days**, highly uncertain
until real stage throughput is measured. A has 24,576 local optimizer updates
across both arms. B may need thousands of long generations before formal
evaluation. The estimate is not a measured runtime or a guaranteed minimum.
Allow approximately **250 GB** of temporary free disk for master-weight stage
snapshots, restored models, data and evidence. Do not remove R38 learning
files while A is active. Retention can be reduced after reviewing results;
raw generations are always preserved.

If interrupted, rerun the same command with the **same GPU count** (physical
IDs can change). Completed A groups and completed repair problems are reused;
an interrupted B training arm restarts its bounded four epochs. Input hashes
are frozen. Runtime evidence is ignored by Git and will not collide with a
later reviewed archive on `git pull`.

```bash
python scripts/166_collect_round38.py
```

Paste `experiments/rounds/r38_learned_representation/runtime/final-evidence.txt`
and `failure-examples.json` afterward. No new checkpoint document or submission
is created by this runner.

## Local verification boundary

CPU tests exercise real tiny Qwen3.5 hybrid forward/backward, learned-codebook
serialization equality, latent-weight and centroid gradients, whole-model
checkpointed codebook gradients, and PEFT prefix-label training. Shell syntax
and Python compilation are checked. The actual 4B CUDA memory use, dataset
yield, long training stability and accuracy have **not** been tested locally.
