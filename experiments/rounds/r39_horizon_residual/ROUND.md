# Round 39 — longer-horizon learning and charged GDN residuals

Status: **complete; reviewed 12 September 2026**. Provisional matched A gain;
B full-solution contender is mixed and the prefix-repair contrast never trained.
[All supplied metrics, training histories and paired statistics](reviewed-evidence.json)
are recorded separately from server-generated files to prevent pull collisions.
No scorer change, submission, next-round build or narrative checkpoint.

**Response-level follow-up received:** [failure review](FAILURE-REVIEW.md) and
[exact metrics/paired IDs](reviewed-response-metrics.json). The question-clustered
95% bootstrap interval for A's mean gain is+3.50 to+9.33pp, conditional on the
two seeds; B remains inconclusive. Constraint loss and unsupported mathematical
reductions persist. [Round 40 is now built](../r40_assignment_data_frontier/ROUND.md)
under the subsequent user request; the original aggregate review below is preserved.

## Reviewed outcome

The runner completed all55 stages:48 done,6 deliberately skipped for the
untrained repair arm, and cleanup. Displayed elapsed time was30.8h, not the
planned2–4days. There are27 generation runs and6,600 response rows, approximately
115.6million output tokens using rounded printed means. These are not6,600
unique problems. Teacher retries occupied roughly8.2h, B training2.4h and the
generation evaluation sequence18.6h. Four A training jobs finished by1.6h.
The final cleanup removed reproducible R39 restores, not the packed candidates.
There is no failed worker in the supplied completion evidence.

### A: a meaningful but scoped frontier improvement

All rows use the unchanged neutral T1/thinking/32k evaluation contract.

| Endpoint | Gate100 correct | Exposed dev100 correct | New numeric audit seed3910 /3920 | Artifact bytes |
|---|---:|---:|---:|---:|
| R38 direct-global parent, replayed |12|9|50/300;47/300|900,750,531|
| Continued short KD |19|11|not run|900,750,779|
| Continued long KD |24|7|67/300;68/300|900,750,143|
| Long KD + answer CE |20|14|not run|900,752,687|
| Long KD + answer CE + rank16 GDN |19|13|not run|919,276,855|

Long KD was nominated by the declared gate-first rule. On the fresh audit,
it loses8 parent-correct answers at each seed and wins25/29: net **+17/+21**.
Unadjusted exact two-sided paired McNemar p-values are **.004551/.000753**.
The mean seed accuracy is22.50% versus16.17%, a6.33-percentage-point gain.
Both seeds reuse the same300 questions: this is not an independent600-question
sample or two independent dataset replications. Per-ID overlap is still needed
for question-clustered uncertainty. The gate gain is+12 (lost4,won16,p=.01182);
dev loses2, so do not claim a universal improvement on every math population.

The audit population is newly restricted to numeric answers. R38's broad Omni
29/300=9.67% is **not** the appropriate baseline for this22.5%. The same-run
parent's50/47 is. Adopt long KD as the **provisional numeric-audit A reference**,
not a competitive submission or a novel standalone compression algorithm.
It remains well below B and truncates about two-thirds of audit responses.

Audit truncations fall234/237 to198/196:78.5% to65.67% averaged across seeds.
Mean output length falls28,929.5 to26,903 tokens, about7%. Parsed responses
increase224 to237 across both seeds while correct responses increase97 to135.
The marginals therefore do not justify a pure formatting explanation; nor do
they identify whether particular wins were repaired reasoning or termination.
The mathematical failure excerpts have not yet been supplied for this round.

### What A's training curves do and do not establish

Each arm runs1,024 global updates on512 training and64 validation problems,
with up to256 selected completion positions per step. Long input caps are8,192;
438/512 training and53/64 validation solutions fit completely. These are repeated
passes over a modest source set, not large-scale full-weight QAT. Frozen code
assignments remain a major restriction: the main learnable representation is
the centroids, with additional GDN factors only in the residual arm.

Common validation KL+0.5CE starts at.458613 for every arm. Best scores are
.394341(short,step1024),.374580(long KD,1024),.362666(answer,512) and
.362684(residual,512). Long KD has the lowest selected KL(.169016), while
the CE arms improve CE more but not the nominated gate result. The CE arms'
second epoch improves training loss while worsening validation; best-step
export correctly keeps step512. More updates alone are not the next answer.

The residual costs18,481,152 extra tensor bytes, yet matches the answer arm's
proxy almost exactly and loses one gate and one dev answer. This tested recipe
does not earn a rank increase. **Do not call the residual inactive or zero**:
factor/merged-weight delta norms were not printed. Separately, answer CE's
14/100 dev versus long KD's7/100 is a useful trade-off, not a dominated model.

Long versus short KD changes gate by+5 but dev by−4; neither alternative got
the fresh audit. Parent versus long also changes update count, target-position
coverage and trace formatting from R38. Thus the entire continued recipe works
on the audit; **8k context alone is not causally established**. A matched
short-versus-long audit would be a depth experiment, not duplicate busywork.

### B: retain the contender, do not replace the reserve

| Endpoint | Neutral main560 | Qwen main560 | Numeric audit3910 /3920 | Exposed dev100 |
|---|---:|---:|---:|---:|
| x_gdn replay |502/560=89.64%|513/560=91.61%|175/300;175/300|27|
| R39 full-solution rank8 |497/560=88.75%|509/560=90.89%|181/300;183/300|35|
| R34 mlp4_v24k |not run|514/560=91.79%|not run|not run|

The new candidate gains6/8 audit answers, mean60.67% versus58.33%, but paired
p=.41769/.21533. Main loses5 (17lost/12won,p=.45826), Qwen loses4
(17lost/13won,p=.58466). Gate gains only1. This is mixed, statistically
inconclusive transfer, not a new B frontier. The +8 exposed-dev gain does not
override the full evidence. Keep x_gdn as neutral/hard-math reserve and R34
as secondary-policy reserve; add full-solution to the user's trial watchlist.

The complete charged representation is1,857,143,781 bytes, leaving6,821,838
under the adopted B ceiling. The FP32 rank8 adapter adds54,713,226 disk bytes
on x_gdn and has13,664,256 trainable parameters. Its existence is meaningful;
additional bytes have not yet demonstrated a robust accuracy return.

### The repair-data bottleneck is partly imposed by our design

The assembled reports combine1,830 old/new teacher attempts, including1,218
new continuations. There are374 verified finished successes, but260 are
rejected for the combined over16k/under128-label condition. Those are attempt
counts, not374 distinct solved failures. Requiring both a usable full solution
and a usable continued prefix leaves **20 distinct matched pairs from204
failures**. This is below the32-pair exploratory threshold, so repair training
and its downstream stages intentionally skip. It is not a negative accuracy
test of prefix repair. R38's36 pairs used a different, short-label eligibility
contract; the decrease to20 does not prove teacher quality regressed.

Full-solution training still inherits the matched-pair restriction even though
it does not require a repair for its own loss. After validation, there are only
**16 hard training problems plus512 correct anchors**:3.03% genuinely new hard
examples. Validation has4 hard examples plus64 anchors. Four epochs mean2,112
updates but not2,112 distinct failures. Validation CE improves merely
.452144 to.451656 at epoch1 (about.108%), then worsens to.470879 by epoch4.
This is an anchor-dominated, small-hard-set study; it cannot tell us whether
adequately populated failure learning works. Sixteen hard problems and a
mostly-anchor validation objective are concrete self-imposed restrictions.

Before another expensive blind retry campaign, separate full-only, repair-only
and matched populations, and separate overlength from too-few-label rejection.
Use all eligible distinct full solutions for a full-solution arm; retain a
matched subset for the causal full-versus-repair comparison. Longer verified
solutions need an explicit complete-target strategy, not silently fabricated
EOS or answer-only labels. These are research recommendations, not R40 changes.

### Scorer audit and evidence still required

The read-only audit of20 R38 runs proposes8 backspace-normalization recoveries
across5,308 response rows; repeated problems can occur in several runs. Other
flags such as multiple boxes or truth mismatches are not certified errors.
No headline score changed. This narrow check does not settle broader semantic
false negatives, malformed prompts or benchmark contamination.

Please supply `runtime/evidence.json` and `runtime/failure-examples.json` from
this round. The former includes exact metrics, failure taxonomy and per-ID
won/lost lists; the latter includes selected mathematical response excerpts.
They enable cross-seed overlap and actual reasoning inspection. Selected
examples are not a random error sample; truncated head/tail excerpts may still
require a few complete trajectories. **No rerun is needed to obtain these.**

Next decision priorities: inspect failure causes first; confirm the A gain and
its horizon-versus-continued-learning mechanism; remove B acquisition/selection
bottlenecks before another adapter-loss or rank sweep. Preserve answer-CE and
B full-solution as useful trade-off candidates. No C sweep is motivated here.

## Original construction record — preserved, not current run status

The following was written before execution. Follows the R38 [response review](../r38_learned_representation/FAILURE-REVIEW.md).
No new result, algorithmic novelty claim, submission or narrative checkpoint.
55 stages; four learned A candidates, up to two learned B candidates, and
retained controls. Stages are not independent experiments or equal-duration
units. The intended two-48GB-GPU budget is approximately **2–4 days**, a planning
range rather than measured runtime; fallback kernels and repair lengths can
extend it. The suite does not download a different base model or upgrade eai.

## Changed premise and the comparisons we can actually interpret

R38 achieved nonzero A and stronger neutral-policy evidence for x_gdn, but its
A global pass saw only256 short teacher-forced crops and its B repair study
never trained. The inspected failures expose changed recurrences, integer
constraint loss and swapped geometric objects, alongside scorer/data defects.
These do not support simply adding more output tokens or another cold codec.

R39 reuses the competent portion of the learned representation, not the failed
cold start. It tests whether a longer global learning horizon and explicit
completion supervision help; a fourth arm adds state-projection capacity inside
the existing A headroom. This is a controlled continuation of the learned A
representation, not a claim that global QAT or low-rank corrections are new.
The [prior-art context](../../../docs/research/ROUND38-LEARNED-REPRESENTATION.md)
already covers global quantizer training and failure-prefix distillation.
An eventual positive result would need replication and mechanism analysis
before claiming an original algorithm.

Local verification:28 focused tests pass, Markdown links and shell syntax
check cleanly. A tiny native Qwen3.5 model passes merged-residual export,
centroid/residual gradients, checkpointed KL+CE and PEFT backward using
Transformers5.14.1/PEFT0.18.0 in an isolated temporary runtime. Local Torch is
2.8 on CPU; Pandu remains Torch2.10. No full4B CUDA memory/throughput test or
generation-quality result is claimed before the server run.

## A / 10%: four matched warm-start arms

All start from **R38 direct global**,900,750,531 reported bytes. The adopted A
ceiling remains931,982,809 bytes. R38 source training512/validation64 and source
BF16 teacher are reused; no inspected evaluation question becomes training data.
All arms use the same eligible problems/order and1024 global optimizer steps,
lr1e-5, up to256 selected completion positions per step, whole-model centroids
and frozen assignments. This is still much less than large-scale full QAT.

| Arm | Training context | Loss | Additional representation |
|---|---:|---|---|
| short_kd |1,536|Teacher KL|None; continued-training control|
| long_kd |8,192|Teacher KL|None; isolate longer context|
| long_answer |8,192|KL +0.5 CE on complete verified traces|None; answer/termination signal|
| long_residual |8,192|Same as long_answer|Rank16 BF16 factors on GDN projections, jointly learned with centroids|

The GDN factors are projected to their BF16 stored values in forward and merged
into BF16 weights before evaluation. Expected factor payload is about18.48 MB,
so the approximate919.23 MB artifact should fit; **actual saved bytes decide**.
Full attention, cheap protected state parameters and embeddings retain the
parent representation. This arm is a capacity test, not an isolated loss test.
It is not uncharged LoRA layered on top of an oversized A model.
Unlike earlier failed cold-A residual attempts, this arm starts from the
nonzero learned R38 representation and jointly updates all centroids through
longer whole-model objectives. That changed starting point/signal justifies
one matched capacity comparison, not an unlimited rank sweep.

For each problem, choose the shortest source solution accepted by the unchanged
verifier. If its thought lacks an end marker, append the explicit thought close,
verified final box and EOS. Long crops that still omit the completion receive
KL only: no fabricated EOS at a truncation boundary. Complete versus cropped
counts are reported. Half the selected positions cover the completion broadly;
half emphasize its actual tail. The short/long comparison matches update count
and maximum target count, **not processed context-token compute**.

Validation uses the available eligible held-out source problems at the same
8,192 cap and common KL+0.5 complete-trace CE for every arm, including the
short control. Check initial state and every256 updates. Export the best
validation checkpoint, including step0 if no improvement. This is teacher-
forced selection, not proof of better free-running math. A full gate100 and
exposed Omni dev100 run unconditionally for every physically eligible endpoint
and the R38 parent; no24-question early rejection. Nominate by gate then dev.

## B / 20%: make the repair comparison real and keep completion targets

Reuses x_gdn's1024 R38 exact-ID source rollouts, its successful anchors and
retained teacher attempts. No unnecessary new student rollout of identical
questions. For every failed/unfinished problem, add **two teacher seeds** at
cuts0/2048/4096, when that prefix exists. Up to1224 new continuations from the
reported204 failures; actual count is lower for short responses. Teacher is
the same BF16 source, with x_gdn's retained output vocabulary. Each continuation
has32,768 new tokens, and the teacher engine allows49,152 total context tokens.
These cuts are later than R38 but **not localized mathematical error positions**.

Only correct, finished, exact trajectories fitting16,384 total tokens qualify
for training. No spliced-out prefix, oracle answer hint, cached-state surrogate
or invented truncation label. Supervise up to256 retained-vocabulary targets
spread across the trajectory and its completion tail, rather than only its
first512 tokens. Both sides of a pair have equal label counts. Prefer the
latest successful tested cut and shortest complete full solution.

| Arm | Failure-problem supervision | Common supervision |
|---|---|---|
| full |Teacher starts from original question|Up to512 complete correct x_gdn anchors|
| repair |Teacher continues exact failed-student prefix|Exactly the same anchors|

Each has rank8 MLP/GDN LoRA (the retained `target_modules('all')` helper means
these six projection names, **not full-attention linears**), lr1e-5,
four problem-balanced epochs, held-out
problem-level validation and best-epoch selection including initialization.
Validation gets64 anchors and roughly1/8 of matched problems. Training anchors
are **not capped as a fraction of the repair yield**. Their counts and label
budget are printed; 256 training anchors are the minimum.

With >=32 matched problems, run both arms. **32–127 is explicitly exploratory**,
not an adequately populated repair test; >=128 retains R38's adequacy reference.
With fewer than32, run only the complete-solution/anchor arm and report the
repair contrast skipped. This is a new declared protocol, not a retrospective
relaxation of R38's untrained result. If complete anchors themselves are too
few, stop before pretending to have a useful training population. Report every
cut's attempted/correct-finished yield, context/label exclusions and matched
problem counts. The anchor-heavy population remains a limitation, not a way
to inflate the number of distinct failures.

Physically charge parent, keep IDs, adapter weights and all adapter files;
evaluate the strict FP32-merged BF16 restoration. Do not report training-only
or over-budget representations as submitted B candidates.

## Verification/data audit and inference protocol

First inspect all retained R38 unsharded generation files for malformed box
bytes, multiple boxes, truth-value/reference mismatches and finished-unparsed
responses. Record proposed backspace normalization matches **without accepting
them as corrected labels**. Multiple boxes are only review flags: accepting
any intermediate expression would create false positives. This tool is not a
general mathematical proof/witness grader. Original evaluation and training
verification remain unchanged, with their known limitations documented.

The new audit has300 previously unused **integer/rational-answer** Omni questions
chosen by a fixed pre-outcome answer-type rule and historical lexical exclusions,
at the retained dataset revision. It avoids many proof/construction/multipart
grading mismatches; it does not certify every prompt or pretraining cleanliness.
It is deliberately narrower than R38 Omni, so **do not compare raw accuracy
across those populations**. No outcome-based question dropping is allowed.

- Main560, gate100 and R38 dev100 are exposed development populations.
- All evaluations: thinking on, temperature1, max32,768 **per question**.
- Primary neutral policy: top_p1, top_k−1, repetition1, presence0.
- Qwen secondary policy uses the existing project's Qwen-card knobs.
- All B candidates and x_gdn receive gate/dev/main neutral evaluations.
- Nominate B by dev then main before opening the new audit, even if the best
  challenger is not yet an improvement. R34, x_gdn and the nominee receive
  secondary-policy main evaluations.
- R38 A parent/A nominee and x_gdn/B nominee receive audit300 at3910 and3920.
  Two seeds reuse300 questions, not600 independent problems. Paired win/loss
  IDs, failure taxonomy and excerpts are retained. No automatic frontier claim.

## Execution, interruption and retention

```bash
cd ~/projects/eai-math-kislay
git pull --ff-only
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round39.sh
./scripts/run_round39.sh 2,3 data/traces.jsonl
```

Any unique physical IDs work, including one GPU or three. The trailing traces
argument is accepted for command continuity; this round uses frozen R38
training populations. A/B arms run one model pair or learner per GPU; evaluation
shards questions across GPUs. GPU utilization is work-dependent, not a promised
constant100%. vLLM uses92% memory with32 concurrent sequences for evaluation
and16 for longer teacher retries. Native training allocates on demand.

Rerun the same command after interruption. Completed stages are retained; A
optimizers save every64 steps and B every128. Worker errors print immediately
while independent workers finish. Progress prints at stage boundaries and
heartbeats every30 minutes; training logs carry detailed step progress. A GPU
count change uses separate shard directories and never merges incompatible
old shard layouts. Inputs are hashed; no silently mixed runs.

Allow roughly100 GB transient headroom. On successful completion only the
derived R39 BF16 restores are deleted, reproducible from retained artifacts;
`--keep-restores` disables that cleanup. Do not delete R38 source artifacts,
learning outputs, source datasets or full generation files before review.
No cleanup of earlier rounds and no upload to submission repositories.

Optional pre-run/while-R39 cleanup, requested after construction:
`python scripts/176_cleanup_completed_training.py` prints an exact dry-run
allow-list; rerun with `--apply` to remove completed R34–38 restores and R38
latent training snapshots. This separate command never touches R39, packed
artifacts, adapters, source data or generation evidence. It verifies final A
exports first and preserves lightweight JSON metadata. Final models remain
usable, but removed intermediate training stages cannot be resumed exactly.

After completion:

```bash
python scripts/174_collect_round39.py
```

Send `runtime/final-evidence.txt` **and** `runtime/failure-examples.json` from
this round. `runtime/verifier-audit.json` contains the R38 review proposals if
we need to adjudicate them. Update the [candidate shortlist](../../../docs/planning/CANDIDATE-SHORTLIST.md)
when evidence arrives; do not insert built-but-unevaluated models into its ranks.
