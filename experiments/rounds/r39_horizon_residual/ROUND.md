# Round 39 — longer-horizon learning and charged GDN residuals

Status: **built, not run**. Follows the R38 [response review](../r38_learned_representation/FAILURE-REVIEW.md).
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
