# Round 42 — verified constraints and persistent discrete learning

Status: **COMPLETE, reviewed22 September2026:121/121 stages,102.3h.**
[Analysis](ANALYSIS.md) and [failure review](FAILURE-REVIEW.md): B whole-weight
fits1,716,313,745B and scores515/560 vs Week5's507, but loses fresh confirmation.
A fixed+constraint ties main222/560 and loses audit; both movable arms collapse
to1/560. No overall frontier claim, submission, or narrative checkpoint. Built from the
[post-R41 strategy](../../../docs/research/POST-R41-FRONTIER-STRATEGY.md), with
an extra B tile-weight control to separate granularity from importance scoring.

## Scientific question

R41's A errors mostly finish but violate givens, arithmetic or probability
conditions. B recovery reduces teacher-forced loss while losing old correct
solutions. This round changes the training signal and the degrees of freedom,
not just rank/context/loss coefficients. It also puts the stronger B research
parent through the actual TA-size constraint.

Four A arms share parent R40 CE, source data, positive examples,6144 updates,
16k training context,128 teacher-supervised positions, full vocabulary, and
native Qwen3.5 architecture:

| Arm | Representation | Additional supervision |
|---|---|---|
| `a_fixed` | Fixed assignments; global FP32 centroids | Ordinary solution KD/CE and student-rollout KL |
| `a_move` | Global centroids plus persistent latent-weight/code updates | Same baseline |
| `a_fixed_constraint` | Fixed assignments | Baseline + valid/invalid mathematical-step contrast |
| `a_move_constraint` | Persistent code updates | Baseline + constraint contrast |

The positive symbolic examples are in **all four** arms. Only the contrast
arms receive gradients from the invalid alternatives. Loss is full-vocabulary
KL +0.5 complete-correct-response CE, plus0.25 softplus(0.2−score_gap) in the
contrast arms. The gap is length-normalized log probability of a verified valid
step minus its false alternative. Failed student continuations never become
gold CE labels. This is a project-native contrast, not proof verification of
arbitrary natural-language solutions or a claimed novel algorithm.

## Data, outcome preservation and two policy waves

- Freeze2048 fresh DeepMath source solutions and64 held-out validation rows,
  with disjoint128-question development and256-question DeepMath confirmation.
  The numeric Omni pool had only6 unused questions after historical exclusions
  on Pandu, so the run stopped before any training. The fix reserves256 numeric
  DeepMath problems (difficulty6.5–8.5) **before** dev/training selection, with
  unchanged overlap exclusions. This is same-source held-out evaluation, not
  cross-source transfer; its accuracy must not be compared directly to prior
  Omni results. All R42 references are evaluated on the new population.
  Historical local problem text is excluded. Natural solutions are checked
  against final answers, not certified as full proofs or pretraining-clean.
- Generate2048 independent symbolic training instances across linear equations,
  fractions, binomial probability, subset sample spaces, modular equations and
  coordinate binding. Exact arithmetic creates a valid and a false next step.
  Evaluation failures are not copied into generators or training data.
- Hold out128 problems from **two untrained composition families**: reversed
  affine-operation chains and draws without replacement. These are diagnostic
  transfer tests, not substitutes for ordinary unseen math.
- On512 training-only natural questions, sample R40 CE twice and R41 hidden8
  once. Report same-parent two-sample coverage versus parent/hidden coverage.
  Rotate among verifier-correct finished paths; if none succeeds, retain a
  student path for teacher KL only. Never deploy a multi-model ensemble.
- Train3072 steps, alternating natural/rollout and symbolic examples. Export
  all four midpoints, then collect a fresh512-question rollout from **each
  actual midpoint model**. Train another3072 steps using its refreshed paths.
  The wave is on-policy at collection, increasingly off-policy within training;
  this is not continuous online RL or a faithful RG-OPD implementation.

Each wave shuffles a pool of2048 source records plus512 rollout records and
uses1536 natural/rollout updates, alongside1536 symbolic updates. Exposure
reports show the actual unique IDs visited; pool size is not asserted to equal
unique training exposure. Training positive paths can differ across policies
in wave2; underlying rollout question IDs and sampling policy are matched.

## Persistent assignments, not the previous weak one-pass test

`a_move*` activates one native decoder layer's learned-centroid matrices for
32 steps, rotates across32 layers, and revisits them **six times**. Per-layer
FP32 latent offsets and Adam moments persist across visits on CPU/disk. Only
the active layer has GPU masters; centroids remain globally trainable. Master
LR3e−4; centroid LR1e−5. Centroid gradient scaling matches the fixed-code arms.

Integer assignments are recomputed in the forward pass. Commits update both
the live codes and packed export templates. Reports distinguish changed code
indices from actual changed decoded values and weight changes. Cumulative
fractions are parameter-weighted over visits, not unique-ever-changed counts.
Optimizer state is training-only; all inference codebooks/codes are charged.
Entropy changes may change the final file size even at fixed code widths.

State commits occur every32 updates. A new layer-state file is written before
the global resume references it; an obsolete state is removed only after that
commit. Thus the next visit does not reset its optimizer or discard small
accumulated moves as R40's single-pass treatment did.

## B: three measured x_gdn derivatives

The actual parent is `x_gdn`, **not Week5's different AutoRound parent**. The
retained R13 calibrated3-bit MLP entries provide downgrade alternatives. All
GDN, full-attention, embedding/predictor/alias state stays unchanged.

| Arm | Selection unit | Importance |
|---|---|---|
| `b_whole_weight` | Whole MLP matrix | Decoded-weight squared error per saved byte |
| `b_tile_weight` |256 output rows | Same weight-error criterion |
| `b_tile_activation` |256 output rows | Input-second-moment weighted squared error |

All delay down-projection cuts until other positive-saving MLP options are
exhausted. Activation moments come from64 new natural and64 symbolic training
solutions in the **restored x_gdn model**, equally weighted per problem. This
is a diagonal output-error proxy, not measured mathematical harm, full Hessian
optimization or direct constraint-gradient allocation.

Rows preserve their calibrated codes, scales, zero-points and input-group
mapping; adjacent same-source row ranges are coalesced. The custom row-mixture
decoder concatenates rows into ordinary BF16 weights. It has no extra inference
controller. Complete containers charge selectors/metadata/assets as well as
weights. Target1.720GB; strict conservative B ceiling1.728GB. Predicted stream
savings only propose cuts: up to four deterministic repacks adjust for actual
metadata/codec differences, with no evaluation feedback. A still-oversized B
arm is explicitly SIZE_REJECTED and not generation-promoted. No zip assumption.

## Evaluation and causal interpretation

**121 declared stages**, including controls, data, training, packaging and
reporting—not121 independent algorithm experiments. Seven substantive arms.

Every A midpoint and final snapshot gets the same dev128 test. Each arm's
best eligible snapshot and the global best eligible A snapshot are frozen by
dev accuracy/lexical tie before main/audit. **All four final6144-step endpoints**
also receive the full tests, so the2×2 contrasts do not compare unequal
training durations. Oversized A endpoints remain explicitly research-only;
the selected submission contender must fit864MB. Existing controls and all
size-passing B variants receive the same tests:

- exposed main560;
- held-out symbolic composition128;
- fresh DeepMath256 at seeds4220 and4230, clustered by question;
- short2500 BF16 teacher and immutable A CE/A hidden/B Week5/x_gdn references.

If the globally selected A equals an already tested endpoint, identical
model/data/seed results are reused and labelled, not counted as independent
replication. The final collector records physical sizes, selected steps,
training histories, exposure, actual code changes, paired losses/wins,
question-bootstrap intervals, direct2×2 contrasts and stratified failure
excerpts. Original generations and exact rollout token IDs remain available.

Primary generation is BF16, full vocabulary, thinking enabled, T1, top-p0.95,
top-k20, presence penalty1.5, repetition penalty1, **32000 tokens per response**.
Existing eai/vLLM0.19.1 is retained. This is TA-style research, **not official
vLLM0.22 eval.sh certification**. Resolving Week5 A's unexplained external0
remains a separate submission requirement; no previous repo is modified.

## Runtime and retention

Budget **roughly3–5 days on two RTX6000 Ada48GB GPUs**, with substantial
uncertainty from output lengths, CPU lossless coding and long-context backward.
This is a planning estimate, not a measured runtime. Initial data/packing and
B byte allocation are CPU work; independent A training jobs use one GPU each,
and generation shards across every supplied GPU. vLLM uses92% memory and up
to32 concurrent sequences per GPU. More GPU IDs help independent work, not
single-worker training; training is not tensor parallel.

Stage-boundary progress plus30-minute heartbeats. A failed worker is surfaced
immediately with its log tail; other active independent jobs may finish, and
no new wave starts. Re-run the same command to resume. Complete evaluation
shards are reused; incomplete ones rerun. Changing GPU count is supported,
although a different shard partition cannot reuse incomplete old-partition
shards. Do not manually remove progress/checkpoints to restart.

Reserve350GB temporary free disk for expanded models and persistent training
state. At successful completion, remove **only R42** BF16 restores and optimizer
intermediates; retain raw/packed candidates, data and evidence. `--keep-restores`
disables that bounded cleanup. No old-round deletion, uploads or automatic
narrative checkpoint.

## Commands on Pandu

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES

./scripts/setup_round42.sh
./scripts/run_round42.sh 2,3 data/traces.jsonl
```

Resume with the same `run_round42.sh` command. For the stage list without
starting work:

```bash
./scripts/run_round42.sh 2,3 data/traces.jsonl --plan
```

After completion, attach:

```text
experiments/rounds/r42_constraint_codes/runtime/evidence.json
experiments/rounds/r42_constraint_codes/runtime/failure-examples.json
experiments/rounds/r42_constraint_codes/runtime/final-evidence.txt
```

These runtime paths are ignored by Git. Reviewed archives use different names
so later pulls cannot collide with generated files.

### September 17 data-stage repair

The first Pandu invocation passed setup/native smoke (1/121 stages), then
stopped with `Fresh Omni audit has only 6/256`. No candidate training or
generation started. The corrected data builder records audit source, pool
counts and limitations in `runtime/data_population.json`, included by the
collector. Pull and rerun the same command; keep progress and retained files.

## Local verification

Unit tests cover exact row slicing with nontrivial GPTQ zero/group mappings,
mixed-row decode, symbolic population uniqueness and held-out families,
persistent assignment commits, wrong-rollout CE exclusion, stage execution and
collection. Native tiny-Qwen smoke ran with Transformers5.14.1 in a temporary
Mac test environment: both losses/backward, master gradients, changed packed
codes, exact BF16 export and revisits passed. Mac Torch2.8 CPU is not Pandu
Torch2.10 CUDA. Setup repeats the native test in the existing eai runtime.
Full4B GPU memory and final candidate sizes can only be measured on Pandu.
