# Round 41 — solution transfer and physically eligible learning

Status: **COMPLETE**, reviewed17 September2026:91 stages in32.8h,53 evaluations.
[Analysis and decisions](ANALYSIS.md) and [terminal evidence](reviewed-terminal-evidence.json)
supersede the pre-run status below. All A packages fit; x_gdn/R34 miss TA20%;
new learning arms do not establish a new accuracy frontier. Full raw-evidence
and failure JSON remain requested. The construction plan below is historical.
This implements the [R1–40 retrospective](../../../docs/research/POST-R40-GLOBAL-RETROSPECTIVE.md).
No narrative checkpoint or upload is scheduled.

## Why this round

R40 was not another complete plateau: A solution CE and hidden KD reached
38.83% and 35.33%, versus the same-run parent at 22.17%, on its new numeric
DeepMath audit. However, plain diverse KD never reached that audit, wrong
finished solutions increased, and those raw artifacts were not checked against
the current TA ceiling. B's 27/28 hard training IDs were inadequate evidence
against learning from failures. R41 addresses these specific gaps rather than
repeating a cold codec, rank sweep or minuscule assignment-change treatment.

## Six learning arms

| Arm | Parent | Training | Question |
|---|---|---|---|
| `a_ce8` | R40 diverse-answer | 2,048 steps, 8k context, KL + 0.5 complete-solution CE | Does continued solution learning on new data transfer? |
| `a_hidden8` | Same | Same + 0.1 final-normalized hidden cosine loss | Does state supervision add value to solution CE? |
| `a_relation8` | Same | Same + 0.1 off-diagonal token-cosine Gram MSE | Does retaining relations between reasoning-token states help? |
| `a_ce16` | Same | Baseline objective, 16k context | Does seeing complete longer solutions help? |
| `b_uniform` | Week5 budget protect-down | 1,024 steps, 16k, rank-2 LoRA, uniformly sampled new pool | Can a larger population improve a size-compliant parent? |
| `b_balanced` | Same | Same, alternating hard/anchor updates | Does hard-example exposure help with adequate distinct failures? |

A learns existing codebooks, not new integer assignments. Both B arms adapt
MLP and GDN input/readout projections, not full attention; alpha=rank=2,
FP32 factors are fully stored and charged. The verified parent is
1,709,568,267 bytes, leaving 18,431,733 bytes below 20%. Estimated factor
payload is about 13.7 MB, but **actual final packing decides eligibility**.
Frozen x_gdn/R34 are research references, not the B training parent.

Shared learning choices: seed 4103, LR 1e-5, AdamW without weight decay,
gradient clipping 1, 128 stratified completion positions per example,
full-vocabulary teacher KL, dropout zero. Complete-solution CE is disabled
when the sequence is cut; therefore 8k/16k tests both longer exposure and
availability of complete-solution supervision, not a perfectly isolated
context-length effect. R40 used a different mask/prompt and 256 positions;
`a_ce8` is continuation under the deployment policy, not an exact R40 replay.
Best validation checkpoint, including step 0, is selected every 512 steps;
training state saves every 128. Reports retain the loss curves, validation
strata, selected step, actual distinct exposure and parameter dtypes/counts.

The relational arm borrows the relational-supervision idea from
[RKD (Park et al., CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.pdf).
Our within-sequence token Gram loss is not the canonical image-example RKD
objective, a proof checker, or an invented algorithm claim. It is the
new-to-project breadth arm; solution learning, horizon and hard-data learning
are the depth arms. Native recurrent-state learning, substantial discrete
assignment learning and larger-scale recovery remain open, not exhausted.

## Data and measurement

1. Freeze **200 fresh numeric Omni-MATH-2 audit questions first**, then select
   new DeepMath source solutions. Reuse pinned dataset revisions, not floating
   upstream data. Exclude prior local question text, obvious visual dependence,
   boxed-answer leakage, tagged/source-overlapping audit questions and malformed
   text. This is lexical/heuristic hygiene, **not semantic decontamination or
   proof validation**; pretraining overlap remains possible.
2. A gets 2,048 new training questions and 128 separate validation questions.
   Reserve 100 new DeepMath dev questions. All selected source solutions have
   verified final answers and fit 16k including the prompt. Intermediate
   reasoning is not formally verified.
3. Screen a separate **2,048-question B pool**, difficulty >=7.5, with the
   Week5 B parent at 32,000 tokens. Use the verified source solution as the
   target, avoiding the previous failed-prefix/teacher-retry intersection.
   Hash-split train/validation. Require >=128 hard train, >=32 hard validation,
   >=128 anchor train and >=16 anchor validation. If inadequate, explicitly
   skip the two B training arms; do not train a tiny replacement population.
   Hardness is measured under one seed and remains parser/noise-sensitive.
4. Replay R39 parent, R40 solution CE and **missing R40 plain diverse KD** on
   R40's exposed 300-question audit, seeds 4010/4020, with the old neutral
   masked 32,768 policy. Treat this as a diagnostic, not independent evidence.
5. All seven retained and six new candidates get new dev100 under full-vocab
   TA-style sampling. Nominate top two new A and top two new B arms by dev
   accuracy (lexical tie-break), frozen before the independent audit.
6. Run main560 and fresh Omni200 at seeds 4110/4120 for those four nominees,
   R39 parent, R40 CE/hidden, x_gdn, R34, Week5 B and **short2500 BF16 teacher**.
   This BF16 control is our fine-tuned teacher, not untouched Qwen. Main560 is
   exposed historical evidence, not held-out selection. Audit is different
   source, numeric-only and filtered; do not generalize its rate to all math.

Primary policy: thinking on, BF16 restored models, T=1, top-p=.95, top-k=20,
presence penalty 1.5, repetition penalty 1, **32,000 output tokens per question**,
no private vocabulary mask, published TA-style prompt. Existing vLLM 0.19.1
and local answer verifier are used: this does **not** certify official
vLLM 0.22/eval.sh or the remote parser. Legacy policy results stay separate.

Paired wins/losses and stratified failure excerpts accompany final scores.
Two audit seeds are averaged per question before a 50k-draw question bootstrap;
they are not 400 independent questions. Intervals are exploratory, not
multiple-comparison-adjusted winner certification. A references R40 CE and B
references Week5 B. BF16 headroom helps distinguish model deficits from hard
questions or source/verifier defects. Inspect genuine constraint errors and
data flaws separately; never selectively repair grades for a preferred model.

## Physical eligibility

Every retained/new candidate is losslessly packed into a self-contained flat
safetensors container with runtime assets and exact payload roundtrip.
Conservative complete-file ceilings: **864,000,000 bytes A** and
**1,728,000,000 bytes B**. Reports include complete bytes, TA tensor bytes,
size fraction, hashes, lossless status and margin. No package is called
submission-ready from accuracy or raw research size alone. Oversized packages
are explicitly `SIZE_REJECTED` but may be restored for research comparisons;
the shared decoder's default still rejects oversize. Nothing changes in the
already-uploaded submission repositories/checkpoints.

## Run on Pandu

```bash
cd ~/projects/eai-math-kislay
git pull
conda activate eai
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round41.sh
./scripts/run_round41.sh 2,3 data/traces.jsonl
```

The final traces argument is accepted for the usual command convention; R41
uses its frozen source datasets and historical exclusions, not that argument
as a replacement training corpus. Use any unique available physical GPU list.
Each learner uses one GPU; independent learners run concurrently. Evaluations
shard prompts across the supplied GPUs, .92 vLLM memory utilization and up to
32 concurrent sequences per GPU. CPU packing/restoration naturally uses no
GPU. Memory reservation is not a promise of 92% compute utilization.

**91 planned stages, up to 53 evaluation invocations / 15,708 responses**,
including B acquisition and controls. Budget roughly **2–4 days on two 48GB
GPUs**, with substantial uncertainty from long-context training, CPU offload,
packing and truncation. This is not a measured ETA. Setup needs 220 GB free
temporary disk; no package upgrades. Native tiny-Qwen backward/export tests
are included, but a full4B CUDA capacity run cannot be certified on the Mac.

Resume with the same run command (GPU list may change). Completed stages are
retained; failed independent workers are reported immediately, active siblings
may finish, and no later stage launches. Progress prints at stage boundaries
and heartbeats every 30 minutes, training every 128 steps. No silent OOM
reduction of context/objective. After completion only R41 expanded restores
and optimizer state are deleted; packed models, data and evidence stay.
Use `--keep-restores` to retain intermediates. Older rounds are untouched.

```bash
python scripts/198_collect_round41.py
```

Send `evidence.json`, `failure-examples.json`, and `final-evidence.txt` from
`experiments/rounds/r41_solution_transfer/runtime/`. If a failure excerpt is
ambiguous, full per-question generations remain available on Pandu.

Success means a physically eligible gain on matched independent questions
with useful failure changes—not more finishing alone. A negative result
closes only this treatment/population, not relational learning, B adaptation,
all published compression, or the rest of the research trees.

## Local build verification

69 targeted regression tests passed (R38–41 and Week5 container/evaluator/
submission contracts); shell syntax and Python compilation passed. Native tiny
Qwen with Transformers5.14.1/PEFT0.18 passed all four A backward objectives and
B adapter backward/export, including both `entries` and `state_dict` source
layouts. Test-only dependencies were isolated outside the repository; Pandu
requirements were not changed. The documentation audit found zero broken local
links. Full-model GPU capacity, available fresh-source yield and long-run
throughput still require the Pandu run; they were not simulated as successes.
