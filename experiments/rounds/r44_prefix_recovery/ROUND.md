# Round 44 — deployed-prefix recovery across A, B and C

Built 13 October 2026. **Pending Pandu; no new accuracy or frontier claim.**
Research resumes after midterm. Published Week08 packages remain frozen.

## Changed premise

R43's lower local loss did not produce better mathematics. A now has a coherent
learned initialization; it does not need another cold binary/ternary codec.
B has a strong size-valid tile model, and C has not been replayed under the
current full-vocabulary policy. Test recovery on states these deployed models
actually visit, with physically charged low-rank corrections and matched
reference-prefix controls. This extends earlier on-policy work rather than
claiming it was never tried. [Research rationale](../../../docs/research/ROUND44-PREFIX-RECOVERY.md).

## Treatments

| Bucket | Frozen compressed parent | Rank | Parent physical bytes |
|---|---|---:|---:|
| A /10% | R43 `a_hidden` (R41 hidden8) | 4 | 847,700,737 |
| B /20% | R43 `b_tile` (tile-weight) | 2 | 1,715,523,380 |
| C /40% | Midsem exact R18 nested-tail | 16 | 3,171,971,637 |

Each parent gets the same four treatments:

| Suffix | Prefixes for pass1 | Prefixes for pass2 | Objective on non-anchor steps |
|---|---|---|---|
| `offline_jsd` | Reference solutions | Reference solutions | Full-vocabulary JSD |
| `static_jsd` | Frozen parent's samples | Same samples | Full-vocabulary JSD |
| `refresh_jsd` | Shared `static_jsd` pass1 | Own packaged pass1 samples | Full-vocabulary JSD |
| `refresh_rkl` | Frozen parent's samples | Own packaged pass1 samples | Full-vocabulary reverse KL |

**12 treatment paths, 21 distinct training endpoints at most**: sharing the
identical static/refreshed JSD first pass avoids three redundant trainings.
Also build **`c_uniform6`**, full-vocabulary uniform6-bit/group128 packing of
the short2500 BF16 source. This is an independent compression baseline, not
another allocation sweep and not an original-Qwen baseline. It is evaluated
only if its complete physical container fits.

Training freezes compressed bases and learns corrections on text MLP,
full-attention and large GDN linears (not tiny `in_proj_a/b`, vision or MTP).
The forward weight is `BF16(base + FP32(BF16(L)) @ FP32(BF16(R)))`, matching
the decoder convention. This is merged-weight training, not ordinary LoRA
output addition. FP32 optimizer/master state is never an inference dependency.
Factors, existing predictors, metadata and runtime assets are all charged in
the serialized container. No live adapter or teacher is needed at inference.
Ceilings: **864,000,000 /1,728,000,000 /3,456,000,000 bytes**. Size rejection
is a reported research outcome, not a silent change of bucket or rank.

## Data and budget

- Select512 reused R42 natural training problems with complete reference
  sequences <=8192 tokens, prompt<1400. Freeze IDs/hashes. Use16 separate R42
  natural validation problems. These are source-answer-verified, not proof-certified.
- Two passes of512 optimizer steps. Every fourth update is a reference-prefix
  JSD anchor (128 anchor +384 treatment-prefix updates per pass). Match question
  order across treatments. No training on benchmark questions/answers.
- Every student rollout allows32,000 generated tokens. Retain wrong and
  truncated trajectories too; do **not** label them as correct or use answer CE.
- Train alternating half/full endpoints within the first8192 tokens, sampling
  up to128 completion positions per update. Full prompt retained. Prefixes
  beyond8k remain **untrained** and are counted in the report.
- Same frozen short2500 BF16 teacher. AdamW, cosine LR5e-5→5e-6 across1024
  updates, clip1, checkpointed native Qwen forward, CPU saved-activation offload.
  No hidden-state loss, verifier reward, policy-gradient estimator or RL claim.
- Every128 updates save resume state and report held-out JSD. Loud research
  stop if validation exceeds `max(2*initial, initial+.05)`; no silent fallback.

Pass2 proceeds only if pass1 dev128 accuracy is within8pp of A's parent or4pp
of B/C's parent, and truncation rises by no more than10pp. These are broad
collapse screens, **not statistical improvement tests**. Dev selects at most
two distinct treatment endpoints per bucket. Main/GSM/contest do not select.

## Confirmation and evidence

Same-run BF16, three frozen parents, size-validC6, and up to six nominees:

- Main560, seed4410; source-specific MATH/AIME counts as well as aggregate.
- GSM400, seeds4410/4420; family-clustered paired bootstrap (variants and seeds
  remain together). Do not count800 responses as800 independent questions.
- Recent contests (AIME26 +HMMT Feb26), seeds4410/4420. Registry expects30+33
  problems; the actual loaded count is frozen in the data manifest.

At most11 models ×(560+800+twice the contest count), about16,346 confirmation
responses with63 contest questions, plus dev and up to4608 training rollouts.
These panels have historical exposure; none is called
a fresh/pretraining-clean holdout. This is accuracy at one sample per seed,
not best-of-many inference. C's classmates' reported10 scores are not assumed
to mean100% on these public benchmarks.

Generation reuses `188_eval_week5_budget.py`: full-vocabulary BF16, thinking,
T1/p.95/k20/pp1.5/rp1, **32,000 tokens per question**, vLLM0.19.1, .92 GPU
memory utilization,32 concurrent sequences. This matches our current research
comparison, **not a new official eval.sh certification**.

Collector emits training/validation curves, charged bytes, changed BF16 weight
counts, rollout population and >8k coverage, per-source accuracy, paired flips,
GSM family intervals, finished-wrong/truncated/unparsed examples and paired
response tails. Original generations remain available for deeper review.

## Commands

First preview optional post-midterm cleanup while no workers are running:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
python scripts/228_cleanup_postmidterm.py --drop-rejected
```

After accepting the printed scope:

```bash
python scripts/228_cleanup_postmidterm.py --drop-rejected --apply
du -sh . checkpoints
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round44.sh
./scripts/run_round44.sh 2,3 data/traces.jsonl
```

The last argument is accepted for command familiarity; R44 uses the frozen
R42/R43 inputs, **not** `data/traces.jsonl`. GPU list may contain1,2,3 or more
unique physical devices. Training workers are independent, not tensor parallel.
Restart the same command (GPU list may change) to resume completed stages and
shards. No deletion/reset command is needed. Planning only:

```bash
./scripts/run_round44.sh 2,3 --plan
```

### Shared-server resume fix (16 October 2026)

The original runner reconstructed evicted endpoints before checking whether
their evaluation was already complete. Repeated interruptions therefore wasted
CPU decompression time on old models. Reconstruction is now lazy: completed
evaluations and training stages are skipped before requesting their models.
The decoded model from a failed evaluation remains reusable; first-time models
or genuinely missing decoded copies still require reconstruction.

Each evaluation stores a small `runtime/shards/<key>/plan.json`, fixing logical
partitions independently of physical GPU IDs. Existing validated legacy shards
are adopted too. A two-shard evaluation can finish its missing shard on one free
GPU without repeating the successful shard. If all shards finished before the
interruption, only the merge is repeated—no model reconstruction or GPU launch.
No additional large model cache, sampler change, or memory-limit reduction.

To resume, pull and run `./scripts/run_round44.sh 3 data/traces.jsonl` for a free
GPU3, or supply the available comma-separated GPU list. Do not rerun setup or
delete progress/results. The unchanged .92 utilization still needs about43.6GiB
free on each selected47.37GiB Ada GPU at vLLM initialization.

For a shared GPU with about25% of memory already occupied, use for example:

```bash
./scripts/run_round44.sh 3 data/traces.jsonl --gpu-memory-utilization 0.70 --max-num-seqs 8
```

The fraction is of total GPU memory, not remaining free memory. These overrides
apply only to vLLM generation, not training or CPU packing. Defaults stay .92/32.
They do not reduce the32,000-token allowance per question or change sampling
parameters. Completed shards remain cached; pending shards use the new settings,
recorded in launch logs and shard summaries. Scheduling can change generated
responses despite identical seeds, so this is not a bitwise replay guarantee.
Lower memory/concurrency may slow generation; initialization can still fail if
other jobs consume more memory or the long-context cache cannot fit.

There are172 named stages including skips. Stage fraction is not time fraction;
training/generation dominate. Status appears at transitions and every30minutes
while workers run. Plan for a multi-day run (roughly2–5days on two Ada GPUs,
not measured; collapse screens, response lengths and CPU packing can change it).
The first training logs give a better rate estimate. No GPU sleeps/reservation
at50%; .92 governs generation KV-cache capacity, not a guaranteed compute load.

## Retention

Require160GB free workspace, not160GB permanent retention. Parent decoded
copies are reused; other decoded endpoints are evicted after evaluation.
At successful completion only R44 decoded copies and training optimizer state
are removed. All compressed endpoints, data, logs and results remain.
Use `--keep-restores` only if explicitly retaining optimizer/decoded state is
worth the space. Failed runs retain resumable state. Cleanup does not delete
Week08 or other published artifacts.

Send these after completion:

```bash
python scripts/227_collect_round44.py
```

`experiments/rounds/r44_prefix_recovery/runtime/{final-evidence.txt,evidence.json,failure-examples.json}`.
No automatic submission or narrative checkpoint; assess a frontier only after
matched physical results and failures are reviewed.

## Local verification

447 tests pass, including the actual tiny native-Qwen trainer, shared-pass
continuation, exact container round trip, completed restart, all172-stage
normal/collapse runner paths, interrupted dev/confirmation restarts, two-shard
resumption on one GPU, merge-only recovery, and safe cleanup. Shell syntax, undefined-name
checks and local Markdown links pass. Native tests used Transformers5.14.1
with local CPU Torch2.8; Pandu setup requires the existing Torch2.10/vLLM0.19.1
stack. **No full4B CUDA training/capacity result is claimed from local tests.**
