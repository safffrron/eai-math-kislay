# Round43 — accepted discrete optimization

**Reviewed 4 October 2026:** [results and decisions](ANALYSIS.md),
[failure review](FAILURE-REVIEW.md). All expected surviving panels supplied:
65 generation runs,19,617 responses; all14 packages size-pass. No new R43
algorithmic frontier. Hidden8 transfer evidence improves A selection; B tile
and KL are complementary contenders. Research pauses for mid-semester;
[cleanup/submission inventory](../../../docs/planning/MIDSEMESTER-STATUS.md).
The original design below is historical, not a request to restart the round.

Built22 September2026. Six new treatments plus six
controls (BF16, two A parents, three eligible B contenders).117 scheduled stages;
conditional skips count as resolved stages, not experiments. No submission or
narrative checkpoint is produced.

## Why this round is different

R42 actually changed800M+ codes across repeated parameter visits, but A lost
almost all ability. More movement was not improvement. Its fixed-code losses
improved while fresh math regressed. R43 replaces the long constant-LR STE
recipe with **native gradients, explicit discrete proposals and measured
accept/reject transactions**. It does not repeat the50% synthetic curriculum.

B's whole-weight allocation fits1.716GB and scores515/560. The
[full audit](../r42_constraint_codes/QUESTION-AUDIT.md) reduces its apparent
audit deficit, but does not prove a frontier. R43 changes *which* MLPs have
four versus three bits using the loss of the complete model, instead of a
weight-error or diagonal-activation ranking.

## Six new arms

| Arm | Changed mechanism | Frozen / control |
|---|---|---|
| `a_codes_all` | Native loss gradient proposes sparse code changes across all learned-centroid linears | Centers, grids, embedding representation fixed |
| `a_codes_mlp` | Same algorithm, MLP matrices only | GDN and full attention untouched |
| `a_codes_gdn` | Same algorithm, gated-delta linear-attention matrices only | MLP/full attention untouched |
| `a_centers` | Bounded gradient-based centroid edits, with identical acceptance test | Integer codes fixed; no dense masters/momentum |
| `b_exchange_kl` | Exchange one low-precision MLP for a high-precision one, and vice versa; score complete-model teacher KL | Same calibrated3/4-bit representations and byte budget |
| `b_exchange_ce` | Same exchange search, KL plus0.5 complete-solution CE | Matched proposals/seed; GDN/down/attention/embeddings protected |

This is a project-native **PV-inspired** experiment, not faithful PV-Tuning
replication, a convergence guarantee, or a claimed invented algorithm. The
research basis and limits are [documented here](../../../docs/research/ROUND43-ACCEPTED-DISCRETE.md).

### A details

One native BF16 weight matrix receives gradients at a time. Four calibration
examples produce a proposed update. Each candidate integer replacement is
ranked by `g*delta + 0.5*lambda*delta²`; lambda is a scaled heuristic trust
penalty, not an estimated Hessian. At most0.1% of that matrix's codes change.
Try full, quarter and sixteenth proposal sizes. Centers stay exactly BF16 and
unchanged in code arms; centers control moves at most2% of group range before
BF16 rounding. This control is bounded-coordinate learning, not R42's global
Adam center schedule.

Four separate optimization-probe problems evaluate each trial. Commit only if
mean loss drops and no individual probe loss worsens by more than1% (with a
1e-5 absolute floor). Probe data are explicitly **optimized**, not held-out
evidence. No speculative decoding or solver is used at inference.

Pilot192 transactions per arm; survivors continue to768. Separate16-question
validation loss is checked every32 transactions, stopping at15% degradation.
Pilot generation uses dev128: require actual accepted edits, physical fit,
no training-collapse stop, accuracy within8pp and truncation within15pp of
the same-seed A parent. This is only a catastrophic-regression gate, not a
statistical test. It prevents spending100M generation tokens on a dead model.
Remaining endpoint selection uses dev only; all packed pilot/final artifacts
are retained. Different targeted arms have different parameter exposure; they
are mechanistic comparisons, not equal-total-parameter-update factorials.

Training reuses R42 natural data:192 acceptance probes,1856 gradient examples.
No synthetic contrast examples or new student rollout harvesting. Context8192,
64 scored continuation positions, teacher KL plus0.5 CE only on complete,
eligible source solutions. Source answers are not proof certification. This
changes data mix/horizon relative to R42, so across-round gains cannot be
attributed exclusively to the optimizer. Within-R43 arms share those choices.

### B details

96 transactions per arm; each tests up to8 deterministic-random feasible
precision exchanges on four rotating probe problems. Keep the best improving
exchange. Validation every8 transactions uses the same15% collapse rule.
Whole-model loss captures interactions absent from the previous local proxy.
The search is finite and local; it does not exhaust all precision allocations.

Reuse the exact calibrated x_gdn4-bit / R13 3-bit streams. Changes are confined
to64 MLP gate/up matrices. Encoded stream costs reserve1MB for metadata;
final physical compression is authoritative and must be<=1.720GB, below the
1.728GB conservative ceiling. If the estimate fails, undo recent exchanges
until an actual container fits. Each rollback is in the final evidence.

## Evaluation and audit discipline

Unchanged TA-style research policy: BF16, thinking on, temperature1, top_p.95,
top_k20, presence penalty1.5, repetition penalty1, **32000 tokens per question**,
full vocabulary. Existing vLLM0.19.1 is not TA0.22 certification.

- Main560: historical comparison, already exposed; not independent proof.
- Formal128: the existing untrained composition/without-replacement probe.
- **GSM-Symbolic main/P2**: four numerical instances per matched original
  family, at two seeds. At most50 matched families /400 questions per seed
  before historical exclusion. Same-family variants/seeds stay together in
  uncertainty calculations. The source questions are unmodified and never
  trained on. This is our TA-style panel, not Apple's greedy8-shot benchmark.
- R42 unflagged179: explicitly **post-hoc diagnostic**, not clean confirmation.

The benchmark revision is pinned. Exclude overlaps with stored historical
files<=100MB and every current training/acceptance/validation question even
if larger, checking both generated and original GSM questions. Require at
least8 matched original families before any GPU training; report actual
counts. Exclusions do not prove absence from Qwen pretraining or unindexed
history. No claims of parity with all published compression methods.

Raw failure examples include question, gold, predicted answer, response
head/tail, termination status and paired wins/losses. Evidence also includes
every attempted/accepted edit, probe losses, validation trajectory, exact
physical bytes, rollback receipts and family-clustered transfer intervals.

## Run / resume

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
unset CUDA_VISIBLE_DEVICES
./scripts/setup_round43.sh
./scripts/run_round43.sh 2,3 data/traces.jsonl
```

Use any comma-separated physical GPUs. Training assigns one independent arm
per GPU; evaluation shards questions over the requested GPUs. vLLM reserves
92% memory, up to32 concurrent sequences per GPU. Training allocations follow
actual model/activation needs; filling unused memory would not increase work.

Resume with the same runner command, including after changing available GPU
IDs. Completed stages/shards are retained; A replays at most7 transactions
after interruption. GPU-count changes may regenerate an incomplete evaluation
under a new shard layout, never mix incompatible layouts. Immediate failure
reports,30-minute heartbeat, stage-count progress.

Plan for a **multi-day run, roughly2–4 days on two RTX6000 Ada GPUs**, not a
measured ETA. The new transaction cost and surviving-arm count can change it
substantially. R42's102h is context, not a timing calibration for this method.
220GB temporary headroom required. Completion deletes only R43 expanded
restores/resume states; all compact candidates and receipts remain.

Local validation covers unit tests, the actual A transaction/export/resume path
on tiny native Qwen3.5, MLP/GDN gradient and exact-decoding checks, mocked B
exchange/retention plumbing, and the real pinned GSM data schema/family join.
42 targeted R43/R42/container/budget tests pass; shell syntax and local
documentation links pass. Full-size CUDA capacity and Pandu-specific historical
exclusions have not been executed on the development Mac.
The Mac base Transformers version was restored after a stale temporary Python
link was detected; native tests now use an explicit isolated temporary library
directory. No Pandu package is installed or upgraded by these scripts.

```bash
python scripts/215_collect_round43.py
```

Send `evidence.json`, `failure-examples.json`, and `final-evidence.txt` from
`experiments/rounds/r43_accepted_discrete/runtime/`. No new checkpoint narrative
until actual evidence supports a frontier decision.
