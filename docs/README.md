# Project documentation

This directory contains durable human-readable project state. Raw logs,
generations, expanded restores, and model artifacts remain machine-local; a
tracked `ROUND.md`, `archived-summary.json`, checkpoint, or weekly freeze is the
source of truth.

## Navigation

- [`HANDOFF.md`](HANDOFF.md): current factual handoff and retained frontier.
- [`checkpoints/`](checkpoints/): frozen research checkpoints 1–16.
- [`weekly/`](weekly/): immutable Week-1 and Week-2 submission records.
- [`planning/`](planning/): the current experiment plan and decision log, plus
  the historical Week-3 closure campaign (Week 3 had no submission).
- [`research/`](research/): technique retrospective, cross-domain tree, and the
  [2026-08-23 frontier survey](research/FRONTIER-SURVEY-2026-08-23.md) plus the
  [Round-32 OPD reliability survey](research/OPD-RELIABILITY-SURVEY-2026-08-27.md)
  and [Round-33 outcome-preference survey](research/OUTCOME-PREFERENCE-SURVEY-2026-08-27.md).
  The [Week-4 frontier survey](research/WEEK4-FRONTIER-SURVEY-2026-08-31.md)
  explains Round 34's explicit HF-weight denominator and precision reinvestment,
  while keeping corrected large-population learning open.
  The [paired-state survey](research/PAIRED-STATE-SURVEY-2026-08-31.md)
  motivates Round 35 and distinguishes canonical methods, new project
  hypotheses and genuine algorithmic novelty claims.
  The [Qwen3.5 architecture delta](research/QWEN35-ROUND36-ARCHITECTURE-NOTE.md)
  records the recurrent/full-attention consequence used by Round 36, and the
  [Round-35 frontier diagnosis](research/ROUND35-FRONTIER-DIAGNOSIS-2026-09-01.md)
  covers saturation, failures and the changed-premise research queue.
- [`operations/`](operations/): naming, retention, and workspace conventions.
- `generated/`: ignored reproducible views produced from tracked records and
  topology (`RESULTS.md` and `EXPERIMENTS.md`).

## Rebuild generated views

From the repository root:

```bash
python scripts/results.py
python scripts/render_tree.py
python scripts/render_out_of_box.py
```

Before adding a candidate or calling a premise new, search all durable layers:

```bash
python scripts/experiment_lookup.py "name or mechanism"
```

The command covers exact records, method-tree decisions, round archives, round
briefs, and checkpoints. Closed matches require an explicit changed premise;
exact configurations must not be repeated accidentally.

Current durable state: [Checkpoint 16](checkpoints/CHECKPOINT-16.md) records
Round 35. R34 remains the frontier at 507/560; AutoRound-200's +3 selection
result reverses on confirmation/hard65 and all paired-state residuals regress.
The next suite, [Round 36](../experiments/rounds/r36_policy_architecture_frontier/ROUND.md),
tests zero-overhead architecture grafts under temperature-one evaluation and
freezes contemporary hard benchmarks only after nomination.

The first two outputs are intentionally ignored because GPU and local machines
can regenerate them independently. The cross-domain tree is tracked because it
contains the maintained research topology.
