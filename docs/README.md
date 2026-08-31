# Project documentation

This directory contains durable human-readable project state. Raw logs,
generations, expanded restores, and model artifacts remain machine-local; a
tracked `ROUND.md`, `archived-summary.json`, checkpoint, or weekly freeze is the
source of truth.

## Navigation

- [`HANDOFF.md`](HANDOFF.md): current factual handoff and retained frontier.
- [`checkpoints/`](checkpoints/): frozen research checkpoints 1–15.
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

Current durable state: [Checkpoint 15](checkpoints/CHECKPOINT-15.md) records
Round 33's deterministic replay success and invalid one-pair preference test.
[Round 34](../experiments/rounds/r34_resolved_precision/ROUND.md) records the
eight-arm physical suite: `mlp4_v24k` reaches 507/560 vs R13's 493/560, and
34/60 vs 29/60 at 65k. This is a provisional expanded-budget candidate;
independent confirmation and official denominator acceptance remain open.
GPU work finished; CPU collection/cleanup is pending and needs no GPU rerun.
The next suite, [Round 35](../experiments/rounds/r35_paired_state_frontier/ROUND.md),
is built but unrun: nine challengers, all-valid n=560 evaluation, and a separate
project-disjoint confirmation stage. There is no new measured frontier yet.

The first two outputs are intentionally ignored because GPU and local machines
can regenerate them independently. The cross-domain tree is tracked because it
contains the maintained research topology.
