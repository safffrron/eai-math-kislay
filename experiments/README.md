# Experiment evidence

- `rounds/rNN_*/ROUND.md`: design and commands at that point in history.
- `ANALYSIS.md`, `FAILURE-REVIEW.md`, `reviewed-*.json`, `archived-summary.json`:
  reviewed, durable evidence. Preserve scores, IDs and population caveats.
- `records/`: older per-checkpoint ledger rows used by results/tree generators.
- `weekly/`: historical release bake-offs and immutable decisions.
- Ignored `runtime/`, logs, generations and live summaries: GPU-server outputs,
  not files to commit at paths a server runner also writes.

Start at the [last completed review (R51)](rounds/r51_dense_contest/ANALYSIS.md)
and the [active R52 design](rounds/r52_final_frontier/ROUND.md), or search with
`python scripts/experiment_lookup.py "method"`. Latest candidate comparisons
are in the [shortlist](../docs/planning/CANDIDATE-SHORTLIST.md), not a single
ranking assembled across incompatible samplers or benchmark populations.

No reviewed evidence is deleted by the post-midterm cleanup. Do not rerun old
rounds just to rebuild a documentation view, especially after training-state
retention cleanup.
