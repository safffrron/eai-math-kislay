# Experiment evidence

- `rounds/rNN_*/ROUND.md`: design and commands at that point in history.
- `ANALYSIS.md`, `FAILURE-REVIEW.md`, `reviewed-*.json`, `archived-summary.json`:
  reviewed, durable evidence. Preserve scores, IDs and population caveats.
- `records/`: older per-checkpoint ledger rows used by results/tree generators.
- `weekly/`: historical release bake-offs and immutable decisions.
- Ignored `runtime/`, logs, generations and live summaries: GPU-server outputs,
  not files to commit at paths a server runner also writes.

Start at [R45 analysis](rounds/r45_verified_repair/ANALYSIS.md) and the
[R46 design](rounds/r46_verified_continuations/ROUND.md), or search with
`python scripts/experiment_lookup.py "method"`. Latest candidate comparisons
are in the [shortlist](../docs/planning/CANDIDATE-SHORTLIST.md), not a single
ranking assembled across incompatible samplers or benchmark populations.

No reviewed evidence is deleted by the post-midterm cleanup. Do not rerun old
rounds just to rebuild a documentation view, especially after training-state
retention cleanup.
