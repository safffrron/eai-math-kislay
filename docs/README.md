# Documentation guide

**Current as of 25 October 2026:** research reviewed through
[Round46](../experiments/rounds/r46_verified_continuations/ANALYSIS.md);
[Round47](../experiments/rounds/r47_outcome_learning/ROUND.md) is built but not measured.
[Round48](../experiments/rounds/r48_canonical_frontier/ROUND.md) has its first12
configurations built but unmeasured; the larger campaign remains incomplete;
the [coverage audit](research/PTQ-COVERAGE-AUDIT-2026-10-25.md) identifies
published methods not faithfully tested here.
No new midterm leaderboard scores have been supplied.

## Read first

| Question | Record |
|---|---|
| Where are we now? | [Current handoff](HANDOFF.md) |
| Which model is strongest under each policy? | [Candidate shortlist](planning/CANDIDATE-SHORTLIST.md) |
| What did the last round teach us? | [R46 analysis and failures](../experiments/rounds/r46_verified_continuations/ANALYSIS.md) |
| What was packaged for midterm? | [Week08 release operations](operations/MIDSEM-SUBMISSION.md) |
| What do we research next? | [Current plan](planning/PLAN.md) |
| What can I safely clean? | [Post-midterm retention](operations/POST-MIDTERM-RETENTION.md), [naming/retention](operations/NAMING-CONVENTIONS.md) |
| What changed in the refresh? | [Repository audit](operations/REPOSITORY-AUDIT-2026-10-13.md) |

## Durable research memory

- [Technique retrospective](research/TECHNIQUE-RETROSPECTIVE.md) and
  [post-R40 global review](research/POST-R40-GLOBAL-RETROSPECTIVE.md).
- [Cross-domain idea tree](research/out-of-the-box.md); the main experiment
  topology is maintained in [its generator](../scripts/render_tree.py).
- [Architecture note](research/QWEN35-ROUND36-ARCHITECTURE-NOTE.md).
- [Round records](../experiments/rounds/), [research surveys](research/),
  [checkpoints](checkpoints/) and [weekly freezes](weekly/).
- [Historical handoff](history/HANDOFF-THROUGH-MIDSEM.md) and
  [historical plan](history/PLAN-THROUGH-MIDSEM.md). Their old “next” and
  “pending” statements are dated history, not current instructions.
- [Internal LaTeX explanation](research/MIDSEM-TECHNICAL-REFERENCE.tex):
  AI-generated learning material, **not the assessed no-AI report**.

## Find prior experiments and rebuild views

```bash
python scripts/experiment_lookup.py "method or candidate"
python scripts/results.py
python scripts/render_tree.py
```

The views in `docs/generated/` are ignored and reproducible. They mainly
summarize legacy result records; use the shortlist and reviewed round evidence
for current rankings. `render_out_of_box.py` regenerates the tracked
cross-domain tree—review its diff before committing.

Never mix evaluation eras, overwrite raw evidence to improve a score, or
treat a small official integration sample as a hidden-benchmark result.
