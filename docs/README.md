# Documentation guide

**Current as of 17 November 2026:**
[Round51 is reviewed](../experiments/rounds/r51_dense_contest/ANALYSIS.md), with
no clear new frontier. Final submission is Track1, A10%/B20% only, due 23 November;
HMMT-level reasoning drives selection. The new
[literature-gap audit](research/LITERATURE-GAP-AUDIT-2026-11-12.md) records missed
mechanisms, research-process corrections and deadline-aware priorities.

## Read first

| Question | Record |
|---|---|
| Where are we now? | [Current handoff](HANDOFF.md) |
| Which model is strongest under each policy? | [Candidate shortlist](planning/CANDIDATE-SHORTLIST.md) |
| What did the last round teach us? | [R51 analysis and failures](../experiments/rounds/r51_dense_contest/ANALYSIS.md) |
| What was packaged for midterm? | [Week08 release operations](operations/MIDSEM-SUBMISSION.md) |
| What do we research next? | [Current plan](planning/PLAN.md) |
| What can I safely clean? | [Post-midterm retention](operations/POST-MIDTERM-RETENTION.md), [naming/retention](operations/NAMING-CONVENTIONS.md) |
| What changed in the refresh? | [Repository audit](operations/REPOSITORY-AUDIT-2026-10-13.md) |

## Durable research memory

- [November 12 literature-gap audit](research/LITERATURE-GAP-AUDIT-2026-11-12.md):
  missed methods, exact coverage distinctions and prioritized A/B hypotheses.
- [Final A/B literature audit](research/FINAL-AB-LITERATURE-AUDIT-2026-11-05.md):
  published-method gaps, release caveats and deadline-aware priorities.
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
