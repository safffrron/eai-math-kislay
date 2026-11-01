# Documentation guide

**Current as of2 November2026:** [Round48 reviewed](../experiments/rounds/r48_canonical_frontier/ANALYSIS.md):
QTIP advances B, C has complementary winners, new A recipes fail.
[Round49](../experiments/rounds/r49_precision_recovery/ROUND.md) is built but
unmeasured:16 precision/recovery configurations and7 controls. Professor's
user-supplied midterm email reports B.40/C.48; the user's A score is not listed.
The [coverage audit](research/PTQ-COVERAGE-AUDIT-2026-10-25.md) still identifies
published methods not faithfully tested here; QTIP's R48 status is now measured.

## Read first

| Question | Record |
|---|---|
| Where are we now? | [Current handoff](HANDOFF.md) |
| Which model is strongest under each policy? | [Candidate shortlist](planning/CANDIDATE-SHORTLIST.md) |
| What did the last round teach us? | [R48 analysis and failures](../experiments/rounds/r48_canonical_frontier/ANALYSIS.md) |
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
