# Current handoff — after midterm

Updated **21 October 2026**. Latest reviewed research is
[R44](../experiments/rounds/r44_prefix_recovery/ANALYSIS.md). A offline-JSD p2
improves main220→252/560 and GSM234→282/800; B parent517/560 remains more
balanced than offline-JSD509 (but GSM677→709/800); C parent525/560 remains
best overall. Current BF16 teacher528/560 is adapted short2500, not pristine.
[Round45](../experiments/rounds/r45_verified_repair/ROUND.md) is built, unmeasured:
four B/C verified-CE/witness-JSD training arms, source/embedding diagnostics,
two scaled B updates, gated token-row repair. A winner retained, not retrained.
No midterm leaderboard results or form receipts have been supplied here.

## Models and evidence

| Target | Week08 selection | Evidence |
|---|---|---|
| A / 10% | R41 hidden8, R43 `a_hidden` | R43 main230/560 (41.07%), GSM30.00%; 847,700,737B |
| B / 20% | R42 tile-weight, R43 `b_tile` | R43 main515/560 (91.96%), GSM84.88%; 1,715,523,380B |
| C / 40% | Exact Week2 R18 nested-tail | Historical R23 main91.8%, holdout60.3%; new container3,171,971,637B |

A's fresh GSM gain supports hidden8, but main ranking changes across seeds.
B tile leads the latest main panel, not every distribution: KL exchange has
stronger GSM, Week5 protect-down stronger diagnostic179. C has no R43 replay.
Read the [shortlist](planning/CANDIDATE-SHORTLIST.md) before comparing scores.

## Release boundary

Week08 code/HF paths and hashes are in
[release operations](operations/MIDSEM-SUBMISSION.md). A/B official verification
success is owner-reported. The pasted C receipt confirms unchanged official
`eval.sh`, status `PASS_OFFICIAL_RUNTIME`, exit0, size fraction0.366574 and
1/2 sample accuracy. That tiny sample is integration evidence only.

Decompression is local-only; downloading code/models and installing dependencies
requires network access or pre-provisioned files/caches. No air-gapped execution
test is claimed. All three have prospective Track2 kernel justifications;
the tested BF16 path is not a measured compressed-VRAM/speedup implementation.

**Do not mutate published CS6013/HF releases.** This repository refresh does
not republish them. Do not upload the AI-generated internal LaTeX reference as
the assessed course report.

## Next research boundary

R44 teacher matching did not improve broad B/C accuracy. R45 changes the
information supplied during learning: answer-verified witnesses, wrong-prefix
repair, correct-student anchors and full prefixes up to16k. Byte-count token
features have order collisions; diagnose embedding causality before redesign.
Read the [R45 design](../experiments/rounds/r45_verified_repair/ROUND.md).
Consult the
[current plan](planning/PLAN.md), research trees and
`python scripts/experiment_lookup.py "premise"` before designing a treatment.
Keep matched policies and physical-size accounting; closed recipes need an
explicit changed premise. R43's new code/center updates did not beat retained
models, so better calibration loss alone is not a promotion criterion.

## Workspace

- Existing Pandu `eai` stack stays unchanged. Official verification uses its
  separate scratch environment, not a research-stack upgrade.
- Keep published models, distinct shortlist, R44 parents/source, data and evidence.
  R45 additionally needs R44 B offline-JSD p2 and C uniform6 packages; do not
  apply old losing-model cleanup against these new dependencies.
- `228_cleanup_postmidterm.py` previews exact-package deduplication;
  `--drop-rejected` also lists discarded losing models and old training caches.
  Only `--apply` deletes. Read the receipt: this deliberately ends exact resume
  of rejected old experiments. It never targets R44 outputs or published paths.
- `python scripts/99_workspace_audit.py` previews safe cache/log housekeeping;
  `--apply` performs it. This housekeeping is separate from checkpoint retention.
- [Script guide](../scripts/README.md), [library map](../src/eaimath/README.md),
  [audit and server commands](operations/REPOSITORY-AUDIT-2026-10-13.md).

The previous long handoff is preserved as
[dated history](history/HANDOFF-THROUGH-MIDSEM.md), not discarded.
