# Current handoff — after midterm

Updated **13 October 2026**. The owner reports midterm evaluation is over.
Latest completed research is [R43](../experiments/rounds/r43_accepted_discrete/ANALYSIS.md).
[Round44](../experiments/rounds/r44_prefix_recovery/ROUND.md) is built, not measured:
12 physically charged recovery paths across A/B/C plus uniform6-bit C.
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

The owner explicitly reopened C alongside A/B. R44 compares reference, frozen
student and refreshed student prefixes, with JSD/reverse-KL controls over frozen
compressed parents. Read the [research rationale](research/ROUND44-PREFIX-RECOVERY.md).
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
