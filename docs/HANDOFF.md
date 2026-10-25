# Current handoff — after midterm

Updated **25 October 2026**. Latest review is
[R46](../experiments/rounds/r46_verified_continuations/ANALYSIS.md): no robust
broad frontier. B matched CE improves contest68→76/126 but loses2main/6GSM;
repair CE does not beat matched CE. C early CE removes18contest truncations
but gains only2correct responses and loses6GSM. Retain C uniform6 and
C witness-JSD as useful contenders. Source-label and checker defects were
independently identified; historical scores remain unchanged.

[R47](../experiments/rounds/r47_outcome_learning/ROUND.md) is built, unmeasured:
B tile/C uniform6 each receive numeric outcome RL and matched-question CE,
three physical policy refreshes,12exports,91stages. Fresh official MATH/GSM
TRAIN pools,18,432rollout attempts maximum, a new withheld256question final
panel. No new quantizer or A retraining; no algorithmic novelty or score claim.
Resume keeps completed rollout batches, optimizer progress and decoded caches.

Next [R48](../experiments/rounds/r48_canonical_frontier/ROUND.md) has an **initial
12-configuration tranche built, unmeasured**: GPTQ/GPTAQ/HQQ/SINQ B/C,
two HQQ A rate probes and two finer-group B probes, plus three incumbent replays.
Its larger56-slot campaign (40breadth,12depth,4source recompressions) is incomplete.
The [coverage audit](research/PTQ-COVERAGE-AUDIT-2026-10-25.md) distinguishes
real upstream algorithms from our earlier proxies. QTIP/YAQA/EXL3, faithful
AQLM/PV and several scalar PTQs remain unmeasured here. Fast B/C comparisons
come first; full-parameter training and learned A representations are deeper
work. Do not stop R47 or present proposal slots as completed experiments.
R48 uses isolated paths, pinned upstream HQQ/SINQ numerical cores, physical
offline exports and batch-level evaluation resume. `--control` can add reviewed
R47 packages later. Setup leaves eai unchanged. See its ROUND.md for commands,
build/test limitations and the remaining unimplemented methods.

### Historical R45→46 transition

The prior reviewed research was
[R45](../experiments/rounds/r45_verified_repair/ANALYSIS.md): B scale50 loses
main508→503/560 but gains GSM681→694/800; C uniform6 gains522→525/560 and
741→753/800. Neither establishes a robust all-panel frontier. C's R44/R45
ranking reverses. Keep both parents and useful challengers, not just nominees.
A remains R44 offline-JSD p2:252/560 and282/800, not replayed in R45.
The short2500 BF16 teacher scores523/560 in R45; it is adapted, not pristine.
[Round46](../experiments/rounds/r46_verified_continuations/ROUND.md) was built to
fully confirm B verified-CE/C witness-JSD, recover the early C CE
step, and compare verified continuations with matched canonical-solution CE.
Seven challengers, three controls,68 stages. No A retraining this round.
R46 restoration now runs inside each independent worker before its GPU command:
parallel lossless CPU decode, unchanged tensor math, cached decoded copies and
per-parent locks. This removes the serial multi-model restore barrier, not the
initial CPU/disk work or the need for shared-server GPU reservations.
No midterm leaderboard results or form receipts have been supplied here.

## Models and evidence

| Target | Week08 selection | Evidence |
|---|---|---|
| A / 10% | R41 hidden8, R43 `a_hidden` | R43 main230/560 (41.07%), GSM30.00%; 847,700,737B |
| B / 20% | R42 tile-weight, R43 `b_tile` | R43 main515/560 (91.96%), GSM84.88%; 1,715,523,380B |
| C / 40% | Exact Week2 R18 nested-tail | Historical R23 main91.8%, holdout60.3%; new container3,171,971,637B |

A's fresh GSM gain supports hidden8, but main ranking changes across seeds.
B tile leads the historical R43 main panel, not every distribution: KL exchange has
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

R45's full embedding swap failed its causal screen; do not expand that branch
unchanged. C reference CE overfits after step256. A tie-break excluded strong
B/C treatments from confirmation, so R46 confirms every eligible challenger.
R45 witness-JSD did not verify actual teacher repairs. R46 generates and checks
continuations of real failed attempts; wrong-prefix tokens receive no CE loss.
Canonical/continuation arms use the same accepted questions and preservation
anchors. Fewer than64 accepted training questions rejects a pair explicitly.
R46 is now measured: continuation CE did not beat matched canonical CE;
C pairs were skipped for insufficient yield. The [R47 design](../experiments/rounds/r47_outcome_learning/ROUND.md)
changes the learning signal to real sampled outcome gradients, broadens direct
token supervision and avoids nonunique symbolic-construction rewards.
Consult the
[current plan](planning/PLAN.md), research trees and
`python scripts/experiment_lookup.py "premise"` before designing a treatment.
Keep matched policies and physical-size accounting; closed recipes need an
explicit changed premise. R43's new code/center updates did not beat retained
models, so better calibration loss alone is not a promotion criterion.

## Workspace

- Existing Pandu `eai` stack stays unchanged. Official verification uses its
  separate scratch environment, not a research-stack upgrade.
- Keep published models, distinct shortlist, parents/source, data and evidence.
  R46 needs R45 B verified-CE/C witness-JSD, R44 C uniform6, R43 B tile,
  midsem C tail, short2500 source, frozen data/r45 and raw R45 evaluation runs.
  Do not apply older losing-model cleanup against these dependencies.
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
