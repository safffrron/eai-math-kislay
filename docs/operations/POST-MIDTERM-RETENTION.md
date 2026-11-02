# Post-midterm lean checkpoint retention

## Current: after R48, before/resuming R49 (2 November 2026)

Pandu now reports244G checkpoints, of which104G is R48. Do not delete whole
round directories. Use the new scope-specific entry point:

```bash
cd ~/projects/eai-math-kislay
git pull
python scripts/264_cleanup_after48.py
python scripts/264_cleanup_after48.py --drop-rejected
```

Both commands are previews. **R49 can keep running** with this audited concurrent
mode, in a second terminal:

```bash
python scripts/264_cleanup_after48.py --drop-rejected --while-round49
python scripts/264_cleanup_after48.py --drop-rejected --while-round49 --apply
```

This command uses Python/`ps`; `rg` is not needed. Concurrent mode holds only
R44–48 runner locks, never R49's lock. It allows R49 processes and their vLLM
descendants (identified through parent PIDs), but rejects old workers, explicit
consumers of deletion targets and unclassified vLLM processes. It never sends
signals, changes GPU allocations, modifies experiment code or changes kept
packages' bytes/mtimes. Disk hashing/deletion can temporarily compete for I/O;
it requires no GPU and doesn't guarantee zero slowdown. Do not manually start
an old standalone builder during cleanup. Without `--while-round49`, apply
retains the original idle-worker requirement. No research restart is needed.

| Policy | Exact scope | Approximate saving from supplied inventory |
|---|---|---|
| Default | R48`downloads/nota`, `downloads/quasar`, `sources/quasar`, `hessians/quasar` |32GiB |
| Additional `--drop-rejected` |13 R48 losing weights;10 R47 intermediate/CE weights; R47`learning/` |37.18GiB reviewed weights plus about2.7GiB training state |

Default retains every standalone experiment package. Nota/QUASAR C package
hashes must match reviewed evidence before deleting their downloaded/expanded
source caches. Downloaded author weights can be fetched again using pinned
revisions; expanded sources and QUASAR Hessians require regeneration.

Optional R48 deletions are exactly: `hqq_a_binary`, `hqq_a_mixed`,
`sinq_a_mixed`, `hqq_a_quasar`, `qtip_a_quasar`, `hqq_b`, `sinq_b`,
`hqq_b_g64`, `sinq_b_g64`, `hqq_b_gdn4`, `sinq_b_gdn4`, `hqq_b_quasar`,
`sinq_b_quasar`. These failed A or poor B endpoints are not nominated R49 inputs.
Optional R47 deletions are waves1/2 of `b_ce`, `b_rl`, `c_ce`, `c_rl`, plus
`b_ce_w3` and `c_ce_w3`. Keep both final RL models. This closes obsolete
intermediate/CE payloads, **not** the research evidence or the method family.

Keep all submissions and every unlisted model, including all R44–46 packages,
every R48 C candidate, QTIP/GPTQ/GPTAQ B controls and `qtip_a_mlp1_gdn2`.
R49 specifically needs R14, R43`b_tile`, R44`a_offline_jsd_p2`/`c_uniform6`,
R48`qtip_b`/`qtip_c`/`hqq_c_w6e4`/`gptaq_c`/`qtip_a_mlp1_gdn2`, the entire
R48`hessians/short2500` cache, `.work/r48` vendor/setup state and historical data.
No R49 output is a deletion candidate. All data, generations, failure examples,
receipts and evaluation records remain. Package pruning unlinks only
`model.safetensors`, keeping its adjacent JSON metadata. Unknown names stay.

All eligible package identities are checked against frozen reviewed receipts;
on apply their full hashes are checked before deletion starts. Missing required
parents, hash mismatches, symlinks and incomplete R48 evidence abort cleanup.
Deletion receipts and small cache JSON files are retained under`.work/retention/`.
**No trash copy. Optional losing weights are permanently discarded; rerunning
training is not guaranteed to regenerate the same weights.** R47/R48 historical
resume is deliberately no longer preserved after pruning. Logical totals may
differ from actual disk savings because of hardlinks/filesystem allocation.

## Historical: after midterm, before R44

13 October2026. Pandu inventory:155G repo,135G checkpoints,19G experiment
evidence after deleting evaluator environments. **135G is not a requirement
for the next run.** Previous cleanup intentionally kept every learned candidate.
Large remaining consumers are old raw exports, repeated packaged parents,
rejected candidates, activation caches and obsolete optimizer states.

New entry point: `python scripts/228_cleanup_postmidterm.py` (preview).

- Default removes raw exports only with exact-package receipts and matching
  source/package hashes; duplicate packages require decoded payload **and
  runtime asset equality** on apply. Nonidentical copies remain.
- `--drop-rejected` additionally discards a finite explicit list of losing
  R34–43 weights and R35/R37/R39 capture/training caches. It does not guess from
  filename ages or recursively wipe round directories. Cache JSON metadata is
  archived in the deletion receipt; model/evaluation reports stay in place.
- Keep R14 source, all published package paths, Week08 A/B/C, distinct R41/R43
  shortlisted alternatives, R13/R18, other unlisted artifacts, all training
  data and experiment generations/failures. Never target R44 outputs.

Run before starting R44, with research/evaluation workers stopped:

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
python scripts/228_cleanup_postmidterm.py --drop-rejected
```

Read the exact paths; then, if accepting that retention choice:

```bash
python scripts/228_cleanup_postmidterm.py --drop-rejected --apply
du -sh . checkpoints
```

No trash backup is kept (that would not reclaim space). A row with a replacement
retains equivalent learned payload, but not necessarily the original raw-file
serialization or optimizer state. Rejected weights without a replacement are
**deliberately discarded**; regenerating them requires recomputation and is not
guaranteed byte-identical. Do not blindly resume historical rounds after this.
The new R44 inputs and published packages are retained and hash-checked.

Printed totals are logical bytes, not guaranteed `du` reduction; hardlinks and
nonidentical duplicate checks can change the realized saving. It is intentionally
not a promise to reduce the whole research history to only three models.
The19G experiments directory is evidence, not disposable checkpoint clutter.

After successful R44, its runner evicts decoded copies and optimizer state,
retaining every compressed endpoint and evaluation. Failed runs retain resumes.
Old cleanup218 assumes the entire R43 roster survives: use228 after pruning
that roster; do not interpret218's missing-package warning as model corruption.
