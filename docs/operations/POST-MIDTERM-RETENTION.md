# Post-midterm lean checkpoint retention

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
