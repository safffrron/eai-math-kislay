# Script index

Scripts remain in one flat directory because round runners, checkpoint records,
submission packages, and server resume commands refer to these stable paths.
Moving historical entry points into subdirectories would create compatibility
risk without improving experimental evidence.

## Families

- `00_`–`46_`: shared evaluation/compression primitives, rounds 0–14, Week 1,
  and legacy workspace hygiene.
- `47_`–`72_`: rounds 15–23, Week-2 packaging, validation, and cleanup.
- `73_`–`93_`: known-space closure in rounds 24–26.
- `94_`–`98_`: Round-27 reset, immutable provenance, runtime smoke testing,
  comparisons, and collection.
- `99_workspace_audit.py`: current read-only repository/server audit; add
  `--apply` only after reviewing its exact safe-clutter list.
- `100_`–`126_`: Rounds 28–32 global-frontier, structural-recovery,
  on-policy-distillation, reliability, and failure-inspection pipelines.
- `127_`–`131_`: Round-33 verifier-grounded preferences, training, replay
  comparison, promotion, and evidence collection. Checkpoint 15 documents its
  one-pair training-split failure; these are not validated preference recipes.
- `132_`–`138_`: Round-34 module-precision plans, explicit resolved-HF-weight
  denominator audit, deterministic promotion, paired evidence collection,
  exact packed-layout/runtime checks, and validated CPU-only finalization.
  After the report-stage interruption, use `./scripts/run_round34.sh --finalize-only`
  to finish without GPU initialization or re-evaluation.
- `139_`–`151_`: Rounds 35–36 paired-state capture, architecture grafting,
  policy-matched evaluation, and dry-run-first cleanup of the superseded
  Round 27–33 checkpoint payloads. The cleanup is allow-listed and does not
  touch any live Round-36 input or output.
- `setup_roundNN.sh`, `run_roundNN.sh`: resumable per-round server entry points.
- `152_`–`160_`: Round-37 full-prefix recovery and physical/native-Qwen checks.
- `161_`–`167_`: Round-38 learned representations, verified repair and evidence.
- `168_`–`175_`: Round-39 read-only verifier audit, frozen data, longer-horizon
  A continuation, later-prefix B repair, physical runner, evidence and tiny smoke.
- `176_cleanup_completed_training.py`: dry-run-first cleanup of completed
  R34–38 restores/quantization intermediates and R38 latent training snapshots.
  Retains all packed candidates, adapters, source data/evidence and all R39
  paths. Requires validated final R38 exports before applying; old training
  must not be active. Lightweight JSON metadata is archived in `.work/retention/`.
- `render_*.py`, `results.py`: documentation views derived from tracked sources.
- Unnumbered compatibility tools (`run_sharded.sh`, `fix_g64_dirs.py`, and
  similar files) predate the numbered pipeline and retain their names.

## Rule for new scripts

Use the next unused numeric prefix for an ordered pipeline stage. A new round's
setup and runner use `setup_roundNN.sh` and `run_roundNN.sh`; do not encode
timestamps, GPU IDs, or words such as `latest` and `final_final` into filenames.
Historical scripts are not renamed after their command has been given to the
GPU server.
