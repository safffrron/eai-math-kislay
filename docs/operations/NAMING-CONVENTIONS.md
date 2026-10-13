# Workspace naming and retention

This is the canonical layout from Round 15 onward. Rounds 0--14 are historical
evidence: their tracked directory names and retained checkpoint names are not
bulk-renamed, because scripts, records, and checkpoint sidecars refer to them.

## Canonical layout

```text
docs/
  README.md
  HANDOFF.md
  checkpoints/
    CHECKPOINT-N.md
  weekly/
    WEEKLY-CHECKPOINT-N.md
  planning/
  research/
  operations/
  history/                   # dated, superseded long plans/handoffs
  generated/                 # ignored, rebuilt from tracked sources

experiments/
  rounds/
    r15_<theme>/
      ROUND.md
      logs/
        runner.log
        <run_id>__shard-1-of-2__gpu-2.log
      <run_id>/
        summary.json
        generations.jsonl
  records/
    <stable_record_id>.json
  adhoc/
    logs/
  weekly/
    week02/

checkpoints/
  r15/
    <candidate>/
      source/
      calibrated/
      restored/
    artifacts/

.work/
  r15/
    <tool_or_dependency>/
```

Generated logs, generations, checkpoints, and `.work/` are ignored. Durable
evidence is a tracked record JSON, `archived-summary.json`, `ROUND.md`, or weekly
manifest—not a raw log or expanded model.

Collectors running on Pandu must write machine evidence as `live-*.json`
(normally `live-archive.json`). Only the reviewed local analysis may create the
tracked `archived-summary.json`. This prevents a generated untracked file from
blocking the later pull that delivers its reviewed freeze.

The repository root contains only entry points and project configuration. New
human-authored Markdown belongs in the matching `docs/` category; a round's
implementation notes stay beside that round as `experiments/rounds/rNN_*/ROUND.md`.
Do not add new checkpoint, weekly, plan, or research Markdown files at root.

## Names

- Round directory: `rNN_<lower_snake_case_theme>`.
- Run ID: `<candidate>_<tier>[_nNN]_t<token_cap>_rp<penalty>`.
- Checkpoint candidate: lower snake case below `checkpoints/rNN/`; the path
  provides the round, so do not repeat `rNN_` in every child.
- Artifact: descriptive lower snake case with its real extension (`.pt`,
  `.ptz`, or a directory); sidecars append `.json` and `.keep_ids.json`.
- Shard log: `<run_id>__shard-<one_based>-of-<count>__gpu-<physical_id>.log`.
- Weekly material: `experiments/weekly/weekNN/` and submission paths prescribed
  by the course, which override this internal convention.
- Generated documentation: `docs/generated/<UPPERCASE_NAME>.md`; generators
  must create the directory and the output stays ignored.

Do not use spaces, uppercase category letters, `latest`, `new`, `final_final`,
or timestamps as identity. A resumable experiment needs one stable name; status
belongs in its summary or manifest.

## Retention

Post-midterm housekeeping: `python scripts/repository_inventory.py` audits
every tracked file without running experiments; `python scripts/99_workspace_audit.py`
previews machine-local caches and legacy logs. Add `--apply` only to the latter
after inspecting its list. Neither command removes model checkpoints.
Current entry points are in [the script guide](../../scripts/README.md).

- Keep compressed submission artifacts, their sidecars, selected training or
  calibration sources, sensitivity caches needed by the next round, records,
  and manifests.
- Rebuild expanded BF16 restores, rejected candidates, merge shards, and tool
  caches when needed.
- Raw logs live with their round. Once a checkpoint is recorded, logs may be
  archived; they are diagnostic evidence, not the source of truth.
- The Round-27 reset archives ignored historical evidence as verified
  `experiments/log-archives/pre-round27-reset/<round>.tar.gz` bundles before
  removing the original ignored paths. Archive hashes and source byte counts
  are recorded in `.work/r27/cleanup-receipt.json`.
- Direct one-off `run_sharded.sh` calls without a round use
  `experiments/adhoc/logs/`; promoted work must move into a named round.
- GPTQModel's automatic root `logs/gptq_log_*.log` files are legacy one-off
  diagnostics. `scripts/99_workspace_audit.py --apply` relocates only that exact
  pattern to `experiments/adhoc/logs/gptqmodel_legacy/`.
- Cleanup and organization commands must default to dry-run, use explicit
  allow-lists or exact direct children, and never rename unknown checkpoint
  paths automatically.

## Historical exceptions

`r06_bucketC`, `r07_bucketB_decoding`, `.round11`--`.round14`, and the existing
flat checkpoint names predate this convention. They remain valid historical
identifiers. `scripts/46_workspace_hygiene.py` reports them but intentionally
does not rewrite them.
