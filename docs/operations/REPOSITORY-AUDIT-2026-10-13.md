# Post-midterm repository refresh — 13 October 2026

Scope: research repository only. The owner reports midterm evaluation is over;
no next round, CUDA experiment or release republishing is part of this cleanup.

## Coverage and decisions

The starting tree had **909 tracked files**, including309 script-directory
files,44 library files and58 tests. Every tracked file is read/fingerprinted by
`scripts/repository_inventory.py`; Python is AST-parsed, shell scripts get
`bash -n`, and JSON/TOML is parsed. This is file-by-file mechanical coverage,
not a claim of full semantic review or GPU execution of every historical arm.
Manual review focused on dependency chains, duplicate implementations, stale
navigation, current codecs/releases, cleanup safety and generated evidence.

| Area | Decision |
|---|---|
| Root README | Replace the46KB chronological log with a short entry point; the original remains in Git history |
| Handoff / plan | Keep current files short; preserve the previous text under `docs/history/` with rebased links |
| Experiment memory | Include analyses, failure/question reviews, research notes and historical decisions in lookup |
| R17–22 collectors | Consolidate identical prediction/binomial/pairing helpers; preserve old imports/CLIs and numerical semantics |
| Unused imports | Remove only proven unused imports; keep wildcard-consumed compatibility exports |
| Script223 | Remove abandoned, disabled C-comparison implementation; no experiment result existed |
| Empty placeholders | Remove `.gitkeep` from directories that already contain tracked files |
| Ignore rules | Remove duplicate checkpoint rule; ignore tool caches and all future round-local runtime output |
| Navigation | Add library, experiment and submission maps; mark starter examples as non-authoritative |
| Week08 status | Record pasted C success and distinguish offline execution from online provisioning |
| Research trees | Refresh current release status; preserve historical decision-time notes and results |
| Legacy size documentation | Mark old analytic/bucket denominators and vocabulary restrictions as historical, not current submission rules |

## Deliberately retained

- Every experiment record, reviewed JSON, generation excerpt, round brief,
  research tree and historical checkpoint. No scores or selection policies changed.
- Historical runner/setup paths. Later rounds dynamically import earlier scripts;
  blindly moving or deleting them would break reproduction and resumes.
- Round-specific algorithms with negative results. An unsuccessful experiment
  is still evidence, not dead code by definition.
- Separate submission wrappers. The four remaining byte-identical file groups
  are in release templates that must work independently; they are not safely
  replaced by imports from this research checkout.
- R39–43 compatibility re-exports: several apparent unused imports supply
  globals to downstream runners. New code should use explicit imports instead.
- Existing pinned research environment, sampler contracts and package formats.
  No dependency upgrade, stochastic-policy change or checkpoint conversion.

Published CS6013/HF releases are untouched. The internal AI-generated LaTeX
reference stays in this research repository and is not the assessed report.
The obsolete script and placeholders are recoverable from Git history.

## Validation

Baseline before editing: **419 tests passed**. After cleanup: **428 tests
passed**, including unchanged collector APIs/pairing behavior, lookup history,
inventory non-execution and late-round compatibility exports.
The915-file tracked inventory has **zero Python/shell/JSON/TOML check errors**;
four exact duplicate groups remain intentionally in standalone release templates.
Documentation audit: zero broken local links, misplaced root Markdown or
unknown top-level paths. Undefined-name/redefinition/unused-local lint and
Git whitespace checks pass. The updated LaTeX reference compiles successfully.
No full4B CUDA training/inference was rerun locally. Official Week08 success
comes from the earlier Pandu run, not this housekeeping test suite.

## Pandu commands

No active experiment should be running while caches are cleaned. These commands
do not delete retained models to make the working tree look smaller.

```bash
cd ~/projects/eai-math-kislay
conda activate eai
git pull
python scripts/repository_inventory.py --json-out .work/repository-inventory.json
python scripts/99_workspace_audit.py
```

After checking the printed cache/log list:

```bash
python scripts/99_workspace_audit.py --apply
git status --short
du -sh . checkpoints experiments .work
```

This removes reproducible caches and moves recognized legacy logs, **not model
checkpoints or evidence**. For a separate checkpoint-retention preview, use
`python scripts/218_cleanup_midsemester.py`. Do not apply historical cleanup
tools blindly or run `git clean -fdx`. We have no new server inventory and do
not guess which additional model candidates are disposable.

For a fresh server storage review, paste the output of:

```bash
du -h --max-depth=1 . | sort -h
du -h --max-depth=3 checkpoints .work experiments | sort -h | tail -80
git status --short --untracked-files=all
```

This is read-only. Physical disk usage can be lower than summed logical file
sizes when environments use hardlinks; use `du` rather than promising the sum
of cleanup candidates as space actually recovered.

## Pandu follow-up inventory

After the organization pass, the owner reports `du` totals of167G overall,
135G checkpoints,19G experiments and13G `.work`. The audit's logical byte
counts differ from `du`; evaluator environments can contain shared hardlinks.
Eight root GPTQ logs were moved, not deleted. The untracked R28–36 JSON files
are runtime evidence; explicit ignore rules now preserve them without Git noise.

The remaining Midsem evaluator environments are reproducible. With no
verification or experiment running, preview then apply:

```bash
python scripts/218_cleanup_midsemester.py --midsem-caches
python scripts/218_cleanup_midsemester.py --midsem-caches --apply
```

Only the exact `.work/midsem-official/compression*/evaluator/.venv` directories
are additionally eligible. Research `eai`, evaluator logs/results/receipts,
downloaded/decoded models, and every compressed package remain intact.
Reverification must recreate the removed environment (network required during
provisioning); this does not change offline model decoding/inference.
No135G checkpoint purge is authorized by a directory-size listing alone.
Several cross-round packages may duplicate payloads, but hashes and retained
source dependencies must be checked before removing or deduplicating them.
