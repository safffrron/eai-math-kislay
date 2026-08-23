#!/usr/bin/env python3
"""Rebuild experiments/records/ from the run directories that produced them.

Records are the repository source of truth. They can also be checked or rebuilt
from a GPU machine's live `summary.json`, or from a tracked
`archived-summary.json` evidence snapshot. Live summaries are intentionally
gitignored because the same path is produced independently on the GPU machine.

This exists because it happened: before records were keyed by evaluation suite,
a `--datasets checkpoint` sweep wrote to the same filename as the earlier `gate`
sweep of the same recipe, and silently replaced a 0.950 measured on 100 problems
with a 0.905 measured on 560 different ones.

    python scripts/rebuild_records.py            # show what would change
    python scripts/rebuild_records.py --apply

Sizes cannot be recovered from a run directory -- `size_report.json` lives with
the checkpoint, which is deleted after evaluation. They are taken from the
existing record instead, so a recipe that has never been recorded at all is
reported and skipped rather than guessed at.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eaimath import ledger  # noqa: E402

RUN_RE = re.compile(r"^quant_(?P<suite>[a-z0-9-]+)_(?P<config>.+)$")


def scan_runs(experiments: Path) -> list[dict]:
    """Every quant run on disk, with the suite it was evaluated on."""
    found = []
    run_dirs = sorted(p for p in experiments.rglob("quant_*") if p.is_dir())
    for run_dir in run_dirs:
        # Prefer the live output when both exist: it is what this machine most
        # recently evaluated. Fresh clones have only the archived snapshot.
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            summary_path = run_dir / "archived-summary.json"
        if not summary_path.exists():
            continue
        match = RUN_RE.match(summary_path.parent.name)
        if not match:
            continue
        summary = json.loads(summary_path.read_text())
        suite = match["suite"]
        config = match["config"]
        found.append({
            "run_name": summary_path.parent.name,
            "suite": suite,
            "config": config,
            # Must match the key 06_quant_sweep.py writes.
            "record_key": config if suite == "gate" else f"{config}_{suite}",
            "overall": summary["overall"],
            "path": summary_path,
        })
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    existing = {r["checkpoint"]: r for r in ledger.load()}
    runs = scan_runs(args.experiments)
    if not runs:
        raise SystemExit(
            f"no quant_*/summary.json or archived-summary.json under {args.experiments}/"
        )

    repaired, created, unchanged, orphaned, ambiguous = [], [], [], [], []
    for run in runs:
        key, overall = run["record_key"], run["overall"]
        current = existing.get(key)

        # Size is not in summary.json. Fall back to any record for this recipe,
        # whichever suite it was written under -- size does not depend on the
        # benchmark, only on the recipe.
        size_source = current or existing.get(run["config"])
        if size_source is None:
            orphaned.append(run)
            continue

        if current is None:
            created.append((run, None, size_source))
            continue

        same_score = current.get("accuracy") is not None and \
            abs(current["accuracy"] - overall["accuracy"]) < 1e-9
        if same_score and current.get("suite", "gate") == run["suite"]:
            unchanged.append(run)
            continue

        # Which artefact is stale? Each record stores the run_name that wrote
        # it, and that settles it:
        #
        #   record.run_name != this directory  ->  some OTHER run wrote over this
        #       record's filename. The directory owns the key; repair from it.
        #       (The checkpoint-tier sweep writing to the gate key.)
        #
        #   record.run_name == this directory  ->  the record came from here, so
        #       a later run must have overwritten the DIRECTORY. The ledger is
        #       the survivor; do not touch it. (The g=64 sweeps, which predate
        #       variant_tag and wrote into the g=128 directories.)
        wrote_by = current.get("run_name", "")
        if wrote_by and wrote_by != run["run_name"]:
            repaired.append((run, current, size_source))
        else:
            ambiguous.append((run, current))

    print(f"scanned {len(runs)} runs, {len(existing)} existing records\n")

    for run, current, _ in repaired:
        print(f"  REPAIR  {run['record_key']:<34} {current['accuracy']:.3f} (suite "
              f"{current.get('suite', 'gate')}) -> {run['overall']['accuracy']:.3f} "
              f"(suite {run['suite']})")
    for run, _, _ in created:
        print(f"  CREATE  {run['record_key']:<34} {run['overall']['accuracy']:.3f} "
              f"(suite {run['suite']})")
    for run, current in ambiguous:
        print(f"  AMBIGUOUS  {run['record_key']:<31} ledger {current['accuracy']:.3f}  "
              f"run dir {run['overall']['accuracy']:.3f}  — NOT touched")
    for run in orphaned:
        print(f"  SKIP    {run['record_key']:<34} no size on record for this recipe")
    print(f"\n  {len(unchanged)} already correct")

    if ambiguous:
        print(
            f"\n  {len(ambiguous)} ambiguous. These are same-suite disagreements, where\n"
            "  the run directory may hold a different recipe's result rather than a\n"
            "  stale copy of this one. Resolve by hand -- check whether a `_g64` or\n"
            "  other variant record exists whose value matches the directory."
        )

    if not args.apply:
        print("\n(dry run — nothing written. Re-run with --apply)")
        return

    for run, _, size_source in repaired + created:
        ledger.record(
            run["record_key"],
            size_gb=size_source["size_gb"],
            bits_per_weight=size_source["bits_per_weight"],
            summary=run["overall"],
            notes=size_source.get("notes", ""),
            run_name=run["run_name"],
            suite=run["suite"],
        )
    print(f"\nwrote {len(repaired) + len(created)} records. "
          "Run `python scripts/results.py` to rebuild docs/generated/RESULTS.md.")


if __name__ == "__main__":
    main()
