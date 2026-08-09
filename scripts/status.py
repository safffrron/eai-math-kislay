#!/usr/bin/env python3
"""Inventory every run on disk and cross-check it against the ledger.

Answers "did everything we meant to run actually run, and does the ledger agree
with what is on disk" -- the question worth settling before pinning a
checkpoint. It reads only the filesystem, so it needs no network and no GPU.

    python scripts/status.py
    python scripts/status.py --round r07

Three failure modes it is built to catch, all of which have happened:

* a run that produced no live or archived summary (killed mid-generation)
* a run whose summary exists but has no ledger record, or whose record
  disagrees -- which is what a suite-blind record key did to the bucket C
  tie-break
* a run scored on fewer examples than its suite contains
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

# How many examples each suite should score. A run reporting fewer either used
# --limit or died partway.
EXPECTED_N = {"gate": 100, "checkpoint": 560, "holdout": 63}

# Runs whose numbers are known not to mean what they appear to mean. Keeping
# them listed here beats deleting them: the run happened, and the reason it is
# uninterpretable is itself worth remembering.
INVALID = {
    "quant_gate_m5l6a8e4_rp12_v32k":
        "vocabulary probe read the wrong JSON key — kept ~4k tokens, not 32k",
    "quant_gate_m5l6a8e4_rp12_v64k":
        "vocabulary probe read the wrong JSON key — kept ~4k tokens, not 64k",
}

# Directories under rounds/ that are not evaluation runs and have no summary.
NOT_A_RUN = {"00_model_inspection"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", default="", help="Only rounds starting with this")
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    rounds_dir = args.experiments / "rounds"
    if not rounds_dir.exists():
        raise SystemExit(
            f"no {rounds_dir}/ — run `python scripts/organize_experiments.py --apply` first"
        )

    records = {r["checkpoint"]: r for r in ledger.load()}
    seen_keys: set[str] = set()
    # Every run directory on disk, whatever it is called. Records are matched
    # back to runs through the run_name they store, not through the quant_*
    # naming convention -- baselines are written by 02_baseline_eval.py under
    # names like `bf16_recheck_rp120`, and matching on the convention alone
    # reported the baseline as having no run at all.
    seen_run_names: set[str] = set()
    problems: list[str] = []
    total = 0

    for round_dir in sorted(p for p in rounds_dir.iterdir() if p.is_dir()):
        if args.round and not round_dir.name.startswith(args.round):
            continue
        runs = sorted(p for p in round_dir.iterdir() if p.is_dir() and p.name != "logs")
        if not runs:
            continue

        print(f"\n{round_dir.name}")
        print("-" * 92)
        for run in runs:
            if run.name in NOT_A_RUN:
                print(f"  {run.name:<44} (not an eval run — skipped)")
                continue
            # Live summaries are machine-local and preferred. A fresh clone
            # validates against the tracked evidence snapshot instead.
            summary_path = run / "summary.json"
            if not summary_path.exists():
                summary_path = run / "archived-summary.json"
            if not summary_path.exists():
                print(f"  {run.name:<44} NO SUMMARY — did not finish")
                problems.append(f"{run.name}: no live or archived summary")
                continue

            total += 1
            seen_run_names.add(run.name)
            overall = json.loads(summary_path.read_text())["overall"]
            match = RUN_RE.match(run.name)
            suite = match["suite"] if match else "?"
            key = (match["config"] if suite == "gate" else f"{match['config']}_{suite}") \
                if match else None

            flags = []
            expected = EXPECTED_N.get(suite)
            if expected and overall["num_examples"] != expected:
                flags.append(f"n={overall['num_examples']} not {expected}")
                problems.append(f"{run.name}: scored {overall['num_examples']} of {expected}")
            if run.name in INVALID:
                flags.append("INVALID")
            if key:
                seen_keys.add(key)
                record = records.get(key)
                if run.name in INVALID:
                    # An invalid run SHOULD have no record. Keeping the directory
                    # while dropping the row is the point: the run happened, and
                    # why it is uninterpretable is worth remembering.
                    pass
                elif record is None:
                    flags.append("NO RECORD")
                    problems.append(f"{run.name}: no ledger record ({key})")
                # `or -1` here would turn a genuine 0.000 into -1, because 0.0 is
                # falsy -- which flagged all nine of our collapsed runs as
                # mismatches against themselves.
                elif record.get("accuracy") is None:
                    flags.append("RECORD HAS NO ACCURACY")
                    problems.append(f"{run.name}: record exists but has no accuracy")
                elif abs(record["accuracy"] - overall["accuracy"]) > 1e-9:
                    flags.append(f"RECORD SAYS {record['accuracy']:.3f}")
                    problems.append(
                        f"{run.name}: ledger says {record['accuracy']:.3f}, "
                        f"run says {overall['accuracy']:.3f}"
                    )

            print(
                f"  {run.name:<44}{suite:<11}"
                f"n={overall['num_examples']:>4}  acc={overall['accuracy']:.3f}  "
                f"trunc={overall['truncation_rate']:.3f}  {' '.join(flags)}"
            )
            if run.name in INVALID:
                print(f"  {'':<44}   ^ {INVALID[run.name]}")

    orphans = sorted(
        key for key, record in records.items()
        if key not in seen_keys and record.get("run_name") not in seen_run_names
    )

    print(f"\n{'=' * 92}")
    print(f"{total} scored runs on disk, {len(records)} ledger records")
    if orphans:
        # These are UNVERIFIABLE, not merely absent: nothing on this machine can
        # confirm the number. The bf16 reference sat here for weeks claiming
        # 0.950 while the only runs at that setting said 0.820 and 0.900, and
        # the per-run cross-check above could not see it. Treat with suspicion,
        # not as routine.
        print(f"\n{len(orphans)} records with NO run directory — unverifiable here")
        for key in orphans:
            marker = "  <- THIS IS THE BASELINE" if key == ledger.BASELINE else ""
            print(f"    {key}{marker}")
        if ledger.BASELINE in orphans:
            problems.append(
                f"the baseline record ({ledger.BASELINE}) has no run directory — "
                "every result is quoted against a number nothing can reproduce"
            )

    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for line in problems:
            print(f"    {line}")
        print("\n  ledger disagreements are usually fixable: "
              "python scripts/rebuild_records.py")
    else:
        print("\nno problems: every run finished, was scored, and matches the ledger.")


if __name__ == "__main__":
    main()
