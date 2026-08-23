#!/usr/bin/env python3
"""Relabel the four run directories that hold g=64 results under g=128 names.

The group-size-64 sweep ran before `variant_tag` existed, so each of its runs
wrote into the directory of the g=128 run with the same recipe -- overwriting
those generations and leaving four `_g64` ledger records with no directory of
their own. The ledger was corrected at the time; the directories never were.

This renames them, and it verifies before it moves anything: a directory is only
touched when its accuracy matches the `_g64` record exactly and differs from the
unsuffixed one. Four `mv` commands would do the same thing without checking, and
a wrong one silently destroys the association between a run and its result.

    python scripts/fix_g64_dirs.py          # show the plan
    python scripts/fix_g64_dirs.py --apply

The g=128 generations are gone -- overwritten in place, before any of this was
noticed. Their *results* survive in the ledger, which is what the tree and
docs/generated/RESULTS.md are built from, so nothing downstream is affected.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eaimath import ledger  # noqa: E402

# recipe -> (round it belongs in). All four were run in the same sweep.
AFFECTED = ["m4l8a16e4", "m4l8a8e4", "m4l8a8e8", "m4l6a8e4"]
DESTINATION_ROUND = "r04_penalty"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    records = {r["checkpoint"]: r for r in ledger.load()}
    rounds = args.experiments / "rounds"
    planned, skipped = [], []

    for recipe in AFFECTED:
        matches = list(rounds.glob(f"*/quant_gate_{recipe}"))
        if not matches:
            skipped.append((recipe, "no unsuffixed directory here"))
            continue
        source = matches[0]

        summary_path = source / "summary.json"
        if not summary_path.exists():
            skipped.append((recipe, "directory has no summary.json"))
            continue
        found = json.loads(summary_path.read_text())["overall"]["accuracy"]

        g64 = records.get(f"{recipe}_g64")
        plain = records.get(recipe)
        if g64 is None:
            skipped.append((recipe, "no _g64 record to match against"))
            continue
        if abs(g64["accuracy"] - found) > 1e-9:
            skipped.append((
                recipe,
                f"directory says {found:.3f}, _g64 record says {g64['accuracy']:.3f} "
                "— not the case this fixes",
            ))
            continue
        if plain is not None and abs(plain["accuracy"] - found) < 1e-9:
            skipped.append((recipe, "directory already agrees with the g=128 record"))
            continue

        planned.append((source, rounds / DESTINATION_ROUND / f"quant_gate_{recipe}_g64",
                        found, plain["accuracy"] if plain else None))

    for source, destination, found, plain_acc in planned:
        plain_str = f"{plain_acc:.3f}" if plain_acc is not None else "—"
        print(f"  {source}  (acc {found:.3f}, ledger g128 says {plain_str})")
        print(f"    -> {destination}")
        if args.apply:
            destination.parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(["git", "mv", str(source), str(destination)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                shutil.move(str(source), str(destination))

    for recipe, why in skipped:
        print(f"  SKIP {recipe}: {why}")

    if not planned:
        print("\nnothing to do.")
    elif args.apply:
        print(f"\nmoved {len(planned)}. Re-run `python scripts/status.py` to confirm.")
    else:
        print(f"\n(dry run — {len(planned)} would move. Re-run with --apply)")


if __name__ == "__main__":
    main()
