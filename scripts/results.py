#!/usr/bin/env python3
"""Rebuild and print RESULTS.md from the per-checkpoint records.

RESULTS.md is a build artifact, not a tracked file — it is fully derived from the
one-file-per-checkpoint records under `experiments/records/`. Keeping it out of
git is what stops it conflicting every time two machines both have results.

    python scripts/results.py              # rebuild and print
    python scripts/results.py --frontier   # just the size/accuracy frontier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eaimath import buckets, ledger  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", action="store_true", help="Only the frontier")
    args = parser.parse_args()

    rows = ledger.load()
    path = ledger.write_results_md()

    if not args.frontier:
        print(ledger.render(rows))
    print(f"wrote {path}  ({len(rows)} checkpoints)")

    # Never rank across evaluation tiers: gate is n=100 and checkpoint is n=560,
    # so the numbers are not comparable and the larger one is not "better".
    suites = sorted({r.get("suite", "gate") for r in rows})
    for suite in suites:
        print(f"\nBEST PER BUCKET — {suite} tier "
              "(ceiling is the target — under-shooting earns nothing)")
        print("-" * 72)
        _report_buckets([r for r in rows if r.get("suite", "gate") == suite])


def _report_buckets(rows) -> None:
    for bucket in buckets.BUCKETS:
        inside = [
            r for r in rows
            if r.get("accuracy") is not None
            and bucket.low_gb < (r["size_gb"] or 0) <= bucket.high_gb
        ]
        label = f"  {bucket.name}  ({bucket.low_gb:.2f}-{bucket.high_gb:.2f} GB)"
        if not inside:
            print(f"{label}   EMPTY")
            continue
        top = max(r["accuracy"] for r in inside)
        # Ties matter: the band scores accuracy only, so among equal scores the
        # smallest is strictly safer -- it survives a stricter reading of "size".
        tied = sorted((r for r in inside if r["accuracy"] == top),
                      key=lambda r: r["size_gb"])
        best = tied[0]
        slack = bucket.high_gb - best["size_gb"]
        note = f"  [{slack:.2f} GB unspent]" if slack > 0.15 else ""
        print(
            f"{label}   {best['checkpoint']:<18}"
            f"{best['size_gb']:>6.2f} GB  acc {best['accuracy']:.3f}{note}"
        )
        for other in tied[1:]:
            print(
                f"{'':<{len(label)}}   {other['checkpoint']:<18}"
                f"{other['size_gb']:>6.2f} GB  acc {other['accuracy']:.3f}"
                f"  [ties — {other['size_gb'] - best['size_gb']:+.2f} GB for nothing]"
            )


if __name__ == "__main__":
    main()
