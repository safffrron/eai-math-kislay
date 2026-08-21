#!/usr/bin/env python3
"""Freeze at most one promoted Round-24 family per compression band."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FAMILIES = (
    "twla",
    "nanoquant",
    "kronq",
    "trellis",
    "externd",
    "recurrent",
    "predictive",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        existing = json.loads(args.out.read_text())
        print(json.dumps(existing, indent=2))
        return
    rows = []
    for order, family in enumerate(FAMILIES):
        path = args.reports / f"{family}.json"
        if not path.is_file():
            raise SystemExit(f"missing family screen: {path}")
        row = json.loads(path.read_text())
        if row.get("format") != "eaimath-r24-family-screen-v1":
            raise SystemExit(f"invalid family screen: {path}")
        row["roster_order"] = order
        rows.append(row)
    selected = {}
    for band in ("A", "B", "C"):
        eligible = [row for row in rows if row["band"] == band and row["promote"]]
        if eligible:
            winner = max(
                eligible,
                key=lambda row: (
                    row["mean_activation_mse_improvement"],
                    row["mean_recurrence_drift_improvement"],
                    -row["projected_representation_bytes"],
                    -row["roster_order"],
                ),
            )
            selected[band] = winner["family"]
    payload = {
        "format": "eaimath-r24-promotion-freeze-v1",
        "families": FAMILIES,
        "selected": selected,
        "rule": (
            "quality+size gate, then activation-MSE improvement, recurrence improvement, "
            "smaller projected bytes, frozen roster order"
        ),
        "no_post_selection_edits": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
