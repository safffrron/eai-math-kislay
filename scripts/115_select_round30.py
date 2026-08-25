#!/usr/bin/env python3
"""Freeze Round-30 survivors without peeking at later evaluation tiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = ("code_kl", "code_mixed", "code_geometry", "continuous_jsd", "progressive_kl")


def overall(root: Path, tag: str) -> dict | None:
    path = root / tag / "summary.json"
    return json.loads(path.read_text()).get("overall") if path.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n30", "n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    suffixes = ("",) if args.tier == "n30" else ("_a", "_b")
    rows = []
    for candidate in CANDIDATES:
        values = [
            overall(args.round_dir, f"b_{candidate}_{args.tier}{suffix}")
            for suffix in suffixes
        ]
        if any(value is None for value in values):
            continue
        valid = [value for value in values if value is not None]
        row = {
            "candidate": candidate,
            "mean_accuracy": sum(float(x["accuracy"]) for x in valid) / len(valid),
            "mean_parse_rate": sum(float(x["parse_rate"]) for x in valid) / len(valid),
            "mean_truncation_rate": sum(float(x["truncation_rate"]) for x in valid) / len(valid),
        }
        row["coherent"] = row["mean_parse_rate"] >= 0.70 and row["mean_truncation_rate"] <= 0.40
        rows.append(row)
    ranked = sorted(
        (row for row in rows if row["coherent"]),
        key=lambda row: (
            row["mean_accuracy"], row["mean_parse_rate"], -row["mean_truncation_rate"]
        ),
        reverse=True,
    )
    count = 3 if args.tier == "n30" else 2 if args.tier == "n100" else 1
    report = {
        "format": "eaimath-round30-selection-v1",
        "tier": args.tier,
        "candidate_roster": list(CANDIDATES),
        "rows": rows,
        "selected": [row["candidate"] for row in ranked[:count]],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
