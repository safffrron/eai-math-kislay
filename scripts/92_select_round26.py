#!/usr/bin/env python3
"""Freeze the deepest surviving Round-26 Bucket-A candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "a_butterfly_uniform",
    "a_butterfly_activation",
    "a_sparse_magnitude",
    "a_sparse_activation",
    "a_hybrid_activation",
)
TIERS = (("gate", 100), ("signal_n30", 30), ("signal_n12", 12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for candidate in CANDIDATES:
        for tier, nominal_n in TIERS:
            path = args.round_dir / f"{candidate}_{tier}_t32768_rp120" / "summary.json"
            if not path.is_file():
                continue
            overall = json.loads(path.read_text())["overall"]
            rows.append(
                {
                    "candidate": candidate,
                    "tier": tier,
                    "tier_n": nominal_n,
                    "n": int(overall["num_examples"]),
                    "accuracy": float(overall["accuracy"]),
                    "parse": float(overall["parse_rate"]),
                    "truncation": float(overall["truncation_rate"]),
                }
            )
            break
    viable = [row for row in rows if row["accuracy"] > 0 and row["parse"] >= 0.5]
    selected = max(
        viable,
        key=lambda row: (
            row["tier_n"],
            row["accuracy"],
            -row["truncation"],
            row["parse"],
        ),
        default=None,
    )
    result = {
        "format": "eaimath-r26-selection-v1",
        "selected": None if selected is None else selected["candidate"],
        "selected_row": selected,
        "rows": rows,
        "rule": "deepest tier, then accuracy, lower truncation, parse; require nonzero accuracy and parse>=.5",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
