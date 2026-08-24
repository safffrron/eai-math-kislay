#!/usr/bin/env python3
"""Freeze Round-29 funnel survivors without reading future-tier evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "astc20", "astc50", "slim_r8", "slim_r32",
    "patch_r8", "patch_r32", "width_k7296", "width_k6912",
)


def overall(root: Path, tag: str) -> dict | None:
    path = root / tag / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("overall")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n30", "n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for candidate in CANDIDATES:
        values = []
        suffixes = ("",) if args.tier == "n30" else ("_a", "_b")
        for suffix in suffixes:
            value = overall(args.round_dir, f"b_{candidate}_{args.tier}{suffix}")
            if value is not None:
                values.append(value)
        if len(values) != len(suffixes):
            continue
        mean_accuracy = sum(float(value["accuracy"]) for value in values) / len(values)
        mean_parse = sum(float(value["parse_rate"]) for value in values) / len(values)
        mean_trunc = sum(float(value["truncation_rate"]) for value in values) / len(values)
        coherent = mean_parse >= 0.70 and mean_trunc <= 0.40
        rows.append({
            "candidate": candidate,
            "mean_accuracy": mean_accuracy,
            "mean_parse_rate": mean_parse,
            "mean_truncation_rate": mean_trunc,
            "coherent": coherent,
        })
    ranked = sorted(
        (row for row in rows if row["coherent"]),
        key=lambda row: (row["mean_accuracy"], row["mean_parse_rate"], -row["mean_truncation_rate"]),
        reverse=True,
    )
    count = 4 if args.tier == "n30" else 2 if args.tier == "n100" else 1
    report = {
        "format": "eaimath-round29-selection-v1",
        "tier": args.tier,
        "candidate_roster": list(CANDIDATES),
        "rows": rows,
        "selected": [row["candidate"] for row in ranked[:count]],
        "selection_count": min(count, len(ranked)),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
