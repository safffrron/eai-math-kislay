#!/usr/bin/env python3
"""Freeze Round-28 promotion decisions from repeated matched evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


MODES = (
    "scale", "ste", "fourier", "fourier_scale",
    "global_ste", "global_ste_conf", "global_fourier", "global_fourier_conf",
)


def metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("overall")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n30", "n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for mode in MODES:
        if args.tier == "n30":
            first = metrics(args.round_dir / f"b_qad_{mode}_n30" / "summary.json")
            samples = [first] if first is not None else []
        else:
            samples = [
                row
                for suffix in ("a", "b")
                if (row := metrics(args.round_dir / f"b_qad_{mode}_{args.tier}_{suffix}" / "summary.json"))
                is not None
            ]
        if not samples:
            continue
        mean = {
            key: sum(float(row[key]) for row in samples) / len(samples)
            for key in ("accuracy", "parse_rate", "truncation_rate", "mean_generated_tokens")
        }
        if args.tier == "n30":
            eligible = mean["accuracy"] >= 0.60 and mean["parse_rate"] >= 0.70 and mean["truncation_rate"] <= 0.30
        else:
            eligible = mean["accuracy"] >= 0.75 and mean["parse_rate"] >= 0.80 and mean["truncation_rate"] <= 0.25
        rows[mode] = {"runs": samples, "mean": mean, "eligible": eligible}
    ranked = sorted(
        (mode for mode, row in rows.items() if row["eligible"]),
        key=lambda mode: (
            rows[mode]["mean"]["accuracy"],
            -rows[mode]["mean"]["truncation_rate"],
            rows[mode]["mean"]["parse_rate"],
        ),
        reverse=True,
    )
    limit = 4 if args.tier == "n30" else 2 if args.tier == "n100" else 1
    payload = {
        "format": "eaimath-round28-selection-v1",
        "tier": args.tier,
        "rule": "frozen coherence gate, then mean repeated accuracy, truncation, parse",
        "selected": ranked[:limit],
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
