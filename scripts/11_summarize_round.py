#!/usr/bin/env python3
"""Print a compact comparison table from merged experiment summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_dir", type=Path)
    parser.add_argument("run_names", nargs="+")
    args = parser.parse_args()

    header = f"{'run':<36}{'n':>5}{'acc':>8}{'trunc':>9}{'mean tok':>11}{'acc|fin':>10}"
    print(header)
    print("-" * len(header))
    for run_name in args.run_names:
        path = args.round_dir / run_name / "summary.json"
        if not path.is_file():
            print(f"{run_name:<36}{'MISSING':>43}")
            continue
        overall = json.loads(path.read_text())["overall"]
        finished = overall.get("accuracy_when_finished")
        finished_text = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{run_name:<36}{overall['num_examples']:>5}"
            f"{overall['accuracy']:>8.3f}{overall['truncation_rate']:>9.3f}"
            f"{overall['mean_generated_tokens']:>11.0f}{finished_text:>10}"
        )


if __name__ == "__main__":
    main()
