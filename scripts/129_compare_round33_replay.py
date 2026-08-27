#!/usr/bin/env python3
"""Compare two matched generation files without pooling away invocation drift."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    return parser.parse_args()


def rows(path: Path) -> dict[str, dict]:
    return {str(row["example_id"]): row for row in map(json.loads, path.open())}


def compare(left: dict[str, dict], right: dict[str, dict], label: str) -> dict:
    if set(left) != set(right):
        raise ValueError("replay files do not contain the same example ids")
    ids = sorted(left)
    response_equal = [str(left[key].get("response", "")) == str(right[key].get("response", "")) for key in ids]
    correctness_equal = [bool(left[key].get("correct")) == bool(right[key].get("correct")) for key in ids]
    token_deltas = [
        abs(int(left[key].get("num_generated_tokens", 0)) - int(right[key].get("num_generated_tokens", 0)))
        for key in ids
    ]
    left_only = sum(bool(left[key].get("correct")) and not bool(right[key].get("correct")) for key in ids)
    right_only = sum(not bool(left[key].get("correct")) and bool(right[key].get("correct")) for key in ids)
    return {
        "format": "eaimath-round33-replay-comparison-v1",
        "label": label,
        "examples": len(ids),
        "exact_response_matches": sum(response_equal),
        "exact_response_rate": sum(response_equal) / max(len(ids), 1),
        "correctness_matches": sum(correctness_equal),
        "correctness_flips": len(ids) - sum(correctness_equal),
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "mean_absolute_token_delta": sum(token_deltas) / max(len(token_deltas), 1),
        "max_absolute_token_delta": max(token_deltas, default=0),
        "left_response_sha256": hashlib.sha256("\n".join(str(left[key].get("response", "")) for key in ids).encode()).hexdigest(),
        "right_response_sha256": hashlib.sha256("\n".join(str(right[key].get("response", "")) for key in ids).encode()).hexdigest(),
    }


def main() -> None:
    args = arguments()
    report = compare(rows(args.left), rows(args.right), args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
