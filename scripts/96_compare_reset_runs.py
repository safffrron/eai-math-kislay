#!/usr/bin/env python3
"""Compare two Round-27 generation files at exact and behavioral levels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise SystemExit(f"generation evidence missing: {path}")
    rows = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = str(row["example_id"])
            if key in rows:
                raise SystemExit(f"duplicate example id {key!r}: {path}")
            rows[key] = row
    return rows


def canonical_hash(rows: dict[str, dict]) -> str:
    payload = "\n".join(
        json.dumps(rows[key], sort_keys=True, separators=(",", ":"))
        for key in sorted(rows)
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def compare(left: dict[str, dict], right: dict[str, dict], label: str) -> dict:
    if set(left) != set(right):
        missing_left = sorted(set(right) - set(left))
        missing_right = sorted(set(left) - set(right))
        raise SystemExit(
            f"comparison rosters differ for {label}: "
            f"missing_left={missing_left[:5]}, missing_right={missing_right[:5]}"
        )
    fields = (
        "response", "predicted", "correct", "finished", "think_closed",
        "num_generated_tokens", "num_prompt_tokens", "gold", "source",
    )
    changed = {field: 0 for field in fields}
    left_only = right_only = 0
    for key in sorted(left):
        a, b = left[key], right[key]
        for field in fields:
            changed[field] += a.get(field) != b.get(field)
        left_only += bool(a.get("correct")) and not bool(b.get("correct"))
        right_only += bool(b.get("correct")) and not bool(a.get("correct"))
    return {
        "format": "eaimath-round27-comparison-v1",
        "label": label,
        "num_examples": len(left),
        "left_sha256": canonical_hash(left),
        "right_sha256": canonical_hash(right),
        "exact_match": canonical_hash(left) == canonical_hash(right),
        "changed_fields": changed,
        "paired_correctness": {"left_only": left_only, "right_only": right_only},
    }


def main() -> None:
    args = parse_args()
    report = compare(load(args.left), load(args.right), args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.require_exact and not report["exact_match"]:
        raise SystemExit("deterministic reset replicate is not byte-exact")


if __name__ == "__main__":
    main()
