#!/usr/bin/env python3
"""Merge generated calibration-trace shards and enforce the Round 8 minimum."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-traces", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    seen: set[str] = set()
    for path in args.inputs:
        if not path.is_file():
            raise SystemExit(f"Missing trace shard: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Bad JSON in {path}:{line_number}: {exc}") from exc
                problem = str(row.get("problem") or "").strip()
                completion = str(row.get("completion") or "").strip()
                if not problem or not completion:
                    continue
                digest = hashlib.sha256((problem + "\0" + completion).encode()).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    rows.append(row)

    if len(rows) < args.min_traces:
        raise SystemExit(
            f"Only {len(rows)} usable unique traces were generated; "
            f"Round 8 needs {args.min_traces}."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(temporary, args.out)
    print(f"Merged {len(rows)} usable unique traces -> {args.out}")


if __name__ == "__main__":
    main()
