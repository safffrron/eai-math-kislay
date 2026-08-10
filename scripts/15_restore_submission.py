#!/usr/bin/env python3
"""Restore a Round 9 artifact to the full BF16 HF checkpoint required by eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.artifact import restore_artifact
from eaimath.model import DEFAULT_MODEL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--embedding-fill", choices=("zero", "mean", "token", "base"), default="zero"
    )
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = restore_artifact(
        args.model,
        args.artifact,
        args.out,
        embedding_fill=args.embedding_fill,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(report, indent=2))
    if args.embedding_fill == "base":
        print("WARNING: base fill is an isolation control and is NOT submission-valid.")


if __name__ == "__main__":
    main()
