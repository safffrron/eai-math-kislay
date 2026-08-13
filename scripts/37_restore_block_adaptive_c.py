#!/usr/bin/env python3
"""Restore the physical block-adaptive C artifact to a standard BF16 HF model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.adaptive_artifact import restore_block_adaptive_artifact
from eaimath.model import DEFAULT_MODEL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = restore_block_adaptive_artifact(
        args.model,
        args.artifact,
        args.out,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

