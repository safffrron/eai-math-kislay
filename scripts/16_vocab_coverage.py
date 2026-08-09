#!/usr/bin/env python3
"""Measure how often a fixed train-only keep-set covers evaluation inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.data import REGISTRY, SUITES, load_suite
from eaimath.model import DEFAULT_MODEL, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["gate", "checkpoint"],
        choices=sorted(REGISTRY) + sorted(SUITES),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keep = set(int(value) for value in json.loads(args.keep_ids.read_text()))
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    examples = load_suite(args.datasets, cache_dir=args.cache_dir)
    rows = []
    all_tokens = 0
    dropped_tokens = 0
    affected = 0
    for example in examples:
        ids = tokenizer(example.problem, add_special_tokens=False)["input_ids"]
        dropped = sum(token_id not in keep for token_id in ids)
        all_tokens += len(ids)
        dropped_tokens += dropped
        affected += dropped > 0
        rows.append(
            {
                "example_id": example.example_id,
                "source": example.source,
                "tokens": len(ids),
                "dropped_tokens": dropped,
                "coverage": 1.0 - dropped / len(ids) if ids else 1.0,
            }
        )
    report = {
        "datasets": args.datasets,
        "examples": len(examples),
        "keep_tokens": len(keep),
        "prompt_tokens": all_tokens,
        "dropped_prompt_tokens": dropped_tokens,
        "token_coverage": 1.0 - dropped_tokens / all_tokens if all_tokens else 1.0,
        "examples_with_any_dropped_token": affected,
        "example_coverage": 1.0 - affected / len(examples) if examples else 1.0,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(
        f"prompt token coverage={report['token_coverage']:.6f}; "
        f"fully covered examples={len(examples) - affected}/{len(examples)}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
