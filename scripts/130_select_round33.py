#!/usr/bin/env python3
"""Freeze Round-33 promotion decisions from repeated generation evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "sft_gold_r8",
    "simpo_full_r8",
    "simpo_boundary_r8",
    "simpo_anchor_r8",
    "simpo_unlikelihood_r8",
    "simpo_routed_r8",
)
CONTROLS = ("r13", "r31_identity")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def overall(root: Path, tag: str) -> dict | None:
    path = root / tag / "summary.json"
    return json.loads(path.read_text()).get("overall") if path.is_file() else None


def pooled(root: Path, candidate: str, tier: str) -> dict | None:
    rows = [overall(root, f"b_{candidate}_{tier}_{suffix}") for suffix in ("a", "b")]
    if any(row is None for row in rows):
        return None
    concrete = [row for row in rows if row is not None]
    count = sum(int(row["num_examples"]) for row in concrete)
    return {
        "num_examples": count,
        "accuracy": sum(row["accuracy"] * row["num_examples"] for row in concrete) / count,
        "parse_rate": sum(row["parse_rate"] * row["num_examples"] for row in concrete) / count,
        "truncation_rate": sum(row["truncation_rate"] * row["num_examples"] for row in concrete) / count,
        "mean_generated_tokens": sum(row["mean_generated_tokens"] * row["num_examples"] for row in concrete) / count,
    }


def main() -> None:
    args = arguments()
    eligible = list(CANDIDATES)
    if args.tier == "n560":
        prior = args.round_dir / "live-selection-n100.json"
        if not prior.is_file():
            raise SystemExit(f"missing prior selection: {prior}")
        eligible = json.loads(prior.read_text())["selected"]
    scores = {name: pooled(args.round_dir, name, args.tier) for name in eligible}
    scores = {name: row for name, row in scores.items() if row is not None}
    if not scores:
        raise SystemExit(f"no complete {args.tier} evidence")
    ranking = sorted(scores, key=lambda name: (
        -scores[name]["accuracy"], -scores[name]["parse_rate"],
        scores[name]["truncation_rate"], scores[name]["mean_generated_tokens"], name,
    ))
    selected = ranking[: 3 if args.tier == "n100" else 1]
    controls = {name: pooled(args.round_dir, name, args.tier) for name in CONTROLS}
    control_frontier = max((row["accuracy"] for row in controls.values() if row), default=None)
    report = {
        "format": "eaimath-round33-selection-v1", "tier": args.tier,
        "selection_rule": "paired-replicate pooled accuracy, parse, truncation, mean tokens, lexical; generation only",
        "eligible": eligible, "ranking": ranking, "selected": selected,
        "scores": scores, "controls": controls, "matched_control_frontier": control_frontier,
        "frontier_increase": scores[selected[0]]["accuracy"] > control_frontier if args.tier == "n560" and control_frontier is not None else None,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
