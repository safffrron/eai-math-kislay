#!/usr/bin/env python3
"""Freeze Round-31 promotion decisions from generation evidence only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "gkd_identity_rkl", "crisp_concise_rkl_lr1", "crisp_concise_rkl_lr5",
    "crisp_adaptive_rkl", "crisp_concise_jsd", "crisp_trajectory_rkl",
    "crisp_refresh2",
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n30", "n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def overall(root: Path, tag: str) -> dict | None:
    path = root / tag / "summary.json"
    if not path.is_file(): return None
    return json.loads(path.read_text()).get("overall")


def pooled(root: Path, candidate: str, tier: str) -> dict | None:
    if tier == "n30": return overall(root, f"b_{candidate}_n30")
    rows = [overall(root, f"b_{candidate}_{tier}_{suffix}") for suffix in ("a", "b")]
    if any(row is None for row in rows): return None
    count = sum(int(row["num_examples"]) for row in rows)
    return {
        "num_examples": count,
        "accuracy": sum(row["accuracy"] * row["num_examples"] for row in rows) / count,
        "parse_rate": sum(row["parse_rate"] * row["num_examples"] for row in rows) / count,
        "truncation_rate": sum(row["truncation_rate"] * row["num_examples"] for row in rows) / count,
        "mean_generated_tokens": sum(row["mean_generated_tokens"] * row["num_examples"] for row in rows) / count,
    }


def main() -> None:
    args = arguments()
    prior = None
    if args.tier == "n100": prior = args.round_dir / "live-selection-n30.json"
    if args.tier == "n560": prior = args.round_dir / "live-selection-n100.json"
    eligible = list(CANDIDATES)
    if prior:
        if not prior.is_file(): raise SystemExit(f"missing prior selection: {prior}")
        eligible = json.loads(prior.read_text())["selected"]
    scores = {candidate: pooled(args.round_dir, candidate, args.tier) for candidate in eligible}
    scores = {candidate: value for candidate, value in scores.items() if value is not None}
    if not scores: raise SystemExit(f"no complete {args.tier} candidate evidence")
    ranking = sorted(scores, key=lambda candidate: (
        -scores[candidate]["accuracy"], -scores[candidate]["parse_rate"],
        scores[candidate]["truncation_rate"], scores[candidate]["mean_generated_tokens"], candidate,
    ))
    keep = 3 if args.tier == "n30" else 2 if args.tier == "n100" else 1
    selected = ranking[:keep]
    control = pooled(args.round_dir, "r13", args.tier)
    report = {
        "format": "eaimath-round31-selection-v1", "tier": args.tier,
        "selection_rule": "accuracy, parse, truncation, mean tokens, lexical; generation only",
        "eligible": eligible, "ranking": ranking, "selected": selected,
        "scores": scores, "r13_control": control,
        "frontier_increase": (
            bool(control and scores[selected[0]]["accuracy"] > control["accuracy"])
            if args.tier == "n560" else None
        ),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
