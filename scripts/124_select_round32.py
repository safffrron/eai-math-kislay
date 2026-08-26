#!/usr/bin/env python3
"""Freeze Round-32 reliability-OPD promotion decisions from generation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "rep_identity_384",
    "scale_identity_685",
    "iw_identity_685",
    "late_identity_685",
    "fire_identity_685",
    "rescue_identity_685",
    "refresh_identity_685",
)
CONTROLS = ("r13", "r31_identity")
FORCED_REPLICATION = "rep_identity_384"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n30", "n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def overall(root: Path, tag: str) -> dict | None:
    path = root / tag / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("overall")


def pooled(root: Path, candidate: str, tier: str) -> dict | None:
    if tier == "n30":
        return overall(root, f"b_{candidate}_n30")
    rows = [overall(root, f"b_{candidate}_{tier}_{suffix}") for suffix in ("a", "b")]
    if any(row is None for row in rows):
        return None
    count = sum(int(row["num_examples"]) for row in rows if row is not None)
    assert all(row is not None for row in rows)
    return {
        "num_examples": count,
        "accuracy": sum(row["accuracy"] * row["num_examples"] for row in rows) / count,
        "parse_rate": sum(row["parse_rate"] * row["num_examples"] for row in rows) / count,
        "truncation_rate": sum(
            row["truncation_rate"] * row["num_examples"] for row in rows
        ) / count,
        "mean_generated_tokens": sum(
            row["mean_generated_tokens"] * row["num_examples"] for row in rows
        ) / count,
    }


def main() -> None:
    args = arguments()
    eligible = list(CANDIDATES)
    if args.tier != "n30":
        prior_tier = "n30" if args.tier == "n100" else "n100"
        prior = args.round_dir / f"live-selection-{prior_tier}.json"
        if not prior.is_file():
            raise SystemExit(f"missing prior selection: {prior}")
        eligible = json.loads(prior.read_text())["selected"]

    scores = {candidate: pooled(args.round_dir, candidate, args.tier) for candidate in eligible}
    scores = {candidate: row for candidate, row in scores.items() if row is not None}
    if not scores:
        raise SystemExit(f"no complete {args.tier} candidate evidence")
    ranking = sorted(scores, key=lambda candidate: (
        -scores[candidate]["accuracy"],
        -scores[candidate]["parse_rate"],
        scores[candidate]["truncation_rate"],
        scores[candidate]["mean_generated_tokens"],
        candidate,
    ))
    keep = 4 if args.tier == "n30" else 2 if args.tier == "n100" else 1
    selected = ranking[:keep]
    if args.tier != "n560" and FORCED_REPLICATION not in selected:
        if FORCED_REPLICATION not in scores:
            raise SystemExit("the mandatory exact replication has no complete evidence")
        selected.append(FORCED_REPLICATION)

    controls = {name: pooled(args.round_dir, name, args.tier) for name in CONTROLS}
    complete_controls = [row for row in controls.values() if row is not None]
    control_frontier = max(
        (row["accuracy"] for row in complete_controls), default=None
    )
    report = {
        "format": "eaimath-round32-selection-v1",
        "tier": args.tier,
        "selection_rule": (
            "accuracy, parse, truncation, mean tokens, lexical; generation only; "
            "exact replication forced through n560"
        ),
        "eligible": eligible,
        "ranking": ranking,
        "selected": selected,
        "scores": scores,
        "controls": controls,
        "matched_control_frontier": control_frontier,
        "frontier_increase": (
            scores[selected[0]]["accuracy"] > control_frontier
            if args.tier == "n560" and control_frontier is not None else None
        ),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
