#!/usr/bin/env python3
"""Freeze deterministic Round-34 promotion decisions from generation evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "attn10",
    "attn11",
    "embed16",
    "mlp4_v24k",
    "mix64_activation",
    "mix64_fisher",
    "mix72_fisher",
    "mix64_fisher_a9",
)
CONTROL = "r13"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--tier", choices=("n100", "n560"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def overall(root: Path, name: str, tier: str) -> dict | None:
    path = root / f"b_{name}_{tier}" / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("overall")


def main() -> None:
    args = arguments()
    eligible = list(CANDIDATES)
    if args.tier == "n560":
        prior_path = args.round_dir / "live-selection-n100.json"
        if not prior_path.is_file():
            raise SystemExit(f"missing prior selection: {prior_path}")
        eligible = list(json.loads(prior_path.read_text())["selected"])
    else:
        eligible = [name for name in eligible if not (
            args.round_dir / "physical" / f"{name}-size-rejected.json"
        ).is_file()]
    scores = {
        name: row for name in eligible
        if (row := overall(args.round_dir, name, args.tier)) is not None
    }
    missing = set(eligible) - set(scores)
    if missing:
        raise SystemExit(f"missing required {args.tier} evidence: {sorted(missing)}")
    expected_n = 100 if args.tier == "n100" else 560
    control = overall(args.round_dir, CONTROL, args.tier)
    for name, row in {**scores, CONTROL: control}.items():
        if row is None or int(row.get("num_examples", 0)) != expected_n:
            raise SystemExit(f"{name}: expected exactly {expected_n} examples")
    ranking = sorted(
        scores,
        key=lambda name: (
            -float(scores[name]["accuracy"]),
            -float(scores[name]["parse_rate"]),
            float(scores[name]["truncation_rate"]),
            float(scores[name]["mean_generated_tokens"]),
            name,
        ),
    )
    selected = ranking[: 4 if args.tier == "n100" else 1]
    report = {
        "format": "eaimath-round34-selection-v1",
        "tier": args.tier,
        "measurement_contract": (
            "one single-process non-eager temperature-zero generation per model; "
            "no seed pseudoreplication"
        ),
        "selection_rule": "accuracy, parse, truncation, mean tokens, lexical; generation only",
        "eligible": eligible,
        "ranking": ranking,
        "selected": selected,
        "scores": scores,
        "control": control,
        "frontier_increase": (
            float(scores[selected[0]]["accuracy"]) > float(control["accuracy"])
            if args.tier == "n560" and control is not None and selected
            else None
        ),
    }
    if args.out.exists() and json.loads(args.out.read_text()) != report:
        raise SystemExit(f"frozen selection changed: {args.out}; refusing silent re-selection")
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
