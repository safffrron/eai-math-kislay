#!/usr/bin/env python3
"""Select diverse Bucket-A representations from the completed Round-11 funnel.

Round 12 is intentionally built before Round 11 finishes.  This selector makes
the hand-off explicit: prefer measured Round-11 candidates, but fall back to
one scalar, one sparse-residual, and one vector candidate when evidence has not
arrived yet.  It never treats the non-A GPTQ controls as submission candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROUND_DIR = Path("experiments/rounds/r11_extensive_a")
FAMILIES = {
    "ternary_uniform": "scalar",
    "ternary_protect_attn": "scalar",
    "ternary_mlp_binary_gdn": "scalar",
    "sparse2_protect_attn": "sparse",
    "sparse4_mlp": "sparse",
    "vq1_uniform": "vector",
    "vq15_uniform": "vector",
    "vq15_protect_attn": "vector",
    "vq1_mlp_protect_gdn": "vector",
    "vq15_sparse_gdn": "vector",
}
FALLBACK = ("ternary_protect_attn", "sparse2_protect_attn", "vq15_protect_attn")
RECOVERY_PORTFOLIO = (
    "ternary_mlp_binary_gdn",
    "vq15_uniform",
    "vq1_mlp_protect_gdn",
)
TIERS = (("checkpoint", 4), ("gate", 3), ("signal_n30", 2), ("screen_n12", 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--shell",
        action="store_true",
        help="Print only a comma-separated preset list for the Round-12 runner.",
    )
    return parser.parse_args()


def result_for(preset: str) -> dict | None:
    tag = f"a_{preset}"
    for tier, depth in TIERS:
        path = ROUND_DIR / f"{tag}_{tier}_t32768_rp120" / "summary.json"
        if not path.is_file():
            continue
        metrics = json.loads(path.read_text())["overall"]
        return {"preset": preset, "family": FAMILIES[preset], "tier": tier, "depth": depth,
                "metrics": metrics}
    return None


def rank_key(row: dict) -> tuple:
    metrics = row["metrics"]
    return (
        row["depth"],
        metrics["accuracy"],
        metrics["parse_rate"],
        -metrics["truncation_rate"],
        metrics.get("accuracy_when_finished") or 0.0,
    )


def select(top: int) -> dict:
    if top < 1:
        raise ValueError("--top must be positive")
    measured = [row for preset in FAMILIES if (row := result_for(preset)) is not None]
    ranked = sorted(measured, key=rank_key, reverse=True)

    if not measured:
        return {
            "round11_dir": str(ROUND_DIR),
            "measured_candidates": 0,
            "selection_source": "persisted Round-11 conclusion; recovery portfolio",
            "selected": list(RECOVERY_PORTFOLIO[:top]),
            "ranked_evidence": [],
            "cold_start_closed": True,
        }

    # Round 11's completed cold-start matrix produced zero accuracy and zero
    # parse for all ten physical recipes. Once that full result is present,
    # diversity among dead cold starts is less useful than selecting three
    # bases that leave room for charged recovery adapters and exhibit different
    # termination behavior.
    cold_start_closed = len(measured) == len(FAMILIES) and all(
        row["depth"] == 1
        and row["metrics"]["accuracy"] == 0
        and row["metrics"]["parse_rate"] == 0
        for row in measured
    )
    if cold_start_closed:
        selected = list(RECOVERY_PORTFOLIO[:top])
        return {
            "round11_dir": str(ROUND_DIR),
            "measured_candidates": len(measured),
            "selection_source": "round11 closed cold starts; recovery portfolio",
            "selected": selected,
            "ranked_evidence": ranked,
            "cold_start_closed": True,
        }

    # Preserve method diversity when evidence permits it: the best scalar,
    # sparse, and vector branch teach more than three near-identical variants.
    selected: list[str] = []
    for family in ("scalar", "sparse", "vector"):
        family_rows = [row for row in ranked if row["family"] == family]
        if family_rows and family_rows[0]["preset"] not in selected:
            selected.append(family_rows[0]["preset"])
        if len(selected) == top:
            break
    # If one family produced no Round-11 result, use that family's fallback
    # before taking a second variant from an already represented family.
    for family in ("scalar", "sparse", "vector"):
        if len(selected) == top:
            break
        if any(FAMILIES[preset] == family for preset in selected):
            continue
        preset = next(item for item in FALLBACK if FAMILIES[item] == family)
        if preset not in selected:
            selected.append(preset)
    for row in ranked:
        if len(selected) == top:
            break
        if row["preset"] not in selected:
            selected.append(row["preset"])
    for preset in FALLBACK:
        if len(selected) == top:
            break
        if preset not in selected:
            selected.append(preset)

    return {
        "round11_dir": str(ROUND_DIR),
        "measured_candidates": len(measured),
        "selection_source": "round11 evidence" if measured else "pre-evidence fallback",
        "selected": selected,
        "ranked_evidence": ranked,
        "cold_start_closed": False,
    }


def main() -> None:
    args = parse_args()
    report = select(args.top)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))
    if args.shell:
        print(",".join(report["selected"]))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
