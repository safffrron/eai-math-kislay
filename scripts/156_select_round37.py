#!/usr/bin/env python3
"""Verify, screen and nominate Round-37 checkpoint candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.frontier37 import (
    ALL,
    CONTROLS,
    DATA,
    EVIDENCE,
    POLICIES,
    STOP_TOKEN_IDS,
    TRAINED,
    atomic_json,
    sha256,
)


class IncompleteEvidence(RuntimeError):
    pass


def raw(root: Path, tag: str) -> dict[str, dict]:
    path = root / tag / "generations.jsonl"
    if not path.exists():
        raise IncompleteEvidence(tag)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    values = {str(row["example_id"]): row for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"duplicate generation IDs: {tag}")
    return values


def verify(root: Path, tag: str, snapshot: Path, count: int, policy: str, seed: int) -> dict:
    values = raw(root, tag)
    expected = {str(json.loads(line)["example_id"]) for line in snapshot.read_text().splitlines() if line.strip()}
    if len(values) != count or len(expected) != count or set(values) != expected:
        raise IncompleteEvidence(f"{tag}: {len(values)}/{count} exact IDs")
    summary = json.loads((root / tag / "summary.json").read_text())
    config = summary["config"]
    wanted = POLICIES[policy]
    checks = {
        "backend": "vllm",
        "max_new_tokens": 32768,
        "seed": seed,
        "temperature": wanted["temperature"],
        "top_p": wanted["top_p"],
        "top_k": wanted["top_k"],
        "repetition_penalty": wanted["repetition_penalty"],
        "presence_penalty": wanted["presence_penalty"],
        "stop_token_ids": list(STOP_TOKEN_IDS),
        "examples_sha256": sha256(snapshot),
        "enable_thinking": True,
    }
    if "_train_" in tag:
        checks["record_token_ids"] = True
        if any(not isinstance(r.get("prompt_token_ids"), list) or
               not isinstance(r.get("generated_token_ids"), list) for r in values.values()):
            raise IncompleteEvidence(f"{tag}: rollout token IDs missing")
    changed = {key: (config.get(key), value) for key, value in checks.items() if config.get(key) != value}
    if changed:
        raise ValueError(f"generation contract mismatch {tag}: {changed}")
    # The shared merge helper reports mismatches but does not fail old runs.
    # R37 must not certify a mixture using only the first shard's header.
    for path in root.glob(f"{tag}_shard*of*/summary.json"):
        shard = json.loads(path.read_text())["config"]
        mismatched = {key: (shard.get(key), value) for key, value in checks.items()
                      if shard.get(key) != value}
        if mismatched:
            raise ValueError(f"shard contract mismatch {path}: {mismatched}")
    accuracy = sum(bool(row["correct"]) for row in values.values()) / count
    if abs(accuracy - float(summary["overall"]["accuracy"])) > 1e-9:
        raise ValueError(f"raw/summary accuracy mismatch: {tag}")
    return summary["overall"]


def ready(root: Path, name: str) -> bool:
    path = root / "physical" / f"{name}.json"
    return path.exists() and json.loads(path.read_text()).get("status") == "READY"


def screen(root: Path = EVIDENCE) -> dict:
    scores = {}
    for name in ALL:
        if not ready(root, name):
            continue
        values = {
            policy: verify(root, f"{name}_gate_{policy}", Path("data/r27_reset/gate.jsonl"), 100, policy, 3704)
            for policy in POLICIES
        }
        scores[name] = {
            policy: value for policy, value in values.items()
        }
        scores[name]["mean_accuracy"] = sum(value["accuracy"] for value in values.values()) / len(values)
        scores[name]["worst_accuracy"] = min(value["accuracy"] for value in values.values())
        scores[name]["mean_truncation"] = sum(value["truncation_rate"] for value in values.values()) / len(values)
        scores[name]["hard_dev"] = verify(root, f"{name}_harddev_ta", DATA / "hard_dev100.jsonl", 100, "ta", 3708)
    ranking = sorted(
        (name for name in TRAINED if name in scores),
        key=lambda name: (
            -scores[name]["hard_dev"]["accuracy"],
            -scores[name]["ta"]["accuracy"],
            -scores[name]["qwen"]["accuracy"],
            scores[name]["mean_truncation"],
            name,
        ),
    )
    report = {
        "selected": ranking[:3],
        "ranking": ranking,
        "scores": scores,
        "rule": "top three trained physical arms by frozen hard-dev100 neutral-T1 accuracy; easy-gate neutral, Qwen, truncation and name tie-break; no early easy-benchmark veto",
        "exposure": "RIMO IDs were exposed in R36. Dev100 and audit235 are disjoint but neither is a fresh holdout.",
        "controls_do_not_consume_slots": list(CONTROLS),
    }
    frozen = root / "screen.json"
    if frozen.exists() and json.loads(frozen.read_text()) != report:
        raise ValueError("Round-37 screen changed after downstream evidence")
    atomic_json(frozen, report)
    print(json.dumps(report, indent=2))
    return report


def nominate(root: Path = EVIDENCE) -> dict:
    screening = json.loads((root / "screen.json").read_text())
    selected = screening["selected"]
    names = list(CONTROLS) + selected
    scores = {}
    for name in names:
        values = {
            policy: verify(root, f"{name}_main_{policy}", Path("data/r27_reset/checkpoint.jsonl"), 560, policy, 3705)
            for policy in POLICIES
        }
        scores[name] = {
            policy: value for policy, value in values.items()
        }
        scores[name]["mean_accuracy"] = sum(value["accuracy"] for value in values.values()) / len(values)
        scores[name]["worst_accuracy"] = min(value["accuracy"] for value in values.values())
        scores[name]["mean_truncation"] = sum(value["truncation_rate"] for value in values.values()) / len(values)
        scores[name]["hard_dev"] = screening["scores"][name]["hard_dev"]
    r34 = scores["r34"]
    eligible = [
        name
        for name in ["x_gdn", *selected]
        if all(scores[name][policy]["accuracy"] >= r34[policy]["accuracy"] - 0.015
               for policy in POLICIES)
    ]
    ranking = sorted(
        eligible,
        key=lambda name: (
            -scores[name]["hard_dev"]["accuracy"],
            -scores[name]["ta"]["accuracy"],
            -scores[name]["qwen"]["accuracy"],
            scores[name]["mean_truncation"],
            name,
        ),
    )
    report = {
        "selected": ranking[:1],
        "ranking": ranking,
        "scores": scores,
        "rule": "best hard-dev100 neutral-T1 accuracy among x_gdn and three trained finalists, requiring EACH n560 policy within 1.5 points of its matched R34 baseline; neutral main, Qwen main and truncation tie-break",
        "frontier_threshold": {
            "each_main_policy_within_1p5_points_of_r34": True,
            "post_nomination_rimo_gain_in_both_seeds": True,
            "contest_mean_net_nonnegative": True,
            "question_clustered_uncertainty_reported": True,
            "physical_fit": True,
        },
        "evidence_sha256": {
            f"{name}/{policy}": sha256(root / f"{name}_main_{policy}" / "generations.jsonl")
            for name in names
            for policy in POLICIES
        },
    }
    frozen = root / "nomination.json"
    if frozen.exists() and json.loads(frozen.read_text()) != report:
        raise ValueError("Round-37 nomination changed after the hard audit")
    atomic_json(frozen, report)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "nominate"))
    args = parser.parse_args()
    {"screen": screen, "nominate": nominate}[args.action](EVIDENCE)


if __name__ == "__main__":
    main()
