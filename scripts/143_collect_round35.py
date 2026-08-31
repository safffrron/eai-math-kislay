#!/usr/bin/env python3
"""Validate raw R35 evidence, freeze nomination, and report paired failures."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from eaimath.frontier35 import CHALLENGERS, CONTROLS, EVIDENCE, atomic_json, sha256


class IncompleteEvidence(ValueError):
    """A killed write left fewer than the frozen number of raw predictions."""


def rows(root, name, tier):
    file = root / f"{name}_{tier}" / "generations.jsonl"
    if not file.exists():
        return None
    values = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    mapping = {str(r["example_id"]): r for r in values}
    if len(mapping) != len(values):
        raise ValueError(f"duplicate raw IDs: {file}")
    return mapping


def verify(root, name, tier, snapshot, count):
    values = rows(root, name, tier)
    expected = [str(json.loads(line)["example_id"]) for line in snapshot.read_text().splitlines() if line.strip()][:count]
    if values is None or (len(values) < count and set(values).issubset(expected)):
        raise IncompleteEvidence(f"incomplete/wrong evidence IDs: {name}/{tier}")
    if len(values) != count or set(values) != set(expected):
        raise ValueError(f"incomplete/wrong evidence IDs: {name}/{tier}")
    summary = json.loads((root / f"{name}_{tier}" / "summary.json").read_text())
    config = summary.get("config", {})
    required = {"backend": "vllm", "temperature": 0, "repetition_penalty": 1.2, "seed": 3401,
                "max_new_tokens": 65536 if tier == "term65" else 32768,
                "stop_token_ids": [248044, 248046], "vllm_enforce_eager": False,
                "examples_sha256": sha256(snapshot)}
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError(f"generation contract mismatch: {name}/{tier}")
    for shard in root.glob(f"{name}_{tier}_shard*of*/summary.json"):
        shard_config = json.loads(shard.read_text())["config"]
        if any(shard_config.get(k) != v for k, v in required.items()):
            raise ValueError(f"generation contract mismatch in shard: {shard.parent.name}")
    overall = summary["overall"]
    actual = sum(bool(r["correct"]) for r in values.values())/count
    if int(overall["num_examples"]) != count or abs(actual-float(overall["accuracy"])) > 1e-9:
        raise ValueError(f"summary disagrees with raw predictions: {name}/{tier}")
    return overall


def mcnemar(a, b):
    n = a+b
    if not n:
        return 1.
    return min(1., 2*sum(math.comb(n, k) for k in range(min(a, b)+1))/2**n)


def paired(left, right):
    if set(left) != set(right):
        raise ValueError("cannot pair different example sets")
    gained, lost = [], []
    for key in sorted(left):
        left_correct, right_correct = bool(left[key]["correct"]), bool(right[key]["correct"])
        if right_correct and not left_correct:
            gained.append(key)
        if left_correct and not right_correct:
            lost.append(key)
    source_changes = {}
    for key in gained + lost:
        source = right[key].get("source", "unknown")
        source_changes.setdefault(source, {"gained": 0, "lost": 0})
        source_changes[source]["gained" if key in gained else "lost"] += 1
    return {"shared": len(left), "gained": gained, "lost": lost,
            "net": len(gained)-len(lost), "exact_mcnemar_p": mcnemar(len(gained), len(lost)),
            "by_source": source_changes,
            "caveat": "Unadjusted paired p; checkpoint reused for selection, not independent evidence."}


def nominate(root):
    scores = {}
    for name in CHALLENGERS:
        physical = json.loads((root / "physical" / f"{name}.json").read_text())
        if physical["status"] != "READY":
            continue
        scores[name] = verify(root, name, "n560", Path("data/r27_reset/checkpoint.jsonl"), 560)
    ranking = sorted(scores, key=lambda n: (-scores[n]["accuracy"], -scores[n]["parse_rate"],
                                           scores[n]["truncation_rate"], scores[n]["mean_generated_tokens"], n))
    report = {"ranking": ranking, "selected": ranking[:1], "scores": scores,
              "selection": "all valid challengers get n560; then freeze one challenger BEFORE confirmation",
              "evidence_hashes": {n: sha256(root / f"{n}_n560/generations.jsonl") for n in ranking}}
    path = root / "live-nomination.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("nomination changed after confirmation freeze")
    atomic_json(path, report)
    return report


def collect(root):
    nomination = json.loads((root / "live-nomination.json").read_text())
    for name in CONTROLS + CHALLENGERS:
        physical = json.loads((root / "physical" / f"{name}.json").read_text())
        if physical["status"] == "READY":
            for tier, snap, n in (("n100", "gate", 100), ("n560", "checkpoint", 560)):
                verify(root, name, tier, Path("data/r27_reset") / f"{snap}.jsonl", n)
    for name in list(CONTROLS) + nomination["selected"]:
        verify(root, name, "confirmation", Path("data/r35/confirmation.jsonl"), 280)
        verify(root, name, "term65", Path("data/r27_reset/termination_dev.jsonl"), 60)
    for name, expected in nomination["evidence_hashes"].items():
        if sha256(root / f"{name}_n560/generations.jsonl") != expected:
            raise ValueError("checkpoint evidence changed after nomination")
    summary = {"format": "eaimath-r35-evidence-v1", "nomination": nomination,
               "candidates": {}, "paired": {}, "failures": {}, "build_errors": []}
    replay = rows(root, "r34", "n560")
    replay_correct = sum(bool(r["correct"]) for r in replay.values())
    summary["r34_replay"] = {"correct": replay_correct, "historical_correct": 507,
                              "net_vs_historical": replay_correct-507,
                              "caveat": "Historical difference may reflect runtime/sharding; use within-R35 matched controls."}
    print("ROUND 35 EVIDENCE\ndesign: 3 frozen-body vocabulary arms + 2 official rounding arms + 4 paired-state residual arms")
    print(f"R34 replay: {replay_correct}/560; original R34 507/560; historical delta={replay_correct-507:+d}")
    print(f"{'candidate':24} {'tier':13} {'n':>4} {'acc':>7} {'parse':>7} {'trunc':>7} {'tokens':>9}")
    for name in CONTROLS + CHALLENGERS:
        physical_file = root / "physical" / f"{name}.json"
        physical = json.loads(physical_file.read_text()) if physical_file.exists() else {}
        summary["candidates"][name] = {"physical": physical, "runs": {}}
        if physical.get("status") == "BUILD_ERROR":
            summary["build_errors"].append(name)
            print(f"{name:24} BUILD_ERROR (see build log; NOT a method failure)")
        elif physical.get("status") == "SIZE_REJECTED":
            print(f"{name:24} SIZE_REJECTED {physical.get('charged_bytes'):,} bytes")
        for tier, snapshot, n in (("n100", "gate", 100), ("n560", "checkpoint", 560),
                                  ("confirmation", "confirmation", 280), ("term65", "termination_dev", 60)):
            values = rows(root, name, tier)
            if values is None:
                continue
            snapshot_path = Path("data/r35/confirmation.jsonl") if snapshot == "confirmation" else Path("data/r27_reset") / f"{snapshot}.jsonl"
            examples = {str(r["example_id"]): r for r in map(json.loads, snapshot_path.read_text().splitlines())}
            result = verify(root, name, tier, snapshot_path, n)
            summary["candidates"][name]["runs"][tier] = result
            print(f"{name:24} {tier:13} {n:4} {result['accuracy']:7.4f} {result['parse_rate']:7.4f} {result['truncation_rate']:7.4f} {result['mean_generated_tokens']:9.0f}")
            control = rows(root, "r34", tier)
            if name != "r34" and control is not None:
                comparison = paired(control, values)
                summary["paired"][f"{name}/{tier}"] = comparison
                print(f"  vs R34: +{len(comparison['gained'])}/-{len(comparison['lost'])}; net {comparison['net']:+d}; paired p={comparison['exact_mcnemar_p']:.5f}")
                # Raw examples are indispensable for distinguishing repair
                # from regression. Never infer wrong-answer causes from only
                # aggregate scores; export head/tail text for human inspection.
                summary["failures"][f"{name}/{tier}"] = [
                    {"id": key, "direction": direction, "problem": examples[key].get("problem"),
                     "answer": values[key].get("gold", examples[key].get("answer")),
                     "r34_tail": str(control[key].get("response", ""))[-2400:],
                     "candidate_head": str(values[key].get("response", ""))[:800],
                     "candidate_tail": str(values[key].get("response", ""))[-2400:]}
                    for direction, ids in (("gain", comparison["gained"]), ("loss", comparison["lost"])) for key in ids]
        if physical:
            print(f"  physical charge={physical.get('charged_bytes')}; margin={physical.get('margin_bytes')}; status={physical.get('status')}")
        if "active_modules" in physical:
            print(f"  fitted active modules={physical['active_modules']}/168; changed weights={physical['changed_weights']:,}; train/validation positions={physical['train_positions']}/{physical['validation_positions']}")
    for role in ("teacher", "student"):
        path = root / f"capture-{role}.json"
        if path.exists():
            report = json.loads(path.read_text())
            print(f"{role} actual capture: {report['positions']} positions, {len(report['modules'])} modules; {report['parity']}")
    trajectories = json.loads(Path("data/r35/trajectories.json").read_text())
    print(f"rollout failures={trajectories['failed_rollouts']}; guard underpowered={trajectories['guard_power_warning']}; positions after 8k/24k={trajectories['positions_after_8k']}/{trajectories['positions_after_24k']}")
    summary["trajectories"] = trajectories
    summary["status"] = "COMPLETE_WITH_BUILD_ERRORS" if summary["build_errors"] else "COMPLETE"
    atomic_json(root / "live-summary.json", summary)
    atomic_json(root / "failure-examples.json", summary["failures"])
    print(f"ROUND 35 {summary['status']}; nomination={nomination['selected']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round-dir", type=Path, default=EVIDENCE)
    p.add_argument("--nominate", action="store_true")
    a = p.parse_args()
    print(json.dumps(nominate(a.round_dir), indent=2)) if a.nominate else collect(a.round_dir)


if __name__ == "__main__":
    main()
