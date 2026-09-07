#!/usr/bin/env python3
"""Collect complete, paired Round-37 checkpoint evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eaimath.frontier37 import (
    ALL,
    AUDITS,
    CONTROLS,
    DATA,
    EVIDENCE,
    POLICIES,
    ROOT,
    TRAINED,
    atomic_json,
    exact_mcnemar,
    paired_seed_statistics,
    sha256,
)

import importlib.util


def load_selector():
    path = Path("scripts/156_select_round37.py")
    spec = importlib.util.spec_from_file_location("round37_selector", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SELECT = load_selector()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def raw(tag: str, root: Path | None = None) -> dict[str, dict]:
    return SELECT.raw(root or EVIDENCE, tag)


def failure_kind(row: dict) -> str:
    if row.get("correct"):
        return "correct"
    response = str(row.get("response") or "")
    tokens = int(row.get("num_generated_tokens", row.get("generated_tokens", 0)) or 0)
    # A legitimate stop on the last allowed token is still a completed answer.
    finished = bool(row["finished"]) if "finished" in row else tokens < 32_768
    parsed = row.get("predicted") not in (None, "")
    token_words = response[-12_000:].split()
    grams = [tuple(token_words[index : index + 16]) for index in range(max(0, len(token_words) - 800), max(0, len(token_words) - 15))]
    duplicate_fraction = 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)
    if not finished and duplicate_fraction >= 0.35:
        return "loop_truncation"
    if not finished:
        return "truncation"
    if not parsed:
        return "parse_failure"
    return "finished_wrong"


def failure_audit(tag: str, snapshot: Path, root: Path | None = None) -> dict:
    rows = raw(tag, root)
    examples = {str(row["example_id"]): row for row in jsonl(snapshot)}
    counts = Counter()
    details = []
    for example_id, row in rows.items():
        kind = failure_kind(row)
        counts[kind] += 1
        if kind == "correct":
            continue
        example = examples[example_id]
        details.append(
            {
                "example_id": example_id,
                "kind": kind,
                "source": example.get("source"),
                "problem": example.get("problem"),
                "gold": example.get("answer"),
                "parsed": row.get("predicted"),
                "tokens": row.get("num_generated_tokens", row.get("generated_tokens")),
                "response_head": str(row.get("response") or "")[:1000],
                "response_tail": str(row.get("response") or "")[-3000:],
            }
        )
    return {"counts": dict(sorted(counts.items())), "examples": details}


def paired(left_tag: str, right_tag: str, root: Path | None = None) -> dict:
    return exact_mcnemar(raw(left_tag, root), raw(right_tag, root))


def compact_metric(metric: dict) -> dict:
    return {
        key: metric[key]
        for key in (
            "accuracy",
            "parse_rate",
            "truncation_rate",
            "mean_generated_tokens",
            "accuracy_when_finished",
            "accuracy_when_truncated",
        )
        if key in metric
    }


def training_summary(name: str) -> dict:
    report = json.loads((ROOT / "adapters" / name / "training_report.json").read_text())
    metrics = report.pop("metrics")
    validations = [row for row in metrics if "validation" in row]
    report["validation_curve"] = [
        {"step": row["step"], **row["validation"]} for row in validations
    ]
    report["final_train_total"] = metrics[-1]["train_total"]
    report["training_term_curve"] = [{"step": row["step"], **row.get("train_terms", {})} for row in metrics]
    report["maximum_gradient_norm"] = max(row["gradient_norm"] for row in metrics)
    return report


def collect(root: Path = EVIDENCE) -> dict:
    screen = json.loads((root / "screen.json").read_text())
    nomination = json.loads((root / "nomination.json").read_text())
    nominee = nomination["selected"][0] if nomination["selected"] else None
    main_names = list(CONTROLS) + screen["selected"]
    hard_names = ["r34", "x_gdn"] + ([nominee] if nominee else [])
    hard_names = list(dict.fromkeys(hard_names))
    summary = {
        "format": "eaimath-r37-checkpoint-evidence-v2",
        "status": "INCOMPLETE",
        "design": "on-policy full-prefix HART-Q causal ladder plus exact codec bake-off",
        "contracts": {
            "round": json.loads((root / "contract.json").read_text()),
            "snapshot": json.loads((DATA / "snapshot.json").read_text()),
            "windows": json.loads((DATA / "windows.json").read_text()),
            "teacher_cache": json.loads((ROOT / "teacher-cache" / "complete.json").read_text()),
        },
        "codec": json.loads((root / "codec.json").read_text()),
        "training": {name: training_summary(name) for name in TRAINED},
        "physical": {},
        "screen": screen,
        "nomination": nomination,
        "main": {},
        "hard_audit": {},
        "paired": {},
        "replicated_pairs": {},
        "failures": {},
    }
    print("ROUND 37 CHECKPOINT EVIDENCE")
    print("design: exact lossless bake-off + full-prefix on-policy KD/lookahead/GDN-state/HART causal ladder")
    windows = summary["contracts"]["windows"]
    print(
        f"training population: {windows['records']} windows / {windows['unique_examples']} unique examples; "
        f"regions={json.dumps(windows['regions'], sort_keys=True)}"
    )
    print(f"split regions: {windows['split_regions']}; unique failures: {windows['unique_failure_examples']}; "
          f"hazard population adequate={windows['hazard_population_adequate']}")
    codec = summary["codec"]
    print(
        f"codec: current={codec['source']}; best={codec['best']['name']} "
        f"({codec['best']['bytes']:,} bytes); promoted={bool(codec['selected_artifact'])}"
    )
    for name in ALL:
        path = root / "physical" / f"{name}.json"
        if path.exists():
            summary["physical"][name] = json.loads(path.read_text())
    for name in TRAINED:
        train = summary["training"][name]
        physical = summary["physical"][name]
        print(
            f"TRAIN {name:18} step={train['selected_step']:>3}/{train['optimizer_steps']:<3} "
            f"val={train['selected_validation']:.6f} params={train['trainable_parameters']:,} "
            f"charged={physical['total_bytes']:,} margin={physical['margin_bytes']:,} "
            f"status={physical['status']} initial_val={train['initial_validation']['total']:.6f}"
        )
        print(f"  BF16 stored val={train['stored_bf16_validation']['total']:.6f}; "
              f"validation_curve={train['validation_curve']}")
        print(f"  merged BF16 val={train['merged_bf16_validation']['total']:.6f}; "
              f"surviving weight changes={train['merge_effect']}")
    for name, score in screen['scores'].items():
        print(f"DEV {name:18} hard100={score['hard_dev']['accuracy']:.4f}; "
              f"gate neutral={score['ta']['accuracy']:.4f}, Qwen={score['qwen']['accuracy']:.4f}")
    for name in main_names:
        summary["main"][name] = {}
        for policy in POLICIES:
            metric = SELECT.verify(
                root,
                f"{name}_main_{policy}",
                Path("data/r27_reset/checkpoint.jsonl"),
                560,
                policy,
                3705,
            )
            summary["main"][name][policy] = compact_metric(metric)
            print(
                f"MAIN {name:18} {policy:4} acc={metric['accuracy']:.4f} "
                f"parse={metric['parse_rate']:.4f} trunc={metric['truncation_rate']:.4f} "
                f"tok={metric['mean_generated_tokens']:.0f}"
            )
    for name in hard_names:
        summary["hard_audit"][name] = {}
        for suffix, snapshot, count, seed in AUDITS:
            metric = SELECT.verify(root, f"{name}_{suffix}_ta", snapshot, count, "ta", seed)
            summary["hard_audit"][name][suffix] = compact_metric(metric)
            print(
                f"HARD {name:18} {suffix:9} acc={metric['accuracy']:.4f} "
                f"parse={metric['parse_rate']:.4f} trunc={metric['truncation_rate']:.4f}"
            )
        for suffix, snapshot in (
            ("main_ta", Path("data/r27_reset/checkpoint.jsonl")),
            *[(f"{suite}_ta", snapshot) for suite, snapshot, _, _ in AUDITS],
        ):
            summary["failures"][f"{name}/{suffix}"] = failure_audit(f"{name}_{suffix}", snapshot, root)
    for name in main_names:
        if name == "r34":
            continue
        summary["paired"][f"{name}/main_ta"] = paired("r34_main_ta", f"{name}_main_ta", root)
        summary["paired"][f"{name}/main_qwen"] = paired("r34_main_qwen", f"{name}_main_qwen", root)
    for name in hard_names:
        if name == "r34":
            continue
        for suite, _, _, _ in AUDITS:
            summary["paired"][f"{name}/{suite}_ta"] = paired(f"r34_{suite}_ta", f"{name}_{suite}_ta", root)
        for suite in ("rimo235", "contest63"):
            summary["replicated_pairs"][f"{name}/{suite}"] = paired_seed_statistics(
                [raw(f"r34_{suffix}_ta", root) for suffix in (suite, suite + "_repeat")],
                [raw(f"{name}_{suffix}_ta", root) for suffix in (suite, suite + "_repeat")])
            print(f"PAIRED {name}/{suite} " + json.dumps(summary["replicated_pairs"][f"{name}/{suite}"], sort_keys=True))
    frontier = provisional = False
    reasons = []
    if nominee:
        hard = summary["replicated_pairs"][f"{nominee}/rimo235"]
        contest = summary["replicated_pairs"][f"{nominee}/contest63"]
        provisional = all(net > 0 for net in hard["per_seed_net"]) and contest["mean_accuracy_delta"] >= 0
        frontier = provisional and hard["supported_positive_at_95pct"]
        reasons = [
            "each n560 policy passed its matched 1.5-point R34 safety margin",
            f"RIMO per-seed paired nets={hard['per_seed_net']}; interval={hard['clustered_95pct_interval']}",
            f"contest paired mean delta={contest['mean_accuracy_delta']:+.6f}",
        ]
    else:
        reasons = ["neither x_gdn nor a trained finalist passed both R34 policy safety filters"]
    summary["frontier_decision"] = {
        "promote": frontier,
        "provisional_replicated_gain": provisional,
        "candidate": nominee,
        "incumbent": "r34",
        "reasons": reasons,
        "rule": "each n560 policy within 1.5 points of R34; positive RIMO net in BOTH seeds, positive question-clustered 95% lower bound and nonnegative two-seed contest mean; smaller gains are provisional, not discarded",
        "exposure_warning": "RIMO and contest IDs were exposed before R37; confirmation of a novel method needs a new sealed population.",
    }
    manifest_paths = [
        root / "contract.json",
        root / "codec.json",
        root / "screen.json",
        root / "nomination.json",
        DATA / "snapshot.json",
        DATA / "windows.json",
        ROOT / "teacher-cache" / "complete.json",
    ]
    manifest_paths.extend(root / "physical" / f"{name}.json" for name in ALL)
    manifest_paths.extend(ROOT / "adapters" / name / "training_report.json" for name in TRAINED)
    summary["evidence_manifest"] = {
        str(path): sha256(path) for path in manifest_paths if path.is_file()
    }
    summary["status"] = "COMPLETE"
    atomic_json(root / "failure-analysis.json", summary["failures"])
    atomic_json(root / "archived-summary.json", summary)
    atomic_json(
        root / "checkpoint-receipt.json",
        {
            "format": "eaimath-r37-checkpoint-receipt-v1",
            "status": "READY_FOR_HUMAN_ANALYSIS",
            "frontier_decision": summary["frontier_decision"],
            "archived_summary_sha256": sha256(root / "archived-summary.json"),
            "note": "Write the immutable checkpoint document only after reviewing this evidence.",
        },
    )
    print("FRONTIER " + json.dumps(summary["frontier_decision"], sort_keys=True))
    print("ROUND 37 COMPLETE; CHECKPOINT EVIDENCE READY")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    collect(EVIDENCE)


if __name__ == "__main__":
    main()
