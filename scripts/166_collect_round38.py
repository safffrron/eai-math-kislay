#!/usr/bin/env python3
"""R38 outcomes, training trajectories, byte budgets and concrete failed math answers."""
import json
from collections import Counter

from eaimath.frontier38 import *


def main():
    lines = ["ROUND 38 EVIDENCE", "design: full-weight hybrid-group A QAT + matched verified B repair; T1/thinking/32k",
             "No blanket novelty claim. New audit means previously unused by this harness, not pretraining-clean."]
    results = {}
    lines += ["", "A LEARNING AND PHYSICAL ARTIFACTS"]
    for path in sorted((ROOT / "artifacts").glob("*.pt.json")):
        report = json.loads(path.read_text())
        lines.append(f"{path.stem}: {report['disk_bytes']:,} bytes; A margin {report['margin_bytes']:,}; {report['unique_train_problems']} unique problems / {report['unique_train_tokens']:,} unique tokens")
        for group in report["groups"]:
            if "validation_before" in group:
                lines.append(f"  stage {group['stage']+1} group {group['group']+1}: val NMSE {group['validation_before']:.5f} -> {group['validation_after']:.5f}; train {group['loss_first32']:.5f} -> {group['loss_last32']:.5f}; {group['optimizer_steps']} updates; repack={group['exact_repack_error']}")
        results[path.stem] = report
        if "global_codebook" in report:
            lines.append("  global codebook: " + json.dumps(report["global_codebook"]))
    for name in ("repair-yield.json", "train_b_full_solution.json", "train_b_prefix_repair.json", "nomination.json"):
        path = EVIDENCE / name
        if path.exists():
            report = json.loads(path.read_text())
            lines += ["", name, json.dumps(report, indent=2)]
            results[name] = report
    lines += ["", f"{'candidate':<44} {'n':>5} {'acc':>7} {'parse':>7} {'trunc':>7} {'tokens':>9}"]
    raw = {}
    failures = {}
    problem_map = {}
    for path in list(DATA.glob("*.jsonl")) + [Path("data/r27_reset/gate.jsonl"), Path("data/r27_reset/checkpoint.jsonl")]:
        if not path.exists():
            continue
        for r in read_rows(path):
            if "problem" in r:
                problem_map[r["example_id"]] = r["problem"]
    for path in sorted(EVIDENCE.glob("*/generations.jsonl")):
        key = path.parent.name
        if "_shard" in key:
            continue
        rows = read_rows(path)
        if not rows:
            continue
        raw[key] = {r["example_id"]: r for r in rows}
        n = len(rows)
        summary = {"n": n, "accuracy": sum(r["correct"] for r in rows)/n,
            "parse_rate": sum(r["predicted"] is not None for r in rows)/n,
            "truncation_rate": sum(not r["finished"] for r in rows)/n,
            "mean_tokens": sum(r["num_generated_tokens"] for r in rows)/n}
        lines.append(f"{key:<44} {n:5} {summary['accuracy']:7.3f} {summary['parse_rate']:7.3f} {summary['truncation_rate']:7.3f} {summary['mean_tokens']:9.0f}")
        results[key] = summary
        wrong = [r for r in rows if not r["correct"]]
        category = lambda r: "budget_exhausted" if not r["finished"] else "unparsed" if r["predicted"] is None else "finished_wrong"
        counts = dict(Counter(category(r) for r in wrong))
        examples = []
        for cat in ("budget_exhausted", "unparsed", "finished_wrong"):
            for r in [x for x in wrong if category(x) == cat][:3]:
                examples.append({"example_id": r["example_id"], "category": cat, "problem": problem_map.get(r["example_id"]),
                    "gold": r["gold"], "predicted": r["predicted"], "tokens": r["num_generated_tokens"],
                    "response_head": r["response"][:1200], "response_tail": r["response"][-2400:]})
        failures[key] = {"taxonomy": counts, "examples": examples,
            "warning": "Termination taxonomy is mechanical; a mathematical root cause requires reading the full solution."}
    lines += ["", "PAIRED FLIPS (shared question IDs, same seed/policy)"]
    for key, rows in raw.items():
        if key.startswith("a_") or key.startswith("student_") or key.startswith("x_gdn"):
            continue
        suffix = next((key[len(name):] for name in ("r34", "full_solution", "prefix_repair") if key.startswith(name)), None)
        reference = raw.get("x_gdn"+suffix, {}) if suffix else {}
        if reference and set(reference) == set(rows):
            lost = sum(reference[i]["correct"] and not rows[i]["correct"] for i in rows)
            won = sum(rows[i]["correct"] and not reference[i]["correct"] for i in rows)
            lines.append(f"{key}: x_gdn-only={lost}, new-only={won}, net={won-lost}")
            results[key]["paired_vs_x_gdn"] = {"lost": lost, "won": won}
    progress = Path(".work/r38/progress.json")
    if progress.exists():
        state = json.loads(progress.read_text())
        lines += ["", f"PROGRESS: {len(state['done'])} recorded stages", json.dumps(state["done"], indent=2)]
    atomic_json(EVIDENCE / "evidence.json", results)
    atomic_json(EVIDENCE / "failure-examples.json", failures)
    lines += ["", "Failure taxonomy and head/tail excerpts: " + str(EVIDENCE / "failure-examples.json")]
    text = "\n".join(lines)+"\n"
    (EVIDENCE / "final-evidence.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
