#!/usr/bin/env python3
"""Collect physical, training, rollout, paired, and generation evidence for R31."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r31_onpolicy_frontier")
CHECKPOINTS = Path("checkpoints/r31")
CANDIDATES = (
    "gkd_identity_rkl", "crisp_concise_rkl_lr1", "crisp_concise_rkl_lr5",
    "crisp_adaptive_rkl", "crisp_concise_jsd", "crisp_trajectory_rkl", "crisp_refresh2",
)
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path): return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str):
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def paired(candidate: str, tier: str) -> dict | None:
    suffixes = ("",) if tier in ("n30", "term65") else ("_a", "_b")
    replicates = {}
    for suffix in suffixes:
        cpath = ROOT / f"b_r13_{tier}{suffix}" / "generations.jsonl"
        xpath = ROOT / f"b_{candidate}_{tier}{suffix}" / "generations.jsonl"
        if not cpath.is_file() or not xpath.is_file(): return None
        control = {row["example_id"]: row for row in map(json.loads, cpath.open())}
        treatment = {row["example_id"]: row for row in map(json.loads, xpath.open())}
        shared = sorted(set(control) & set(treatment))
        label = suffix.removeprefix("_") or "single"
        replicates[label] = {
            "shared": len(shared),
            "r13_only": sum(bool(control[key]["correct"]) and not treatment[key]["correct"] for key in shared),
            "candidate_only": sum(not control[key]["correct"] and bool(treatment[key]["correct"]) for key in shared),
            "candidate_shorter": sum(treatment[key]["num_generated_tokens"] < control[key]["num_generated_tokens"] for key in shared),
        }
    pooled = {
        key: sum(row[key] for row in replicates.values())
        for key in ("shared", "r13_only", "candidate_only", "candidate_shorter")
    }
    return {**pooled, "replicates": replicates}


def main() -> None:
    print("ROUND 31 EVIDENCE")
    print("design: student-visited prefixes; concise self-policy distillation; grouped reverse-KL; iterative refresh")
    print("\nROLLOUT / TEACHER EVIDENCE")
    caches = {}
    for profile, filename in (("identity", "identity"), ("concise", "concise"),
                              ("adaptive", "adaptive"), ("refresh2", "concise_refresh2")):
        report = load(CHECKPOINTS / "teacher" / f"{filename}.pt.json")
        if report:
            caches[profile] = report
            print(f"{profile:<10} records={report['records']:>3}; positions={report['supervised_positions']:>7,}; "
                  f"top256 mass={report['mean_topk_probability_mass']:.6f}; "
                  f"finished={report['finished_rate']:.3f}")
    print("\nPHYSICAL ADAPTERS AND TRAINING")
    packages = {}; training = {}
    for candidate in CANDIDATES:
        package = load(CHECKPOINTS / "packages" / f"{candidate}.json")
        report = load(CHECKPOINTS / "adapters" / candidate / "training_report.json")
        if not package or not report:
            print(f"{candidate:<28} MISSING"); continue
        packages[candidate] = package; training[candidate] = report
        print(f"{candidate:<28} total={package['total_bytes']:,}; margin={package['margin_bytes']:,}; "
              f"obj={report['objective']}; lr={report['learning_rate']:.1e}; "
              f"step={report['selected_step']}; val={report['selected_validation_total']:.6f}")
    print("\nGENERATION FUNNEL")
    print(f"{'run':<42}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}")
    print("-" * 82)
    tags = [f"b_r13_n30"]
    tags += [f"b_{candidate}_n30" for candidate in CANDIDATES]
    for tier in ("n100", "n560"):
        tags += [f"b_r13_{tier}_{suffix}" for suffix in ("a", "b")]
        tags += [f"b_{candidate}_{tier}_{suffix}" for candidate in CANDIDATES for suffix in ("a", "b")]
    tags += ["b_r13_term65"] + [f"b_{candidate}_term65" for candidate in CANDIDATES]
    runs = {}
    for tag in tags:
        row = overall(tag)
        if row is None: continue
        runs[tag] = row
        print(f"{tag:<42}{row['num_examples']:>5}{row['accuracy']:>8.3f}{row['parse_rate']:>8.3f}"
              f"{row['truncation_rate']:>8.3f}{row['mean_generated_tokens']:>11.0f}")
    selections = {tier: load(ROOT / f"live-selection-{tier}.json") for tier in ("n30", "n100", "n560")}
    print("\nFROZEN SELECTIONS")
    for tier, report in selections.items(): print(f"  {tier}: {None if report is None else report['selected']}")
    paired_rows = {}
    if selections["n560"]:
        winner = selections["n560"]["selected"][0]
        for tier in ("n560", "term65"):
            row = paired(winner, tier)
            if row: paired_rows[tier] = row; print(f"  paired {tier} {winner}: {row}")
    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line): diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    print("none" if not diagnostics else "\n".join(diagnostics[-100:]))
    archive = {"format": "eaimath-round31-live-report-v1", "caches": caches,
               "packages": packages, "training": training, "runs": runs,
               "selections": selections, "paired": paired_rows, "diagnostics": diagnostics}
    (ROOT / "live-archive.json").write_text(json.dumps(archive, indent=2) + "\n")
    print("ROUND 31 COMPLETE")


if __name__ == "__main__": main()
