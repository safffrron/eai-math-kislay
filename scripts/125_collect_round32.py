#!/usr/bin/env python3
"""Collect reliability, physical, paired, and generation evidence for Round 32."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROOT = Path("experiments/rounds/r32_reliability_opd")
CHECKPOINTS = Path("checkpoints/r32")
CANDIDATES = (
    "rep_identity_384", "scale_identity_685", "iw_identity_685",
    "late_identity_685", "fire_identity_685", "rescue_identity_685",
    "refresh_identity_685",
)
CONTROLS = ("r13", "r31_identity")
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str):
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def paired(control: str, candidate: str, tier: str) -> dict | None:
    suffixes = ("",) if tier in ("n30", "term65") else ("_a", "_b")
    replicates = {}
    for suffix in suffixes:
        control_path = ROOT / f"b_{control}_{tier}{suffix}" / "generations.jsonl"
        candidate_path = ROOT / f"b_{candidate}_{tier}{suffix}" / "generations.jsonl"
        if not control_path.is_file() or not candidate_path.is_file():
            return None
        control_rows = {row["example_id"]: row for row in map(json.loads, control_path.open())}
        candidate_rows = {row["example_id"]: row for row in map(json.loads, candidate_path.open())}
        shared = sorted(set(control_rows) & set(candidate_rows))
        label = suffix.removeprefix("_") or "single"
        replicates[label] = {
            "shared": len(shared),
            "control_only": sum(
                bool(control_rows[key]["correct"]) and not candidate_rows[key]["correct"]
                for key in shared
            ),
            "candidate_only": sum(
                not control_rows[key]["correct"] and bool(candidate_rows[key]["correct"])
                for key in shared
            ),
            "candidate_shorter": sum(
                candidate_rows[key]["num_generated_tokens"]
                < control_rows[key]["num_generated_tokens"] for key in shared
            ),
        }
    pooled = {
        key: sum(row[key] for row in replicates.values())
        for key in ("shared", "control_only", "candidate_only", "candidate_shorter")
    }
    return {**pooled, "replicates": replicates}


def main() -> None:
    print("ROUND 32 EVIDENCE")
    print("design: independent identity replication; data scale; IW/PW/FiRe reliability; teacher rescue; identity refresh")
    print("\nROLLOUT / RELIABILITY EVIDENCE")
    for name in ("base", "refresh", "rescue"):
        report = load(ROOT / f"teacher-{name}.json")
        if report:
            print(
                f"{name:<10} records={report['records']:>3}; positions={report['supervised_positions']:>7,}; "
                f"top256 mass={report['mean_topk_probability_mass']:.6f}; "
                f"finished={report['finished_rate']:.3f}; reliability={report.get('reliability_metadata')}"
            )
    rescue = load(ROOT / "rescue-mixture.json")
    if rescue:
        print(
            f"teacher rescue: {rescue['teacher_rescues']}/{rescue['records']}; "
            f"student correct={rescue['student_correct']}; teacher correct={rescue['teacher_correct']}; "
            f"unresolved={rescue['unresolved']}"
        )

    print("\nPHYSICAL ADAPTERS AND TRAINING")
    packages = {}
    training = {}
    for candidate in CANDIDATES:
        package = load(CHECKPOINTS / "packages" / f"{candidate}.json")
        report = load(CHECKPOINTS / "adapters" / candidate / "training_report.json")
        if not package or not report:
            print(f"{candidate:<28} MISSING")
            continue
        packages[candidate] = package
        training[candidate] = report
        print(
            f"{candidate:<28} total={package['total_bytes']:,}; margin={package['margin_bytes']:,}; "
            f"records={report['records']}; weighting={report['weighting']}; "
            f"filter={report['filter_fraction']:.2f}; step={report['selected_step']}; "
            f"val={report['selected_validation_total']:.6f}"
        )

    print("\nGENERATION FUNNEL")
    print(f"{'run':<43}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}")
    print("-" * 83)
    tags = [f"b_{control}_n30" for control in CONTROLS]
    tags += [f"b_{candidate}_n30" for candidate in CANDIDATES]
    for tier in ("n100", "n560"):
        tags += [f"b_{control}_{tier}_{suffix}" for control in CONTROLS for suffix in ("a", "b")]
        tags += [
            f"b_{candidate}_{tier}_{suffix}"
            for candidate in CANDIDATES for suffix in ("a", "b")
        ]
    tags += [f"b_{control}_term65" for control in CONTROLS]
    tags += [f"b_{candidate}_term65" for candidate in CANDIDATES]
    runs = {}
    for tag in tags:
        row = overall(tag)
        if row is None:
            continue
        runs[tag] = row
        print(
            f"{tag:<43}{row['num_examples']:>5}{row['accuracy']:>8.3f}"
            f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
            f"{row['mean_generated_tokens']:>11.0f}"
        )

    selections = {
        tier: load(ROOT / f"live-selection-{tier}.json")
        for tier in ("n30", "n100", "n560")
    }
    print("\nFROZEN SELECTIONS")
    for tier, report in selections.items():
        print(f"  {tier}: {None if report is None else report['selected']}")
    paired_rows = {}
    if selections["n560"]:
        winner = selections["n560"]["selected"][0]
        compared = list(dict.fromkeys((winner, "rep_identity_384")))
        for candidate in compared:
            for control in CONTROLS:
                for tier in ("n560", "term65"):
                    row = paired(control, candidate, tier)
                    if row:
                        key = f"{candidate}:{control}:{tier}"
                        paired_rows[key] = row
                        print(f"  paired {candidate} vs {control} {tier}: {row}")

    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    print("none" if not diagnostics else "\n".join(diagnostics[-100:]))
    archive = {
        "format": "eaimath-round32-live-report-v1",
        "rescue": rescue,
        "packages": packages,
        "training": training,
        "runs": runs,
        "selections": selections,
        "paired": paired_rows,
        "diagnostics": diagnostics,
    }
    (ROOT / "live-archive.json").write_text(json.dumps(archive, indent=2) + "\n")
    print("ROUND 32 COMPLETE")


if __name__ == "__main__":
    main()
