#!/usr/bin/env python3
"""Collect proxy, physical, and matched-generation evidence for Round 30."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r30_structured_recovery")
ARTIFACTS = Path("checkpoints/r30/artifacts")
CANDIDATES = ("code_kl", "code_mixed", "code_geometry", "continuous_jsd", "progressive_kl")
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str) -> dict | None:
    value = load(ROOT / tag / "summary.json")
    return None if value is None else value.get("overall")


def main() -> None:
    print("ROUND 30 EVIDENCE")
    print("design: structured 7296-wide recovery; 5 physical arms; tau-1 offline teacher; repeated controls")
    teacher = load(ROOT / "live-teacher-cache.json")
    print("\nTEACHER CACHE")
    print("MISSING" if teacher is None else (
        f"records={teacher['records']}; positions={teacher['supervised_positions']:,}; "
        f"top-k={teacher['top_k']}; mass={teacher['mean_topk_probability_mass']:.6f}; "
        f"bytes={teacher['cache_bytes']:,}"
    ))
    print("\nPHYSICAL RECOVERY")
    artifacts = {}
    for candidate in CANDIDATES:
        report = load(ARTIFACTS / f"b_{candidate}.ptz.json")
        if report is None:
            print(f"{candidate:<20} MISSING OR PROXY-REJECTED")
            continue
        artifacts[candidate] = report
        physical = (
            report.get("cumulative_physical", {})
            if candidate == "progressive_kl"
            else report.get("physical", {})
        )
        selected = report.get("selected_validation", {})
        print(
            f"{candidate:<20} {report['disk_bytes']:,} bytes; margin={report['margin_bytes']:,}; "
            f"codes={physical.get('changed_fraction', 0):.6%}; "
            f"proxy={report.get('relative_selection_improvement', 0):+.3%}; "
            f"KL={selected.get('kl', float('nan')):.6f}; "
            f"geom={selected.get('geometry', float('nan')):.6f}; step={report.get('selected_step')}"
        )
    print("\nGENERATION FUNNEL")
    header = f"{'run':<38}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}"
    print(header); print("-" * len(header))
    tags = []
    for control in ("r13", "width7296"):
        tags.extend(f"b_{control}_n{tier}_{suffix}" for tier in (100, 560) for suffix in ("a", "b"))
    for candidate in CANDIDATES:
        tags.append(f"b_{candidate}_n30")
        tags.extend(f"b_{candidate}_n100_{suffix}" for suffix in ("a", "b"))
        tags.extend(f"b_{candidate}_n560_{suffix}" for suffix in ("a", "b"))
        tags.append(f"b_{candidate}_term65")
    runs = {}
    for tag in tags:
        value = overall(tag)
        if value is None:
            continue
        runs[tag] = value
        print(
            f"{tag:<38}{value['num_examples']:>5}{value['accuracy']:>8.3f}"
            f"{value['parse_rate']:>8.3f}{value['truncation_rate']:>8.3f}"
            f"{value['mean_generated_tokens']:>11.0f}"
        )
    selections = {
        tier: load(ROOT / f"live-selection-{tier}.json") for tier in ("n30", "n100", "n560")
    }
    print("\nFROZEN SELECTIONS")
    for tier, report in selections.items():
        print(f"  {tier}: {None if report is None else report['selected']}")
    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    if diagnostics:
        for row in diagnostics[-100:]:
            print(row)
    else:
        print("none")
    archive = {
        "format": "eaimath-round30-live-report-v1",
        "teacher": teacher,
        "artifacts": artifacts,
        "runs": runs,
        "selections": selections,
        "diagnostics": diagnostics,
    }
    (ROOT / "live-archive.json").write_text(json.dumps(archive, indent=2) + "\n")
    print("ROUND 30 COMPLETE")


if __name__ == "__main__":
    main()
