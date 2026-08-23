#!/usr/bin/env python3
"""Collect paste-ready evidence for the Round-28 post-reset campaign."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r28_global_frontier")
ARTIFACTS = Path("checkpoints/r28/artifacts")
MODES = (
    "scale", "ste", "fourier", "fourier_scale",
    "global_ste", "global_ste_conf", "global_fourier", "global_fourier_conf",
)
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str) -> dict | None:
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def row(tag: str, label: str, value: dict) -> str:
    return (
        f"{tag:<34}{label:<12}{value['num_examples']:>5}{value['accuracy']:>8.3f}"
        f"{value['parse_rate']:>8.3f}{value['truncation_rate']:>8.3f}"
        f"{value['mean_generated_tokens']:>11.0f}"
    )


def main() -> None:
    print("ROUND 28 EVIDENCE")
    print("design: 8 breadth screens + 4 exact-grid all-matrix QAD arms + repeated physical funnel")
    print("\nBREADTH PREMISE SCREENS")
    breadth = {}
    for path in sorted((ROOT / "breadth").glob("*.json")):
        value = load(path)
        if value is None:
            continue
        breadth[path.stem] = value
        print(
            f"{path.stem:<22} pass={str(value['passed_frozen_gate']):<5} "
            f"nmse={value['mean_activation_nmse']:.5f} "
            f"mse improvement={value['mean_activation_mse_improvement']:+.2%}"
        )

    print("\nPHYSICAL QAD ARTIFACTS")
    artifacts = {}
    for mode in MODES:
        value = load(ARTIFACTS / f"b_qad_{mode}.ptz.json")
        if value is None:
            print(f"{mode:<18} MISSING")
            continue
        artifacts[mode] = value
        if "qad_changed_fraction" in value:
            detail = (
                f"code change={value['qad_changed_fraction']:.5%}; "
                f"weighted MSE reduction={value['qad_relative_mse_reduction']:.2%}"
            )
        else:
            physical = value.get("physical", {})
            detail = (
                f"code change={float(physical.get('changed_fraction', 0)):.5%}; "
                f"held-out JSD {value.get('baseline_validation_jsd_t2', float('nan')):.6f}"
                f"->{value.get('selected_validation_jsd_t2', float('nan')):.6f}"
            )
        print(f"{mode:<18} {value['disk_bytes']:,} bytes; margin={value['margin_bytes']:,}; {detail}")

    print("\nGENERATION FUNNEL")
    header = f"{'run':<34}{'tier':<12}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}"
    print(header)
    print("-" * len(header))
    runs = {}
    tags = ["b_r13_n100_a", "b_r13_n100_b", "b_r13_n560_a", "b_r13_n560_b"]
    for mode in MODES:
        tags.append(f"b_qad_{mode}_n30")
        tags.extend(f"b_qad_{mode}_n100_{suffix}" for suffix in ("a", "b"))
        tags.extend(f"b_qad_{mode}_n560_{suffix}" for suffix in ("a", "b"))
        tags.append(f"b_qad_{mode}_term65")
    for tag in tags:
        value = overall(tag)
        if value is None:
            continue
        runs[tag] = value
        tier = "65k" if tag.endswith("term65") else "n" + tag.rsplit("n", 1)[-1].rstrip("_ab")
        print(row(tag, tier, value))

    selections = {
        tier: load(ROOT / f"live-selection-{tier}.json") for tier in ("n30", "n100", "n560")
    }
    print("\nFROZEN SELECTIONS")
    for tier, value in selections.items():
        print(f"  {tier}: {None if value is None else value['selected']}")

    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    if diagnostics:
        for value in diagnostics[-80:]:
            print(value)
    else:
        print("none")

    report = {
        "format": "eaimath-round28-report-v1",
        "status": "complete",
        "breadth": breadth,
        "artifacts": artifacts,
        "runs": runs,
        "selections": selections,
        "diagnostics": diagnostics,
    }
    (ROOT / "archived-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ROUND 28 COMPLETE")


if __name__ == "__main__":
    main()
