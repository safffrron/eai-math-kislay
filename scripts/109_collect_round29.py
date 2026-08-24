#!/usr/bin/env python3
"""Collect paste-ready evidence for the Round-29 physical frontier."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r29_physical_frontier")
ARTIFACTS = Path("checkpoints/r29/artifacts")
CANDIDATES = (
    "astc20", "astc50", "slim_r8", "slim_r32",
    "patch_r8", "patch_r32", "width_k7296", "width_k6912",
)
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str) -> dict | None:
    value = load(ROOT / tag / "summary.json")
    return None if value is None else value.get("overall")


def main() -> None:
    print("ROUND 29 EVIDENCE")
    print("design: 8 physical representation arms + exact tile-rANS + repeated matched controls")
    print("\nPHYSICAL ARTIFACTS")
    artifacts = {}
    for candidate in CANDIDATES:
        value = load(ARTIFACTS / f"b_{candidate}.ptz.json")
        if value is None:
            print(f"{candidate:<18} MISSING")
            continue
        artifacts[candidate] = value
        reports = value.get("codec_reports", {})
        rmse = [float(row["rmse"]) for row in reports.values() if isinstance(row, dict) and "rmse" in row]
        detail = "" if not rmse else f"; mean tensor RMSE={sum(rmse)/len(rmse):.6f}"
        print(
            f"{candidate:<18} {value['disk_bytes']:,} bytes; "
            f"margin={value['margin_bytes']:,}; modified={value['modified_tensors']}{detail}"
        )
    rans = load(ROOT / "tile-rans-report.json")
    print("\nLOSSLESS TILE CODEC")
    if rans:
        print(
            f"exact={rans['exact_roundtrip']}; tile-rANS={rans['tile_rans_bytes']:,}; "
            f"source zlib={rans['source_artifact_bytes']:,}; "
            f"delta={rans['saving_vs_source_bytes']:+,} bytes"
        )
    else:
        print("MISSING")

    print("\nGENERATION FUNNEL")
    header = f"{'run':<34}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}"
    print(header); print("-" * len(header))
    tags = [f"b_r13_{tier}_{suffix}" for tier in ("n100", "n560") for suffix in ("a", "b")]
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
            f"{tag:<34}{value['num_examples']:>5}{value['accuracy']:>8.3f}"
            f"{value['parse_rate']:>8.3f}{value['truncation_rate']:>8.3f}"
            f"{value['mean_generated_tokens']:>11.0f}"
        )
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
        for value in diagnostics[-80:]: print(value)
    else:
        print("none")
    report = {
        "format": "eaimath-round29-report-v1",
        "status": "complete",
        "artifacts": artifacts,
        "tile_rans": rans,
        "runs": runs,
        "selections": selections,
        "diagnostics": diagnostics,
    }
    # This is GPU-side live evidence, not the reviewed research freeze.  Keep
    # it under the ignored live-* namespace so a later commit of the analyzed
    # archived-summary.json cannot block `git pull` on Pandu.
    (ROOT / "live-archive.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ROUND 29 COMPLETE")


if __name__ == "__main__":
    main()
