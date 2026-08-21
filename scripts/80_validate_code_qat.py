#!/usr/bin/env python3
"""Validate a direct-code-QAT artifact, its accounting and realized changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.artifact import load_artifact
from eaimath.buckets import BY_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--allow-zero-changes", action="store_true")
    args = parser.parse_args()
    payload = load_artifact(args.artifact)
    report = payload.get("report", {})
    problems = []
    if report.get("refinement") != "direct_realized_gptq_code_qat_v1":
        problems.append("artifact is not marked as direct realized-code QAT")
    if "+codeqat-" not in str(payload.get("recipe")):
        problems.append("recipe has no code-QAT suffix")
    changes = int(report.get("code_qat_changed_codes", -1))
    if changes < 0 or (changes == 0 and not args.allow_zero_changes):
        problems.append(f"invalid realized changed-code count: {changes}")
    keep = [int(value) for value in payload.get("keep_ids", []).tolist()]
    expected_keep = json.loads(args.keep_ids.read_text())
    if keep != expected_keep:
        problems.append("artifact and keep-id sidecar disagree")
    disk = args.artifact.stat().st_size
    ceiling = int(BY_NAME["B"].high_gb * 1e9)
    if disk >= ceiling:
        problems.append(f"artifact is outside B: {disk:,} >= {ceiling:,}")
    if problems:
        print("DIRECT CODE-QAT ARTIFACT INVALID")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print(
        f"direct code-QAT artifact valid: {disk:,} bytes; margin {ceiling-disk:,}; "
        f"changed codes {changes:,}; recipe={payload['recipe']}"
    )
    if changes == 0:
        print("WARNING: training selected the unchanged physical code map; retain only as a control")


if __name__ == "__main__":
    main()
