#!/usr/bin/env python3
"""Validate Round-30 structured artifacts and their frozen proxy gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.artifact import load_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--expected-width", type=int, required=True)
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--min-improvement", type=float, default=0.002)
    parser.add_argument("--min-changed-fraction", type=float, default=1e-6)
    parser.add_argument("--physical-key", default="physical")
    parser.add_argument("--allow-step-zero", action="store_true")
    parser.add_argument(
        "--allow-oversize",
        action="store_true",
        help="Permit a discarded progressive-training intermediate above Bucket B.",
    )
    args = parser.parse_args()
    if not args.artifact.is_file() or not args.keep_ids.is_file():
        raise SystemExit("artifact or keep-id sidecar is missing")
    report_path = args.artifact.with_suffix(args.artifact.suffix + ".json")
    if not report_path.is_file():
        raise SystemExit("artifact report is missing")
    report = json.loads(report_path.read_text())
    if not args.allow_oversize and (
        args.artifact.stat().st_size >= 1_682_400_000 or not report.get("size_eligible")
    ):
        raise SystemExit("artifact is outside the conservative Bucket-B ceiling")
    keep = json.loads(args.keep_ids.read_text())
    if len(keep) != 30_000 or len(keep) != len(set(keep)):
        raise SystemExit("Round-30 artifact must retain exactly 30,000 unique token ids")
    payload = load_artifact(args.artifact)
    entries = [
        entry for entry in payload["state_dict"].values()
        if entry.get("kind") == "structured_axis"
    ]
    if len(entries) != 96:
        raise SystemExit(f"expected 96 structured tensors, found {len(entries)}")
    widths = {int(entry["indices"].numel()) for entry in entries}
    if widths != {args.expected_width}:
        raise SystemExit(f"unexpected structured widths: {sorted(widths)}")
    if args.trained:
        physical = report.get(args.physical_key) or {}
        if float(report.get("relative_selection_improvement", 0.0)) < args.min_improvement:
            raise SystemExit("held-out teacher objective did not clear the frozen improvement gate")
        if float(physical.get("changed_fraction", 0.0)) < args.min_changed_fraction:
            raise SystemExit("physical code motion did not clear the frozen mobility gate")
        if not args.allow_step_zero and int(report.get("selected_step", 0)) <= 0:
            raise SystemExit("training selected the unchanged step-zero artifact")
    print(
        f"Round-30 artifact PASS: {args.artifact.stat().st_size:,} bytes; "
        f"width={args.expected_width}; structured={len(entries)}; trained={args.trained}"
    )


if __name__ == "__main__":
    main()
