#!/usr/bin/env python3
"""Fail fast on a resumed or newly written physical Bucket-B artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.artifact import FORMAT, load_artifact
from eaimath.buckets import BY_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--expected-vocab-size", type=int, default=30_000)
    parser.add_argument("--expected-recipe", default="m3l3a8e8")
    parser.add_argument(
        "--ceiling-bytes",
        type=int,
        help="Explicit physical ceiling; omission preserves the historical Bucket-B ceiling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_artifact(args.artifact)
    disk_bytes = args.artifact.stat().st_size
    ceiling = (
        int(args.ceiling_bytes)
        if args.ceiling_bytes is not None
        else int(BY_NAME["B"].high_gb * 1e9)
    )
    if ceiling <= 0:
        raise SystemExit("--ceiling-bytes must be positive")
    keep = [int(value) for value in payload["keep_ids"].tolist()]
    problems = []
    if payload.get("format") != FORMAT or payload.get("recipe") != args.expected_recipe:
        problems.append(f"wrong format/recipe: {payload.get('format')} / {payload.get('recipe')}")
    if len(keep) != args.expected_vocab_size or len(keep) != len(set(keep)):
        problems.append(
            f"expected {args.expected_vocab_size:,} unique keep ids, found {len(keep):,}"
        )
    kinds = {entry.get("kind") for entry in payload.get("state_dict", {}).values()}
    if "gptq_codes" not in kinds or not ({"quant_rows", "raw_rows"} & kinds):
        problems.append(f"artifact is missing GPTQ codes or row-packed embedding: {sorted(kinds)}")
    if disk_bytes >= ceiling:
        problems.append(f"artifact {disk_bytes:,} bytes is not below B ceiling {ceiling:,}")
    report = payload.get("report", {})
    if report.get("gptq_code_capture_error", 0.0) != 0.0:
        problems.append(f"GPTQ code capture error is {report.get('gptq_code_capture_error')}")
    if report.get("max_abs_repack_error", 1.0) > 0.02:
        problems.append(f"repack error is {report.get('max_abs_repack_error')}")
    extension = payload.get("input_embedding_extension")
    if extension is not None:
        entry = extension.get("entry", {})
        target = extension.get("target")
        row_ids = entry.get("row_ids", [])
        raw_extra = row_ids.tolist() if hasattr(row_ids, "tolist") else row_ids
        extra = [int(value) for value in raw_extra]
        if target not in payload.get("state_dict", {}):
            problems.append(f"input extension target is absent from state_dict: {target}")
        if entry.get("kind") not in {"quant_rows", "raw_rows"}:
            problems.append(f"invalid input extension entry kind: {entry.get('kind')}")
        if len(extra) != len(set(extra)) or set(extra) & set(keep):
            problems.append("input extension row ids are duplicated or overlap output rows")
        expected_extra = int(extension.get("extra_rows", -1))
        expected_input = int(extension.get("input_vocab_size", -1))
        if expected_extra != len(extra) or expected_input != len(keep) + len(extra):
            problems.append(
                "input extension row counts disagree: "
                f"extra={len(extra):,}/{expected_extra:,}, input={expected_input:,}"
            )
        if int(extension.get("output_vocab_size", -1)) != len(keep):
            problems.append("input extension output vocabulary disagrees with keep ids")
        if report.get("input_vocab_size") != expected_input:
            problems.append("artifact report input vocabulary disagrees with extension")
        if report.get("input_extension_rows") != expected_extra:
            problems.append("artifact report extension-row count disagrees with extension")
    if problems:
        print("BUCKET-B ARTIFACT VALIDATION FAILED")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    args.keep_ids.write_text(json.dumps(keep))
    print(
        f"artifact validated: {disk_bytes:,} bytes ({disk_bytes / 1e9:.6f} GB), "
        f"margin {ceiling - disk_bytes:,} bytes, {len(keep):,} tokens"
    )


if __name__ == "__main__":
    main()
