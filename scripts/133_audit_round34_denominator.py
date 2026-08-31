#!/usr/bin/env python3
"""Freeze the explicit checkpoint-size denominator used by Round 34.

Historical rounds intentionally used 8.412 GB. Round 27 later resolved the
official Hugging Face BF16 weight files exactly. Round 34 adopts the stricter
weight-file reading of the TA's "fraction of the original checkpoint" wording,
without rewriting historical artifacts or silently using the larger all-file
repository total.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


RESOLVED_WEIGHT_BYTES = 9_319_828_096
RESOLVED_ALL_FILE_BYTES = 9_342_907_469
HISTORICAL_TEXT_ONLY_BYTES = 8_412_000_000
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def ceiling(percent: int, denominator: int = RESOLVED_WEIGHT_BYTES) -> int:
    if not 0 < percent <= 100:
        raise ValueError("percent must lie in (0, 100]")
    return denominator * percent // 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reset-archive",
        type=Path,
        default=Path("experiments/rounds/r27_measurement_reset/archived-summary.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--target-percent", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    frozen = json.loads(args.reset_archive.read_text())
    denominators = frozen.get("denominators", {})
    provenance = frozen.get("provenance", {})
    problems = []
    if int(denominators.get("resolved_hf_weight_files", -1)) != RESOLVED_WEIGHT_BYTES:
        problems.append("Round-27 resolved weight bytes differ from the frozen Round-34 constant")
    if int(denominators.get("resolved_hf_all_files", -1)) != RESOLVED_ALL_FILE_BYTES:
        problems.append("Round-27 all-file bytes differ from the frozen Round-34 constant")
    if int(denominators.get("historical_text_only", -1)) != HISTORICAL_TEXT_ONLY_BYTES:
        problems.append("Round-27 historical denominator differs from the frozen constant")
    if provenance.get("model_revision") != MODEL_REVISION:
        problems.append("Round-27 model revision differs from the frozen Qwen revision")
    if problems:
        raise SystemExit("DENOMINATOR AUDIT FAILED\n  - " + "\n  - ".join(problems))

    target_ceiling = ceiling(args.target_percent)
    report = {
        "format": "eaimath-round34-denominator-v1",
        "model": "Qwen/Qwen3.5-4B",
        "model_revision": MODEL_REVISION,
        "source": str(args.reset_archive),
        "source_sha256": sha256(args.reset_archive),
        "accounting_assumption": (
            "TA wording 'compressed checkpoint size is X% of the original checkpoint size'; "
            "use the exact official BF16 weight-file bytes and exclude non-weight repository files"
        ),
        "historical_text_only_bytes": HISTORICAL_TEXT_ONLY_BYTES,
        "resolved_hf_weight_file_bytes": RESOLVED_WEIGHT_BYTES,
        "resolved_hf_all_file_bytes": RESOLVED_ALL_FILE_BYTES,
        "target_percent": args.target_percent,
        "ceiling_formula": f"floor({args.target_percent}/100 * {RESOLVED_WEIGHT_BYTES})",
        "ceiling_bytes": target_ceiling,
        "historical_ceiling_bytes": HISTORICAL_TEXT_ONLY_BYTES * args.target_percent // 100,
        "additional_bytes_under_stated_interpretation": (
            target_ceiling - HISTORICAL_TEXT_ONLY_BYTES * args.target_percent // 100
        ),
    }
    if args.artifact is not None:
        if not args.artifact.is_file():
            raise SystemExit(f"artifact does not exist: {args.artifact}")
        size = args.artifact.stat().st_size
        report["artifact"] = {
            "path": str(args.artifact),
            "sha256": sha256(args.artifact),
            "disk_bytes": size,
            "margin_bytes": target_ceiling - size,
            "eligible": size < target_ceiling,
            "percent_of_resolved_weights": 100.0 * size / RESOLVED_WEIGHT_BYTES,
            "percent_of_historical_text_only": 100.0 * size / HISTORICAL_TEXT_ONLY_BYTES,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.artifact is not None and not report["artifact"]["eligible"]:
        raise SystemExit("artifact is outside the explicit Round-34 ceiling")


if __name__ == "__main__":
    main()
