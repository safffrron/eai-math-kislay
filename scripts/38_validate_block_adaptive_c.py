#!/usr/bin/env python3
"""Fail fast on a physical block-adaptive Bucket-C artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.adaptive_artifact import (
    FORMAT,
    load_block_adaptive_artifact,
    sha256_file,
    tensor_payload_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--ceiling-bytes", type=int, default=3_360_000_000)
    parser.add_argument("--expected-row-block", type=int, default=64)
    parser.add_argument("--expected-tensor-bytes", type=int)
    parser.add_argument(
        "--expected-scale-normalization", choices=("none", "pow2"), default="none"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_block_adaptive_artifact(args.artifact)
    report = payload["report"]
    tensor_bytes = tensor_payload_bytes(payload["state_dict"])
    disk_bytes = args.artifact.stat().st_size
    problems = []
    if payload.get("format") != FORMAT:
        problems.append(f"wrong format: {payload.get('format')}")
    if int(report.get("row_block", -1)) != args.expected_row_block:
        problems.append(f"wrong row block: {report.get('row_block')}")
    if args.expected_tensor_bytes is not None and tensor_bytes != args.expected_tensor_bytes:
        problems.append(
            f"tensor bytes {tensor_bytes:,} != expected {args.expected_tensor_bytes:,}"
        )
    if report.get("scale_normalization", "none") != args.expected_scale_normalization:
        problems.append(
            "wrong scale normalization: "
            f"{report.get('scale_normalization', 'none')} != "
            f"{args.expected_scale_normalization}"
        )
    if tensor_bytes >= args.ceiling_bytes or disk_bytes >= args.ceiling_bytes:
        problems.append(
            f"size outside ceiling {args.ceiling_bytes:,}: tensor={tensor_bytes:,}, disk={disk_bytes:,}"
        )
    if (
        report.get("error_reference") == "expanded_fake_quant"
        and float(report.get("max_abs_repack_error", 1.0)) > 0.02
    ):
        problems.append(f"repack error too large: {report.get('max_abs_repack_error')}")
    summary = {
        "format": payload.get("format"),
        "artifact": str(args.artifact),
        "sha256": sha256_file(args.artifact),
        "tensor_bytes": tensor_bytes,
        "disk_bytes": disk_bytes,
        "ceiling_bytes": args.ceiling_bytes,
        "tensor_margin": args.ceiling_bytes - tensor_bytes,
        "disk_margin": args.ceiling_bytes - disk_bytes,
        "row_block": report.get("row_block"),
        "selector_bytes": report.get("selector_bytes"),
        "max_abs_repack_error": report.get("max_abs_repack_error"),
        "max_repack_rmse": report.get("max_repack_rmse"),
        "max_abs_scale_storage_error": report.get("max_abs_scale_storage_error"),
        "max_scale_storage_rmse": report.get("max_scale_storage_rmse"),
        "scale_normalization": report.get("scale_normalization", "none"),
    }
    print(json.dumps(summary, indent=2))
    if problems:
        print("BLOCK-ADAPTIVE C ARTIFACT INVALID")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("block-adaptive C artifact validated")


if __name__ == "__main__":
    main()
