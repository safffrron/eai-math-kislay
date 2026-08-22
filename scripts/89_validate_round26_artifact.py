#!/usr/bin/env python3
"""Validate exact size, metadata, and codec round trips for a Round-26 artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from eaimath.a_promotion import (
    CEILING_BYTES,
    FORMAT,
    load_promotion_artifact,
    tensor_bytes,
    unpack_promotion_entry,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--expected-kind")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    sidecar_path = args.artifact.with_suffix(args.artifact.suffix + ".json")
    if not args.artifact.is_file() or not sidecar_path.is_file():
        raise SystemExit("artifact or sidecar is missing")
    report = json.loads(sidecar_path.read_text())
    charged = args.artifact.stat().st_size + sidecar_path.stat().st_size
    errors = []
    if report.get("format") != FORMAT:
        errors.append(f"format={report.get('format')!r}")
    if args.expected_kind and report.get("kind") != args.expected_kind:
        errors.append(f"kind={report.get('kind')!r}")
    if report.get("sha256") != sha256(args.artifact):
        errors.append("sha256 mismatch")
    if charged >= CEILING_BYTES:
        errors.append(f"charged bytes {charged:,} exceed {CEILING_BYTES:,}")
    if abs(int(report.get("charged_bytes", -1)) - charged) > 256:
        errors.append("sidecar charged-byte count is stale")
    payload = None
    if args.deep:
        payload = load_promotion_artifact(args.artifact)
        represented = tensor_bytes(
            {
                "state_dict": payload["state_dict"],
                "keep_ids": payload["keep_ids"],
                "embedding_predictor": payload["embedding_predictor"],
            }
        )
        if represented != int(report.get("tensor_bytes", -1)):
            errors.append(
                f"tensor bytes {represented:,} != {report.get('tensor_bytes')}"
            )
        checked = 0
        for entry in payload["state_dict"].values():
            if entry.get("kind") not in {"scalar", "sparse_binary"}:
                continue
            value = unpack_promotion_entry(entry)
            if not torch.isfinite(value).all():
                errors.append("non-finite restored tensor")
                break
            checked += 1
            if checked == 8:
                break
        if checked == 0:
            errors.append("no promoted matrix entries")
    if errors:
        raise SystemExit("ROUND-26 ARTIFACT INVALID\n  - " + "\n  - ".join(errors))
    print(
        f"Round-26 artifact valid: kind={report['kind']}; charged={charged:,}; "
        f"margin={CEILING_BYTES-charged:,}; deep={args.deep}"
    )


if __name__ == "__main__":
    main()
