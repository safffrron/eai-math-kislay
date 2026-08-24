#!/usr/bin/env python3
"""Run and verify the exact Round-29 tile-rANS artifact audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.report.exists():
        raise SystemExit("refusing to overwrite tile-rANS output")
    started = time.time()
    payload = load_artifact(args.artifact)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        raw = Path(directory) / "artifact.raw.pt"
        decoded = Path(directory) / "artifact.decoded.pt"
        torch.save(payload, raw)
        source_hash = digest(raw)
        subprocess.run([str(args.codec), "encode", str(raw), str(args.out)], check=True)
        subprocess.run([str(args.codec), "decode", str(args.out), str(decoded)], check=True)
        decoded_hash = digest(decoded)
        if source_hash != decoded_hash:
            raise RuntimeError("tile-rANS round trip changed the serialized artifact")
        raw_bytes = raw.stat().st_size
    report = {
        "format": "eaimath-round29-tile-rans-v1",
        "source_artifact": str(args.artifact),
        "source_artifact_bytes": args.artifact.stat().st_size,
        "raw_serialized_bytes": raw_bytes,
        "tile_rans_bytes": args.out.stat().st_size,
        "saving_vs_source_bytes": args.artifact.stat().st_size - args.out.stat().st_size,
        "saving_vs_source_fraction": 1 - args.out.stat().st_size / args.artifact.stat().st_size,
        "raw_sha256": source_hash,
        "decoded_sha256": decoded_hash,
        "exact_roundtrip": True,
        "tile_bytes": 1 << 20,
        "frequency_total": 1 << 12,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
