#!/usr/bin/env python3
"""Measure exact lossless-coding headroom in a physical submission artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zlib
from pathlib import Path

import numpy as np
import torch

from eaimath.artifact import load_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=range(1, 10), default=6)
    return parser.parse_args()


def entropy_bits(raw: bytes) -> float:
    if not raw:
        return 0.0
    counts = np.bincount(np.frombuffer(raw, dtype=np.uint8), minlength=256)
    probabilities = counts[counts > 0] / len(raw)
    return float(-(probabilities * np.log2(probabilities)).sum() * len(raw))


def main() -> None:
    args = parse_args()
    payload = load_artifact(args.artifact)
    rows = []
    raw_total = 0
    compressed_total = 0
    entropy_total_bits = 0.0
    for name, entry in payload["state_dict"].items():
        for field, value in entry.items():
            if not isinstance(value, torch.Tensor) or value.dtype.is_floating_point:
                continue
            raw = value.detach().cpu().contiguous().numpy().tobytes()
            if not raw:
                continue
            compressed = zlib.compress(raw, level=args.level)
            if zlib.decompress(compressed) != raw:
                raise RuntimeError(f"lossless round-trip failed for {name}:{field}")
            theoretical_bits = entropy_bits(raw)
            rows.append(
                {
                    "name": name,
                    "field": field,
                    "raw_bytes": len(raw),
                    "zlib_bytes": len(compressed),
                    "zero_order_entropy_bytes": math.ceil(theoretical_bits / 8),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
            raw_total += len(raw)
            compressed_total += len(compressed)
            entropy_total_bits += theoretical_bits

    rows.sort(key=lambda row: row["raw_bytes"] - row["zlib_bytes"], reverse=True)
    artifact_bytes = args.artifact.stat().st_size
    report = {
        "artifact": str(args.artifact),
        "artifact_bytes": artifact_bytes,
        "integer_stream_bytes": raw_total,
        "zlib_bytes": compressed_total,
        "zlib_savings_bytes": raw_total - compressed_total,
        "zlib_projected_artifact_bytes": artifact_bytes - raw_total + compressed_total,
        "zero_order_entropy_bytes": math.ceil(entropy_total_bits / 8),
        "zero_order_headroom_bytes": raw_total - math.ceil(entropy_total_bits / 8),
        "interpretation": (
            "zlib is a conservative implemented control, not the final code. Promote rANS and "
            "rate-distortion reinvestment only when measured savings exceed 16 MB."
        ),
        "streams": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("ENTROPY AUDIT")
    print(f"artifact: {artifact_bytes:,} bytes")
    print(f"integer streams: {raw_total:,} bytes")
    print(
        f"zlib: {compressed_total:,} bytes; exact savings: "
        f"{raw_total - compressed_total:,} bytes"
    )
    print(
        f"zero-order lower bound: {math.ceil(entropy_total_bits / 8):,} bytes; "
        f"headroom: {raw_total - math.ceil(entropy_total_bits / 8):,} bytes"
    )
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()
