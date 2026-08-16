#!/usr/bin/env python3
"""Pack a Round-14 block-adaptive BF16 checkpoint into the physical C artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eaimath.adaptive_artifact import (
    pack_block_adaptive_state,
    save_block_adaptive_artifact,
)
from eaimath.model import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Unquantized learned source checkpoint to physically quantize"
    )
    parser.add_argument(
        "--reference-model",
        default=None,
        help="Expanded Round-14 fake-quant checkpoint used to measure repack equivalence",
    )
    parser.add_argument("--allocation-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--scale-normalization",
        choices=("none", "pow2"),
        default="none",
        help="Store raw FP16 scales or same-byte power-of-two-normalized FP16 scales.",
    )
    parser.add_argument(
        "--ceiling-bytes",
        type=int,
        default=3_360_000_000,
        help="Conservative physical C ceiling; both tensor and disk sizes must be below it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite artifact: {args.out}")
    allocation = json.loads(args.allocation_report.read_text())
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    reference = None
    if args.reference_model:
        reference = load_model(
            args.reference_model,
            dtype="bfloat16",
            device_map=None,
            cache_dir=args.cache_dir,
            multimodal=True,
        )
    payload, report = pack_block_adaptive_state(
        model.state_dict(),
        allocation,
        reference_state_dict=reference.state_dict() if reference is not None else None,
        scale_normalization=args.scale_normalization,
    )
    saved = save_block_adaptive_artifact(payload, args.out)
    combined = {**report, **saved, "artifact": str(args.out)}
    print(json.dumps(combined, indent=2))
    problems = []
    if int(combined["tensor_bytes"]) >= args.ceiling_bytes:
        problems.append(
            f"tensor payload {combined['tensor_bytes']:,} >= ceiling {args.ceiling_bytes:,}"
        )
    if int(combined["disk_bytes"]) >= args.ceiling_bytes:
        problems.append(f"disk file {combined['disk_bytes']:,} >= ceiling {args.ceiling_bytes:,}")
    if args.reference_model and float(combined["max_abs_repack_error"]) > 0.02:
        problems.append(
            "repacking changed the evaluated BF16 source by more than 0.02: "
            f"{combined['max_abs_repack_error']:.8g}"
        )
    del model, reference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if problems:
        print("PHYSICAL BLOCK-ADAPTIVE C VALIDATION FAILED")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print(
        "physical block-adaptive C ready: "
        f"tensor={combined['tensor_bytes']:,}, disk={combined['disk_bytes']:,}, "
        f"margin={args.ceiling_bytes - max(combined['tensor_bytes'], combined['disk_bytes']):,}, "
        f"scale_error={combined['max_abs_scale_storage_error']:.8g}"
    )


if __name__ == "__main__":
    main()
