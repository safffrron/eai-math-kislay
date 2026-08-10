#!/usr/bin/env python3
"""Fuse exact MLP gauge balancing into a Qwen3.5 checkpoint before compression."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eaimath.gauge import apply_mlp_gauge
from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verification-vectors", type=int, default=2)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")
    started = time.time()
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    report = apply_mlp_gauge(
        model,
        device=args.device,
        verification_vectors=args.verification_vectors,
    )
    report.update(
        {
            "source_model": args.model,
            "elapsed_seconds_before_save": round(time.time() - started, 1),
        }
    )
    # BF16 fusion introduces only rounding noise. Anything larger indicates a
    # wrong projection orientation and must stop before an expensive sweep.
    if report["max_verification_relative_l2"] > 0.01:
        raise SystemExit(
            "ABORT: gauge verification exceeded 1% relative L2: "
            f"{report['max_verification_relative_l2']:.6g}"
        )
    copied = save_checkpoint(
        model,
        args.out,
        source_model=args.model,
        cache_dir=args.cache_dir,
    )
    report["auxiliary_files"] = copied
    report["elapsed_seconds"] = round(time.time() - started, 1)
    (args.out / "gauge_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"gauge-fixed {report['modules']} MLPs; max verification relative L2="
        f"{report['max_verification_relative_l2']:.8g}; payload bytes=0"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
