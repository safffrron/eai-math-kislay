#!/usr/bin/env python3
"""Build a dense evaluation checkpoint from a compressed shared+delta MLP form."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eaimath.delta_sharing import apply_delta_sharing
from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--share-factor", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--niter", type=int, default=1)
    parser.add_argument("--seed", type=int, default=6013)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.share_factor < 2:
        raise SystemExit("--share-factor must be at least 2")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")

    started = time.time()
    print(
        f"[delta-sharing] loading {args.model}; factor={args.share_factor}, "
        f"rank={args.rank}, randomized-SVD iterations={args.niter}"
    )
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    report = apply_delta_sharing(
        model,
        args.share_factor,
        args.rank,
        device=args.device,
        niter=args.niter,
        seed=args.seed,
    )
    report["model"] = args.model
    report["elapsed_seconds_before_save"] = round(time.time() - started, 1)
    print(
        f"[delta-sharing] represented MLP fraction={report['mlp_parameter_fraction']:.4f}; "
        f"mean weight error={report['mean_relative_weight_error']:.6f}; "
        f"max={report['max_relative_weight_error']:.6f}"
    )
    copied = save_checkpoint(
        model,
        args.out,
        source_model=args.model,
        cache_dir=args.cache_dir,
    )
    report["auxiliary_files"] = copied
    report["elapsed_seconds"] = round(time.time() - started, 1)
    (args.out / "delta_share_report.json").write_text(json.dumps(report, indent=2))
    print(f"[delta-sharing] wrote expanded evaluation checkpoint: {args.out}")
    print(f"[delta-sharing] report: {args.out / 'delta_share_report.json'}")


if __name__ == "__main__":
    main()
