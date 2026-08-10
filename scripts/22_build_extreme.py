#!/usr/bin/env python3
"""Build one dense evaluation restore of a compact Bucket-A representation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eaimath.extreme_quant import ExtremeSpec, apply_extreme_recipe
from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint


def spec(kind: str, group: int = 256, **kwargs) -> ExtremeSpec:
    return ExtremeSpec(kind=kind, group_size=group, **kwargs)


PRESETS: dict[str, dict[str, ExtremeSpec]] = {
    # Scalar-grid controls. Ternary uses five-trits-per-byte accounting rather
    # than pretending a base-3 value occupies a convenient power-of-two width.
    "ternary_uniform": {
        "mlp": spec("ternary"),
        "linear_attn": spec("ternary"),
        "full_attn": spec("ternary"),
        "embed": spec("int8"),
    },
    "ternary_protect_attn": {
        "mlp": spec("ternary"),
        "linear_attn": spec("ternary"),
        "full_attn": spec("int2", 128),
        "embed": spec("int6"),
    },
    "ternary_mlp_binary_gdn": {
        "mlp": spec("ternary"),
        "linear_attn": spec("binary"),
        "full_attn": spec("int3", 128),
        "embed": spec("int8"),
    },
    # Sparse residual controls: preserve the largest binary reconstruction
    # errors exactly and charge both their BF16 value and in-group position.
    "sparse2_protect_attn": {
        "mlp": spec("sparse_binary", 128, outliers=2),
        "linear_attn": spec("sparse_binary", 128, outliers=2),
        "full_attn": spec("int3", 128),
        "embed": spec("int8"),
    },
    "sparse4_mlp": {
        "mlp": spec("sparse_binary", 128, outliers=4),
        "linear_attn": spec("sparse_binary", 128, outliers=2),
        "full_attn": spec("int2", 128),
        "embed": spec("int4"),
    },
    # Residual vector codebooks. K=16 and d=8 contribute 0.5 bpw per
    # codebook; sequential books encode the residual left by earlier books.
    "vq1_uniform": {
        "mlp": spec("vector", codebooks=2),
        "linear_attn": spec("vector", codebooks=2),
        "full_attn": spec("vector", codebooks=2),
        "embed": spec("int8"),
    },
    "vq15_uniform": {
        "mlp": spec("vector", codebooks=3),
        "linear_attn": spec("vector", codebooks=3),
        "full_attn": spec("vector", codebooks=3),
        "embed": spec("int8"),
    },
    "vq15_protect_attn": {
        "mlp": spec("vector", codebooks=3),
        "linear_attn": spec("vector", codebooks=2),
        "full_attn": spec("int3", 128),
        "embed": spec("int8"),
    },
    "vq1_mlp_protect_gdn": {
        "mlp": spec("vector", codebooks=2),
        "linear_attn": spec("int2", 128),
        "full_attn": spec("int3", 128),
        "embed": spec("int8"),
    },
    "vq15_sparse_gdn": {
        "mlp": spec("vector", codebooks=3),
        "linear_attn": spec("sparse_binary", 128, outliers=2),
        "full_attn": spec("int3", 128),
        "embed": spec("int8"),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stored-vocab-rows", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=6013)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1_000 <= args.stored_vocab_rows <= 248_320:
        raise SystemExit("--stored-vocab-rows must be between 1,000 and 248,320")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")

    started = time.time()
    print(f"[extreme] loading {args.model}; preset={args.preset}")
    # Keep the checkpoint on CPU and move one tensor at a time to the selected
    # GPU. This caps VRAM even during vector-codebook assignment.
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    report = apply_extreme_recipe(
        model,
        PRESETS[args.preset],
        device=args.device,
        stored_vocab_rows=args.stored_vocab_rows,
        seed=args.seed,
    )
    report.update(
        {
            "model": args.model,
            "preset": args.preset,
            "elapsed_seconds_before_save": round(time.time() - started, 1),
        }
    )
    print(
        f"[extreme] compact representation={report['total_gb']:.6f} GB / "
        f"{report['effective_bits_per_weight']:.4f} bpw; "
        f"relative weight error={report['relative_weight_error']:.6f}"
    )
    if report["total_bytes"] > 840_000_000:
        raise SystemExit(
            f"ABORT: {args.preset} is {report['total_bytes']:,} bytes, "
            "outside Bucket A's conservative 840,000,000-byte ceiling"
        )

    copied = save_checkpoint(
        model,
        args.out,
        source_model=args.model,
        cache_dir=args.cache_dir,
    )
    report["auxiliary_files"] = copied
    report["elapsed_seconds"] = round(time.time() - started, 1)
    (args.out / "extreme_report.json").write_text(json.dumps(report, indent=2))
    print(f"[extreme] wrote expanded evaluation checkpoint: {args.out}")
    print(f"[extreme] report: {args.out / 'extreme_report.json'}")


if __name__ == "__main__":
    main()
