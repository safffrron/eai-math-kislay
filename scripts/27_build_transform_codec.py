#!/usr/bin/env python3
"""Build a fixed-transform coefficient codec for a standard mixed-bit recipe.

This borrows transform coding from image/audio compression: an orthonormal,
metadata-free Walsh-Hadamard transform decorrelates each weight group, uniform
scalar quantization is applied to the coefficients, and the transform is
inverted before ordinary HF/vLLM evaluation. The compact representation stores
only coefficient codes and scales at the same nominal budget as the matched RTN
recipe.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from eaimath.extreme_quant import ExtremeSpec, apply_extreme_recipe
from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint

CONFIG_RE = re.compile(r"^m(\d+)l(\d+)a(\d+)e(\d+)$")


def parse_config(raw: str) -> dict[str, int]:
    match = CONFIG_RE.fullmatch(raw)
    if not match:
        raise argparse.ArgumentTypeError("config must look like m5l6a8e4")
    mlp, linear_attn, full_attn, embed = (int(value) for value in match.groups())
    return {
        "mlp": mlp,
        "linear_attn": linear_attn,
        "full_attn": full_attn,
        "embed": embed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--config", type=parse_config, default=parse_config("m5l6a8e4"))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.group_size < 2 or args.group_size & (args.group_size - 1):
        raise SystemExit("--group-size must be a power of two")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")

    started = time.time()
    print(f"[transform-codec] loading {args.model}; bits={args.config}")
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    specs = {
        component: ExtremeSpec(f"hadamard_int{bits}", group_size=args.group_size)
        for component, bits in args.config.items()
    }
    report = apply_extreme_recipe(
        model,
        specs,
        device=args.device,
        stored_vocab_rows=248_320,
        seed=6013,
    )
    report.update(
        {
            "format": "eaimath-fixed-hadamard-codec-v1",
            "model": args.model,
            "bits": args.config,
            "group_size": args.group_size,
            "fixed_transform": "orthonormal Walsh-Hadamard per input group",
            "transform_payload_bytes": 0,
            "elapsed_seconds_before_save": round(time.time() - started, 1),
        }
    )
    if not 1_680_000_000 < report["total_bytes"] < 3_360_000_000:
        raise SystemExit(
            f"ABORT: representation is {report['total_bytes']:,} bytes, outside Bucket C"
        )
    print(
        f"[transform-codec] representation={report['total_bytes']:,} bytes; "
        f"relative weight error={report['relative_weight_error']:.6f}"
    )
    copied = save_checkpoint(
        model,
        args.out,
        source_model=args.model,
        cache_dir=args.cache_dir,
    )
    report["auxiliary_files"] = copied
    report["elapsed_seconds"] = round(time.time() - started, 1)
    (args.out / "transform_codec_report.json").write_text(json.dumps(report, indent=2))
    print(f"[transform-codec] wrote {args.out}")


if __name__ == "__main__":
    main()
