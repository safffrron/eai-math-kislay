#!/usr/bin/env python3
"""Merge train-only activation second-moment caches with explicit weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument(
        "--weight",
        type=float,
        action="append",
        help="One positive weight per --input; defaults to equal weights.",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def merge_caches(paths: list[Path], weights: list[float] | None = None) -> dict:
    if not paths:
        raise ValueError("at least one sensitivity cache is required")
    weights = [1.0] * len(paths) if weights is None else weights
    if len(weights) != len(paths):
        raise ValueError("provide exactly one --weight per --input")
    if any(weight <= 0 for weight in weights):
        raise ValueError("all sensitivity weights must be positive")

    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    models = {payload.get("model") for payload in payloads}
    if len(models) != 1:
        raise ValueError(f"sensitivity caches use different models: {sorted(models)!r}")
    key_sets = [set(payload.get("second_moments", {})) for payload in payloads]
    if not key_sets[0] or any(keys != key_sets[0] for keys in key_sets[1:]):
        raise ValueError("sensitivity caches do not contain the same Linear modules")

    total_weight = sum(weights)
    normalized = [weight / total_weight for weight in weights]
    moments: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    for name in sorted(key_sets[0]):
        tensors = [payload["second_moments"][name].float() for payload in payloads]
        shapes = {tuple(tensor.shape) for tensor in tensors}
        if len(shapes) != 1:
            raise ValueError(f"shape mismatch for {name}: {sorted(shapes)!r}")
        moments[name] = sum(
            (tensor * weight for tensor, weight in zip(tensors, normalized)),
            torch.zeros_like(tensors[0]),
        )
        counts[name] = sum(int(payload.get("counts", {}).get(name, 0)) for payload in payloads)

    return {
        "format": "eaimath-sensitivity-merge-v1",
        "model": payloads[0].get("model"),
        "sources": [str(path) for path in paths],
        "source_weights": weights,
        "normalized_weights": normalized,
        "num_samples": sum(int(payload.get("num_samples", 0)) for payload in payloads),
        "tokens": sum(int(payload.get("tokens", 0)) for payload in payloads),
        "captured_positions": sum(
            int(payload.get("captured_positions", payload.get("tokens", 0)))
            for payload in payloads
        ),
        "second_moments": moments,
        "counts": counts,
    }


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite sensitivity cache: {args.out}")
    try:
        payload = merge_caches(args.input, args.weight)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {key: value for key, value in payload.items() if key not in {"second_moments", "counts"}}
    report.update(
        {
            "linear_modules": len(payload["second_moments"]),
            "cache_bytes": args.out.stat().st_size,
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
