#!/usr/bin/env python3
"""Blend independent Fisher fields into a scale-invariant consensus cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--mode", choices=("arithmetic", "geometric"), default="geometric")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def normalized(values: torch.Tensor) -> torch.Tensor:
    values = values.float().clamp_min(0)
    return values / values.mean().clamp_min(1e-30)


def blend(vectors: list[torch.Tensor], mode: str) -> torch.Tensor:
    fields = torch.stack([normalized(vector) for vector in vectors])
    if mode == "arithmetic":
        result = fields.mean(dim=0)
    elif mode == "geometric":
        result = fields.clamp_min(1e-30).log().mean(dim=0).exp()
    else:
        raise ValueError(mode)
    return normalized(result).to(torch.float32)


def main() -> None:
    args = parse_args()
    if len(args.inputs) < 2:
        raise SystemExit("--inputs requires at least two independent caches")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite consensus cache: {args.out}")
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in args.inputs]
    if any(payload.get("format") != "eaimath-fisher-sensitivity-v1" for payload in payloads):
        raise SystemExit("all inputs must be eaimath-fisher-sensitivity-v1 caches")
    for field in ("second_moments", "output_grad_second_moments"):
        names = [set(payload.get(field, {})) for payload in payloads]
        if not names[0] or any(current != names[0] for current in names[1:]):
            raise SystemExit(f"input caches do not share an identical {field} key set")

    second = {
        name: blend([payload["second_moments"][name] for payload in payloads], args.mode)
        for name in sorted(payloads[0]["second_moments"])
    }
    gradients = {
        name: blend(
            [payload["output_grad_second_moments"][name] for payload in payloads], args.mode
        )
        for name in sorted(payloads[0]["output_grad_second_moments"])
    }
    sources = [str(path) for path in args.inputs]
    payload = {
        "format": "eaimath-fisher-sensitivity-v1",
        "model": payloads[0].get("model"),
        "traces": payloads[0].get("traces"),
        "num_samples": sum(int(item.get("num_samples", 0)) for item in payloads),
        "max_length": payloads[0].get("max_length"),
        "seed": None,
        "loss_region": "tail_consensus",
        "tail_tokens": payloads[0].get("tail_tokens"),
        "tokens": sum(int(item.get("tokens", 0)) for item in payloads),
        "supervised_tokens": sum(int(item.get("supervised_tokens", 0)) for item in payloads),
        "mean_completion_loss": sum(
            float(item.get("mean_completion_loss", 0)) for item in payloads
        )
        / len(payloads),
        "selection_sha256": hashlib.sha256("\n".join(sources).encode()).hexdigest(),
        "second_moments": second,
        "output_grad_second_moments": gradients,
        "counts": {name: 1 for name in second},
        "output_grad_counts": {name: 1 for name in gradients},
        "blend_mode": args.mode,
        "source_caches": sources,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "second_moments",
            "output_grad_second_moments",
            "counts",
            "output_grad_counts",
        }
    }
    report["linear_modules"] = len(second)
    report["cache_bytes"] = args.out.stat().st_size
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
