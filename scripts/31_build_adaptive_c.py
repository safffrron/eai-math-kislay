#!/usr/bin/env python3
"""Build a per-tensor rate--distortion Bucket-C checkpoint.

Each text matrix receives several legal bit choices.  A monotone byte allocator
spends the exact 3.35 GB research budget on the next tensor upgrade with the
largest reduction in either activation-weighted or plain weight distortion.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint
from eaimath.quantize import EXCLUDED, PROTECTED, QuantSpec, quantize_dequantize
from eaimath.rate_distortion import Choice, allocate, quantized_bytes

EMBED = re.compile(r"embed_tokens|lm_head")
LINEAR = re.compile(r"linear_attn")
ATTN = re.compile(r"self_attn")
MLP = re.compile(r"\.mlp\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sensitivity-cache", type=Path, required=True)
    parser.add_argument("--objective", choices=("activation", "weight"), required=True)
    parser.add_argument("--budget", type=int, default=3_350_000_000)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def component(name: str) -> str:
    if EMBED.search(name):
        return "embed"
    if LINEAR.search(name):
        return "linear_attn"
    if ATTN.search(name):
        return "full_attn"
    if MLP.search(name):
        return "mlp"
    return "other"


def candidate_bits(name: str, tensor: torch.Tensor) -> tuple[int, ...]:
    if tensor.ndim != 2 or not name.endswith(".weight") or re.search(PROTECTED.pattern, name):
        return (16,)
    return {
        "embed": (4,),
        "mlp": (4, 5, 6, 8),
        "linear_attn": (5, 6, 8),
        "full_attn": (8, 12, 16),
        "other": (16,),
    }[component(name)]


def distortion(
    original: torch.Tensor,
    restored: torch.Tensor,
    importance: torch.Tensor | None,
) -> float:
    error = (original.float() - restored.float()).square()
    if importance is not None and original.ndim == 2 and importance.numel() == original.shape[-1]:
        weights = importance.to(error.device).float().clamp_min(0)
        weights = weights / weights.mean().clamp_min(1e-12)
        error = error * weights.reshape(1, -1)
    return float(error.sum())


def main() -> None:
    args = parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")
    cache = torch.load(args.sensitivity_cache, map_location="cpu", weights_only=False)
    moments = cache.get("second_moments")
    if not isinstance(moments, dict) or not moments:
        raise SystemExit("sensitivity cache has no second_moments")
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    excluded = re.compile(EXCLUDED)
    options: dict[str, list[Choice]] = {}
    seen: set[int] = set()
    sensitivity_hits = 0

    print(f"[adaptive-c] profiling choices with objective={args.objective}")
    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters(), 1):
            if excluded.search(name):
                continue
            pointer = parameter.data_ptr()
            if pointer in seen:
                continue
            seen.add(pointer)
            module_name = name.removesuffix(".weight")
            importance = moments.get(module_name) if args.objective == "activation" else None
            if importance is not None:
                sensitivity_hits += 1
            target = parameter.detach().to(args.device)
            rows = []
            for bits in candidate_bits(name, parameter):
                if bits >= 16:
                    error = 0.0
                else:
                    restored = quantize_dequantize(
                        target,
                        QuantSpec(".*", bits, args.group_size),
                    )
                    error = distortion(target, restored, importance)
                    del restored
                rows.append(
                    Choice(
                        bits=bits,
                        bytes=quantized_bytes(tuple(parameter.shape), bits, args.group_size),
                        distortion=error,
                    )
                )
            options[name] = rows
            del target
            if index % 50 == 0:
                print(f"  profiled through parameter {index}: {name}")

    selected, total_bytes = allocate(options, args.budget)
    print(
        f"[adaptive-c] selected {total_bytes:,}/{args.budget:,} bytes; "
        f"margin={args.budget - total_bytes:,}"
    )
    component_bytes = defaultdict(int)
    histogram: dict[str, Counter] = defaultdict(Counter)
    total_distortion = 0.0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in selected:
                continue
            choice = selected[name]
            label = component(name)
            component_bytes[label] += choice.bytes
            histogram[label][choice.bits] += parameter.numel()
            total_distortion += choice.distortion
            if choice.bits < 16:
                target = parameter.data.to(args.device)
                restored = quantize_dequantize(
                    target,
                    QuantSpec(".*", choice.bits, args.group_size),
                )
                parameter.data.copy_(restored.to(parameter.device))

    save_checkpoint(model, args.out, source_model=args.model, cache_dir=args.cache_dir)
    report = {
        "format": "eaimath-adaptive-c-v1",
        "model": args.model,
        "objective": args.objective,
        "sensitivity_cache": str(args.sensitivity_cache),
        "sensitivity_tensors_used": sensitivity_hits,
        "budget": args.budget,
        "total_bytes": total_bytes,
        "margin_bytes": args.budget - total_bytes,
        "group_size": args.group_size,
        "total_distortion": total_distortion,
        "component_bytes": dict(component_bytes),
        "bit_histogram_parameters": {
            label: {str(bits): count for bits, count in sorted(values.items())}
            for label, values in histogram.items()
        },
        "selected": {
            name: {
                "bits": choice.bits,
                "bytes": choice.bytes,
                "distortion": choice.distortion,
            }
            for name, choice in selected.items()
        },
    }
    (args.out / "adaptive_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "selected"}, indent=2))


if __name__ == "__main__":
    main()
