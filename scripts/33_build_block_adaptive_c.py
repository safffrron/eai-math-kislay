#!/usr/bin/env python3
"""Build a block-adaptive Bucket-C checkpoint under an exact byte budget.

Round 13 allocated one width per tensor. This refinement lets contiguous output
row blocks choose widths independently, charges one selector byte per adaptive
block, and still reconstructs an ordinary BF16 checkpoint for evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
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
    parser.add_argument(
        "--objective",
        choices=("activation", "weight", "fisher", "fisher_sqrt"),
        default="activation",
        help=(
            "weight uses plain squared error; activation weights input columns; "
            "fisher also weights output rows by completion-loss gradients; "
            "fisher_sqrt tempers the output-gradient field."
        ),
    )
    parser.add_argument("--budget", type=int, default=3_350_000_000)
    parser.add_argument("--row-block", type=int, choices=(4, 16, 32, 64, 128), required=True)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--base-allocation",
        type=Path,
        help=(
            "Optional prior block-adaptive report. Every block is constrained to "
            "retain or increase its prior width, turning allocation into a physically "
            "nested enhancement stream instead of a destructive global reshuffle."
        ),
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Write the exact allocation report without materializing a BF16 checkpoint.",
    )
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


def row_errors(
    original: torch.Tensor,
    restored: torch.Tensor,
    input_importance: torch.Tensor | None,
    output_importance: torch.Tensor | None = None,
    *,
    temper_output: bool = False,
) -> torch.Tensor:
    error = (original.float() - restored.float()).square()
    if input_importance is not None and input_importance.numel() == original.shape[-1]:
        weights = input_importance.to(error.device).float().clamp_min(0)
        weights = weights / weights.mean().clamp_min(1e-12)
        error.mul_(weights.reshape(1, -1))
    rows = error.sum(dim=1)
    if output_importance is not None and output_importance.numel() == original.shape[0]:
        weights = output_importance.to(error.device).float().clamp_min(0)
        weights = weights / weights.mean().clamp_min(1e-30)
        # A few completion tokens can create very large diagonal-Fisher
        # outliers. Bound their leverage, then optionally temper the field.
        weights = weights.clamp_max(100.0)
        if temper_output:
            weights = weights.sqrt()
        weights = weights / weights.mean().clamp_min(1e-30)
        rows.mul_(weights)
    return rows.cpu()


def aggregate(values: torch.Tensor, block: int) -> list[float]:
    return [float(values[start : start + block].sum()) for start in range(0, len(values), block)]


def main() -> None:
    args = parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")
    cache = torch.load(args.sensitivity_cache, map_location="cpu", weights_only=False)
    moments = cache.get("second_moments")
    if not isinstance(moments, dict) or not moments:
        raise SystemExit("sensitivity cache has no second_moments")
    gradient_moments = cache.get("output_grad_second_moments", {})
    if args.objective.startswith("fisher") and not gradient_moments:
        raise SystemExit(
            f"objective {args.objective} requires output_grad_second_moments"
        )
    base_report = None
    base_selected: dict[str, list[int]] = {}
    if args.base_allocation:
        base_report = json.loads(args.base_allocation.read_text())
        if base_report.get("format") != "eaimath-block-adaptive-c-v1":
            raise SystemExit("--base-allocation is not a block-adaptive C report")
        if int(base_report.get("row_block", -1)) != args.row_block:
            raise SystemExit("--base-allocation row block does not match --row-block")
        if int(base_report.get("group_size", -1)) != args.group_size:
            raise SystemExit("--base-allocation group size does not match --group-size")
        raw_selected = base_report.get("selected_bits")
        if not isinstance(raw_selected, dict) or not raw_selected:
            raise SystemExit("--base-allocation has no selected_bits")
        base_selected = {
            str(name): [int(bits) for bits in widths]
            for name, widths in raw_selected.items()
        }
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    excluded = re.compile(EXCLUDED)
    options: dict[str, list[Choice]] = {}
    layout: dict[str, dict] = {}
    seen: set[int] = set()
    sensitivity_hits = 0
    output_sensitivity_hits = 0
    base_choices: dict[str, Choice] = {}

    print(
        f"[block-adaptive-c] profiling row_block={args.row_block}, "
        f"objective={args.objective}",
        flush=True,
    )
    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters(), 1):
            if excluded.search(name):
                continue
            pointer = parameter.data_ptr()
            if pointer in seen:
                continue
            seen.add(pointer)
            bits_list = candidate_bits(name, parameter)
            adaptive = len(bits_list) > 1 and parameter.ndim == 2
            block = args.row_block if adaptive else max(1, parameter.shape[0])
            block_count = math.ceil(parameter.shape[0] / block) if parameter.ndim else 1
            module_name = name.removesuffix(".weight")
            input_importance = (
                moments.get(module_name) if args.objective != "weight" else None
            )
            output_importance = (
                gradient_moments.get(module_name)
                if args.objective.startswith("fisher")
                else None
            )
            if adaptive and input_importance is not None:
                sensitivity_hits += 1
            if adaptive and output_importance is not None:
                output_sensitivity_hits += 1
            target = parameter.detach().to(args.device)
            errors_by_bits: dict[int, list[float]] = {}
            for bits in bits_list:
                if bits >= 16:
                    errors_by_bits[bits] = [0.0] * block_count
                else:
                    restored = quantize_dequantize(
                        target,
                        QuantSpec(".*", bits, args.group_size),
                    )
                    errors_by_bits[bits] = aggregate(
                        row_errors(
                            target,
                            restored,
                            input_importance,
                            output_importance,
                            temper_output=args.objective == "fisher_sqrt",
                        ),
                        block,
                    )
                    del restored
            keys = []
            for block_index in range(block_count):
                start = block_index * block
                rows = min(block, parameter.shape[0] - start) if parameter.ndim else 1
                key = f"{name}#{block_index}"
                keys.append(key)
                choices = []
                base_bits = None
                if base_report is not None:
                    if name not in base_selected:
                        raise SystemExit(f"base allocation is missing parameter: {name}")
                    if len(base_selected[name]) != block_count:
                        raise SystemExit(
                            f"base allocation block count mismatch for {name}: "
                            f"{len(base_selected[name])} != {block_count}"
                        )
                    base_bits = base_selected[name][block_index]
                    if base_bits not in bits_list:
                        raise SystemExit(
                            f"base width {base_bits} for {key} is not in current choices "
                            f"{bits_list}"
                        )
                for bits in bits_list:
                    if base_bits is not None and bits < base_bits:
                        continue
                    if parameter.ndim >= 2:
                        stored = quantized_bytes(
                            (rows, parameter.shape[-1]), bits, args.group_size
                        )
                    else:
                        stored = parameter.numel() * 2
                    if adaptive:
                        stored += 1  # physical width selector
                    choices.append(
                        Choice(
                            bits=bits,
                            bytes=stored,
                            distortion=errors_by_bits[bits][block_index],
                        )
                    )
                if base_bits is not None:
                    base_choices[key] = next(
                        choice for choice in choices if choice.bits == base_bits
                    )
                options[key] = choices
            layout[name] = {
                "keys": keys,
                "block": block,
                "adaptive": adaptive,
                "component": component(name),
            }
            del target
            if index % 50 == 0:
                print(f"  profiled through parameter {index}: {name}", flush=True)

    print(f"[block-adaptive-c] allocating across {len(options):,} blocks", flush=True)
    selected, total_bytes = allocate(options, args.budget)
    print(
        f"[block-adaptive-c] selected {total_bytes:,}/{args.budget:,} bytes; "
        f"margin={args.budget - total_bytes:,}"
    )
    histogram: dict[str, Counter] = defaultdict(Counter)
    component_bytes = defaultdict(int)
    total_distortion = 0.0
    selected_report: dict[str, list[int]] = {}
    transition_histogram: Counter = Counter()
    upgraded_blocks = 0
    downgraded_blocks = 0
    upgraded_weights = 0
    base_total_bytes = sum(choice.bytes for choice in base_choices.values())
    base_total_distortion = sum(choice.distortion for choice in base_choices.values())
    named_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, info in layout.items():
            parameter = named_parameters[name]
            choices = [selected[key] for key in info["keys"]]
            widths = [choice.bits for choice in choices]
            selected_report[name] = widths
            for choice in choices:
                histogram[info["component"]][choice.bits] += 1
                component_bytes[info["component"]] += choice.bytes
                total_distortion += choice.distortion
            if base_report is not None:
                prior_widths = base_selected[name]
                for block_index, (before, after) in enumerate(zip(prior_widths, widths)):
                    transition_histogram[f"{before}->{after}"] += 1
                    if after > before:
                        upgraded_blocks += 1
                        start = block_index * info["block"]
                        rows = min(info["block"], parameter.shape[0] - start)
                        upgraded_weights += rows * parameter.shape[-1]
                    elif after < before:
                        downgraded_blocks += 1
            if args.report_only or min(widths) >= 16:
                continue
            target = parameter.data.to(args.device)
            output = target.clone()
            for bits in sorted(set(widths)):
                if bits >= 16:
                    continue
                restored = quantize_dequantize(
                    target,
                    QuantSpec(".*", bits, args.group_size),
                )
                for block_index, selected_bits in enumerate(widths):
                    if selected_bits != bits:
                        continue
                    start = block_index * info["block"]
                    stop = min(parameter.shape[0], start + info["block"])
                    output[start:stop].copy_(restored[start:stop])
                del restored
            parameter.data.copy_(output.to(parameter.device))
            del target, output

    if args.report_only:
        args.out.mkdir(parents=True, exist_ok=True)
    else:
        save_checkpoint(model, args.out, source_model=args.model, cache_dir=args.cache_dir)
    report = {
        "format": "eaimath-block-adaptive-c-v1",
        "model": args.model,
        "objective": args.objective,
        "sensitivity_cache": str(args.sensitivity_cache),
        "sensitivity_tensors_used": sensitivity_hits,
        "output_sensitivity_tensors_used": output_sensitivity_hits,
        "budget": args.budget,
        "total_bytes": total_bytes,
        "margin_bytes": args.budget - total_bytes,
        "row_block": args.row_block,
        "group_size": args.group_size,
        "selector_bytes": sum(len(info["keys"]) for info in layout.values() if info["adaptive"]),
        "total_distortion": total_distortion,
        "component_bytes": dict(component_bytes),
        "block_histogram": {
            label: {str(bits): count for bits, count in sorted(values.items())}
            for label, values in histogram.items()
        },
        "selected_bits": selected_report,
        "base_allocation": None if args.base_allocation is None else str(args.base_allocation),
        "base_total_bytes": None if base_report is None else base_total_bytes,
        "added_bytes": None if base_report is None else total_bytes - base_total_bytes,
        "base_total_distortion": None
        if base_report is None
        else base_total_distortion,
        "distortion_reduction": None
        if base_report is None
        else base_total_distortion - total_distortion,
        "upgrade_blocks": None if base_report is None else upgraded_blocks,
        "downgrade_blocks": None if base_report is None else downgraded_blocks,
        "upgraded_weights": None if base_report is None else upgraded_weights,
        "transition_histogram": None
        if base_report is None
        else dict(sorted(transition_histogram.items())),
        "report_only": args.report_only,
    }
    (args.out / "block_adaptive_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "selected_bits"}, indent=2))


if __name__ == "__main__":
    main()
