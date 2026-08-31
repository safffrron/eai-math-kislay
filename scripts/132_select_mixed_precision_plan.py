#!/usr/bin/env python3
"""Select deterministic nested W3/W4 GPTQ module plans from train-only sensitivity.

The output is consumed by ``scripts/10_build_gptq.py --module-bit-plan``.  A
PyTorch sensitivity cache may contain ``second_moments`` and optional
``output_grad_second_moments`` mappings.  JSON inputs may expose the same
mappings, a ``scores`` mapping, a ``modules`` mapping, or a flat module-score
mapping.  Only exact MLP module names are eligible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch


SUPPORTED_GPTQ_BITS = (2, 3, 4, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument(
        "--strategy",
        choices=("mean", "max", "rms", "sum", "fisher"),
        default="mean",
        help="Reduction used to rank modules. `fisher` multiplies mean input and "
        "mean output-gradient second moments.",
    )
    parser.add_argument(
        "--upgrade-count",
        type=int,
        nargs="+",
        required=True,
        help="One or more nested top-K MLP upgrade counts.",
    )
    parser.add_argument("--base-bits", type=int, choices=SUPPORTED_GPTQ_BITS, default=3)
    parser.add_argument("--upgrade-bits", type=int, choices=SUPPORTED_GPTQ_BITS, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _is_mlp_module(name: str) -> bool:
    return ".mlp." in name and name.rsplit(".", 1)[-1] in {
        "gate_proj",
        "up_proj",
        "down_proj",
    }


def _canonical_module_name(raw_name: Any) -> str | None:
    if not isinstance(raw_name, str):
        return None
    name = raw_name.removesuffix(".weight")
    return name if _is_mlp_module(name) else None


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu()
    return torch.as_tensor(value, dtype=torch.float32)


def _reduce(value: Any, strategy: str) -> float:
    tensor = _as_tensor(value)
    if tensor.numel() == 0:
        raise ValueError("cannot rank an empty sensitivity tensor")
    if strategy == "mean":
        score = tensor.mean()
    elif strategy == "max":
        score = tensor.max()
    elif strategy == "rms":
        score = tensor.square().mean().sqrt()
    elif strategy == "sum":
        score = tensor.sum()
    else:
        raise ValueError(f"unsupported direct reduction: {strategy}")
    return float(score.item())


def _mapping_from_report(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("scores", "modules", "sensitivity", "second_moments"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return payload


def rank_mlp_modules(payload: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
    """Return a deterministic descending sensitivity ranking of exact MLP names."""
    if not isinstance(payload, dict):
        raise ValueError("sensitivity payload must be a mapping")
    values = _mapping_from_report(payload)
    gradients = payload.get("output_grad_second_moments", {})
    if strategy == "fisher" and not isinstance(gradients, dict):
        raise ValueError("fisher strategy requires an output_grad_second_moments mapping")

    scores: dict[str, float] = {}
    for raw_name, raw_value in values.items():
        name = _canonical_module_name(raw_name)
        if name is None:
            continue
        value = raw_value
        if isinstance(value, dict):
            # Report-style module records can publish a named strategy or a
            # generic score without materializing the original moment tensor.
            value = value.get(strategy, value.get("score", value.get("sensitivity")))
            if value is None:
                raise ValueError(f"module report for {name!r} has no usable score")

        if strategy == "fisher":
            grad_value = gradients.get(raw_name)
            if grad_value is None and isinstance(raw_name, str) and raw_name.endswith(".weight"):
                grad_value = gradients.get(raw_name.removesuffix(".weight"))
            if grad_value is None:
                raise ValueError(f"fisher strategy is missing output gradients for {name!r}")
            score = _reduce(value, "mean") * _reduce(grad_value, "mean")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            score = float(value)
        else:
            score = _reduce(value, strategy)

        if not math.isfinite(score) or score < 0:
            raise ValueError(f"invalid sensitivity score {score!r} for {name!r}")
        if name in scores:
            raise ValueError(f"duplicate canonical MLP module name: {name!r}")
        scores[name] = score

    if not scores:
        raise ValueError("sensitivity payload contains no recognized MLP projection modules")
    ordered = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    return [
        {"rank": index, "module": name, "score": score}
        for index, (name, score) in enumerate(ordered, 1)
    ]


def build_plan_bundle(
    ranking: list[dict[str, Any]],
    *,
    upgrade_counts: list[int],
    base_bits: int,
    upgrade_bits: int,
) -> dict[str, Any]:
    if base_bits not in SUPPORTED_GPTQ_BITS or upgrade_bits not in SUPPORTED_GPTQ_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_GPTQ_BITS}")
    if upgrade_bits <= base_bits:
        raise ValueError("--upgrade-bits must be greater than --base-bits")
    counts = sorted(set(upgrade_counts))
    if not counts or counts[0] <= 0:
        raise ValueError("all --upgrade-count values must be positive")
    if counts[-1] > len(ranking):
        raise ValueError(
            f"requested {counts[-1]} upgrades but only {len(ranking)} MLP modules are eligible"
        )

    plans: dict[str, Any] = {}
    previous: set[str] = set()
    for count in counts:
        selected_ranked = [str(row["module"]) for row in ranking[:count]]
        selected = set(selected_ranked)
        if not previous.issubset(selected):  # defensive proof for downstream audit
            raise AssertionError("top-K plans are not nested")
        previous = selected
        all_modules = {str(row["module"]) for row in ranking}
        module_bits = {
            name: (upgrade_bits if name in selected else base_bits)
            for name in sorted(all_modules)
        }
        plans[f"top_{count}"] = {
            "upgrade_count": count,
            "base_bits": base_bits,
            "upgrade_bits": upgrade_bits,
            "selected_modules": selected_ranked,
            "base_module_count": len(ranking) - count,
            "bit_counts": {
                str(base_bits): len(ranking) - count,
                str(upgrade_bits): count,
            },
            # Round 34 invokes the builder with a W4 default. Explicit W3 rules
            # for every nonselected MLP are therefore required for a real
            # mixed-precision checkpoint rather than a uniform W4 model.
            "module_bits": module_bits,
        }
    return {"plans": plans, "nested": True}


def load_sensitivity(path: Path) -> tuple[dict[str, Any], bytes]:
    if not path.is_file():
        raise ValueError(f"sensitivity input does not exist: {path}")
    raw = path.read_bytes()
    if path.suffix.lower() == ".json":
        payload = json.loads(raw)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("sensitivity input must contain a mapping")
    return payload, raw


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite plan bundle: {args.out}")
    try:
        payload, raw = load_sensitivity(args.sensitivity)
        ranking = rank_mlp_modules(payload, args.strategy)
        bundle = build_plan_bundle(
            ranking,
            upgrade_counts=args.upgrade_count,
            base_bits=args.base_bits,
            upgrade_bits=args.upgrade_bits,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    report = {
        "format": "eaimath-gptq-module-bit-plan-bundle-v1",
        "source": str(args.sensitivity),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "strategy": args.strategy,
        "eligible_mlp_modules": len(ranking),
        "base_bits": args.base_bits,
        "upgrade_bits": args.upgrade_bits,
        "ranking": ranking,
        **bundle,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "ranking"}, indent=2))


if __name__ == "__main__":
    main()
