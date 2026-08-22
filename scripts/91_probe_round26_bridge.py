#!/usr/bin/env python3
"""Bridge Round-25 toy passes to A-compatible codecs on held-out activations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from eaimath.a_promotion import (
    pack_scalar_entry,
    pack_sparse_entry,
    tensor_bytes,
    train_butterfly_angles,
)
from eaimath.frontier_closure import uniform_quantize
from eaimath.tree_exhaustion import output_metrics


def improvement(old: float, new: float) -> float:
    return (old - new) / max(old, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2601)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite bridge report: {args.out}")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-tree-exhaustion-cache-v1":
        raise SystemExit("invalid bounded Qwen cache")
    # Round 26 promotes only MLP and linear-attention/GDN matrices.  Full
    # attention stays at the established three-bit allocation, so including it
    # here would make the bridge answer a question the physical artifacts do
    # not implement.
    roles = [name for name in ("mlp", "gdn_0") if name in cache["rows"]]
    rows = {}
    for role in roles:
        weight = cache["rows"][role]["weight"].to(args.device).float()
        inputs = cache["rows"][role]["inputs"].to(args.device).float()
        split = max(1, inputs.shape[0] // 2)
        train_inputs, held_inputs = inputs[:split], inputs[split:]
        importance = train_inputs.square().mean(0)
        scalar_kind = "ternary" if role == "mlp" else "binary"
        baseline_entry, baseline = pack_scalar_entry(
            weight, kind=scalar_kind, group=256
        )
        angles, training = train_butterfly_angles(
            weight,
            kind=scalar_kind,
            importance=importance,
            block=256,
            steps=32,
            seed=args.seed,
        )
        learned_entry, learned = pack_scalar_entry(
            weight,
            kind=scalar_kind,
            group=256,
            angles=angles,
            block=256,
        )
        stages = int(math.log2(256))
        fixed_angles = torch.full((stages, weight.shape[1] // 2), math.pi / 4)
        fixed_entry, fixed = pack_scalar_entry(
            weight,
            kind=scalar_kind,
            group=256,
            angles=fixed_angles,
            block=256,
        )
        two_bit = uniform_quantize(weight, bits=2, group_size=256)
        sparse = {}
        for count in (4, 8):
            for selector, selected_importance in (
                ("magnitude", None),
                ("activation", importance),
            ):
                entry, candidate = pack_sparse_entry(
                    weight,
                    group=256,
                    outliers=count,
                    importance=selected_importance,
                )
                metric = output_metrics(weight, candidate.to(args.device), held_inputs)
                sparse[f"k{count}_{selector}"] = {
                    **metric,
                    "physical_bytes": tensor_bytes(entry),
                    "improvement_vs_two_bit": improvement(
                        output_metrics(weight, two_bit, held_inputs)["activation_mse"],
                        metric["activation_mse"],
                    ),
                }
        base_metric = output_metrics(weight, baseline.to(args.device), held_inputs)
        learned_metric = output_metrics(weight, learned.to(args.device), held_inputs)
        fixed_metric = output_metrics(weight, fixed.to(args.device), held_inputs)
        rows[role] = {
            "scalar_kind": scalar_kind,
            "baseline": {**base_metric, "physical_bytes": tensor_bytes(baseline_entry)},
            "fixed_hadamard_like": {
                **fixed_metric,
                "physical_bytes": tensor_bytes(fixed_entry),
                "improvement_vs_identity": improvement(
                    base_metric["activation_mse"], fixed_metric["activation_mse"]
                ),
            },
            "learned_butterfly": {
                **learned_metric,
                "physical_bytes": tensor_bytes(learned_entry),
                "improvement_vs_identity": improvement(
                    base_metric["activation_mse"], learned_metric["activation_mse"]
                ),
                "training": training,
            },
            "two_bit": output_metrics(weight, two_bit, held_inputs),
            "sparse": sparse,
        }
    butterfly_mean = sum(
        row["learned_butterfly"]["improvement_vs_identity"] for row in rows.values()
    ) / len(rows)
    sparse_mean = sum(
        max(
            row["sparse"]["k8_magnitude"]["improvement_vs_two_bit"],
            row["sparse"]["k8_activation"]["improvement_vs_two_bit"],
        )
        for row in rows.values()
    ) / len(rows)
    report = {
        "format": "eaimath-r26-bridge-v1",
        "roles": rows,
        "aggregate": {
            "butterfly_mean_heldout_improvement": butterfly_mean,
            "sparse_k8_best_mean_heldout_improvement": sparse_mean,
            "butterfly_bridge_pass": butterfly_mean >= 0.10,
            "sparse_bridge_pass": sparse_mean >= 0.15,
        },
        "interpretation": (
            "Diagnostic bridge only. Physical A artifacts are still built once because "
            "Round 25 already granted each family exactly one promotion."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
