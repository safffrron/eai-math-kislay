#!/usr/bin/env python3
"""Run one Round-24 changed-premise screen on shared Qwen3.5 fields."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from eaimath.frontier_closure import (
    binary_admm,
    e2m_asymmetric_ternary,
    evaluate_pair,
    expanded_rank_ternary,
    kronq_diagonal,
    measure_candidate,
    parity_lattice_quantize,
    predictive_residual,
    recurrence_aware_ternary,
    representation_bytes,
    symmetric_ternary,
    uniform_quantize,
)
from eaimath.model import BUDGET_GROUPS, load_model


FAMILIES = (
    "twla",
    "nanoquant",
    "kronq",
    "trellis",
    "externd",
    "recurrent",
    "predictive",
)
CEILINGS = {"A": 840_000_000, "B": 1_682_400_000, "C": 3_360_000_000}
BANDS = {
    "twla": "A",
    "nanoquant": "A",
    "kronq": "B",
    "trellis": "B",
    "externd": "C",
    "recurrent": "A",
    "predictive": "B",
}
PROTECTED = re.compile(r"A_log|dt_bias|conv1d|in_proj_a|in_proj_b|norm|bias")
EXCLUDED = re.compile(r"visual|vision_tower|(^|\.)mtp\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--fisher", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def component(name: str) -> str:
    for group, pattern in BUDGET_GROUPS:
        if re.search(pattern, name):
            return group
    return "other"


def projected_bytes(model: torch.nn.Module, family: str) -> int:
    # Exact code-rate accounting plus group-scale/metadata accounting. The
    # projection is a promotion gate; a promoted whole model must later write
    # a real artifact before checkpoint evaluation.
    # (code bits/weight, group size, scale bytes/group). Rates labelled
    # "effective" already include their factor/permutation metadata and must
    # not receive a second scale charge.
    specs = {
        "twla": {
            "mlp": (1.625, 256, 4),
            "linear_attn": (1.625, 256, 4),
            "full_attn": (3, 128, 2),
            "embed": (8, 128, 2),
        },
        "nanoquant": {
            "mlp": (1, 256, 2),
            "linear_attn": (1, 256, 2),
            "full_attn": (3, 128, 2),
            "embed": (8, 128, 2),
        },
        "kronq": {
            "mlp": (3, 128, 2),
            "linear_attn": (3, 128, 2),
            "full_attn": (8, 128, 2),
            "embed": (8, 128, 2),
        },
        "trellis": {
            "mlp": (2.125, 128, 2),
            "linear_attn": (2.125, 128, 2),
            "full_attn": (8, 128, 2),
            "embed": (8, 128, 2),
        },
        "externd": {
            "mlp": (5.7, 0, 0),
            "linear_attn": (5.7, 0, 0),
            "full_attn": (6, 128, 2),
            "embed": (4, 128, 2),
        },
        "recurrent": {
            "mlp": (1.625, 256, 4),
            "linear_attn": (1.625, 256, 4),
            "full_attn": (3, 128, 2),
            "embed": (8, 128, 2),
        },
        "predictive": {
            "mlp": (2.6, 0, 0),
            "linear_attn": (3, 128, 2),
            "full_attn": (8, 128, 2),
            "embed": (8, 128, 2),
        },
    }[family]
    seen: set[int] = set()
    total = 0
    for name, parameter in model.named_parameters():
        if EXCLUDED.search(name):
            continue
        pointer = parameter.data_ptr()
        if pointer and pointer in seen:
            continue
        if pointer:
            seen.add(pointer)
        group = component(name)
        counted = parameter.numel()
        if group == "embed" and parameter.ndim == 2:
            counted = min(30_000, parameter.shape[0]) * parameter.shape[1]
        if PROTECTED.search(name) or group not in specs:
            total += counted * 2
            continue
        rate, group_size, scale_bytes = specs[group]
        total += math.ceil(counted * rate / 8)
        if group_size:
            total += math.ceil(counted / group_size) * scale_bytes
    # IDs, tokenizer-derived embedding predictor, recipe and codec headers.
    return total + 120_000 + 701_760 + 512_000


def slice_problem(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    *,
    rows: int = 384,
    columns: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    use_rows = min(rows, weight.shape[0])
    use_columns = min(columns, weight.shape[1])
    return (
        weight[:use_rows, :use_columns].contiguous(),
        inputs[: min(512, inputs.shape[0]), :use_columns].contiguous(),
    )


def moments(
    fisher: dict | None, module_name: str, weight: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not fisher:
        return None, None
    inputs = fisher.get("second_moments", {}).get(module_name)
    outputs = fisher.get("output_grad_second_moments", {}).get(module_name)
    if inputs is not None:
        inputs = inputs[: weight.shape[1]].to(weight.device)
    if outputs is not None:
        outputs = outputs[: weight.shape[0]].to(weight.device)
    return inputs, outputs


def binary_control(value: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * value.abs().mean(1, keepdim=True)


def run_standard(
    family: str,
    role: str,
    module_name: str,
    weight: torch.Tensor,
    inputs: torch.Tensor,
    fisher: dict | None,
) -> dict:
    input_importance, output_importance = moments(fisher, module_name, weight)
    if family == "twla":
        kind = "ternary"
        baseline_builder = partial(symmetric_ternary, importance=input_importance, group_size=256)
        candidate_builder = partial(
            e2m_asymmetric_ternary, importance=input_importance, group_size=256
        )
    elif family == "nanoquant":
        weight, inputs = slice_problem(weight, inputs)
        input_importance = None if input_importance is None else input_importance[: weight.shape[1]]
        kind = "binary"
        baseline_builder = binary_control
        candidate_builder = partial(
            binary_admm,
            importance=input_importance,
            group_size=min(256, weight.shape[-1]),
        )
    elif family == "kronq":
        kind = "int3"
        baseline_builder = partial(uniform_quantize, bits=3, group_size=128)
        candidate_builder = partial(
            kronq_diagonal,
            input_importance=input_importance,
            output_importance=output_importance,
            bits=3,
            group_size=128,
        )
    elif family == "trellis":
        kind = "int2"
        baseline_builder = partial(uniform_quantize, bits=2, group_size=128)
        candidate_builder = parity_lattice_quantize
    elif family == "externd":
        weight, inputs = slice_problem(weight, inputs)
        kind = "int6"
        baseline_builder = partial(uniform_quantize, bits=6, group_size=128)
        candidate, candidate_bytes = expanded_rank_ternary(weight, rank_ratio=1.25, max_rank=384)
        baseline = baseline_builder(weight)
        baseline_metrics = measure_candidate(
            weight,
            baseline,
            inputs,
            physical_bytes=representation_bytes(kind, weight),
        )
        candidate_metrics = measure_candidate(
            weight, candidate, inputs, physical_bytes=candidate_bytes
        )
        improvement = (baseline_metrics.activation_mse - candidate_metrics.activation_mse) / max(
            baseline_metrics.activation_mse, 1e-12
        )
        return {
            "role": role,
            "module": module_name,
            "shape": list(weight.shape),
            "screen_scope": "bounded_matrix",
            "baseline": asdict(baseline_metrics),
            "candidate": asdict(candidate_metrics),
            "activation_mse_improvement": improvement,
        }
    else:
        raise ValueError(family)
    baseline_bytes = representation_bytes(kind, weight)
    candidate_bytes = baseline_bytes
    if family == "trellis":
        candidate_bytes = representation_bytes("parity2", weight)
    baseline, candidate, improvement = evaluate_pair(
        weight,
        inputs,
        baseline_builder,
        candidate_builder,
        baseline_bytes=baseline_bytes,
        candidate_bytes=candidate_bytes,
    )
    return {
        "role": role,
        "module": module_name,
        "shape": list(weight.shape),
        "screen_scope": "bounded_matrix" if family == "nanoquant" else "full_tensor",
        "baseline": asdict(baseline),
        "candidate": asdict(candidate),
        "activation_mse_improvement": improvement,
    }


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite family report: {args.out}")
    fields = torch.load(args.fields, map_location="cpu", weights_only=False)
    if fields.get("format") != "eaimath-r24-fields-v1":
        raise SystemExit("invalid Round-24 shared field cache")
    fisher = None
    if args.fisher and args.fisher.is_file():
        fisher = torch.load(args.fisher, map_location="cpu", weights_only=False)
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        device_map=None,
        multimodal=True,
    )
    named = dict(model.named_modules())
    started = time.time()
    rows = []
    family = args.family

    if family == "predictive":
        first_name = fields["modules"]["mlp"]
        second_name = fields["modules"].get("mlp_follower")
        if not second_name:
            raise SystemExit("shared field cache has no same-shaped MLP follower")
        reference = named[first_name].weight.detach().float()[:384, :1024]
        follower = named[second_name].weight.detach().float()[:384, :1024]
        inputs = fields["inputs"]["mlp_follower"][:512, : follower.shape[1]].to(args.device)
        reference = reference.to(args.device)
        follower = follower.to(args.device)
        baseline_residual = uniform_quantize(follower - reference, bits=2, group_size=128)
        baseline_value = reference + baseline_residual
        candidate_value, candidate_bytes = predictive_residual(reference, follower, residual_bits=2)
        baseline_bytes = representation_bytes("int2", follower)
        baseline = measure_candidate(
            follower, baseline_value, inputs, physical_bytes=baseline_bytes
        )
        candidate = measure_candidate(
            follower, candidate_value, inputs, physical_bytes=candidate_bytes
        )
        improvement = (baseline.activation_mse - candidate.activation_mse) / max(
            baseline.activation_mse, 1e-12
        )
        rows.append(
            {
                "role": "mlp_pair",
                "module": f"{first_name} -> {second_name}",
                "shape": list(follower.shape),
                "screen_scope": "bounded_pair",
                "baseline": asdict(baseline),
                "candidate": asdict(candidate),
                "activation_mse_improvement": improvement,
            }
        )
    elif family == "recurrent":
        role = next(role for role in fields["modules"] if role.startswith("gdn_"))
        module_name = fields["modules"][role]
        weight = named[module_name].weight.detach().float()
        inputs = fields["inputs"][role].to(args.device).float()
        weight, inputs = slice_problem(weight.to(args.device), inputs, rows=128, columns=256)
        baseline_value = e2m_asymmetric_ternary(weight, group_size=256)
        candidate_value = recurrence_aware_ternary(weight, inputs, steps=24)
        physical = representation_bytes("ternary", weight, group_size=256)
        baseline = measure_candidate(weight, baseline_value, inputs, physical_bytes=physical)
        candidate = measure_candidate(weight, candidate_value, inputs, physical_bytes=physical)
        improvement = (baseline.activation_mse - candidate.activation_mse) / max(
            baseline.activation_mse, 1e-12
        )
        rows.append(
            {
                "role": "complete_gdn_proxy",
                "module": module_name,
                "shape": list(weight.shape),
                "screen_scope": "bounded_recurrent_ste",
                "baseline": asdict(baseline),
                "candidate": asdict(candidate),
                "activation_mse_improvement": improvement,
            }
        )
    else:
        roles = ["mlp", "full_attn"]
        gdn_roles = [role for role in fields["modules"] if role.startswith("gdn_")]
        if gdn_roles:
            roles.append(gdn_roles[0])
        for role in roles:
            module_name = fields["modules"][role]
            module = named[module_name]
            inputs = fields["inputs"][role].to(args.device).float()
            weight = module.weight.detach().to(args.device)
            rows.append(run_standard(family, role, module_name, weight, inputs, fisher))
            print(
                f"[{family}] {role}: activation-MSE improvement "
                f"{100 * rows[-1]['activation_mse_improvement']:.2f}%",
                flush=True,
            )

    projected = projected_bytes(model, family)
    band = BANDS[family]
    improvements = [float(row["activation_mse_improvement"]) for row in rows]
    recurrence_improvements = [
        (row["baseline"]["recurrence_drift"] - row["candidate"]["recurrence_drift"])
        / max(row["baseline"]["recurrence_drift"], 1e-12)
        for row in rows
    ]
    mean_improvement = sum(improvements) / len(improvements)
    mean_recurrence = sum(recurrence_improvements) / len(recurrence_improvements)
    if family == "recurrent":
        quality_pass = mean_improvement >= 0.10 and mean_recurrence >= 0.30
    elif family == "predictive":
        quality_pass = mean_improvement >= 0.20
    elif family == "kronq":
        quality_pass = min(improvements) >= 0.15 and mean_recurrence >= 0.30
    else:
        quality_pass = min(improvements) >= 0.15
    size_pass = projected < CEILINGS[band]
    payload = {
        "format": "eaimath-r24-family-screen-v1",
        "family": family,
        "band": band,
        "model": args.model,
        "fields": str(args.fields),
        "fisher": str(args.fisher) if args.fisher else None,
        "projected_representation_bytes": projected,
        "ceiling_bytes": CEILINGS[band],
        "size_pass": size_pass,
        "mean_activation_mse_improvement": mean_improvement,
        "mean_recurrence_drift_improvement": mean_recurrence,
        "quality_pass": quality_pass,
        "promote": bool(size_pass and quality_pass),
        "rows": rows,
        "elapsed_seconds": round(time.time() - started, 1),
        "scope_note": (
            "Project-native mathematical port; promotion requests a whole-model build, "
            "not equivalence to the upstream repository."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.out)
    print(
        f"{family}: projected={projected:,}/{CEILINGS[band]:,}; "
        f"mean improvement={100 * mean_improvement:.2f}%; "
        f"recurrence={100 * mean_recurrence:.2f}%; promote={payload['promote']}"
    )


if __name__ == "__main__":
    main()
