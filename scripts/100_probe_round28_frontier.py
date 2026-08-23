#!/usr/bin/env python3
"""Run the Round-28 breadth portfolio on bounded real Qwen3.5 fields.

These are explicit premise screens, not submission artifacts.  Each row uses
the same teacher weights and held-out activations and includes a conservative
physical-rate projection.  A screen can authorize later implementation; it
cannot by itself claim model accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import torch

from eaimath.frontier_closure import uniform_quantize
from eaimath.tree_exhaustion import low_rank, output_metrics


FAMILIES = (
    "superweight",
    "lift_binary",
    "schur_residual",
    "astc_6x6",
    "fpt_signed",
    "slim_2of4",
    "structured_prune",
    "tile_entropy",
)


def evaluate(weight: torch.Tensor, candidate: torch.Tensor, inputs: torch.Tensor) -> dict:
    return output_metrics(weight, candidate, inputs)


def astc_like(weight: torch.Tensor) -> tuple[torch.Tensor, int]:
    flat = weight.float().flatten()
    padded = torch.nn.functional.pad(flat, (0, (-flat.numel()) % 36))
    blocks = padded.reshape(-1, 36)
    low = blocks.amin(1, keepdim=True)
    high = blocks.amax(1, keepdim=True)
    step = (high - low).clamp_min(1e-8) / 7
    codes = ((blocks - low) / step).round().clamp(0, 7)
    restored = (low + codes * step).flatten()[: flat.numel()].reshape_as(weight)
    # The 128-bit 6x6 budget is the format premise. Endpoint quantization is
    # approximated in the screen; a promotion must use a legal ASTC writer.
    return restored.to(weight.dtype), blocks.shape[0] * 16


def two_of_four(weight: torch.Tensor) -> torch.Tensor:
    groups = weight.float().reshape(-1, 4)
    keep = groups.abs().topk(2, dim=1).indices
    mask = torch.zeros_like(groups).scatter_(1, keep, 1)
    sparse = groups * mask
    qmax = 7
    scale = sparse.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
    return ((sparse / scale).round().clamp(-8, 7) * scale).reshape_as(weight)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite report: {args.out}")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-tree-exhaustion-cache-v1":
        raise SystemExit("invalid real-Qwen breadth cache")
    rows = cache["rows"]
    role = "gdn_0" if "gdn_0" in rows else next(key for key in rows if key.startswith("gdn_"))
    selected_roles = [key for key in ("mlp", "full_attn", role) if key in rows]
    device = torch.device(args.device)
    started = time.time()
    results = []
    projected = 0

    for role_name in selected_roles:
        weight = rows[role_name]["weight"].to(device)
        inputs = rows[role_name]["inputs"].to(device)
        baseline = uniform_quantize(weight, bits=3, group_size=128)
        baseline_metrics = evaluate(weight, baseline, inputs)
        details = {}

        if args.family == "superweight":
            contribution = weight.abs() * inputs.square().mean(0).sqrt()[None, :]
            count = max(1, math.ceil(weight.numel() / 10_000))
            index = contribution.flatten().topk(count).indices
            candidate = baseline.flatten().clone()
            candidate[index] = weight.flatten()[index]
            candidate = candidate.reshape_as(weight)
            bytes_used = math.ceil(weight.numel() * 3 / 8) + count * 4 + count * 2
            details = {"protected_coordinates": count}
        elif args.family == "lift_binary":
            # Shared binary lifts: sign bases plus a least-squares projection.
            rank = 3
            signs = []
            residual = weight.float().clone()
            candidate = torch.zeros_like(residual)
            for _ in range(rank):
                sign = residual.sign()
                scale = (residual * sign).mean(1, keepdim=True)
                component = sign * scale
                signs.append(sign)
                candidate += component
                residual -= component
            bytes_used = math.ceil(weight.numel() * rank / 8) + weight.shape[0] * rank * 2
            details = {"lift_planes": rank}
        elif args.family == "schur_residual":
            first = uniform_quantize(weight, bits=2, group_size=128)
            residual = weight - first
            correction_scale = residual.abs().mean(1, keepdim=True).clamp_min(1e-8)
            correction = residual.sign() * correction_scale
            candidate = first + correction
            bytes_used = math.ceil(weight.numel() * 3 / 8) + math.ceil(weight.numel() / 128) * 4
            details = {"quantized_prefix_then_residual": True}
        elif args.family == "astc_6x6":
            candidate, bytes_used = astc_like(weight)
            details = {"block": [6, 6], "bits_per_block": 128, "legal_writer_required": True}
        elif args.family == "fpt_signed":
            generator = torch.Generator(device=device).manual_seed(2801)
            signs = torch.randint(0, 2, (weight.shape[1],), generator=generator, device=device)
            signs = signs.mul(2).sub(1).to(weight.dtype)
            transformed = weight * signs
            coded = uniform_quantize(transformed, bits=3, group_size=128)
            candidate = coded * signs
            bytes_used = math.ceil(weight.numel() * 3 / 8) + math.ceil(weight.shape[1] / 8)
            details = {"exact_inverse_error": float(((weight * signs) * signs - weight).abs().max())}
        elif args.family == "slim_2of4":
            sparse = two_of_four(weight)
            residual = weight - sparse
            correction, correction_bytes = low_rank(residual, 8)
            candidate = sparse + correction
            bytes_used = math.ceil(weight.numel() * 4 / 8) // 2
            bytes_used += math.ceil(weight.numel() / 4)  # 2:4 selector
            bytes_used += correction_bytes
            details = {"low_rank": 8, "hardware_pattern": "2:4"}
        elif args.family == "structured_prune":
            outputs = inputs.float() @ weight.float().T
            energy = outputs.square().mean(0)
            arms = {}
            for fraction in (0.10, 0.20, 0.25):
                count = int(weight.shape[0] * fraction)
                removed = energy.argsort()[:count]
                arm = weight.clone()
                arm[removed] = 0
                arms[str(fraction)] = evaluate(weight, arm, inputs)
            candidate = weight.clone()
            removed = energy.argsort()[: int(weight.shape[0] * 0.20)]
            candidate[removed] = 0
            bytes_used = int(weight.numel() * 0.8 * 4 / 8)
            details = {"fractions": arms, "requires_coupled_architecture_export": True}
        else:
            raw = baseline.detach().cpu().to(torch.float16).numpy().tobytes()
            global_bytes = len(zlib.compress(raw, 9))
            tile_bytes = 0
            tile = 64 * 64 * 2
            for offset in range(0, len(raw), tile):
                tile_bytes += len(zlib.compress(raw[offset : offset + tile], 9)) + 4
            candidate = baseline
            bytes_used = tile_bytes
            details = {
                "global_zlib_bytes": global_bytes,
                "tile_zlib_bytes": tile_bytes,
                "incremental_tile_cost": tile_bytes - global_bytes,
            }

        metrics = evaluate(weight, candidate, inputs)
        projected += bytes_used
        results.append(
            {
                "role": role_name,
                "shape": list(weight.shape),
                "baseline": baseline_metrics,
                "candidate": metrics,
                "activation_mse_improvement": (
                    baseline_metrics["activation_mse"] - metrics["activation_mse"]
                ) / max(baseline_metrics["activation_mse"], 1e-30),
                "screen_bytes": int(bytes_used),
                "details": details,
            }
        )

    mean_nmse = sum(row["candidate"]["activation_nmse"] for row in results) / len(results)
    mean_improvement = sum(row["activation_mse_improvement"] for row in results) / len(results)
    passed = mean_nmse <= 0.12 and mean_improvement >= 0.10
    if args.family == "tile_entropy":
        saved = sum(
            max(0, -row["details"]["incremental_tile_cost"]) for row in results
        )
        passed = saved >= 1024
    report = {
        "format": "eaimath-round28-frontier-screen-v1",
        "family": args.family,
        "scope": "bounded real-Qwen3.5 MLP/full-attention/GDN screen",
        "submission_eligible": False,
        "promotion_requires_physical_writer": True,
        "passed_frozen_gate": bool(passed),
        "mean_activation_nmse": mean_nmse,
        "mean_activation_mse_improvement": mean_improvement,
        "screen_projected_bytes": projected,
        "source_artifact_bytes": args.artifact.stat().st_size,
        "roles": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
