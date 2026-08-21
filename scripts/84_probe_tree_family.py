#!/usr/bin/env python3
"""Run one remaining-tree premise test on the shared bounded Qwen cache."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from eaimath.frontier_closure import uniform_quantize
from eaimath.tree_exhaustion import (
    balanced_head_prune,
    compare,
    haar_energy,
    klt_quantize,
    learned_pair_rotation,
    littlebit_itq,
    log_scale_dpcm,
    low_rank,
    output_metrics,
    product_quantize,
    sparse_binary_residual,
    tile_dictionary,
    train_autoencoder,
    train_two_bit,
    tt_svd,
)


FAMILIES = (
    "hyperprior",
    "scale_dpcm",
    "butterfly",
    "gdn_balance",
    "klt",
    "sparse_residual",
    "opq",
    "tt_embedding",
    "depth_haar",
    "mpo",
    "littlebit",
    "swiglu_thc",
    "tile_dictionary",
    "annealed_2bit",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite report: {args.out}")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-tree-exhaustion-cache-v1":
        raise SystemExit("invalid tree-exhaustion cache")
    device = torch.device(args.device)
    rows = cache["rows"]
    role = "gdn_0" if "gdn_0" in rows else next(key for key in rows if key.startswith("gdn_"))
    base_role = role if args.family in {"gdn_balance", "klt"} else "mlp"
    weight = rows[base_role]["weight"].to(device)
    inputs = rows[base_role]["inputs"].to(device)
    started = time.time()
    details = {}

    if args.family == "scale_dpcm":
        baseline = uniform_quantize(weight, bits=3, group_size=128)
        candidate, details = log_scale_dpcm(weight, bits=3, group=128)
        result = compare(weight, inputs, baseline, candidate)
        passed = result["candidate"]["output_cosine"] >= 0.999 and result["candidate"]["activation_nmse"] <= result["baseline"]["activation_nmse"] * 1.05
    elif args.family == "butterfly":
        # Greedy angle selection scales quadratically in this project-native
        # implementation.  Freeze a real 64x64 subproblem so the kill gate is
        # bounded and reproducible rather than turning into an accidental
        # multi-day search.
        butterfly_weight = weight[:64, :64]
        butterfly_inputs = inputs[:256, :64]
        baseline = uniform_quantize(
            butterfly_weight, bits=2, group_size=butterfly_weight.shape[-1]
        )
        candidate, angle_bytes = learned_pair_rotation(
            butterfly_weight, butterfly_inputs, bits=2, sweeps=1
        )
        details = {"angle_bytes": angle_bytes, "screen_shape": [64, 64]}
        result = compare(butterfly_weight, butterfly_inputs, baseline, candidate)
        passed = result["activation_mse_improvement"] >= 0.25
    elif args.family == "gdn_balance":
        candidate, details = balanced_head_prune(weight, inputs, heads=8, drop=1)
        result = {"candidate": output_metrics(weight, candidate, inputs)}
        passed = details["discarded_energy_fraction"] < 0.02 and result["candidate"]["activation_nmse"] < 0.02
    elif args.family == "klt":
        baseline = uniform_quantize(weight, bits=2, group_size=weight.shape[-1])
        candidate = klt_quantize(weight, inputs, bits=2)
        codes_bytes = math.ceil(weight.numel() * 2 / 8) + weight.shape[0] * 2
        transform_bytes = weight.shape[1] * weight.shape[1] * 2
        details = {
            "baseline_bytes": codes_bytes,
            "candidate_bytes_if_unfused": codes_bytes + transform_bytes,
            "transform_bytes": transform_bytes,
            "requires_exact_cross_layer_fusion": True,
        }
        result = compare(weight, inputs, baseline, candidate)
        # A quality pass only establishes the transform premise.  The report
        # keeps the unfused byte cost explicit; promotion additionally has to
        # prove an exact cross-layer fusion with zero stored transform bytes.
        passed = result["activation_mse_improvement"] >= 0.30
    elif args.family == "sparse_residual":
        baseline = uniform_quantize(weight, bits=2, group_size=128)
        candidate, details = sparse_binary_residual(weight)
        result = compare(weight, inputs, baseline, candidate)
        baseline_bytes = math.ceil(weight.numel() * 2 / 8) + math.ceil(weight.numel() / 128) * 2
        details["baseline_bytes"] = baseline_bytes
        passed = details["physical_bytes"] <= baseline_bytes and result["activation_mse_improvement"] >= 0.15
    elif args.family == "opq":
        baseline, baseline_meta = product_quantize(weight, rotate=False)
        candidate, details = product_quantize(weight, rotate=True)
        details["baseline_bytes"] = baseline_meta["physical_bytes"]
        result = compare(weight, inputs, baseline, candidate)
        passed = details["physical_bytes"] <= baseline_meta["physical_bytes"] * 1.10 and result["activation_mse_improvement"] >= 0.20
    elif args.family == "tt_embedding":
        embedding = cache["embedding"].to(device)
        # 4096x256 = (16x16x16) x (8x8x4), interleaved as six modes.
        tensor = embedding.reshape(16, 16, 16, 8, 8, 4).permute(0, 3, 1, 4, 2, 5)
        candidates = {}
        for rank in (32, 64, 128):
            restored, physical = tt_svd(tensor, tuple(tensor.shape), rank)
            error = float((restored - tensor).square().mean() / tensor.square().mean().clamp_min(1e-12))
            candidates[str(rank)] = {"nmse": error, "physical_bytes": physical}
        best_rank = min(candidates, key=lambda key: candidates[key]["nmse"])
        details = {"ranks": candidates, "best_rank": int(best_rank)}
        result = {"candidate": candidates[best_rank]}
        passed = candidates[best_rank]["nmse"] < 0.02
    elif args.family == "depth_haar":
        details = haar_energy(cache["depth_mlp"].to(device), coarse_planes=8)
        result = {"candidate": details}
        passed = details["coarse_energy_fraction"] >= 0.90
    elif args.family == "mpo":
        baseline, _ = low_rank(weight, 16)
        candidate, physical = low_rank(weight, 32)
        details = {"physical_bytes": physical, "rank": 32, "note": "bounded MPO matricization rank gate"}
        result = compare(weight, inputs, baseline, candidate)
        passed = result["candidate"]["activation_nmse"] < 0.05 and physical < weight.numel() * 2
    elif args.family == "littlebit":
        baseline, candidate = littlebit_itq(weight, rank=32)
        result = compare(weight, inputs, baseline, candidate)
        passed = result["activation_mse_improvement"] >= 0.25
    elif args.family == "swiglu_thc":
        layer = {key: value.to(device) for key, value in cache["swiglu"].items()}
        gate, gate_bytes = low_rank(layer["gate_proj"], 64)
        up, up_bytes = low_rank(layer["up_proj"], 64)
        down, down_bytes = low_rank(layer["down_proj"], 64)
        x = rows["mlp"]["inputs"].to(device)[:, :256]
        teacher = F.silu(x @ layer["gate_proj"].T) * (x @ layer["up_proj"].T)
        teacher = teacher @ layer["down_proj"].T
        student = F.silu(x @ gate.T) * (x @ up.T)
        student = student @ down.T
        nmse = float((student - teacher).square().mean() / teacher.square().mean().clamp_min(1e-12))
        details = {"activation_nmse": nmse, "physical_bytes": gate_bytes + up_bytes + down_bytes}
        result = {"candidate": details}
        passed = nmse < 0.05
    elif args.family == "tile_dictionary":
        selected = [rows[key]["weight"].to(device) for key in ("mlp", "full_attn", role)]
        candidates, details = tile_dictionary(selected)
        metrics = [
            output_metrics(original, candidate, rows[key]["inputs"].to(device))
            for original, candidate, key in zip(selected, candidates, ("mlp", "full_attn", role))
        ]
        result = {"candidates": metrics, "mean_activation_nmse": sum(row["activation_nmse"] for row in metrics) / len(metrics)}
        passed = result["mean_activation_nmse"] < 0.05
    elif args.family == "annealed_2bit":
        baseline = uniform_quantize(weight, bits=2, group_size=weight.shape[-1])
        candidate = train_two_bit(weight, inputs, steps=48)
        result = compare(weight, inputs, baseline, candidate)
        passed = result["activation_mse_improvement"] >= 0.25
    elif args.family == "hyperprior":
        points = weight.reshape(-1, 128)
        decoded, physical = train_autoencoder(points)
        candidate = decoded.reshape_as(weight)
        baseline = uniform_quantize(weight, bits=4, group_size=128)
        result = compare(weight, inputs, baseline, candidate)
        baseline_bytes = math.ceil(weight.numel() * 4 / 8) + points.shape[0] * 2
        details = {"physical_bytes": physical, "baseline_bytes": baseline_bytes}
        passed = physical <= baseline_bytes * 0.90 and result["candidate"]["activation_mse"] <= result["baseline"]["activation_mse"]
    else:
        raise AssertionError(args.family)

    report = {
        "format": "eaimath-tree-exhaustion-screen-v1",
        "family": args.family,
        "scope": "bounded_real_qwen35_premise_test",
        "passed_frozen_gate": bool(passed),
        "result": result,
        "details": details,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
