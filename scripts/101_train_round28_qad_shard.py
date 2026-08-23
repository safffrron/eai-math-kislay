#!/usr/bin/env python3
"""Optimize one deterministic shard of every physical GPTQ matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact
from eaimath.model import load_model
from eaimath.qad_grid import optimize_entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--fisher", type=Path, required=True)
    parser.add_argument("--mode", choices=("scale", "ste", "fourier", "fourier_scale"), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--scale-lr", type=float, default=0.01)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite QAD shard: {args.out}")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("invalid shard index/count")
    started = time.time()
    payload = load_artifact(args.artifact)
    activation = torch.load(args.sensitivity, map_location="cpu", weights_only=False)
    fisher = torch.load(args.fisher, map_location="cpu", weights_only=False)
    input_fields = activation.get("second_moments", {})
    output_fields = fisher.get("output_grad_second_moments", {})
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    state = model.state_dict()
    names = sorted(
        name for name, entry in payload["state_dict"].items() if entry.get("kind") == "gptq_codes"
    )
    assigned = names[args.shard_index :: args.num_shards]
    patches = {}
    reports = {}
    parts = args.out.with_suffix(args.out.suffix + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(assigned, 1):
        part = parts / f"{index:04d}.pt"
        if part.is_file():
            cached = torch.load(part, map_location="cpu", weights_only=False)
            if cached.get("name") != name or cached.get("mode") != args.mode:
                raise SystemExit(f"invalid resumed tensor checkpoint: {part}")
            patches[name] = cached["patch"]
            reports[name] = cached["report"]
            print(
                f"[resume r28 {args.mode} shard {args.shard_index + 1}/{args.num_shards}] "
                f"{index}/{len(assigned)} {name}",
                flush=True,
            )
            continue
        module_name = name.removesuffix(".weight")
        if name not in state:
            raise SystemExit(f"teacher state is missing {name}")
        result = optimize_entry(
            payload["state_dict"][name],
            state[name],
            input_importance=input_fields.get(module_name),
            output_importance=output_fields.get(module_name),
            mode=args.mode,
            steps=args.steps,
            learning_rate=args.lr,
            scale_learning_rate=args.scale_lr,
            radius=args.radius,
            device=torch.device(args.device),
        )
        patches[name] = {"packed": result.packed, "scale": result.scale}
        reports[name] = result.report
        temporary = part.with_suffix(".tmp")
        torch.save(
            {"format": "eaimath-round28-qad-tensor-v1", "mode": args.mode, "name": name,
             "patch": patches[name], "report": reports[name]},
            temporary,
        )
        temporary.replace(part)
        print(
            f"[r28 {args.mode} shard {args.shard_index + 1}/{args.num_shards}] "
            f"{index}/{len(assigned)} {name}; changed={result.report['changed_fraction']:.5%}; "
            f"mse reduction={result.report['relative_mse_reduction']:.2%}",
            flush=True,
        )
        torch.cuda.empty_cache()
    result = {
        "format": "eaimath-round28-qad-shard-v1",
        "mode": args.mode,
        "artifact_sha256": hashlib.sha256(args.artifact.read_bytes()).hexdigest(),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "assigned": assigned,
        "patches": patches,
        "reports": reports,
        "settings": {
            "steps": args.steps,
            "learning_rate": args.lr,
            "scale_learning_rate": args.scale_lr,
            "radius": args.radius,
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary_out = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(result, temporary_out)
    temporary_out.replace(args.out)
    sidecar = {key: value for key, value in result.items() if key not in {"patches", "reports"}}
    sidecar["tensors"] = len(assigned)
    sidecar["changed_codes"] = sum(row["changed_codes"] for row in reports.values())
    sidecar["weights"] = sum(row["weights"] for row in reports.values())
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
