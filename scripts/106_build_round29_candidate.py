#!/usr/bin/env python3
"""Build one physical Round-29 post-exhaustion Bucket-B candidate."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.buckets import BY_NAME
from eaimath.frontier_physical import (
    pack_astc_6x6,
    pack_patch_tiles,
    pack_slim_2of4,
    pack_structured_axis,
    unpack_structured_axis,
)
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes


CANDIDATES = (
    "astc20",
    "astc50",
    "slim_r8",
    "slim_r32",
    "patch_r8",
    "patch_r32",
    "width_k7296",
    "width_k6912",
)
MLP = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")


def tensor_tree_bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_tree_bytes(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_tree_bytes(child) for child in value)
    return 0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=CANDIDATES, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2900)
    return parser.parse_args()


def importance(cache: dict, name: str, width: int, device: torch.device) -> torch.Tensor:
    value = cache.get("second_moments", {}).get(name.removesuffix(".weight"))
    if not isinstance(value, torch.Tensor) or value.numel() != width:
        return torch.ones(width, device=device)
    value = value.to(device=device, dtype=torch.float32).clamp_min(1e-12)
    return value / value.mean().clamp_min(1e-12)


def astc_names(
    state: dict[str, torch.Tensor], payload: dict, cache: dict, budget: int
) -> list[str]:
    ranked = []
    for name, tensor in state.items():
        match = MLP.match(name)
        if match is None or name not in payload["state_dict"]:
            continue
        old_bytes = state_dict_bytes({name: payload["state_dict"][name]})
        blocks = (tensor.numel() + 35) // 36
        new_bytes = blocks * 16 + 2
        delta = max(1, new_bytes - old_bytes)
        module = name.removesuffix(".weight")
        moment = cache.get("second_moments", {}).get(module)
        sensitivity = float(moment.float().mean()) if isinstance(moment, torch.Tensor) else 1.0
        # Prefer high-sensitivity modules while preventing tensor scale from
        # making one family dominate solely by units.
        score = sensitivity * float(tensor.detach().float().square().mean().sqrt()) / delta
        ranked.append((score, name, delta))
    selected, spent = [], 0
    for _score, name, delta in sorted(ranked, reverse=True):
        if selected and spent + delta > budget:
            continue
        selected.append(name)
        spent += delta
    if not selected:
        raise RuntimeError("ASTC budget selected no MLP matrix")
    return selected


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite candidate: {args.out}")
    started = time.time()
    device = torch.device(args.device)
    payload = load_artifact(args.artifact)
    cache = torch.load(args.sensitivity, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-sensitivity-v1":
        raise SystemExit("invalid activation-sensitivity cache")
    model = load_model(
        str(args.model), dtype="bfloat16", device=args.device, multimodal=True
    )
    state = model.state_dict()
    reports: dict[str, dict] = {}
    selected_names: list[str] = []

    if args.candidate.startswith("astc"):
        budget = 20_000_000 if args.candidate == "astc20" else 50_000_000
        selected_names = astc_names(state, payload, cache, budget)
        for index, name in enumerate(selected_names, 1):
            entry, report = pack_astc_6x6(state[name])
            payload["state_dict"][name] = entry
            reports[name] = report
            print(f"[astc] {index}/{len(selected_names)} {name}", flush=True)
    elif args.candidate.startswith("slim") or args.candidate.startswith("patch"):
        rank = 8 if args.candidate.endswith("r8") else 32
        mlp_names = [name for name in state if MLP.match(name) and name in payload["state_dict"]]
        for index, name in enumerate(mlp_names, 1):
            weight = state[name]
            field = importance(cache, name, weight.shape[1], device)
            if args.candidate.startswith("slim"):
                entry, report = pack_slim_2of4(
                    weight, importance=field, rank=rank, seed=args.seed + index
                )
            else:
                entry, report = pack_patch_tiles(
                    weight,
                    importance=field,
                    rank=rank,
                    dense_fraction=0.20,
                    seed=args.seed + index,
                )
            payload["state_dict"][name] = entry
            reports[name] = report
            selected_names.append(name)
            print(f"[{args.candidate}] {index}/{len(mlp_names)} {name}", flush=True)
            del entry
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        keep = 7296 if args.candidate.endswith("7296") else 6912
        layers: dict[int, dict[str, str]] = {}
        for name in state:
            match = MLP.match(name)
            if match:
                layers.setdefault(int(match.group(1)), {})[match.group(2)] = name
        for layer, names in sorted(layers.items()):
            if set(names) != {"gate_proj", "up_proj", "down_proj"}:
                raise RuntimeError(f"incomplete MLP triplet at layer {layer}: {names}")
            down_name = names["down_proj"]
            width = state[down_name].shape[1]
            if keep >= width or keep % 128:
                raise RuntimeError(f"invalid retained width {keep} for layer width {width}")
            score = importance(cache, down_name, width, device)
            # Couple all three SwiGLU projections to the same channels.  A
            # weak norm prior breaks ties without changing the activation-led objective.
            score = score * (
                state[names["gate_proj"]].float().square().mean(1).sqrt()
                + state[names["up_proj"]].float().square().mean(1).sqrt()
                + state[down_name].float().square().mean(0).sqrt()
            ).clamp_min(1e-12).pow(0.25)
            ids = score.topk(keep).indices.sort().values
            for role, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                name = names[role]
                entry = pack_structured_axis(state[name], ids, axis=axis)
                restored = unpack_structured_axis(entry).float()
                delta = restored - state[name].detach().float().cpu()
                payload["state_dict"][name] = entry
                selected_names.append(name)
                reports[name] = {
                    "source_width": width,
                    "retained_width": keep,
                    "retained_fraction": keep / width,
                    "rmse": float(delta.square().mean().sqrt()),
                    "max_abs_error": float(delta.abs().max()),
                }
            print(f"[width] layer {layer + 1}/{len(layers)} retained={keep}/{width}", flush=True)

    state_bytes = state_dict_bytes(payload["state_dict"])
    payload_tensor_bytes = tensor_tree_bytes(payload)
    reported_rmse = [
        float(report["rmse"]) for report in reports.values() if "rmse" in report
    ]
    reported_max = [
        float(report["max_abs_error"])
        for report in reports.values()
        if "max_abs_error" in report
    ]
    payload["recipe"] = f"round29_{args.candidate}"
    payload["report"] = {
        **payload.get("report", {}),
        "format": "eaimath-r29-physical-v1",
        "recipe": payload["recipe"],
        "candidate": args.candidate,
        "tensor_bytes": payload_tensor_bytes,
        "state_dict_tensor_bytes": state_bytes,
        "modified_tensors": len(selected_names),
        "source_artifact": str(args.artifact),
        "source_artifact_bytes": args.artifact.stat().st_size,
        "sensitivity": str(args.sensitivity),
        "codec_reports": reports,
        "modified_mean_rmse": None
        if not reported_rmse
        else sum(reported_rmse) / len(reported_rmse),
        "modified_max_abs_error": None if not reported_max else max(reported_max),
        "elapsed_seconds_before_save": round(time.time() - started, 1),
    }
    final = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=9)
    ceiling = int(BY_NAME["B"].high_gb * 1e9)
    final["ceiling_bytes"] = ceiling
    final["margin_bytes"] = ceiling - final["disk_bytes"]
    final["size_eligible"] = final["disk_bytes"] < ceiling
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(final, indent=2) + "\n"
    )
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
