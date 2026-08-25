#!/usr/bin/env python3
"""Build a nested coupled-SwiGLU width artifact for Round 30."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.frontier_physical import pack_structured_axis
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes


MLP = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
CEILING = 1_682_400_000


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(7296, 7680, 8064), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def importance(cache: dict, name: str, width: int, device: torch.device) -> torch.Tensor:
    value = cache.get("second_moments", {}).get(name.removesuffix(".weight"))
    if not isinstance(value, torch.Tensor) or value.numel() != width:
        return torch.ones(width, device=device)
    value = value.to(device=device, dtype=torch.float32).clamp_min(1e-12)
    return value / value.mean().clamp_min(1e-12)


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite width artifact: {args.out}")
    started = time.time()
    cache = torch.load(args.sensitivity, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-sensitivity-v1":
        raise SystemExit("invalid sensitivity cache")
    payload = load_artifact(args.base_artifact)
    model = load_model(str(args.model), dtype="bfloat16", device=args.device, multimodal=True)
    state = model.state_dict()
    layers: dict[int, dict[str, str]] = {}
    for name in state:
        match = MLP.match(name)
        if match:
            layers.setdefault(int(match.group(1)), {})[match.group(2)] = name
    reports = {}
    for layer, names in sorted(layers.items()):
        if set(names) != {"gate_proj", "up_proj", "down_proj"}:
            raise RuntimeError(f"incomplete MLP triplet at layer {layer}")
        down_name = names["down_proj"]
        source_width = int(state[down_name].shape[1])
        score = importance(cache, down_name, source_width, torch.device(args.device))
        score = score * (
            state[names["gate_proj"]].float().square().mean(1).sqrt()
            + state[names["up_proj"]].float().square().mean(1).sqrt()
            + state[down_name].float().square().mean(0).sqrt()
        ).clamp_min(1e-12).pow(0.25)
        ids = score.topk(args.width).indices.sort().values
        for role, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            name = names[role]
            payload["state_dict"][name] = pack_structured_axis(state[name], ids, axis=axis)
            reports[name] = {
                "source_width": source_width,
                "retained_width": args.width,
                "retained_fraction": args.width / source_width,
                "selected_ids_sha256": __import__("hashlib").sha256(
                    ids.detach().cpu().numpy().tobytes()
                ).hexdigest(),
            }
        print(f"[r30 width] layer {layer + 1}/{len(layers)}: {args.width}/{source_width}", flush=True)
    payload["recipe"] = f"round30_nested_width_{args.width}"
    payload["report"].update(
        {
            "format": "eaimath-r30-width-v1",
            "recipe": payload["recipe"],
            "retained_width": args.width,
            "structured_tensors": len(reports),
            "nested_selection": True,
            "selection_rule": "round29_activation_second_moment_times_weak_weight_norm",
            "state_dict_tensor_bytes": state_dict_bytes(payload["state_dict"]),
            "codec_reports": reports,
        }
    )
    report = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=9)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "ceiling_bytes": CEILING,
            "margin_bytes": CEILING - report["disk_bytes"],
            "size_eligible": report["disk_bytes"] < CEILING,
            "retained_width": args.width,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
