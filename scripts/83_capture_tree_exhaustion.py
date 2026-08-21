#!/usr/bin/env python3
"""Capture bounded real-Qwen tensors for every still-open tree experiment."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from eaimath.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite tree cache: {args.out}")
    fields = torch.load(args.fields, map_location="cpu", weights_only=False)
    if fields.get("format") != "eaimath-r24-fields-v1":
        raise SystemExit("invalid Round-24 field cache")
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    named = dict(model.named_modules())
    rows = {}
    for role, name in fields["modules"].items():
        module = named[name]
        if not isinstance(module, torch.nn.Linear):
            continue
        weight = module.weight.detach()[:256, :256].cpu().float().contiguous()
        inputs = fields["inputs"][role][:512, : weight.shape[1]].float().contiguous()
        rows[role] = {"module": name, "weight": weight, "inputs": inputs}

    mlp_name = fields["modules"]["mlp"]
    prefix = mlp_name.split(".mlp.", 1)[0] + ".mlp."
    layer = {}
    for suffix in ("gate_proj", "up_proj", "down_proj"):
        matches = [name for name in named if name.startswith(prefix) and name.endswith(suffix)]
        if matches and isinstance(named[matches[0]], torch.nn.Linear):
            layer[suffix] = named[matches[0]].weight.detach()[:256, :256].cpu().float()
    if set(layer) != {"gate_proj", "up_proj", "down_proj"}:
        raise SystemExit(f"could not capture complete SwiGLU layer under {prefix}")

    suffix = mlp_name.split(".mlp.", 1)[1]
    depth = []
    depth_names = []
    for name, module in named.items():
        if re.search(r"\.layers\.\d+\.mlp\." + re.escape(suffix) + r"$", name) and isinstance(
            module, torch.nn.Linear
        ):
            depth.append(module.weight.detach()[:128, :256].cpu().float())
            depth_names.append(name)
    if len(depth) < 16:
        raise SystemExit(f"expected at least 16 same-shaped MLP matrices, found {len(depth)}")

    keep_ids = json.loads(args.keep_ids.read_text())[:4096]
    embedding = model.get_input_embeddings().weight.detach().index_select(
        0, torch.tensor(keep_ids, device=args.device)
    )[:, :256].cpu().float()
    payload = {
        "format": "eaimath-tree-exhaustion-cache-v1",
        "source": args.model,
        "rows": rows,
        "swiglu": layer,
        "depth_mlp": torch.stack(depth),
        "depth_names": depth_names,
        "embedding": embedding,
        "embedding_ids": keep_ids,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        "format": payload["format"],
        "representative_rows": sorted(rows),
        "depth_matrices": len(depth),
        "embedding_shape": list(embedding.shape),
        "cache_bytes": args.out.stat().st_size,
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
