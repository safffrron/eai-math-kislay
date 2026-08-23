#!/usr/bin/env python3
"""Merge exact-grid QAD shards into one charged physical Bucket-B artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.pack import state_dict_bytes


CEILING = 1_682_400_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--mode", choices=("scale", "ste", "fourier", "fourier_scale"), required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite QAD artifact: {args.out}")
    payload = load_artifact(args.artifact)
    expected_hash = hashlib.sha256(args.artifact.read_bytes()).hexdigest()
    expected = {
        name for name, entry in payload["state_dict"].items() if entry.get("kind") == "gptq_codes"
    }
    seen = set()
    reports = {}
    settings = None
    for path in args.shard:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        if shard.get("format") != "eaimath-round28-qad-shard-v1" or shard.get("mode") != args.mode:
            raise SystemExit(f"invalid/mismatched QAD shard: {path}")
        if shard.get("artifact_sha256") != expected_hash:
            raise SystemExit(f"QAD shard was trained from a different artifact: {path}")
        settings = shard["settings"] if settings is None else settings
        if shard["settings"] != settings:
            raise SystemExit("QAD shard settings do not match")
        for name, patch in shard["patches"].items():
            if name in seen or name not in expected:
                raise SystemExit(f"duplicate or unexpected QAD tensor: {name}")
            payload["state_dict"][name]["packed"] = patch["packed"]
            payload["state_dict"][name]["scale"] = patch["scale"]
            reports[name] = shard["reports"][name]
            seen.add(name)
    if seen != expected:
        missing = sorted(expected - seen)
        raise SystemExit(f"QAD shards are incomplete: {len(missing)} missing; first={missing[:3]}")
    weights = sum(row["weights"] for row in reports.values())
    changed = sum(row["changed_codes"] for row in reports.values())
    initial = sum(row["initial_weighted_mse"] * row["weights"] for row in reports.values()) / weights
    selected = sum(row["selected_weighted_mse"] * row["weights"] for row in reports.values()) / weights
    payload["recipe"] = f"{payload['recipe']}+r28-qad-{args.mode}"
    payload["report"].update(
        {
            "recipe": payload["recipe"],
            "refinement": "matrixwise_exact_grid_qad_v1",
            "qad_mode": args.mode,
            "qad_settings": settings,
            "qad_tensors": len(reports),
            "qad_weights": weights,
            "qad_changed_codes": changed,
            "qad_changed_fraction": changed / weights,
            "qad_initial_weighted_mse": initial,
            "qad_selected_weighted_mse": selected,
            "qad_relative_mse_reduction": (initial - selected) / max(initial, 1e-30),
            "tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=9)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "ceiling_bytes": CEILING,
            "margin_bytes": CEILING - report["disk_bytes"],
            "size_eligible": report["disk_bytes"] < CEILING,
            "qad_changed_codes": changed,
            "qad_changed_fraction": changed / weights,
            "qad_relative_mse_reduction": payload["report"]["qad_relative_mse_reduction"],
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
