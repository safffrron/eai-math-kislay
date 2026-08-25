#!/usr/bin/env python3
"""Charge cumulative code motion in the final progressive Round-30 artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eaimath.artifact import load_artifact
from eaimath.pack import unpack_bits


def codes(entry: dict) -> torch.Tensor:
    count = int(np.prod(tuple(entry["selected_shape"])))
    raw = unpack_bits(entry["packed"].numpy(), int(entry["bits"]), count)
    return torch.from_numpy(raw.astype(np.int16))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_artifact(args.baseline)
    candidate = load_artifact(args.artifact)
    changed = weights = steps = tensors = 0
    for name, entry in candidate["state_dict"].items():
        if entry.get("kind") != "structured_axis":
            continue
        other = baseline["state_dict"].get(name)
        if other is None or other.get("kind") != "structured_axis":
            raise SystemExit(f"baseline is missing structured tensor {name}")
        left, right = codes(entry), codes(other)
        if left.shape != right.shape or not torch.equal(entry["indices"], other["indices"]):
            raise SystemExit(f"baseline selection mismatch for {name}")
        delta = (left - right).abs()
        changed += int(delta.ne(0).sum())
        weights += int(delta.numel())
        steps += int(delta.sum())
        tensors += 1
    report_path = args.artifact.with_suffix(args.artifact.suffix + ".json")
    report = json.loads(report_path.read_text())
    report["cumulative_physical"] = {
        "tensors": tensors,
        "weights": weights,
        "changed_codes": changed,
        "changed_fraction": changed / max(weights, 1),
        "absolute_code_steps": steps,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["cumulative_physical"], indent=2))


if __name__ == "__main__":
    main()
