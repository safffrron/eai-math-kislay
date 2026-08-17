#!/usr/bin/env python3
"""Validate and account for a base artifact plus an unmerged LoRA residual."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--ceiling-bytes", type=int, required=True)
    parser.add_argument("--expected-rank", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    required = [args.base_artifact, args.keep_ids, args.adapter / "adapter_config.json"]
    if any(not path.is_file() for path in required):
        missing = [str(path) for path in required if not path.is_file()]
        raise SystemExit(f"representation is missing required files: {missing}")
    tensor_files = sorted(args.adapter.glob("*.safetensors"))
    if not tensor_files:
        raise SystemExit("adapter contains no safetensors weights")
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    rank = int(config.get("r", -1))
    if rank != args.expected_rank:
        raise SystemExit(f"adapter rank mismatch: {rank} != {args.expected_rank}")

    tensor_names = []
    tensor_bytes = 0
    for path in tensor_files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                tensor_names.append(name)
                tensor_bytes += tensor.numel() * tensor.element_size()
    if not tensor_names or not any("lora_A" in name for name in tensor_names):
        raise SystemExit("adapter tensor stream has no LoRA A factors")
    if not any("lora_B" in name for name in tensor_names):
        raise SystemExit("adapter tensor stream has no LoRA B factors")

    adapter_files = sorted(path for path in args.adapter.rglob("*") if path.is_file())
    adapter_disk_bytes = sum(path.stat().st_size for path in adapter_files)
    charged_files = [args.base_artifact, args.keep_ids, *adapter_files]
    total_bytes = sum(path.stat().st_size for path in charged_files)
    report = {
        "format": "eaimath-base-plus-lora-v1",
        "base_artifact": str(args.base_artifact),
        "base_artifact_bytes": args.base_artifact.stat().st_size,
        "base_artifact_sha256": sha256(args.base_artifact),
        "keep_ids": str(args.keep_ids),
        "keep_ids_bytes": args.keep_ids.stat().st_size,
        "keep_ids_sha256": sha256(args.keep_ids),
        "adapter": str(args.adapter),
        "adapter_rank": rank,
        "adapter_tensor_count": len(tensor_names),
        "adapter_tensor_bytes": tensor_bytes,
        "adapter_disk_bytes": adapter_disk_bytes,
        "charged_file_count": len(charged_files),
        "total_bytes": total_bytes,
        "ceiling_bytes": args.ceiling_bytes,
        "margin_bytes": args.ceiling_bytes - total_bytes,
    }
    if total_bytes > args.ceiling_bytes:
        raise SystemExit(
            f"representation exceeds ceiling: {total_bytes:,} > {args.ceiling_bytes:,}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
