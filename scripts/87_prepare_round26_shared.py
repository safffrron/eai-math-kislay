#!/usr/bin/env python3
"""Extract the retained token predictor and vocabulary for Round 26."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from eaimath.artifact import load_artifact


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite shared cache: {args.out}")
    payload = load_artifact(args.artifact)
    predictor = payload.get("embedding_predictor")
    keep_ids = payload.get("keep_ids")
    if not isinstance(predictor, dict) or not isinstance(keep_ids, torch.Tensor):
        raise SystemExit("retained artifact has no predictor/keep-id representation")
    shared = {
        "format": "eaimath-r26-shared-v1",
        "source_artifact": str(args.artifact),
        "source_sha256": sha256(args.artifact),
        "keep_ids": keep_ids.to(torch.int32),
        "embedding_predictor": predictor,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shared, args.out)
    report = {
        "format": shared["format"],
        "source_artifact": str(args.artifact),
        "source_sha256": shared["source_sha256"],
        "keep_ids": int(keep_ids.numel()),
        "cache_bytes": args.out.stat().st_size,
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
