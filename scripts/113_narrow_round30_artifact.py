#!/usr/bin/env python3
"""Project a trained wider structured artifact onto its nested narrower subnet."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.frontier_physical import pack_structured_axis, unpack_structured_axis
from eaimath.pack import state_dict_bytes


CEILING = 1_682_400_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wider", type=Path, required=True)
    parser.add_argument("--narrow-baseline", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite narrowed artifact: {args.out}")
    started = time.time()
    wider = load_artifact(args.wider)
    narrow = load_artifact(args.narrow_baseline)
    transferred = 0
    for name, target in narrow["state_dict"].items():
        if target.get("kind") != "structured_axis":
            continue
        source = wider["state_dict"].get(name)
        if not isinstance(source, dict) or source.get("kind") != "structured_axis":
            raise SystemExit(f"wider artifact lacks structured entry {name}")
        source_ids = set(source["indices"].long().tolist())
        target_ids = target["indices"].long()
        if not set(target_ids.tolist()).issubset(source_ids):
            raise SystemExit(f"structured selections are not nested for {name}")
        full = unpack_structured_axis(source)
        narrow["state_dict"][name] = pack_structured_axis(
            full, target_ids, axis=int(target["axis"])
        )
        transferred += 1
        print(f"[r30 narrow] {transferred}: {name}", flush=True)
        del full
    if transferred != 96:
        raise SystemExit(f"expected 96 transferred MLP tensors, found {transferred}")
    narrow["recipe"] = f"{wider['recipe']}->width{len(target_ids)}"
    narrow["report"].update(
        {
            "format": "eaimath-r30-progressive-v1",
            "recipe": narrow["recipe"],
            "progressive_parent": str(args.wider),
            "progressive_parent_bytes": args.wider.stat().st_size,
            "transferred_structured_tensors": transferred,
            "state_dict_tensor_bytes": state_dict_bytes(narrow["state_dict"]),
        }
    )
    report = save_artifact(narrow, args.out, lossless_codec="zlib", zlib_level=9)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "ceiling_bytes": CEILING,
            "margin_bytes": CEILING - report["disk_bytes"],
            "size_eligible": report["disk_bytes"] < CEILING,
            "transferred_structured_tensors": transferred,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
