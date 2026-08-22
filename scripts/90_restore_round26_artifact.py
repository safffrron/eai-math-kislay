#!/usr/bin/env python3
"""Restore a physical Round-26 Bucket-A artifact to an ordinary BF16 model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from eaimath.a_promotion import EXCLUDED_RE, FORMAT, load_promotion_artifact, unpack_promotion_entry
from eaimath.embedding_predictor import predict_token_rows
from eaimath.model import load_model, load_tokenizer, save_checkpoint
from eaimath.pack import unpack_tensor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite restore: {args.out}")
    started = time.time()
    payload = load_promotion_artifact(args.artifact)
    if payload.get("format") != FORMAT:
        raise SystemExit("invalid Round-26 artifact")
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        multimodal=True,
    )
    tokenizer = load_tokenizer(args.model)
    predicted = predict_token_rows(payload["embedding_predictor"], tokenizer)
    targets = model.state_dict()
    restored_names: set[str] = set()
    with torch.no_grad():
        for name, entry in payload["state_dict"].items():
            if name not in targets:
                raise KeyError(f"artifact tensor is absent from architecture: {name}")
            if entry["kind"] in {"quant_rows", "raw_rows"}:
                dense_entry = {
                    **entry,
                    "kind": "quant" if entry["kind"] == "quant_rows" else "raw",
                }
                selected = unpack_tensor(dense_entry)
                value = predicted.clone()
                value.index_copy_(0, entry["row_ids"].long(), selected)
            else:
                value = unpack_promotion_entry(entry)
            targets[name].copy_(value.to(dtype=targets[name].dtype))
            restored_names.add(name)
        for alias, canonical in payload["aliases"].items():
            if alias not in targets or canonical not in targets:
                raise KeyError(f"unresolvable alias: {alias} -> {canonical}")
            if targets[alias].data_ptr() != targets[canonical].data_ptr():
                targets[alias].copy_(targets[canonical])
            restored_names.add(alias)
    missing = [
        name
        for name in targets
        if not EXCLUDED_RE.search(name) and name not in restored_names
    ]
    if missing:
        raise RuntimeError(f"artifact omitted {len(missing)} text tensors: {missing[:8]}")
    copied = save_checkpoint(model, args.out, source_model=args.model)
    keep = set(int(value) for value in payload["keep_ids"].tolist())
    suppressed = [value for value in range(predicted.shape[0]) if value not in keep]
    model.generation_config.suppress_tokens = suppressed
    model.generation_config.save_pretrained(args.out)
    report = {
        "format": FORMAT,
        "artifact": str(args.artifact),
        "kind": payload["kind"],
        "restored_text_tensors": len(restored_names),
        "kept_tokens": len(keep),
        "suppressed_tokens": len(suppressed),
        "auxiliary_files": copied,
        "restore_seconds": round(time.time() - started, 1),
    }
    (args.out / "promotion_restore.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "keep_ids.json").write_text(json.dumps(sorted(keep)) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
