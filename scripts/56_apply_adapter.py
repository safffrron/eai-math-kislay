#!/usr/bin/env python3
"""Apply a compact LoRA residual to a restored BF16 base for evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from eaimath.model import load_model, save_checkpoint
from eaimath.peft_compat import prepare_dense_lora_dispatch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--strict-fp32-merge", action="store_true",
                        help="disable TF32 for an explicitly validated FP32-factor/BF16-base merge")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.strict_fp32_merge:
        import torch
        torch.set_float32_matmul_precision("highest")
    from peft import PeftModel

    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    prepare_dense_lora_dispatch(model)
    adapted = PeftModel.from_pretrained(model, args.adapter)
    merged = adapted.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    save_checkpoint(merged, args.out, source_model=args.model, cache_dir=args.cache_dir)
    shutil.copy(args.keep_ids, args.out / "keep_ids.json")
    report = {
        "format": "eaimath-applied-lora-v1",
        "model": args.model,
        "adapter": str(args.adapter),
        "keep_ids": str(args.keep_ids),
        "safe_merge": True,
        "strict_fp32_merge": args.strict_fp32_merge,
    }
    (args.out / "adapter_restore_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
