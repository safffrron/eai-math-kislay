#!/usr/bin/env python3
"""Dump the real architecture of Qwen3.5-4B: module tree, budget, chat template.

Everything downstream (which tensors to quantize, which to protect, what to
strip) depends on exact module paths, and those differ across transformers
releases. This script is the ground truth we build the rest on — run it first
and commit the JSON.

Loads on CPU by default: we only need shapes and names, not a forward pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.model import (
    DEFAULT_MODEL,
    describe_model,
    format_budget,
    load_model,
    load_tokenizer,
    strip_unused_modules,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("experiments/00_model_inspection"))
    parser.add_argument("--cache-dir", default=None, help="HF cache dir override")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Leave unset to load on CPU — inspection needs no GPU",
    )
    parser.add_argument("--max-depth", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] loading {args.model} (CPU, this downloads ~9 GB on first run)")
    model = load_model(
        args.model, dtype="bfloat16", device_map=args.device_map, cache_dir=args.cache_dir
    )

    print("[2/4] describing module tree")
    description = describe_model(model, max_depth=args.max_depth)

    print("\n=== PARAMETER BUDGET (full checkpoint) ===")
    print(format_budget(description["budget"]))

    ssm = description["ssm_sensitive_tensors"]
    print(
        f"\nSSM-sensitive tensors (A_log/dt_bias/conv1d/in_proj_a/in_proj_b): "
        f"{ssm['count']} tensors, {ssm['num_params']:,} params "
        f"({ssm['num_params'] * 4 / 1e6:.1f} MB if kept in fp32)"
    )
    print(f"top-level state_dict prefixes: {description['state_dict_prefixes']}")

    print("\n[3/4] testing removal of vision tower + MTP head")
    strip_report = strip_unused_modules(model, drop_vision=True, drop_mtp=True)
    for removed in strip_report["removed"]:
        print(f"  removed {removed['path']:<40} {removed['num_params']:>14,} params")
    if strip_report["already_text_only"]:
        print(
            "  nothing to remove: this transformers build loaded a text-only\n"
            "  Qwen3_5ForCausalLM, so the vision tower and MTP head (~455M params,\n"
            "  0.91 GB bf16) were never allocated. The saving is already banked."
        )
    elif not strip_report["removed"]:
        print("  WARNING: vision/mtp modules present but unmatched — check module_tree")
    else:
        print(
            f"  total: {strip_report['num_params_removed']:,} params "
            f"= {strip_report['bytes_removed_bf16'] / 1e9:.3f} GB bf16"
        )

    print("\n[4/4] tokenizer + chat template")
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    sample_chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    print(f"  vocab size          {len(tokenizer)}")
    print(f"  eos token           {tokenizer.eos_token!r} (id={tokenizer.eos_token_id})")
    print(f"  pad token           {tokenizer.pad_token!r}")
    print(f"  rendered prompt:\n{'-' * 60}\n{sample_chat}\n{'-' * 60}")

    payload = {
        **description,
        "strip_report": strip_report,
        "tokenizer": {
            "vocab_size": len(tokenizer),
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "sample_chat_prompt": sample_chat,
        },
    }
    destination = args.output / "inspection.json"
    destination.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
