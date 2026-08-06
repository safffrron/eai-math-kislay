#!/usr/bin/env python3
"""Build one fake-quantized checkpoint. Runs as its own process, by design.

The sweep invokes this as a subprocess rather than doing the work inline. Two
reasons, both learned the hard way: a parent that has already initialized CUDA
forces vLLM into spawn mode and can distort its memory profiling, and vLLM's
engine lives in a child process whose GPU memory is only reliably released when
the owning process exits.

Writes `size_report.json` alongside the weights.

    python scripts/07_make_checkpoint.py --config mlp4_lin8 --out checkpoints/mlp4_lin8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint
from eaimath.quantize import apply_recipe, build_recipe, format_size_report

# bits per component: (mlp, linear_attn, full_attn, embed)
CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "w16": (16, 16, 16, 16),  # identity — validates quantize/save/eval path
    # --- how far can the MLP alone go (54% of params) ---
    "mlp4": (4, 16, 16, 16),  # RedHat's recipe: GDN untouched
    "mlp4_attn4": (4, 16, 4, 16),
    "mlp3": (3, 16, 16, 16),
    # --- the question every published recipe dodges: Gated DeltaNet ---
    "mlp4_lin8": (4, 8, 4, 16),
    "mlp4_lin4": (4, 4, 4, 16),
    # --- the tied embedding, 1.27 GB nobody touches ---
    "all4_lin8": (4, 8, 4, 4),
    "all4": (4, 4, 4, 4),
    "all4_emb8": (4, 4, 4, 8),
    # --- pushing past 4-bit ---
    "mlp3_lin8": (3, 8, 4, 4),
    "mlp3_lin4": (3, 4, 4, 4),
    "all3": (3, 3, 3, 3),
    "mlp2_lin8": (2, 8, 4, 4),
}

PRESETS: dict[str, list[str]] = {
    # ~1.5 h — the single question that sets our ceiling
    "gdn": ["w16", "mlp4", "mlp4_lin8", "mlp4_lin4"],
    # ~5-6 h — full ladder, safe to leave running
    "full": [
        "w16", "mlp4", "mlp4_attn4", "mlp4_lin8", "mlp4_lin4",
        "all4_lin8", "all4", "mlp3_lin8", "mlp3_lin4", "all3", "mlp2_lin8",
    ],
    # ~2 h — only the aggressive end, once the ladder is understood
    "low": ["all4", "mlp3_lin8", "mlp3_lin4", "all3", "mlp2_lin8"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--quant-device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mlp, lin, attn, emb = CONFIGS[args.config]
    print(
        f"[quantize] {args.config}: mlp={mlp}b linear_attn={lin}b "
        f"full_attn={attn}b embed={emb}b g={args.group_size}"
    )

    # multimodal=True keeps the Qwen3_5ForConditionalGeneration wrapper: vLLM
    # rejects a text-only Qwen3_5TextConfig (vllm#39231). Vision and MTP are
    # excluded from quantization and from the score.
    model = load_model(
        args.model, dtype="bfloat16", device_map=None,
        cache_dir=args.cache_dir, multimodal=True,
    )
    recipe = build_recipe(
        mlp_bits=mlp, linear_attn_bits=lin, full_attn_bits=attn,
        embed_bits=emb, group_size=args.group_size,
    )
    report = apply_recipe(model, recipe, device=args.quant_device)
    print(format_size_report(report))

    copied = save_checkpoint(model, args.out, source_model=args.model, cache_dir=args.cache_dir)
    print(f"[save] {args.out}  (auxiliary files: {', '.join(copied) or 'none'})")

    report["quant_config"] = args.config
    report["bits"] = {"mlp": mlp, "linear_attn": lin, "full_attn": attn, "embed": emb}
    report["group_size"] = args.group_size
    (args.out / "size_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
