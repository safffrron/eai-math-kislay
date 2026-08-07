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
import re
from pathlib import Path

from eaimath import sharing
from eaimath.model import DEFAULT_MODEL, load_model, save_checkpoint
from eaimath.quantize import apply_recipe, build_recipe, format_size_report

# Configs are named `m<MLP>l<LINEAR_ATTN>a<FULL_ATTN>e<EMBED>`, e.g. `m4l8a8e4`.
# Any such name works without being listed here; the table below is just the
# named ladder we have actually measured.
CONFIG_RE = re.compile(r"^m(\d+)l(\d+)a(\d+)e(\d+)$")

CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "w16": (16, 16, 16, 16),  # identity — validates quantize/save/eval path
    "mlp4": (4, 16, 16, 16),  # RedHat's recipe: GDN untouched
    "mlp4_attn4": (4, 16, 4, 16),
    "mlp4_lin8": (4, 8, 4, 16),
    "mlp4_lin4": (4, 4, 4, 16),
    "all4_lin8": (4, 8, 4, 4),
    "all4": (4, 4, 4, 4),
    "mlp3_lin8": (3, 8, 4, 4),
    "mlp3_lin4": (3, 4, 4, 4),
    "all3": (3, 3, 3, 3),
    "mlp2_lin8": (2, 8, 4, 4),
}


def parse_config(name: str) -> tuple[int, int, int, int]:
    """Bits for (mlp, linear_attn, full_attn, embed)."""
    if name in CONFIGS:
        return CONFIGS[name]
    match = CONFIG_RE.match(name)
    if match:
        return tuple(int(g) for g in match.groups())  # type: ignore[return-value]
    raise ValueError(
        f"Unknown config {name!r}. Use a named config {sorted(CONFIGS)} "
        f"or the pattern m<mlp>l<linear_attn>a<full_attn>e<embed>, e.g. m4l8a8e4."
    )


PRESETS: dict[str, list[str]] = {
    # ~1.5 h — the question that sets our ceiling
    "gdn": ["w16", "mlp4", "mlp4_lin8", "mlp4_lin4"],
    # ~5-6 h — the ladder we ran first
    "full": [
        "w16", "mlp4", "mlp4_attn4", "mlp4_lin8", "mlp4_lin4",
        "all4_lin8", "all4", "mlp3_lin8", "mlp3_lin4", "all3", "mlp2_lin8",
    ],
    # ~3 h — round 2. The first ladder confounded full_attn with linear_attn:
    # every config that quantized linear_attn also had full_attn at 4 bits, and
    # full_attn@4 turned out to cost 21 points for only 0.44 GB. These hold
    # full_attn at 8 and vary one component at a time.
    # ~2 h — round 3. Round 2 left m4l8a8e4 (2.83 GB, 0.820) losing 8 points
    # entirely to truncation (acc|finished 0.988). These probe whether finer
    # quantization groups reduce the perturbation enough to stop the rambling;
    # g=64 costs only ~0.06 GB over g=128.
    "frontier2": ["m4l8a8e4", "m4l8a16e4", "m4l8a8e8", "m4l6a8e4"],
    # ~2 h — round 4. Two round-3 results drive this: rp=1.20 (not 1.10) is
    # optimal for a quantized model and is worth +8 points for zero bytes, and
    # g=64 was rejected (no gain, +0.06 GB). So: g=128, rp=1.20, push smaller.
    # Run with --repetition-penalty 1.20.
    "frontier3": ["m4l6a8e4", "m4l5a8e4", "m4l4a8e4", "m4l6a8e8"],
    # ~1.5 h — bucket C has a 3.36 GB ceiling and our best sits at 2.89 GB, so
    # 0.47 GB is being left unspent for no reward. These fill it; MLP is the
    # largest component so raising it 4 -> 5 bits is the natural place to spend.
    "bucketC": ["m5l6a8e8", "m4l8a8e8", "m5l6a8e4"],
    # ---- overnight round 6: buckets A and B -------------------------------
    # `plan_configs.py --bucket B --min-attn 8` says the whole band is spanned by
    # recipes at mlp@2-3 / lin@2-3, and mlp@2 is our one total failure (gibberish,
    # 0% parse). So the question that gates bucket B is exactly one thing:
    # **does 3-bit MLP work when it is not confounded with a damaged attention
    # stack and is decoded at the right penalty?** Every round-1 mlp@3 row was
    # measured with full_attn@4 and rp=1.10, i.e. at two settings we have since
    # shown to be wrong. m3l6a8e8 isolates it; m3l3a8e8 is the bucket-B shape
    # itself (1.67 GB once the vocabulary is trimmed, 2.23 GB before).
    "mlp3_probe": ["m3l6a8e8", "m3l3a8e8"],
    # Our only entry in bucket B scores 0.000, and it was measured at rp=1.10 --
    # the setting the penalty law says is furthest from optimal at high damage.
    "bucketB_decoding": ["all3"],
    # Round 5 showed a ladder measured at one operating point does not transfer.
    # g=64 was rejected at 4-6 bits, where the scale overhead is a large relative
    # cost and the error is already small. At 3 bits both of those flip.
    "groupsize3": ["m3l3a8e8"],
    # Bucket A is unreachable by bits alone, so this measures the *raw* cost of
    # the structural lever with no recovery training -- the number the LoRA /
    # distillation budget has to be sized against. Run with --share-mlp.
    "sharing_probe": ["m4l6a8e4"],
    "frontier": [
        "m4l16a16e4",  # 4.11 GB — MLP+embed only; expect ~0.90
        "m4l8a16e4",   # 3.11 GB — + linear_attn@8, full_attn untouched
        "m4l8a8e4",    # 2.83 GB — predicted sweet spot
        "m4l8a8e8",    # 3.14 GB — embed at 8 instead of 4
        "m4l4a8e4",    # 2.33 GB — linear_attn@4 with a healthy full_attn
        "m3l8a8e4",    # 2.11 GB — MLP@3 with a healthy full_attn
    ],
}


# Which round directory a preset's results belong in. Experiments accumulate
# fast and a flat experiments/ becomes unreadable by round 3 -- this is what
# keeps `experiments/rounds/` navigable without anyone having to remember.
PRESET_ROUND: dict[str, str] = {
    "gdn": "r02_rtn_ladder",
    "full": "r02_rtn_ladder",
    "frontier": "r03_frontier",
    "frontier2": "r03_frontier",
    "frontier3": "r05_gdn_depth",
    "bucketC": "r06_bucketC",
    "mlp3_probe": "r07_mlp3_probe",
    "bucketB_decoding": "r07_bucketB_decoding",
    "groupsize3": "r07_groupsize3",
    "sharing_probe": "r07_sharing_probe",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--quant-device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--share-mlp", type=int, default=1,
        help="Tie each group of N MLP blocks (Middle-Cycle; layers 0,1 and the "
             "last are never tied). 1 disables. See eaimath/sharing.py.",
    )
    parser.add_argument(
        "--share-init", choices=["mean", "first"], default="mean",
        help="How to initialize a shared block from the group it replaces",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mlp, lin, attn, emb = parse_config(args.config)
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
    # Tie BEFORE quantizing: apply_recipe dedupes by storage pointer, so a tied
    # block is counted once and the size report is the real shared size.
    share_report: dict = {}
    if args.share_mlp > 1:
        share_report = sharing.tie_mlps(model, args.share_mlp, init=args.share_init)
        print(sharing.format_sharing_report(share_report))

    recipe = build_recipe(
        mlp_bits=mlp, linear_attn_bits=lin, full_attn_bits=attn,
        embed_bits=emb, group_size=args.group_size,
    )
    report = apply_recipe(model, recipe, device=args.quant_device)
    print(format_size_report(report))

    # Untie before saving: safetensors refuses tensors that share memory, and
    # transformers' workaround drops the duplicates, which would write a
    # checkpoint with missing keys. The values are identical either way, so what
    # gets evaluated is still exactly the shared model.
    if args.share_mlp > 1:
        cloned = sharing.untie(model)
        print(f"[sharing] expanded {cloned} tied tensors for saving (size already counted once)")

    copied = save_checkpoint(model, args.out, source_model=args.model, cache_dir=args.cache_dir)
    print(f"[save] {args.out}  (auxiliary files: {', '.join(copied) or 'none'})")

    report["quant_config"] = args.config
    report["bits"] = {"mlp": mlp, "linear_attn": lin, "full_attn": attn, "embed": emb}
    report["group_size"] = args.group_size
    if share_report:
        report["sharing"] = share_report
    (args.out / "size_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
