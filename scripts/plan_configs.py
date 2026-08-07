#!/usr/bin/env python3
"""Which recipes actually land in a given band — enumerated, not guessed.

Every config we have run was chosen by hand arithmetic, and that is how bucket B
went unexamined for four rounds: it is not obvious by eye that fitting under
1.68 GB *forces* full_attn down to ~3 bits, which is the one component we have
measured as catastrophic to touch (-21 points at 4 bits). This prints that
constraint instead of leaving it to be rediscovered.

    python scripts/plan_configs.py --bucket B
    python scripts/plan_configs.py --bucket B --vocab 32768
    python scripts/plan_configs.py --bucket A --vocab 32768 --share-mlp 4

Sizes here are the same analytic accounting `quantize.py` uses, so a row printed
here is the number that will appear in the size report.
"""

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eaimath import buckets, sharing  # noqa: E402

HIDDEN_SIZE = 2560
NUM_LAYERS = 32

# Measured on the real checkpoint by scripts/01_inspect_model.py. Quantizable
# params per component, plus the bf16 remainder that no recipe touches.
MLP_PARAMS = 2_264_924_160
LINEAR_ATTN_PARAMS = 1_006_632_960
FULL_ATTN_PARAMS = 293_601_280
EMBED_PARAMS = 635_699_200          # tied lm_head, counted once
FIXED_BF16_PARAMS = 4_723_200 + 166_400 + 4_096   # SSM dynamics, norms, biases

def bits_per_weight(bits: int, group_size: int) -> float:
    return 16.0 if bits >= 16 else bits + 16.0 / group_size


def unique_mlp_layers(factor: int) -> int:
    """MLP blocks left after tying — asked of `sharing`, not assumed.

    A closed-form 29/32 is wrong: layers 0, 1 and the last are protected, and a
    group that does not divide evenly leaves a trailing singleton that shares
    with nobody and stays dense. At 4x that is 11 blocks, not the 10.25 the
    fraction predicts, and we are aiming at a hard ceiling.
    """
    if factor < 2:
        return NUM_LAYERS
    groups = sharing.sharing_groups(NUM_LAYERS, factor)
    tied = sum(len(g) for g in groups if len(g) > 1)
    shared_blocks = sum(1 for g in groups if len(g) > 1)
    return NUM_LAYERS - tied + shared_blocks


def config_size_gb(
    mlp: int, lin: int, attn: int, emb: int,
    *, group_size: int = 128, vocab: int = 248_320, share_mlp: int = 1,
) -> float:
    embed_params = vocab * HIDDEN_SIZE
    mlp_params = MLP_PARAMS * unique_mlp_layers(share_mlp) / NUM_LAYERS

    total_bits = (
        mlp_params * bits_per_weight(mlp, group_size)
        + LINEAR_ATTN_PARAMS * bits_per_weight(lin, group_size)
        + FULL_ATTN_PARAMS * bits_per_weight(attn, group_size)
        + embed_params * bits_per_weight(emb, group_size)
        + FIXED_BF16_PARAMS * 16
    )
    return total_bits / 8 / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", choices=[b.name for b in buckets.BUCKETS], default="B")
    parser.add_argument("--vocab", type=int, default=248_320)
    parser.add_argument("--share-mlp", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])
    parser.add_argument("--top", type=int, default=25, help="Rows to print")
    parser.add_argument(
        "--min-attn", type=int, default=0,
        help="Floor for full_attn bits. Set 8 to see only recipes that respect "
             "the -21 point finding.",
    )
    args = parser.parse_args()

    bucket = next(b for b in buckets.BUCKETS if b.name == args.bucket)
    rows = []
    for mlp, lin, attn, emb in product(args.bits, repeat=4):
        if attn < args.min_attn:
            continue
        size = config_size_gb(
            mlp, lin, attn, emb,
            group_size=args.group_size, vocab=args.vocab, share_mlp=args.share_mlp,
        )
        if bucket.low_gb < size <= bucket.high_gb:
            # Rank by total precision retained, weighted toward the components
            # our measurements say are fragile. Ties broken by filling the band.
            quality = 3 * attn + 2 * mlp + lin + emb
            rows.append((quality, size, mlp, lin, attn, emb))

    print(
        f"bucket {bucket.name}: {bucket.low_gb:.2f}-{bucket.high_gb:.2f} GB   "
        f"vocab={args.vocab:,}  share_mlp={args.share_mlp}x  g={args.group_size}"
    )
    if not rows:
        print("\n  NOTHING FITS with these constraints.")
        if args.min_attn:
            print(f"  full_attn cannot stay at {args.min_attn} bits in this band here.")
        print("  Try --vocab 32768, a larger --share-mlp, or a lower --min-attn.")
        return

    rows.sort(key=lambda r: (-r[0], -r[1]))
    print(f"\n{'config':<14}{'GB':>7}{'slack':>8}   fragile-first ranking")
    print("-" * 56)
    for _, size, mlp, lin, attn, emb in rows[: args.top]:
        name = f"m{mlp}l{lin}a{attn}e{emb}"
        print(f"{name:<14}{size:>7.2f}{bucket.high_gb - size:>8.2f}")
    if len(rows) > args.top:
        print(f"... {len(rows) - args.top} more")

    best_attn = max(r[4] for r in rows)
    print(f"\nhighest full_attn precision that fits: {best_attn} bits")
    if best_attn < 8:
        print(
            "  WARNING: full_attn@4 cost 21 points for 0.44 GB in round 1. Any\n"
            "  recipe here is already spending our most expensive component."
        )


if __name__ == "__main__":
    main()
