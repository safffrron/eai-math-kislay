#!/usr/bin/env python3
"""Paired comparison between two runs — how we detect small deltas despite noise.

Two runs of the *same* greedy config differed by 6 problems (0.680 vs 0.620),
because vLLM's continuous batching is not bitwise reproducible. That ~5-point
noise floor would hide any compression recipe that costs 3 points.

Unpaired accuracy comparison throws away the fact that both runs saw the *same
problems*. Pairing per example cancels the shared difficulty variance, so we test
the only thing that matters: on how many problems did A win and B lose, versus
the reverse. That is McNemar's test, computed here exactly (binomial) rather than
via the chi-square approximation, because the discordant counts are small.

    python scripts/05_compare_runs.py --a sampling_gate_greedy_t32768 \\
                                      --b sampling_gate_greedy_rp110_t32768
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def load_predictions(run_dir: Path) -> dict[str, dict]:
    path = run_dir / "generations.jsonl"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Raw generations are gitignored — this must run on "
            f"the machine that produced the run."
        )
    with path.open() as fh:
        return {r["example_id"]: r for r in map(json.loads, fh)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    Under H0 each discordant pair is a fair coin, so the number favouring A is
    Binomial(b + c, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="Run name (baseline)")
    parser.add_argument("--b", required=True, help="Run name (candidate)")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    a = load_predictions(args.experiments_dir / args.a)
    b = load_predictions(args.experiments_dir / args.b)

    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("No overlapping example_ids — are these the same benchmark?")
    if len(shared) < len(a) or len(shared) < len(b):
        print(f"note: comparing {len(shared)} shared of {len(a)}/{len(b)} examples\n")

    both = a_only = b_only = neither = 0
    for key in shared:
        ca, cb = a[key]["correct"], b[key]["correct"]
        both += ca and cb
        a_only += ca and not cb
        b_only += cb and not ca
        neither += not ca and not cb

    n = len(shared)
    acc_a, acc_b = (both + a_only) / n, (both + b_only) / n
    p = mcnemar_exact(a_only, b_only)

    print(f"paired comparison over {n} examples")
    print(f"  A = {args.a}")
    print(f"  B = {args.b}\n")
    print(f"{'':>16}{'B correct':>12}{'B wrong':>10}")
    print(f"{'A correct':>16}{both:>12}{a_only:>10}")
    print(f"{'A wrong':>16}{b_only:>12}{neither:>10}\n")
    print(f"  accuracy A         {acc_a:.3f}")
    print(f"  accuracy B         {acc_b:.3f}")
    print(f"  difference         {acc_b - acc_a:+.3f}")
    print(f"  discordant pairs   {a_only + b_only}  (A-only {a_only}, B-only {b_only})")
    print(f"  McNemar exact p    {p:.4f}")

    verdict = (
        f"B is better (p={p:.4f})"
        if p < 0.05 and b_only > a_only
        else f"A is better (p={p:.4f})"
        if p < 0.05
        else "no significant difference"
    )
    print(f"\n  -> {verdict}")

    # Token/termination deltas are often the real story even when accuracy ties.
    for label, field in (("mean gen tokens", "num_generated_tokens"),):
        va = sum(a[k][field] for k in shared) / n
        vb = sum(b[k][field] for k in shared) / n
        print(f"  {label:<18} {va:.0f} -> {vb:.0f} ({100 * (vb - va) / va:+.1f}%)")
    fa = sum(a[k]["finished"] for k in shared) / n
    fb = sum(b[k]["finished"] for k in shared) / n
    print(f"  {'termination rate':<18} {fa:.3f} -> {fb:.3f} ({fb - fa:+.3f})")


if __name__ == "__main__":
    main()
