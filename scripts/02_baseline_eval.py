#!/usr/bin/env python3
"""Baseline BF16 math eval — establishes the accuracy AND token-budget reference.

This is the most important number in the project. Every compression recipe is
scored as a delta against it, and the truncation rate it reports decides our
strategy: if BF16 already truncates on hard problems, token efficiency matters
more than bits and the priority order changes.

Start with:
    python scripts/02_baseline_eval.py --datasets math500 --limit 25 --max-new-tokens 8192
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eaimath.data import REGISTRY, load_suite
from eaimath.evaluate import format_summary, run_eval, save_results
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer, strip_unused_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["math500"],
        choices=sorted(REGISTRY),
        help="Benchmarks to run; --limit applies per dataset",
    )
    parser.add_argument("--limit", type=int, default=25, help="Examples per dataset")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32768,
        help="Qwen recommends 32768 for thinking mode. Lower it to probe the "
        "truncation cliff (e.g. 4096) — that sweep is the point of this script.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0.0 = greedy. Qwen recommends 1.0 for thinking mode; greedy is a "
        "known repetition trigger, so compare both.",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--keep-vision",
        action="store_true",
        help="Keep the vision tower and MTP head (default strips them)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or (
        f"baseline_bf16_{'-'.join(args.datasets)}_n{args.limit}_t{args.max_new_tokens}"
    )

    print(f"[1/4] loading datasets: {args.datasets} (limit {args.limit} each)")
    examples = load_suite(args.datasets, limit=args.limit, cache_dir=args.cache_dir)
    print(f"      {len(examples)} examples")

    print(f"[2/4] loading {args.model}")
    model = load_model(
        args.model, dtype="bfloat16", device_map=args.device_map, cache_dir=args.cache_dir
    )
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)

    if not args.keep_vision:
        report = strip_unused_modules(model)
        print(
            f"      stripped {report['num_params_removed']:,} params "
            f"({report['bytes_removed_bf16'] / 1e9:.3f} GB bf16)"
        )

    print(
        f"[3/4] generating (max_new_tokens={args.max_new_tokens}, "
        f"temperature={args.temperature}, batch={args.batch_size})"
    )
    started = time.time()
    predictions = run_eval(
        model,
        tokenizer,
        examples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
    )
    elapsed = time.time() - started

    config = {
        "model": args.model,
        "datasets": args.datasets,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "stripped_vision_mtp": not args.keep_vision,
        "elapsed_seconds": round(elapsed, 1),
    }

    print("[4/4] scoring")
    out_dir = save_results(
        args.output_dir, run_name=run_name, config=config, predictions=predictions
    )
    summary = json.loads((out_dir / "summary.json").read_text())

    print(f"\n=== {run_name} ===")
    print(format_summary(summary))
    print(f"\n  wall clock          {elapsed / 60:.1f} min")
    print(f"\nwrote {out_dir}/summary.json")

    if summary["overall"]["truncation_rate"] > 0.2:
        print(
            "\n!! truncation rate > 20% at BF16. Token efficiency is the bottleneck, "
            "not bits — raise --max-new-tokens and re-run before trusting any accuracy number."
        )


if __name__ == "__main__":
    main()
