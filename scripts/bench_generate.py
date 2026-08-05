#!/usr/bin/env python3
"""Measure decode throughput, and whether the Gated DeltaNet fast path is live.

Eval throughput gates the whole project: every recipe needs a full gate-tier run,
and a thinking model emits thousands of tokens per problem. Before spending time
fixing toolchains, measure what we actually get.

    python scripts/bench_generate.py --batch-sizes 1 4 8 16
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--tokens", type=int, default=256, help="Tokens to generate per run")
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def report_fast_path() -> None:
    import importlib.util

    for module, label in (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d")):
        available = importlib.util.find_spec(module) is not None
        print(f"  {label:<24}{'available' if available else 'MISSING'}")


def main() -> None:
    args = parse_args()

    print("fast-path libraries:")
    report_fast_path()

    print(f"\nloading {args.model} on {args.device}")
    model = load_model(args.model, dtype="bfloat16", device=args.device, cache_dir=args.cache_dir)
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute the sum of all primes below 100."}],
        tokenize=False,
        add_generation_prompt=True,
    )

    print(f"\ngenerating {args.tokens} tokens per sequence, ignoring EOS\n")
    print(f"{'batch':>6}{'wall (s)':>11}{'tok/s total':>14}{'tok/s/seq':>12}{'peak GB':>10}")
    print("-" * 53)

    for batch_size in args.batch_sizes:
        inputs = tokenizer([prompt] * batch_size, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Warm up so Triton JIT and autotuning are not counted.
        with torch.inference_mode():
            model.generate(**inputs, max_new_tokens=8, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id)

        torch.cuda.reset_peak_memory_stats(model.device)
        torch.cuda.synchronize()
        started = time.time()
        with torch.inference_mode():
            model.generate(
                **inputs,
                max_new_tokens=args.tokens,
                min_new_tokens=args.tokens,  # defeat early EOS so runs are comparable
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.time() - started

        total = batch_size * args.tokens
        peak_gb = torch.cuda.max_memory_allocated(model.device) / 1e9
        print(
            f"{batch_size:>6}{elapsed:>11.1f}{total / elapsed:>14.1f}"
            f"{args.tokens / elapsed:>12.1f}{peak_gb:>10.1f}"
        )

    print(
        "\nRough guide: a full gate run is ~100 problems x ~8k tokens = ~800k tokens.\n"
        "At 500 tok/s that is ~27 min on one GPU, ~14 min on two."
    )


if __name__ == "__main__":
    main()
