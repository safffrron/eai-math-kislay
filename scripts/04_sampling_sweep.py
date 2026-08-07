#!/usr/bin/env python3
"""Does the 45% truncation come from the problems, or from greedy decoding?

The baseline runs greedy (temperature=0). Qwen's card recommends
temperature=1.0, top_p=0.95, top_k=20, **presence_penalty=1.5** for thinking
mode — and greedy is a documented repetition trigger while presence_penalty is
explicitly an anti-repetition measure. If our truncation is partly a decoding
artifact rather than genuine problem difficulty, that is a large free win and it
changes what we optimize.

This is a 2x2 ablation separating the two effects:

              no penalty        presence_penalty=1.5
  greedy      greedy            greedy_pp
  sampled     qwen_sampled      qwen_recommended

One vLLM engine is loaded once and reused across all configs — startup is ~2 min
and reloading per config would dominate a short sweep.

    python scripts/04_sampling_sweep.py --datasets gate
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from eaimath.data import REGISTRY, SUITES, load_suite  # noqa: E402
from eaimath.evaluate import run_eval_vllm, save_results, summarize  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_tokenizer  # noqa: E402

CONFIGS: dict[str, dict[str, float]] = {
    "greedy": {"temperature": 0.0, "presence_penalty": 0.0},
    "greedy_pp": {"temperature": 0.0, "presence_penalty": 1.5},
    "qwen_sampled": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
    },
    "qwen_recommended": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
    },
    # presence_penalty is a vLLM/OpenAI concept -- HF `generate` has no such
    # argument, only the multiplicative repetition_penalty. Since the course
    # harness uses HF, we need the portable equivalent, and these bracket it.
    "greedy_rp105": {"temperature": 0.0, "repetition_penalty": 1.05},
    "greedy_rp110": {"temperature": 0.0, "repetition_penalty": 1.10},
    "greedy_rp115": {"temperature": 0.0, "repetition_penalty": 1.15},
    # A quantized model rambles more than the one 1.10 was tuned on, so its
    # optimal penalty is probably higher. Cheapest available lever on truncation.
    "greedy_rp120": {"temperature": 0.0, "repetition_penalty": 1.20},
    "greedy_rp125": {"temperature": 0.0, "repetition_penalty": 1.25},
    "greedy_rp130": {"temperature": 0.0, "repetition_penalty": 1.30},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--datasets", nargs="+", default=["gate"], choices=sorted(REGISTRY) + sorted(SUITES)
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(CONFIGS),
        choices=list(CONFIGS),
        help="Subset of sampling configs to run",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    examples = load_suite(args.datasets, limit=args.limit, cache_dir=args.cache_dir)
    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    print(f"[sweep] {len(examples)} examples x {len(args.configs)} configs")

    suite_tag = "-".join(args.datasets)
    summaries: dict[str, dict] = {}
    llm = None

    for i, name in enumerate(args.configs, 1):
        config = CONFIGS[name]
        print(f"\n{'=' * 60}\n[{i}/{len(args.configs)}] {name}: {config}\n{'=' * 60}")
        started = time.time()

        predictions, llm = run_eval_vllm(
            args.model,
            tokenizer,
            examples,
            max_new_tokens=args.max_new_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            llm=llm,  # reuse the engine across configs
            **config,
        )
        elapsed = time.time() - started

        run_name = f"sampling_{suite_tag}_{name}_t{args.max_new_tokens}"
        save_results(
            args.output_dir,
            run_name=run_name,
            config={
                "model": args.model,
                "datasets": args.datasets,
                "max_new_tokens": args.max_new_tokens,
                "backend": "vllm",
                "sampling_config": name,
                **config,
                "elapsed_seconds": round(elapsed, 1),
            },
            predictions=predictions,
        )
        summaries[name] = summarize(predictions)
        print(f"  -> acc {summaries[name]['accuracy']:.3f}  "
              f"trunc {summaries[name]['truncation_rate']:.3f}  "
              f"tok {summaries[name]['mean_generated_tokens']:.0f}  "
              f"({elapsed / 60:.1f} min)")

    print(f"\n\n{'=' * 78}\nSAMPLING SWEEP — {suite_tag}, n={len(examples)}, "
          f"cap={args.max_new_tokens}\n{'=' * 78}")
    header = (
        f"{'config':<20}{'acc':>7}{'trunc':>8}{'close':>8}"
        f"{'mean tok':>10}{'med tok':>9}{'acc|fin':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, s in summaries.items():
        acc_fin = s["accuracy_when_finished"]
        print(
            f"{name:<20}{s['accuracy']:>7.3f}{s['truncation_rate']:>8.3f}"
            f"{s['think_close_rate']:>8.3f}{s['mean_generated_tokens']:>10.0f}"
            f"{s['median_generated_tokens']:>9.0f}"
            f"{(f'{acc_fin:.3f}' if acc_fin is not None else '-'):>9}"
        )

    best = min(summaries.items(), key=lambda kv: kv[1]["truncation_rate"])
    baseline = summaries.get("greedy")
    print()
    if baseline and best[0] != "greedy":
        delta_trunc = best[1]["truncation_rate"] - baseline["truncation_rate"]
        delta_acc = best[1]["accuracy"] - baseline["accuracy"]
        print(
            f"lowest truncation: {best[0]} ({best[1]['truncation_rate']:.3f}, "
            f"{delta_trunc:+.3f} vs greedy; accuracy {delta_acc:+.3f})"
        )
        print(
            "\nIf a decoding change alone moves truncation materially, the 45% "
            "baseline is partly an artifact of greedy decoding, not problem\n"
            "difficulty -- and we must find out which settings the graders use."
        )
    else:
        print(f"lowest truncation: {best[0]} ({best[1]['truncation_rate']:.3f})")

    out = args.output_dir / f"sampling_sweep_{suite_tag}_t{args.max_new_tokens}.json"
    out.write_text(json.dumps(summaries, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
