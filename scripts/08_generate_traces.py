#!/usr/bin/env python3
"""Generate short-but-correct reasoning traces for brevity training.

Our measured bottleneck is length, not knowledge: `accuracy | finished` is ~1.0
across every quantized config we have built, down to 1.89 GB. Those models
answer correctly essentially everything they finish — they just run past the
32,768-token cap. At 1.89 GB the model finishes 2% of problems and gets 100% of
those right.

So the lever is to make the model reason *shorter*, and the cleanest way is to
train on its own shortest correct traces.

Method — **best-of-k shortest-correct rejection sampling**: sample k traces per
problem at temperature, discard the wrong ones, keep the shortest survivor. The
resulting dataset is on-distribution (the model's own voice), verifiably
correct, and systematically shorter than the model's default behaviour. Training
on it teaches brevity without teaching mistakes.

Why train the **bf16** model rather than a quantized one: brevity then becomes a
property of the weights, inherited by every config we quantize afterwards, and
robust to whatever decoding the graders use — unlike `repetition_penalty`, which
they may override. It also needs no QAT machinery; our existing quantize/eval
pipeline applies unchanged.

    python scripts/08_generate_traces.py --num-problems 1500 --k 4

Cost: roughly `problems x k x mean_tokens / 1200` seconds. 1500 x 4 x 4000 is
about 5.5 hours on one GPU. Run it overnight, or split across two GPUs with
--shard-index / --num-shards.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from eaimath.answers import answers_match, extract_answer  # noqa: E402
from eaimath.data import MATH_SUBJECTS, build_prompt, load_dataset_examples  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_tokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="math_train")
    parser.add_argument(
        "--subjects", nargs="+", default=list(MATH_SUBJECTS),
        help="MATH subject configs to draw from (hendrycks_math only)",
    )
    parser.add_argument("--num-problems", type=int, default=1500)
    parser.add_argument(
        "--k", type=int, default=4,
        help="Samples per problem; we keep the shortest correct one",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8,
        help="Must be > 0 — k identical greedy samples would be pointless",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--out", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from vllm import LLM, SamplingParams

    from eaimath.generate import build_chat_prompts

    print(f"[1/4] loading problems from {args.dataset}")
    examples = []
    if args.dataset == "math_train":
        from eaimath.data import TRAIN_REGISTRY
        from dataclasses import replace

        base = TRAIN_REGISTRY["math_train"]
        per_subject = max(1, args.num_problems // len(args.subjects))
        for subject in args.subjects:
            try:
                examples += load_dataset_examples(
                    replace(base, config=subject), limit=per_subject,
                    cache_dir=args.cache_dir,
                )
            except Exception as exc:  # noqa: BLE001 - report and keep going
                print(f"      skipped {subject}: {exc}")
    else:
        examples = load_dataset_examples(
            args.dataset, limit=args.num_problems, cache_dir=args.cache_dir
        )

    if args.num_shards > 1:
        examples = examples[args.shard_index :: args.num_shards]
    examples = examples[: args.num_problems]
    print(f"      {len(examples)} problems x k={args.k} samples")

    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    prompts = build_chat_prompts(tokenizer, [build_prompt(ex) for ex in examples])

    print(f"[2/4] loading {args.model}")
    llm = LLM(
        model=args.model, dtype="bfloat16", trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_new_tokens + 2048, seed=args.seed,
    )

    print(f"[3/4] sampling (temperature={args.temperature}, k={args.k})")
    started = time.time()
    outputs = llm.generate(
        prompts,
        SamplingParams(
            n=args.k, temperature=args.temperature, top_p=0.95, top_k=20,
            max_tokens=args.max_new_tokens, repetition_penalty=1.10,
        ),
    )

    print("[4/4] selecting shortest correct trace per problem")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept, stats = 0, {"lengths": [], "defaults": [], "n_correct": []}

    with args.out.open("w") as fh:
        for example, request in zip(examples, outputs):
            correct = [
                c for c in request.outputs
                if answers_match(extract_answer(c.text), example.answer)
                and c.finish_reason != "length"
            ]
            stats["n_correct"].append(len(correct))
            if not correct:
                continue
            # The whole point: shortest survivor, not the first.
            best = min(correct, key=lambda c: len(c.token_ids))
            longest = max(request.outputs, key=lambda c: len(c.token_ids))
            stats["lengths"].append(len(best.token_ids))
            stats["defaults"].append(len(longest.token_ids))

            fh.write(json.dumps({
                "example_id": example.example_id,
                "problem": example.problem,
                "answer": example.answer,
                "completion": best.text,
                "num_tokens": len(best.token_ids),
                "num_correct_of_k": len(correct),
            }) + "\n")
            kept += 1

    elapsed = (time.time() - started) / 60
    print(f"\n{'=' * 62}\nTRACE GENERATION\n{'=' * 62}")
    print(f"  problems attempted    {len(examples)}")
    print(f"  traces kept           {kept}  ({100 * kept / max(len(examples), 1):.0f}%)")
    if stats["lengths"]:
        print(f"  mean correct-of-{args.k}     {statistics.mean(stats['n_correct']):.2f}")
        print(f"  kept trace length     mean {statistics.mean(stats['lengths']):.0f}"
              f"  median {statistics.median(stats['lengths']):.0f}")
        print(f"  longest sample        mean {statistics.mean(stats['defaults']):.0f}")
        ratio = statistics.mean(stats["lengths"]) / statistics.mean(stats["defaults"])
        print(f"  brevity ratio         {ratio:.2f}x shorter than the model's longest")
    print(f"  wall clock            {elapsed:.1f} min")
    print(f"\nwrote {args.out}")
    print("\nNext: python scripts/09_brevity_sft.py --traces " + str(args.out))


if __name__ == "__main__":
    main()
