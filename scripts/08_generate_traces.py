#!/usr/bin/env python3
"""Generate short-but-correct reasoning traces for brevity training.

Our measured bottleneck is length, not knowledge: `accuracy | finished` is ~1.0
across every quantized config we have built, down to 1.89 GB. Those models
answer correctly essentially everything they finish — they just run past the
32,768-token cap. At 1.89 GB the model finishes 2% of problems and gets 100% of
those right.

So the lever is to make the model reason *shorter*, and the cleanest way is to
train on its own shortest correct traces.

Method — best-of-k rejection sampling with two corrections the literature says
matter more than the filter itself:

**(1) Concise few-shot conditioning during generation (FS-BoN).** Sampling k
traces from the *unconditioned* model and keeping the shortest correct one buys
only ~12% length reduction (arXiv 2502.20122). Prepending concise exemplars so
the model generates shorter candidates in the first place raises that to ~30%.
Most of the gain is in the conditioning, not the selection.

**(2) Difficulty-adaptive selection, not the minimum.** Taking the shortest
correct trace teaches the model to under-think hard problems, and the effect is
worse for small models (arXiv 2605.28008). TokenSqueeze (arXiv 2511.13223)
instead takes the `q`-quantile of correct lengths with `q = alpha * (1 - p)`,
where `p` is the problem's own pass rate: easy problems collapse toward the
shortest chain, hard problems keep a longer one. Measured at 7B: MATH-500
-51.3% tokens for -0.4% accuracy, AIME24 *+1.8%* accuracy at -31.6% tokens.

Be honest about the limits of (2) at our sample count: the quantile can only
differentiate when a problem produced *several* correct traces, and a hard
problem typically produces one or none. At k=4 it is close to a no-op. The
protection against under-thinking therefore comes mostly from a structural
property rather than from the rule — a hard problem contributes its single
correct trace, which is long, while an easy one contributes the shortest of
many. `num_correct_of_k` is recorded per trace so we can check after the fact
whether hard problems are actually underrepresented, and reweight if they are.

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

# Conditions generation toward shorter candidates. Per arXiv 2502.20122 this
# accounts for most of the achievable reduction; the shortest-correct filter
# alone gives only ~12%.
CONCISE_PREAMBLE = (
    "Solve efficiently. Do the necessary work, state each step once, and commit "
    "to the answer as soon as you have verified it. Do not restate the problem, "
    "do not re-derive steps you have already done, and do not second-guess a "
    "result you have already checked.\n\n"
)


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
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Selection quantile scale: q = alpha*(1-pass_rate); 0 = always shortest. "
        "Note this only differentiates when a problem has several correct traces, "
        "so at small k it is close to a no-op — see the module docstring.",
    )
    parser.add_argument(
        "--few-shot", type=int, default=4,
        help="Concise exemplars prepended during generation (FS-BoN). This is where "
        "most of the length reduction comes from, not the selection filter.",
    )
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
    preamble = CONCISE_PREAMBLE if args.few_shot else ""
    prompts = build_chat_prompts(
        tokenizer, [preamble + build_prompt(ex) for ex in examples]
    )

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
            # Difficulty-adaptive: the q-quantile of correct lengths, not the
            # minimum. p is this problem's own pass rate, so easy problems
            # collapse toward the shortest chain while hard ones keep a longer
            # one -- which is what stops the model learning to under-think.
            pass_rate = len(correct) / args.k
            quantile = args.alpha * (1.0 - pass_rate)
            by_length = sorted(correct, key=lambda c: len(c.token_ids))
            rank = round(quantile * (len(by_length) - 1))
            best = by_length[min(rank, len(by_length) - 1)]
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
        print(
            f"  kept / longest ratio  {ratio:.2f} "
            f"({100 * (1 - ratio):.0f}% fewer tokens)"
        )
    print(f"  wall clock            {elapsed:.1f} min")
    print(f"\nwrote {args.out}")
    print("\nNext: python scripts/09_brevity_sft.py --traces " + str(args.out))


if __name__ == "__main__":
    main()
