#!/usr/bin/env python3
"""Capture diagonal input covariance for Round-13 rate--distortion allocation.

The cache contains only train-trace activation statistics, never evaluation
examples.  One vector per text Linear is enough to estimate
E||X(W-Q)||^2 without retaining any token activations.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from eaimath.data import MATH_PROMPT  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer  # noqa: E402

TEXT_LINEAR = re.compile(r"\.mlp\.|linear_attn|self_attn")
EXCLUDED = re.compile(r"visual|vision_tower|(^|\.)mtp\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite sensitivity cache: {args.out}")
    records = []
    with args.traces.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("problem") and row.get("completion"):
                records.append(row)
            if len(records) >= args.num_samples:
                break
    if len(records) < min(8, args.num_samples):
        raise SystemExit(f"need at least 8 usable traces, found {len(records)}")

    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def capture(name: str):
        def hook(_module, inputs) -> None:
            values = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            moment = values.square().sum(dim=0).cpu()
            sums[name] = sums.get(name, torch.zeros_like(moment)) + moment
            counts[name] = counts.get(name, 0) + values.shape[0]

        return hook

    for name, module in model.named_modules():
        if (
            isinstance(module, torch.nn.Linear)
            and TEXT_LINEAR.search(name)
            and not EXCLUDED.search(name)
        ):
            hooks.append(module.register_forward_pre_hook(capture(name)))
    if not hooks:
        raise SystemExit("no text Linear modules matched the Qwen3.5 architecture")

    started = time.time()
    token_count = 0
    with torch.inference_mode():
        for index, record in enumerate(records, 1):
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": MATH_PROMPT.format(problem=record["problem"]),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(
                prompt + record["completion"] + tokenizer.eos_token,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(args.device) for key, value in encoded.items()}
            token_count += int(encoded["input_ids"].numel())
            model(**encoded, use_cache=False)
            print(f"[sensitivity] {index}/{len(records)} traces; {token_count:,} tokens")

    for hook in hooks:
        hook.remove()
    second_moments = {
        name: sums[name].div(max(counts[name], 1)).to(torch.float32) for name in sums
    }
    if len(second_moments) < 100:
        raise SystemExit(
            f"captured only {len(second_moments)} Linear modules; architecture match is incomplete"
        )
    payload = {
        "format": "eaimath-sensitivity-v1",
        "model": args.model,
        "traces": str(args.traces),
        "num_samples": len(records),
        "max_length": args.max_length,
        "tokens": token_count,
        "second_moments": second_moments,
        "counts": counts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        key: value for key, value in payload.items() if key not in {"second_moments", "counts"}
    }
    report.update(
        {
            "linear_modules": len(second_moments),
            "cache_bytes": args.out.stat().st_size,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
