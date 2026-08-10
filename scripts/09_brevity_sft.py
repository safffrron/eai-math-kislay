#!/usr/bin/env python3
"""LoRA fine-tune on shortest-correct traces, then merge back to a bf16 model.

Takes the traces from `08_generate_traces.py` and teaches the model to reason
the way its own *shortest correct* attempts do. The output is a normal bf16 HF
checkpoint that the existing quantization pipeline consumes unchanged — brevity
becomes a property of the weights rather than of the decoding config.

LoRA rather than a full fine-tune: 4B parameters in bf16 plus Adam states is
~48 GB before activations, which does not fit alongside anything else on a
shared box. LoRA trains ~0.1% of that, then merges with no inference-time cost
and no size cost.

Only the completion is supervised — the prompt is masked out of the loss, so we
teach the model how to answer, not how to restate the question.

    python scripts/09_brevity_sft.py --traces data/traces.jsonl
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from eaimath.data import MATH_PROMPT  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer, save_checkpoint  # noqa: E402

IGNORE = -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brief"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--max-trace-tokens", type=int, default=6000,
        help="Drop traces longer than this — training on long ones defeats the purpose",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=6013)
    return parser.parse_args()


class TraceDataset(Dataset):
    """Prompt + completion, with the prompt masked out of the loss."""

    def __init__(self, records, tokenizer, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": MATH_PROMPT.format(problem=record["problem"])}],
            tokenize=False, add_generation_prompt=True,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = self.tokenizer(
            record["completion"] + self.tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]

        input_ids = (prompt_ids + completion_ids)[: self.max_length]
        labels = ([IGNORE] * len(prompt_ids) + completion_ids)[: self.max_length]
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
        }


def collate(batch, pad_id: int):
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad,), pad_id)]))
        labels.append(torch.cat([item["labels"], torch.full((pad,), IGNORE)]))
        mask.append(torch.cat([torch.ones(len(item["input_ids"])), torch.zeros(pad)]))
    return {
        "input_ids": torch.stack(input_ids).long(),
        "labels": torch.stack(labels).long(),
        "attention_mask": torch.stack(mask).long(),
    }


def main() -> None:
    args = parse_args()
    from peft import LoraConfig, get_peft_model

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records = [json.loads(line) for line in args.traces.open()]
    kept = [r for r in records if r["num_tokens"] <= args.max_trace_tokens]
    print(f"[1/4] {len(records)} traces, {len(kept)} within {args.max_trace_tokens} tokens")
    if not kept:
        raise SystemExit("no traces short enough — raise --max-trace-tokens")
    mean_len = sum(r["num_tokens"] for r in kept) / len(kept)
    print(f"      mean length of training traces: {mean_len:.0f} tokens")

    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    dataset = TraceDataset(kept, tokenizer, args.max_length)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
        generator=generator,
    )

    print(f"[2/4] loading {args.model} on {args.device}")
    model = load_model(
        args.model, dtype="bfloat16", device=args.device,
        cache_dir=args.cache_dir, multimodal=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Target the projections that carry the reasoning: MLP and both attention
    # kinds. Vision and MTP are excluded — they never run for a math prompt.
    peft_model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=[
            "gate_proj", "up_proj", "down_proj",
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        exclude_modules=r".*(visual|mtp).*",
    ))
    peft_model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=args.lr
    )
    steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.1
    )

    print(f"[3/4] training {args.epochs} epoch(s), {steps} optimizer steps")
    peft_model.train()
    step, running = 0, 0.0
    optimizer.zero_grad(set_to_none=True)
    accumulated = 0
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = peft_model(**batch).loss / args.grad_accum
            loss.backward()
            running += loss.item()
            accumulated += 1

            is_last_batch = epoch == args.epochs - 1 and i == len(loader) - 1
            if accumulated == args.grad_accum or is_last_batch:
                # Losses are divided by the nominal accumulation length. Bring
                # the final partial window back to the same effective scale.
                if accumulated < args.grad_accum:
                    correction = args.grad_accum / accumulated
                    for parameter in peft_model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"      epoch {epoch} step {step}/{steps} loss {running:.4f}")
                running = 0.0
                accumulated = 0

    print(f"[4/4] merging LoRA and saving to {args.out}")
    merged = peft_model.merge_and_unload()
    merged.config.use_cache = True
    save_checkpoint(merged, args.out, source_model=args.model, cache_dir=args.cache_dir)
    training_report = {
        "model": args.model,
        "traces": str(args.traces),
        "total_traces": len(records),
        "kept_traces": len(kept),
        "mean_kept_tokens": mean_len,
        "epochs": args.epochs,
        "optimizer_steps": step,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.grad_accum,
        "learning_rate": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "max_length": args.max_length,
        "max_trace_tokens": args.max_trace_tokens,
        "seed": args.seed,
    }
    (args.out / "training_report.json").write_text(json.dumps(training_report, indent=2))
    print(f"\nwrote {args.out}")
    print("\nNext:")
    print(f"  python scripts/02_baseline_eval.py --backend vllm --model {args.out} \\")
    print("      --datasets gate --repetition-penalty 1.10 --run-name brief_bf16")
    print(f"  python scripts/06_quant_sweep.py --model {args.out} --preset frontier "
          "--repetition-penalty 1.20")


if __name__ == "__main__":
    main()
