#!/usr/bin/env python3
"""LoRA fine-tune on shortest-correct traces, then merge back to a bf16 model.

Takes the traces from `08_generate_traces.py` and teaches the model to reason
the way its own *shortest correct* attempts do. The output is a normal bf16 HF
checkpoint that the existing quantization pipeline consumes unchanged — brevity
becomes a property of the weights rather than of the decoding config.

LoRA rather than a full fine-tune: 4B parameters in bf16 plus Adam states is
~48 GB before activations, which does not fit alongside anything else on a
shared box. LoRA trains ~0.1% of that. It can either be merged for ordinary
inference or stored unmerged as a small, explicitly charged recovery residual.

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
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from eaimath.data import MATH_PROMPT  # noqa: E402
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer, save_checkpoint  # noqa: E402
from eaimath.peft_compat import prepare_dense_lora_dispatch  # noqa: E402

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
    parser.add_argument(
        "--loss-profile",
        choices=("uniform", "early", "tail", "boundary"),
        default="uniform",
        help=(
            "Weight all completion tokens equally, emphasize the first reasoning "
            "tokens, the final tokens, or both boundaries."
        ),
    )
    parser.add_argument(
        "--focus-tokens",
        type=int,
        default=512,
        help="Number of completion tokens emphasized at each selected boundary.",
    )
    parser.add_argument(
        "--focus-weight",
        type=float,
        default=2.0,
        help="Relative loss weight for tokens selected by --loss-profile.",
    )
    parser.add_argument(
        "--target-profile",
        choices=("full", "mlp"),
        default="full",
        help="Use all reasoning projections, or an MLP-only adapter for a tight A budget.",
    )
    parser.add_argument(
        "--adapter-out",
        type=Path,
        help="Store the unmerged LoRA factors as a charged compact residual.",
    )
    parser.add_argument(
        "--base-representation-report",
        type=Path,
        help="Extreme report whose byte count is combined with --adapter-out.",
    )
    parser.add_argument("--representation-ceiling", type=int)
    parser.add_argument(
        "--vocab-keep-file",
        type=Path,
        help=(
            "JSON token-id list used by a vocabulary-truncated model. Mask unavailable "
            "completion labels and logits so training matches restricted evaluation."
        ),
    )
    return parser.parse_args()


class TraceDataset(Dataset):
    """Prompt + completion, with the prompt masked out of the loss."""

    def __init__(
        self,
        records,
        tokenizer,
        max_length: int,
        allowed_token_ids: set[int] | None = None,
        loss_profile: str = "uniform",
        focus_tokens: int = 512,
        focus_weight: float = 2.0,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.allowed_token_ids = allowed_token_ids
        self.loss_profile = loss_profile
        self.focus_tokens = focus_tokens
        self.focus_weight = focus_weight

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
        if self.allowed_token_ids is not None:
            labels = [
                token_id if token_id == IGNORE or token_id in self.allowed_token_ids else IGNORE
                for token_id in labels
            ]
        prompt_kept = min(len(prompt_ids), len(input_ids))
        completion_kept = len(input_ids) - prompt_kept
        completion_weights = torch.ones(completion_kept, dtype=torch.float32)
        if completion_kept and self.loss_profile != "uniform":
            focused = torch.zeros(completion_kept, dtype=torch.bool)
            width = min(self.focus_tokens, completion_kept)
            if self.loss_profile in {"early", "boundary"}:
                focused[:width] = True
            if self.loss_profile in {"tail", "boundary"}:
                focused[-width:] = True
            completion_weights[focused] = self.focus_weight
        loss_weights = torch.cat(
            [torch.zeros(prompt_kept, dtype=torch.float32), completion_weights]
        )
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "loss_weights": loss_weights,
        }


def collate(batch, pad_id: int):
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask, loss_weights = [], [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad,), pad_id)]))
        labels.append(torch.cat([item["labels"], torch.full((pad,), IGNORE)]))
        mask.append(torch.cat([torch.ones(len(item["input_ids"])), torch.zeros(pad)]))
        loss_weights.append(
            torch.cat([item["loss_weights"], torch.zeros(pad, dtype=torch.float32)])
        )
    return {
        "input_ids": torch.stack(input_ids).long(),
        "labels": torch.stack(labels).long(),
        "attention_mask": torch.stack(mask).long(),
        "loss_weights": torch.stack(loss_weights).float(),
    }


def main() -> None:
    args = parse_args()
    from peft import LoraConfig, get_peft_model

    random.seed(args.seed)
    if args.focus_tokens < 1:
        raise SystemExit("--focus-tokens must be positive")
    if args.focus_weight < 1:
        raise SystemExit("--focus-weight must be at least 1")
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
    allowed_token_ids = None
    if args.vocab_keep_file:
        raw_ids = json.loads(args.vocab_keep_file.read_text())
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or any(not isinstance(token_id, int) for token_id in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)
        ):
            raise SystemExit("--vocab-keep-file must contain a non-empty unique JSON id list")
        allowed_token_ids = set(raw_ids)
        print(f"      restricted training vocabulary: {len(allowed_token_ids):,} tokens")
    dataset = TraceDataset(
        kept,
        tokenizer,
        args.max_length,
        allowed_token_ids,
        loss_profile=args.loss_profile,
        focus_tokens=args.focus_tokens,
        focus_weight=args.focus_weight,
    )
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
        # Non-reentrant checkpointing remains compatible when only LoRA
        # parameters (rather than embedding outputs) require gradients.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    targets = ["gate_proj", "up_proj", "down_proj"]
    if args.target_profile == "full":
        targets.extend(
            [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "out_proj",
            ]
        )
    # Target the projections that carry the reasoning. Vision and MTP are
    # excluded — they never run for a math prompt.
    if prepare_dense_lora_dispatch(model):
        print(
            "      PEFT dense-LoRA dispatch: optional quantized backends bypassed "
            "(shared quantization packages remain installed)"
        )
    peft_model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=targets,
        exclude_modules=r".*(visual|mtp).*",
    ))
    peft_model.print_trainable_parameters()
    trainable_parameters = sum(
        parameter.numel() for parameter in peft_model.parameters() if parameter.requires_grad
    )
    training_tensor_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in peft_model.parameters()
        if parameter.requires_grad
    )
    # Recovery adapters are physically stored at BF16 even when PEFT keeps
    # their train-time master parameters in FP32.
    adapter_tensor_bytes = trainable_parameters * 2
    base_representation = None
    if args.base_representation_report:
        base_representation = json.loads(args.base_representation_report.read_text())
        projected = int(base_representation["total_bytes"]) + adapter_tensor_bytes
        if args.representation_ceiling and projected > args.representation_ceiling:
            raise SystemExit(
                "adapter cannot fit the representation ceiling before training: "
                f"base={base_representation['total_bytes']:,}, "
                f"adapter tensors={adapter_tensor_bytes:,}, "
                f"ceiling={args.representation_ceiling:,}"
            )

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=args.lr
    )
    steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.1
    )

    print(f"[3/4] training {args.epochs} epoch(s), {steps} optimizer steps")
    peft_model.train()
    allowed_vocab_mask = None
    if allowed_token_ids is not None:
        text_config = getattr(model.config, "text_config", model.config)
        vocab_size = int(text_config.vocab_size)
        if min(allowed_token_ids) < 0 or max(allowed_token_ids) >= vocab_size:
            raise SystemExit(
                f"vocabulary id outside model range [0, {vocab_size}): "
                f"min={min(allowed_token_ids)}, max={max(allowed_token_ids)}"
            )
        allowed_vocab_mask = torch.zeros(vocab_size, dtype=torch.bool, device=model.device)
        allowed_vocab_mask[list(allowed_token_ids)] = True
    step, running = 0, 0.0
    optimizer.zero_grad(set_to_none=True)
    accumulated = 0
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = peft_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            if allowed_vocab_mask is not None:
                # A vocabulary-truncated physical checkpoint cannot emit omitted
                # ids. Match that denominator during quantized-source recovery.
                shift_logits = shift_logits.masked_fill(
                    ~allowed_vocab_mask.view(1, 1, -1),
                    torch.finfo(shift_logits.dtype).min,
                )
            shift_labels = batch["labels"][:, 1:].contiguous()
            weights = batch["loss_weights"][:, 1:].contiguous()
            token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=IGNORE,
                reduction="none",
            ).view_as(shift_labels)
            valid = shift_labels.ne(IGNORE)
            weighted = weights * valid
            loss = (token_loss * weighted).sum() / weighted.sum().clamp_min(1.0)
            loss = loss / args.grad_accum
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

    adapter_disk_bytes = 0
    if args.adapter_out:
        if args.adapter_out.exists() and (
            not args.adapter_out.is_dir() or any(args.adapter_out.iterdir())
        ):
            raise SystemExit(f"refusing to overwrite non-empty adapter: {args.adapter_out}")
        for parameter in peft_model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(torch.bfloat16)
        peft_model.save_pretrained(args.adapter_out, safe_serialization=True)
        adapter_disk_bytes = sum(
            path.stat().st_size for path in args.adapter_out.rglob("*") if path.is_file()
        )
        if base_representation is not None and args.representation_ceiling:
            actual = int(base_representation["total_bytes"]) + adapter_disk_bytes
            if actual > args.representation_ceiling:
                raise SystemExit(
                    "physical adapter exceeds the representation ceiling: "
                    f"base={base_representation['total_bytes']:,}, "
                    f"adapter={adapter_disk_bytes:,}, ceiling={args.representation_ceiling:,}"
                )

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
        "loss_profile": args.loss_profile,
        "focus_tokens": args.focus_tokens,
        "focus_weight": args.focus_weight,
        "target_profile": args.target_profile,
        "target_modules": targets,
        "trainable_parameters": trainable_parameters,
        "adapter_training_tensor_bytes": training_tensor_bytes,
        "adapter_tensor_bytes": adapter_tensor_bytes,
        "adapter_disk_bytes": adapter_disk_bytes,
        "adapter_path": None if args.adapter_out is None else str(args.adapter_out),
        "base_representation_bytes": None
        if base_representation is None
        else int(base_representation["total_bytes"]),
        "representation_total_bytes": None
        if base_representation is None
        else int(base_representation["total_bytes"]) + adapter_disk_bytes,
        "representation_ceiling": args.representation_ceiling,
        "vocab_keep_file": None
        if args.vocab_keep_file is None
        else str(args.vocab_keep_file),
        "restricted_vocab_size": None
        if allowed_token_ids is None
        else len(allowed_token_ids),
    }
    (args.out / "training_report.json").write_text(json.dumps(training_report, indent=2))
    keep_file = Path(args.model) / "keep_ids.json"
    if keep_file.is_file():
        shutil.copy(keep_file, args.out / "keep_ids.json")
    print(f"\nwrote {args.out}")
    print("\nNext:")
    print(f"  python scripts/02_baseline_eval.py --backend vllm --model {args.out} \\")
    print("      --datasets gate --repetition-penalty 1.10 --run-name brief_bf16")
    print(f"  python scripts/06_quant_sweep.py --model {args.out} --preset frontier "
          "--repetition-penalty 1.20")


if __name__ == "__main__":
    main()
