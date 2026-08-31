#!/usr/bin/env python3
"""Capture completion-loss diagonal-Fisher statistics for block allocation.

For every text Linear, the cache stores E[x^2] for its input channels and
E[(dL/dy)^2] for its output channels. Their product weights quantization error
by both how often a direction is used and how strongly it affects the verified
completion loss. No evaluation example is read or retained.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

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
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--vocab-keep-file",
        type=Path,
        default=None,
        help=(
            "JSON list of retained output-token IDs. Restrict the loss softmax to these "
            "IDs and skip dropped targets; input token IDs remain unchanged."
        ),
    )
    parser.add_argument(
        "--loss-region",
        choices=("completion", "tail", "eos"),
        default="completion",
        help="Completion tokens whose loss defines the output-gradient importance field.",
    )
    parser.add_argument(
        "--tail-tokens",
        type=int,
        default=128,
        help="For --loss-region tail, supervise only the final N completion tokens.",
    )
    return parser.parse_args()


def mask_loss_region(
    labels: torch.Tensor,
    *,
    prompt_length: int,
    region: str,
    tail_tokens: int,
) -> torch.Tensor:
    """Mask labels in-place to the completion region defining the Fisher loss."""
    sequence_length = int(labels.shape[-1])
    labels[:, :prompt_length] = -100
    if region == "tail":
        labels[:, : max(prompt_length, sequence_length - tail_tokens)] = -100
    elif region == "eos":
        labels[:, :-1] = -100
    elif region != "completion":
        raise ValueError(f"unknown loss region: {region}")
    return labels


def load_loss_vocabulary(
    path: Path, *, vocab_size: int, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Validate retained IDs and build a full-ID to retained-column lookup.

    Keep-file order defines the selected logit columns. This is deliberately
    independent of artifact/evaluator imports and never changes input IDs.
    """
    raw = path.read_bytes()
    keep_ids = json.loads(raw)
    if not isinstance(keep_ids, list) or not keep_ids:
        raise ValueError("vocabulary keep file must contain a nonempty JSON list")
    if any(type(token_id) is not int for token_id in keep_ids):
        raise ValueError("vocabulary keep IDs must be integers")
    if len(set(keep_ids)) != len(keep_ids):
        raise ValueError("vocabulary keep IDs must be unique")
    if any(token_id < 0 or token_id >= vocab_size for token_id in keep_ids):
        raise ValueError(f"vocabulary keep IDs must be within [0, {vocab_size})")
    indices = torch.tensor(keep_ids, dtype=torch.long, device=device)
    lookup = torch.full((vocab_size,), -100, dtype=torch.long, device=device)
    lookup[indices] = torch.arange(len(keep_ids), device=device)
    return indices, lookup, hashlib.sha256(raw).hexdigest()


def remap_loss_labels(labels: torch.Tensor, lookup: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Copy labels into retained-vocabulary coordinates; dropped targets are ignored."""
    supervised = labels.ne(-100)
    targets = labels[supervised]
    if bool(((targets < 0) | (targets >= lookup.numel())).any()):
        raise ValueError("supervised target token is outside the full output vocabulary")
    remapped = torch.full_like(labels, -100)
    remapped[supervised] = lookup[targets]
    skipped = int((supervised & remapped.eq(-100)).sum())
    return remapped, skipped


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite Fisher cache: {args.out}")
    if args.num_samples < 8:
        raise SystemExit("--num-samples must be at least 8")
    if args.tail_tokens < 1:
        raise SystemExit("--tail-tokens must be positive")

    records = []
    with args.traces.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("problem") and row.get("completion"):
                records.append(row)
    random.Random(args.seed).shuffle(records)
    records = records[: args.num_samples]
    if len(records) < args.num_samples:
        raise SystemExit(f"requested {args.num_samples} usable traces, found {len(records)}")

    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    keep_indices = None
    label_lookup = None
    keep_sha256 = None
    if args.vocab_keep_file is not None:
        try:
            keep_indices, label_lookup, keep_sha256 = load_loss_vocabulary(
                args.vocab_keep_file,
                vocab_size=int(model.get_output_embeddings().weight.shape[0]),
                device=args.device,
            )
        except (OSError, ValueError) as exc:
            raise SystemExit(f"invalid --vocab-keep-file: {exc}") from exc
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        embedding = model.get_input_embeddings()
        embedding.register_forward_hook(
            lambda _module, _inputs, output: output.requires_grad_(True)
        )

    input_sums: dict[str, torch.Tensor] = {}
    input_counts: dict[str, int] = {}
    grad_sums: dict[str, torch.Tensor] = {}
    grad_counts: dict[str, int] = {}
    hooks = []

    def capture(name: str):
        def hook(_module, inputs, output) -> None:
            values = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            moment = values.square().sum(dim=0).cpu()
            input_sums[name] = input_sums.get(name, torch.zeros_like(moment)) + moment
            input_counts[name] = input_counts.get(name, 0) + values.shape[0]

            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return

            def capture_gradient(gradient: torch.Tensor) -> None:
                values = gradient.detach().float().reshape(-1, gradient.shape[-1])
                moment = values.square().sum(dim=0).cpu()
                grad_sums[name] = grad_sums.get(name, torch.zeros_like(moment)) + moment
                grad_counts[name] = grad_counts.get(name, 0) + values.shape[0]

            output.register_hook(capture_gradient)

        return hook

    for name, module in model.named_modules():
        if (
            isinstance(module, torch.nn.Linear)
            and TEXT_LINEAR.search(name)
            and not EXCLUDED.search(name)
        ):
            hooks.append(module.register_forward_hook(capture(name)))
    if len(hooks) < 100:
        raise SystemExit(
            f"matched only {len(hooks)} text Linear modules; architecture is incomplete"
        )

    started = time.time()
    token_count = 0
    supervised_tokens = 0
    supervised_tokens_before_vocab = 0
    skipped_target_tokens = 0
    skipped_all_targets_traces = 0
    losses = []
    for index, record in enumerate(records, 1):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": MATH_PROMPT.format(problem=record["problem"])}],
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
        sequence_length = int(encoded["input_ids"].shape[-1])
        prompt_length = min(
            len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
            sequence_length,
        )
        labels = encoded["input_ids"].clone()
        labels = mask_loss_region(
            labels,
            prompt_length=prompt_length,
            region=args.loss_region,
            tail_tokens=args.tail_tokens,
        )
        encoded = {key: value.to(args.device) for key, value in encoded.items()}
        labels = labels.to(args.device)
        shifted = labels[:, 1:]
        supervised_tokens_before_vocab += int(shifted.ne(-100).sum())
        if label_lookup is not None:
            shifted, skipped = remap_loss_labels(shifted, label_lookup)
            skipped_target_tokens += skipped
            if not bool(shifted.ne(-100).any()):
                skipped_all_targets_traces += 1
                del shifted, labels, encoded
                continue
        outputs = model(**encoded, use_cache=False)
        logits = outputs.logits[:, :-1, :]
        if keep_indices is not None:
            if logits.shape[-1] != label_lookup.numel():
                raise SystemExit("model logits do not match the validated output vocabulary")
            logits = logits.index_select(-1, keep_indices)
        valid = int(shifted.ne(-100).sum())
        if valid == 0:
            del outputs, logits, shifted, labels, encoded
            continue
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            shifted.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite completion loss at trace {index}")
        loss.backward()
        losses.append(float(loss.detach()))
        token_count += sequence_length
        supervised_tokens += valid
        del loss, outputs, logits, shifted, labels, encoded
        if torch.cuda.is_available() and index % 4 == 0:
            torch.cuda.empty_cache()
        print(
            f"[fisher] {index}/{len(records)} traces; {token_count:,} tokens; "
            f"{supervised_tokens:,} supervised",
            flush=True,
        )

    for hook in hooks:
        hook.remove()
    common = sorted(set(input_sums) & set(grad_sums))
    if len(common) < 100:
        raise SystemExit(
            f"captured gradients for only {len(common)} Linear modules; backward graph incomplete"
        )
    second_moments = {
        name: input_sums[name].div(max(input_counts[name], 1)).to(torch.float32) for name in common
    }
    output_grad_second_moments = {
        name: grad_sums[name].div(max(grad_counts[name], 1)).to(torch.float32) for name in common
    }
    selection_hash = hashlib.sha256(
        "\n".join(
            hashlib.sha256(
                (str(row["problem"]) + "\0" + str(row["completion"])).encode()
            ).hexdigest()
            for row in records
        ).encode()
    ).hexdigest()
    payload = {
        "format": "eaimath-fisher-sensitivity-v1",
        "model": args.model,
        "traces": str(args.traces),
        "num_samples": len(records),
        "max_length": args.max_length,
        "seed": args.seed,
        "loss_region": args.loss_region,
        "tail_tokens": args.tail_tokens if args.loss_region == "tail" else None,
        "tokens": token_count,
        "supervised_tokens": supervised_tokens,
        "supervised_tokens_before_vocab": supervised_tokens_before_vocab,
        "vocab_keep_file": str(args.vocab_keep_file) if args.vocab_keep_file else None,
        "vocab_keep_file_sha256": keep_sha256,
        "vocab_keep_count": int(keep_indices.numel()) if keep_indices is not None else None,
        "skipped_target_tokens": skipped_target_tokens,
        "skipped_all_targets_traces": skipped_all_targets_traces,
        "mean_completion_loss": sum(losses) / max(len(losses), 1),
        "selection_sha256": selection_hash,
        "second_moments": second_moments,
        "output_grad_second_moments": output_grad_second_moments,
        "counts": {name: input_counts[name] for name in common},
        "output_grad_counts": {name: grad_counts[name] for name in common},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "second_moments",
            "output_grad_second_moments",
            "counts",
            "output_grad_counts",
        }
    }
    report.update(
        {
            "linear_modules": len(common),
            "cache_bytes": args.out.stat().st_size,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
