#!/usr/bin/env python3
"""Capture shared real-activation/gradient fields for all Round-24 screens."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--positions-per-module", type=int, default=768)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def choose_modules(model: torch.nn.Module) -> dict[str, str]:
    linears = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not re.search(r"visual|vision_tower|(^|\.)mtp\.", name)
    }
    if not linears:
        raise RuntimeError("no text Linear modules found")

    def largest(pattern: str) -> str:
        matches = [name for name in linears if re.search(pattern, name)]
        if not matches:
            raise RuntimeError(f"architecture has no Linear matching {pattern!r}")
        return max(matches, key=lambda name: linears[name].weight.numel())

    mlp = largest(r"\.mlp\.")
    attention = largest(r"self_attn")
    gdn_anchor = largest(r"linear_attn")
    prefix = gdn_anchor.split(".linear_attn.", 1)[0] + ".linear_attn."
    gdn_names = [name for name in linears if name.startswith(prefix)]
    # Preserve the entire affine boundary of one GDN block: the four largest
    # projections plus the small recurrence-control projections when present.
    gdn_names = sorted(gdn_names, key=lambda name: linears[name].weight.numel(), reverse=True)
    chosen_gdn = gdn_names[:4]
    for name in gdn_names:
        if re.search(r"in_proj_[ab]$", name) and name not in chosen_gdn:
            chosen_gdn.append(name)
    selected = {"mlp": mlp, "full_attn": attention}
    selected.update({f"gdn_{index}": name for index, name in enumerate(chosen_gdn)})

    suffix = mlp.split(".mlp.", 1)[1]
    followers = [
        name
        for name in linears
        if name.endswith(".mlp." + suffix)
        and name != mlp
        and linears[name].weight.shape == linears[mlp].weight.shape
    ]
    if followers:
        selected["mlp_follower"] = followers[len(followers) // 2]
    return selected


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite Round-24 field cache: {args.out}")
    if args.num_samples < 8 or args.positions_per_module < 128:
        raise SystemExit("need at least 8 traces and 128 positions per module")
    records = []
    with args.traces.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("problem") and row.get("completion"):
                records.append(row)
    random.Random(args.seed).shuffle(records)
    records = records[: args.num_samples]
    if len(records) != args.num_samples:
        raise SystemExit(f"requested {args.num_samples} traces, found {len(records)}")

    tokenizer = load_tokenizer(args.model)
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        device_map=None,
        multimodal=True,
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    selected = choose_modules(model)
    reverse = {name: role for role, name in selected.items()}
    named = dict(model.named_modules())
    input_chunks: dict[str, list[torch.Tensor]] = {role: [] for role in selected}
    grad_chunks: dict[str, list[torch.Tensor]] = {role: [] for role in selected}
    input_counts = {role: 0 for role in selected}
    grad_counts = {role: 0 for role in selected}
    hooks = []

    def capture(role: str):
        def hook(_module, inputs, output) -> None:
            values = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            remaining = args.positions_per_module - input_counts[role]
            if remaining > 0:
                sample = values[:remaining].to(device="cpu", dtype=torch.float16).contiguous()
                input_chunks[role].append(sample)
                input_counts[role] += sample.shape[0]
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return

            def capture_gradient(gradient: torch.Tensor) -> None:
                values = gradient.detach().reshape(-1, gradient.shape[-1])
                remaining = args.positions_per_module - grad_counts[role]
                if remaining > 0:
                    sample = values[:remaining].to(device="cpu", dtype=torch.float16).contiguous()
                    grad_chunks[role].append(sample)
                    grad_counts[role] += sample.shape[0]

            output.register_hook(capture_gradient)

        return hook

    for name, module in named.items():
        if name in reverse:
            hooks.append(module.register_forward_hook(capture(reverse[name])))

    started = time.time()
    total_tokens = 0
    supervised = 0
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
        prompt_length = min(
            len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
            encoded["input_ids"].shape[-1],
        )
        labels = encoded["input_ids"].clone()
        labels[:, :prompt_length] = -100
        encoded = {key: value.to(args.device) for key, value in encoded.items()}
        labels = labels.to(args.device)
        output = model(**encoded, use_cache=False)
        logits = output.logits[:, :-1, :]
        shifted = labels[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            shifted.reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        losses.append(float(loss.detach()))
        total_tokens += int(encoded["input_ids"].numel())
        supervised += int(shifted.ne(-100).sum())
        del loss, output, logits, shifted, labels, encoded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[r24 fields] {index}/{len(records)} traces; {total_tokens:,} tokens; "
            f"captured min={min(input_counts.values())}/{args.positions_per_module}",
            flush=True,
        )

    for hook in hooks:
        hook.remove()
    if min(input_counts.values()) < min(128, args.positions_per_module):
        raise SystemExit(f"insufficient representative activations: {input_counts}")
    inputs = {role: torch.cat(chunks) for role, chunks in input_chunks.items()}
    gradients = {
        role: torch.cat(chunks) if chunks else torch.empty(0)
        for role, chunks in grad_chunks.items()
    }
    module_shapes = {role: list(named[name].weight.shape) for role, name in selected.items()}
    payload = {
        "format": "eaimath-r24-fields-v1",
        "model": args.model,
        "traces": str(args.traces),
        "seed": args.seed,
        "num_samples": len(records),
        "max_length": args.max_length,
        "positions_per_module": args.positions_per_module,
        "tokens": total_tokens,
        "supervised_tokens": supervised,
        "mean_loss": sum(losses) / len(losses),
        "selection_sha256": hashlib.sha256(
            "\n".join(
                hashlib.sha256(
                    (str(row["problem"]) + "\0" + str(row["completion"])).encode()
                ).hexdigest()
                for row in records
            ).encode()
        ).hexdigest(),
        "modules": selected,
        "module_shapes": module_shapes,
        "inputs": inputs,
        "output_gradients": gradients,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.out)
    report = {
        key: value for key, value in payload.items() if key not in {"inputs", "output_gradients"}
    }
    report.update(
        {
            "input_counts": input_counts,
            "gradient_counts": grad_counts,
            "cache_bytes": args.out.stat().st_size,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    report_path = args.out.with_suffix(args.out.suffix + ".json")
    report_temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    report_temporary.write_text(json.dumps(report, indent=2) + "\n")
    report_temporary.replace(report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
