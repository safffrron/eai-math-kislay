#!/usr/bin/env python3
"""Cache a compact teacher distribution over a truncated output vocabulary.

The cache retains top-k probabilities plus one explicit "all other kept ids"
mass for completion positions only. This makes multiple Round-18 distillation
arms use exactly the same teacher evidence without storing full 248k logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from eaimath.data import MATH_PROMPT
from eaimath.model import DEFAULT_MODEL, load_model, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--traces", type=Path, default=Path("data/traces.jsonl"))
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-trace-tokens", type=int, default=2500)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def load_keep_ids(path: Path) -> list[int]:
    ids = json.loads(path.read_text())
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise SystemExit("--keep-ids must contain a non-empty unique JSON id list")
    if any(not isinstance(token_id, int) or token_id < 0 for token_id in ids):
        raise SystemExit("--keep-ids contains an invalid token id")
    return ids


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite teacher cache: {args.out}")
    if args.top_k < 2:
        raise SystemExit("--top-k must be at least 2")
    if args.temperature <= 0:
        raise SystemExit("--temperature must be positive")

    keep_ids = load_keep_ids(args.keep_ids)
    if args.top_k >= len(keep_ids):
        raise SystemExit("--top-k must be smaller than the retained vocabulary")
    records = [json.loads(line) for line in args.traces.open()]
    records = [
        row
        for row in records
        if row.get("problem")
        and row.get("completion")
        and int(row.get("num_tokens", args.max_trace_tokens + 1)) <= args.max_trace_tokens
    ]
    if not records:
        raise SystemExit("no eligible teacher traces")

    tokenizer = load_tokenizer(args.model, cache_dir=args.cache_dir)
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    model.eval()
    keep_gpu = torch.tensor(keep_ids, dtype=torch.long, device=args.device)
    text_config = getattr(model.config, "text_config", model.config)
    vocab_size = int(text_config.vocab_size)
    if keep_gpu.max().item() >= vocab_size:
        raise SystemExit("retained vocabulary contains an id outside the teacher vocabulary")
    local_lookup = torch.full((vocab_size,), -1, dtype=torch.int32)
    local_lookup[torch.tensor(keep_ids, dtype=torch.long)] = torch.arange(
        len(keep_ids), dtype=torch.int32
    )

    cached = []
    selected_hashes = []
    supervised = 0
    top_mass_sum = 0.0
    started = time.time()
    with torch.inference_mode():
        for index, record in enumerate(records, 1):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": MATH_PROMPT.format(problem=record["problem"])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            completion_ids = tokenizer(
                record["completion"] + tokenizer.eos_token,
                add_special_tokens=False,
            )["input_ids"]
            input_ids = (prompt_ids + completion_ids)[: args.max_length]
            labels = ([-100] * len(prompt_ids) + completion_ids)[: args.max_length]
            if len(input_ids) < 2:
                continue
            shifted_labels = torch.tensor(labels[1:], dtype=torch.long)
            valid = shifted_labels.ne(-100)
            local_labels = torch.full_like(shifted_labels, -100, dtype=torch.int32)
            valid_global = shifted_labels[valid]
            local = local_lookup[valid_global]
            valid_positions = valid.nonzero(as_tuple=False).flatten()
            retained = local.ge(0)
            positions = valid_positions[retained]
            local = local[retained]
            if positions.numel() == 0:
                continue
            local_labels[positions] = local
            tensor_ids = torch.tensor(input_ids, dtype=torch.long, device=args.device)[None]
            outputs = model(input_ids=tensor_ids, use_cache=False)
            selected_logits = outputs.logits[0, positions.to(args.device), :]
            allowed_logits = selected_logits.index_select(-1, keep_gpu).float()
            probabilities = torch.softmax(allowed_logits / args.temperature, dim=-1)
            top_probs, top_local = probabilities.topk(args.top_k, dim=-1)
            other_prob = (1.0 - top_probs.sum(dim=-1)).clamp_min(0.0)
            top_mass_sum += float(top_probs.sum())
            supervised += int(positions.numel())
            cached.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.int32),
                    "positions": positions.to(torch.int32),
                    "labels_local": local.to(torch.int32),
                    "top_local": top_local.cpu().to(torch.int32),
                    "top_probs": top_probs.cpu().to(torch.float16),
                    "other_prob": other_prob.cpu().to(torch.float16),
                }
            )
            selected_hashes.append(
                hashlib.sha256(
                    (str(record["problem"]) + "\0" + str(record["completion"])).encode()
                ).hexdigest()
            )
            del outputs, selected_logits, allowed_logits, probabilities, tensor_ids
            if torch.cuda.is_available() and index % 8 == 0:
                torch.cuda.empty_cache()
            if index == 1 or index % 10 == 0 or index == len(records):
                print(
                    f"[teacher-cache] {index}/{len(records)} traces; "
                    f"{supervised:,} retained completion positions",
                    flush=True,
                )

    payload = {
        "format": "eaimath-teacher-topk-v1",
        "model": args.model,
        "traces": str(args.traces),
        "keep_ids": keep_ids,
        "keep_ids_sha256": hashlib.sha256(args.keep_ids.read_bytes()).hexdigest(),
        "max_trace_tokens": args.max_trace_tokens,
        "max_length": args.max_length,
        "top_k": args.top_k,
        "temperature": args.temperature,
        "selection_sha256": hashlib.sha256("\n".join(selected_hashes).encode()).hexdigest(),
        "records": cached,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        "format": payload["format"],
        "model": args.model,
        "traces": str(args.traces),
        "records": len(cached),
        "supervised_positions": supervised,
        "retained_vocab": len(keep_ids),
        "top_k": args.top_k,
        "temperature": args.temperature,
        "mean_topk_probability_mass": top_mass_sum / max(supervised, 1),
        "mean_other_probability_mass": 1.0 - top_mass_sum / max(supervised, 1),
        "selection_sha256": payload["selection_sha256"],
        "keep_ids_sha256": payload["keep_ids_sha256"],
        "cache_bytes": args.out.stat().st_size,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
