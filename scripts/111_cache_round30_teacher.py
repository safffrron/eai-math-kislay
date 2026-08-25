#!/usr/bin/env python3
"""Cache long-trace top-k logits and sparse hidden geometry for Round 30."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from eaimath.data import MATH_PROMPT
from eaimath.model import load_model, load_tokenizer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-trace-tokens", type=int, default=32768)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=(8, 16, 24, 32))
    parser.add_argument("--hidden-positions", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def sampled_positions(positions: torch.Tensor, count: int) -> torch.Tensor:
    if positions.numel() <= count:
        return positions
    offsets = torch.linspace(0, positions.numel() - 1, count).round().long()
    return positions.index_select(0, offsets).unique(sorted=True)


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite teacher cache: {args.out}")
    keep_ids = json.loads(args.keep_ids.read_text())
    if not isinstance(keep_ids, list) or len(keep_ids) != len(set(keep_ids)):
        raise SystemExit("invalid retained-vocabulary ids")
    records = []
    with args.traces.open() as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row.get("problem")
                and row.get("completion")
                and int(row.get("num_tokens", 0) or 0) <= args.max_trace_tokens
            ):
                records.append(row)
    if len(records) < 128:
        raise SystemExit(f"Round 30 needs at least 128 usable traces, found {len(records)}")
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.eval()
    keep_gpu = torch.tensor(keep_ids, dtype=torch.long, device=args.device)
    text_config = getattr(model.config, "text_config", model.config)
    vocab_size = int(text_config.vocab_size)
    lookup = torch.full((vocab_size,), -1, dtype=torch.int32)
    lookup[torch.tensor(keep_ids)] = torch.arange(len(keep_ids), dtype=torch.int32)
    cached = []
    hashes = []
    supervised = 0
    mass = 0.0
    hidden_samples = 0
    started = time.time()
    parts = args.out.with_suffix(args.out.suffix + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, record in enumerate(records, 1):
            record_hash = hashlib.sha256(
                (str(record["problem"]) + "\0" + str(record["completion"])).encode()
            ).hexdigest()
            part = parts / f"{index:04d}.pt"
            if part.is_file():
                row = torch.load(part, map_location="cpu", weights_only=False)
                if row.get("record_hash") != record_hash:
                    raise SystemExit(f"teacher-cache resume mismatch at {part}")
                cached.append(row["cached"])
                supervised += int(row["supervised"])
                hidden_samples += int(row["hidden_samples"])
                mass += float(row["top_mass"])
                hashes.append(record_hash)
                if index == 1 or index % 20 == 0 or index == len(records):
                    print(f"[r30 teacher resume] {index}/{len(records)} traces", flush=True)
                continue
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": MATH_PROMPT.format(problem=record["problem"])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            completion_ids = tokenizer(
                record["completion"] + tokenizer.eos_token, add_special_tokens=False
            )["input_ids"]
            input_ids = (prompt_ids + completion_ids)[: args.max_length]
            labels = ([-100] * len(prompt_ids) + completion_ids)[: args.max_length]
            if len(input_ids) < 2:
                continue
            shifted = torch.tensor(labels[1:], dtype=torch.long)
            valid_positions = shifted.ne(-100).nonzero(as_tuple=False).flatten()
            local = lookup[shifted[valid_positions]]
            retained = local.ge(0)
            positions = valid_positions[retained]
            local = local[retained]
            if not positions.numel():
                continue
            tensor_ids = torch.tensor(input_ids, dtype=torch.long, device=args.device)[None]
            outputs = model(input_ids=tensor_ids, use_cache=False, output_hidden_states=True)
            allowed = outputs.logits[0, positions.to(args.device), :].index_select(-1, keep_gpu).float()
            probabilities = torch.softmax(allowed / args.temperature, dim=-1)
            top_probs, top_local = probabilities.topk(args.top_k, dim=-1)
            other = (1.0 - top_probs.sum(-1)).clamp_min(0)
            geometry_positions = sampled_positions(positions, args.hidden_positions)
            geometry = []
            for layer in args.hidden_layers:
                if layer < 0 or layer >= len(outputs.hidden_states):
                    raise SystemExit(
                        f"hidden layer {layer} outside [0,{len(outputs.hidden_states) - 1}]"
                    )
                geometry.append(
                    outputs.hidden_states[layer][0, geometry_positions.to(args.device), :]
                    .cpu().to(torch.float16)
                )
            cached_row = {
                    "input_ids": torch.tensor(input_ids, dtype=torch.int32),
                    "positions": positions.to(torch.int32),
                    "labels_local": local.to(torch.int32),
                    "top_local": top_local.cpu().to(torch.int32),
                    "top_probs": top_probs.cpu().to(torch.float16),
                    "other_prob": other.cpu().to(torch.float16),
                    "geometry_positions": geometry_positions.to(torch.int32),
                    "teacher_hidden": geometry,
                }
            cached.append(cached_row)
            supervised += int(positions.numel())
            hidden_samples += int(geometry_positions.numel())
            mass += float(top_probs.sum())
            hashes.append(record_hash)
            temporary = part.with_suffix(".tmp")
            torch.save(
                {
                    "record_hash": record_hash,
                    "cached": cached_row,
                    "supervised": int(positions.numel()),
                    "hidden_samples": int(geometry_positions.numel()),
                    "top_mass": float(top_probs.sum()),
                },
                temporary,
            )
            temporary.replace(part)
            del outputs, allowed, probabilities, top_probs, tensor_ids
            if torch.cuda.is_available() and index % 8 == 0:
                torch.cuda.empty_cache()
            if index == 1 or index % 20 == 0 or index == len(records):
                print(
                    f"[r30 teacher] {index}/{len(records)} traces; "
                    f"{supervised:,} supervised positions",
                    flush=True,
                )
    payload = {
        "format": "eaimath-r30-teacher-v1",
        "model": args.model,
        "traces": str(args.traces),
        "keep_ids": keep_ids,
        "keep_ids_sha256": hashlib.sha256(args.keep_ids.read_bytes()).hexdigest(),
        "max_trace_tokens": args.max_trace_tokens,
        "max_length": args.max_length,
        "top_k": args.top_k,
        "temperature": args.temperature,
        "hidden_layers": list(args.hidden_layers),
        "hidden_positions_per_record": args.hidden_positions,
        "selection_sha256": hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
        "records": cached,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        "format": payload["format"],
        "model": args.model,
        "records": len(cached),
        "supervised_positions": supervised,
        "geometry_positions": hidden_samples,
        "retained_vocab": len(keep_ids),
        "top_k": args.top_k,
        "temperature": args.temperature,
        "mean_topk_probability_mass": mass / max(supervised, 1),
        "mean_other_probability_mass": 1.0 - mass / max(supervised, 1),
        "hidden_layers": list(args.hidden_layers),
        "selection_sha256": payload["selection_sha256"],
        "keep_ids_sha256": payload["keep_ids_sha256"],
        "cache_bytes": args.out.stat().st_size,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(parts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
