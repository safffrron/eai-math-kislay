#!/usr/bin/env python3
"""Score student-generated prefixes with an identity or concise teacher.

The cache is deliberately built on *student-visited* responses.  It retains a
top-k teacher distribution over the exact deployed 30k vocabulary plus an
explicit other-mass bin.  Optional hidden horizons support a response-aligned
trajectory loss without storing full teacher activations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from eaimath.data import MATH_PROMPT, load_examples_file
from eaimath.model import load_model, load_tokenizer


PROMPTS = {
    "identity": "{base}",
    "concise": (
        "Solve concisely and avoid unnecessary steps. Preserve every step needed "
        "for a correct, rigorous answer.\n\n{base}"
    ),
    "adaptive": (
        "Use only as much reasoning as this problem actually needs. Be very concise "
        "on easy steps, but do not omit difficult or correctness-critical reasoning.\n\n{base}"
    ),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROMPTS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-response-tokens", type=int, default=3072)
    parser.add_argument("--max-positions", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--hidden-layers", type=int, nargs="*", default=())
    parser.add_argument("--hidden-positions", type=int, default=32)
    parser.add_argument(
        "--reliability-metadata", action="store_true",
        help="store exact teacher label probability and entropy for reliability weighting",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def evenly_spaced(length: int, count: int) -> torch.Tensor:
    if length <= count:
        return torch.arange(length, dtype=torch.long)
    return torch.linspace(0, length - 1, count).round().long().unique()


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite on-policy cache: {args.out}")
    keep_ids = json.loads(args.keep_ids.read_text())
    if not isinstance(keep_ids, list) or len(keep_ids) != len(set(keep_ids)):
        raise SystemExit("invalid retained vocabulary")
    examples = {row.example_id: row for row in load_examples_file(args.examples)}
    generations = {}
    with args.generations.open() as handle:
        for line in handle:
            row = json.loads(line)
            generations[str(row["example_id"])] = row
    missing = sorted(set(examples) - set(generations))
    if missing:
        raise SystemExit(f"generation file is missing {len(missing)} examples")

    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.eval()
    keep_gpu = torch.tensor(keep_ids, dtype=torch.long, device=args.device)
    text_config = getattr(model.config, "text_config", model.config)
    vocab_size = int(text_config.vocab_size)
    lookup = torch.full((vocab_size,), -1, dtype=torch.int32)
    lookup[torch.tensor(keep_ids, dtype=torch.long)] = torch.arange(
        len(keep_ids), dtype=torch.int32
    )
    hidden_layers = sorted(set(args.hidden_layers))
    layer_count = int(getattr(text_config, "num_hidden_layers"))
    if any(layer < 1 or layer > layer_count for layer in hidden_layers):
        raise SystemExit(f"hidden layers must lie in [1, {layer_count}]")

    records = []
    supervised = 0
    mass_sum = 0.0
    response_tokens = 0
    finished = 0
    selected_hashes = []
    started = time.time()
    with torch.inference_mode():
        for index, example_id in enumerate(examples, 1):
            example = examples[example_id]
            generation = generations[example_id]
            response = str(generation.get("response") or "")
            if not response.strip():
                continue
            base = MATH_PROMPT.format(problem=example.problem.strip())
            student_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": base}], tokenize=False,
                add_generation_prompt=True,
            )
            teacher_content = PROMPTS[args.profile].format(base=base)
            teacher_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": teacher_content}], tokenize=False,
                add_generation_prompt=True,
            )
            student_prompt = tokenizer(student_text, add_special_tokens=False)["input_ids"]
            teacher_prompt = tokenizer(teacher_text, add_special_tokens=False)["input_ids"]
            completion = tokenizer(response, add_special_tokens=False)["input_ids"]
            completion = completion[: args.max_response_tokens]
            room = min(args.max_length - len(student_prompt), args.max_length - len(teacher_prompt))
            completion = completion[: max(room, 0)]
            if len(completion) < 2:
                continue
            student_ids = student_prompt + completion
            teacher_ids = teacher_prompt + completion
            # Logit at prompt_len-1 predicts the first response token.
            all_offsets = torch.arange(len(completion), dtype=torch.long)
            retained_local = lookup[torch.tensor(completion, dtype=torch.long)]
            valid = retained_local.ge(0)
            all_offsets = all_offsets[valid]
            retained_local = retained_local[valid]
            chosen = evenly_spaced(len(all_offsets), args.max_positions)
            offsets = all_offsets[chosen]
            labels_local = retained_local[chosen]
            teacher_positions = offsets + len(teacher_prompt) - 1
            student_positions = offsets + len(student_prompt) - 1
            tensor_ids = torch.tensor(teacher_ids, dtype=torch.long, device=args.device)[None]
            outputs = model(
                input_ids=tensor_ids,
                use_cache=False,
                output_hidden_states=bool(hidden_layers),
            )
            logits = outputs.logits[0, teacher_positions.to(args.device), :]
            probabilities = torch.softmax(
                logits.index_select(-1, keep_gpu).float() / args.temperature, dim=-1
            )
            top_probs, top_local = probabilities.topk(args.top_k, dim=-1)
            other_prob = (1.0 - top_probs.sum(-1)).clamp_min(0)
            teacher_label_logprob = teacher_entropy = None
            if args.reliability_metadata:
                teacher_label_logprob = probabilities.gather(
                    -1, labels_local.to(args.device)[:, None]
                ).squeeze(-1).clamp_min(1e-12).log()
                teacher_entropy = -(
                    probabilities * probabilities.clamp_min(1e-12).log()
                ).sum(-1)
            trajectory_offsets = evenly_spaced(len(all_offsets), args.hidden_positions)
            trajectory_offsets = all_offsets[trajectory_offsets]
            record = {
                "example_id": example_id,
                "input_ids": torch.tensor(student_ids, dtype=torch.int32),
                "positions": student_positions.to(torch.int32),
                "labels_local": labels_local.to(torch.int32),
                "top_local": top_local.cpu().to(torch.int32),
                "top_probs": top_probs.cpu().to(torch.float16),
                "other_prob": other_prob.cpu().to(torch.float16),
                "trajectory_positions": (trajectory_offsets + len(student_prompt) - 1).to(torch.int32),
                "hidden_layers": hidden_layers,
                "teacher_hidden": [
                    outputs.hidden_states[layer][0, trajectory_offsets.to(args.device) + len(teacher_prompt) - 1]
                    .cpu().to(torch.float16)
                    for layer in hidden_layers
                ],
                "response_tokens": len(completion),
                "finished": bool(generation.get("finished")),
            }
            if args.reliability_metadata:
                assert teacher_label_logprob is not None and teacher_entropy is not None
                record.update({
                    "teacher_label_logprob": teacher_label_logprob.cpu().to(torch.float16),
                    "teacher_entropy": teacher_entropy.cpu().to(torch.float16),
                    "teacher_mean_label_logprob": float(teacher_label_logprob.mean()),
                    "rollout_correct": bool(generation.get("correct")),
                    "rollout_truncated": bool(generation.get("truncated")),
                })
            records.append(record)
            supervised += len(offsets)
            response_tokens += len(completion)
            finished += int(record["finished"])
            mass_sum += float(top_probs.sum())
            selected_hashes.append(hashlib.sha256((example_id + "\0" + response).encode()).hexdigest())
            del outputs, logits, probabilities, top_probs, top_local, tensor_ids
            if args.reliability_metadata:
                del teacher_label_logprob, teacher_entropy
            if index % 8 == 0:
                torch.cuda.empty_cache()
            if index == 1 or index % 16 == 0 or index == len(examples):
                print(f"[on-policy-cache] {index}/{len(examples)}; positions={supervised:,}", flush=True)

    payload = {
        "format": "eaimath-onpolicy-teacher-v1",
        "model": args.model,
        "profile": args.profile,
        "examples": str(args.examples),
        "generations": str(args.generations),
        "keep_ids": keep_ids,
        "keep_ids_sha256": hashlib.sha256(args.keep_ids.read_bytes()).hexdigest(),
        "top_k": args.top_k,
        "temperature": args.temperature,
        "hidden_layers": hidden_layers,
        "reliability_metadata": bool(args.reliability_metadata),
        "selection_sha256": hashlib.sha256("\n".join(selected_hashes).encode()).hexdigest(),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = {
        "format": payload["format"], "model": args.model, "profile": args.profile,
        "records": len(records), "supervised_positions": supervised,
        "response_tokens": response_tokens,
        "finished_rate": finished / max(len(records), 1),
        "mean_topk_probability_mass": mass_sum / max(supervised, 1),
        "top_k": args.top_k, "temperature": args.temperature,
        "hidden_layers": hidden_layers, "selection_sha256": payload["selection_sha256"],
        "reliability_metadata": bool(args.reliability_metadata),
        "cache_bytes": args.out.stat().st_size,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
