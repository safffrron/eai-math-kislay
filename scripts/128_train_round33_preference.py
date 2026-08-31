#!/usr/bin/env python3
"""Train a charged rank-8 adapter from verified trajectory preferences.

This is deliberately reference-free: length-normalized SimPO aligns with the
generation score and avoids a second 4B reference model. Optional chosen NLL
anchors correct paths, while token unlikelihood targets repeated continuations.
"""

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from eaimath.data import MATH_PROMPT
from eaimath.model import load_model, load_tokenizer
from eaimath.peft_compat import prepare_dense_lora_dispatch


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--adapter-out", type=Path, required=True)
    parser.add_argument("--objective", choices=("sft", "simpo", "simpo_anchor", "simpo_unlikelihood", "simpo_routed"), required=True)
    parser.add_argument("--score-profile", choices=("full", "boundary"), default="full")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--boundary-head", type=int, default=256)
    parser.add_argument("--boundary-tail", type=int, default=768)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--anchor-weight", type=float, default=0.2)
    parser.add_argument("--unlikelihood-weight", type=float, default=0.1)
    parser.add_argument("--global-anchor-weight", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--validation-examples", type=int, default=48)
    parser.add_argument(
        "--allow-historical-small-population", action="store_true",
        help="Explicitly reproduce the invalid small-data R33 split; never use for new research.",
    )
    parser.add_argument("--validation-every", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3301)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def split_example_ids(rows: list[dict], count: int, seed: int) -> set[str]:
    ids = sorted({str(row["example_id"]) for row in rows})
    random.Random(seed).shuffle(ids)
    return set(ids[: min(count, len(ids) - 1)])


def audit_population(rows: list[dict], held_ids: set[str], *, allow_historical: bool = False) -> dict:
    ids = {str(row["example_id"]) for row in rows}
    held = ids & held_ids
    train = ids - held
    report = {
        "unique_examples": len(ids), "training_examples": len(train),
        "validation_examples": len(held), "validation_fraction": len(held) / max(1, len(ids)),
        "historical_small_population_override": allow_historical,
    }
    if not allow_historical and (len(train) < 32 or not held or report["validation_fraction"] > .20):
        raise ValueError(
            f"unsafe training population: {len(train)} train / {len(held)} validation examples. "
            "Require >=32 unique training examples and 0<validation<=20%. Collect more data "
            "and choose a shared split. --allow-historical-small-population is only for "
            "explicit reproduction of the flawed R33 experiment."
        )
    return report


def repeated_positions(tokens: list[int], width: int = 6) -> set[int]:
    seen = set(); repeated = set()
    for end in range(width - 1, len(tokens)):
        gram = tuple(tokens[end - width + 1:end + 1])
        if gram in seen:
            repeated.add(end)
        seen.add(gram)
    return repeated


def score_offsets(count: int, profile: str, head: int, tail: int) -> list[int]:
    if count <= 0:
        return []
    if profile == "full" or count <= head + tail:
        return list(range(count))
    return list(range(head)) + list(range(count - tail, count))


def simpo_loss(chosen: torch.Tensor, rejected: torch.Tensor, beta: float, margin: float) -> torch.Tensor:
    return -F.logsigmoid(beta * (chosen - rejected) - margin)


def encode(tokenizer, problem: str, response: str, max_length: int) -> tuple[list[int], int]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": MATH_PROMPT.format(problem=problem)}],
        tokenize=False, add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    available = max_length - len(prompt_ids)
    if available < 64:
        raise RuntimeError("prompt leaves fewer than 64 response tokens")
    response_ids = response_ids[:available]
    return prompt_ids + response_ids, len(prompt_ids)


def response_score(model, ids: list[int], prompt_len: int, keep: torch.Tensor,
                   global_to_local: torch.Tensor, args, *, negative_loop: bool = False):
    tensor = torch.tensor(ids, dtype=torch.long, device=args.device)
    response_labels = tensor[prompt_len:]
    start = prompt_len - 1
    local = global_to_local.index_select(0, response_labels)
    valid = local >= 0
    relative = score_offsets(len(response_labels), args.score_profile, args.boundary_head, args.boundary_tail)
    selected = torch.zeros(len(response_labels), dtype=torch.bool, device=args.device)
    selected[relative] = True
    selected &= valid
    if not bool(selected.any()):
        raise RuntimeError("no retained-vocabulary response labels")
    positions = torch.arange(start, start + len(response_labels), device=args.device)[selected]
    # Transformers 5 Qwen3.5 accepts an explicit position tensor here.  It
    # prevents materializing an 8k x 248k logit tensor and is the difference
    # between a bounded 30k-vocabulary objective and an avoidable OOM.  Keep a
    # checked fallback for older compatible Transformers builds.
    try:
        outputs = model(
            input_ids=tensor[None, :-1], use_cache=False, logits_to_keep=positions
        )
        if outputs.logits.shape[1] != len(positions):
            raise RuntimeError("model ignored tensor-valued logits_to_keep")
        logits = outputs.logits[0].index_select(-1, keep).float()
        compact_logits = True
    except TypeError:
        outputs = model(input_ids=tensor[None, :-1], use_cache=False)
        logits = outputs.logits[0].index_select(0, positions).index_select(-1, keep).float()
        compact_logits = False
    labels = local[selected]
    logp = F.log_softmax(logits, dim=-1).gather(-1, labels[:, None]).squeeze(-1)
    average = logp.mean()
    unlikelihood = average.new_zeros(())
    if negative_loop:
        repeats = repeated_positions(response_labels.tolist())
        repeated_mask = torch.tensor(
            [index in repeats for index in range(len(response_labels))],
            dtype=torch.bool, device=args.device,
        ) & selected
        if bool(repeated_mask.any()):
            # The compact logit matrix is already aligned to selected labels.
            selected_repeats = repeated_mask[selected]
            if compact_logits:
                loop_logits = logits[selected_repeats]
            else:
                loop_positions = torch.arange(
                    start, start + len(response_labels), device=args.device
                )[repeated_mask]
                loop_logits = outputs.logits[0].index_select(0, loop_positions).index_select(-1, keep).float()
            loop_labels = local[selected][selected_repeats]
            loop_prob = F.softmax(loop_logits, dim=-1).gather(-1, loop_labels[:, None]).squeeze(-1)
            unlikelihood = -torch.log1p(-loop_prob.clamp(max=1 - 1e-6)).mean()
    return average, unlikelihood, int(selected.sum()), len(response_labels)


def loss_for(model, row: dict, keep, global_to_local, tokenizer, args):
    chosen_ids, chosen_prompt = encode(tokenizer, row["problem"], row["chosen"], args.max_length)
    chosen, _, chosen_scored, chosen_total = response_score(
        model, chosen_ids, chosen_prompt, keep, global_to_local, args
    )
    if row.get("kind") == "anchor" or args.objective == "sft":
        total = -chosen * float(row.get("loss_weight", 1.0))
        return total, {"preference": 0.0, "chosen_nll": float(-chosen.detach()), "unlikelihood": 0.0,
                       "chosen_scored": chosen_scored, "rejected_scored": 0,
                       "chosen_total": chosen_total, "rejected_total": 0}
    rejected_ids, rejected_prompt = encode(tokenizer, row["problem"], row["rejected"], args.max_length)
    rejected, ul, rejected_scored, rejected_total = response_score(
        model, rejected_ids, rejected_prompt, keep, global_to_local, args,
        negative_loop=row.get("failure_category") == "truncated_loop",
    )
    preference = simpo_loss(chosen, rejected, args.beta, args.margin)
    route = float(row.get("route_weight", 1.0)) if args.objective == "simpo_routed" else 1.0
    total = route * preference
    if args.objective in {"simpo_anchor", "simpo_routed"}:
        total = total + args.anchor_weight * (-chosen)
    if args.objective in {"simpo_unlikelihood", "simpo_routed"}:
        total = total + args.unlikelihood_weight * ul
    return total, {"preference": float(preference.detach()), "chosen_nll": float(-chosen.detach()),
                   "unlikelihood": float(ul.detach()), "chosen_scored": chosen_scored,
                   "rejected_scored": rejected_scored, "chosen_total": chosen_total,
                   "rejected_total": rejected_total}


@torch.no_grad()
def validate(model, rows, keep, mapping, tokenizer, args):
    model.eval(); totals = []
    for row in rows:
        value, _ = loss_for(model, row, keep, mapping, tokenizer, args)
        totals.append(float(value))
    model.train()
    return sum(totals) / max(len(totals), 1)


def main() -> None:
    args = arguments()
    from peft import LoraConfig, get_peft_model
    if args.adapter_out.exists() and any(args.adapter_out.iterdir()):
        raise SystemExit(f"refusing to overwrite adapter: {args.adapter_out}")
    if args.max_length < 1024 or args.grad_accum < 1 or args.epochs < 1:
        raise SystemExit("invalid training dimensions")
    pairs = load_jsonl(args.pairs); anchors = load_jsonl(args.anchors)
    base_rows = anchors if args.objective == "sft" else pairs
    held_ids = split_example_ids(base_rows, args.validation_examples, args.seed + 99)
    try:
        population_audit = audit_population(
            base_rows, held_ids, allow_historical=args.allow_historical_small_population,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("training population audit: " + json.dumps(population_audit), flush=True)
    train = [dict(row) for row in base_rows if row["example_id"] not in held_ids]
    held = [dict(row) for row in base_rows if row["example_id"] in held_ids]
    if args.objective != "sft" and args.global_anchor_weight > 0:
        train.extend({**row, "kind": "anchor", "loss_weight": args.global_anchor_weight}
                     for row in anchors if row["example_id"] not in held_ids)
    if not train or not held:
        raise SystemExit("empty train or validation preference split")
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    tokenizer = load_tokenizer(args.model)
    keep_ids = json.loads(args.keep_ids.read_text())
    keep = torch.tensor(keep_ids, dtype=torch.long, device=args.device)
    mapping = torch.full((len(tokenizer),), -1, dtype=torch.long, device=args.device)
    mapping[keep] = torch.arange(len(keep), device=args.device)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    prepare_dense_lora_dispatch(model)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
        exclude_modules=r".*(visual|mtp).*",
    ))
    named = {name: value for name, value in model.named_parameters() if value.requires_grad}
    params = list(named.values())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(train) * args.epochs / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    rng = random.Random(args.seed); optimizer.zero_grad(set_to_none=True)
    best = float("inf"); best_step = 0; best_state = None; step = 0; accumulated = 0; metrics = []
    started = time.time(); model.train()
    for epoch in range(args.epochs):
        order = list(train); rng.shuffle(order)
        for index, row in enumerate(order):
            loss, detail = loss_for(model, row, keep, mapping, tokenizer, args)
            if not torch.isfinite(loss): raise SystemExit("non-finite Round-33 loss")
            (loss / args.grad_accum).backward(); accumulated += 1
            last = epoch == args.epochs - 1 and index == len(order) - 1
            if accumulated == args.grad_accum or last:
                if accumulated < args.grad_accum:
                    for value in params:
                        if value.grad is not None: value.grad.mul_(args.grad_accum / accumulated)
                grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1; accumulated = 0
                metric = {"step": step, "epoch": epoch + 1, "train_loss": float(loss.detach()),
                          "gradient_norm": grad, **detail}
                if step % args.validation_every == 0 or step == total_steps:
                    metric["validation"] = validate(model, held, keep, mapping, tokenizer, args)
                    if metric["validation"] < best:
                        best = metric["validation"]; best_step = step
                        best_state = {name: value.detach().cpu().clone() for name, value in named.items()}
                    print(f"[r33 {args.objective}] step {step}/{total_steps}; val={metric['validation']:.6f}", flush=True)
                else:
                    print(f"[r33 {args.objective}] step {step}/{total_steps}; train={metric['train_loss']:.6f}", flush=True)
                metrics.append(metric)
    if best_state is None: raise SystemExit("no preference checkpoint selected")
    with torch.no_grad():
        for name, value in named.items(): value.copy_(best_state[name].to(value.device, value.dtype))
    args.adapter_out.mkdir(parents=True, exist_ok=True)
    for value in params: value.data = value.data.to(torch.bfloat16)
    model.save_pretrained(args.adapter_out, safe_serialization=True)
    report = {
        "format": "eaimath-round33-outcome-preference-adapter-v1", "model": args.model,
        "objective": args.objective, "score_profile": args.score_profile,
        "pairs": str(args.pairs), "anchors": str(args.anchors),
        "training_records": len(train), "validation_records": len(held),
        "population_audit": population_audit,
        "max_length": args.max_length, "beta": args.beta, "margin": args.margin,
        "anchor_weight": args.anchor_weight, "unlikelihood_weight": args.unlikelihood_weight,
        "global_anchor_weight": args.global_anchor_weight, "learning_rate": args.lr,
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "optimizer_steps": step, "selected_step": best_step, "selected_validation": best,
        "trainable_parameters": sum(value.numel() for value in params),
        "adapter_tensor_bytes": sum(value.numel() * 2 for value in params),
        "seed": args.seed, "elapsed_seconds": round(time.time() - started, 1), "metrics": metrics,
    }
    path = args.adapter_out / "training_report.json"; path.write_text(json.dumps(report, indent=2) + "\n")
    report["adapter_disk_bytes"] = sum(p.stat().st_size for p in args.adapter_out.rglob("*") if p.is_file())
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, indent=2))


if __name__ == "__main__":
    main()
