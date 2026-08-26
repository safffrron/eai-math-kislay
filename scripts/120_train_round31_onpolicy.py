#!/usr/bin/env python3
"""Train a size-charged LoRA residual on student-visited reasoning prefixes."""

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

from eaimath.model import load_model
from eaimath.peft_compat import prepare_dense_lora_dispatch


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--adapter-out", type=Path, required=True)
    parser.add_argument("--objective", choices=("reverse_kl", "jsd", "reverse_kl_trajectory"), required=True)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--trajectory-alpha", type=float, default=0.05)
    parser.add_argument("--validation-records", type=int, default=32)
    parser.add_argument("--validation-every", type=int, default=4)
    parser.add_argument("--validation-seed", type=int, default=3199)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument(
        "--weighting", choices=("uniform", "iw_prefix", "late_position", "fire_entropy"),
        default="uniform",
    )
    parser.add_argument("--weight-gamma", type=float, default=0.5)
    parser.add_argument("--filter-fraction", type=float, default=0.0)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--record-seed", type=int, default=3201)
    parser.add_argument("--report-format", default="eaimath-round31-onpolicy-adapter-v1")
    parser.add_argument("--run-label", default="r31")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def split_records(records: list[dict], count: int, seed: int) -> tuple[list[dict], list[dict]]:
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    held = set(indices[:count])
    return ([row for i, row in enumerate(records) if i not in held],
            [row for i, row in enumerate(records) if i in held])


def grouped_loss_vectors(logits, labels, top_local, top_probs, other_prob, temperature):
    hard = F.cross_entropy(logits, labels.long(), reduction="none")
    student_log = F.log_softmax(logits / temperature, dim=-1)
    student_top_log = student_log.gather(-1, top_local.long())
    student_top = student_top_log.exp()
    student_other = (1.0 - student_top.sum(-1)).clamp_min(1e-8)
    teacher_top = top_probs.float().clamp_min(1e-8)
    teacher_other = other_prob.float().clamp_min(1e-8)
    total = teacher_top.sum(-1) + teacher_other
    teacher_top = teacher_top / total[:, None]
    teacher_other = teacher_other / total
    reverse = (student_top * (student_top_log - teacher_top.log())).sum(-1)
    reverse = reverse + student_other * (student_other.log() - teacher_other.log())
    mixture_top = 0.5 * (teacher_top + student_top)
    mixture_other = 0.5 * (teacher_other + student_other)
    teacher_js = (teacher_top * (teacher_top.log() - mixture_top.clamp_min(1e-8).log())).sum(-1)
    teacher_js += teacher_other * (teacher_other.log() - mixture_other.clamp_min(1e-8).log())
    student_js = (student_top * (student_top_log - mixture_top.clamp_min(1e-8).log())).sum(-1)
    student_js += student_other * (student_other.log() - mixture_other.clamp_min(1e-8).log())
    jsd = 0.5 * (teacher_js + student_js)
    return hard, reverse, jsd, student_log, float(student_top.detach().sum(-1).mean())


def grouped_losses(logits, labels, top_local, top_probs, other_prob, temperature):
    hard, reverse, jsd, _, mass = grouped_loss_vectors(
        logits, labels, top_local, top_probs, other_prob, temperature
    )
    return hard.mean(), reverse.mean(), jsd.mean(), mass


def normalize_01(values: torch.Tensor) -> torch.Tensor:
    low = values.min()
    span = (values.max() - low).clamp_min(1e-8)
    return (values - low) / span


def reliability_weights(
    mode: str, record: dict, student_log: torch.Tensor, labels: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    count = student_log.shape[0]
    if mode == "uniform":
        return student_log.new_ones(count)
    if not 0 <= gamma <= 4:
        raise RuntimeError("weight gamma must lie in [0, 4]")
    if mode == "late_position":
        progress = torch.linspace(0, 1, count, device=student_log.device)
        return 1.0 + gamma * progress
    if mode == "iw_prefix":
        if "teacher_label_logprob" not in record:
            raise RuntimeError("IW weighting requires reliability metadata")
        teacher_label = record["teacher_label_logprob"].to(
            device=student_log.device, dtype=torch.float32
        )
        student_label = student_log.gather(-1, labels.long()[:, None]).squeeze(-1)
        discrepancy = (teacher_label - student_label).abs().detach()
        exclusive = discrepancy.cumsum(0) - discrepancy
        normalized = 1.0 - exclusive / discrepancy.sum().clamp_min(1e-8)
        return 1.0 + gamma * normalized
    if mode == "fire_entropy":
        if "teacher_entropy" not in record:
            raise RuntimeError("FiRe weighting requires reliability metadata")
        teacher_entropy = record["teacher_entropy"].to(
            device=student_log.device, dtype=torch.float32
        )
        student_prob = student_log.exp()
        student_entropy = -(student_prob * student_log).sum(-1).detach()
        teacher_confidence = 1.0 - normalize_01(teacher_entropy)
        student_confusion = normalize_01(student_entropy)
        weights = (1.0 + gamma * teacher_confidence) * (
            1.0 + gamma * student_confusion
        )
        return weights / weights.mean().clamp_min(1e-8)
    raise RuntimeError(f"unsupported reliability weighting: {mode}")


def trajectory_loss(outputs, record: dict, device: str) -> torch.Tensor:
    layers = record.get("hidden_layers") or []
    targets = record.get("teacher_hidden") or []
    if not layers or len(layers) != len(targets):
        raise RuntimeError("trajectory objective requires cached hidden horizons")
    positions = record["trajectory_positions"].long().to(device)
    values = []
    for layer, target in zip(layers, targets):
        student = outputs.hidden_states[int(layer)][0, positions, :].float()
        teacher = target.to(device=device, dtype=torch.float32)
        values.append((1.0 - F.cosine_similarity(student, teacher, dim=-1)).mean())
    return torch.stack(values).mean()


def loss_for(model, record, keep, cache, args, training: bool):
    positions = record["positions"].long().to(args.device)
    outputs = model(
        input_ids=record["input_ids"].long().to(args.device)[None],
        use_cache=False,
        output_hidden_states=args.objective == "reverse_kl_trajectory",
    )
    logits = outputs.logits[0, positions, :].index_select(-1, keep).float()
    labels = record["labels_local"].to(args.device)
    hard_v, reverse_v, jsd_v, student_log, mass = grouped_loss_vectors(
        logits, record["labels_local"].to(args.device),
        record["top_local"].to(args.device), record["top_probs"].to(args.device),
        record["other_prob"].to(args.device), float(cache["temperature"]),
    )
    weights = reliability_weights(
        args.weighting, record, student_log, labels, args.weight_gamma
    )
    hard = hard_v.mean()
    reverse = (reverse_v * weights).mean()
    reverse_unweighted = reverse_v.mean()
    jsd = jsd_v.mean()
    trajectory = (
        trajectory_loss(outputs, record, args.device)
        if args.objective == "reverse_kl_trajectory" else logits.new_zeros(())
    )
    if args.objective == "jsd":
        total = jsd
    else:
        total = reverse + args.trajectory_alpha * trajectory
    return total, {"hard": float(hard.detach()), "reverse_kl": float(reverse_unweighted.detach()),
                   "weighted_reverse_kl": float(reverse.detach()),
                   "jsd": float(jsd.detach()), "trajectory": float(trajectory.detach()),
                   "student_top_mass": mass, "weight_mean": float(weights.mean()),
                   "weight_first": float(weights[0]), "weight_last": float(weights[-1])}


@torch.no_grad()
def validate(model, records, keep, cache, args) -> dict[str, float]:
    model.eval()
    sums = {key: 0.0 for key in (
        "total", "hard", "reverse_kl", "weighted_reverse_kl", "jsd", "trajectory",
        "student_top_mass", "weight_mean", "weight_first", "weight_last",
    )}
    for record in records:
        total, values = loss_for(model, record, keep, cache, args, False)
        sums["total"] += float(total)
        for key, value in values.items():
            sums[key] += value
    model.train()
    return {key: value / max(len(records), 1) for key, value in sums.items()}


def main() -> None:
    args = arguments()
    from peft import LoraConfig, PeftModel, get_peft_model

    if args.adapter_out.exists() and any(args.adapter_out.iterdir()):
        raise SystemExit(f"refusing to overwrite adapter: {args.adapter_out}")
    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-onpolicy-teacher-v1":
        raise SystemExit("unsupported teacher cache")
    records = cache.get("records") or []
    if len(records) <= args.validation_records:
        raise SystemExit("teacher cache is too small for requested validation split")
    if args.objective == "reverse_kl_trajectory" and not cache.get("hidden_layers"):
        raise SystemExit("trajectory objective requires a cache with hidden layers")
    source_records = len(records)
    if args.max_records:
        if args.max_records <= args.validation_records:
            raise SystemExit("max records must exceed validation records")
        order = list(range(len(records)))
        random.Random(args.record_seed).shuffle(order)
        records = [records[index] for index in order[:args.max_records]]
    if not 0 <= args.filter_fraction < 0.8:
        raise SystemExit("filter fraction must lie in [0, 0.8)")
    if args.filter_fraction:
        if any("teacher_mean_label_logprob" not in row for row in records):
            raise SystemExit("trajectory filtering requires reliability metadata")
        keep_count = max(args.validation_records + 1, math.ceil(len(records) * (1 - args.filter_fraction)))
        records = sorted(
            records, key=lambda row: float(row["teacher_mean_label_logprob"]), reverse=True
        )[:keep_count]
    if args.weighting != "uniform" and args.objective != "reverse_kl":
        raise SystemExit("reliability weighting is currently defined only for reverse KL")
    train, heldout = split_records(records, args.validation_records, args.validation_seed)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    prepare_dense_lora_dispatch(model)
    if args.init_adapter:
        peft_model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        peft_model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM",
            target_modules=["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj",
                            "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
            exclude_modules=r".*(visual|mtp).*",
        ))
    named = {name: value for name, value in peft_model.named_parameters() if value.requires_grad}
    parameters = list(named.values())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(train) * args.epochs / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    keep = torch.tensor(cache["keep_ids"], dtype=torch.long, device=args.device)
    generator = random.Random(args.seed)
    metrics = []
    best = float("inf"); best_step = 0; best_state = None
    started = time.time(); optimizer.zero_grad(set_to_none=True); step = 0; accumulated = 0
    peft_model.train()
    for epoch in range(args.epochs):
        order = list(train); generator.shuffle(order)
        for index, record in enumerate(order):
            total, values = loss_for(peft_model, record, keep, cache, args, True)
            if not torch.isfinite(total): raise SystemExit("non-finite on-policy objective")
            (total / args.grad_accum).backward(); accumulated += 1
            is_last = epoch == args.epochs - 1 and index == len(order) - 1
            if accumulated == args.grad_accum or is_last:
                if accumulated < args.grad_accum:
                    for value in parameters:
                        if value.grad is not None: value.grad.mul_(args.grad_accum / accumulated)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1; accumulated = 0
                row = {"step": step, "epoch": epoch + 1, "lr": scheduler.get_last_lr()[0],
                       "gradient_norm": grad_norm, "train_total": float(total.detach()), **values}
                if step % args.validation_every == 0 or step == total_steps:
                    row["validation"] = validate(peft_model, heldout, keep, cache, args)
                    if row["validation"]["total"] < best:
                        best = row["validation"]["total"]; best_step = step
                        best_state = {name: value.detach().cpu().clone() for name, value in named.items()}
                    print(f"[{args.run_label} train] step {step}/{total_steps}; val={row['validation']['total']:.6f}", flush=True)
                else:
                    print(f"[{args.run_label} train] step {step}/{total_steps}; train={row['train_total']:.6f}", flush=True)
                metrics.append(row)
    if best_state is None: raise SystemExit("no held-out checkpoint was selected")
    with torch.no_grad():
        for name, value in named.items(): value.copy_(best_state[name].to(value.device, value.dtype))
    args.adapter_out.mkdir(parents=True, exist_ok=True)
    for value in parameters: value.data = value.data.to(torch.bfloat16)
    peft_model.save_pretrained(args.adapter_out, safe_serialization=True)
    report = {
        "format": args.report_format, "model": args.model,
        "teacher_cache": str(args.teacher_cache), "teacher_profile": cache["profile"],
        "objective": args.objective, "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "source_records": source_records, "records": len(records),
        "training_records": len(train), "validation_records": len(heldout),
        "validation_seed": args.validation_seed,
        "epochs": args.epochs, "optimizer_steps": step, "selected_step": best_step,
        "selected_validation_total": best, "learning_rate": args.lr,
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "trajectory_alpha": args.trajectory_alpha if args.objective == "reverse_kl_trajectory" else None,
        "weighting": args.weighting, "weight_gamma": args.weight_gamma,
        "filter_fraction": args.filter_fraction, "max_records": args.max_records,
        "record_seed": args.record_seed,
        "trainable_parameters": sum(value.numel() for value in parameters),
        "adapter_tensor_bytes": sum(value.numel() * 2 for value in parameters),
        "seed": args.seed, "elapsed_seconds": round(time.time() - started, 1), "metrics": metrics,
    }
    report_path = args.adapter_out / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["adapter_disk_bytes"] = sum(path.stat().st_size for path in args.adapter_out.rglob("*") if path.is_file())
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "metrics"}, indent=2))


if __name__ == "__main__":
    main()
