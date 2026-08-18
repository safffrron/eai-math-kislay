#!/usr/bin/env python3
"""Train a physically charged LoRA residual directly on a quantized BF16 restore.

Round 18 compares hard CE, top-k teacher KL, a hard/soft mixture, and grouped
Jensen-Shannon distillation while holding source weights, traces, vocabulary,
rank, optimizer, and byte accounting fixed.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from eaimath.model import load_model  # noqa: E402
from eaimath.peft_compat import prepare_dense_lora_dispatch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--adapter-out", type=Path, required=True)
    parser.add_argument("--objective", choices=("hard", "kl", "mixed", "jsd"), required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--mix-alpha", type=float, default=0.5)
    parser.add_argument(
        "--position-profile",
        choices=("uniform", "tail", "tail_boost"),
        default="uniform",
        help="Use every position, only the tail, or every position with extra tail weight.",
    )
    parser.add_argument("--tail-positions", type=int, default=128)
    parser.add_argument("--tail-weight", type=float, default=2.0)
    parser.add_argument(
        "--target-profile",
        choices=("all", "mlp", "attention"),
        default="all",
        help="Allocate LoRA capacity to all large text linears, MLP only, or attention/GDN only.",
    )
    parser.add_argument(
        "--save-best",
        action="store_true",
        help="Store the adapter state with the lowest observed training objective, not the final step.",
    )
    parser.add_argument(
        "--validation-records",
        type=int,
        default=0,
        help="Deterministically hold out this many teacher traces for checkpoint selection.",
    )
    parser.add_argument("--validation-every", type=int, default=3)
    parser.add_argument("--validation-seed", type=int, default=2001)
    parser.add_argument("--seed", type=int, default=1801)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


class CachedDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


def collate_one(batch: list[dict]) -> dict:
    if len(batch) != 1:
        raise ValueError("distillation currently requires batch size one")
    return batch[0]


def position_slice(length: int, profile: str, tail_positions: int) -> slice:
    if profile in {"uniform", "tail_boost"}:
        return slice(None)
    if profile == "tail":
        return slice(max(0, length - tail_positions), None)
    raise ValueError(f"unknown position profile: {profile}")


def position_weights(
    length: int,
    profile: str,
    tail_positions: int,
    tail_weight: float,
) -> torch.Tensor | None:
    if profile != "tail_boost":
        return None
    weights = torch.ones(length, dtype=torch.float32)
    weights[max(0, length - tail_positions) :] = tail_weight
    return weights


def split_records(
    records: list[dict], validation_records: int, seed: int
) -> tuple[list[dict], list[dict]]:
    if validation_records == 0:
        return list(records), []
    if validation_records < 0 or validation_records >= len(records):
        raise ValueError("validation records must be in [0, number of records)")
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    held_out = set(indices[:validation_records])
    return (
        [record for index, record in enumerate(records) if index not in held_out],
        [record for index, record in enumerate(records) if index in held_out],
    )


def weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return values.mean()
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def grouped_losses(
    logits: torch.Tensor,
    labels_local: torch.Tensor,
    top_local: torch.Tensor,
    top_probs: torch.Tensor,
    other_prob: torch.Tensor,
    temperature: float,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    hard = weighted_mean(
        F.cross_entropy(logits, labels_local.long(), reduction="none"), weights
    )
    student_log = F.log_softmax(logits / temperature, dim=-1)
    student_top_log = student_log.gather(-1, top_local.long())
    student_top = student_top_log.exp()
    student_other = (1.0 - student_top.sum(dim=-1)).clamp_min(1e-8)

    teacher_top = top_probs.float().clamp_min(0.0)
    teacher_other = other_prob.float().clamp_min(0.0)
    teacher_total = teacher_top.sum(dim=-1) + teacher_other
    teacher_top = teacher_top / teacher_total[:, None].clamp_min(1e-8)
    teacher_other = teacher_other / teacher_total.clamp_min(1e-8)

    kl_top = teacher_top * (teacher_top.clamp_min(1e-8).log() - student_top_log)
    kl_other = teacher_other * (
        teacher_other.clamp_min(1e-8).log() - student_other.log()
    )
    kl = weighted_mean(kl_top.sum(dim=-1) + kl_other, weights)

    mixture_top = 0.5 * (teacher_top + student_top)
    mixture_other = 0.5 * (teacher_other + student_other)
    teacher_js = teacher_top * (
        teacher_top.clamp_min(1e-8).log() - mixture_top.clamp_min(1e-8).log()
    )
    teacher_js = teacher_js.sum(dim=-1) + teacher_other * (
        teacher_other.clamp_min(1e-8).log() - mixture_other.clamp_min(1e-8).log()
    )
    student_js = student_top * (
        student_top_log - mixture_top.clamp_min(1e-8).log()
    )
    student_js = student_js.sum(dim=-1) + student_other * (
        student_other.log() - mixture_other.clamp_min(1e-8).log()
    )
    jsd = 0.5 * weighted_mean(teacher_js + student_js, weights)
    student_top_mass = float(
        weighted_mean(student_top.detach().sum(dim=-1), weights).detach()
    )
    return hard, kl, jsd, student_top_mass


def objective_value(
    objective: str,
    hard: torch.Tensor,
    kl: torch.Tensor,
    jsd: torch.Tensor,
    temperature: float,
    mix_alpha: float,
) -> torch.Tensor:
    if objective == "hard":
        return hard
    if objective == "kl":
        return kl * temperature**2
    if objective == "mixed":
        return (1 - mix_alpha) * hard + mix_alpha * kl * temperature**2
    return jsd * temperature**2


@torch.no_grad()
def validation_objective(
    model,
    records: list[dict],
    keep_gpu: torch.Tensor,
    device: str,
    temperature: float,
    objective: str,
    mix_alpha: float,
) -> float:
    """Uniform held-out teacher loss; deliberately independent of train profile."""
    was_training = model.training
    model.eval()
    values = []
    for batch in records:
        input_ids = batch["input_ids"].long().to(device)[None]
        positions = batch["positions"].long().to(device)
        outputs = model(input_ids=input_ids, use_cache=False)
        selected = outputs.logits[0, positions, :].index_select(-1, keep_gpu).float()
        hard, kl, jsd, _mass = grouped_losses(
            selected,
            batch["labels_local"].long().to(device),
            batch["top_local"].long().to(device),
            batch["top_probs"].to(device),
            batch["other_prob"].to(device),
            temperature,
        )
        values.append(float(objective_value(objective, hard, kl, jsd, temperature, mix_alpha)))
    if was_training:
        model.train()
    return sum(values) / len(values)


def main() -> None:
    args = parse_args()
    from peft import LoraConfig, get_peft_model

    if args.adapter_out.exists() and (
        not args.adapter_out.is_dir() or any(args.adapter_out.iterdir())
    ):
        raise SystemExit(f"refusing to overwrite non-empty adapter: {args.adapter_out}")
    if not 0 <= args.mix_alpha <= 1:
        raise SystemExit("--mix-alpha must lie in [0, 1]")
    if args.tail_positions < 1:
        raise SystemExit("--tail-positions must be positive")
    if args.tail_weight < 1:
        raise SystemExit("--tail-weight must be at least one")
    if args.validation_every < 1:
        raise SystemExit("--validation-every must be positive")
    if args.save_best and args.validation_records:
        raise SystemExit("use either --save-best or held-out validation selection, not both")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-teacher-topk-v1":
        raise SystemExit("unsupported teacher cache format")
    records = cache.get("records")
    keep_ids = cache.get("keep_ids")
    if not isinstance(records, list) or not records:
        raise SystemExit("teacher cache has no records")
    if not isinstance(keep_ids, list) or not keep_ids:
        raise SystemExit("teacher cache has no retained vocabulary")
    temperature = float(cache["temperature"])

    try:
        train_records, validation_records = split_records(
            records, args.validation_records, args.validation_seed
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        CachedDataset(train_records),
        batch_size=1,
        shuffle=True,
        collate_fn=collate_one,
        generator=generator,
    )
    print(
        f"[distill] objective={args.objective}; train={len(train_records)} traces; "
        f"validation={len(validation_records)}; "
        f"top-k={cache['top_k']}; temperature={temperature}",
        flush=True,
    )
    model = load_model(
        args.model,
        dtype="bfloat16",
        device=args.device,
        cache_dir=args.cache_dir,
        multimodal=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    all_targets = [
        "gate_proj",
        "up_proj",
        "down_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    ]
    if args.target_profile == "mlp":
        targets = ["gate_proj", "up_proj", "down_proj"]
    elif args.target_profile == "attention":
        targets = [target for target in all_targets if target not in {"gate_proj", "up_proj", "down_proj"}]
    else:
        targets = all_targets
    if prepare_dense_lora_dispatch(model):
        print("[distill] PEFT dense-LoRA compatibility dispatch enabled", flush=True)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
            exclude_modules=r".*(visual|mtp).*",
        ),
    )
    named_trainable = {
        name: parameter
        for name, parameter in peft_model.named_parameters()
        if parameter.requires_grad
    }
    trainable = list(named_trainable.values())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(f"[distill] trainable parameters={trainable_parameters:,}", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    optimizer_steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=max(optimizer_steps, 1),
        pct_start=0.1,
    )
    keep_gpu = torch.tensor(keep_ids, dtype=torch.long, device=args.device)

    metrics = []
    accumulated = 0
    sums = {"hard": 0.0, "kl": 0.0, "jsd": 0.0, "total": 0.0, "top_mass": 0.0}
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    peft_model.train()
    step = 0
    best_total = float("inf")
    best_step = 0
    best_parameters: dict[str, torch.Tensor] | None = None
    for epoch in range(args.epochs):
        for batch_index, batch in enumerate(loader):
            input_ids = batch["input_ids"].long().to(args.device)[None]
            selection = position_slice(
                len(batch["positions"]), args.position_profile, args.tail_positions
            )
            positions = batch["positions"][selection].long().to(args.device)
            labels_local = batch["labels_local"][selection].long().to(args.device)
            top_local = batch["top_local"][selection].long().to(args.device)
            top_probs = batch["top_probs"][selection].to(args.device)
            other_prob = batch["other_prob"][selection].to(args.device)
            outputs = peft_model(input_ids=input_ids, use_cache=False)
            selected = outputs.logits[0, positions, :].index_select(-1, keep_gpu).float()
            weights = position_weights(
                len(positions), args.position_profile, args.tail_positions, args.tail_weight
            )
            if weights is not None:
                weights = weights.to(args.device)
            hard, kl, jsd, top_mass = grouped_losses(
                selected,
                labels_local,
                top_local,
                top_probs,
                other_prob,
                temperature,
                weights,
            )
            total = objective_value(
                args.objective, hard, kl, jsd, temperature, args.mix_alpha
            )
            if not torch.isfinite(total):
                raise SystemExit(f"non-finite {args.objective} loss at epoch {epoch}")
            (total / args.grad_accum).backward()
            values = {
                "hard": float(hard.detach()),
                "kl": float(kl.detach()),
                "jsd": float(jsd.detach()),
                "total": float(total.detach()),
                "top_mass": top_mass,
            }
            for key, value in values.items():
                sums[key] += value
            accumulated += 1

            is_last = epoch == args.epochs - 1 and batch_index == len(loader) - 1
            if accumulated == args.grad_accum or is_last:
                if accumulated < args.grad_accum:
                    correction = args.grad_accum / accumulated
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                row = {
                    "step": step,
                    "epoch": epoch + 1,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "gradient_norm": gradient_norm,
                    **{key: value / accumulated for key, value in sums.items()},
                }
                metrics.append(row)
                if args.save_best and row["total"] < best_total:
                    best_total = row["total"]
                    best_step = step
                    best_parameters = {
                        name: parameter.detach().cpu().clone()
                        for name, parameter in named_trainable.items()
                    }
                if validation_records and (
                    step % args.validation_every == 0 or step == optimizer_steps
                ):
                    row["validation_total"] = validation_objective(
                        peft_model,
                        validation_records,
                        keep_gpu,
                        args.device,
                        temperature,
                        args.objective,
                        args.mix_alpha,
                    )
                    if row["validation_total"] < best_total:
                        best_total = row["validation_total"]
                        best_step = step
                        best_parameters = {
                            name: parameter.detach().cpu().clone()
                            for name, parameter in named_trainable.items()
                        }
                    print(
                        f"[distill] held-out step {step}: total={row['validation_total']:.6f}",
                        flush=True,
                    )
                print(
                    f"[distill] {args.objective} step {step}/{optimizer_steps}: "
                    f"total={row['total']:.6f} hard={row['hard']:.6f} "
                    f"kl={row['kl']:.6f} jsd={row['jsd']:.6f}",
                    flush=True,
                )
                accumulated = 0
                sums = {key: 0.0 for key in sums}
            del outputs, selected, hard, kl, jsd, total, input_ids

    selected_step = step
    if args.save_best or validation_records:
        if best_parameters is None:
            raise SystemExit("checkpoint selection requested but no adapter state was captured")
        with torch.no_grad():
            for name, parameter in named_trainable.items():
                parameter.copy_(best_parameters[name].to(parameter.device, parameter.dtype))
        selected_step = best_step
        del best_parameters
        print(f"[distill] restored best adapter state from step {selected_step}", flush=True)

    args.adapter_out.mkdir(parents=True, exist_ok=True)
    for parameter in trainable:
        parameter.data = parameter.data.to(torch.bfloat16)
    peft_model.save_pretrained(args.adapter_out, safe_serialization=True)
    adapter_tensor_bytes = trainable_parameters * 2
    report = {
        "format": "eaimath-quantized-source-distillation-v1",
        "model": args.model,
        "teacher_cache": str(args.teacher_cache),
        "objective": args.objective,
        "mix_alpha": args.mix_alpha,
        "position_profile": args.position_profile,
        "tail_positions": args.tail_positions if args.position_profile != "uniform" else None,
        "tail_weight": args.tail_weight if args.position_profile == "tail_boost" else None,
        "target_profile": args.target_profile,
        "temperature": temperature,
        "top_k": cache["top_k"],
        "records": len(records),
        "training_records": len(train_records),
        "validation_records": len(validation_records),
        "validation_every": args.validation_every if validation_records else None,
        "validation_seed": args.validation_seed if validation_records else None,
        "supervised_positions": sum(int(row["positions"].numel()) for row in train_records),
        "epochs": args.epochs,
        "optimizer_steps": step,
        "selected_step": selected_step,
        "checkpoint_selection": (
            "best_uniform_heldout_teacher_objective" if validation_records
            else "best_training_objective" if args.save_best else "final"
        ),
        "selected_objective": best_total if (args.save_best or validation_records) else metrics[-1]["total"],
        "selected_training_objective": (
            best_total if args.save_best else metrics[-1]["total"]
        ),
        "gradient_accumulation": args.grad_accum,
        "learning_rate": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "target_modules": targets,
        "trainable_parameters": trainable_parameters,
        "adapter_tensor_bytes": adapter_tensor_bytes,
        "seed": args.seed,
        "elapsed_seconds": round(time.time() - started, 1),
        "metrics": metrics,
    }
    report_path = args.adapter_out / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["adapter_disk_bytes"] = sum(
        path.stat().st_size for path in args.adapter_out.rglob("*") if path.is_file()
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "metrics"}, indent=2))


if __name__ == "__main__":
    main()
