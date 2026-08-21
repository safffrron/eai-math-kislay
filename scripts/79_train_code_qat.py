#!/usr/bin/env python3
"""Train and serialize realized GPTQ code shifts against sequence trajectories."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.code_qat import materialize_codes, register_code_shifts
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes

# Reuse the audited grouped-distribution objective rather than fork its math.
from importlib.util import module_from_spec, spec_from_file_location


def _distill_module():
    path = Path(__file__).with_name("54_distill_quantized_adapter.py")
    spec = spec_from_file_location("eaimath_round18_distill", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the audited distillation objective")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DISTILL = _distill_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="BF16 restore of the base physical artifact")
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("all", "attention", "gdn"), required=True)
    parser.add_argument("--position-profile", choices=("uniform", "tail_boost"), default="uniform")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--radius", type=int, choices=(1, 2), default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--validation-records", type=int, default=32)
    parser.add_argument("--tail-positions", type=int, default=128)
    parser.add_argument("--tail-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2501)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--zlib-level", type=int, default=6)
    return parser.parse_args()


def selected_batch(batch: dict, args: argparse.Namespace, device: str) -> tuple:
    positions = batch["positions"].long().to(device)
    labels = batch["labels_local"].long().to(device)
    top_local = batch["top_local"].long().to(device)
    top_probs = batch["top_probs"].to(device)
    other = batch["other_prob"].to(device)
    weights = DISTILL.position_weights(
        len(positions), args.position_profile, args.tail_positions, args.tail_weight
    )
    return positions, labels, top_local, top_probs, other, None if weights is None else weights.to(device)


@torch.no_grad()
def validate(model, records: list[dict], keep: torch.Tensor, temperature: float, args) -> float:
    model.eval()
    values = []
    for batch in records:
        positions, labels, top_local, top_probs, other, weights = selected_batch(batch, args, args.device)
        logits = model(input_ids=batch["input_ids"].long().to(args.device)[None], use_cache=False).logits
        selected = logits[0, positions, :].index_select(-1, keep).float()
        _hard, _kl, jsd, _mass = DISTILL.grouped_losses(
            selected, labels, top_local, top_probs, other, temperature, weights
        )
        values.append(float(jsd) * temperature**2)
    model.train()
    return sum(values) / max(len(values), 1)


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite candidate: {args.out}")
    if args.rank < 1 or args.epochs < 1 or args.grad_accum < 1 or args.lr <= 0:
        raise SystemExit("rank, epochs, grad accumulation and learning rate must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.time()

    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-teacher-topk-v1":
        raise SystemExit("unsupported teacher cache")
    train_records, validation_records = DISTILL.split_records(
        cache["records"], args.validation_records, args.seed + 97
    )
    payload = load_artifact(args.base_artifact)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    registered = register_code_shifts(
        model, payload, profile=args.profile, rank=args.rank, radius=args.radius, seed=args.seed
    )
    trainable = [p for row in registered for p in row.parametrization.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train_records) * args.epochs / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    keep = torch.tensor(cache["keep_ids"], dtype=torch.long, device=args.device)
    temperature = float(cache["temperature"])
    generator = random.Random(args.seed)
    best_validation = float("inf")
    best_step = 0
    best_state = None
    metrics = []
    step = 0
    accumulated = 0
    running = 0.0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    print(
        f"[code-qat] profile={args.profile}; rank={args.rank}; radius={args.radius}; "
        f"train={len(train_records)}; validation={len(validation_records)}; steps={steps}",
        flush=True,
    )
    for epoch in range(args.epochs):
        order = list(range(len(train_records)))
        generator.shuffle(order)
        for batch_index, record_index in enumerate(order):
            batch = train_records[record_index]
            positions, labels, top_local, top_probs, other, weights = selected_batch(batch, args, args.device)
            output = model(
                input_ids=batch["input_ids"].long().to(args.device)[None], use_cache=False
            )
            selected = output.logits[0, positions, :].index_select(-1, keep).float()
            _hard, _kl, jsd, top_mass = DISTILL.grouped_losses(
                selected, labels, top_local, top_probs, other, temperature, weights
            )
            loss = jsd * temperature**2
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite code-QAT loss at epoch {epoch + 1}")
            (loss / args.grad_accum).backward()
            running += float(loss.detach())
            accumulated += 1
            final_batch = epoch == args.epochs - 1 and batch_index == len(order) - 1
            if accumulated == args.grad_accum or final_batch:
                if accumulated < args.grad_accum:
                    correction = args.grad_accum / accumulated
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                row = {
                    "step": step,
                    "epoch": epoch + 1,
                    "train_jsd_t2": running / accumulated,
                    "gradient_norm": grad_norm,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "student_top_mass": top_mass,
                }
                if step % 3 == 0 or step == steps:
                    row["validation_jsd_t2"] = validate(
                        model, validation_records, keep, temperature, args
                    )
                    if row["validation_jsd_t2"] < best_validation:
                        best_validation = row["validation_jsd_t2"]
                        best_step = step
                        best_state = {
                            name: parameter.detach().cpu().clone()
                            for name, parameter in model.named_parameters()
                            if parameter.requires_grad
                        }
                metrics.append(row)
                print(
                    f"[code-qat] step {step}/{steps}: train={row['train_jsd_t2']:.6f}; "
                    f"val={row.get('validation_jsd_t2', float('nan')):.6f}; "
                    f"grad={grad_norm:.4f}", flush=True
                )
                accumulated = 0
                running = 0.0
            del output, selected, loss, jsd

    if best_state is None:
        raise SystemExit("no held-out code-QAT state was selected")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(best_state[name].to(parameter.device, parameter.dtype))
    components = materialize_codes(payload, registered)
    changed = sum(int(row["changed_codes"]) for row in components.values())
    weights = sum(int(row["weights"]) for row in components.values())
    payload["recipe"] = (
        f"{payload['recipe']}+codeqat-{args.profile}-r{args.rank}-d{args.radius}-"
        f"{args.position_profile}-s{args.seed}"
    )
    payload["report"].update(
        {
            "recipe": payload["recipe"],
            "refinement": "direct_realized_gptq_code_qat_v1",
            "code_qat_profile": args.profile,
            "code_qat_position_profile": args.position_profile,
            "code_qat_rank": args.rank,
            "code_qat_radius": args.radius,
            "code_qat_seed": args.seed,
            "code_qat_selected_step": best_step,
            "code_qat_validation_jsd_t2": best_validation,
            "code_qat_changed_codes": changed,
            "code_qat_changed_fraction": changed / max(weights, 1),
            "code_qat_components": components,
            "tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=args.zlib_level)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "recipe": payload["recipe"],
            "training_records": len(train_records),
            "validation_records": len(validation_records),
            "epochs": args.epochs,
            "optimizer_steps": step,
            "selected_step": best_step,
            "selected_validation_jsd_t2": best_validation,
            "changed_codes": changed,
            "changed_fraction": changed / max(weights, 1),
            "components": components,
            "metrics": metrics,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "recipe", "disk_bytes", "changed_codes", "changed_fraction",
        "selected_step", "selected_validation_jsd_t2", "elapsed_seconds"
    )}, indent=2))


if __name__ == "__main__":
    main()
