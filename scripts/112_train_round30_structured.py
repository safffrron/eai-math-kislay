#!/usr/bin/env python3
"""Recover a structured-width artifact and serialize only its physical W4 state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch.nn.functional as F

from eaimath.artifact import load_artifact, save_artifact
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes
from eaimath.structured_qad import (
    materialize_structured_recovery,
    register_structured_recovery,
)


CEILING = 1_682_400_000


def distill_module():
    path = Path(__file__).with_name("54_distill_quantized_adapter.py")
    spec = spec_from_file_location("eaimath_r30_distill", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load audited grouped-distillation math")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DISTILL = distill_module()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="BF16 restore of --artifact")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--mode", choices=("exact", "continuous"), required=True)
    parser.add_argument("--objective", choices=("kl", "mixed", "geometry", "jsd"), required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hard-alpha", type=float, default=0.2)
    parser.add_argument("--geometry-alpha", type=float, default=0.15)
    parser.add_argument("--validation-records", type=int, default=64)
    parser.add_argument("--validation-every", type=int, default=40)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Atomically save resumable optimizer state every N optimizer steps.",
    )
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def geometry_loss(outputs, batch: dict, device: str) -> tuple[torch.Tensor, list[float]]:
    positions = batch["geometry_positions"].long().to(device)
    cached_layers = batch["teacher_hidden"]
    # Minitron's useful representation signal is concentrated in late layers;
    # retain the last two cached horizons while still reporting both.
    hidden_indices = batch.get("hidden_layers")
    if hidden_indices is None:
        raise RuntimeError("teacher batch is missing hidden-layer indices")
    selected = list(zip(hidden_indices, cached_layers))[-2:]
    losses = []
    for layer, teacher in selected:
        student = outputs.hidden_states[int(layer)][0, positions, :].float()
        target = teacher.to(device=device, dtype=torch.float32)
        # Cosine alignment preserves token geometry without matching activation
        # scale, which changes naturally after structured channel removal.
        losses.append((1.0 - F.cosine_similarity(student, target, dim=-1)).mean())
    return torch.stack(losses).mean(), [float(value.detach()) for value in losses]


def effective_rank(value: torch.Tensor) -> float:
    value = value.float()
    value = value - value.mean(0, keepdim=True)
    # Hidden width is 2,560 but only up to 32 token rows are sampled.  The
    # Gram spectrum gives the same non-zero singular values without an
    # expensive tall-matrix SVD at every validation record.
    eigenvalues = torch.linalg.eigvalsh(value @ value.T).clamp_min(0)
    singular = eigenvalues.sqrt().clamp_min(1e-12)
    probability = singular / singular.sum()
    return float(torch.exp(-(probability * probability.log()).sum()))


def batch_values(batch: dict, keep: torch.Tensor, device: str):
    return (
        batch["positions"].long().to(device),
        batch["labels_local"].long().to(device),
        batch["top_local"].long().to(device),
        batch["top_probs"].to(device),
        batch["other_prob"].to(device),
    )


def total_loss(objective: str, hard, kl, jsd, geometry, args):
    if objective == "kl":
        return kl
    if objective == "mixed":
        return (1.0 - args.hard_alpha) * kl + args.hard_alpha * hard
    if objective == "geometry":
        return kl + args.geometry_alpha * geometry
    return jsd


@torch.no_grad()
def validate(model, records, keep, cache, args) -> dict[str, float]:
    model.eval()
    sums = {"hard": 0.0, "kl": 0.0, "jsd": 0.0, "geometry": 0.0, "erank_ratio": 0.0}
    for batch in records:
        positions, labels, top_local, top_probs, other = batch_values(batch, keep, args.device)
        need_hidden = args.objective == "geometry"
        outputs = model(
            input_ids=batch["input_ids"].long().to(args.device)[None],
            use_cache=False,
            output_hidden_states=need_hidden,
        )
        logits = outputs.logits[0, positions, :].index_select(-1, keep).float()
        hard, kl, jsd, _mass = DISTILL.grouped_losses(
            logits, labels, top_local, top_probs, other, float(cache["temperature"])
        )
        sums["hard"] += float(hard)
        sums["kl"] += float(kl)
        sums["jsd"] += float(jsd)
        if need_hidden:
            geom, _ = geometry_loss(outputs, batch, args.device)
            sums["geometry"] += float(geom)
            position = batch["geometry_positions"].long().to(args.device)
            layer = int(batch["hidden_layers"][-1])
            student = outputs.hidden_states[layer][0, position, :]
            teacher = batch["teacher_hidden"][-1].to(args.device)
            sums["erank_ratio"] += effective_rank(student) / max(effective_rank(teacher), 1e-8)
    count = max(len(records), 1)
    result = {key: value / count for key, value in sums.items()}
    result["selection"] = float(
        total_loss(
            args.objective,
            torch.tensor(result["hard"]),
            torch.tensor(result["kl"]),
            torch.tensor(result["jsd"]),
            torch.tensor(result["geometry"]),
            args,
        )
    )
    model.train()
    return result


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite recovered artifact: {args.out}")
    if args.objective == "geometry" and args.mode != "exact":
        raise SystemExit("geometry arm is predeclared only for exact-code recovery")
    if not 0 <= args.hard_alpha <= 1 or args.geometry_alpha < 0:
        raise SystemExit("invalid loss weights")
    if args.checkpoint_every < 1 or args.validation_every < 1:
        raise SystemExit("checkpoint and validation intervals must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    started = time.time()
    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-r30-teacher-v1":
        raise SystemExit("invalid Round-30 teacher cache")
    records = []
    for record in cache["records"]:
        records.append({**record, "hidden_layers": cache["hidden_layers"]})
    train, heldout = DISTILL.split_records(records, args.validation_records, args.seed + 97)
    payload = load_artifact(args.artifact)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    registered = register_structured_recovery(
        model,
        payload,
        mode=args.mode,
        rank=args.rank,
        radius=args.radius,
        seed=args.seed,
    )
    trainable = [parameter for row in registered for parameter in row.module.parameters()]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train) * args.epochs / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    keep = torch.tensor(cache["keep_ids"], dtype=torch.long, device=args.device)
    orders = []
    generator = random.Random(args.seed)
    for _epoch in range(args.epochs):
        order = list(range(len(train)))
        generator.shuffle(order)
        orders.append(order)
    resume_path = args.out.with_suffix(args.out.suffix + ".train.pt")
    with args.artifact.open("rb") as artifact_handle:
        artifact_sha256 = hashlib.file_digest(artifact_handle, "sha256").hexdigest()
    resume_signature = {
        "artifact_sha256": artifact_sha256,
        "teacher_selection_sha256": cache["selection_sha256"],
        "mode": args.mode,
        "objective": args.objective,
        "rank": args.rank,
        "radius": args.radius,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "hard_alpha": args.hard_alpha,
        "geometry_alpha": args.geometry_alpha,
        "validation_records": args.validation_records,
        "seed": args.seed,
    }
    resumed = None
    if resume_path.is_file():
        resumed = torch.load(resume_path, map_location=args.device, weights_only=False)
        if resumed.get("format") != "eaimath-r30-train-resume-v1":
            raise SystemExit(f"invalid Round-30 resume checkpoint: {resume_path}")
        if resumed.get("signature") != resume_signature:
            raise SystemExit(
                f"Round-30 resume settings changed; archive or remove {resume_path} explicitly"
            )
        for parameter, value in zip(trainable, resumed["trainable"]):
            parameter.data.copy_(value.to(parameter.device, parameter.dtype))
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        baseline = resumed["baseline"]
        best = resumed["best"]
        best_step = int(resumed["best_step"])
        best_state = resumed["best_state"]
        history = resumed["history"]
        step = int(resumed["step"])
        start_epoch = int(resumed["next_epoch"])
        start_batch = int(resumed["next_batch"])
        print(
            f"[r30 train resume] step={step}; epoch={start_epoch + 1}; batch={start_batch}",
            flush=True,
        )
    else:
        baseline = validate(model, heldout, keep, cache, args)
        best = baseline
        best_step = 0
        best_state = [parameter.detach().cpu().clone() for parameter in trainable]
        history = []
        step = 0
        start_epoch = start_batch = 0
    accumulated = 0
    running = {"hard": 0.0, "kl": 0.0, "jsd": 0.0, "geometry": 0.0, "total": 0.0}
    optimizer.zero_grad(set_to_none=True)
    model.train()
    print(
        f"[r30 train] mode={args.mode}; objective={args.objective}; "
        f"train={len(train)}; heldout={len(heldout)}; steps={steps}; "
        f"baseline={baseline['selection']:.6f}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs):
        order = orders[epoch]
        first_batch = start_batch if epoch == start_epoch else 0
        for batch_index in range(first_batch, len(order)):
            record_index = order[batch_index]
            batch = train[record_index]
            positions, labels, top_local, top_probs, other = batch_values(batch, keep, args.device)
            need_hidden = args.objective == "geometry"
            outputs = model(
                input_ids=batch["input_ids"].long().to(args.device)[None],
                use_cache=False,
                output_hidden_states=need_hidden,
            )
            logits = outputs.logits[0, positions, :].index_select(-1, keep).float()
            hard, kl, jsd, _mass = DISTILL.grouped_losses(
                logits, labels, top_local, top_probs, other, float(cache["temperature"])
            )
            geometry = torch.zeros((), device=args.device)
            if need_hidden:
                geometry, _layers = geometry_loss(outputs, batch, args.device)
            loss = total_loss(args.objective, hard, kl, jsd, geometry, args)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite Round-30 objective at epoch {epoch + 1}")
            (loss / args.grad_accum).backward()
            for key, value in (
                ("hard", hard), ("kl", kl), ("jsd", jsd),
                ("geometry", geometry), ("total", loss),
            ):
                running[key] += float(value.detach())
            accumulated += 1
            final = epoch == args.epochs - 1 and batch_index == len(order) - 1
            if accumulated == args.grad_accum or final:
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
                    "learning_rate": scheduler.get_last_lr()[0],
                    "gradient_norm": grad_norm,
                    **{key: value / accumulated for key, value in running.items()},
                }
                if step % args.validation_every == 0 or step == steps:
                    row["validation"] = validate(model, heldout, keep, cache, args)
                    if row["validation"]["selection"] < best["selection"]:
                        best = row["validation"]
                        best_step = step
                        best_state = [parameter.detach().cpu().clone() for parameter in trainable]
                history.append(row)
                print(
                    f"[r30 train] step {step}/{steps}: total={row['total']:.6f}; "
                    f"kl={row['kl']:.6f}; val="
                    f"{row.get('validation', {}).get('selection', float('nan')):.6f}",
                    flush=True,
                )
                accumulated = 0
                running = {key: 0.0 for key in running}
                next_epoch = epoch
                next_batch = batch_index + 1
                if next_batch == len(order):
                    next_epoch, next_batch = epoch + 1, 0
                if step % args.checkpoint_every == 0 or step == steps:
                    checkpoint = {
                        "format": "eaimath-r30-train-resume-v1",
                        "signature": resume_signature,
                        "step": step,
                        "next_epoch": next_epoch,
                        "next_batch": next_batch,
                        "trainable": [p.detach().cpu().clone() for p in trainable],
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "baseline": baseline,
                        "best": best,
                        "best_step": best_step,
                        "best_state": best_state,
                        "history": history,
                    }
                    temporary = resume_path.with_suffix(resume_path.suffix + ".tmp")
                    torch.save(checkpoint, temporary)
                    temporary.replace(resume_path)
            del outputs, logits, hard, kl, jsd, geometry, loss
    with torch.no_grad():
        for parameter, selected in zip(trainable, best_state):
            parameter.copy_(selected.to(parameter.device, parameter.dtype))
    physical = materialize_structured_recovery(payload, registered)
    payload["recipe"] = (
        f"{payload['recipe']}+r30-{args.mode}-{args.objective}-r{args.rank}-s{args.seed}"
    )
    payload["report"].update(
        {
            "format": "eaimath-r30-recovery-v1",
            "recipe": payload["recipe"],
            "recovery_mode": args.mode,
            "recovery_objective": args.objective,
            "recovery_rank": args.rank,
            "recovery_radius": args.radius,
            "recovery_seed": args.seed,
            "baseline_validation": baseline,
            "selected_validation": best,
            "selected_step": best_step,
            "physical": physical,
            "state_dict_tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=9)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "recipe": payload["recipe"],
            "ceiling_bytes": CEILING,
            "margin_bytes": CEILING - report["disk_bytes"],
            "size_eligible": report["disk_bytes"] < CEILING,
            "mode": args.mode,
            "objective": args.objective,
            "training_records": len(train),
            "validation_records": len(heldout),
            "optimizer_steps": step,
            "selected_step": best_step,
            "baseline_validation": baseline,
            "selected_validation": best,
            "relative_selection_improvement": (
                baseline["selection"] - best["selection"]
            ) / max(baseline["selection"], 1e-12),
            "physical": physical,
            "history": history,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(report, indent=2) + "\n")
    resume_path.unlink(missing_ok=True)
    print(json.dumps({key: report[key] for key in (
        "disk_bytes", "margin_bytes", "size_eligible", "selected_step",
        "relative_selection_improvement", "physical", "elapsed_seconds"
    )}, indent=2))


if __name__ == "__main__":
    main()
