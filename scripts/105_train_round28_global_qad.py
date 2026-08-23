#!/usr/bin/env python3
"""Sequence-level distillation into every exact physical GPTQ code."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes
from eaimath.qad_grid import materialize_full_grids, register_full_grids


def distill_module():
    path = Path(__file__).with_name("54_distill_quantized_adapter.py")
    spec = spec_from_file_location("eaimath_r28_distill", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load grouped-distillation objective")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DISTILL = distill_module()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--estimator", choices=("ste", "fourier"), required=True)
    parser.add_argument("--position-profile", choices=("uniform", "confident"), default="uniform")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--step-size", type=float, default=0.04)
    parser.add_argument("--validation-records", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2810)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def batch_values(record: dict, keep: torch.Tensor, profile: str, device: str):
    positions = record["positions"].long().to(device)
    labels = record["labels_local"].long().to(device)
    top_local = record["top_local"].long().to(device)
    top_probs = record["top_probs"].to(device)
    other = record["other_prob"].to(device)
    weights = None
    if profile == "confident":
        confidence = top_probs.float().amax(1).clamp_min(1e-4)
        weights = (confidence / confidence.mean().clamp_min(1e-4)).clamp(0.5, 2.5)
    return positions, labels, top_local, top_probs, other, weights


@torch.no_grad()
def validation(model, records, keep, temperature, args) -> float:
    model.eval()
    values = []
    for record in records:
        positions, labels, top_local, top_probs, other, weights = batch_values(
            record, keep, args.position_profile, args.device
        )
        logits = model(
            input_ids=record["input_ids"].long().to(args.device)[None], use_cache=False
        ).logits[0, positions, :].index_select(-1, keep).float()
        _hard, _kl, jsd, _mass = DISTILL.grouped_losses(
            logits, labels, top_local, top_probs, other, temperature, weights
        )
        values.append(float(jsd) * temperature**2)
    model.train()
    return sum(values) / max(len(values), 1)


def main() -> None:
    args = arguments()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite global-QAD artifact: {args.out}")
    if args.epochs < 1 or args.grad_accum < 1 or not 0 < args.step_size <= 0.25:
        raise SystemExit("invalid global-QAD training settings")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.time()
    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    if cache.get("format") != "eaimath-teacher-topk-v1":
        raise SystemExit("invalid teacher cache")
    train, heldout = DISTILL.split_records(
        cache["records"], args.validation_records, args.seed + 97
    )
    payload = load_artifact(args.artifact)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    registered = register_full_grids(model, payload, estimator=args.estimator)
    trainable = [row.module.latent for row in registered]
    keep = torch.tensor(cache["keep_ids"], dtype=torch.long, device=args.device)
    temperature = float(cache["temperature"])
    baseline_validation = validation(model, heldout, keep, temperature, args)
    best_validation = baseline_validation
    best_step = 0
    best_state = [parameter.detach().cpu().clone() for parameter in trainable]
    generator = random.Random(args.seed)
    step = accumulated = 0
    running = 0.0
    history = []
    model.train()
    for parameter in trainable:
        parameter.grad = None
    print(
        f"[global-qad] estimator={args.estimator}; profile={args.position_profile}; "
        f"codes={sum(p.numel() for p in trainable):,}; train={len(train)}; heldout={len(heldout)}; "
        f"baseline_jsd={baseline_validation:.6f}",
        flush=True,
    )
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        generator.shuffle(order)
        for batch_index, record_index in enumerate(order):
            record = train[record_index]
            positions, labels, top_local, top_probs, other, weights = batch_values(
                record, keep, args.position_profile, args.device
            )
            logits = model(
                input_ids=record["input_ids"].long().to(args.device)[None], use_cache=False
            ).logits[0, positions, :].index_select(-1, keep).float()
            _hard, _kl, jsd, _mass = DISTILL.grouped_losses(
                logits, labels, top_local, top_probs, other, temperature, weights
            )
            loss = jsd * temperature**2
            if not torch.isfinite(loss):
                raise SystemExit("non-finite global-QAD objective")
            (loss / args.grad_accum).backward()
            accumulated += 1
            running += float(loss.detach())
            final = epoch == args.epochs - 1 and batch_index == len(order) - 1
            if accumulated == args.grad_accum or final:
                # Sign-normalized code-space updates are intentional. An Adam
                # moment for every deployed weight exceeds one Ada card, while
                # ordinary BF16 SGD updates are below one code quantum.
                changed_gradients = 0
                with torch.no_grad():
                    for grid_row in registered:
                        parameter = grid_row.module.latent
                        if parameter.grad is None:
                            continue
                        finite = torch.isfinite(parameter.grad)
                        direction = torch.where(finite, parameter.grad.sign(), 0)
                        changed_gradients += int(direction.ne(0).sum())
                        parameter.add_(direction, alpha=-args.step_size)
                        parameter.clamp_(0, grid_row.module.maximum)
                        parameter.grad = None
                step += 1
                row = {
                    "step": step,
                    "epoch": epoch + 1,
                    "train_jsd_t2": running / accumulated,
                    "nonzero_gradient_codes": changed_gradients,
                }
                if step % 3 == 0 or final:
                    row["validation_jsd_t2"] = validation(
                        model, heldout, keep, temperature, args
                    )
                    if row["validation_jsd_t2"] < best_validation:
                        best_validation = row["validation_jsd_t2"]
                        best_step = step
                        best_state = [p.detach().cpu().clone() for p in trainable]
                history.append(row)
                print(
                    f"[global-qad] step {step}: train={row['train_jsd_t2']:.6f}; "
                    f"val={row.get('validation_jsd_t2', float('nan')):.6f}; "
                    f"nonzero-grad={changed_gradients:,}",
                    flush=True,
                )
                accumulated = 0
                running = 0.0
            del logits, loss, jsd

    with torch.no_grad():
        for parameter, selected in zip(trainable, best_state):
            parameter.copy_(selected.to(parameter.device, parameter.dtype))
    physical = materialize_full_grids(payload, registered)
    payload["recipe"] = (
        f"{payload['recipe']}+r28-global-{args.estimator}-{args.position_profile}"
    )
    payload["report"].update(
        {
            "recipe": payload["recipe"],
            "refinement": "full_grid_sequence_qad_v1",
            "global_qad_estimator": args.estimator,
            "global_qad_position_profile": args.position_profile,
            "global_qad_seed": args.seed,
            "global_qad_baseline_validation_jsd_t2": baseline_validation,
            "global_qad_selected_validation_jsd_t2": best_validation,
            "global_qad_selected_step": best_step,
            "global_qad_physical": physical,
            "tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(payload, args.out, lossless_codec="zlib", zlib_level=9)
    shutil.copy(args.keep_ids, args.out.with_suffix(args.out.suffix + ".keep_ids.json"))
    report.update(
        {
            "ceiling_bytes": 1_682_400_000,
            "margin_bytes": 1_682_400_000 - report["disk_bytes"],
            "size_eligible": report["disk_bytes"] < 1_682_400_000,
            "baseline_validation_jsd_t2": baseline_validation,
            "selected_validation_jsd_t2": best_validation,
            "selected_step": best_step,
            "physical": physical,
            "history": history,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({key: report[key] for key in (
        "disk_bytes", "margin_bytes", "size_eligible", "baseline_validation_jsd_t2",
        "selected_validation_jsd_t2", "selected_step", "physical", "elapsed_seconds"
    )}, indent=2))


if __name__ == "__main__":
    main()
