#!/usr/bin/env python3
"""Train one crash-resumable Round-37 lookahead/HART-Q adapter."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from eaimath.frontier37 import (
    ARMS,
    ROOT,
    atomic_json,
    gdn_readout_modules,
    sha256,
    target_modules,
)
from eaimath.model import load_model
from eaimath.peft_compat import prepare_dense_lora_dispatch
from eaimath.recurrent37 import audit_prefix_replay, differentiable_cache, prefill


def prefix_cache(model, ids: torch.Tensor, device: str, chunk: int = 2048):
    return prefill(model, ids, device, chunk)


def grouped_forward_kl(logits, top_local, top_probs, other_prob):
    student_log = F.log_softmax(logits, dim=-1)
    selected_log = student_log.gather(-1, top_local.long())
    selected = selected_log.exp()
    student_other = (1.0 - selected.sum(-1)).clamp_min(1e-8)
    teacher = top_probs.float().clamp_min(1e-8)
    teacher_other = other_prob.float().clamp_min(1e-8)
    total = teacher.sum(-1) + teacher_other
    teacher = teacher / total[:, None]
    teacher_other = teacher_other / total
    values = (teacher * (teacher.log() - selected_log)).sum(-1)
    return values + teacher_other * (teacher_other.log() - student_other.log()), student_log


def record_loss(model, record: dict, keep: torch.Tensor, arm: dict, device: str):
    from contextlib import contextmanager, nullcontext
    prefix = record["prefix_ids"]
    window = record["window_ids"]
    positions = record["positions"].long().to(device)
    full_replay = record["prefix_chunk"] == -1
    positions = positions + (len(prefix) if full_replay else 0)
    cache = None if full_replay else prefix_cache(model, prefix, device, record["prefix_chunk"])
    gdn_readouts = {}
    handles = []
    hook_specs = []
    if float(arm["state_weight"]) > 0:
        wanted = tuple(int(layer) for layer in record["gdn_readout_layers"])
        for layer, module in gdn_readout_modules(model, wanted):
            def capture(_module, inputs, layer_index=layer):
                gdn_readouts[layer_index] = inputs[0][0].index_select(0, positions)

            handles.append(module.register_forward_pre_hook(capture))
            hook_specs.append((module, capture))
    if full_replay and model.training and getattr(model, "is_gradient_checkpointing", False):
        @contextmanager
        def recompute_hooks():
            # Non-reentrant checkpointing must replay the same indexed readout
            # operations even though normal forward hooks have been removed.
            active = [module.register_forward_pre_hook(hook) for module, hook in hook_specs]
            try:
                yield
            finally:
                for handle in active:
                    handle.remove()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
            "use_reentrant": False, "context_fn": lambda: (nullcontext(), recompute_hooks()),
        })
    try:
        with differentiable_cache(cache):
            outputs = model(
                input_ids=(torch.cat((prefix, window)) if full_replay else window).long().to(device)[None],
                attention_mask=torch.ones(1, len(prefix) + len(window), dtype=torch.long, device=device),
                position_ids=torch.arange(0 if full_replay else len(prefix), len(prefix) + len(window), device=device)[None],
                past_key_values=cache,
                use_cache=False,
                output_hidden_states=arm["hidden_weight"] > 0,
                logits_to_keep=positions,
            )
    finally:
        for handle in handles:
            handle.remove()
    if handles and set(gdn_readouts) != set(wanted):
        raise RuntimeError("not every student GDN readout hook fired")
    if outputs.logits.shape[1] != len(positions):
        raise RuntimeError("student ignored tensor-valued logits_to_keep")
    logits = outputs.logits[0].index_select(-1, keep).float()
    kl, student_log = grouped_forward_kl(
        logits,
        record["top_local"].to(device),
        record["top_probs"].to(device),
        record["other_prob"].to(device),
    )
    entropy = record["teacher_entropy"].float().to(device)
    confidence = torch.exp(-entropy)
    confidence = confidence / confidence.mean().clamp_min(1e-8)
    weights = 1.0 + float(arm["entropy_gamma"]) * confidence
    hazard = record["hazard_mask"].to(device).float()
    weights = weights * (1.0 + float(arm["hazard_gamma"]) * hazard)
    weights = weights / weights.mean().clamp_min(1e-8)
    kd = (kl * weights).mean()
    hidden = kd.new_zeros(())
    if arm["hidden_weight"] > 0:
        pieces = []
        for layer, teacher in zip(record["hidden_layers"], record["teacher_hidden"]):
            student = outputs.hidden_states[int(layer)][0, positions].float()
            pieces.append((1.0 - F.cosine_similarity(student, teacher.to(device).float(), dim=-1)).mean())
        hidden = torch.stack(pieces).mean()
    state = kd.new_zeros(())
    if float(arm["state_weight"]) > 0:
        pieces = []
        for layer, teacher in zip(
            record["gdn_readout_layers"], record["teacher_gdn_readouts"]
        ):
            student = gdn_readouts[int(layer)].float()
            pieces.append(
                (1.0 - F.cosine_similarity(student, teacher.to(device).float(), dim=-1)).mean()
            )
        state = torch.stack(pieces).mean()
    loop = kd.new_zeros(())
    loop_mask = record["loop_mask"].to(device)
    if (float(arm["loop_weight"]) and record["region"] == "loop"
            and not record["correct"] and bool(loop_mask.any())):
        labels = record["labels_local"].long().to(device)
        probability = student_log.exp().gather(-1, labels[:, None]).squeeze(-1)[loop_mask]
        loop = -torch.log1p(-probability.clamp(max=1 - 1e-6)).mean()
    anchor = (
        1.0 + float(arm["anchor_gamma"])
        if record["correct"] and record["finished"]
        else 1.0
    )
    anchor_ce = kd.new_zeros(())
    if record["correct"] and record["finished"] and arm.get("anchor_ce_weight", 0):
        labels = record["labels_local"].long().to(device)
        anchor_ce = -student_log.gather(-1, labels[:, None]).mean()
    total = anchor * (
        kd
        + float(arm["hidden_weight"]) * hidden
        + float(arm["state_weight"]) * state
        + float(arm["loop_weight"]) * loop
    ) + float(arm.get("anchor_ce_weight", 0)) * anchor_ce
    return total, {
        "kd": float(kd.detach()),
        "hidden": float(hidden.detach()),
        "state": float(state.detach()),
        "loop": float(loop.detach()),
        "anchor_multiplier": anchor,
        "anchor_ce": float(anchor_ce.detach()),
        "weight_max": float(weights.max().detach()),
        "prefix_tokens": len(prefix),
        "window_tokens": len(window),
    }


@torch.no_grad()
def validate(model, records: list[dict], keep: torch.Tensor, arm: dict, device: str) -> dict:
    model.eval()
    values = []
    for record in records:
        loss, detail = record_loss(model, record, keep, arm, device)
        values.append((float(loss), detail))
    model.train()
    return {
        "total": sum(value for value, _ in values) / max(len(values), 1),
        "kd": sum(detail["kd"] for _, detail in values) / max(len(values), 1),
        "hidden": sum(detail["hidden"] for _, detail in values) / max(len(values), 1),
        "state": sum(detail["state"] for _, detail in values) / max(len(values), 1),
        "loop": sum(detail["loop"] for _, detail in values) / max(len(values), 1),
        "anchor_ce": sum(detail["anchor_ce"] for _, detail in values) / max(len(values), 1),
    }


@torch.no_grad()
def merge_for_validation(model):
    """Observe deployment rounding, rather than only the live LoRA branches.

    Save BF16 factors before calling this. The submission loader upcasts those
    factors to FP32, merges into the BF16 base and drops the branches.
    """
    from peft.tuners.lora.layer import LoraLayer
    previous_precision = torch.get_float32_matmul_precision()
    counts = {"target_parameters": 0, "changed_parameters": 0, "modules": 0}
    try:
        torch.set_float32_matmul_precision("highest")
        for layer in model.modules():
            if not isinstance(layer, LoraLayer):
                continue
            original = layer.get_base_layer().weight.detach().clone()
            for factor in (layer.lora_A, layer.lora_B):
                for linear in factor.values():
                    linear.float()
            layer.merge(safe_merge=True)
            counts["modules"] += 1
            counts["target_parameters"] += original.numel()
            counts["changed_parameters"] += int((original != layer.get_base_layer().weight).sum())
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    counts["changed_fraction"] = counts["changed_parameters"] / max(1, counts["target_parameters"])
    return counts


def load_records(cache: Path) -> tuple[list[dict], dict]:
    report = json.loads((cache / "complete.json").read_text())
    records = []
    for row in report["metadata"]:
        path = cache / row["file"]
        if sha256(path) != report["files"][row["file"]]:
            raise ValueError(f"teacher-cache record changed: {path}")
        records.append(torch.load(path, map_location="cpu", weights_only=False))
    return records, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(ARMS))
    parser.add_argument("--model", default=str(ROOT / "restores/r34"))
    parser.add_argument("--cache", type=Path, default=ROOT / "teacher-cache")
    parser.add_argument("--keep-ids", type=Path, default=Path("checkpoints/r34/artifacts/mlp4_v24k.ptz.keep_ids.json"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-train-records", type=int, default=256)
    parser.add_argument("--max-validation-records", type=int, default=64)
    parser.add_argument("--validation-every", type=int, default=7)
    parser.add_argument("--seed", type=int, default=3703)
    args = parser.parse_args()
    arm = ARMS[args.arm]
    output = args.out or ROOT / "adapters" / args.arm
    records, cache_report = load_records(args.cache)
    train = [row for row in records if row["split"] == "train"]
    held = [row for row in records if row["split"] == "validation"]
    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(held)
    train, held = train[: args.max_train_records], held[: args.max_validation_records]
    if len(train) < 96 or len(held) < 8:
        raise SystemExit(f"unsafe HART population: {len(train)} train / {len(held)} validation records")
    contract = {
        "format": "eaimath-r37-training-contract-v2",
        "arm": args.arm, "arm_config": arm, "model": args.model,
        "cache_sha256": sha256(args.cache / "complete.json"),
        "keep_sha256": sha256(args.keep_ids),
        "train_ids": [row["record_id"] for row in train],
        "validation_ids": [row["record_id"] for row in held],
        "lr": args.lr, "grad_accum": args.grad_accum, "seed": args.seed,
        "validation_every": args.validation_every,
        "trainer_sha256": sha256(Path(__file__)),
        "replay_sha256": sha256(Path("src/eaimath/recurrent37.py")),
    }
    if (output / "training_report.json").exists() and (output / "adapter_model.safetensors").exists():
        report = json.loads((output / "training_report.json").read_text())
        if report.get("contract") != contract:
            raise ValueError("completed Round-37 adapter does not match the requested training contract")
        print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, indent=2))
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    from peft import LoraConfig, get_peft_model

    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    model.config.use_cache = True
    longest = max(records, key=lambda r: len(r["prefix_ids"]) + len(r["window_ids"]))
    parity_ids = torch.cat((longest["prefix_ids"], longest["window_ids"]))
    prefix_audits, chunk = [], int(cache_report["prefix_chunk"])
    for count in sorted({min(4096, len(parity_ids)), len(parity_ids)}):
        audit = audit_prefix_replay(model, parity_ids[:count], args.device,
                                    tuple(longest["gdn_readout_layers"]), chunk=chunk)
        prefix_audits.append(audit)
        chunk = audit["selected_chunk"]
        print(f"[R37 student prefix parity] tokens={count}; chunk={chunk}; PASS", flush=True)
    for record in records:
        record["prefix_chunk"] = chunk
    prepare_dense_lora_dispatch(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(arm["rank"]),
            lora_alpha=int(arm["rank"]),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules(str(arm["scope"])),
            exclude_modules=r".*(visual|mtp).*",
        ),
    )
    if chunk == -1:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        print("[R37 replay] full sequence, no prefix cache; non-reentrant gradient checkpointing; "
              "loss only on selected suffix positions, gradients through full prefix", flush=True)
    named = {name: value for name, value in model.named_parameters() if value.requires_grad}
    parameters = list(named.values())
    if not parameters:
        raise SystemExit("LoRA dispatch produced no trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    groups = [train[start : start + args.grad_accum] for start in range(0, len(train), args.grad_accum)]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(len(groups), 1))
    keep = torch.tensor(json.loads(args.keep_ids.read_text()), dtype=torch.long, device=args.device)
    state_root = ROOT / "train-state" / args.arm
    state_root.mkdir(parents=True, exist_ok=True)
    state_path = state_root / "resume.pt"
    contract_path = state_root / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Round-37 training contract changed")
    atomic_json(contract_path, contract)
    start_group = 0
    metrics = []
    baseline = validate(model, held, keep, arm, args.device)
    print(f"[R37 {args.arm}] step 0/{len(groups)}; val={baseline['total']:.6f}", flush=True)
    best = baseline["total"]
    best_step = 0
    best_state = {name: value.detach().cpu().clone() for name, value in named.items()}
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["contract"] != contract:
            raise ValueError("Round-37 training resume contract changed")
        with torch.no_grad():
            for name, value in named.items():
                value.copy_(saved["model"][name].to(value.device, value.dtype))
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(args.device)
        scheduler.load_state_dict(saved["scheduler"])
        start_group = saved["next_group"]
        metrics = saved["metrics"]
        best = saved["best"]
        best_step = saved["best_step"]
        best_state = saved["best_state"]
        print(f"[R37 {args.arm}] resumed at optimizer group {start_group}/{len(groups)}", flush=True)
    model.train()
    started = time.time()
    for group_index in range(start_group, len(groups)):
        optimizer.zero_grad(set_to_none=True)
        details = []
        for record in groups[group_index]:
            loss, detail = record_loss(model, record, keep, arm, args.device)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite Round-37 training loss")
            (loss / len(groups[group_index])).backward()
            details.append({"loss": float(loss.detach()), **detail})
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        if not torch.isfinite(torch.tensor(gradient)):
            raise RuntimeError("non-finite Round-37 adapter gradient; optimizer step not applied")
        optimizer.step()
        scheduler.step()
        step = group_index + 1
        row = {
            "step": step,
            "lr": scheduler.get_last_lr()[0],
            "gradient_norm": gradient,
            "train_total": sum(item["loss"] for item in details) / len(details),
            "train_terms": {key: sum(d[key] for d in details) / len(details)
                            for key in ("kd", "hidden", "state", "loop", "anchor_ce", "anchor_multiplier", "weight_max")},
            "mean_prefix_tokens": sum(item["prefix_tokens"] for item in details) / len(details),
            "mean_window_tokens": sum(item["window_tokens"] for item in details) / len(details),
        }
        if step % args.validation_every == 0 or step == len(groups):
            row["validation"] = validate(model, held, keep, arm, args.device)
            if row["validation"]["total"] < best:
                best = row["validation"]["total"]
                best_step = step
                best_state = {name: value.detach().cpu().clone() for name, value in named.items()}
            print(f"[R37 {args.arm}] step {step}/{len(groups)}; val={row['validation']['total']:.6f}", flush=True)
        else:
            print(f"[R37 {args.arm}] step {step}/{len(groups)}; train={row['train_total']:.6f}", flush=True)
        metrics.append(row)
        saved = {
            "contract": contract,
            "next_group": step,
            "model": {name: value.detach().cpu() for name, value in named.items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": metrics,
            "best": best,
            "best_step": best_step,
            "best_state": best_state,
        }
        temporary = state_path.with_suffix(".partial")
        torch.save(saved, temporary)
        temporary.replace(state_path)
    if best_state is None:
        raise RuntimeError("no validated HART checkpoint was selected")
    with torch.no_grad():
        for name, value in named.items():
            value.copy_(best_state[name].to(value.device, value.dtype))
            value.data = value.data.to(torch.bfloat16)
    stored_validation = validate(model, held, keep, arm, args.device)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    merge_effect = merge_for_validation(model)
    merged_validation = validate(model, held, keep, arm, args.device)
    report = {
        "format": "eaimath-r37-hart-adapter-v2",
        "contract": contract,
        "prefix_audits": prefix_audits,
        "prefix_chunk": chunk,
        "initial_validation": baseline,
        "stored_bf16_validation": stored_validation,
        "merged_bf16_validation": merged_validation,
        "merge_effect": merge_effect,
        "improved_validation": best_step > 0 and best < baseline["total"],
        "validation_delta": best - baseline["total"],
        "split_regions": {split: {region: sum(r["region"] == region for r in population)
                                   for region in sorted({r["region"] for r in population})}
                          for split, population in (("train", train), ("validation", held))},
        "arm": args.arm,
        "arm_config": arm,
        "model": args.model,
        "cache": str(args.cache),
        "cache_records": cache_report["records"],
        "training_records": len(train),
        "validation_records": len(held),
        "optimizer_steps": len(groups),
        "selected_step": best_step,
        "selected_validation": best,
        "learning_rate": args.lr,
        "trainable_parameters": sum(value.numel() for value in parameters),
        "adapter_tensor_bytes": sum(value.numel() * 2 for value in parameters),
        "elapsed_seconds_this_invocation": round(time.time() - started, 1),
        "metrics": metrics,
    }
    report_path = output / "training_report.json"
    atomic_json(report_path, report)
    report["adapter_disk_bytes"] = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    atomic_json(report_path, report)
    state_path.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in report.items() if key != "metrics"}, indent=2))


if __name__ == "__main__":
    main()
