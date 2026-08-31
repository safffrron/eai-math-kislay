#!/usr/bin/env python3
"""Fit physically charged, rank-16 local/paired/late/guarded residuals."""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from eaimath.artifact import load_artifact, unpack_gptq_entry
from eaimath.frontier35 import (BASE, CEILING, EVIDENCE, RESIDUAL_ARMS, ROOT, atomic_json,
                                body_names, peft_merged_weight, reduced_rank_ridge, residual_targets, sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=RESIDUAL_ARMS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    # Reuse the safetensors-only reader; no duplicate full-model allocation.
    spec = importlib.util.spec_from_file_location("r35_build", Path(__file__).with_name("140_build_round35.py"))
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    roots = {role: ROOT / "fields" / role for role in ("teacher", "student")}
    reports = {role: json.loads((p / "complete.json").read_text()) for role, p in roots.items()}
    metas = {role: json.loads((p / "metadata.json").read_text()) for role, p in roots.items()}
    if metas["teacher"] != metas["student"] or reports["teacher"]["trajectory_sha256"] != reports["student"]["trajectory_sha256"]:
        raise ValueError("teacher/student positions are not exactly aligned")
    metadata = metas["student"]
    train = torch.tensor([m["split"] == "train" for m in metadata], device=args.device)
    validation = ~train
    tail = torch.tensor([m["tail"] for m in metadata], device=args.device)
    anchor = torch.tensor([m["anchor"] for m in metadata], device=args.device)
    if int(train.sum()) < 500 or int(validation.sum()) < 100:
        raise ValueError("insufficient independent training/validation positions")
    payload = load_artifact(BASE)
    names = body_names(payload)
    directory = ROOT / "adapters" / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    partial = ROOT / "fit-parts" / args.arm
    partial.mkdir(parents=True, exist_ok=True)
    contract = {"base_sha256": sha256(BASE), "teacher": sha256(roots["teacher"] / "complete.json"),
                "student": sha256(roots["student"] / "complete.json"), "arm": args.arm,
                "rank": 16, "ridge": .01, "strengths": [0, .125, .25, .5, 1.]}
    if (partial / "contract.json").exists() and json.loads((partial / "contract.json").read_text()) != contract:
        raise ValueError("residual fitting contract changed")
    atomic_json(partial / "contract.json", contract)
    weights, audits = {}, []
    started = time.time()
    for i, name in enumerate(names):
        target_name = name[:-7]
        completed = partial / f"module-{i:03d}.pt"
        if completed.exists():
            result = torch.load(completed, map_location="cpu", weights_only=False)
            if result["name"] != name:
                raise ValueError("fit resume module mismatch")
        else:
            fields = {}
            for role in roots:
                file = roots[role] / reports[role]["modules"][target_name]
                if sha256(file) != reports[role]["files"][file.name]:
                    raise ValueError(f"capture corrupted: {file}")
                fields[role] = torch.load(file, map_location="cpu", weights_only=True).to(args.device).float()
            x = fields["student"]
            wf = builder.source_weight(name).to(args.device)
            wq = unpack_gptq_entry(payload["state_dict"][name]).to(args.device)
            teacher_y = torch.nn.functional.linear(fields["teacher"].to(torch.bfloat16), wf).float()
            student_y = torch.nn.functional.linear(x.to(torch.bfloat16), wq).float()
            target, importance = residual_targets(args.arm, x, teacher_y, student_y,
                                                   wf.float()-wq.float(), tail, anchor)
            b, a = reduced_rank_ridge(x[train], target[train], rank=16, weights=importance[train], seed=3501+i)
            a = a.to(torch.bfloat16)
            validation_x, validation_target = x[validation], target[validation]
            validation_w = importance[validation]
            reference = float((validation_target.square().mean(1)*validation_w).mean())
            options = []
            best = None
            for strength in contract["strengths"]:
                trial_b = (b*strength).to(torch.bfloat16)
                # Match PEFT's default FP32 factor load and safe BF16 merge.
                merged = peft_merged_weight(wq, a, trial_b)
                changed = merged.float()-wq.float()
                predicted = validation_x @ changed.T
                loss = float(((predicted-validation_target).square().mean(1)*validation_w).mean())
                anchor_val = anchor[validation]
                drift = float(predicted[anchor_val].square().mean()) if bool(anchor_val.any()) else None
                options.append({"strength": strength, "validation_mse": loss, "anchor_drift_mse": drift})
                if best is None or loss < best["loss"]:
                    best = {"loss": loss, "b": trial_b.cpu(), "strength": strength,
                            "changed_weights": int(torch.count_nonzero(changed)),
                            "relative_delta": float(changed.norm()/wq.float().norm().clamp_min(1e-8))}
            result = {"name": name, "a": a.cpu(), "b": best["b"], "audit": {
                "module": target_name, "strength": best["strength"], "validation_baseline": reference,
                "validation_selected": best["loss"], "relative_reduction": 1-best["loss"]/max(reference,1e-20),
                "changed_weights": best["changed_weights"], "relative_delta": best["relative_delta"], "options": options}}
            tmp = completed.with_suffix(".partial")
            torch.save(result, tmp)
            tmp.replace(completed)
            del fields, wf, wq, x, teacher_y, student_y, target, b, a, merged, predicted, changed
        key = f"base_model.model.{target_name}"
        weights[key + ".lora_A.weight"] = result["a"].contiguous()
        weights[key + ".lora_B.weight"] = result["b"].contiguous()
        audits.append(result["audit"])
        if (i+1) % 8 == 0 or i+1 == len(names):
            print(f"[R35 {args.arm}] fitted {i+1}/{len(names)} matrices; elapsed {(time.time()-started)/60:.1f}m", flush=True)
    tmp = directory / "adapter_model.partial"
    save_file(weights, str(tmp), metadata={"format": "pt"})
    tmp.replace(directory / "adapter_model.safetensors")
    # Standard PEFT representation; zero-strength modules are honestly kept
    # and charged, allowing an exactly matched rank/capacity comparison.
    from peft import LoraConfig
    config = LoraConfig(r=16, lora_alpha=16, lora_dropout=0., bias="none",
                        target_modules=[n[:-7] for n in names], inference_mode=True)
    config.base_model_name_or_path = "Qwen/Qwen3.5-4B"
    config.save_pretrained(directory)
    charged = BASE.stat().st_size + Path(str(BASE)+".keep_ids.json").stat().st_size
    charged += sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    report = {**contract, "format": "eaimath-r35-residual-fit-v1", "adapter": str(directory),
              "charged_bytes": charged, "ceiling_bytes": CEILING, "margin_bytes": CEILING-charged,
              "status": "READY" if charged < CEILING else "SIZE_REJECTED", "modules": audits,
              "active_modules": sum(a["strength"] > 0 for a in audits),
              "changed_weights": sum(a["changed_weights"] for a in audits),
              "train_positions": int(train.sum()), "validation_positions": int(validation.sum()),
              "train_anchor_positions": int((train & anchor).sum()), "train_tail_positions": int((train & tail).sum()),
              "elapsed_seconds": time.time()-started,
              "adapter_sha256": sha256(directory / "adapter_model.safetensors"),
              "adapter_files_sha256": {str(p.relative_to(directory)): sha256(p) for p in directory.rglob("*") if p.is_file()},
              "keep_sha256": sha256(Path(str(BASE)+".keep_ids.json"))}
    atomic_json(EVIDENCE / "physical" / f"{args.arm}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "modules"}, indent=2))


if __name__ == "__main__":
    main()
