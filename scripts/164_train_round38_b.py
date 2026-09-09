#!/usr/bin/env python3
"""Two matched B supervision populations; fixed rank, optimizer and token budget."""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from eaimath.frontier38 import *
from eaimath.model import load_model
from eaimath.peft_compat import prepare_dense_lora_dispatch
from eaimath.frontier37 import target_modules


def record_loss(model, row, device):
    ids = torch.tensor(row["ids"], device=device)[None]
    positions = torch.tensor(row["positions"], device=device)
    labels = torch.tensor(row["targets"], device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0]
    if logits.shape[0] != len(labels):
        raise RuntimeError("Qwen did not honor selected logits")
    keep = getattr(model, "r38_keep", None)
    if keep is not None:
        logits = logits[:, keep]
        labels = torch.searchsorted(keep, labels)
    return F.cross_entropy(logits.float(), labels)


def main():
    from peft import LoraConfig, get_peft_model
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["full_solution", "prefix_repair"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not json.loads((EVIDENCE / "repair-yield.json").read_text())["adequate"]:
        print("B learning skipped: insufficient distinct matched repairs; A is unaffected")
        return
    torch.manual_seed(3806)
    torch.set_num_threads(8)
    model = load_model(str(ROOT / "restores/x_gdn"), device=args.device, multimodal=True)
    prepare_dense_lora_dispatch(model)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=8, lora_dropout=0., bias="none",
                           task_type="CAUSAL_LM", target_modules=target_modules("all"),
                           exclude_modules=r".*(visual|mtp).*"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.r38_keep = torch.tensor(sorted(json.loads(Path(str(XGDN)+".keep_ids.json").read_text())), device=args.device)
    model.train()
    train = read_rows(DATA / f"b_{args.arm}_train.jsonl")
    val = read_rows(DATA / f"b_{args.arm}_val.jsonl")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0., foreach=False)
    history = []
    started = time.time()
    out = ROOT / "adapters" / args.arm
    # Fixed four epochs, no candidate-dependent early stopping. A failed worker
    # restarts this bounded arm, never continues with a different training order.
    for epoch in range(4):
        order = list(range(len(train)))
        random.Random(3807+epoch).shuffle(order)
        losses = []
        for step, index in enumerate(order):
            optimizer.zero_grad(set_to_none=True)
            loss = record_loss(model, train[index], args.device)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite B supervised loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step+1) % 128 == 0:
                print(f"[B {args.arm}] epoch {epoch+1}/4 {step+1}/{len(order)} loss={sum(losses[-128:])/128:.4f}", flush=True)
        model.eval()
        with torch.no_grad():
            vl = sum(float(record_loss(model, r, args.device)) for r in val) / len(val)
        history.append({"epoch": epoch+1, "train_ce": sum(losses)/len(losses), "validation_ce": vl})
        model.train()
        atomic_json(EVIDENCE / f"train_b_{args.arm}.json", {"history": history, "status": "training"})
    model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
    atomic_json(EVIDENCE / f"train_b_{args.arm}.json", {"history": history, "status": "complete",
        "unique_train_problems": len({r['example_id'] for r in train}),
        "unique_val_problems": len({r['example_id'] for r in val}), "optimizer_steps": 4*len(train),
        "supervised_tokens": 4*sum(len(r['targets']) for r in train), "elapsed_seconds": time.time()-started})


if __name__ == "__main__":
    main()
