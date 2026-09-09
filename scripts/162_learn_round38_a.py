#!/usr/bin/env python3
"""Full-model physical A learning, one native four-layer hybrid group at a time."""
import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import torch

from eaimath.frontier38 import *
from eaimath.artifact import EXCLUDED, load_artifact
from eaimath.embedding_predictor import predict_token_rows
from eaimath.model import load_model, load_tokenizer, save_checkpoint
from eaimath.pack import pack_tensor, unpack_tensor
from eaimath.frontier35 import single_sequence_ids


def text_ids(tokenizer, row, max_length):
    from eaimath.answers import answers_match, extract_answer
    solutions = [s for s in row["solutions"] if s and answers_match(extract_answer(s), row["answer"])]
    if not solutions:
        return None
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["problem"] +
                     "\nPlease reason carefully and put the final answer in \\boxed{}."}],
                     tokenize=True, add_generation_prompt=True, enable_thinking=True)
    # Transformers 5.14 may return BatchEncoding. Iterating it yields string
    # keys ("input_ids"), not tokens. Reuse the existing exact-ID normalizer.
    ids = single_sequence_ids(prompt) + single_sequence_ids(
        tokenizer.encode(solutions[0], add_special_tokens=False), allow_empty=True)
    return torch.tensor(ids[:max_length], dtype=torch.long) if len(ids) >= 128 else None


def configure_embeddings(model, shared):
    tokenizer = load_tokenizer(str(SOURCE))
    keep = shared["keep_ids"].long()
    embed = model.get_input_embeddings().weight
    entry = pack_tensor(embed.detach().cpu()[keep], 8, 128)
    predicted = predict_token_rows(shared["embedding_predictor"], tokenizer)
    predicted.index_copy_(0, keep, unpack_tensor(entry))
    with torch.no_grad():
        embed.copy_(predicted.to(embed.device))
        if model.get_output_embeddings().weight.data_ptr() != embed.data_ptr():
            model.get_output_embeddings().weight.copy_(embed)
    return entry


def ordinary(q):
    linear = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None,
                            dtype=torch.bfloat16, device=q.master.device)
    with torch.no_grad():
        linear.weight.copy_(q.quantized())
        if q.bias is not None:
            linear.bias.copy_(q.bias)
    linear.requires_grad_(False)
    return linear


def export(model, entries, shared, embed_entry, destination, detail):
    payload = {"format": FORMAT, "entries": dict(entries), "aliases": {},
               "keep_ids": shared["keep_ids"].int(), "embedding_predictor": shared["embedding_predictor"],
               "training": detail}
    seen = {}
    for name, tensor in model.state_dict().items():
        if EXCLUDED.search(name):
            continue
        ptr = tensor.data_ptr()
        if ptr in seen:
            payload["aliases"][name] = seen[ptr]
            continue
        seen[ptr] = name
        if name in entries:
            continue
        if "embed_tokens.weight" in name or name == "lm_head.weight":
            payload["entries"][name] = {"kind": "selected_embeddings", "selected": embed_entry}
        else:
            payload["entries"][name] = pack_tensor(tensor.detach().cpu(), 16)
    atomic_torch(destination, payload)
    report = {**detail, "tensor_bytes": recursive_bytes(payload), "disk_bytes": destination.stat().st_size,
              "ceiling_bytes": A_CEILING, "margin_bytes": A_CEILING-destination.stat().st_size,
              "sha256": sha(destination), "format": FORMAT}
    atomic_json(Path(str(destination)+".json"), report)
    # Size is a scientific rejection, not a failed overnight process.
    print(json.dumps(report, indent=2), flush=True)


def restore(path, out):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == FORMAT
    model = load_model(str(SOURCE), device="cpu", multimodal=True)
    tokenizer = load_tokenizer(str(SOURCE))
    predicted = predict_token_rows(payload["embedding_predictor"], tokenizer)
    targets = model.state_dict()
    restored = set()
    with torch.no_grad():
        for name, entry in payload["entries"].items():
            if entry["kind"] == "selected_embeddings":
                value = predicted.clone()
                value.index_copy_(0, payload["keep_ids"].long(), unpack_tensor(entry["selected"]))
            else:
                value = unpack_entry(entry)
            targets[name].copy_(value)
            restored.add(name)
        for alias, canonical in payload["aliases"].items():
            targets[alias].copy_(targets[canonical])
            restored.add(alias)
    missing = [n for n in targets if not EXCLUDED.search(n) and n not in restored]
    if missing:
        raise RuntimeError(f"missing text tensors: {missing[:5]}")
    save_checkpoint(model, out, source_model=str(SOURCE))
    atomic_json(out / "keep_ids.json", payload["keep_ids"].tolist())
    atomic_json(out / "restore_report.json", {"artifact_sha256": sha(path), "text_tensors": len(restored)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["direct", "progressive", "cold", "restore"])
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--length", type=int, default=1536)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.arm == "restore":
        restore(args.artifact, args.out)
        return
    final_path = ROOT / "artifacts" / f"a_{args.arm}.pt"
    final_report = Path(str(final_path)+".json")
    if final_path.exists() and final_report.exists():
        report = json.loads(final_report.read_text())
        if (report["sha256"] == sha(final_path) and report["steps_per_group_per_stage"] == args.steps
                and report["sequence_length"] == args.length):
            print(f"A {args.arm}: complete artifact verified, no repeated training")
            return
        raise RuntimeError("existing A artifact has a different or damaged contract")
    torch.set_num_threads(8)
    torch.manual_seed(3803)
    started = time.time()
    arm_dir = ROOT / "learning" / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    shared_file = ROOT / "shared.pt"
    shared = torch.load(shared_file, map_location="cpu", weights_only=False)
    tokenizer = load_tokenizer(str(SOURCE))
    train = [text_ids(tokenizer, r, args.length) for r in read_rows(DATA / "a_train512.jsonl")]
    val = [text_ids(tokenizer, r, args.length) for r in read_rows(DATA / "a_val64.jsonl")]
    train, val = [x for x in train if x is not None], [x for x in val if x is not None]
    if len(train) < 256 or len(val) < 32:
        raise RuntimeError(f"not enough answer-verified A traces: {len(train)}/{len(val)}")
    student = load_model(str(SOURCE), device=args.device, multimodal=True)
    student.requires_grad_(False)
    embed_entry = configure_embeddings(student, shared)
    names = [n for n, m in student.named_modules() if eligible(n, m)]
    n_layers = len(language(student).layers)
    assert n_layers == 32 and len(names) == 200, (n_layers, len(names))
    groups = [[n for n in names if start <= int(re.search(r"\.layers\.(\d+)\.", n)[1]) < start+4]
              for start in range(0, n_layers, 4)]
    teacher = None if args.arm == "cold" else load_model(str(SOURCE), device=args.device, multimodal=True)
    if teacher is not None:
        teacher.requires_grad_(False)
    schedule = [SCHEDULES["direct"][-1]] if args.arm == "cold" else SCHEDULES[args.arm]
    detail = {"arm": args.arm, "schedule_levels_mlp_gdn_attn": schedule, "steps_per_group_per_stage": args.steps,
              "unique_train_problems": len(train) if teacher is not None else 0,
              "unique_train_tokens": sum(len(x) for x in train) if teacher is not None else 0,
              "available_train_problems": len(train),
              "unique_val_problems": len(val), "sequence_length": args.length,
              "data_manifest_sha256": sha(DATA / "manifest.json"), "groups": []}
    entries = {}
    for stage, profile in enumerate(schedule):
        # Quantize every block at the new stage before fitting any group.
        for gi, group_names in enumerate(groups):
            prior_path = arm_dir / f"stage{stage-1}_group{gi}.pt"
            prior = torch.load(prior_path, map_location="cpu", weights_only=False) if stage else {}
            done_path = arm_dir / f"stage{stage}_group{gi}.pt"
            done = torch.load(done_path, map_location="cpu", weights_only=False) if done_path.exists() else None
            for name in group_names:
                linear = student.get_submodule(name)
                if done:
                    entry = done["entries"][name]
                    linear.weight.data.copy_(unpack_entry(entry).to(args.device))
                else:
                    master = prior.get("masters", {}).get(name)
                    prior_entry = prior.get("entries", {}).get(name, {})
                    centers = prior_entry.get("centers") if prior_entry.get("levels") == levels_for(name, profile) else None
                    q = make_qlinear(linear, levels_for(name, profile), master=master, centers=centers)
                    entry = q.entry()
                    set_module(student, name, ordinary(q))
                    del q
                entries[name+".weight"] = entry
            del prior, done
        for gi, group_names in enumerate(groups):
            path = arm_dir / f"stage{stage}_group{gi}.pt"
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                detail["groups"].append(saved["report"])
                del saved
                continue
            prior = torch.load(arm_dir / f"stage{stage-1}_group{gi}.pt", map_location="cpu", weights_only=False) if stage else {}
            # First stage latent initialization MUST be the original BF16 source,
            # not the already rounded whole-model working copy.
            for name in group_names:
                linear = student.get_submodule(name)
                source_weight = (teacher.get_submodule(name).weight.detach() if teacher is not None else linear.weight.detach())
                master = prior.get("masters", {}).get(name, source_weight)
                current = entries[name+".weight"]
                q = make_qlinear(linear, levels_for(name, profile), master=master, centers=current["centers"])
                set_module(student, name, q)
            del prior
            report = {"stage": stage, "group": gi, "levels": profile}
            if teacher is not None:
                records = []
                for i, ids in enumerate(train + val[:32]):
                    target = capture_group(teacher, ids.to(args.device), gi*4, gi*4+4)
                    target["student_input"] = capture_group(student, ids.to(args.device), gi*4, gi*4+4, False)["input"]
                    records.append(target)
                    if (i+1) % 128 == 0:
                        print(f"[A {args.arm}] stage {stage+1}/3 group {gi+1}/8: cached {i+1}/{len(train)+32}", flush=True)
                train_records, val_records = records[:len(train)], records[len(train):]
                layers = language(student).layers[gi*4:gi*4+4]
                parameters = [p for n in group_names for p in student.get_submodule(n).parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0., foreach=False)
                with torch.no_grad():
                    report["validation_before"] = sum(float(group_loss(layers, r, args.device)) for r in val_records) / len(val_records)
                order = list(range(len(train_records)))
                random.Random(3804+stage).shuffle(order)
                losses = []
                for step in range(args.steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss = group_loss(layers, train_records[order[step % len(order)]], args.device)
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite hybrid reconstruction loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1.)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                    if (step+1) % 128 == 0:
                        print(f"[A {args.arm}] stage {stage+1}/3 group {gi+1}/8 step {step+1}/{args.steps}: NMSE={sum(losses[-128:])/min(128,len(losses)):.6f}", flush=True)
                with torch.no_grad():
                    report["validation_after"] = sum(float(group_loss(layers, r, args.device)) for r in val_records) / len(val_records)
                report["loss_first32"] = sum(losses[:32])/len(losses[:32])
                report["loss_last32"] = sum(losses[-32:])/len(losses[-32:])
                report["optimizer_steps"] = args.steps
                report["supervised_group_positions"] = sum(len(train[order[i % len(order)]]) for i in range(args.steps))
                del optimizer, records, train_records, val_records, parameters, loss
            masters, learned = {}, {}
            max_error = 0.
            for name in group_names:
                q = student.get_submodule(name)
                if teacher is not None:
                    masters[name] = q.master.detach().cpu()
                learned[name] = q.entry()
                restored = unpack_entry(learned[name]).to(args.device)
                max_error = max(max_error, float((restored - q.quantized().detach()).abs().max()))
                set_module(student, name, ordinary(q))
                entries[name+".weight"] = learned[name]
                del q
            if max_error != 0:
                raise RuntimeError(f"A forward/export mismatch {max_error}")
            report["exact_repack_error"] = max_error
            atomic_torch(path, {"masters": masters, "entries": learned, "report": report})
            detail["groups"].append(report)
            atomic_json(arm_dir / "progress.json", detail)
            del masters, learned
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        detail["elapsed_seconds"] = time.time()-started
        label = (args.arm + "_local" if teacher is not None else args.arm) if stage == len(schedule)-1 else f"{args.arm}_bridge{stage+1}"
        export(student, entries, shared, embed_entry, ROOT / "artifacts" / f"a_{label}.pt", detail)
    if teacher is not None:
        global_path = ROOT / "artifacts" / f"a_{args.arm}.pt"
        if global_path.exists() and Path(str(global_path)+".json").exists():
            print("Completed global codebook artifact retained")
            return
        for name in names:
            set_module(student, name, make_centroid_linear(student.get_submodule(name), entries[name+".weight"]))
        student.train()
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        keep = shared["keep_ids"].long().sort().values.to(args.device)
        parameters = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0., foreach=False)
        losses = []
        import torch.nn.functional as F
        for step in range(256):
            ids = train[step % len(train)].to(args.device)
            # Teacher-forced full-sequence loss; no cached-prefix approximation.
            positions = torch.linspace(max(0,len(ids)//2-1), len(ids)-2, 64, device=args.device).long().unique()
            with torch.no_grad():
                target = teacher(input_ids=ids[None], use_cache=False, logits_to_keep=positions).logits[0][:, keep].float()
                probabilities = target.softmax(-1)
            optimizer.zero_grad(set_to_none=True)
            logits = student(input_ids=ids[None], use_cache=False, logits_to_keep=positions).logits[0][:, keep].float()
            loss = F.kl_div(logits.log_softmax(-1), probabilities, reduction="batchmean")
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite global codebook KL")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step+1) % 64 == 0:
                print(f"[A {args.arm}] global codebook KL {step+1}/256: {sum(losses[-64:])/64:.5f}", flush=True)
        student.gradient_checkpointing_disable()
        for name in names:
            layer = student.get_submodule(name)
            entries[name+".weight"] = layer.entry()
            linear = torch.nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                    dtype=torch.bfloat16, device=args.device)
            with torch.no_grad():
                linear.weight.copy_(unpack_entry(entries[name+".weight"]).to(args.device))
                if layer.bias is not None:
                    linear.bias.copy_(layer.bias)
            linear.requires_grad_(False)
            set_module(student, name, linear)
        detail["global_codebook"] = {"steps": 256, "positions_per_step": 64,
            "first32_kl": sum(losses[:32])/32, "last32_kl": sum(losses[-32:])/32,
            "trainable_centroids": sum(p.numel() for p in parameters),
            "scope": "whole-model codebooks, frozen assignments; teacher forced, not rollout RL"}
        detail["elapsed_seconds"] = time.time()-started
        export(student, entries, shared, embed_entry, global_path, detail)
    print(f"A {args.arm} complete", flush=True)


if __name__ == "__main__":
    main()
