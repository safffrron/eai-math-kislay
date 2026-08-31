#!/usr/bin/env python3
"""Capture paired linear inputs at true head/middle/tail positions.

Prefix context is preserved with Qwen's native recurrent/KV cache. A real
model parity check precedes capture; an unsupported cache uses complete
sequence forwards instead, never an independently restarted tail window.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact
from eaimath.frontier35 import BASE, EVIDENCE, ROOT, SOURCE, atomic_json, body_names, sha256
from eaimath.model import load_model


def forward(model, ids, device, chunked, callback=None):
    cache = None
    output = None
    step = 512 if chunked else len(ids)
    with torch.inference_mode():
        for start in range(0, len(ids), step):
            stop = min(start + step, len(ids))
            if callback:
                callback(start, stop)
            kwargs = {"input_ids": ids[start:stop].long().unsqueeze(0).to(device),
                      "attention_mask": torch.ones(1, stop, device=device, dtype=torch.long),
                      "use_cache": chunked, "logits_to_keep": 1}
            if cache is not None:
                kwargs["past_key_values"] = cache
            output = model(**kwargs)
            if chunked:
                cache = getattr(output, "past_key_values", None)
                if cache is None:
                    raise ValueError("model did not return a recurrent/KV cache")
    logits = output.logits[:, -1].detach().float().cpu()
    del output, cache
    return logits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("teacher", "student"))
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    path = ROOT / "fields" / a.role
    path.mkdir(parents=True, exist_ok=True)
    trajectory_path = Path("data/r35/trajectories.pt")
    trajectory_hash = sha256(trajectory_path)
    if (path / "complete.json").exists():
        report = json.loads((path / "complete.json").read_text())
        if report["trajectory_sha256"] != trajectory_hash:
            raise ValueError("capture snapshot changed")
        for name, digest in report["files"].items():
            if sha256(path / name) != digest:
                raise ValueError(f"capture file changed: {name}")
        return
    records = torch.load(trajectory_path, map_location="cpu", weights_only=False)["records"]
    payload = load_artifact(BASE)
    names = [n[:-7] for n in body_names(payload)]
    del payload
    model_path = SOURCE if a.role == "teacher" else ROOT / "restores/r34"
    model = load_model(str(model_path), dtype="bfloat16", device=a.device, multimodal=True)
    modules = dict(model.named_modules())
    if any(not isinstance(modules.get(n), torch.nn.Linear) for n in names):
        raise ValueError("unexpected paired-capture module layout")
    # Test beyond one chunk; output agreement alone is insufficient, so also
    # test each selected linear's input at the final position.
    probe = records[0]["input_ids"][:1536]
    if len(probe) <= 512:
        raise ValueError("cache parity probe must exceed one chunk")
    probes = {}
    active = {"start": 0, "stop": 0}
    handles = []
    for name in names:
        def hook(_module, inputs, name=name):
            if active["stop"] == len(probe):
                probes[name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1])[-1].float().cpu()
        handles.append(modules[name].register_forward_pre_hook(hook))
    def mark(start, stop):
        active.update(start=start, stop=stop)
    full_logits = forward(model, probe, a.device, False, mark)
    full_fields = dict(probes)
    parity = {}
    try:
        stream_logits = forward(model, probe, a.device, True, mark)
        field_errors = {n: float((probes[n] - full_fields[n]).norm() / full_fields[n].norm().clamp_min(1e-8)) for n in names}
        parity = {"max_input_relative_error": max(field_errors.values()),
                  "logit_relative_error": float((stream_logits-full_logits).norm()/full_logits.norm().clamp_min(1e-8))}
        chunked = parity["max_input_relative_error"] < .02 and parity["logit_relative_error"] < .02
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        parity = {"cache_error": f"{type(exc).__name__}: {exc}"}
        chunked = False
    for handle in handles:
        handle.remove()
    parity.update(mode="native_cached_full_context" if chunked else "complete_sequence_forward", role=a.role)
    print(json.dumps(parity, indent=2), flush=True)
    probes.clear()
    del full_fields, full_logits
    started = time.time()
    all_parts = []
    # Shard at trajectory boundaries so an interruption loses at most 24
    # complete-sequence replays, not the entire teacher/student capture.
    for block_start in range(0, len(records), 24):
        shard = path / f"part-{block_start:04d}.pt"
        marker = shard.with_suffix(".json")
        if shard.exists() and marker.exists():
            check = json.loads(marker.read_text())
            if check["trajectory_sha256"] != trajectory_hash or check["sha256"] != sha256(shard) or check["mode"] != parity["mode"]:
                raise ValueError("paired capture shard changed")
            all_parts.append(shard)
            continue
        inputs_by_name = {n: [] for n in names}
        metadata = []
        current = {"indices": [], "length": 0}
        handles = []
        for name in names:
            def hook(_module, inputs, name=name):
                if not current["indices"]:
                    return
                tensor = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                if len(tensor) != current["length"]:
                    raise ValueError(f"unexpected time dimension in {name}")
                value = tensor[current["indices"]].to(device="cpu", dtype=torch.bfloat16)
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"nonfinite paired input: {name}")
                inputs_by_name[name].append(value)
            handles.append(modules[name].register_forward_pre_hook(hook))
        try:
            for record in records[block_start:block_start+24]:
                def mark_record(start, stop):
                    current.update(indices=[p-start for p in record["positions"] if start <= p < stop], length=stop-start)
                forward(model, record["input_ids"], a.device, chunked, mark_record)
                for region, position in enumerate(record["positions"]):
                    metadata.append({"id": record["id"], "split": record["split"], "origin": record["origin"],
                                     "anchor": record["anchor"], "tail": region == 2, "position": position})
        finally:
            for handle in handles:
                handle.remove()
        fields = {n: torch.cat(parts) for n, parts in inputs_by_name.items()}
        if any(len(x) != len(metadata) for x in fields.values()):
            raise ValueError("capture missed requested positions")
        tmp = shard.with_suffix(".partial")
        torch.save({"inputs": fields, "metadata": metadata}, tmp)
        tmp.replace(shard)
        atomic_json(marker, {"trajectory_sha256": trajectory_hash, "sha256": sha256(shard), "mode": parity["mode"]})
        all_parts.append(shard)
        print(f"[R35 {a.role} capture] {min(block_start+24,len(records))}/{len(records)} full trajectories; elapsed {(time.time()-started)/60:.1f}m", flush=True)
        del fields
        inputs_by_name.clear()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Compact once: the fitter reads a single module at a time instead of
    # rereading multi-GB global caches 168 times.
    joined = {n: [] for n in names}
    metadata = []
    for shard in all_parts:
        part = torch.load(shard, map_location="cpu", weights_only=False)
        metadata.extend(part["metadata"])
        for n in names:
            joined[n].append(part["inputs"][n])
    files, mapping = {}, {}
    for index, name in enumerate(names):
        target = path / f"module-{index:03d}.pt"
        tmp = target.with_suffix(".partial")
        torch.save(torch.cat(joined.pop(name)), tmp)
        tmp.replace(target)
        mapping[name] = target.name
        files[target.name] = sha256(target)
    atomic_json(path / "metadata.json", metadata)
    files["metadata.json"] = sha256(path / "metadata.json")
    report = {"format": "eaimath-r35-fields-v1", "role": a.role, "trajectory_sha256": trajectory_hash,
              "positions": len(metadata), "modules": mapping, "files": files, "parity": parity,
              "elapsed_seconds": time.time()-started}
    atomic_json(path / "complete.json", report)
    atomic_json(EVIDENCE / f"capture-{a.role}.json", report)
    # Exact intermediates only; final per-module caches remain available.
    for shard in all_parts:
        shard.unlink()
        shard.with_suffix(".json").unlink()
    print(f"{a.role} capture complete; compacted and removed reproducible part files", flush=True)


if __name__ == "__main__":
    main()
