#!/usr/bin/env python3
"""Cache BF16 teacher distributions and downstream states on true late windows."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from eaimath.frontier37 import (
    GDN_READOUT_LAYERS,
    HIDDEN_LAYERS,
    ROOT,
    SOURCE,
    atomic_json,
    evenly_spaced,
    gdn_readout_modules,
    sha256,
)
from eaimath.model import load_model


def prefill(model, ids: torch.Tensor, device: str, chunk: int = 2048):
    cache = None
    with torch.inference_mode():
        for start in range(0, len(ids), chunk):
            stop = min(len(ids), start + chunk)
            kwargs = {
                "input_ids": ids[start:stop].long().to(device)[None],
                "attention_mask": torch.ones(1, stop, dtype=torch.long, device=device),
                "past_key_values": cache,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            outputs = model(**kwargs)
            cache = outputs.past_key_values
            if cache is None:
                raise RuntimeError("Qwen3.5 did not return its recurrent/KV cache")
    return cache


def teacher_record(model, record: dict, keep: torch.Tensor, mapping: torch.Tensor, device: str) -> dict:
    full = record["full_ids"].long()
    start, stop = int(record["window_start"]), int(record["window_stop"])
    window = full[start:stop]
    if len(window) < 4:
        raise ValueError("critical teacher window is too short")
    cache = prefill(model, full[:start], device)
    candidate = set(evenly_spaced(len(window) - 1, 96))
    candidate.update(offset - 1 for offset in record["repeat_offsets"] if 1 <= offset < len(window))
    positions = torch.tensor(sorted(index for index in candidate if 0 <= index < len(window) - 1), dtype=torch.long)
    labels_global = window[positions + 1]
    labels_local = mapping.index_select(0, labels_global)
    valid = labels_local >= 0
    positions, labels_global, labels_local = positions[valid], labels_global[valid], labels_local[valid]
    if len(positions) < 16:
        raise ValueError("critical window has fewer than 16 retained-vocabulary targets")
    gdn_readouts = {}
    handles = []
    position_device = positions.to(device)
    for layer, module in gdn_readout_modules(model):
        def capture(_module, inputs, layer_index=layer):
            gdn_readouts[layer_index] = (
                inputs[0][0]
                .index_select(0, position_device)
                .detach()
                .cpu()
                .to(torch.bfloat16)
            )

        handles.append(module.register_forward_pre_hook(capture))
    try:
        with torch.inference_mode():
            outputs = model(
                input_ids=window.to(device)[None],
                attention_mask=torch.ones(1, start + len(window), dtype=torch.long, device=device),
                past_key_values=cache,
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=position_device,
            )
    finally:
        for handle in handles:
            handle.remove()
    if set(gdn_readouts) != set(GDN_READOUT_LAYERS):
        raise RuntimeError("not every Qwen3.5 GDN readout hook fired")
    with torch.inference_mode():
        if outputs.logits.shape[1] != len(positions):
            raise RuntimeError("Transformers ignored tensor-valued logits_to_keep")
        logits = outputs.logits[0].index_select(-1, keep).float()
        probabilities = torch.softmax(logits, dim=-1)
        top_probs, top_local = probabilities.topk(min(128, probabilities.shape[-1]), dim=-1)
        other_prob = (1.0 - top_probs.sum(-1)).clamp_min(0)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
        hidden = [outputs.hidden_states[layer][0, positions.to(device)].cpu().to(torch.bfloat16)
                  for layer in HIDDEN_LAYERS]
    repeat_labels = set(int(offset) for offset in record["repeat_offsets"])
    loop_mask = torch.tensor([int(position) + 1 in repeat_labels for position in positions], dtype=torch.bool)
    progress = (positions.float() + 1) / max(len(window) - 1, 1)
    if record["region"] == "loop":
        onset = record.get("loop_onset")
        response_window_start = start - int(record["response_start"])
        local_onset = max(0, int(onset) - response_window_start) if onset is not None else len(window) // 2
        hazard = positions >= max(0, local_onset - 64)
    elif record["region"] == "truncated_tail":
        hazard = progress >= 0.5
    elif record["region"] == "finished_wrong_tail":
        hazard = progress >= 0.75
    else:
        hazard = torch.zeros_like(positions, dtype=torch.bool)
    return {
        "format": "eaimath-r37-teacher-record-v1",
        "record_id": record["record_id"],
        "example_id": record["example_id"],
        "split": record["split"],
        "correct": record["correct"],
        "finished": record["finished"],
        "region": record["region"],
        "prefix_ids": full[:start].to(torch.int32),
        "window_ids": window.to(torch.int32),
        "positions": positions.to(torch.int32),
        "labels_global": labels_global.to(torch.int32),
        "labels_local": labels_local.to(torch.int32),
        "top_local": top_local.cpu().to(torch.int32),
        "top_probs": top_probs.cpu().to(torch.float16),
        "other_prob": other_prob.cpu().to(torch.float16),
        "teacher_entropy": entropy.cpu().to(torch.float16),
        "hidden_layers": list(HIDDEN_LAYERS),
        "teacher_hidden": hidden,
        "gdn_readout_layers": list(GDN_READOUT_LAYERS),
        "teacher_gdn_readouts": [gdn_readouts[layer] for layer in GDN_READOUT_LAYERS],
        "loop_mask": loop_mask,
        "hazard_mask": hazard.cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=Path("data/r37/windows.pt"))
    parser.add_argument("--keep-ids", type=Path, default=Path(str(Path("checkpoints/r34/artifacts/mlp4_v24k.ptz")) + ".keep_ids.json"))
    parser.add_argument("--out", type=Path, default=ROOT / "teacher-cache")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    contract = {
        "format": "eaimath-r37-teacher-contract-v1",
        "source": str(SOURCE),
        "windows_sha256": sha256(args.windows),
        "keep_ids_sha256": sha256(args.keep_ids),
        "hidden_layers": list(HIDDEN_LAYERS),
        "gdn_readout_layers": list(GDN_READOUT_LAYERS),
        "top_k": 128,
        "prefix_mode": "native-cache-detached-2048",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    contract_path = args.out / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Round-37 teacher-cache contract changed")
    atomic_json(contract_path, contract)
    payload = torch.load(args.windows, map_location="cpu", weights_only=False)
    if payload.get("format") != "eaimath-r37-windows-v1":
        raise ValueError("unsupported Round-37 windows")
    keep_ids = json.loads(args.keep_ids.read_text())
    model = load_model(str(SOURCE), dtype="bfloat16", device=args.device, multimodal=True)
    model.eval()
    model.config.use_cache = True
    text_config = getattr(model.config, "text_config", model.config)
    mapping = torch.full((int(text_config.vocab_size),), -1, dtype=torch.long)
    mapping[torch.tensor(keep_ids, dtype=torch.long)] = torch.arange(len(keep_ids), dtype=torch.long)
    keep = torch.tensor(keep_ids, dtype=torch.long, device=args.device)
    files, metadata = {}, []
    started = time.time()
    for index, record in enumerate(payload["records"]):
        path = args.out / f"record-{index:04d}.pt"
        if path.exists():
            value = torch.load(path, map_location="cpu", weights_only=False)
            if value.get("record_id") != record["record_id"]:
                raise ValueError(f"teacher-cache resume mismatch: {path}")
        else:
            value = teacher_record(model, record, keep, mapping, args.device)
            temporary = path.with_suffix(".partial")
            torch.save(value, temporary)
            temporary.replace(path)
        files[path.name] = sha256(path)
        metadata.append({"file": path.name, "record_id": value["record_id"], "example_id": value["example_id"],
                         "split": value["split"], "region": value["region"], "positions": len(value["positions"])})
        if (index + 1) % 8 == 0 or index + 1 == len(payload["records"]):
            print(f"[R37 teacher cache] {index+1}/{len(payload['records'])}; elapsed {(time.time()-started)/60:.1f}m", flush=True)
            torch.cuda.empty_cache()
    report = {
        **contract,
        "records": len(metadata),
        "positions": sum(row["positions"] for row in metadata),
        "train_records": sum(row["split"] == "train" for row in metadata),
        "validation_records": sum(row["split"] == "validation" for row in metadata),
        "metadata": metadata,
        "files": files,
        "cache_bytes": sum((args.out / name).stat().st_size for name in files),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    atomic_json(args.out / "complete.json", report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"metadata", "files"}}, indent=2))


if __name__ == "__main__":
    main()
