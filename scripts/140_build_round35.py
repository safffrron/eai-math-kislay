#!/usr/bin/env python3
"""Build frozen-body vocabulary controls or exact-grid official AutoRound arms."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
from pathlib import Path

import torch
from safetensors import safe_open

from eaimath.artifact import load_artifact, save_artifact, unpack_gptq_entry
from eaimath.frontier35 import (AUTO_ROUND_VERSION, BASE, CEILING, EVIDENCE, R13, ROOT,
                                ROUNDING_ARMS, SOURCE, VOCAB_ARMS, atomic_json, body_names,
                                exact_rounding_entry, sha256, text_quantization_view, tree_hash,
                                unpadded_hybrid_quantization_hooks)
from eaimath.pack import pack_rows, state_dict_bytes
from eaimath.quantize import QuantSpec, quantize_dequantize


def source_weight(name: str) -> torch.Tensor:
    index = SOURCE / "model.safetensors.index.json"
    files = ([SOURCE / json.loads(index.read_text())["weight_map"][name]]
             if index.exists() else sorted(SOURCE.glob("*.safetensors")))
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_tensor(name).to(torch.bfloat16)
    raise KeyError(f"source weight absent: {name}")


def vocab(payload: dict, arm: str, device: str) -> dict:
    entries = payload["state_dict"]
    name, = [k for k, v in entries.items() if v["kind"] in {"raw_rows", "quant_rows"}]
    before = tree_hash({k: v for k, v in entries.items() if k != name})
    ids = payload["keep_ids"].tolist()
    bits = 8 if arm.endswith("e8") else 4
    if arm.startswith("v30"):
        old = json.loads(Path(str(R13) + ".keep_ids.json").read_text())
        selected = set(ids)
        for token in old:
            if len(selected) >= 30000:
                break
            selected.add(token)
        if len(selected) != 30000:
            raise ValueError("cannot construct nested 30k vocabulary")
        ids = sorted(selected)
    original = source_weight(name).to(device)
    # Match the R34 source fake-quantization + physical-row-pack construction.
    # Replay its W4 embedding as an exact control before introducing changes.
    replay = quantize_dequantize(original, QuantSpec(".*", 4, 128)).cpu()
    replay_entry = pack_rows(replay, payload["keep_ids"], 4, 128)
    if tree_hash(replay_entry) != tree_hash(entries[name]):
        raise ValueError("R34 embedding replay mismatch; cannot claim a controlled vocabulary ablation")
    del replay, replay_entry
    embedding = quantize_dequantize(original, QuantSpec(".*", bits, 128)).cpu()
    entries[name] = pack_rows(embedding, torch.tensor(ids), bits, 128)
    payload["keep_ids"] = torch.tensor(ids, dtype=torch.int32)
    payload["recipe"] = f"m4l4a8e{bits}"
    after = tree_hash({k: v for k, v in entries.items() if k != name})
    if after != before:
        raise ValueError("vocabulary control changed a nonembedding weight")
    return {"nonembedding_hash_before": before, "nonembedding_hash_after": after,
            "r34_embedding_replay_exact": True, "vocabulary": len(ids), "embedding_bits": bits,
            "predictor_unchanged": True, "nested_extension": arm.startswith("v30")}


def rounding(payload: dict, arm: str, device: str) -> dict:
    from auto_round import AutoRound
    from torch.utils.data import DataLoader
    from eaimath.model import load_model, load_tokenizer
    from eaimath.data import MATH_PROMPT
    if importlib.metadata.version("auto-round") != AUTO_ROUND_VERSION:
        raise ValueError("wrong AutoRound package; use setup_round35.sh")
    names = body_names(payload)
    names_set = set(names)
    model = load_model(str(SOURCE), dtype="bfloat16", device="cpu", multimodal=True)
    tokenizer = load_tokenizer(str(SOURCE))
    # Recreate the original R34 calibration context: full vocabulary W4,
    # attention W8, body initially BF16. Deployment nonbody entries are copied
    # byte-for-byte from R34 afterwards. No artifact-wide re-quantization.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in payload["state_dict"] and name not in names_set:
                entry = payload["state_dict"][name]
                if entry["kind"] in {"quant", "quant_rows"}:
                    parameter.copy_(quantize_dequantize(parameter.to(device), QuantSpec(".*", entry["bits"], 128)).cpu())
    model = text_quantization_view(model)
    hybrid_hooks = unpadded_hybrid_quantization_hooks(model)
    modules = dict(model.named_modules())
    mapping = {name: name[:-7].replace("model.language_model.", "model.", 1) for name in names}
    targets = {name: {"bits": 4, "group_size": 128, "sym": True} for name in mapping.values()}
    if any(not isinstance(modules.get(name), torch.nn.Linear) for name in targets):
        raise ValueError("AutoRound target is not a plain Qwen Linear")
    layer_config = {name: {"bits": 16} for name, m in modules.items() if isinstance(m, torch.nn.Linear)}
    layer_config.update(targets)
    calibration = []
    for row in map(json.loads, Path("data/r35/gold.jsonl").read_text().splitlines()):
        if row["metadata"]["split"] != "train":
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": MATH_PROMPT.format(problem=row["problem"])}],
            tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt + row["completion"], add_special_tokens=False,
                        truncation=True, max_length=2048, return_tensors="pt")["input_ids"]
        if ids.shape[1] >= 2048:
            # Binary float masks survive optimized RTN's input-cache dtype
            # filtering. Our full-attention hook adds causality and preserves
            # the final zero that AutoRound inserts into these masks.
            calibration.append({"input_ids": ids, "attention_mask": torch.ones_like(ids, dtype=torch.float32)})
        if len(calibration) == 128:
            break
    if len(calibration) < 128:
        raise ValueError(f"AutoRound needs 128 train-only 2048-token sequences; found {len(calibration)}")
    loader = DataLoader(calibration, batch_size=None, shuffle=False)
    compressor = AutoRound(
        model=model, tokenizer=tokenizer, scheme="W4A16", layer_config=layer_config,
        dataset=loader, iters=0 if arm == "ar_rtn" else 200, seqlen=2048,
        nsamples=128, batch_size=4, gradient_accumulate_steps=2, seed=3501,
        group_size=128, sym=True, scale_dtype="bf16", enable_torch_compile=False,
        low_gpu_mem_usage=True, low_cpu_mem_usage=False, device_map=0,
        enable_alg_ext=True,
        **({"enable_norm_bias_tuning": False, "enable_quanted_input": True} if arm != "ar_rtn" else {}),
    )
    model, _ = compressor.quantize()
    for handle in hybrid_hooks:
        handle.remove()
    modules = dict(model.named_modules())
    unchanged = tree_hash({k: v for k, v in payload["state_dict"].items() if k not in names_set})
    changed = 0
    for name in names:
        module = modules[mapping[name]]
        if getattr(module, "bits", None) != 4 or getattr(module, "scale", None) is None:
            raise ValueError(f"AutoRound silently skipped required body matrix: {name}")
        entry = exact_rounding_entry(module.weight, module.scale, module.zp)
        changed += int(not torch.equal(unpack_gptq_entry(entry), unpack_gptq_entry(payload["state_dict"][name])))
        payload["state_dict"][name] = entry
    if unchanged != tree_hash({k: v for k, v in payload["state_dict"].items() if k not in names_set}):
        raise ValueError("AutoRound artifact changed a protected nonbody entry")
    del model, compressor
    gc.collect()
    return {"auto_round_version": AUTO_ROUND_VERSION, "iterations": 0 if arm == "ar_rtn" else 200,
            "body_matrices": len(names), "changed_vs_gptq": changed, "exact_capture_error": 0,
            "nonbody_hash": unchanged, "calibration_samples": len(calibration), "seqlen": 2048,
            "calibration_wrapper": "native Qwen3_5ForCausalLM view of identical body/head parameters",
            "calibration_mask": "binary float cache; 2D key validity -> 4D causal at full-attention blocks",
            "calibration_note": "R35 train-only IDs; differs from R34 seed-0 set. RTN vs 200 is the matched learned-rounding contrast."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=VOCAB_ARMS + ROUNDING_ARMS)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    artifact = ROOT / "artifacts" / f"{args.arm}.ptz"
    if artifact.exists():
        raise FileExistsError(artifact)
    payload = load_artifact(BASE)
    body_names(payload)
    audit = vocab(payload, args.arm, args.device) if args.arm in VOCAB_ARMS else rounding(payload, args.arm, args.device)
    # Do not reuse the old tensor-byte report after modifying a payload.
    payload["report"] = {"tensor_bytes": state_dict_bytes(payload["state_dict"]),
                         "gptq_code_capture_error": 0, "r35": audit}
    payload["source"] = {"r34_sha256": sha256(BASE), "r35_arm": args.arm}
    artifact.parent.mkdir(parents=True, exist_ok=True)
    saved = save_artifact(payload, artifact, lossless_codec="zlib", zlib_level=6)
    keep = Path(str(artifact) + ".keep_ids.json")
    atomic_json(keep, payload["keep_ids"].tolist())
    # Reopen the serialized stream, not only the in-memory object.
    reopened = load_artifact(artifact)
    if tree_hash(reopened) != tree_hash(payload):
        raise ValueError("physical serialized payload differs from build")
    charged = artifact.stat().st_size + keep.stat().st_size
    audit.update(arm=args.arm, artifact=str(artifact), sha256=sha256(artifact),
                 keep_sha256=sha256(keep),
                 disk_bytes=saved["disk_bytes"], charged_bytes=charged, margin_bytes=CEILING-charged,
                 ceiling_bytes=CEILING, status="READY" if charged < CEILING else "SIZE_REJECTED")
    atomic_json(EVIDENCE / "physical" / f"{args.arm}.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
