#!/usr/bin/env python3
"""Restore a GSQ run to ordinary BF16 and audit its Bucket-A representation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import GenerationConfig

from eaimath.artifact import read_trace_corpus
from eaimath.embedding_predictor import fit_token_predictor, predict_token_rows
from eaimath.model import load_model, load_tokenizer, save_checkpoint
from eaimath.pack import pack_rows, state_dict_bytes, unpack_tensor
from eaimath.vocab import build_keep_set, token_frequencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsq-source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--kind", choices=("2bit", "ternary", "binary"), required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--vocab-size", type=int, default=30_000)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--predictor-device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", default=None)
    return parser.parse_args()


def projected_body_bytes(run_dir: Path, kind: str) -> tuple[int, dict[str, int]]:
    """Count tensor payloads, replacing GSQ's 4-bit container by target codes."""
    tensors: dict[str, tuple[tuple[int, ...], int]] = {}
    weight_shapes: dict[str, list[int]] = {}
    for path in sorted(run_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                item = (tuple(tensor.shape), tensor.numel() * tensor.element_size())
                if name in tensors and tensors[name] != item:
                    raise RuntimeError(f"conflicting duplicate GSQ tensor {name}")
                tensors[name] = item
                if name.endswith(".weight_shape"):
                    weight_shapes[name] = [int(value) for value in tensor.reshape(-1).tolist()]
    packed = [name for name in tensors if name.endswith(".weight_packed")]
    if not packed:
        raise RuntimeError(f"no packed weights found in {run_dir}")
    projected_codes = 0
    replaced_container = 0
    for name in packed:
        base = name.removesuffix(".weight_packed")
        shape_name = base + ".weight_shape"
        with_shape = weight_shapes.get(shape_name)
        if with_shape is None:
            raise RuntimeError(f"missing shape for {base}")
        count = math.prod(int(value) for value in with_shape)
        if kind == "binary":
            code_bytes = (count + 7) // 8
        elif kind == "ternary":
            code_bytes = (count + 4) // 5
        else:
            code_bytes = (count * 2 + 7) // 8
        projected_codes += code_bytes
        replaced_container += tensors[name][1]
    exact_other = sum(size for name, (_shape, size) in tensors.items() if name not in packed)
    return projected_codes + exact_other, {
        "packed_tensors": len(packed),
        "projected_code_bytes": projected_codes,
        "gsq_container_bytes_replaced": replaced_container,
        "exact_scale_shape_and_protected_bytes": exact_other,
    }


def copy_layer(source: torch.nn.Module, target: torch.nn.Module, index: int) -> None:
    source_state = source.state_dict()
    target_state = target.state_dict()
    missing = [name for name in target_state if name not in source_state]
    if missing:
        raise RuntimeError(f"layer {index} missing GSQ tensors: {missing[:8]}")
    with torch.no_grad():
        for name, tensor in target_state.items():
            value = source_state[name]
            if value.device.type == "meta":
                raise RuntimeError(f"layer {index} tensor remained meta: {name}")
            tensor.copy_(value.to(device=tensor.device, dtype=tensor.dtype))


def main() -> None:
    args = parse_args()
    progress = json.loads((args.run_dir / "progress.json").read_text())
    if int(progress.get("last_completed_layer", -1)) != 31:
        raise SystemExit(f"GSQ run is incomplete: {progress}")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.out}")

    sys.path.insert(0, str(args.gsq_source.resolve()))
    from src.models.qwen35 import Qwen35Wrapper  # noqa: PLC0415

    tokenizer = load_tokenizer(args.model, args.cache_dir)
    wrapper = Qwen35Wrapper(args.model, tokenizer, 1, 1024, "cuda", "bfloat16")
    wrapper.save_dir = str(args.run_dir)
    wrapper.groupsize = args.group_size
    wrapper.quantization_config.config_groups.group_0.weights.group_size = args.group_size
    dense = load_model(
        args.model, dtype="bfloat16", device_map=None, cache_dir=args.cache_dir,
        multimodal=True,
    )
    target_layers = dense.model.language_model.layers
    if len(target_layers) != wrapper.num_layers:
        raise RuntimeError(f"layer mismatch: dense={len(target_layers)}, GSQ={wrapper.num_layers}")
    for index, target in enumerate(target_layers):
        wrapper.current_layer_idx = index
        layer_name = f"model.language_model.layers.{index}"
        wrapper.load_from_disc(layer_name)
        copy_layer(wrapper.get_layer_module(index), target, index)
        wrapper.offload_to_meta(layer_name)
        print(f"[gsq-export] restored layer {index + 1}/{len(target_layers)}")

    problems, completions, trace_stats = read_trace_corpus(args.traces)
    all_counts = token_frequencies(problems + completions, tokenizer)
    problem_counts = token_frequencies(problems, tokenizer)
    keep = build_keep_set(all_counts, tokenizer, args.vocab_size, priority_counts=problem_counts)
    keep_ids = torch.tensor(keep["keep_ids"], dtype=torch.int64)
    input_weight = dense.get_input_embeddings().weight
    original = input_weight.detach().cpu()
    predictor, predictor_report = fit_token_predictor(
        original, tokenizer, sample_size=65_536, device=args.predictor_device,
    )
    predicted = predict_token_rows(predictor, tokenizer)
    retained = pack_rows(original, keep_ids, bits=8, group_size=256)
    retained_dense = unpack_tensor({**retained, "kind": "quant"})
    predicted.index_copy_(0, keep_ids, retained_dense)
    with torch.no_grad():
        input_weight.copy_(predicted.to(input_weight.device))
        output = dense.get_output_embeddings()
        if output is not None and output.weight.data_ptr() != input_weight.data_ptr():
            output.weight.copy_(predicted.to(output.weight.device))

    body_bytes, body_report = projected_body_bytes(args.run_dir, args.kind)
    outside_bytes = 0
    seen: set[int] = set()
    for name, parameter in dense.named_parameters():
        if ".layers." in name or "embed_tokens" in name or "lm_head" in name:
            continue
        if "visual" in name or ".mtp." in name:
            continue
        pointer = parameter.data_ptr()
        if pointer and pointer in seen:
            continue
        seen.add(pointer)
        outside_bytes += parameter.numel() * parameter.element_size()
    vocab_tensor_bytes = state_dict_bytes({"retained": retained, "basis": predictor["basis"]})
    projected_bytes = body_bytes + outside_bytes + vocab_tensor_bytes
    report = {
        "format": "eaimath-gsq-a-v1",
        "kind": args.kind,
        "source_commit": "03fc16484c369e3127225615d5e03e8d3a6043e3",
        "run_dir": str(args.run_dir),
        "projected_representation_bytes": projected_bytes,
        "bucket_a_ceiling": 840_000_000,
        "margin_bytes": 840_000_000 - projected_bytes,
        "body_bytes": body_bytes,
        "outside_text_bytes": outside_bytes,
        "vocab_tensor_bytes": vocab_tensor_bytes,
        "body": body_report,
        "vocab": {key: value for key, value in keep.items() if key != "keep_ids"},
        "predictor": predictor_report,
        "traces": trace_stats,
    }
    if args.kind != "2bit" and projected_bytes >= 840_000_000:
        raise SystemExit(f"{args.kind} representation exceeds Bucket A: {projected_bytes:,}")

    save_checkpoint(dense, args.out, source_model=args.model, cache_dir=args.cache_dir)
    torch.save({"predictor": predictor, "retained": retained}, args.out / "gsq_a_sideinfo.pt")
    (args.out / "gsq_a_keep_ids.json").write_text(json.dumps(keep["keep_ids"]))
    (args.out / "gsq_a_report.json").write_text(json.dumps(report, indent=2))
    generation = GenerationConfig.from_pretrained(args.model, trust_remote_code=True)
    generation.suppress_tokens = sorted(set(range(len(tokenizer))) - set(keep["keep_ids"]))
    generation.save_pretrained(args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
