#!/usr/bin/env python3
"""Build one exact Bucket-A butterfly/sparse promotion artifact."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from eaimath.a_promotion import (
    ATTN_RE,
    EMBED_RE,
    EXCLUDED_RE,
    FORMAT,
    GDN_RE,
    MLP_RE,
    PROTECTED_RE,
    pack_scalar_entry,
    pack_sparse_entry,
    save_promotion_artifact,
    tensor_bytes,
    train_butterfly_angles,
)
from eaimath.model import load_model
from eaimath.pack import pack_rows, pack_tensor, unpack_rows, unpack_tensor


KINDS = (
    "scalar_control",
    "butterfly_uniform",
    "butterfly_activation",
    "sparse_magnitude",
    "sparse_activation",
    "hybrid_activation",
)


def component(name: str) -> str:
    if EMBED_RE.search(name):
        return "embed"
    if GDN_RE.search(name):
        return "linear_attn"
    if ATTN_RE.search(name):
        return "full_attn"
    if MLP_RE.search(name):
        return "mlp"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--sensitivity-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--group-size", type=int, default=256)
    parser.add_argument("--outliers", type=int, default=8)
    parser.add_argument("--butterfly-steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2601)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite artifact: {args.out}")
    if args.group_size < 32 or args.group_size & (args.group_size - 1):
        raise SystemExit("--group-size must be a power of two >=32")
    if not 0 < args.outliers < args.group_size:
        raise SystemExit("--outliers must be within the group")

    shared = torch.load(args.shared, map_location="cpu", weights_only=False)
    if shared.get("format") != "eaimath-r26-shared-v1":
        raise SystemExit("invalid Round-26 shared cache")
    keep_ids = shared["keep_ids"].long()
    stored_keep_ids = keep_ids.to(torch.int32)
    predictor = shared["embedding_predictor"]
    sensitivity = torch.load(
        args.sensitivity_cache, map_location="cpu", weights_only=False
    )
    if sensitivity.get("format") != "eaimath-sensitivity-v1":
        raise SystemExit("invalid sensitivity cache")
    second_moments = sensitivity["second_moments"]

    started = time.time()
    model = load_model(
        args.model,
        dtype="bfloat16",
        device_map=None,
        multimodal=True,
    )
    entries: dict[str, dict] = {}
    aliases: dict[str, str] = {}
    seen: dict[int, str] = {}
    component_bytes: dict[str, int] = {}
    component_parameters: dict[str, int] = {}
    butterfly_reports: dict[str, dict] = {}
    max_abs_error = 0.0
    max_rmse = 0.0
    worst_tensor = ""
    sensitivity_hits = 0

    with torch.no_grad():
        state = model.state_dict()
        for index, (name, tensor) in enumerate(state.items(), 1):
            if EXCLUDED_RE.search(name) or not isinstance(tensor, torch.Tensor):
                continue
            pointer = tensor.data_ptr()
            if pointer and pointer in seen:
                aliases[name] = seen[pointer]
                continue
            if pointer:
                seen[pointer] = name
            role = component(name)
            module_name = name.removesuffix(".weight")
            importance = second_moments.get(module_name)
            if importance is not None:
                sensitivity_hits += 1
            original = tensor.detach().cpu().to(torch.bfloat16)
            matrix = tensor.ndim == 2 and name.endswith(".weight")

            if PROTECTED_RE.search(name) or not matrix or role == "other":
                entry = {"kind": "raw", "data": original}
                restored = original
            elif role == "embed":
                entry = pack_rows(original, keep_ids, 8, group_size=256)
                restored = unpack_rows(entry, fill="zero").index_select(0, keep_ids)
                original = original.index_select(0, keep_ids)
            elif role == "full_attn":
                group = 128 if tensor.shape[-1] % 128 == 0 else tensor.shape[-1]
                entry = pack_tensor(original, 3, group_size=group)
                restored = unpack_tensor(entry)
            else:
                scalar_kind = "ternary" if role == "mlp" else "binary"
                group = (
                    args.group_size
                    if tensor.shape[-1] % args.group_size == 0
                    else tensor.shape[-1]
                )
                device_weight = tensor.detach().to(args.device).float()
                angles = None
                butterfly = args.kind.startswith("butterfly") or args.kind.startswith(
                    "hybrid"
                )
                if butterfly:
                    weighted = (
                        args.kind in {"butterfly_activation", "hybrid_activation"}
                    )
                    angles, butterfly_report = train_butterfly_angles(
                        device_weight,
                        kind=scalar_kind,
                        importance=importance if weighted else None,
                        block=group,
                        steps=args.butterfly_steps,
                        seed=args.seed + index,
                    )
                    butterfly_reports[name] = butterfly_report
                if args.kind.startswith("sparse") or args.kind.startswith("hybrid"):
                    weighted = args.kind in {"sparse_activation", "hybrid_activation"}
                    entry, restored = pack_sparse_entry(
                        device_weight,
                        group=group,
                        outliers=args.outliers,
                        importance=importance if weighted else None,
                        angles=angles,
                        block=group,
                    )
                else:
                    entry, restored = pack_scalar_entry(
                        device_weight,
                        kind=scalar_kind,
                        group=group,
                        angles=angles,
                        block=group,
                    )
                restored = restored.cpu()
                del device_weight
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            delta = restored.float() - original.float()
            absolute = float(delta.abs().max()) if delta.numel() else 0.0
            rmse = float(delta.square().mean().sqrt()) if delta.numel() else 0.0
            if absolute > max_abs_error:
                max_abs_error = absolute
                worst_tensor = name
            max_rmse = max(max_rmse, rmse)
            entries[name] = entry
            physical = tensor_bytes(entry)
            component_bytes[role] = component_bytes.get(role, 0) + physical
            component_parameters[role] = component_parameters.get(role, 0) + original.numel()
            if index % 50 == 0:
                print(
                    f"[r26 build] {index}/{len(state)} tensors; {name}; "
                    f"payload={sum(component_bytes.values()):,}",
                    flush=True,
                )

    payload = {
        "format": FORMAT,
        "model": args.model,
        "kind": args.kind,
        "state_dict": entries,
        "aliases": aliases,
        "keep_ids": stored_keep_ids,
        "embedding_predictor": predictor,
        "report": {
            "format": FORMAT,
            "kind": args.kind,
            "group_size": args.group_size,
            "outliers": args.outliers,
            "butterfly_steps": args.butterfly_steps,
            "seed": args.seed,
            "source_shared_sha256": shared["source_sha256"],
            "sensitivity_selection_sha256": sensitivity.get("selection_sha256"),
            "sensitivity_tensors_used": sensitivity_hits,
            "packed_tensors": len(entries),
            "aliases": len(aliases),
            "tensor_bytes": tensor_bytes(
                {
                    "state_dict": entries,
                    "keep_ids": stored_keep_ids,
                    "embedding_predictor": predictor,
                }
            ),
            "component_bytes": component_bytes,
            "component_parameters": component_parameters,
            "max_abs_repack_error": max_abs_error,
            "max_repack_rmse": max_rmse,
            "worst_tensor": worst_tensor,
            "butterfly_modules": len(butterfly_reports),
            "mean_butterfly_heldout_improvement": (
                sum(row["heldout_improvement"] for row in butterfly_reports.values())
                / len(butterfly_reports)
                if butterfly_reports
                else None
            ),
            "elapsed_seconds_before_save": round(time.time() - started, 1),
        },
        "butterfly_reports": butterfly_reports,
    }
    report = save_promotion_artifact(payload, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
