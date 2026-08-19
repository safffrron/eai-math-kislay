#!/usr/bin/env python3
"""Build physical dual-codebook W4 GDN artifacts with scale-sign selectors."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from eaimath.artifact import load_artifact, save_artifact, unpack_gptq_entry
from eaimath.model import load_model
from eaimath.pack import pack_adaptive_codebook, state_dict_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sensitivity-cache", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--activation-out", type=Path, required=True)
    parser.add_argument("--weight-out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--zlib-level", type=int, default=6)
    return parser.parse_args()


def weighted_mse(
    target: torch.Tensor, restored: torch.Tensor, importance: torch.Tensor | None
) -> float:
    error = (target.detach().float() - restored.detach().float()).square()
    if importance is not None:
        weights = importance.to(device=error.device, dtype=torch.float32)
        weights = weights / weights.mean().clamp_min(1e-12)
        error = error * weights.reshape(1, -1)
    return float(error.mean())


def build_variant(
    *,
    mode: str,
    output: Path,
    args: argparse.Namespace,
    model_state: dict[str, torch.Tensor],
    moments: dict[str, torch.Tensor],
) -> dict:
    payload = load_artifact(args.base_artifact)
    rows = {}
    baseline_sse = 0.0
    adaptive_sse = 0.0
    total_weights = 0
    replaced = 0
    for name, old_entry in payload["state_dict"].items():
        if "linear_attn" not in name or old_entry.get("kind") != "gptq_codes":
            continue
        if int(old_entry.get("bits", -1)) != 4 or name not in model_state:
            continue
        module_name = name.removesuffix(".weight")
        importance = moments.get(module_name) if mode == "activation" else None
        if mode == "activation" and importance is None:
            raise SystemExit(f"activation cache is missing {module_name}")
        target = model_state[name].detach()
        old = unpack_gptq_entry(old_entry).to(device=target.device, dtype=target.dtype)
        old_mse = weighted_mse(target, old, importance)
        entry, report = pack_adaptive_codebook(
            target,
            bits=4,
            group_size=128,
            importance=importance,
            codebook_count=2,
            iterations=args.iterations,
        )
        payload["state_dict"][name] = entry
        count = int(target.numel())
        baseline_sse += old_mse * count
        adaptive_sse += float(report["weighted_mse"]) * count
        total_weights += count
        replaced += 1
        rows[name] = {"baseline_mse": old_mse, **report}
        print(
            f"[aaac:{mode}] {replaced}: {name}; baseline={old_mse:.6g}; "
            f"adaptive={report['weighted_mse']:.6g}; selector1={report['selector_one_groups']}",
            flush=True,
        )
    if replaced < 20:
        raise SystemExit(f"AAAC replaced only {replaced} W4 GDN tensors")
    baseline_mse = baseline_sse / max(total_weights, 1)
    new_mse = adaptive_sse / max(total_weights, 1)
    payload["recipe"] = f"{payload.get('recipe')}+aaac-gdn-{mode}"
    payload["report"].update(
        {
            "refinement": "dual_adaptive_codebook_v1",
            "refinement_mode": mode,
            "refinement_tensors": replaced,
            "refinement_weights": total_weights,
            "refinement_iterations": args.iterations,
            "refinement_baseline_mse": baseline_mse,
            "refinement_adaptive_mse": new_mse,
            "refinement_mse_reduction": 1.0 - new_mse / max(baseline_mse, 1e-30),
            "refinement_tensor_reports": rows,
            "tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(payload, output, lossless_codec="zlib", zlib_level=args.zlib_level)
    shutil.copy(args.keep_ids, output.with_suffix(output.suffix + ".keep_ids.json"))
    combined = {
        **report,
        "recipe": payload["recipe"],
        "refinement_tensor_reports": rows,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(combined, indent=2) + "\n")
    print(
        f"AAAC {mode}: tensors={replaced}; baseline={baseline_mse:.8g}; "
        f"adaptive={new_mse:.8g}; reduction={1 - new_mse / max(baseline_mse, 1e-30):.4%}; "
        f"disk={report['disk_bytes']:,}",
        flush=True,
    )
    return combined


def main() -> None:
    args = parse_args()
    if args.activation_out == args.weight_out:
        raise SystemExit("AAAC outputs must be distinct")
    if args.activation_out.exists() or args.weight_out.exists():
        raise SystemExit("refusing to overwrite an existing AAAC artifact")
    cache = torch.load(args.sensitivity_cache, map_location="cpu", weights_only=False)
    moments = cache.get("second_moments")
    if not isinstance(moments, dict) or not moments:
        raise SystemExit("sensitivity cache has no input second moments")
    started = time.time()
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    state = model.state_dict()
    activation = build_variant(
        mode="activation", output=args.activation_out, args=args, model_state=state, moments=moments
    )
    weight = build_variant(
        mode="weight", output=args.weight_out, args=args, model_state=state, moments=moments
    )
    print(
        json.dumps(
            {
                "format": "eaimath-aaac-family-v1",
                "elapsed_seconds": round(time.time() - started, 1),
                "activation": {
                    key: activation[key] for key in ("disk_bytes", "refinement_mse_reduction")
                },
                "weight": {key: weight[key] for key in ("disk_bytes", "refinement_mse_reduction")},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
