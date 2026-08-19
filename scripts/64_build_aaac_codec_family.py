#!/usr/bin/env python3
"""Fit AAAC once, then build full-codec and component-pair physical artifacts."""

from __future__ import annotations

import argparse
import gc
import json
import math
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
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--zlib-level", type=int, default=6)
    parser.add_argument("--lzma-preset", type=int, choices=range(0, 10), default=6)
    return parser.parse_args()


def family(name: str) -> str | None:
    if ".linear_attn.in_proj_qkv.weight" in name:
        return "qkv"
    if ".linear_attn.in_proj_z.weight" in name:
        return "z"
    if ".linear_attn.out_proj.weight" in name:
        return "out"
    return None


def weighted_mse(
    target: torch.Tensor, restored: torch.Tensor, importance: torch.Tensor | None
) -> float:
    error = (target.detach().float() - restored.detach().float()).square()
    if importance is not None:
        weights = importance.to(device=error.device, dtype=torch.float32)
        weights = weights / weights.mean().clamp_min(1e-12)
        error = error * weights.reshape(1, -1)
    return float(error.mean())


def fit_entries(
    *,
    mode: str,
    base: dict,
    model_state: dict[str, torch.Tensor],
    moments: dict[str, torch.Tensor],
    iterations: int,
) -> tuple[dict[str, dict], dict[str, dict]]:
    replacements, rows = {}, {}
    for name, old_entry in base["state_dict"].items():
        role = family(name)
        if role is None or old_entry.get("kind") != "gptq_codes":
            continue
        if int(old_entry.get("bits", -1)) != 4 or name not in model_state:
            continue
        module_name = name.removesuffix(".weight")
        importance = moments.get(module_name) if mode == "activation" else None
        if mode == "activation" and importance is None:
            raise SystemExit(f"activation cache is missing {module_name}")
        target = model_state[name].detach()
        old = unpack_gptq_entry(old_entry).to(device=target.device, dtype=target.dtype)
        baseline = weighted_mse(target, old, importance)
        entry, report = pack_adaptive_codebook(
            target,
            bits=4,
            group_size=128,
            importance=importance,
            codebook_count=2,
            iterations=iterations,
        )
        replacements[name] = entry
        rows[name] = {"family": role, "baseline_mse": baseline, **report}
        print(
            f"[aaac:{mode}] {len(rows)}/72 {role}: {name}; "
            f"baseline={baseline:.6g}; adaptive={report['weighted_mse']:.6g}",
            flush=True,
        )
    counts = {
        role: sum(row["family"] == role for row in rows.values()) for role in ("qkv", "z", "out")
    }
    if counts != {"qkv": 24, "z": 24, "out": 24}:
        raise SystemExit(f"unexpected W4 GDN family counts: {counts}")
    return replacements, rows


def build_candidate(
    *,
    tag: str,
    mode: str,
    selected_families: set[str],
    codec: str,
    replacements: dict[str, dict],
    rows: dict[str, dict],
    args: argparse.Namespace,
) -> dict:
    output = args.out_dir / f"{tag}.ptc"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    payload = load_artifact(args.base_artifact)
    selected = [name for name, row in rows.items() if row["family"] in selected_families]
    for name in selected:
        payload["state_dict"][name] = replacements[name]
    total_weights = sum(math.prod(payload["state_dict"][name]["shape"]) for name in selected)
    baseline_sse = sum(
        float(rows[name]["baseline_mse"]) * math.prod(payload["state_dict"][name]["shape"])
        for name in selected
    )
    adaptive_sse = sum(
        float(rows[name]["weighted_mse"]) * math.prod(payload["state_dict"][name]["shape"])
        for name in selected
    )
    baseline_mse = baseline_sse / max(total_weights, 1)
    adaptive_mse = adaptive_sse / max(total_weights, 1)
    payload["recipe"] = (
        f"{payload.get('recipe')}+aaac-{mode}-{'_'.join(sorted(selected_families))}-{codec}"
    )
    selected_rows = {name: rows[name] for name in selected}
    payload["report"].update(
        {
            "refinement": "aaac_codec_selection_v1",
            "refinement_tag": tag,
            "refinement_mode": mode,
            "refinement_families": sorted(selected_families),
            "refinement_tensors": len(selected),
            "refinement_weights": total_weights,
            "refinement_iterations": args.iterations,
            "refinement_baseline_mse": baseline_mse,
            "refinement_adaptive_mse": adaptive_mse,
            "refinement_mse_reduction": 1 - adaptive_mse / max(baseline_mse, 1e-30),
            "refinement_tensor_reports": selected_rows,
            "tensor_bytes": state_dict_bytes(payload["state_dict"]),
        }
    )
    report = save_artifact(
        payload,
        output,
        lossless_codec=codec,
        zlib_level=args.zlib_level,
        lzma_preset=args.lzma_preset,
    )
    shutil.copy(args.keep_ids, output.with_suffix(output.suffix + ".keep_ids.json"))
    combined = {
        **report,
        "recipe": payload["recipe"],
        "refinement_tensor_reports": selected_rows,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(combined, indent=2) + "\n")
    print(
        f"{tag}: {mode} families={sorted(selected_families)} codec={codec}; "
        f"tensors={len(selected)}; MSE reduction={combined['refinement_mse_reduction']:.4%}; "
        f"disk={report['disk_bytes']:,}",
        flush=True,
    )
    del payload
    gc.collect()
    return combined


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    expected = (
        "aaac_act_full_lzma",
        "aaac_weight_full_lzma",
        "aaac_act_qkv_z_zlib",
        "aaac_act_qkv_out_zlib",
        "aaac_act_z_out_zlib",
    )
    if any((args.out_dir / f"{tag}.ptc").exists() for tag in expected):
        raise SystemExit("refusing to overwrite an existing Round-22 AAAC family")
    cache = torch.load(args.sensitivity_cache, map_location="cpu", weights_only=False)
    moments = cache.get("second_moments")
    if not isinstance(moments, dict) or not moments:
        raise SystemExit("sensitivity cache has no input second moments")
    started = time.time()
    base = load_artifact(args.base_artifact)
    model = load_model(args.model, dtype="bfloat16", device=args.device, multimodal=True)
    state = model.state_dict()
    activation_entries, activation_rows = fit_entries(
        mode="activation", base=base, model_state=state, moments=moments, iterations=args.iterations
    )
    weight_entries, weight_rows = fit_entries(
        mode="weight", base=base, model_state=state, moments=moments, iterations=args.iterations
    )
    del base
    specifications = (
        (
            "aaac_act_full_lzma",
            "activation",
            {"qkv", "z", "out"},
            "lzma",
            activation_entries,
            activation_rows,
        ),
        (
            "aaac_weight_full_lzma",
            "weight",
            {"qkv", "z", "out"},
            "lzma",
            weight_entries,
            weight_rows,
        ),
        (
            "aaac_act_qkv_z_zlib",
            "activation",
            {"qkv", "z"},
            "zlib",
            activation_entries,
            activation_rows,
        ),
        (
            "aaac_act_qkv_out_zlib",
            "activation",
            {"qkv", "out"},
            "zlib",
            activation_entries,
            activation_rows,
        ),
        (
            "aaac_act_z_out_zlib",
            "activation",
            {"z", "out"},
            "zlib",
            activation_entries,
            activation_rows,
        ),
    )
    reports = {}
    for tag, mode, families, codec, replacements, rows in specifications:
        reports[tag] = build_candidate(
            tag=tag,
            mode=mode,
            selected_families=families,
            codec=codec,
            replacements=replacements,
            rows=rows,
            args=args,
        )
    print(
        json.dumps(
            {
                "format": "eaimath-r22-aaac-family-v1",
                "elapsed_seconds": round(time.time() - started, 1),
                "artifacts": {
                    tag: {
                        "disk_bytes": report["disk_bytes"],
                        "codec": report["lossless_codec"],
                        "mse_reduction": report["refinement_mse_reduction"],
                    }
                    for tag, report in reports.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
