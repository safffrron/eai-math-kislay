#!/usr/bin/env python3
"""Stochastically round a learned correction into frozen physical code grids."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from eaimath.artifact import load_artifact, save_artifact
from eaimath.artifact_refine import component, profile_matches, stochastic_project_entry
from eaimath.model import load_model
from eaimath.pack import state_dict_bytes
from eaimath.peft_compat import prepare_dense_lora_dispatch


def parse_candidate(value: str) -> tuple[str, float, int, str, Path]:
    fields = value.split(":", 4)
    if len(fields) != 5:
        raise argparse.ArgumentTypeError("candidate must be tag:gain:seed:profile:output")
    tag, gain_raw, seed_raw, profile, output = fields
    gain, seed = float(gain_raw), int(seed_raw)
    if not tag or gain <= 0 or profile not in {"all", "attention", "gdn"}:
        raise argparse.ArgumentTypeError(f"invalid candidate: {value}")
    return tag, gain, seed, profile, Path(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--keep-ids", type=Path, required=True)
    parser.add_argument("--candidate", action="append", type=parse_candidate, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--zlib-level", type=int, default=6)
    return parser.parse_args()


def tensor_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def main() -> None:
    args = parse_args()
    from peft import PeftModel

    outputs = [candidate[4] for candidate in args.candidate]
    if len(outputs) != len(set(outputs)):
        raise SystemExit("candidate output paths must be unique")
    if any(path.exists() for path in outputs):
        raise SystemExit("refusing to overwrite an existing candidate artifact")
    started = time.time()
    model = load_model(args.base_model, dtype="bfloat16", device=args.device, multimodal=True)
    prepare_dense_lora_dispatch(model)
    adapted = PeftModel.from_pretrained(model, args.adapter).merge_and_unload(safe_merge=True)
    adapted_state = adapted.state_dict()

    for tag, gain, seed, profile, output in args.candidate:
        payload = load_artifact(args.base_artifact)
        stats: dict[str, dict[str, float | int]] = {}
        for name, entry in payload["state_dict"].items():
            if not profile_matches(name, profile) or name not in adapted_state:
                continue
            if entry.get("kind") not in {"gptq_codes", "quant"}:
                continue
            updated, report = stochastic_project_entry(
                entry, adapted_state[name], gain, tensor_seed(seed, name)
            )
            payload["state_dict"][name] = updated
            family = component(name) or "other"
            group = stats.setdefault(
                family,
                {
                    "tensors": 0,
                    "weights": 0,
                    "changed_codes": 0,
                    "absolute_code_steps": 0,
                    "projection_sse": 0.0,
                },
            )
            count = int(report["weights"])
            group["tensors"] = int(group["tensors"]) + 1
            group["weights"] = int(group["weights"]) + count
            group["changed_codes"] = int(group["changed_codes"]) + int(report["changed_codes"])
            group["absolute_code_steps"] = int(group["absolute_code_steps"]) + int(
                report["absolute_code_steps"]
            )
            group["projection_sse"] = float(group["projection_sse"]) + (
                float(report["projection_rmse"]) ** 2 * count
            )
        total_weights = sum(int(row["weights"]) for row in stats.values())
        total_changed = sum(int(row["changed_codes"]) for row in stats.values())
        total_steps = sum(int(row["absolute_code_steps"]) for row in stats.values())
        for row in stats.values():
            row["changed_fraction"] = int(row["changed_codes"]) / max(int(row["weights"]), 1)
            row["projection_rmse"] = (
                float(row.pop("projection_sse")) / max(int(row["weights"]), 1)
            ) ** 0.5
        payload["recipe"] = f"{payload.get('recipe')}+stochastic-{profile}-g{gain:g}-s{seed}"
        payload["report"].update(
            {
                "refinement": "stochastic_grid_adapter_projection_v1",
                "refinement_tag": tag,
                "refinement_gain": gain,
                "refinement_seed": seed,
                "refinement_profile": profile,
                "refinement_source_adapter": str(args.adapter),
                "refinement_weights": total_weights,
                "refinement_changed_codes": total_changed,
                "refinement_absolute_code_steps": total_steps,
                "refinement_changed_fraction": total_changed / max(total_weights, 1),
                "refinement_components": stats,
                "tensor_bytes": state_dict_bytes(payload["state_dict"]),
            }
        )
        report = save_artifact(payload, output, lossless_codec="zlib", zlib_level=args.zlib_level)
        shutil.copy(args.keep_ids, output.with_suffix(output.suffix + ".keep_ids.json"))
        combined = {
            **report,
            "recipe": payload["recipe"],
            "elapsed_family_seconds": round(time.time() - started, 1),
        }
        output.with_suffix(output.suffix + ".json").write_text(
            json.dumps(combined, indent=2) + "\n"
        )
        print(
            f"{tag}: gain={gain:g} seed={seed} profile={profile}; "
            f"changed={total_changed:,}/{total_weights:,} "
            f"({total_changed / max(total_weights, 1):.6f}); "
            f"steps={total_steps:,}; disk={report['disk_bytes']:,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
