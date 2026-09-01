#!/usr/bin/env python3
"""Build zero-side-information R34/AutoRound architecture grafts."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open

from eaimath.artifact import load_artifact, save_artifact, unpack_gptq_entry
from eaimath.frontier35 import body_names, tree_hash
from eaimath.frontier36 import (AR200, CEILING, CHALLENGERS, EVIDENCE, FIXED_GRAFTS,
                                LEARNED_GRAFTS, R34, ROOT, SOURCE, atomic_json,
                                fixed_choice, layer_index, role, sha256, viterbi_binary)
from eaimath.pack import state_dict_bytes


def source_weight(name: str) -> torch.Tensor:
    index = SOURCE / "model.safetensors.index.json"
    files = ([SOURCE / json.loads(index.read_text())["weight_map"][name]]
             if index.exists() else sorted(SOURCE.glob("*.safetensors")))
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            if name in handle.keys():
                return handle.get_tensor(name).to(torch.bfloat16)
    raise KeyError(name)


def validate_sources():
    base, tuned = load_artifact(R34), load_artifact(AR200)
    names = body_names(base)
    if body_names(tuned) != names:
        raise ValueError("R34 and AutoRound body schemas differ")
    if not torch.equal(base["keep_ids"], tuned["keep_ids"]):
        raise ValueError("grafts require identical retained vocabulary")
    outside = lambda p: {k: v for k, v in p["state_dict"].items() if k not in names}
    if tree_hash(outside(base)) != tree_hash(outside(tuned)):
        raise ValueError("AutoRound control changed nonbody state")
    return base, tuned, names


def proxy(device: str):
    target = ROOT / "proxy.json"
    if target.exists():
        return json.loads(target.read_text())
    base, tuned, names = validate_sources()
    capture = json.loads((Path("checkpoints/r35/fields/teacher/complete.json")).read_text())
    metadata = json.loads(Path("checkpoints/r35/fields/teacher/metadata.json").read_text())
    indices = [i for i, row in enumerate(metadata)
               if row["split"] == "validation" and row["origin"] == "gold"]
    if len(indices) < 128:
        raise ValueError(f"need >=128 held-out gold states, found {len(indices)}")
    scores = {}
    for number, name in enumerate(names, 1):
        module = name.removesuffix(".weight")
        field_file = Path("checkpoints/r35/fields/teacher") / capture["modules"][module]
        x = torch.load(field_file, map_location="cpu", weights_only=True)[indices].float().to(device)
        teacher = source_weight(name).float().to(device)
        values = {}
        for label, payload in (("r34", base), ("ar_200", tuned)):
            quant = unpack_gptq_entry(payload["state_dict"][name]).float().to(device)
            # Normalize output error so very wide matrices do not win merely
            # by having more outputs. This is a selector, never accuracy data.
            delta = x @ (quant - teacher).T
            denom = (x @ teacher.T).square().mean().clamp_min(1e-12)
            values[label] = float(delta.square().mean() / denom)
            del quant, delta
        scores[name] = {**values, "layer": layer_index(name), "role": role(name)}
        del x, teacher
        if number % 12 == 0:
            print(f"[R36 proxy] {number}/{len(names)} matrices", flush=True)
    report = {"format": "eaimath-r36-heldout-selector-v1", "positions": len(indices),
              "selection": "R35 validation/gold full-trajectory states only",
              "capture_sha256": sha256(Path("checkpoints/r35/fields/teacher/complete.json")),
              "scores": scores}
    atomic_json(target, report)
    atomic_json(EVIDENCE / "proxy.json", report)
    return report


def learned_choices(arm: str, report: dict, names: list[str]) -> dict[str, bool]:
    scores = report["scores"]
    if arm == "x_actbest":
        return {name: scores[name]["ar_200"] < scores[name]["r34"] for name in names}
    layer_cost = []
    for layer in range(32):
        rows = [scores[n] for n in names if layer_index(n) == layer]
        # Each matrix gets equal influence after pair normalization.
        pair = [sum(r[label] / max(r["r34"] + r["ar_200"], 1e-12) for r in rows)
                for label in ("r34", "ar_200")]
        layer_cost.append((pair[0], pair[1]))
    if arm == "x_layerbest":
        states = [int(right < left) for left, right in layer_cost]
    elif arm == "x_viterbi":
        differences = [abs(left-right) for left, right in layer_cost]
        penalty = .25 * statistics.median(differences)
        states = viterbi_binary(layer_cost, penalty)
    else:
        raise ValueError(arm)
    return {name: bool(states[layer_index(name)]) for name in names}


def build(arm: str, device: str):
    base, tuned, names = validate_sources()
    choices = ({name: fixed_choice(arm, name) for name in names} if arm in FIXED_GRAFTS
               else learned_choices(arm, proxy(device), names))
    selected = sorted(name for name, use_tuned in choices.items() if use_tuned)
    signature = hashlib_sha(selected)
    if not selected or len(selected) == len(names):
        duplicate = "r34" if not selected else "ar_200"
        report = {"arm": arm, "status": "DUPLICATE", "duplicate_of": duplicate,
                  "selected_ar200": len(selected), "selection_sha256": signature}
        atomic_json(EVIDENCE / "physical" / f"{arm}.json", report)
        print(json.dumps(report, indent=2)); return
    payload = copy.deepcopy(base)
    for name in selected:
        payload["state_dict"][name] = copy.deepcopy(tuned["state_dict"][name])
    payload["report"] = {"tensor_bytes": state_dict_bytes(payload["state_dict"]),
                         "gptq_code_capture_error": 0,
                         "r36": {"arm": arm, "selection_sha256": signature,
                                  "selected_ar200": len(selected)}}
    payload["source"] = {"r34_sha256": sha256(R34), "ar200_sha256": sha256(AR200),
                         "r36_arm": arm}
    artifact = ROOT / "artifacts" / f"{arm}.ptz"
    report_path = EVIDENCE / "physical" / f"{arm}.json"
    if artifact.exists() and report_path.exists():
        existing = json.loads(report_path.read_text())
        if existing.get("status") in {"READY", "SIZE_REJECTED"} and sha256(artifact) == existing.get("sha256"):
            print(json.dumps(existing, indent=2)); return
    # A hard-killed zlib stream may survive because the process never reached
    # save_artifact's exception cleanup. Remove only this named regenerable arm.
    for stale in (artifact, Path(str(artifact)+".json"), Path(str(artifact)+".keep_ids.json")):
        if stale.exists(): stale.unlink()
    saved = save_artifact(payload, artifact, lossless_codec="zlib", zlib_level=6)
    keep = Path(str(artifact) + ".keep_ids.json")
    atomic_json(keep, payload["keep_ids"].tolist())
    if tree_hash(load_artifact(artifact)) != tree_hash(payload):
        raise ValueError("serialized graft differs from in-memory payload")
    charged = artifact.stat().st_size + keep.stat().st_size
    report = {"arm": arm, "status": "READY" if charged < CEILING else "SIZE_REJECTED",
              "artifact": str(artifact), "sha256": sha256(artifact),
              "keep_sha256": sha256(keep), "disk_bytes": saved["disk_bytes"],
              "charged_bytes": charged, "margin_bytes": CEILING-charged,
              "selected_ar200": len(selected), "selected_r34": len(names)-len(selected),
              "selection_sha256": signature,
              "selected_names": selected,
              "ar200_layers": sorted({layer_index(n) for n in selected}),
              "layer_source_switches": sum(choices[a] != choices[b] for a, b in zip(
                  [next(n for n in names if layer_index(n) == layer) for layer in range(31)],
                  [next(n for n in names if layer_index(n) == layer) for layer in range(1, 32)]
              )) if arm in {"x_layerbest", "x_viterbi"} else None,
              "by_role": {r: sum(role(n) == r for n in selected) for r in ("mlp", "gdn", "full")},
              "by_half": {"early": sum(layer_index(n) < 16 for n in selected),
                          "late": sum(layer_index(n) >= 16 for n in selected)}}
    atomic_json(EVIDENCE / "physical" / f"{arm}.json", report)
    print(json.dumps(report, indent=2))


def hashlib_sha(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("proxy",) + CHALLENGERS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    proxy(args.device) if args.command == "proxy" else build(args.command, args.device)


if __name__ == "__main__":
    main()
