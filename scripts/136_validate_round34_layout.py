#!/usr/bin/env python3
"""Verify the physical Round-34 Qwen3.5 GPTQ layout before any generation run.

This is deliberately stricter than a size/recipe audit: every one of the 96
MLP and 72 GDN projections must be stored as exact GPTQ codes with the requested
width.  A mixed-precision plan must explicitly cover all 96 MLP modules.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from eaimath.artifact import FORMAT, load_artifact


CONFIG_RE = re.compile(r"^m(\d+)l(\d+)a(\d+)e(\d+)$")
MODULE_RE = re.compile(
    r"^(?P<prefix>.+\.layers\.)(?P<layer>\d+)\."
    r"(?P<component>mlp|linear_attn)\.(?P<projection>[^.]+)\.weight$"
)
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "out_proj")
EXPECTED_COUNTS = {"mlp": 96, "linear_attn": 72, "total": 168}


def parse_config(value: str) -> dict[str, int]:
    match = CONFIG_RE.fullmatch(value)
    if match is None:
        raise argparse.ArgumentTypeError("--config must look like m3l4a8e8")
    return dict(zip(("mlp", "linear_attn", "full_attn", "embed"), map(int, match.groups())))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--module-bit-plan", type=Path)
    parser.add_argument("--module-bit-plan-name")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.recipe_bits = parse_config(args.config)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if args.module_bit_plan_name and not args.module_bit_plan:
        parser.error("--module-bit-plan-name requires --module-bit-plan")
    return args


def load_plan(path: Path, plan_name: str | None) -> dict[str, Any]:
    """Reuse the builder's exact plan parser instead of accepting a second schema."""
    source = Path(__file__).with_name("10_build_gptq.py")
    spec = importlib.util.spec_from_file_location("eaimath_gptq_plan_builder", source)
    if spec is None or spec.loader is None:
        raise ValueError("could not load the GPTQ plan parser")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_module_bit_plan(path, plan_name=plan_name, gptq_components={"mlp"})


def _expected_names(prefix: str, component: str) -> set[str]:
    projections = MLP_PROJECTIONS if component == "mlp" else GDN_PROJECTIONS
    layers = range(32) if component == "mlp" else (i for i in range(32) if i % 4 != 3)
    return {
        f"{prefix}{layer}.{component}.{projection}"
        for layer in layers
        for projection in projections
    }


def validate_layout(
    payload: dict[str, Any],
    *,
    config: str,
    recipe_bits: dict[str, int],
    module_bit_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("format") != FORMAT:
        errors.append(f"wrong artifact format: {payload.get('format')!r}")
    if payload.get("recipe") != config:
        errors.append(f"artifact recipe {payload.get('recipe')!r} != requested {config!r}")
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        state = {}
        errors.append("artifact has no state_dict mapping")

    gptq_entries = {
        name: entry
        for name, entry in state.items()
        if isinstance(entry, dict) and entry.get("kind") == "gptq_codes"
    }
    by_component: dict[str, dict[str, dict[str, Any]]] = {"mlp": {}, "linear_attn": {}}
    prefixes: set[str] = set()
    unexpected: list[str] = []
    for name, entry in gptq_entries.items():
        match = MODULE_RE.fullmatch(name)
        if match is None:
            unexpected.append(name)
            continue
        component = match["component"]
        allowed = MLP_PROJECTIONS if component == "mlp" else GDN_PROJECTIONS
        if match["projection"] not in allowed:
            unexpected.append(name)
            continue
        prefixes.add(match["prefix"])
        by_component[component][name.removesuffix(".weight")] = entry
    if unexpected:
        errors.append(f"unexpected GPTQ entries: {sorted(unexpected)}")
    if len(prefixes) != 1:
        errors.append(f"expected one decoder module prefix, found {sorted(prefixes)}")

    counts = {component: len(entries) for component, entries in by_component.items()}
    counts["total"] = len(gptq_entries)
    for component, expected in EXPECTED_COUNTS.items():
        if counts[component] != expected:
            errors.append(f"{component} GPTQ count {counts[component]} != expected {expected}")

    if len(prefixes) == 1:
        prefix = next(iter(prefixes))
        for component, entries in by_component.items():
            expected_names = _expected_names(prefix, component)
            missing = sorted(expected_names - set(entries))
            extra = sorted(set(entries) - expected_names)
            if missing:
                errors.append(f"missing {component} GPTQ modules: {missing}")
            if extra:
                errors.append(f"unexpected {component} decoder modules: {extra}")

    planned_bits = None if module_bit_plan is None else module_bit_plan.get("module_bits")
    if module_bit_plan is not None:
        if not isinstance(planned_bits, dict):
            planned_bits = {}
            errors.append("module-bit plan has no module_bits mapping")
        actual_mlp = set(by_component["mlp"])
        if len(planned_bits) != EXPECTED_COUNTS["mlp"]:
            errors.append(f"module-bit plan covers {len(planned_bits)} MLPs, expected all 96")
        missing_plan = sorted(actual_mlp - set(planned_bits))
        extra_plan = sorted(set(planned_bits) - actual_mlp)
        if missing_plan:
            errors.append(f"MLP modules absent from the requested plan: {missing_plan}")
        if extra_plan:
            errors.append(f"requested plan modules absent from the artifact: {extra_plan}")

    bit_counts: dict[str, dict[str, int]] = {}
    mismatches: list[dict[str, Any]] = []
    for component, entries in by_component.items():
        histogram: Counter[str] = Counter()
        for name, entry in sorted(entries.items()):
            observed_bits = entry.get("bits")
            expected_bits = (
                planned_bits.get(name)
                if component == "mlp" and planned_bits is not None
                else recipe_bits[component]
            )
            histogram[str(observed_bits)] += 1
            if isinstance(observed_bits, bool) or observed_bits != expected_bits:
                mismatches.append({"module": name, "expected": expected_bits, "actual": observed_bits})
        bit_counts[component] = dict(sorted(histogram.items()))
    if mismatches:
        errors.append(f"{len(mismatches)} GPTQ module widths differ from the requested layout")

    capture_count = payload.get("report", {}).get("source_gptq_linears")
    if capture_count is not None and capture_count != EXPECTED_COUNTS["total"]:
        errors.append(f"source report captured {capture_count} GPTQ modules, expected 168")
    source_plan = payload.get("source", {}).get("experiment_config", {}).get("module_bit_plan")
    if module_bit_plan is not None and source_plan is not None:
        if source_plan.get("module_bits") != planned_bits:
            errors.append("artifact source metadata disagrees with the requested module-bit plan")

    return {
        "format": "eaimath-round34-gptq-layout-v1",
        "valid": not errors,
        "config": config,
        "expected_counts": EXPECTED_COUNTS,
        "actual_counts": counts,
        "bit_counts": bit_counts,
        "module_bit_plan": module_bit_plan,
        "width_mismatches": mismatches,
        "errors": errors,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    try:
        plan = load_plan(args.module_bit_plan, args.module_bit_plan_name) if args.module_bit_plan else None
        payload = load_artifact(args.artifact)
        report = validate_layout(
            payload,
            config=args.config,
            recipe_bits=args.recipe_bits,
            module_bit_plan=plan,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ROUND-34 GPTQ LAYOUT INVALID: {exc}") from exc
    report["artifact"] = str(args.artifact)
    report["artifact_bytes"] = args.artifact.stat().st_size
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        # Do not emit a successful-validation marker that a resumed runner could
        # mistake for completed work. Errors remain visible in its log.
        raise SystemExit("ROUND-34 GPTQ LAYOUT INVALID")
    report["artifact_sha256"] = _sha256(args.artifact)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out)
    print("ROUND-34 GPTQ LAYOUT VALID: 96 MLP + 72 GDN = 168 exact-code projections")


if __name__ == "__main__":
    main()
