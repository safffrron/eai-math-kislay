#!/usr/bin/env python3
"""Collect Round-34 denominator, physical, generation, and paired evidence."""

from __future__ import annotations

import json
import importlib.util
from math import comb
from pathlib import Path

from eaimath.workspace import round_log_files

ROOT = Path("experiments/rounds/r34_resolved_precision")
CANDIDATES = (
    "attn10", "attn11", "embed16", "mlp4_v24k",
    "mix64_activation", "mix64_fisher", "mix72_fisher", "mix64_fisher_a9",
)


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def overall(name: str, tier: str):
    payload = load(ROOT / f"b_{name}_{tier}" / "summary.json")
    return None if payload is None else payload.get("overall")


def generations(name: str, tier: str) -> dict[str, dict] | None:
    path = ROOT / f"b_{name}_{tier}" / "generations.jsonl"
    if not path.is_file():
        return None
    rows = list(map(json.loads, path.open()))
    indexed = {str(row["example_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate example IDs in {path}")
    return indexed


def exact_mcnemar(left_only: int, right_only: int) -> float:
    count = left_only + right_only
    if count == 0:
        return 1.0
    edge = min(left_only, right_only)
    return min(1.0, 2.0 * sum(comb(count, i) for i in range(edge + 1)) / 2**count)


def paired(control: str, candidate: str, tier: str) -> dict | None:
    left = generations(control, tier)
    right = generations(candidate, tier)
    if left is None or right is None:
        return None
    if set(left) != set(right):
        raise ValueError(f"paired IDs differ for {control} and {candidate}: {tier}")
    shared = sorted(left)
    control_only = sum(
        bool(left[key]["correct"]) and not bool(right[key]["correct"]) for key in shared
    )
    candidate_only = sum(
        not bool(left[key]["correct"]) and bool(right[key]["correct"]) for key in shared
    )
    exact = sum(str(left[key].get("response", "")) == str(right[key].get("response", "")) for key in shared)
    return {
        "shared": len(shared),
        "control_only": control_only,
        "candidate_only": candidate_only,
        "discordant": control_only + candidate_only,
        "mcnemar_exact_p": exact_mcnemar(control_only, candidate_only),
        "exact_response_matches": exact,
        "candidate_shorter": sum(
            int(right[key].get("num_generated_tokens", 0))
            < int(left[key].get("num_generated_tokens", 0))
            for key in shared
        ),
    }


def main() -> None:
    print("ROUND 34 EVIDENCE")
    print("design: resolved-checkpoint denominator + deterministic component controls + nested W3/W4 MLP allocation")
    denominator = load(ROOT / "denominator-audit.json")
    print("\nDENOMINATOR")
    print("missing" if denominator is None else json.dumps(denominator, indent=2))

    physical = {}
    print("\nPHYSICAL CANDIDATES")
    for name in CANDIDATES:
        eligibility = load(ROOT / "physical" / f"{name}.json")
        if eligibility is None:
            rejected = load(ROOT / "physical" / f"{name}-size-rejected.json")
            if rejected is not None:
                physical[name] = rejected
                print(f"{name:<24} SIZE-REJECTED at {rejected.get('disk_bytes', 'unknown')} bytes")
            else:
                print(f"{name:<24} MISSING")
            continue
        physical[name] = eligibility
        layout = load(ROOT / "physical" / f"{name}-layout.json")
        packing = load(ROOT / "physical" / f"{name}-packing.json")
        eligibility["layout"] = layout
        eligibility["packing"] = packing
        artifact = eligibility["artifact"]
        print(
            f"{name:<24} bytes={artifact['disk_bytes']:,}; "
            f"margin={artifact['margin_bytes']:,}; pct={artifact['percent_of_resolved_weights']:.6f}"
        )
        print(f"  sha256: {artifact.get('sha256', 'not recorded')}")
        if layout:
            print(f"  exact GPTQ widths: {layout['bit_counts']}; valid={layout['valid']}")

    fisher_capture = load(ROOT / "fisher-capture.json")
    print("\nFISHER CAPTURE")
    print("missing" if fisher_capture is None else json.dumps(fisher_capture, indent=2))
    runs = {}
    print("\nGENERATION FUNNEL")
    print(f"{'run':<40}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}")
    print("-" * 80)
    for tier in ("n30", "n100", "n560", "term65"):
        for name in ("r13", *CANDIDATES):
            row = overall(name, tier)
            if row is None:
                continue
            tag = f"b_{name}_{tier}"
            runs[tag] = row
            print(
                f"{tag:<40}{row['num_examples']:>5}{row['accuracy']:>8.3f}"
                f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
                f"{row['mean_generated_tokens']:>11.0f}"
            )

    selections = {
        tier: load(ROOT / f"live-selection-{tier}.json") for tier in ("n100", "n560")
    }
    print("\nFROZEN SELECTIONS")
    for tier, row in selections.items():
        print(f"  {tier}: {None if row is None else row['selected']}")

    paired_rows = {}
    promoted = [] if selections["n100"] is None else selections["n100"]["selected"]
    winners = [] if selections["n560"] is None else selections["n560"]["selected"]
    winner = winners[0] if winners else None
    for name in promoted:
        for tier in (("n560", "term65") if name == winner else ("n560",)):
            row = paired("r13", name, tier)
            if row is not None:
                paired_rows[f"{name}:r13:{tier}"] = row
                print(f"  paired {name} vs r13 {tier}: {row}")

    print("\nFAILURE TAXONOMY AND SOURCE BREAKDOWN")
    spec = importlib.util.spec_from_file_location(
        "failure_inspection", Path(__file__).with_name("126_inspect_round32_failures.py")
    )
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    failure_reports = {}
    excerpts = {}
    for name in ("r13", *promoted):
        raw = generations(name, "n560")
        if raw is not None:
            failure_reports[name] = inspector.summarize(raw)
            sources = load(ROOT / f"b_{name}_n560" / "summary.json").get("by_source", {})
            failure_reports[name]["by_source"] = sources
            print(f"  {name}: {json.dumps(failure_reports[name])}")
    if winner:
        left, right = generations("r13", "n560"), generations(winner, "n560")
        if left is not None and right is not None:
            groups = inspector.paired(left, right)
            # `shared` is a scalar count, not an iterable of example IDs.
            for group in ("left_only_ids", "right_only_ids", "both_wrong_ids"):
                ids = groups[group]
                if not isinstance(ids, list):
                    raise ValueError(f"failure inspector returned non-list {group}")
                chosen = inspector.representative_failures(ids, {"r13": left, winner: right}, 2)
                excerpts[group] = [{
                    "example_id": key, "r13": inspector.excerpt(left[key], 500),
                    winner: inspector.excerpt(right[key], 500),
                } for key in chosen]
            print("\nPAIRED FAILURE EXCERPTS (bounded; all full responses retained)")
            print(json.dumps(excerpts, indent=2))

    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            folded = line.casefold()
            if any(token in folded for token in ("traceback", "abort", "failed", " error")):
                diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    if diagnostics:
        print("Historical log matches (including earlier invocations); not a fresh failure verdict.")
    print("none" if not diagnostics else "\n".join(diagnostics[-100:]))
    archive = {
        "format": "eaimath-round34-live-report-v1",
        "denominator": denominator,
        "physical": physical,
        "runs": runs,
        "selections": selections,
        "paired": paired_rows,
        "fisher_capture": fisher_capture,
        "failure_reports": failure_reports,
        "failure_excerpts": excerpts,
        "diagnostics": diagnostics,
    }
    temporary = ROOT / "live-archive.json.tmp"
    temporary.write_text(json.dumps(archive, indent=2) + "\n")
    temporary.replace(ROOT / "live-archive.json")
    print("ROUND 34 EVIDENCE CAPTURED (runner reports completion after retention cleanup)")


if __name__ == "__main__":
    main()
