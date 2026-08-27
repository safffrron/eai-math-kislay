#!/usr/bin/env python3
"""Collect Round-33 replay, preference, physical, and generation evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r33_outcome_preference")
CHECKPOINTS = Path("checkpoints/r33")
CANDIDATES = (
    "sft_gold_r8", "simpo_full_r8", "simpo_boundary_r8",
    "simpo_anchor_r8", "simpo_unlikelihood_r8", "simpo_routed_r8",
)
CONTROLS = ("r13", "r31_identity")
DIAGNOSTIC = re.compile(r"\b(?:ERROR|WARNING|Traceback|ABORT|FAILED)\b", re.I)


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str):
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def main() -> None:
    print("ROUND 33 EVIDENCE")
    print("design: vLLM replay audit + verified outcome preferences + boundary/anchor/unlikelihood causal matrix")
    replay = {}
    print("\nREPLAY / DETERMINISM AUDIT")
    for name in ("default_same_seed", "deterministic_same_seed", "deterministic_seed_change", "eager_same_seed", "serial_same_seed"):
        row = load(ROOT / "replay" / f"{name}.json")
        if row:
            replay[name] = row
            print(
                f"{name:<31} exact={row['exact_response_matches']:>3}/{row['examples']:<3}; "
                f"flips={row['correctness_flips']:>3}; mean |token delta|={row['mean_absolute_token_delta']:.1f}"
            )

    preference = load(ROOT / "preference-report.json")
    print("\nPREFERENCE POPULATION")
    print("missing" if preference is None else json.dumps(preference, indent=2))

    packages = {}; training = {}
    print("\nPHYSICAL ADAPTERS AND TRAINING")
    for candidate in CANDIDATES:
        package = load(CHECKPOINTS / "packages" / f"{candidate}.json")
        report = load(CHECKPOINTS / "adapters" / candidate / "training_report.json")
        if not package or not report:
            print(f"{candidate:<28} MISSING")
            continue
        packages[candidate] = package; training[candidate] = report
        print(
            f"{candidate:<28} total={package['total_bytes']:,}; margin={package['margin_bytes']:,}; "
            f"objective={report['objective']}; profile={report['score_profile']}; "
            f"step={report['selected_step']}; val={report['selected_validation']:.6f}"
        )

    print("\nGENERATION FUNNEL")
    print(f"{'run':<43}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}")
    print("-" * 83)
    tags = [f"b_{name}_n30" for name in CANDIDATES]
    for tier in ("n100", "n560"):
        tags += [f"b_{name}_{tier}_{suffix}" for name in (*CONTROLS, *CANDIDATES) for suffix in ("a", "b")]
    tags += [f"b_{name}_term65" for name in (*CONTROLS, *CANDIDATES)]
    runs = {}
    for tag in tags:
        row = overall(tag)
        if row is None:
            continue
        runs[tag] = row
        print(
            f"{tag:<43}{row['num_examples']:>5}{row['accuracy']:>8.3f}"
            f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
            f"{row['mean_generated_tokens']:>11.0f}"
        )

    selections = {tier: load(ROOT / f"live-selection-{tier}.json") for tier in ("n100", "n560")}
    print("\nFROZEN SELECTIONS")
    for tier, row in selections.items():
        print(f"  {tier}: {None if row is None else row['selected']}")

    diagnostics = []
    for path in round_log_files(ROOT):
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{number}: {line}")
    print("\nDIAGNOSTICS")
    print("none" if not diagnostics else "\n".join(diagnostics[-100:]))
    archive = {
        "format": "eaimath-round33-live-report-v1", "replay": replay,
        "preference": preference, "packages": packages, "training": training,
        "runs": runs, "selections": selections, "diagnostics": diagnostics,
    }
    (ROOT / "live-archive.json").write_text(json.dumps(archive, indent=2) + "\n")
    print("ROUND 33 COMPLETE")


if __name__ == "__main__":
    main()
