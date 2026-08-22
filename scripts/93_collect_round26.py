#!/usr/bin/env python3
"""Print paste-ready Round-26 physical promotion evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r26_final_promotions")
ARTIFACTS = Path("checkpoints/r26/artifacts")
CANDIDATES = (
    "a_scalar_control",
    "a_butterfly_uniform",
    "a_butterfly_activation",
    "a_sparse_magnitude",
    "a_sparse_activation",
    "a_hybrid_activation",
)
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str) -> dict | None:
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def main() -> None:
    print("ROUND 26 EVIDENCE")
    print(
        "design: held-out promotion bridge + matched scalar control + "
        "2 butterfly + 2 sparse + conditional hybrid physical Bucket-A artifacts"
    )
    bridge = load(ROOT / "live-bridge.json")
    print("\nHELD-OUT A-COMPATIBLE BRIDGE")
    if bridge is None:
        print("missing")
    else:
        print(json.dumps(bridge["aggregate"], sort_keys=True))
        for role, row in bridge["roles"].items():
            print(
                f"{role}: butterfly={row['learned_butterfly']['improvement_vs_identity']:.4f}; "
                f"fixed={row['fixed_hadamard_like']['improvement_vs_identity']:.4f}; "
                f"sparse-mag={row['sparse']['k8_magnitude']['improvement_vs_two_bit']:.4f}; "
                f"sparse-act={row['sparse']['k8_activation']['improvement_vs_two_bit']:.4f}"
            )

    print("\nPHYSICAL ARTIFACTS AND GENERATION FUNNEL")
    header = (
        f"{'candidate':<30}{'tier':>12}{'n':>6}{'acc':>8}{'parse':>8}"
        f"{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for candidate in CANDIDATES:
        report = load(ARTIFACTS / f"{candidate}.pta.json")
        if report is None:
            print(f"{candidate}: not built / conditional skip")
            continue
        print(
            f"{candidate}: charged={report['charged_bytes']:,}; "
            f"margin={report['margin_bytes']:,}; tensor={report['tensor_bytes']:,}; "
            f"codec={report['lossless_codec']}; repack_rmse={report['max_repack_rmse']:.6f}; "
            f"butterfly_modules={report.get('butterfly_modules', 0)}"
        )
        for tier in ("signal_n12", "signal_n30", "gate", "checkpoint"):
            row = overall(f"{candidate}_{tier}_t32768_rp120")
            if row is None:
                continue
            finished = row.get("accuracy_when_finished")
            print(
                f"{candidate:<30}{tier:>12}{row['num_examples']:>6}"
                f"{row['accuracy']:>8.3f}{row['parse_rate']:>8.3f}"
                f"{row['truncation_rate']:>8.3f}{row['mean_generated_tokens']:>11.0f}"
                f"{('—' if finished is None else f'{finished:.3f}'):>10}"
            )
    selection = load(ROOT / "live-selection.json") or {}
    print(f"selected: {selection.get('selected')}")

    print("\nDIAGNOSTICS")
    matches = []
    for path in round_log_files("r26_final_promotions"):
        matches.extend(
            f"{path.name}:{number}: {line}"
            for number, line in enumerate(
                path.read_text(errors="replace").splitlines(), 1
            )
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(matches[:250]) if matches else "none")


if __name__ == "__main__":
    main()
