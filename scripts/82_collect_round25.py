#!/usr/bin/env python3
"""Print paste-ready Round-25 physical code-QAT evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files


ROOT = Path("experiments/rounds/r25_trajectory_code_qat")
CANDIDATES = (
    "b_code_all_r2_d1_uniform",
    "b_code_attn_r4_d1_uniform",
    "b_code_gdn_r8_d1_tail",
    "b_code_all_r4_d2_tail",
)
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def overall(tag: str) -> dict | None:
    row = load(ROOT / tag / "summary.json")
    return None if row is None else row.get("overall")


def main() -> None:
    print("ROUND 25 EVIDENCE")
    print("design: 14 remaining-tree premise gates + four direct realized-GPTQ-code QAT arms")
    tree = load(ROOT / "live-tree-exhaustion-freeze.json")
    print("\nREMAINING-TREE EXHAUSTION")
    if tree is None:
        print("missing")
    else:
        for family in tree["families"]:
            row = tree["reports"][family]
            print(
                f"{family:<20} pass={str(row['passed_frozen_gate']):<5} "
                f"elapsed={row.get('elapsed_seconds', 0):>7.1f}s; "
                f"result={json.dumps(row.get('result', {}), separators=(',', ':'))}"
            )
        print(f"passed frozen gates: {tree['passed_frozen_gate']}")
        print(f"failed frozen gates: {tree['failed_frozen_gate']}")
    print("\nDIRECT PHYSICAL CODE QAT")
    header = f"{'candidate':<34}{'tier':>12}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    print(header)
    print("-" * len(header))
    for candidate in CANDIDATES:
        sidecar = load(Path("checkpoints/r25/artifacts") / f"{candidate}.ptz.json") or {}
        disk = sidecar.get("disk_bytes")
        margin = "—" if disk is None else f"{1682400000-int(disk):,}"
        print(
            f"{candidate}: physical={disk if disk is not None else '—'}; "
            f"margin={margin}; "
            f"changed={sidecar.get('changed_codes', '—')}; fraction={sidecar.get('changed_fraction', '—')}; "
            f"selected step={sidecar.get('selected_step', '—')}; val JSD={sidecar.get('selected_validation_jsd_t2', '—')}"
        )
        for tier in ("signal_n30", "gate"):
            row = overall(f"{candidate}_{tier}_t32768_rp120")
            if row is None:
                continue
            finished = row.get("accuracy_when_finished")
            print(
                f"{candidate:<34}{tier:>12}{row['num_examples']:>6}{row['accuracy']:>8.3f}"
                f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
                f"{row['mean_generated_tokens']:>11.0f}"
                f"{('—' if finished is None else f'{finished:.3f}'):>10}"
            )
    selection = load(ROOT / "live-selection.json") or {}
    print(f"selected: {selection.get('selected')}")
    for candidate in ("incumbent_b_r13", "incumbent_b_r18", selection.get("selected")):
        if not candidate:
            continue
        for tier in ("gate", "checkpoint"):
            row = overall(f"{candidate}_{tier}_t32768_rp120")
            if row:
                finished = row.get("accuracy_when_finished")
                print(
                    f"{candidate:<34}{tier:>12}{row['num_examples']:>6}{row['accuracy']:>8.3f}"
                    f"{row['parse_rate']:>8.3f}{row['truncation_rate']:>8.3f}"
                    f"{row['mean_generated_tokens']:>11.0f}"
                    f"{('—' if finished is None else f'{finished:.3f}'):>10}"
                )
    print("\nDIAGNOSTICS")
    matches = []
    for path in round_log_files("r25_trajectory_code_qat"):
        matches.extend(
            f"{path.name}:{number}: {line}"
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(matches[:250]) if matches else "none")


if __name__ == "__main__":
    main()
