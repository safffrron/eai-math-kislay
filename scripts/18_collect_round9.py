#!/usr/bin/env python3
"""Print the complete, compact Round 9 evidence block to paste back."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.buckets import BY_NAME

ROUND = "r09_bucket_b_artifact"
ROUND_DIR = Path("experiments/rounds") / ROUND
ARTIFACT = Path("checkpoints/r09_b0_m3l3a8e8_v30000.pt")
RUNS = (
    "artifact_b0_zero_gate_t32768_rp12",
    "artifact_b0_zero_nomask_gate_n30_t32768_rp12",
    "artifact_b0_mean_gate_n30_t32768_rp12",
    "artifact_b0_base_gate_n30_t32768_rp12",
    "artifact_b0_zero_checkpoint_t32768_rp12",
)
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT", re.IGNORECASE)


def main() -> None:
    print("ROUND 9 EVIDENCE")
    report_path = ARTIFACT.with_suffix(ARTIFACT.suffix + ".json")
    if report_path.is_file() and ARTIFACT.is_file():
        report = json.loads(report_path.read_text())
        disk_bytes = ARTIFACT.stat().st_size
        ceiling = int(BY_NAME["B"].high_gb * 1e9)
        print(
            f"artifact: {disk_bytes:,} bytes ({disk_bytes / 1e9:.6f} GB); "
            f"B margin: {ceiling - disk_bytes:,} bytes"
        )
        print(
            f"tensor bytes: {report.get('tensor_bytes', 0):,}; "
            f"GPTQ capture error: {report.get('gptq_code_capture_error')}; "
            f"max repack error: {report.get('max_abs_repack_error')}"
        )
    else:
        print("artifact: MISSING")

    coverage_path = ROUND_DIR / "vocab_coverage.json"
    if coverage_path.is_file():
        coverage = json.loads(coverage_path.read_text())
        fully_covered = coverage["examples"] - coverage["examples_with_any_dropped_token"]
        print(
            f"prompt coverage: {coverage['token_coverage']:.6f}; "
            f"fully covered examples: {fully_covered}/{coverage['examples']}"
        )
    else:
        print("prompt coverage: MISSING")

    print("")
    header = (
        f"{'run':<52}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}"
        f"{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for run_name in RUNS:
        path = ROUND_DIR / run_name / "summary.json"
        if not path.is_file():
            print(f"{run_name:<52}{'MISSING':>51}")
            continue
        overall = json.loads(path.read_text())["overall"]
        finished = overall.get("accuracy_when_finished")
        finished_text = "—" if finished is None else f"{finished:.3f}"
        print(
            f"{run_name:<52}{overall['num_examples']:>6}"
            f"{overall['accuracy']:>8.3f}{overall['parse_rate']:>8.3f}"
            f"{overall['truncation_rate']:>8.3f}"
            f"{overall['mean_generated_tokens']:>11.0f}"
            f"{finished_text:>10}"
        )

    diagnostics: list[str] = []
    logs = [Path("experiments/logs") / f"{ROUND}_runner.log"]
    logs.extend(sorted(Path("experiments/logs").glob("artifact_b0_*_shard*.log")))
    for path in logs:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{line_number}: {line}")
    print("\nDIAGNOSTICS")
    if diagnostics:
        print("\n".join(dict.fromkeys(diagnostics)))
    else:
        print("none")


if __name__ == "__main__":
    main()
