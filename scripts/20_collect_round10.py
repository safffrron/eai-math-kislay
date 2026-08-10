#!/usr/bin/env python3
"""Select Round 10's B winner or print the complete evidence block."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from eaimath.buckets import BY_NAME

ROUND = "r10_extensive_ab"
ROUND_DIR = Path("experiments/rounds") / ROUND
B_CANDIDATES = (
    ("b1_pf30_gate_t32768_rp115", "b1_pf30", 1.15),
    ("b1_pf30_gate_t32768_rp120", "b1_pf30", 1.20),
    ("b1_pf30_gate_t32768_rp125", "b1_pf30", 1.25),
    ("b2_pf36_gate_t32768_rp115", "b2_pf36", 1.15),
    ("b2_pf36_gate_t32768_rp120", "b2_pf36", 1.20),
    ("b2_pf36_gate_t32768_rp125", "b2_pf36", 1.25),
)
A_CANDIDATES = (
    "a_delta_f2_r64_n30_t32768_rp120",
    "a_delta_f8_r64_n30_t32768_rp120",
    "a_delta_f8_r32_n30_t32768_rp120",
    "a_delta_f8_r16_n30_t32768_rp120",
)
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--select-best",
        action="store_true",
        help="Print only the best completed B gate run name for shell use.",
    )
    return parser.parse_args()


def summary(run_name: str) -> dict | None:
    path = ROUND_DIR / run_name / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())["overall"]


def best_b() -> tuple[str, str, float, dict] | None:
    complete = []
    for run_name, tag, penalty in B_CANDIDATES:
        metrics = summary(run_name)
        if metrics is None:
            continue
        # Accuracy is primary. Parse rate and lower truncation resolve exact
        # ties; closeness to the established rp=1.20 optimum is the final,
        # deterministic tie break.
        key = (
            metrics["accuracy"],
            metrics["parse_rate"],
            -metrics["truncation_rate"],
            metrics.get("accuracy_when_finished") or 0.0,
            -abs(penalty - 1.20),
        )
        complete.append((key, run_name, tag, penalty, metrics))
    if not complete:
        return None
    _, run_name, tag, penalty, metrics = max(complete)
    return run_name, tag, penalty, metrics


def print_metrics(run_name: str, metrics: dict | None) -> None:
    if metrics is None:
        print(f"{run_name:<48}{'MISSING':>51}")
        return
    finished = metrics.get("accuracy_when_finished")
    finished_text = "—" if finished is None else f"{finished:.3f}"
    print(
        f"{run_name:<48}{metrics['num_examples']:>6}"
        f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
        f"{metrics['truncation_rate']:>8.3f}"
        f"{metrics['mean_generated_tokens']:>11.0f}{finished_text:>10}"
    )


def main() -> None:
    args = parse_args()
    winner = best_b()
    if args.select_best:
        if winner is None:
            raise SystemExit("no completed Round 10 B gate summaries")
        print(winner[0])
        return

    print("ROUND 10 EVIDENCE")
    ceiling = int(BY_NAME["B"].high_gb * 1e9)
    for tag, artifact in (
        ("b1_pf30", Path("checkpoints/r10_b1_pf30000.pt")),
        ("b2_pf36", Path("checkpoints/r10_b2_pf36000.pt")),
    ):
        report_path = artifact.with_suffix(artifact.suffix + ".json")
        archived_report = ROUND_DIR / f"{tag}_artifact_report.json"
        available_report = report_path if report_path.is_file() else archived_report
        if available_report.is_file():
            report = json.loads(available_report.read_text())
            coverage_path = ROUND_DIR / f"{tag}_vocab_coverage.json"
            coverage = json.loads(coverage_path.read_text()) if coverage_path.is_file() else {}
            fully = coverage.get("examples", 0) - coverage.get(
                "examples_with_any_dropped_token", 0
            )
            print(
                f"{tag} artifact: {report['disk_bytes']:,} bytes; "
                f"B margin {ceiling - report['disk_bytes']:,}; "
                f"GPTQ capture {report.get('gptq_code_capture_error')}; "
                f"coverage {coverage.get('token_coverage', float('nan')):.6f}; "
                f"fully covered {fully}/{coverage.get('examples', 0)}"
            )
        else:
            print(f"{tag} artifact: MISSING")

    print("\nBUCKET B")
    header = (
        f"{'run':<48}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}"
        f"{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for run_name, _, _ in B_CANDIDATES:
        print_metrics(run_name, summary(run_name))
    if winner:
        run_name, tag, penalty, _ = winner
        checkpoint = f"{tag}_checkpoint_t32768_rp{int(round(penalty * 100)):03d}"
        print_metrics(checkpoint, summary(checkpoint))
        print(f"selected B gate: {run_name}; checkpoint run: {checkpoint}")
    else:
        print("selected B gate: MISSING")

    print("\nBUCKET A STRUCTURAL CAPACITY PROBES")
    print(header)
    print("-" * len(header))
    for run_name in A_CANDIDATES:
        print_metrics(run_name, summary(run_name))
        tag = run_name.removeprefix("a_delta_").split("_n30", 1)[0]
        report_path = ROUND_DIR / f"a_delta_{tag}_build.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            print(
                f"  representation: {report['mlp_parameter_fraction']:.4f} of dense MLP; "
                f"mean relative weight error {report['mean_relative_weight_error']:.6f}; "
                f"max {report['max_relative_weight_error']:.6f}"
            )
        full_run = run_name.replace("_n30_", "_gate_")
        if summary(full_run) is not None:
            print_metrics(full_run, summary(full_run))

    diagnostics: list[str] = []
    logs = [Path("experiments/logs") / f"{ROUND}_runner.log"]
    logs.extend(sorted(Path("experiments/logs").glob("b[12]_pf*_shard*.log")))
    logs.extend(sorted(Path("experiments/logs").glob("a_delta_f*_shard*.log")))
    for path in logs:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                diagnostics.append(f"{path.name}:{line_number}: {line}")
    print("\nDIAGNOSTICS")
    print("\n".join(dict.fromkeys(diagnostics)) if diagnostics else "none")


if __name__ == "__main__":
    main()
