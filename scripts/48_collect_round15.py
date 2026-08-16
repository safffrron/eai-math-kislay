#!/usr/bin/env python3
"""Print the paste-ready evidence block for Round 15."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r15_reasoning_aware"
ROOT = Path("experiments/rounds") / ROUND
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.I)
CANDIDATES = (
    ("c_seq_seed1501_b64", "C"),
    ("c_seq_seed1502_b64", "C"),
    ("c_seq_consensus_b64", "C"),
    ("c_seq_consensus_b32", "C"),
    ("c_seq_consensus_b128", "C"),
    ("c_boundary_blend_b64", "C"),
    ("b_qadapt_uniform", "B"),
    ("b_qadapt_early", "B"),
    ("b_qadapt_tail", "B"),
    ("b_qadapt_boundary", "B"),
)
TIERS = (("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str):
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"]
    return None


def main() -> None:
    print("ROUND 15 EVIDENCE")
    print(
        "design: 6 Bucket-C robustness/allocation arms + "
        "4 Bucket-B quantized-source recovery arms"
    )
    sensitivity_rows = []
    for name in (
        "seq_seed1501",
        "seq_seed1502",
        "head_seed1503",
        "tail_seed1504",
        "seq_consensus",
        "boundary_blend",
    ):
        report = load(ROOT / f"live-sensitivity-{name}.json")
        if report:
            sensitivity_rows.append(
                f"{name}={report.get('num_samples', 0)} traces/"
                f"{report.get('captured_positions', report.get('tokens', 0)):,} positions/"
                f"{report.get('linear_modules', 0)} linears"
            )
    print("sensitivity: " + "; ".join(sensitivity_rows) if sensitivity_rows else "sensitivity: MISSING")
    header = (
        f"{'candidate':<32}{'band':>6}{'tier':>8}{'n':>6}{'acc':>8}"
        f"{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        artifact = load(ROOT / f"live-{tag}-artifact.json") if band == "B" else None
        if result is None:
            state = "SIZE-REJECTED" if artifact else "MISSING"
            print(f"{tag:<32}{band:>6}{state:>49}")
        else:
            tier, metrics = result
            finished = metrics.get("accuracy_when_finished")
            fin = "—" if finished is None else f"{finished:.3f}"
            print(
                f"{tag:<32}{band:>6}{tier:>8}{metrics['num_examples']:>6}"
                f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
                f"{metrics['truncation_rate']:>8.3f}"
                f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}"
            )
        if band == "C":
            report = load(ROOT / f"live-{tag}-build.json")
            if report:
                print(
                    f"  allocation {report['total_bytes']:,}; margin "
                    f"{report['margin_bytes']:,}; row block {report['row_block']}; "
                    f"selector bytes {report['selector_bytes']:,}; "
                    f"sensitivity tensors {report['sensitivity_tensors_used']}"
                )
        else:
            training = load(ROOT / f"live-{tag}-training.json")
            if artifact:
                print(
                    f"  physical {artifact['disk_bytes']:,}; raw "
                    f"{artifact.get('raw_artifact_bytes', artifact['disk_bytes']):,}; "
                    f"saving {artifact.get('lossless_savings_bytes', 0):,}; "
                    f"recipe {artifact.get('recipe')}"
                )
            if training:
                print(
                    f"  recovery profile {training.get('loss_profile')}; "
                    f"focus {training.get('focus_tokens')} tokens x"
                    f"{training.get('focus_weight')}; {training.get('kept_traces')} traces; "
                    f"{training.get('optimizer_steps')} optimizer steps"
                )

    print("\nDIAGNOSTICS")
    rows = []
    for log in round_log_files(ROUND):
        rows.extend(
            f"{log.name}:{line_number}: {line}"
            for line_number, line in enumerate(log.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(rows[:160]) if rows else "none")


if __name__ == "__main__":
    main()
