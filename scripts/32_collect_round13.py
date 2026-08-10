#!/usr/bin/env python3
"""Print the paste-ready evidence block for Round 13."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROUND = "r13_discrete_allocation"
ROUND_DIR = Path("experiments/rounds") / ROUND
LOG = Path("experiments/logs") / f"{ROUND}_runner.log"
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.IGNORECASE)
CANDIDATES = (
    ("adaptive_c_activation", "C"),
    ("adaptive_c_weight", "C"),
    ("b_asym_o30_i40_e4", "B"),
    ("b_asym_o30_i44_e3", "B"),
    ("a_aw_ternary", "A"),
    ("a_srr4", "A"),
    ("a_srr8", "A"),
)
TIERS = (
    ("screen_n12", "n=12"),
    ("signal_n30", "n=30"),
    ("gate", "n=100"),
    ("checkpoint", "n=560"),
)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str) -> tuple[str, dict] | None:
    for suffix, label in reversed(TIERS):
        payload = load(ROUND_DIR / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"]
    return None


def build(tag: str, band: str) -> dict | None:
    suffix = "artifact" if band == "B" else "build"
    return load(ROUND_DIR / f"live-{tag}-{suffix}.json")


def main() -> None:
    print("ROUND 13 EVIDENCE")
    sensitivity = load(ROUND_DIR / "live-sensitivity.json")
    if sensitivity:
        print(
            f"sensitivity: {sensitivity['num_samples']} traces / "
            f"{sensitivity['tokens']:,} tokens / "
            f"{sensitivity['linear_modules']} linear modules"
        )
    else:
        print("sensitivity: MISSING")
    header = (
        f"{'candidate':<31}{'band':>6}{'tier':>8}{'n':>6}{'acc':>8}"
        f"{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        if result is None:
            print(f"{tag:<31}{band:>6}{'MISSING':>49}")
        else:
            tier, metrics = result
            finished = metrics.get("accuracy_when_finished")
            finished_text = "—" if finished is None else f"{finished:.3f}"
            print(
                f"{tag:<31}{band:>6}{tier:>8}{metrics['num_examples']:>6}"
                f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
                f"{metrics['truncation_rate']:>8.3f}"
                f"{metrics['mean_generated_tokens']:>11.0f}{finished_text:>10}"
            )
        report = build(tag, band)
        if not report:
            continue
        if band == "B":
            print(
                f"  artifact: {report['disk_bytes']:,} bytes; "
                f"output vocab {report.get('output_vocab_size', report.get('vocab_size')):,}; "
                f"input vocab {report.get('input_vocab_size', report.get('vocab_size')):,}; "
                f"extension {report.get('input_extension_bits')}b / "
                f"{report.get('input_extension_bytes', 0):,} bytes"
            )
        elif band == "C":
            print(
                f"  allocation: {report['total_bytes']:,} bytes; "
                f"margin {report['margin_bytes']:,}; objective {report['objective']}; "
                f"sensitivity tensors {report['sensitivity_tensors_used']}"
            )
        else:
            print(
                f"  representation: {report['total_bytes']:,} bytes / "
                f"{report['effective_bits_per_weight']:.4f} bpw; "
                f"margin {840_000_000 - report['total_bytes']:,}; "
                f"weight error {report['relative_weight_error']:.6f}; "
                f"sensitivity tensors {report.get('sensitivity_tensors_used', 0)}"
            )

    print("\nDIAGNOSTICS")
    rows = []
    if LOG.is_file():
        for number, line in enumerate(LOG.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                rows.append(f"{LOG.name}:{number}: {line}")
    print("\n".join(rows[:100]) if rows else "none")


if __name__ == "__main__":
    main()
