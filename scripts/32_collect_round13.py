#!/usr/bin/env python3
"""Print the paste-ready evidence block for final Round 13."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r13_discrete_allocation"
ROUND_DIR = Path("experiments/rounds") / ROUND
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.IGNORECASE)
CANDIDATES = (
    ("orig_c_activation", "C"),
    ("orig_c_weight", "C"),
    ("short_c_activation", "C"),
    ("short_c_weight", "C"),
    ("short_b_m3l3a8e8_i60e4_token_zlib", "B"),
    ("short_b_m3l3a8e8_i100e3_token_zlib", "B"),
    ("short_b_m3l4a6e4_body_token_zlib", "B"),
    ("short_b_m3l4a8e8_body_token_zlib", "B"),
    ("orig_a_aw", "A"),
    ("short_a_aw", "A"),
    ("short_a_sigma", "A"),
    ("short_a_srr4", "A"),
    ("short_a_srr8", "A"),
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


def print_sensitivity(label: str) -> None:
    payload = load(ROUND_DIR / f"live-sensitivity-{label}.json")
    if payload:
        print(
            f"{label} sensitivity: {payload['num_samples']} traces / "
            f"{payload['tokens']:,} tokens / {payload['linear_modules']} linear modules"
        )
    else:
        print(f"{label} sensitivity: MISSING")


def main() -> None:
    print("ROUND 13 EVIDENCE")
    print_sensitivity("original")
    print_sensitivity("short2500")
    training = load(ROUND_DIR / "live-short2500-training.json")
    if training:
        print(
            "short2500 source: "
            f"{training.get('kept_traces', '?')} examples; "
            f"{training.get('optimizer_steps', '?')} optimizer steps"
        )

    header = (
        f"{'candidate':<43}{'band':>6}{'tier':>8}{'n':>6}{'acc':>8}"
        f"{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    )
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        report = build(tag, band)
        if result is None:
            state = "SIZE-REJECTED" if band == "B" and report else "MISSING"
            print(f"{tag:<43}{band:>6}{state:>49}")
        else:
            tier, metrics = result
            finished = metrics.get("accuracy_when_finished")
            finished_text = "—" if finished is None else f"{finished:.3f}"
            print(
                f"{tag:<43}{band:>6}{tier:>8}{metrics['num_examples']:>6}"
                f"{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}"
                f"{metrics['truncation_rate']:>8.3f}"
                f"{metrics['mean_generated_tokens']:>11.0f}{finished_text:>10}"
            )
        if not report:
            continue
        if band == "B":
            output_vocab = report.get("output_vocab_size", report.get("vocab_size"))
            input_vocab = report.get("input_vocab_size", output_vocab)
            print(
                f"  physical artifact: {report['disk_bytes']:,} bytes; "
                f"raw {report.get('raw_artifact_bytes', report['disk_bytes']):,}; "
                f"lossless saving {report.get('lossless_savings_bytes', 0):,}; "
                f"recipe {report.get('recipe')}; vocab out/in {output_vocab:,}/{input_vocab:,}"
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
    for log in round_log_files(ROUND):
        for number, line in enumerate(log.read_text(errors="replace").splitlines(), 1):
            if DIAGNOSTIC.search(line):
                rows.append(f"{log.name}:{number}: {line}")
    print("\n".join(rows[:100]) if rows else "none")


if __name__ == "__main__":
    main()
