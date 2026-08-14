#!/usr/bin/env python3
"""Print the paste-ready evidence block for Round 14."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eaimath.workspace import round_log_files

ROUND = "r14_refinement_gsq"
ROOT = Path("experiments/rounds") / ROUND
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|fallback|ABORT|FAILED", re.I)
CANDIDATES = (
    *((f"short_c_block{block}_activation", "C") for block in (64, 16, 4)),
    *((f"short_b_m3l4a8e8_{variant}_token_zlib", "B") for variant in ("i60e4", "i100e3", "i160e2")),
    *((f"short_b_m3l4a{bits}e8_body_token_zlib", "B") for bits in (9, 10, 11)),
    ("gsq_2bit_a", "A-control"), ("gsq_ternary_a", "A"), ("gsq_binary_a", "A"),
)
TIERS = (("screen_n12", "n=12"), ("signal_n30", "n=30"), ("gate", "n=100"), ("checkpoint", "n=560"))


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def deepest(tag: str):
    for suffix, label in reversed(TIERS):
        payload = load(ROOT / f"{tag}_{suffix}_t32768_rp120" / "summary.json")
        if payload:
            return label, payload["overall"]
    return None


def main() -> None:
    print("ROUND 14 EVIDENCE")
    header = f"{'candidate':<47}{'band':>10}{'tier':>8}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    print(header)
    print("-" * len(header))
    for tag, band in CANDIDATES:
        result = deepest(tag)
        report = load(ROOT / f"live-{tag}-{'artifact' if band == 'B' else 'build'}.json")
        if result is None:
            state = "SIZE-REJECTED" if band == "B" and report else "MISSING"
            print(f"{tag:<47}{band:>10}{state:>49}")
        else:
            tier, metrics = result
            finished = metrics.get("accuracy_when_finished")
            fin = "—" if finished is None else f"{finished:.3f}"
            print(f"{tag:<47}{band:>10}{tier:>8}{metrics['num_examples']:>6}{metrics['accuracy']:>8.3f}{metrics['parse_rate']:>8.3f}{metrics['truncation_rate']:>8.3f}{metrics['mean_generated_tokens']:>11.0f}{fin:>10}")
        if not report:
            continue
        if band == "C":
            print(f"  allocation {report['total_bytes']:,}; margin {report['margin_bytes']:,}; row block {report['row_block']}; selector bytes {report['selector_bytes']:,}")
        elif band == "B":
            print(f"  physical {report['disk_bytes']:,}; raw {report.get('raw_artifact_bytes', report['disk_bytes']):,}; saving {report.get('lossless_savings_bytes', 0):,}; recipe {report.get('recipe')}")
        else:
            print(f"  projected representation {report['projected_representation_bytes']:,}; margin {report['margin_bytes']:,}; packed tensors {report['body']['packed_tensors']}; predictor cosine {report['predictor']['heldout_mean_cosine']:.6f}")
    print("\nDIAGNOSTICS")
    rows = []
    for log in round_log_files(ROUND):
        rows.extend(
            f"{log.name}:{i}: {line}"
            for i, line in enumerate(log.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(rows[:120]) if rows else "none")


if __name__ == "__main__":
    main()
