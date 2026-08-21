#!/usr/bin/env python3
"""Freeze the Round-25 candidate selected from matched n=100 gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CANDIDATES = (
    "b_code_all_r2_d1_uniform",
    "b_code_attn_r4_d1_uniform",
    "b_code_gdn_r8_d1_tail",
    "b_code_all_r4_d2_tail",
)


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("overall")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for candidate in CANDIDATES:
        metrics = load(args.round_dir / f"{candidate}_gate_t32768_rp120" / "summary.json")
        if metrics is None:
            continue
        score = (
            float(metrics["accuracy"]),
            -float(metrics["truncation_rate"]),
            float(metrics["parse_rate"]),
        )
        rows.append((score, candidate, metrics))
    selected = max(rows)[1] if rows else None
    payload = {
        "format": "eaimath-r25-gate-selection-v1",
        "rule": "maximize n=100 accuracy, then minimize truncation, then maximize parse",
        "selected": selected,
        "eligible": [row[1] for row in sorted(rows, reverse=True)],
        "gates": {row[1]: row[2] for row in rows},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
