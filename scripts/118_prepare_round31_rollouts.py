#!/usr/bin/env python3
"""Freeze a leakage-free problem snapshot for on-policy student rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from eaimath.answers import extract_answer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--num-problems", type=int, default=384)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--id-prefix", default="r31-train")
    parser.add_argument("--format-name", default="eaimath-r31-rollout-snapshot-v1")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.out.exists() or args.report.exists():
        raise SystemExit("refusing to overwrite frozen Round-31 rollout snapshot")
    rows: dict[str, dict] = {}
    malformed = 0
    with args.traces.open() as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            problem = str(row.get("problem") or "").strip()
            completion = str(row.get("completion") or row.get("response") or "").strip()
            answer = str(row.get("answer") or "").strip() or (extract_answer(completion) or "")
            if not problem or not completion or not answer:
                malformed += 1
                continue
            digest = hashlib.sha256(problem.encode()).hexdigest()
            rows.setdefault(digest, {"problem": problem, "answer": answer})
    values = list(rows.items())
    random.Random(args.seed).shuffle(values)
    selected = values[: args.num_problems]
    if len(selected) < args.num_problems:
        raise SystemExit(
            f"only {len(selected)} usable unique traces; requested {args.num_problems}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for index, (digest, row) in enumerate(selected):
            record = {
                "example_id": f"{args.id_prefix}:{index:04d}:{digest[:12]}",
                "problem": row["problem"],
                "answer": row["answer"],
                "source": "r31_student_visited_train",
                "metadata": {"problem_sha256": digest},
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "format": args.format_name,
        "source": str(args.traces),
        "usable_unique": len(values),
        "selected": len(selected),
        "seed": args.seed,
        "malformed_or_ineligible": malformed,
        "snapshot_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
