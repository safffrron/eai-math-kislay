#!/usr/bin/env python3
"""Build verified chosen/rejected math trajectories for Round 33.

Chosen responses come only from the existing verifier-correct training traces.
Rejected responses are fresh R13 rollouts under the deployed greedy+rp1.20
policy.  Evaluation snapshots are never used for training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


TOKEN = re.compile(r"[A-Za-z_]+|\d+(?:\.\d+)?|[+*/=.-]")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--generations", type=Path, nargs="+", required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def repeat_ratio(text: str, width: int = 6) -> float:
    tokens = TOKEN.findall(text[-16000:].casefold())
    if len(tokens) < width * 2:
        return 0.0
    grams = [tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def load_traces(path: Path) -> dict[str, dict]:
    rows = {}
    for raw in path.open():
        row = json.loads(raw)
        problem = str(row.get("problem") or "").strip()
        chosen = str(row.get("completion") or row.get("response") or "").strip()
        if not problem or not chosen:
            continue
        digest = hashlib.sha256(problem.encode()).hexdigest()
        rows.setdefault(digest, {**row, "problem": problem, "completion": chosen})
    return rows


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> None:
    args = arguments()
    for path in (args.pairs, args.anchors, args.report):
        if path.exists():
            raise SystemExit(f"refusing to overwrite frozen preference data: {path}")
    traces = load_traces(args.traces)
    snapshot = {str(row["example_id"]): row for row in load_jsonl(args.snapshot)}
    generated = []
    for path in args.generations:
        rows = {str(row["example_id"]): row for row in load_jsonl(path)}
        missing = set(snapshot) - set(rows)
        if missing:
            raise SystemExit(f"{path} misses {len(missing)} snapshot examples")
        generated.append((path, rows))

    failure_counts = Counter()
    per_problem_failures = defaultdict(int)
    pairs = []
    anchors = []
    seen_rejected = set()
    for example_id, example in snapshot.items():
        digest = str((example.get("metadata") or {}).get("problem_sha256") or "")
        trace = traces.get(digest)
        if trace is None:
            raise SystemExit(f"snapshot trace digest missing from source: {example_id}")
        anchor = {
            "example_id": example_id,
            "problem": example["problem"],
            "answer": example["answer"],
            "chosen": trace["completion"],
            "chosen_tokens_reported": trace.get("num_tokens"),
            "source": "verified_trace",
        }
        anchors.append(anchor)
        for path, rows in generated:
            row = rows[example_id]
            if bool(row.get("correct")):
                failure_counts["student_correct"] += 1
                continue
            rejected = str(row.get("response") or "").strip()
            if not rejected:
                failure_counts["empty_rejected"] += 1
                continue
            # Count rollout-level failure before deduplicating the response.
            # Two byte-identical failures are one training pair but still a
            # stable failure of the deployed policy in both populations.
            per_problem_failures[example_id] += 1
            key = (example_id, hashlib.sha256(rejected.encode()).hexdigest())
            if key in seen_rejected:
                failure_counts["duplicate_rejected"] += 1
                continue
            seen_rejected.add(key)
            ratio = repeat_ratio(rejected)
            if not bool(row.get("finished")):
                category = "truncated_loop" if ratio >= 0.35 else "truncated_search"
            else:
                category = "finished_wrong"
            failure_counts[category] += 1
            pairs.append({
                **anchor,
                "rejected": rejected,
                "rejected_source": str(path),
                "failure_category": category,
                "tail_repeat_ratio": round(ratio, 6),
                "rejected_tokens": row.get("num_generated_tokens"),
                "stable_failure": False,
            })
    rollout_count = len(generated)
    for row in pairs:
        row["stable_failure"] = per_problem_failures[row["example_id"]] == rollout_count
        row["route_weight"] = (
            2.0 if row["failure_category"] == "truncated_loop" else
            1.5 if row["stable_failure"] else 1.0
        )

    args.pairs.parent.mkdir(parents=True, exist_ok=True)
    with args.pairs.open("w") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.anchors.open("w") as handle:
        for row in anchors:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "format": "eaimath-round33-preferences-v1",
        "traces": str(args.traces), "snapshot": str(args.snapshot),
        "generations": [str(path) for path, _ in generated],
        "snapshot_examples": len(snapshot), "anchors": len(anchors),
        "pairs": len(pairs), "stable_failure_problems": sum(
            value == rollout_count for value in per_problem_failures.values()
        ),
        "categories": dict(failure_counts),
        "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
        "anchors_sha256": hashlib.sha256(args.anchors.read_bytes()).hexdigest(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
