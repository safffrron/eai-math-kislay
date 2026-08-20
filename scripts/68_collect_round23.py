#!/usr/bin/env python3
"""Collect hashed all-protocol evidence for the Round-23 Week-2 bake-off."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eaimath.workspace import round_log_files


ROUND_NAME = "r23_week2_checkpoint"
ROUND = Path("experiments/rounds") / ROUND_NAME
PRECOMMIT = Path("experiments/weekly/week02/selection-precommit.json")
OUTPUT = Path("experiments/weekly/week02/evidence.json")
TIERS = ("gate", "checkpoint", "holdout")
EXPECTED_N = {"gate": 100, "checkpoint": 560, "holdout": 63}
DIAGNOSTIC = re.compile(r"ERROR|WARNING|Traceback|ABORT|FAILED", re.I)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"missing Round-23 evidence: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise SystemExit(f"expected JSON object: {path}")
    return value


def predictions(path: Path) -> dict[str, bool]:
    rows: dict[str, bool] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = str(row["example_id"])
            if key in rows:
                raise SystemExit(f"duplicate example id {key} in {path}")
            rows[key] = bool(row["correct"])
    return rows


def exact_binomial(left: int, right: int) -> float:
    n = left + right
    if n == 0:
        return 1.0
    low = min(left, right)
    return min(1.0, 2 * sum(math.comb(n, index) for index in range(low + 1)) / 2**n)


def paired(left: Path, right: Path) -> dict[str, Any]:
    a, b = predictions(left), predictions(right)
    if set(a) != set(b):
        raise SystemExit(f"paired ID mismatch: {left} vs {right}")
    left_only = sum(a[key] and not b[key] for key in a)
    right_only = sum(b[key] and not a[key] for key in a)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": left_only + right_only,
        "mcnemar_exact_two_sided_p": exact_binomial(left_only, right_only),
    }


def run_paths(candidate: str, tier: str) -> tuple[Path, Path]:
    root = ROUND / f"{candidate}_{tier}_t32768_rp120"
    return root / "summary.json", root / "generations.jsonl"


def main() -> None:
    precommit = load(PRECOMMIT)
    if precommit.get("holdout_opened") is not False:
        raise SystemExit("selection precommit does not attest a sealed holdout")
    records = []
    earliest_holdout_mtime = float("inf")
    for frozen in precommit["candidates"]:
        row = {
            "candidate": frozen["candidate"],
            "band": frozen["band"],
            "charged_bytes": frozen["charged_bytes"],
            "physical_files": frozen["physical_files"],
            "tiers": {},
        }
        for tier in TIERS:
            summary_path, generations_path = run_paths(frozen["candidate"], tier)
            summary = load(summary_path)
            if not generations_path.is_file():
                raise SystemExit(f"missing Round-23 generations: {generations_path}")
            actual_n = int(summary["overall"]["num_examples"])
            if actual_n != EXPECTED_N[tier]:
                raise SystemExit(f"{summary_path} has n={actual_n}; expected {EXPECTED_N[tier]}")
            if tier in ("gate", "checkpoint"):
                expected_hash = frozen[tier]["sha256"]
                if sha256(summary_path) != expected_hash:
                    raise SystemExit(f"precommit input changed after selection: {summary_path}")
            else:
                earliest_holdout_mtime = min(earliest_holdout_mtime, summary_path.stat().st_mtime)
            row["tiers"][tier] = {
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "generations": str(generations_path),
                "generations_sha256": sha256(generations_path),
                "overall": summary["overall"],
                "by_source": summary.get("by_source", {}),
            }
        records.append(row)
    if PRECOMMIT.stat().st_mtime > earliest_holdout_mtime:
        raise SystemExit("selection precommit is newer than holdout evidence; seal is invalid")

    comparisons = []
    for band in ("B", "C"):
        selected = precommit["selected"][band]
        for row in records:
            if row["band"] != band or row["candidate"] == selected:
                continue
            contrast = {"band": band, "selected": selected, "candidate": row["candidate"]}
            for tier in ("checkpoint", "holdout"):
                left = run_paths(selected, tier)[1]
                right = run_paths(row["candidate"], tier)[1]
                contrast[tier] = paired(left, right)
            comparisons.append(contrast)

    payload = {
        "format": "eaimath-week2-evidence-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_precommit": str(PRECOMMIT),
        "selection_precommit_sha256": sha256(PRECOMMIT),
        "selected": precommit["selected"],
        "candidates": records,
        "paired_comparisons": comparisons,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")

    print("ROUND 23 / WEEK 2 EVIDENCE")
    print(f"precommitted winners: B={precommit['selected']['B']}; C={precommit['selected']['C']}")
    header = f"{'candidate':<19}{'band':>6}{'tier':>12}{'n':>6}{'acc':>8}{'parse':>8}{'trunc':>8}{'mean tok':>11}{'acc|fin':>10}"
    print(header)
    print("-" * len(header))
    for row in records:
        for tier in TIERS:
            metrics = row["tiers"][tier]["overall"]
            finished = metrics.get("accuracy_when_finished")
            fin = "—" if finished is None else f"{finished:.3f}"
            print(
                f"{row['candidate']:<19}{row['band']:>6}{tier:>12}"
                f"{metrics['num_examples']:>6}{metrics['accuracy']:>8.3f}"
                f"{metrics['parse_rate']:>8.3f}{metrics['truncation_rate']:>8.3f}"
                f"{metrics['mean_generated_tokens']:>11.0f}{fin:>10}"
            )
    print("\nPAIRED CHECKPOINT/HOLDOUT CONTRASTS")
    for row in comparisons:
        print(
            f"{row['band']} {row['selected']} vs {row['candidate']}: "
            f"checkpoint selected-only/new-only={row['checkpoint']['left_only']}/"
            f"{row['checkpoint']['right_only']} p={row['checkpoint']['mcnemar_exact_two_sided_p']:.6f}; "
            f"holdout={row['holdout']['left_only']}/{row['holdout']['right_only']} "
            f"p={row['holdout']['mcnemar_exact_two_sided_p']:.6f}"
        )
    print("\nPHYSICAL REPRESENTATION MANIFEST")
    for row in records:
        files = ", ".join(
            f"{Path(item['path']).name}={item['bytes']:,}B:{item['sha256'][:12]}"
            for item in row["physical_files"]
        )
        print(f"{row['candidate']}: charged={row['charged_bytes']:,}; {files}")

    print("\nPER-DATASET CHECKPOINT AND HOLDOUT")
    for row in records:
        for tier in ("checkpoint", "holdout"):
            fields = "; ".join(
                f"{name} n={metrics['num_examples']} acc={metrics['accuracy']:.3f} "
                f"trunc={metrics['truncation_rate']:.3f}"
                for name, metrics in sorted(row["tiers"][tier]["by_source"].items())
            )
            print(f"{row['candidate']} {tier}: {fields}")

    print("\nSTAGE TIMINGS")
    progress_path = Path(".work/r23/progress.json")
    if progress_path.is_file():
        state = load(progress_path)
        completed = [
            (task["finished_at"] - task.get("started_at", task["finished_at"]), task)
            for task in state["tasks"]
            if task.get("status") == "done" and task.get("finished_at")
        ]
        done = sum(task["status"] in {"done", "skipped"} for task in state["tasks"])
        print(f"{done}/{len(state['tasks'])} stages complete")
        for seconds, task in sorted(completed, reverse=True)[:12]:
            print(f"  {task['key']}: {seconds / 60:.1f} min")
    else:
        print("progress state missing")
    print("\nDIAGNOSTICS")
    diagnostics = []
    for path in round_log_files(ROUND_NAME):
        diagnostics.extend(
            f"{path.name}:{number}: {line}"
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
            if DIAGNOSTIC.search(line)
        )
    print("\n".join(diagnostics[:200]) if diagnostics else "none")
    print(f"\nimmutable evidence: {OUTPUT}")


if __name__ == "__main__":
    main()
