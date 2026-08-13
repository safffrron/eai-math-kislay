#!/usr/bin/env python3
"""Collect immutable Week-1 evidence and paired comparisons for the frozen C roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROSTER = (
    {
        "rank": 1,
        "candidate": "short_c_block64_activation",
        "label": "block64",
        "round": "r14_refinement_gsq",
        "tag": "short_c_block64_activation",
        "charged_bytes": 3_349_966_080,
    },
    {
        "rank": 2,
        "candidate": "short_c_block16_activation",
        "label": "block16",
        "round": "r14_refinement_gsq",
        "tag": "short_c_block16_activation",
        "charged_bytes": 3_349_992_448,
    },
    {
        "rank": 3,
        "candidate": "short_c_activation",
        "label": "per_tensor_activation",
        "round": "r13_discrete_allocation",
        "tag": "short_c_activation",
        "charged_bytes": 3_348_948_992,
    },
    {
        "rank": 4,
        "candidate": "short_c_block4_activation",
        "label": "block4",
        "round": "r14_refinement_gsq",
        "tag": "short_c_block4_activation",
        "charged_bytes": 3_349_999_616,
    },
    {
        "rank": 5,
        "candidate": "short2500_c_m5l6a8e4",
        "label": "fixed_m5l6a8e4",
        "round": "r12_learned_cross_band",
        "tag": "short2500_c_m5l6a8e4",
        "charged_bytes": 2_857_428_992,
    },
)

# These are tracked, frozen n=560 results. Older raw generations are deliberately
# gitignored and may not survive checkpoint cleanup, so the weekly manifest uses
# them as an honest fallback while labelling raw hashes unavailable.
ARCHIVED_CHECKPOINT = {
    "short_c_block64_activation": {
        "num_examples": 560,
        "accuracy": 0.929,
        "parse_rate": 0.961,
        "truncation_rate": 0.046,
        "mean_generated_tokens": 7622,
        "accuracy_when_finished": 0.972,
    },
    "short_c_block16_activation": {
        "num_examples": 560,
        "accuracy": 0.925,
        "parse_rate": 0.961,
        "truncation_rate": 0.046,
        "mean_generated_tokens": 7551,
        "accuracy_when_finished": 0.968,
    },
    "short_c_activation": {
        "num_examples": 560,
        "accuracy": 0.923,
        "parse_rate": 0.961,
        "truncation_rate": 0.041,
        "mean_generated_tokens": 7817,
        "accuracy_when_finished": 0.961,
    },
    "short_c_block4_activation": {
        "num_examples": 560,
        "accuracy": 0.921,
        "parse_rate": 0.954,
        "truncation_rate": 0.048,
        "mean_generated_tokens": 7363,
        "accuracy_when_finished": 0.968,
    },
    "short2500_c_m5l6a8e4": {
        "num_examples": 560,
        "accuracy": 0.916,
        "parse_rate": 0.950,
        "truncation_rate": 0.052,
        "mean_generated_tokens": 7805,
        "accuracy_when_finished": 0.966,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    parser.add_argument(
        "--artifact", type=Path, default=Path("checkpoints/week01_track1_40_block64.pt")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/weekly/week01/evidence.json")
    )
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            key = str(row["example_id"])
            if key in rows:
                raise ValueError(f"duplicate example_id {key!r} in {path}:{line_number}")
            rows[key] = row
    return rows


def mcnemar_exact(selected_only: int, candidate_only: int) -> float:
    discordant = selected_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = min(selected_only, candidate_only)
    probability = sum(math.comb(discordant, value) for value in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**discordant))


def paired(reference: Path, candidate: Path) -> dict[str, Any]:
    left = load_predictions(reference)
    right = load_predictions(candidate)
    if set(left) != set(right):
        missing_left = len(set(right) - set(left))
        missing_right = len(set(left) - set(right))
        raise ValueError(
            f"prediction ID mismatch: absent from selected={missing_left}, "
            f"absent from candidate={missing_right}"
        )
    both_correct = both_wrong = selected_only = candidate_only = 0
    for key in left:
        a = bool(left[key]["correct"])
        b = bool(right[key]["correct"])
        if a and b:
            both_correct += 1
        elif not a and not b:
            both_wrong += 1
        elif a:
            selected_only += 1
        else:
            candidate_only += 1
    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "selected_only_correct": selected_only,
        "candidate_only_correct": candidate_only,
        "mcnemar_exact_two_sided_p": mcnemar_exact(selected_only, candidate_only),
    }


def run_paths(experiments: Path, row: dict[str, Any], tier: str) -> tuple[Path, Path]:
    name = f"{row['tag']}_{tier}_t32768_rp120"
    directory = experiments / "rounds" / row["round"] / name
    return directory / "summary.json", directory / "generations.jsonl"


def materialize_sharded_generations(directory: Path) -> None:
    """Recover a deterministic merged JSONL from preserved shard outputs."""
    final = directory / "generations.jsonl"
    if final.is_file() or not (directory / "summary.json").is_file():
        return
    shard_files = sorted(
        directory.parent.glob(f"{directory.name}_shard*of*/generations.jsonl")
    )
    if not shard_files:
        return
    rows: list[dict[str, Any]] = []
    for path in shard_files:
        with path.open() as handle:
            rows.extend(json.loads(line) for line in handle)
    ids = [str(row["example_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate example IDs while merging {directory.name}")
    directory.mkdir(parents=True, exist_ok=True)
    with final.open("w") as handle:
        for row in sorted(rows, key=lambda item: str(item["example_id"])):
            handle.write(json.dumps(row) + "\n")
    print(f"recovered {len(rows)} raw generations from shards -> {final}")


def metric_record(summary_path: Path, generations_path: Path) -> dict[str, Any]:
    summary = load_json(summary_path)
    return {
        "run_name": summary.get("run_name"),
        "summary_path": str(summary_path),
        "summary_sha256": sha256(summary_path),
        "generations_path": str(generations_path),
        "generations_sha256": sha256(generations_path),
        "overall": summary["overall"],
        "by_source": summary["by_source"],
    }


def required_or_missing(paths: tuple[Path, ...], allow_missing: bool) -> list[str]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing and not allow_missing:
        lines = "\n  ".join(missing)
        raise SystemExit(f"missing weekly evidence:\n  {lines}")
    return missing


def main() -> None:
    args = parse_args()
    for row in ROSTER:
        for tier in ("gate", "checkpoint"):
            summary_path, _ = run_paths(args.experiments, row, tier)
            materialize_sharded_generations(summary_path.parent)
    all_required: list[Path] = []
    physical_root = args.experiments / "rounds" / "weekly_w01_track1_40"
    physical_runs = {
        tier: physical_root / f"physical_block64_{tier}_t32768_rp120"
        for tier in ("gate", "checkpoint", "holdout")
    }
    for directory in physical_runs.values():
        materialize_sharded_generations(directory)
    for directory in physical_runs.values():
        all_required.extend((directory / "summary.json", directory / "generations.jsonl"))
    all_required.append(args.artifact)
    missing = required_or_missing(tuple(all_required), args.allow_missing)

    candidates: list[dict[str, Any]] = []
    _, selected_checkpoint_generations = run_paths(
        args.experiments, ROSTER[0], "checkpoint"
    )
    for row in ROSTER:
        record = dict(row)
        record["tiers"] = {}
        for tier in ("gate", "checkpoint"):
            summary_path, generations_path = run_paths(args.experiments, row, tier)
            if summary_path.is_file() and generations_path.is_file():
                record["tiers"][tier] = metric_record(summary_path, generations_path)
        if "checkpoint" not in record["tiers"]:
            record["tiers"]["checkpoint"] = {
                "run_name": f"{row['tag']}_checkpoint_t32768_rp120",
                "evidence_source": "tracked frozen round summary",
                "raw_generations": "unavailable; generated before weekly hash protocol",
                "overall": ARCHIVED_CHECKPOINT[row["candidate"]],
                "by_source": {},
            }
        checkpoint = record["tiers"].get("checkpoint")
        if checkpoint and selected_checkpoint_generations.is_file():
            record["paired_vs_selected_checkpoint"] = paired(
                selected_checkpoint_generations, Path(checkpoint["generations_path"])
            )
        candidates.append(record)

    physical: dict[str, Any] = {"candidate": "physical_block64"}
    for tier, directory in physical_runs.items():
        summary_path = directory / "summary.json"
        generations_path = directory / "generations.jsonl"
        if summary_path.is_file() and generations_path.is_file():
            physical.setdefault("tiers", {})[tier] = metric_record(
                summary_path, generations_path
            )
    artifact_sidecar = args.artifact.with_suffix(args.artifact.suffix + ".json")
    if args.artifact.is_file():
        physical["artifact"] = {
            "path": str(args.artifact),
            "sha256": sha256(args.artifact),
            "disk_bytes": args.artifact.stat().st_size,
            "sidecar": load_json(artifact_sidecar) if artifact_sidecar.is_file() else None,
        }
    physical_checkpoint = physical.get("tiers", {}).get("checkpoint")
    if physical_checkpoint and selected_checkpoint_generations.is_file():
        physical["paired_vs_expanded_checkpoint"] = paired(
            selected_checkpoint_generations,
            Path(physical_checkpoint["generations_path"]),
        )

    evidence = {
        "schema": "eaimath-weekly-evidence-v1",
        "week": 1,
        "track": 1,
        "compression_target": 40,
        "selected_candidate": "short_c_block64_activation",
        "selection_commit": "c16ef5088336541c2a4ca7889e1936081cfab4ed",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation": {"max_new_tokens": 32768, "repetition_penalty": 1.20},
        "candidates": candidates,
        "physical_selected": physical,
        "missing": missing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2))

    print("WEEK 1 / TRACK 1_40 EVIDENCE")
    print("candidate                         gate   checkpoint   sel-only   cand-only   p")
    print("-" * 82)
    for row in candidates:
        tiers = row["tiers"]
        gate = tiers.get("gate", {}).get("overall", {}).get("accuracy")
        checkpoint = tiers.get("checkpoint", {}).get("overall", {}).get("accuracy")
        flips = row.get("paired_vs_selected_checkpoint", {})
        values = (
            f"{row['label']:<32} "
            f"{gate if gate is not None else float('nan'):>5.3f}   "
            f"{checkpoint if checkpoint is not None else float('nan'):>8.3f}   "
            f"{flips.get('selected_only_correct', 0):>8}   "
            f"{flips.get('candidate_only_correct', 0):>9}   "
            f"{flips.get('mcnemar_exact_two_sided_p', float('nan')):.4f}"
        )
        print(values)
    for tier, record in physical.get("tiers", {}).items():
        overall = record["overall"]
        print(
            f"physical block64 {tier}: n={overall['num_examples']} "
            f"acc={overall['accuracy']:.3f} parse={overall['parse_rate']:.3f} "
            f"trunc={overall['truncation_rate']:.3f}"
        )
    if missing:
        print(f"INCOMPLETE: {len(missing)} required files missing")
    else:
        print(f"complete evidence written to {args.output}")


if __name__ == "__main__":
    main()
