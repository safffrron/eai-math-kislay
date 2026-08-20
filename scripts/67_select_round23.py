#!/usr/bin/env python3
"""Freeze Week-2 band selections before any Round-23 holdout is opened."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROUND = Path("experiments/rounds/r23_week2_checkpoint")
OUTPUT = Path("experiments/weekly/week02/selection-precommit.json")
ROSTER = (
    ("b_r18_jsd", "B", 1_657_231_034),
    ("b_r13_base", "B", 1_626_680_806),
    ("c_r18_tail", "C", 3_359_426_040),
    ("c_r16_raw", "C", 3_350_409_198),
    ("c_w01_block64", "C", 3_350_387_629),
)
REPRESENTATIONS = {
    "b_r18_jsd": (
        Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"),
        Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json"),
        Path("checkpoints/r18/adapters/b_postq_jsd_r8"),
    ),
    "b_r13_base": (
        Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz"),
        Path("checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json"),
    ),
    "c_r18_tail": (Path("checkpoints/r18/artifacts/c_nested_tail.pt"),),
    "c_r16_raw": (Path("checkpoints/r16/artifacts/c_physical_raw_seed1501.pt"),),
    "c_w01_block64": (Path("checkpoints/week01_track1_40_block64.pt"),),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physical-only",
        action="store_true",
        help="Audit exact retained representation bytes/hashes without requiring evaluations.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_summary(candidate: str, tier: str) -> tuple[Path, dict[str, Any]]:
    path = ROUND / f"{candidate}_{tier}_t32768_rp120" / "summary.json"
    if not path.is_file():
        raise SystemExit(f"cannot freeze selection; missing {path}")
    payload = json.loads(path.read_text())
    expected = {"gate": 100, "checkpoint": 560}[tier]
    actual = int(payload["overall"]["num_examples"])
    if actual != expected:
        raise SystemExit(f"{path} has n={actual}; expected {expected}")
    return path, payload


def physical_manifest(candidate: str, expected_bytes: int) -> list[dict[str, Any]]:
    files: list[Path] = []
    for path in REPRESENTATIONS[candidate]:
        if path.is_dir():
            files.extend(sorted(child for child in path.rglob("*") if child.is_file()))
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"missing physical representation for {candidate}: {path}")
    actual_bytes = sum(path.stat().st_size for path in files)
    if actual_bytes != expected_bytes:
        raise SystemExit(
            f"charged-byte mismatch for {candidate}: {actual_bytes:,} != {expected_bytes:,}"
        )
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in files
    ]


def selection_key(row: dict[str, Any]) -> tuple[float, float, float, int, int]:
    metrics = row["checkpoint"]["overall"]
    # The final integer makes roster order a deterministic last tie breaker.
    return (
        float(metrics["accuracy"]),
        -float(metrics["truncation_rate"]),
        float(metrics.get("accuracy_when_finished") or 0.0),
        -int(row["charged_bytes"]),
        -int(row["roster_order"]),
    )


def build_payload() -> dict[str, Any]:
    candidates = []
    for order, (candidate, band, charged_bytes) in enumerate(ROSTER):
        record: dict[str, Any] = {
            "candidate": candidate,
            "band": band,
            "target_percent": {"B": 20, "C": 40}[band],
            "charged_bytes": charged_bytes,
            "roster_order": order,
            "physical_files": physical_manifest(candidate, charged_bytes),
        }
        for tier in ("gate", "checkpoint"):
            path, summary = load_summary(candidate, tier)
            record[tier] = {
                "path": str(path),
                "sha256": sha256(path),
                "overall": summary["overall"],
                "by_source": summary.get("by_source", {}),
            }
        candidates.append(record)
    selections = {
        band: max((row for row in candidates if row["band"] == band), key=selection_key)[
            "candidate"
        ]
        for band in ("B", "C")
    }
    return {
        "format": "eaimath-week2-selection-precommit-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "holdout_opened": False,
        "selection_rule": (
            "Within each band: checkpoint accuracy, then lower checkpoint truncation, "
            "then higher checkpoint accuracy|finished, then smaller charged bytes, then "
            "frozen roster order. Holdout is descriptive and cannot alter selection."
        ),
        "settings": {"max_new_tokens": 32768, "repetition_penalty": 1.20},
        "candidates": candidates,
        "selected": selections,
    }


def immutable_view(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "created_at"}


def main() -> None:
    args = parse_args()
    if args.physical_only:
        print("ROUND 23 PHYSICAL ROSTER AUDIT")
        for candidate, band, charged_bytes in ROSTER:
            files = physical_manifest(candidate, charged_bytes)
            print(
                f"{candidate} ({band}): {charged_bytes:,} bytes across {len(files)} files; "
                f"sha256={files[0]['sha256'][:16]}..."
            )
        print("physical roster audit passed")
        return
    payload = build_payload()
    if OUTPUT.is_file():
        existing = json.loads(OUTPUT.read_text())
        if immutable_view(existing) != immutable_view(payload):
            raise SystemExit(
                f"REFUSING TO ALTER FROZEN SELECTION: {OUTPUT}\n"
                "Move it aside only if the entire weekly bake-off is intentionally restarted."
            )
        print(f"verified immutable Week-2 precommit: {OUTPUT}")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"froze Week-2 selection before holdout: {OUTPUT}")
    print(json.dumps(payload["selected"], indent=2))


if __name__ == "__main__":
    main()
