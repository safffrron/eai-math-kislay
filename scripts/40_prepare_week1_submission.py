#!/usr/bin/env python3
"""Materialize the prescribed private CS6013 Week01 submission directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrollment", required=True)
    parser.add_argument("--github-root", type=Path, required=True)
    parser.add_argument(
        "--artifact", type=Path, default=Path("checkpoints/week01_track1_40_block64.pt")
    )
    parser.add_argument(
        "--evidence", type=Path, default=Path("experiments/weekly/week01/evidence.json")
    )
    parser.add_argument(
        "--allocation-report",
        type=Path,
        default=Path("checkpoints/r14_short_c_block64_activation/block_adaptive_report.json"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.enrollment):
        raise SystemExit("enrollment may contain only letters, digits, underscore, and hyphen")
    required = (args.artifact, args.evidence, args.allocation_report)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing finalized inputs:\n  " + "\n  ".join(missing))

    target = (
        args.github_root
        / args.enrollment
        / "Week01"
        / "Track1_40"
        / "Submission01"
    )
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty submission: {target}")
    target.mkdir(parents=True, exist_ok=True)

    scaffold = Path("submissions/week01_track1_40")
    for source in scaffold.rglob("*"):
        if source.is_file() and "__pycache__" not in source.parts and source.suffix != ".pyc":
            copy_file(source, target / source.relative_to(scaffold))
    shutil.copytree(
        "src/eaimath",
        target / "src/eaimath",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for script in (
        "02_baseline_eval.py",
        "03_merge_shards.py",
        "09_brevity_sft.py",
        "30_capture_sensitivity.py",
        "33_build_block_adaptive_c.py",
        "36_pack_block_adaptive_c.py",
        "37_restore_block_adaptive_c.py",
        "38_validate_block_adaptive_c.py",
        "run_sharded.sh",
    ):
        copy_file(Path("scripts") / script, target / "scripts" / script)
    copy_file(args.evidence, target / "results/weekly-evidence.json")
    copy_file(args.allocation_report, target / "configs/block_adaptive_report.json")

    sidecar = args.artifact.with_suffix(args.artifact.suffix + ".json")
    manifest = {
        "schema": "eaimath-submission-manifest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "enrollment": args.enrollment,
        "week": 1,
        "track": 1,
        "compression_target": 40,
        "hf_repository_name": f"{args.enrollment}-Week01-Track1-40-Submission01",
        "artifact_filename": args.artifact.name,
        "artifact_sha256": sha256(args.artifact),
        "artifact_disk_bytes": args.artifact.stat().st_size,
        "artifact_sidecar": json.loads(sidecar.read_text()) if sidecar.is_file() else None,
        "artifact_location": "Hugging Face repository; intentionally not copied into Git",
        "selection_commit": "c16ef5088336541c2a4ca7889e1936081cfab4ed",
    }
    (target / "results/artifact-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(target)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
