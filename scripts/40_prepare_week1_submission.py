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
    parser.add_argument("--github-username", default="safffrron")
    parser.add_argument("--hf-username", default="safffrron")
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
    parser.add_argument("--artifact-sha256", default=None)
    parser.add_argument("--artifact-disk-bytes", type=int, default=None)
    parser.add_argument(
        "--allow-remote-inputs",
        action="store_true",
        help="Build Git contents from recorded hashes when artifact/evidence live only on Pandu.",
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
    if missing and not args.allow_remote_inputs:
        raise SystemExit("missing finalized inputs:\n  " + "\n  ".join(missing))
    if not args.artifact.is_file() and (
        not args.artifact_sha256 or args.artifact_disk_bytes is None
    ):
        raise SystemExit(
            "missing local artifact requires --artifact-sha256 and --artifact-disk-bytes"
        )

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

    root_readme = args.github_root / "README.md"
    if not root_readme.exists():
        root_readme.write_text(
            f"# CS6013 submissions — {args.enrollment}\n\n"
            "Private weekly Efficient AI project submissions.\n\n"
            f"- [Week 01 / Track 1 / 40%]({args.enrollment}/Week01/Track1_40/Submission01)\n"
        )
    root_gitignore = args.github_root / ".gitignore"
    if not root_gitignore.exists():
        root_gitignore.write_text(
            "__pycache__/\n*.pyc\n*.pt\n*.ptz\n*.safetensors\n.env\n"
        )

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
    if args.evidence.is_file():
        copy_file(args.evidence, target / "results/weekly-evidence.json")
    if args.allocation_report.is_file():
        copy_file(args.allocation_report, target / "configs/block_adaptive_report.json")

    sidecar = args.artifact.with_suffix(args.artifact.suffix + ".json")
    manifest = {
        "schema": "eaimath-submission-manifest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "enrollment": args.enrollment,
        "week": 1,
        "track": 1,
        "compression_target": 40,
        "github_url": (
            f"https://github.com/{args.github_username}/CS6013/tree/main/"
            f"{args.enrollment}/Week01/Track1_40/Submission01"
        ),
        "hf_repository_name": f"{args.enrollment}-Week01-Track1-40-Submission01",
        "hf_url": (
            f"https://huggingface.co/{args.hf_username}/"
            f"{args.enrollment}-Week01-Track1-40-Submission01"
        ),
        "artifact_filename": args.artifact.name,
        "artifact_sha256": (
            sha256(args.artifact) if args.artifact.is_file() else args.artifact_sha256
        ),
        "artifact_disk_bytes": (
            args.artifact.stat().st_size
            if args.artifact.is_file()
            else args.artifact_disk_bytes
        ),
        "artifact_sidecar": json.loads(sidecar.read_text()) if sidecar.is_file() else None,
        "artifact_location": "Hugging Face repository; intentionally not copied into Git",
        "selection_commit": "c16ef5088336541c2a4ca7889e1936081cfab4ed",
    }
    (target / "results/artifact-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(target)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
