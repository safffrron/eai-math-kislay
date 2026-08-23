#!/usr/bin/env python3
"""Dry-run-first cleanup after the frozen Week-2 submission.

Only paths named in the allow-lists below can be removed.  Before presenting
or applying the plan, the script verifies the retained Week-2 artifacts and
their published SHA-256 hashes.  Raw logs can optionally be compressed into a
single local archive before their source directories are removed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
from pathlib import Path


EXPECTED_HASHES = {
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz": "2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json": "3b4ad01e01b0f72d05c92ae00c4457adc2a85b1d80749837b980039cf107a9a2",
    "r18/artifacts/c_nested_tail.pt": "fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0",
}

# These are the compact winners and expensive reusable inputs for Week 3.
REQUIRED_RETAINED = (
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.json",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json",
    "r14_qwen3.5_short2500",
    "r16/source/c_seed1501_allocation/block_adaptive_report.json",
    "r18/artifacts/c_nested_tail.pt",
    "r18/artifacts/c_nested_tail.pt.json",
    "r18/adapters/b_postq_jsd_r8",
    "r18/packages/b_postq_jsd_r8.json",
)

RETAIN_IF_PRESENT = (
    "r15/sensitivity",
    "r16/source/c_seed1501_allocation",
    "r17/sensitivity",
    "r17/allocations",
    "r18/allocations",
    "r18/sensitivity",
)

# Reproducible rejects, expanded restores, or frozen copies already published
# to Hugging Face.  Never replace this list with a glob.
CHECKPOINT_REMOVE = (
    "r14_short_c_block64_activation",
    "r14_short_sensitivity.pt",
    "r14_short_sensitivity.pt.json",
    "r15/artifacts",
    "r15/source",
    "r16/artifacts",
    "r16/candidates",
    "r16/source/b_short_m16l16a8e8",
    "r17/artifacts",
    "r17/restores",
    "r18/restores",
    "r18/teacher",
    "r18/adapters/b_postq_hard_r8",
    "r18/adapters/b_postq_kl_r8",
    "r18/adapters/b_postq_mixed_r8",
    "r18/packages/b_postq_hard_r8.json",
    "r18/packages/b_postq_kl_r8.json",
    "r18/packages/b_postq_mixed_r8.json",
    "r19",
    "r20",
    "r21",
    "r22",
    "r23",
    "week01_track1_40_block64.pt",
    "week01_track1_40_block64.pt.json",
)

CACHE_REMOVE = (
    ".pytest_cache",
    ".ruff_cache",
    "scripts/__pycache__",
    "tests/__pycache__",
    ".round11",
    ".round12",
    ".round13",
    ".round14",
    ".work/r15",
    ".work/r16",
    ".work/r17",
    ".work/r18",
    ".work/r19",
    ".work/r20",
    ".work/r21",
    ".work/r22",
    ".work/r23",
)

ROUND_LOGS = (
    "experiments/logs",
    "experiments/rounds/r15_reasoning_aware/logs",
    "experiments/rounds/r16_physical_causal/logs",
    "experiments/rounds/r17_fisher_physical/logs",
    "experiments/rounds/r18_checkpoint_refinement/logs",
    "experiments/rounds/r19_replication_distillation/logs",
    "experiments/rounds/r20_heldout_structural/logs",
    "experiments/rounds/r21_grid_codebooks/logs",
    "experiments/rounds/r22_entropy_stochastic/logs",
    "experiments/rounds/r23_week2_checkpoint/logs",
)

LOG_ARCHIVE = "experiments/log-archives/week02_completed_logs.tar.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--include-caches",
        action="store_true",
        help="also remove exact completed-round tool and Python cache paths",
    )
    parser.add_argument(
        "--archive-logs",
        action="store_true",
        help="tar completed raw logs before removing their source directories",
    )
    return parser.parse_args()


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(row.lstat().st_size for row in path.rglob("*") if row.is_file())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_root(project_root: Path) -> Path:
    if not (project_root / "pyproject.toml").is_file():
        raise SystemExit(f"refusing unexpected project root: {project_root}")
    checkpoint_root = project_root / "checkpoints"
    if not checkpoint_root.is_dir():
        raise SystemExit(f"checkpoint directory is missing: {checkpoint_root}")
    weekly = project_root / "docs/weekly/WEEKLY-CHECKPOINT-2.md"
    if not weekly.is_file() or "ARTIFACTS PUBLISHED AND FROZEN" not in weekly.read_text():
        raise SystemExit("Week-2 publication is not frozen; cleanup is locked")

    missing = [name for name in REQUIRED_RETAINED if not (checkpoint_root / name).exists()]
    if missing:
        raise SystemExit(
            "retained Week-2 prerequisite missing; cleanup is locked:\n  " + "\n  ".join(missing)
        )
    for name, expected in EXPECTED_HASHES.items():
        path = checkpoint_root / name
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"retained artifact hash mismatch; cleanup is locked:\n"
                f"  {name}\n  expected {expected}\n  actual   {actual}"
            )
    return checkpoint_root


def remove_exact(paths: list[Path]) -> None:
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def archive_logs(project_root: Path, sources: list[Path]) -> tuple[Path, int]:
    archive = project_root / LOG_ARCHIVE
    if archive.exists():
        raise SystemExit(
            f"log archive already exists while source logs remain: {archive}\n"
            "move or inspect it before retrying; nothing was deleted"
        )
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    source_files = sum(1 for src in sources for row in src.rglob("*") if row.is_file())
    try:
        with tarfile.open(temporary, "w:gz") as bundle:
            for source in sources:
                bundle.add(source, arcname=source.relative_to(project_root))
        with tarfile.open(temporary, "r:gz") as bundle:
            archived_files = sum(1 for member in bundle.getmembers() if member.isfile())
        if archived_files != source_files:
            raise RuntimeError(
                f"archive verification failed: expected {source_files} files, found {archived_files}"
            )
        os.replace(temporary, archive)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    remove_exact(sources)
    return archive, source_files


def report_paths(label: str, paths: list[Path], action: str) -> int:
    print(f"\n{label}")
    total = 0
    for path in paths:
        size = bytes_used(path)
        total += size
        print(f"  {action:<13} {size / 1e9:8.3f} GB  {path}")
    if not paths:
        print("  none present")
    print(f"  subtotal      {total / 1e9:8.3f} GB across {len(paths)} paths")
    return total


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    checkpoint_root = validate_root(project_root)

    print("WEEK-2 RETAINED STATE (integrity checks passed)")
    keep_names = REQUIRED_RETAINED + RETAIN_IF_PRESENT
    seen: set[Path] = set()
    for name in keep_names:
        path = checkpoint_root / name
        if path.exists() and path not in seen:
            seen.add(path)
            print(f"  KEEP          {bytes_used(path) / 1e9:8.3f} GB  {path}")

    checkpoint_targets = [
        checkpoint_root / name for name in CHECKPOINT_REMOVE if (checkpoint_root / name).exists()
    ]
    cache_targets = []
    if args.include_caches:
        cache_targets = [
            project_root / name for name in CACHE_REMOVE if (project_root / name).exists()
        ]
    log_sources = []
    if args.archive_logs:
        log_sources = [project_root / name for name in ROUND_LOGS if (project_root / name).is_dir()]

    verb = "DELETE" if args.apply else "WOULD DELETE"
    total = report_paths("REPRODUCIBLE CHECKPOINT TARGETS", checkpoint_targets, verb)
    total += report_paths("COMPLETED TOOL/CACHE TARGETS", cache_targets, verb)
    if args.archive_logs:
        total += report_paths("LOG SOURCES (ARCHIVE, VERIFY, THEN DELETE)", log_sources, "ARCHIVE")
        archive = project_root / LOG_ARCHIVE
        if not log_sources and archive.exists():
            print(f"  existing archive: {archive} ({bytes_used(archive) / 1e9:.3f} GB)")

    print(f"\nraw removable footprint: {total / 1e9:.3f} GB")
    if not args.apply:
        print("dry run only; review every path, then add --apply to the same command")
        return

    if log_sources:
        archive, count = archive_logs(project_root, log_sources)
        print(f"archived and verified {count} log files at {archive}")
    remove_exact(checkpoint_targets + cache_targets)
    print(
        f"removed {len(checkpoint_targets)} checkpoint and {len(cache_targets)} cache paths; "
        "the printed raw footprint is approximate because archived logs remain compressed"
    )


if __name__ == "__main__":
    main()
