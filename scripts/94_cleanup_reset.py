#!/usr/bin/env python3
"""Dry-run-first transition from the historical workspace to Round 27.

The reset retains only the exact BF16 source and the selected R13/R18 B/C
frontiers. Raw completed-round evidence is optionally compressed into one
verified archive per round before its original files are removed. Checkpoint
deletion is allow-listed; unknown paths are never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path


EXPECTED_HASHES = {
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz":
        "2b63ba3af765f54baf78536c0b46b4a8ccf9f6ac2b294001b7653e9069410091",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json":
        "3b4ad01e01b0f72d05c92ae00c4457adc2a85b1d80749837b980039cf107a9a2",
    "r18/artifacts/c_nested_tail.pt":
        "fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0",
}

REQUIRED_RETAINED = (
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.json",
    "r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json",
    "r14_qwen3.5_short2500",
    "r18/artifacts/c_nested_tail.pt",
    "r18/artifacts/c_nested_tail.pt.json",
    "r18/adapters/b_postq_jsd_r8",
    "r18/packages/b_postq_jsd_r8.json",
)

# Exact historical paths only. The selected R18 children above are deliberately
# absent. Unknown siblings survive for manual review.
CHECKPOINT_REMOVE = (
    "r14_short_c_block64_activation",
    "r14_short_sensitivity.pt",
    "r14_short_sensitivity.pt.json",
    "r15",
    "r16",
    "r17",
    "r18/allocations",
    "r18/sensitivity",
    "r18/teacher",
    "r18/restores",
    "r19",
    "r20",
    "r21",
    "r22",
    "r23",
    "r24",
    "r25",
    "r26",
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
    ".work/r24",
    ".work/r25",
    ".work/r26",
)

ROUND_NAMES = (
    "r00_baseline", "r01_decoding", "r02_rtn_ladder", "r03_frontier",
    "r04_penalty", "r05_gdn_depth", "r06_bucketC", "r07_bucketB_decoding",
    "r07_groupsize3", "r07_mlp3_probe", "r07_sharing_probe", "r07_vocab_probe",
    "r08_extensive_ab", "r09_bucket_b_artifact", "r10_extensive_ab",
    "r11_extensive_a", "r12_learned_cross_band", "r13_discrete_allocation",
    "r14_refinement_gsq", "r15_reasoning_aware", "r16_physical_causal",
    "r17_fisher_physical", "r18_checkpoint_refinement",
    "r19_replication_distillation", "r20_heldout_structural",
    "r21_grid_codebooks", "r22_entropy_stochastic", "r23_week2_checkpoint",
    "r24_frontier_closure", "r25_trajectory_code_qat", "r26_final_promotions",
)

ARCHIVE_ROOT = Path("experiments/log-archives/pre-round27-reset")
RECEIPT = Path(".work/r27/cleanup-receipt.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--archive-evidence",
        action="store_true",
        help="archive and verify ignored logs/live summaries/generations before deleting them",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate retained assets and a prior applied-cleanup receipt",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(row.lstat().st_size for row in path.rglob("*") if row.is_file())


def validate_root(root: Path) -> Path:
    if not (root / "pyproject.toml").is_file() or not (root / ".git").exists():
        raise SystemExit(f"refusing unexpected project root: {root}")
    checkpoint_root = root / "checkpoints"
    if not checkpoint_root.is_dir():
        raise SystemExit(f"checkpoint directory is missing: {checkpoint_root}")
    missing = [name for name in REQUIRED_RETAINED if not (checkpoint_root / name).exists()]
    if missing:
        raise SystemExit("reset prerequisite missing; nothing was deleted:\n  " + "\n  ".join(missing))
    for name, expected in EXPECTED_HASHES.items():
        actual = sha256(checkpoint_root / name)
        if actual != expected:
            raise SystemExit(
                f"retained artifact hash mismatch; nothing was deleted:\n  {name}\n"
                f"  expected {expected}\n  actual   {actual}"
            )
    return checkpoint_root


def raw_evidence(round_dir: Path) -> list[Path]:
    """Return non-overlapping ignored evidence roots for one known round."""
    roots: list[Path] = []
    logs = round_dir / "logs"
    if logs.is_dir():
        roots.append(logs)
    family = round_dir / "family-reports"
    if family.is_dir():
        roots.append(family)
    for path in sorted(round_dir.rglob("*")):
        if not path.is_file() or any(parent in roots for parent in path.parents):
            continue
        if path.name in {"summary.json", "generations.jsonl"} or path.name.startswith("live-"):
            roots.append(path)
    return roots


def archive_round(root: Path, name: str, sources: list[Path]) -> dict:
    archive = root / ARCHIVE_ROOT / f"{name}.tar.gz"
    source_files = [
        row for source in sources
        for row in ([source] if source.is_file() else source.rglob("*"))
        if row.is_file()
    ]
    source_bytes = sum(row.lstat().st_size for row in source_files)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        # Resume after interruption: the verified archive is authoritative. It
        # may contain files already deleted during the interrupted remove pass,
        # but every source that still exists must be present with the same size.
        with tarfile.open(archive, "r:gz") as bundle:
            members = {member.name: member.size for member in bundle.getmembers() if member.isfile()}
        mismatched = [
            str(path.relative_to(root)) for path in source_files
            if members.get(str(path.relative_to(root))) != path.lstat().st_size
        ]
        if mismatched:
            raise SystemExit(
                f"existing archive does not match remaining source evidence: {archive}\n  "
                + "\n  ".join(mismatched[:20])
            )
        remove_exact(sources)
        return {
            "round": name,
            "archive": str(archive.relative_to(root)),
            "archive_bytes": archive.stat().st_size,
            "remaining_source_bytes_removed": source_bytes,
            "remaining_files_removed": len(source_files),
            "sha256": sha256(archive),
            "resumed_existing_archive": True,
        }
    temporary = archive.with_suffix(".tar.gz.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        with tarfile.open(temporary, "w:gz") as bundle:
            for source in sources:
                bundle.add(source, arcname=source.relative_to(root))
        with tarfile.open(temporary, "r:gz") as bundle:
            members = [member for member in bundle.getmembers() if member.isfile()]
        if len(members) != len(source_files) or sum(member.size for member in members) != source_bytes:
            raise RuntimeError(f"archive verification failed for {name}")
        os.replace(temporary, archive)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    remove_exact(sources)
    return {
        "round": name,
        "archive": str(archive.relative_to(root)),
        "archive_bytes": archive.stat().st_size,
        "source_bytes": source_bytes,
        "files": len(source_files),
        "sha256": sha256(archive),
    }


def remove_exact(paths: list[Path]) -> None:
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    checkpoint_root = validate_root(root)
    receipt_path = root / RECEIPT
    if args.check:
        if not receipt_path.is_file():
            raise SystemExit(f"applied cleanup receipt is missing: {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("format") != "eaimath-round27-cleanup-v1":
            raise SystemExit(f"invalid cleanup receipt: {receipt_path}")
        print(f"Round-27 cleanup receipt validated: {receipt_path}")
        return

    print("ROUND-27 RETAINED FRONTIER (hash checks passed)")
    for name in REQUIRED_RETAINED:
        path = checkpoint_root / name
        print(f"  KEEP          {bytes_used(path) / 1e9:8.3f} GB  {path}")

    checkpoint_targets = [
        checkpoint_root / name for name in CHECKPOINT_REMOVE if (checkpoint_root / name).exists()
    ]
    cache_targets = [root / name for name in CACHE_REMOVE if (root / name).exists()]
    evidence = {
        name: raw_evidence(root / "experiments" / "rounds" / name)
        for name in ROUND_NAMES
        if (root / "experiments" / "rounds" / name).is_dir()
    }
    evidence = {name: paths for name, paths in evidence.items() if paths}
    global_logs = [
        path for path in (root / "experiments/logs", root / "experiments/adhoc/logs")
        if path.is_dir()
    ]
    if global_logs:
        evidence["legacy-global-logs"] = global_logs

    verb = "DELETE" if args.apply else "WOULD DELETE"
    total = 0
    print("\nALLOW-LISTED CHECKPOINT/CACHE TARGETS")
    for path in checkpoint_targets + cache_targets:
        size = bytes_used(path)
        total += size
        print(f"  {verb:<13} {size / 1e9:8.3f} GB  {path}")
    if not checkpoint_targets and not cache_targets:
        print("  none present")

    if args.archive_evidence:
        print("\nRAW EVIDENCE TO ARCHIVE, VERIFY, THEN REMOVE")
        for name, paths in evidence.items():
            size = sum(bytes_used(path) for path in paths)
            total += size
            print(f"  {name:<30} {size / 1e9:8.3f} GB  {len(paths)} roots")

    print(f"\nraw removable footprint: {total / 1e9:.3f} GB")
    retained_paths = [checkpoint_root / name for name in REQUIRED_RETAINED]
    unknown = sorted(
        path.name for path in checkpoint_root.iterdir()
        if path.exists()
        and not any(path == retained or path in retained.parents for retained in retained_paths)
        and path not in checkpoint_targets
        and not any(target in path.parents for target in checkpoint_targets)
    )
    if unknown:
        print("unknown checkpoint roots left untouched for manual review: " + ", ".join(unknown))
    if not args.apply:
        print("dry run only; review every target, then repeat with --apply")
        return

    archives = []
    if args.archive_evidence:
        for name, paths in evidence.items():
            archives.append(archive_round(root, name, paths))
            print(f"  archived and removed raw evidence: {name}")
    remove_exact(checkpoint_targets + cache_targets)
    retained = {
        name: {
            "bytes": bytes_used(checkpoint_root / name),
            "sha256": sha256(checkpoint_root / name) if (checkpoint_root / name).is_file() else None,
        }
        for name in REQUIRED_RETAINED
    }
    receipt = {
        "format": "eaimath-round27-cleanup-v1",
        "retained": retained,
        "deleted_checkpoint_paths": [str(path.relative_to(root)) for path in checkpoint_targets],
        "deleted_cache_paths": [str(path.relative_to(root)) for path in cache_targets],
        "archives": archives,
        "all_archive_files": [
            {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in sorted((root / ARCHIVE_ROOT).glob("*.tar.gz"))
        ] if (root / ARCHIVE_ROOT).is_dir() else [],
        "unknown_checkpoint_roots_untouched": unknown,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"cleanup complete; receipt: {receipt_path}")


if __name__ == "__main__":
    main()
