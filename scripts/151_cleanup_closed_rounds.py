#!/usr/bin/env python3
"""Dry-run-first cleanup of superseded Round 27--33 checkpoints.

This allow-list is safe while Round 36 is running: Round 36 reads only the
retained R14 source, the R34 winner, and the R35 AutoRound/teacher inputs, and
writes only below checkpoints/r36. Reviewed evidence remains under
experiments/rounds; this script removes only regenerable checkpoint payloads.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


CLOSED_ROUNDS = {
    "r27": "r27_measurement_reset",
    "r28": "r28_global_frontier",
    "r29": "r29_physical_frontier",
    "r30": "r30_structured_recovery",
    "r31": "r31_onpolicy_frontier",
    "r32": "r32_reliability_opd",
    "r33": "r33_outcome_preference",
}

# These are the live Round-36 checkpoint dependencies. R13 and R18 are also
# deliberately outside CLOSED_ROUNDS because they remain compact historical
# submission/research controls.
ROUND36_REQUIRED = (
    "r14_qwen3.5_short2500",
    "r34/artifacts/mlp4_v24k.ptz",
    "r34/artifacts/mlp4_v24k.ptz.keep_ids.json",
    "r35/artifacts/ar_200.ptz",
    "r35/artifacts/ar_200.ptz.keep_ids.json",
    "r35/fields/teacher/complete.json",
    "r35/fields/teacher/metadata.json",
)
RETAINED_ROOTS = ("r13_*", "r14_qwen3.5_short2500", "r18", "r34", "r35", "r36")
RECEIPT = Path(".work/r36/closed-round-cleanup.json")


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(row.lstat().st_size for row in path.rglob("*") if row.is_file())


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.3f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def validate_root(root: Path) -> tuple[Path, Path]:
    root = root.resolve()
    if not (root / "pyproject.toml").is_file() or not (root / ".git").exists():
        raise SystemExit(f"refusing unexpected project root: {root}")
    checkpoints = root / "checkpoints"
    evidence = root / "experiments" / "rounds"
    missing = [name for name in ROUND36_REQUIRED if not (checkpoints / name).exists()]
    if missing:
        raise SystemExit(
            "Round 36 retained inputs are incomplete; nothing was deleted:\n  "
            + "\n  ".join(missing)
        )
    missing_evidence = [
        round_name for round_name in CLOSED_ROUNDS.values()
        if not (evidence / round_name / "archived-summary.json").is_file()
    ]
    if missing_evidence:
        raise SystemExit(
            "reviewed closed-round evidence is missing; nothing was deleted:\n  "
            + "\n  ".join(missing_evidence)
        )
    return checkpoints, evidence


def cleanup_targets(checkpoints: Path) -> list[Path]:
    targets = []
    for name in CLOSED_ROUNDS:
        path = checkpoints / name
        if path.exists():
            if path.is_symlink() or path.parent != checkpoints or path.name != name:
                raise SystemExit(f"refusing unsafe cleanup target: {path}")
            targets.append(path)
    return targets


def remove_targets(targets: list[Path]) -> None:
    for path in targets:
        if path.is_symlink() or path.name not in CLOSED_ROUNDS:
            raise ValueError(f"refusing non-allow-listed cleanup target: {path}")
        shutil.rmtree(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    checkpoints, _ = validate_root(root)
    targets = cleanup_targets(checkpoints)
    rows = [(path, bytes_used(path)) for path in targets]
    total = sum(size for _, size in rows)

    print("CLOSED-ROUND CHECKPOINT CLEANUP")
    print("  safe while Round 36 is active: yes")
    for path, size in rows:
        print(f"  {'REMOVE' if args.apply else 'WOULD REMOVE':12} {human_bytes(size):>12}  {path.relative_to(root)}")
    print(f"  reclaimable: {human_bytes(total)} across {len(rows)} exact directories")
    print("  retained roots: " + ", ".join(RETAINED_ROOTS))

    if not args.apply:
        print("DRY RUN ONLY; rerun with --apply after reviewing the list.")
        return
    remove_targets(targets)
    receipt = root / RECEIPT
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({
        "format": "eaimath-r36-closed-round-cleanup-v1",
        "removed": [str(path.relative_to(root)) for path, _ in rows],
        "logical_bytes_removed": total,
        "round36_untouched": True,
    }, indent=2) + "\n")
    print(f"cleanup complete; receipt: {receipt.relative_to(root)}")


if __name__ == "__main__":
    main()
