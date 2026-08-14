#!/usr/bin/env python3
"""Audit workspace naming and safely archive pre-Round-15 flat log files.

The default mode is read-only. ``--archive-legacy-logs`` prints an explicit
move plan for direct ``experiments/logs/*.log`` children; adding ``--apply``
moves only sufficiently old files into one named archive. Nothing is deleted,
checkpoint paths are never renamed, and recent logs are skipped.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import time


ROUND_NAME = re.compile(r"r\d{2}_[a-z0-9]+(?:_[a-z0-9]+)*$")
CHECKPOINT_NAME = re.compile(r"(?:r\d{2}|week\d{2})_[a-z0-9]+(?:[._-][a-z0-9]+)*$")
ARCHIVE_NAME = "pre_round15"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--archive-legacy-logs", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--min-age-hours", type=float, default=12.0)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    total = 0
    for directory, _, filenames in os.walk(path):
        for filename in filenames:
            candidate = Path(directory) / filename
            try:
                total += candidate.lstat().st_size
            except FileNotFoundError:
                pass
    return total


def human_bytes(value: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    amount = float(value)
    for unit in units:
        if amount < 1000 or unit == units[-1]:
            return f"{amount:.3f} {unit}"
        amount /= 1000
    raise AssertionError("unreachable")


def checkpoint_stem(name: str) -> str:
    for suffix in (".keep_ids.json", ".json", ".ptz", ".pt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def inventory(root: Path) -> dict:
    experiments = root / "experiments"
    rounds = experiments / "rounds"
    logs = experiments / "logs"
    checkpoints = root / "checkpoints"

    round_names = sorted(path.name for path in rounds.iterdir() if path.is_dir()) if rounds.is_dir() else []
    legacy_round_names = [
        name
        for name in round_names
        if not ROUND_NAME.fullmatch(name) and not name.startswith("weekly_")
    ]

    direct_logs = sorted(path for path in logs.glob("*.log") if path.is_file()) if logs.is_dir() else []
    checkpoint_rows = []
    checkpoint_groups: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    if checkpoints.is_dir():
        for path in sorted(checkpoints.iterdir()):
            stem = checkpoint_stem(path.name)
            match = re.match(r"(r\d{2}|week\d{2})_", stem)
            group = match.group(1) if match else "unclassified"
            size = bytes_used(path)
            checkpoint_groups[group]["count"] += 1
            checkpoint_groups[group]["bytes"] += size
            checkpoint_rows.append(
                {"name": path.name, "bytes": size, "canonical": bool(CHECKPOINT_NAME.fullmatch(stem))}
            )

    transient = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (re.fullmatch(r"\.round\d+", path.name) or path.name.startswith(".weekly-"))
    )
    return {
        "round_count": len(round_names),
        "legacy_round_names": legacy_round_names,
        "flat_log_count": len(direct_logs),
        "flat_log_bytes": sum(path.stat().st_size for path in direct_logs),
        "flat_logs": [path.name for path in direct_logs],
        "checkpoint_count": len(checkpoint_rows),
        "checkpoint_bytes": sum(row["bytes"] for row in checkpoint_rows),
        "checkpoint_groups": dict(sorted(checkpoint_groups.items())),
        "noncanonical_checkpoint_names": [row["name"] for row in checkpoint_rows if not row["canonical"]],
        "legacy_transient_dirs": transient,
    }


def archive_logs(root: Path, min_age_hours: float, apply: bool) -> dict:
    log_root = root / "experiments" / "logs"
    destination_root = log_root / "archive" / ARCHIVE_NAME
    now = time.time()
    minimum_age = min_age_hours * 3600
    planned: list[tuple[Path, Path, int]] = []
    recent: list[str] = []
    conflicts: list[str] = []

    for source in sorted(log_root.glob("*.log")) if log_root.is_dir() else []:
        age = now - source.stat().st_mtime
        if age < minimum_age:
            recent.append(source.name)
            continue
        destination = destination_root / source.name
        if destination.exists():
            conflicts.append(source.name)
            continue
        planned.append((source, destination, source.stat().st_size))

    if conflicts:
        raise SystemExit(
            "refusing archive conflicts; resolve these destinations first:\n  "
            + "\n  ".join(conflicts)
        )

    print(f"\nLEGACY FLAT LOG ARCHIVE (minimum age {min_age_hours:g} h)")
    for source, destination, size in planned:
        verb = "MOVE" if apply else "WOULD MOVE"
        print(f"  {verb:<10} {human_bytes(size):>12}  {source.name} -> {destination.parent}")
    if recent:
        print(f"  SKIP RECENT {len(recent)} file(s): " + ", ".join(recent[:8]))
    if len(recent) > 8:
        print(f"              ... and {len(recent) - 8} more")

    if apply and planned:
        destination_root.mkdir(parents=True, exist_ok=True)
        for source, destination, _ in planned:
            shutil.move(str(source), str(destination))
    elif planned:
        print("  dry run only; add --apply after verifying no experiment is active")

    return {
        "planned": len(planned),
        "bytes": sum(size for _, _, size in planned),
        "recent_skipped": recent,
        "archive": str(destination_root.relative_to(root)),
        "applied": apply,
    }


def print_inventory(report: dict) -> None:
    print("WORKSPACE INVENTORY")
    print(f"  rounds:      {report['round_count']}")
    print(
        f"  flat logs:   {report['flat_log_count']} files / "
        f"{human_bytes(report['flat_log_bytes'])}"
    )
    print(
        f"  checkpoints: {report['checkpoint_count']} paths / "
        f"{human_bytes(report['checkpoint_bytes'])}"
    )
    for group, row in report["checkpoint_groups"].items():
        print(f"    {group:<12} {row['count']:>4} paths / {human_bytes(row['bytes']):>12}")
    if report["legacy_round_names"]:
        print("  historical round-name exceptions: " + ", ".join(report["legacy_round_names"]))
    if report["noncanonical_checkpoint_names"]:
        names = report["noncanonical_checkpoint_names"]
        print(f"  checkpoint-name exceptions: {len(names)} (reported only; never auto-renamed)")
        print("    " + ", ".join(names[:8]))
        if len(names) > 8:
            print(f"    ... and {len(names) - 8} more")
    if report["legacy_transient_dirs"]:
        print("  legacy transient dirs: " + ", ".join(report["legacy_transient_dirs"]))


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "experiments").is_dir():
        raise SystemExit(f"refusing non-project root: {root}")
    if args.apply and not args.archive_legacy_logs:
        raise SystemExit("--apply has no effect without --archive-legacy-logs")
    if args.min_age_hours < 0:
        raise SystemExit("--min-age-hours must be non-negative")

    report = inventory(root)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    print_inventory(report)
    if args.archive_legacy_logs:
        report["archive_plan"] = archive_logs(root, args.min_age_hours, args.apply)
        if args.apply:
            report["after"] = inventory(root)

    if args.json_out:
        output = args.json_out.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote audit JSON: {output}")


if __name__ == "__main__":
    main()
