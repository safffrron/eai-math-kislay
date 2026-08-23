#!/usr/bin/env python3
"""Audit repository organization and optionally normalize reproducible clutter.

Default mode is read-only. ``--apply`` removes only Python/tool caches and the
two obsolete root-level generated Markdown files, removes one frozen Week-1
completion marker, and moves GPTQModel's root logs into the canonical ignored
log area. It never touches checkpoints, data, round evidence, submissions, or
unrecognized paths.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT_MARKDOWN = {"README.md"}
LEGACY_GENERATED = {"RESULTS.md", "EXPERIMENTS.md"}
CACHE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
ALLOWED_TOP_LEVEL = {
    ".git",
    ".github",
    ".gitignore",
    ".agents",
    ".codex",
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "configs",
    "checkpoints",
    "data",
    "docs",
    "experiments",
    "hf_cache",
    "models",
    "reference",
    "scripts",
    "src",
    "submissions",
    "tests",
    ".work",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".round11",
    ".round12",
    ".round13",
    ".round14",
    "RESULTS.md",
    "EXPERIMENTS.md",
}
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")
GPTQ_LOG = re.compile(r"gptq_log_[a-z0-9_]+\.log$")
LEGACY_LOG_DESTINATION = Path("experiments/adhoc/logs/gptqmodel_legacy")
LEGACY_MARKERS = (Path(".weekly-w01/complete"),)


@dataclass(frozen=True)
class PathRow:
    path: str
    bytes: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def bytes_used(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    total = 0
    for directory, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [name for name in dirnames if name != ".git"]
        for filename in filenames:
            candidate = Path(directory) / filename
            try:
                total += candidate.lstat().st_size
            except FileNotFoundError:
                pass
    return total


def human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if amount < 1000 or unit == "TB":
            return f"{amount:.3f} {unit}"
        amount /= 1000
    raise AssertionError("unreachable")


def validate_root(root: Path) -> None:
    required = ("pyproject.toml", "scripts", "src", "experiments", "docs")
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise SystemExit(f"refusing unexpected project root; missing: {', '.join(missing)}")


def cache_paths(root: Path) -> list[Path]:
    rows: list[Path] = []
    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        relative = Path(directory).relative_to(root)
        if relative.parts and relative.parts[0] in {".git", "checkpoints", "data", "hf_cache", "models"}:
            dirnames[:] = []
            continue
        selected = [name for name in dirnames if name in CACHE_DIR_NAMES]
        rows.extend(Path(directory) / name for name in selected)
        dirnames[:] = [name for name in dirnames if name not in CACHE_DIR_NAMES and name != ".git"]
        rows.extend(Path(directory) / name for name in filenames if name.endswith((".pyc", ".pyo")))
    return sorted(set(rows))


def legacy_log_moves(root: Path) -> list[tuple[Path, Path]]:
    source_root = root / "logs"
    if not source_root.is_dir():
        return []
    moves = []
    for source in sorted(source_root.iterdir()):
        if source.is_file() and GPTQ_LOG.fullmatch(source.name):
            moves.append((source, root / LEGACY_LOG_DESTINATION / source.name))
    return moves


def legacy_markers(root: Path) -> list[Path]:
    return [root / relative for relative in LEGACY_MARKERS if (root / relative).is_file()]


def broken_markdown_links(root: Path) -> list[str]:
    broken: list[str] = []
    for source in sorted((root / "docs").rglob("*.md")) + [root / "README.md"]:
        for target in MARKDOWN_LINK.findall(source.read_text(errors="replace")):
            target = target.strip().split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            candidate = (source.parent / target).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                broken.append(f"{source.relative_to(root)} -> {target} (outside repository)")
                continue
            if not candidate.exists():
                broken.append(f"{source.relative_to(root)} -> {target}")
    return broken


def git_status(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines() if result.returncode == 0 else ["git status failed"]


def inventory(root: Path) -> dict:
    root_entries = {path.name for path in root.iterdir()}
    misplaced_markdown = sorted(
        path.name
        for path in root.glob("*.md")
        if path.name not in ROOT_MARKDOWN | LEGACY_GENERATED
    )
    unknown = sorted(root_entries - ALLOWED_TOP_LEVEL)
    caches = cache_paths(root)
    legacy = sorted(root / name for name in LEGACY_GENERATED if (root / name).exists())
    markers = legacy_markers(root)
    safe = caches + legacy + markers
    log_moves = legacy_log_moves(root)
    heavy = []
    for name in ("checkpoints", "data", "experiments", ".work", "hf_cache"):
        path = root / name
        if path.exists():
            heavy.append(PathRow(name, bytes_used(path)))
    return {
        "unknown_top_level": unknown,
        "misplaced_root_markdown": misplaced_markdown,
        "broken_markdown_links": broken_markdown_links(root),
        "safe_cleanup": [asdict(PathRow(str(path.relative_to(root)), bytes_used(path))) for path in safe],
        "legacy_log_moves": [
            {
                "source": str(source.relative_to(root)),
                "destination": str(destination.relative_to(root)),
                "bytes": bytes_used(source),
            }
            for source, destination in log_moves
        ],
        "large_roots": [asdict(row) for row in heavy],
        "git_status": git_status(root),
    }


def remove_safe(root: Path, rows: list[dict]) -> None:
    for row in rows:
        path = root / row["path"]
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
    for relative in (Path(".weekly-w01"),):
        directory = root / relative
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()


def move_legacy_logs(root: Path, rows: list[dict]) -> None:
    conflicts = [row["destination"] for row in rows if (root / row["destination"]).exists()]
    if conflicts:
        raise SystemExit(
            "refusing legacy-log destination conflicts; nothing was moved:\n  "
            + "\n  ".join(conflicts)
        )
    for row in rows:
        source = root / row["source"]
        destination = root / row["destination"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    source_root = root / "logs"
    if source_root.is_dir() and not any(source_root.iterdir()):
        source_root.rmdir()


def print_report(report: dict, apply: bool) -> None:
    print("WORKSPACE ORGANIZATION AUDIT")
    for row in report["large_roots"]:
        print(f"  retained {row['path']:<12} {human_bytes(row['bytes']):>12}")
    print(f"  unknown top-level paths: {len(report['unknown_top_level'])}")
    for path in report["unknown_top_level"]:
        print(f"    REPORT ONLY  {path}")
    print(f"  misplaced root Markdown: {len(report['misplaced_root_markdown'])}")
    for path in report["misplaced_root_markdown"]:
        print(f"    MOVE MANUALLY {path}")
    print(f"  broken local Markdown links: {len(report['broken_markdown_links'])}")
    for row in report["broken_markdown_links"]:
        print(f"    BROKEN       {row}")

    total = sum(row["bytes"] for row in report["safe_cleanup"])
    verb = "REMOVED" if apply else "WOULD REMOVE"
    print(f"  safe reproducible clutter: {len(report['safe_cleanup'])} paths / {human_bytes(total)}")
    for row in report["safe_cleanup"]:
        print(f"    {verb:<12} {human_bytes(row['bytes']):>12}  {row['path']}")
    if report["safe_cleanup"] and not apply:
        print("  dry run only; add --apply after reviewing the exact list")
    log_total = sum(row["bytes"] for row in report["legacy_log_moves"])
    log_verb = "MOVED" if apply else "WOULD MOVE"
    print(
        f"  recognized legacy GPTQ logs: {len(report['legacy_log_moves'])} files / "
        f"{human_bytes(log_total)}"
    )
    for row in report["legacy_log_moves"]:
        print(f"    {log_verb:<12} {row['source']} -> {row['destination']}")
    print(f"  git status rows: {len(report['git_status'])}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    validate_root(root)
    before = inventory(root)
    print_report(before, args.apply)
    report = {"before": before, "applied": args.apply}
    if args.apply:
        move_legacy_logs(root, before["legacy_log_moves"])
        remove_safe(root, before["safe_cleanup"])
        report["after"] = inventory(root)
        print("\nPOST-CLEANUP AUDIT")
        print_report(report["after"], True)
    if args.json_out:
        output = args.json_out.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote audit JSON: {output}")


if __name__ == "__main__":
    main()
