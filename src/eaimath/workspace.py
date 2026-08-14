"""Workspace layout helpers shared by runners, collectors, and hygiene tools."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def round_log_files(
    round_name: str,
    patterns: Iterable[str] = (),
    experiments: Path = Path("experiments"),
) -> list[Path]:
    """Return round-local logs plus legacy flat/archive locations.

    Round 15 onward writes logs beside its round. Rounds 8--14 historically
    wrote into ``experiments/logs``; the hygiene tool archives those files
    without making old evidence collectors blind to them.
    """
    local = experiments / "rounds" / round_name / "logs"
    legacy = experiments / "logs"
    candidates = [local / "runner.log", legacy / f"{round_name}_runner.log"]
    for pattern in patterns:
        candidates.extend(sorted(local.glob(pattern)))
        candidates.extend(sorted(legacy.glob(pattern)))

    archive = legacy / "archive"
    if archive.is_dir():
        candidates.extend(sorted(archive.rglob(f"{round_name}_runner.log")))
        for pattern in patterns:
            candidates.extend(sorted(archive.rglob(pattern)))

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if path.is_file() and resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique
