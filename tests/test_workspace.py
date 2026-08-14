"""Tests for round-local logs and the dry-run-first workspace organizer."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

from eaimath.workspace import round_log_files


ROOT = Path(__file__).resolve().parents[1]
HYGIENE = ROOT / "scripts" / "46_workspace_hygiene.py"


def test_round_log_files_reads_local_legacy_and_archive(tmp_path: Path) -> None:
    experiments = tmp_path / "experiments"
    local = experiments / "rounds" / "r15_test" / "logs"
    legacy = experiments / "logs"
    archive = legacy / "archive" / "pre_round15"
    local.mkdir(parents=True)
    archive.mkdir(parents=True)
    (local / "runner.log").write_text("new runner")
    (local / "candidate__shard-1-of-2__gpu-2.log").write_text("new shard")
    (legacy / "r15_test_runner.log").write_text("legacy runner")
    (archive / "candidate_old_shard0of2_gpu2.log").write_text("archived shard")

    found = round_log_files("r15_test", ("candidate*shard*.log",), experiments)
    assert {path.name for path in found} == {
        "runner.log",
        "r15_test_runner.log",
        "candidate__shard-1-of-2__gpu-2.log",
        "candidate_old_shard0of2_gpu2.log",
    }


def run_hygiene(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HYGIENE), "--root", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_legacy_log_archive_moves_only_old_direct_logs(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\nversion='0'\n")
    logs = tmp_path / "experiments" / "logs"
    logs.mkdir(parents=True)
    old = logs / "r14_refinement_gsq_runner.log"
    recent = logs / "active_runner.log"
    old.write_text("complete")
    recent.write_text("possibly active")
    old_time = time.time() - 48 * 3600
    os.utime(old, (old_time, old_time))

    dry_run = run_hygiene(tmp_path, "--archive-legacy-logs")
    assert dry_run.returncode == 0, dry_run.stderr
    assert old.exists()
    assert "WOULD MOVE" in dry_run.stdout
    assert "SKIP RECENT" in dry_run.stdout

    applied = run_hygiene(tmp_path, "--archive-legacy-logs", "--apply")
    assert applied.returncode == 0, applied.stderr
    destination = logs / "archive" / "pre_round15" / old.name
    assert destination.read_text() == "complete"
    assert not old.exists()
    assert recent.exists()
