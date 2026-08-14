"""Safety contract for the explicit post-submission cleanup manifest."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "41_cleanup_checkpoints.py"


def run_cleanup(checkpoints: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(checkpoints), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_post_submission_cleanup_is_dry_run_first_and_allowlisted(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    compact = checkpoints / "week01_track1_40_block64.pt"
    compact.write_bytes(b"compact-winner")
    restored = checkpoints / "week01_track1_40_block64_restored"
    restored.mkdir()
    (restored / "model.safetensors").write_bytes(b"reproducible-cache")
    unknown = checkpoints / "keep_unknown"
    unknown.write_bytes(b"never-delete-unknown-paths")

    dry_run = run_cleanup(checkpoints, "--post-submission")
    assert dry_run.returncode == 0, dry_run.stderr
    assert restored.exists()
    assert "WOULD DELETE" in dry_run.stdout

    applied = run_cleanup(checkpoints, "--post-submission", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert not restored.exists()
    assert compact.exists()
    assert unknown.exists()
