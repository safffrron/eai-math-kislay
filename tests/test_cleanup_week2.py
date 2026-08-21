from __future__ import annotations

import importlib.util
import tarfile
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "72_cleanup_week2_workspace.py"
SPEC = importlib.util.spec_from_file_location("cleanup_week2", SCRIPT)
assert SPEC and SPEC.loader
cleanup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cleanup)


def test_allowlist_protects_week2_winners() -> None:
    removable = set(cleanup.CHECKPOINT_REMOVE)
    required = set(cleanup.REQUIRED_RETAINED)
    assert not removable & required
    assert "r19" in removable
    assert "r23" in removable
    assert "r18/artifacts/c_nested_tail.pt" in required
    assert "r18/adapters/b_postq_jsd_r8" in required


def test_remove_exact_does_not_touch_unknown_siblings(tmp_path: Path) -> None:
    target = tmp_path / "known_reject"
    target.mkdir()
    (target / "large.bin").write_bytes(b"reject")
    unknown = tmp_path / "future_candidate"
    unknown.mkdir()
    (unknown / "keep.bin").write_bytes(b"keep")

    cleanup.remove_exact([target])

    assert not target.exists()
    assert (unknown / "keep.bin").read_bytes() == b"keep"


def test_log_archive_is_verified_before_sources_are_removed(tmp_path: Path) -> None:
    source = tmp_path / "experiments" / "rounds" / "r23" / "logs"
    source.mkdir(parents=True)
    (source / "runner.log").write_text("complete\n")

    archive, count = cleanup.archive_logs(tmp_path, [source])

    assert count == 1
    assert not source.exists()
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as bundle:
        names = bundle.getnames()
    assert "experiments/rounds/r23/logs/runner.log" in names
