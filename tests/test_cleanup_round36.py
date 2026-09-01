from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "151_cleanup_closed_rounds.py"
SPEC = importlib.util.spec_from_file_location("cleanup_round36", SCRIPT)
assert SPEC and SPEC.loader
cleanup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cleanup)


def test_cleanup_allowlist_excludes_every_round36_dependency():
    removed = set(cleanup.CLOSED_ROUNDS)
    assert removed == {f"r{number}" for number in range(27, 34)}
    assert all(path.split("/", 1)[0] not in removed for path in cleanup.ROUND36_REQUIRED)
    assert not removed & {"r13", "r14_qwen3.5_short2500", "r18", "r34", "r35", "r36"}


def test_remove_targets_leaves_retained_and_unknown_siblings(tmp_path: Path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    rejected = checkpoints / "r30"
    rejected.mkdir()
    (rejected / "large.bin").write_bytes(b"reject")
    retained = checkpoints / "r35"
    retained.mkdir()
    (retained / "keep.bin").write_bytes(b"keep")
    unknown = checkpoints / "future"
    unknown.mkdir()
    (unknown / "keep.bin").write_bytes(b"unknown")

    cleanup.remove_targets([rejected])

    assert not rejected.exists()
    assert (retained / "keep.bin").read_bytes() == b"keep"
    assert (unknown / "keep.bin").read_bytes() == b"unknown"
