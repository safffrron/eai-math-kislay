from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round16_progress_is_weighted_persistent_and_resumable(tmp_path: Path) -> None:
    progress = load_script("49_round_progress.py")
    manifest = tmp_path / "manifest.json"
    state_path = tmp_path / "progress.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "test-v1",
                "round": "test",
                "tasks": [
                    {"key": "short", "label": "short", "expected_minutes": 1},
                    {"key": "long", "label": "long", "expected_minutes": 9},
                ],
            }
        )
    )
    state = progress.initialize(state_path, manifest)
    progress.update(state, "start", "short", "")
    progress.update(state, "complete", "short", "")
    progress.write(state_path, state)

    resumed = progress.initialize(state_path, manifest)
    assert resumed["tasks"][0]["status"] == "done"
    total = sum(task["expected_minutes"] for task in resumed["tasks"])
    done = sum(
        task["expected_minutes"]
        for task in resumed["tasks"]
        if task["status"] in progress.DONE
    )
    assert done / total == 0.1


def test_progress_resume_preserves_original_completion_time(tmp_path: Path) -> None:
    progress = load_script("49_round_progress.py")
    manifest = tmp_path / "manifest.json"
    state_path = tmp_path / "progress.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "test-v1",
                "tasks": [{"key": "once", "label": "once", "expected_minutes": 1}],
            }
        )
    )
    state = progress.initialize(state_path, manifest)
    progress.update(state, "start", "once", "")
    progress.update(state, "complete", "once", "")
    original = state["tasks"][0]["finished_at"]
    progress.update(state, "complete", "once", "")
    progress.update(state, "skip", "once", "resumed")
    assert state["tasks"][0]["status"] == "done"
    assert state["tasks"][0]["finished_at"] == original
    assert "reason" not in state["tasks"][0]


def test_round16_manifest_has_unique_positive_weight_tasks() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r16_physical_causal/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys))
    assert all(task["expected_minutes"] > 0 for task in manifest["tasks"])
    assert keys[0] == "preflight"
    assert keys[-1] == "collect"


def test_block_allocator_has_report_only_mode(monkeypatch) -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    monkeypatch.setattr(
        "sys.argv",
        [
            "33_build_block_adaptive_c.py",
            "--sensitivity-cache",
            "cache.pt",
            "--row-block",
            "64",
            "--report-only",
            "--out",
            "report",
        ],
    )
    assert builder.parse_args().report_only is True
