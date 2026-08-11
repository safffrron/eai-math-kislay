from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path


def test_single_gpu_final_summary_needs_no_shard_merge(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = tmp_path / "single_gpu_run"
    run.mkdir()
    summary = run / "summary.json"
    summary.write_text(json.dumps({"overall": {"accuracy": 1.0}}))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/03_merge_shards.py",
            "--prefix",
            "single_gpu_run",
            "--experiments-dir",
            str(tmp_path),
        ],
    )
    runpy.run_path("scripts/03_merge_shards.py", run_name="__main__")

    assert "no merge needed" in capsys.readouterr().out
    assert json.loads(summary.read_text())["overall"]["accuracy"] == 1.0
