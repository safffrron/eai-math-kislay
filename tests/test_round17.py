from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fisher_row_error_uses_input_and_output_importance() -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    original = torch.zeros(2, 3)
    restored = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    values = builder.row_errors(
        original,
        restored,
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([1.0, 3.0]),
    )
    assert values[1] == 3 * values[0]


def test_fisher_sqrt_tempers_output_importance() -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    original = torch.zeros(2, 2)
    restored = torch.ones(2, 2)
    full = builder.row_errors(
        original, restored, None, torch.tensor([1.0, 16.0])
    )
    tempered = builder.row_errors(
        original,
        restored,
        None,
        torch.tensor([1.0, 16.0]),
        temper_output=True,
    )
    assert full[1] / full[0] == 16
    assert tempered[1] / tempered[0] == 4


def test_round17_objectives_parse(monkeypatch) -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    for objective in ("fisher", "fisher_sqrt"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "33_build_block_adaptive_c.py",
                "--sensitivity-cache",
                "cache.pt",
                "--objective",
                objective,
                "--row-block",
                "64",
                "--out",
                "report",
            ],
        )
        assert builder.parse_args().objective == objective


def test_round17_manifest_has_unique_positive_tasks() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r17_fisher_physical/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 23
    assert all(task["expected_minutes"] > 0 for task in manifest["tasks"])
    assert keys[0] == "preflight"
    assert keys[-1] == "collect"
