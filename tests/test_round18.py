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


def test_nested_allocation_cli_accepts_base_report(monkeypatch) -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "33_build_block_adaptive_c.py",
            "--sensitivity-cache",
            "cache.pt",
            "--row-block",
            "64",
            "--base-allocation",
            "base.json",
            "--out",
            "report",
        ],
    )
    assert builder.parse_args().base_allocation == Path("base.json")


def test_tail_fisher_masks_only_final_completion_tokens() -> None:
    fisher = load_script("51_capture_fisher_sensitivity.py")
    labels = torch.arange(12).reshape(1, 12)
    result = fisher.mask_loss_region(
        labels,
        prompt_length=5,
        region="tail",
        tail_tokens=3,
    )
    assert result.tolist() == [[-100] * 9 + [9, 10, 11]]


def test_grouped_distillation_zero_when_teacher_matches_student() -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    probabilities = torch.softmax(logits / 2.0, dim=-1)
    _hard, kl, jsd, mass = distill.grouped_losses(
        logits,
        torch.tensor([0]),
        torch.tensor([[0, 1]]),
        probabilities[:, :2],
        probabilities[:, 2],
        2.0,
    )
    assert abs(float(kl)) < 1e-6
    assert abs(float(jsd)) < 1e-6
    assert abs(mass - float(probabilities[:, :2].sum())) < 1e-6


def test_round18_manifest_is_complete_and_unique() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r18_checkpoint_refinement/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 46
    assert all(task["expected_minutes"] > 0 for task in manifest["tasks"])
    assert keys[0] == "preflight"
    assert keys[-1] == "collect"
    for tag in ("hard", "kl", "mixed", "jsd"):
        assert f"b_{tag}_train" in keys


def test_round18_runner_uses_low_frequency_progress_and_exact_ceilings() -> None:
    runner = (ROOT / "scripts/run_round18.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND18_HEARTBEAT_SECONDS:-600}"' in runner
    assert "--base-allocation \"$C_BASE_ALLOCATION\"" in runner
    assert "--ceiling-bytes 1682400000" in runner
    assert "--ceiling-bytes 3360000000" in runner
    assert "heartbeat_interrupt" in runner
    assert 'pkill -TERM -P "$pid"' in runner
    assert "[resume] completed physical C candidate" in runner


def test_round18_setup_does_not_require_pytest_at_runtime() -> None:
    setup = (ROOT / "scripts/setup_round18.sh").read_text()
    assert "./scripts/setup_round15.sh" in setup
    assert "pytest is not installed; skipping developer-only unit tests" in setup
