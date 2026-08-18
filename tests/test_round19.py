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


def test_fisher_consensus_is_scale_invariant() -> None:
    blend = load_script("58_blend_fisher_sensitivity.py")
    first = torch.tensor([1.0, 4.0, 9.0])
    second = first * 1000
    result = blend.blend([first, second], "geometric")
    expected = blend.normalized(first)
    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)
    assert abs(float(result.mean()) - 1.0) < 1e-6


def test_distillation_tail_profile_selects_final_positions() -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    assert distill.position_slice(10, "uniform", 3) == slice(None)
    assert distill.position_slice(10, "tail", 3) == slice(7, None)
    assert distill.position_slice(2, "tail", 3) == slice(0, None)


def test_distillation_cli_accepts_best_checkpoint_and_position_profile(monkeypatch) -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "54_distill_quantized_adapter.py",
            "--model",
            "model",
            "--teacher-cache",
            "teacher.pt",
            "--adapter-out",
            "adapter",
            "--objective",
            "jsd",
            "--position-profile",
            "tail",
            "--save-best",
        ],
    )
    args = distill.parse_args()
    assert args.position_profile == "tail"
    assert args.tail_positions == 128
    assert args.save_best is True


def test_round19_manifest_has_eight_arms_and_unique_tasks() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r19_replication_distillation/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 48
    assert all(task["expected_minutes"] > 0 for task in manifest["tasks"])
    assert len([key for key in keys if key.endswith("_n560")]) == 8
    assert keys[0] == "preflight"
    assert keys[-1] == "collect"


def test_round19_runner_is_resumable_physical_and_low_frequency() -> None:
    runner = (ROOT / "scripts/run_round19.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND19_HEARTBEAT_SECONDS:-600}"' in runner
    assert "--save-best" in runner
    assert "--lora-rank \"$rank\"" in runner
    assert "--ceiling-bytes 1682400000" in runner
    assert "--ceiling-bytes 3360000000" in runner
    assert "c_tail_plus" in runner
    assert "b_jsd_r14_k100t1" in runner
    assert "heartbeat_interrupt" in runner


def test_round19_setup_reuses_verified_environment() -> None:
    setup = (ROOT / "scripts/setup_round19.sh").read_text()
    assert "./scripts/setup_round18.sh" in setup
    assert "pytest is not installed; skipping developer-only unit tests" in setup
