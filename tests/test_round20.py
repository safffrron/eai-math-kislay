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


def test_tailboost_retains_all_positions_and_weights_only_tail() -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    assert distill.position_slice(10, "tail_boost", 3) == slice(None)
    assert torch.equal(
        distill.position_weights(10, "tail_boost", 3, 2.0),
        torch.tensor([1, 1, 1, 1, 1, 1, 1, 2, 2, 2], dtype=torch.float32),
    )


def test_validation_split_is_deterministic_disjoint_and_complete() -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    records = [{"id": index} for index in range(20)]
    train, validation = distill.split_records(records, 5, 2001)
    train_again, validation_again = distill.split_records(records, 5, 2001)
    assert train == train_again and validation == validation_again
    assert len(train) == 15 and len(validation) == 5
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in validation)
    assert {row["id"] for row in train + validation} == set(range(20))


def test_cli_accepts_heldout_tailboost_and_structural_target(monkeypatch) -> None:
    distill = load_script("54_distill_quantized_adapter.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "54_distill_quantized_adapter.py", "--model", "model",
            "--teacher-cache", "teacher.pt", "--adapter-out", "adapter",
            "--objective", "jsd", "--position-profile", "tail_boost",
            "--target-profile", "mlp", "--validation-records", "32",
        ],
    )
    args = distill.parse_args()
    assert args.position_profile == "tail_boost"
    assert args.target_profile == "mlp"
    assert args.validation_records == 32


def test_round20_manifest_has_six_arms_and_unique_tasks() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r20_heldout_structural/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 35
    assert len([key for key in keys if key.endswith("_n560")]) == 6
    assert all(task["expected_minutes"] > 0 for task in manifest["tasks"])
    assert keys[0] == "preflight" and keys[-1] == "collect"


def test_round20_runner_has_physical_heldout_and_resume_contract() -> None:
    runner = (ROOT / "scripts/run_round20.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND20_HEARTBEAT_SECONDS:-600}"' in runner
    assert "--validation-records 32" in runner
    assert "--validation-every 3" in runner
    assert "--tail-weight 2.0" in runner
    assert "--target-profile \"$target\"" in runner
    assert "--ceiling-bytes 1682400000" in runner
    assert "b_r16_mlp_tailboost" in runner and "b_r16_attn_tailboost" in runner
    assert "heartbeat_interrupt" in runner


def test_round20_setup_reuses_verified_environment() -> None:
    setup = (ROOT / "scripts/setup_round20.sh").read_text()
    assert "./scripts/setup_round19.sh" in setup
    assert "pytest is not installed; skipping developer-only unit tests" in setup
