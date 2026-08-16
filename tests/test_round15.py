from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tokenizer:
    eos_token = "<eos>"

    @staticmethod
    def apply_chat_template(*_args, **_kwargs) -> str:
        return "prompt"

    @staticmethod
    def __call__(text: str, **_kwargs) -> dict:
        return {"input_ids": [10, 11] if text == "prompt" else [20, 21, 22, 23, 2]}


@pytest.mark.parametrize(
    ("profile", "expected"),
    (
        ("uniform", [0, 0, 1, 1, 1, 1, 1]),
        ("early", [0, 0, 3, 3, 1, 1, 1]),
        ("tail", [0, 0, 1, 1, 1, 3, 3]),
        ("boundary", [0, 0, 3, 3, 1, 3, 3]),
    ),
)
def test_reasoning_position_loss_profiles(profile: str, expected: list[int]) -> None:
    trainer = load_script("09_brevity_sft.py")
    dataset = trainer.TraceDataset(
        [{"problem": "x", "completion": "answer"}],
        Tokenizer(),
        max_length=16,
        loss_profile=profile,
        focus_tokens=2,
        focus_weight=3,
    )
    assert dataset[0]["loss_weights"].tolist() == expected


def test_reasoning_weights_pad_to_zero() -> None:
    trainer = load_script("09_brevity_sft.py")
    first = {
        "input_ids": torch.tensor([1, 2, 3]),
        "labels": torch.tensor([-100, 2, 3]),
        "loss_weights": torch.tensor([0.0, 2.0, 1.0]),
    }
    second = {
        "input_ids": torch.tensor([1, 2]),
        "labels": torch.tensor([-100, 2]),
        "loss_weights": torch.tensor([0.0, 2.0]),
    }
    batch = trainer.collate([first, second], pad_id=0)
    assert batch["loss_weights"].tolist() == [[0.0, 2.0, 1.0], [0.0, 2.0, 0.0]]


def test_sensitivity_merge_is_weighted_and_auditable(tmp_path: Path) -> None:
    merger = load_script("47_merge_sensitivity.py")
    paths = [tmp_path / "a.pt", tmp_path / "b.pt"]
    for path, values, count in (
        (paths[0], [1.0, 3.0], 10),
        (paths[1], [5.0, 7.0], 20),
    ):
        torch.save(
            {
                "model": "model",
                "num_samples": 2,
                "tokens": count,
                "second_moments": {"layer": torch.tensor(values)},
                "counts": {"layer": count},
            },
            path,
        )
    merged = merger.merge_caches(paths, [3.0, 1.0])
    torch.testing.assert_close(merged["second_moments"]["layer"], torch.tensor([2.0, 4.0]))
    assert merged["normalized_weights"] == [0.75, 0.25]
    assert merged["counts"]["layer"] == 30


@pytest.mark.parametrize("block", (32, 128))
def test_block_allocator_accepts_round15_granularities(monkeypatch, block: int) -> None:
    builder = load_script("33_build_block_adaptive_c.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "33_build_block_adaptive_c.py",
            "--sensitivity-cache",
            "cache.pt",
            "--row-block",
            str(block),
            "--out",
            "model",
        ],
    )
    assert builder.parse_args().row_block == block
