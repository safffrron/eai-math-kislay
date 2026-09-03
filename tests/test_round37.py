from __future__ import annotations

import pytest

from eaimath.frontier37 import (
    GDN_READOUT_LAYERS,
    critical_window,
    evenly_spaced,
    exact_mcnemar,
    gdn_readout_modules,
    problem_key,
)


def test_evenly_spaced_is_bounded_unique_and_deterministic() -> None:
    assert evenly_spaced(1, 1) == [0]
    assert evenly_spaced(9, 1) == [8]
    assert evenly_spaced(4, 12) == [0, 1, 2, 3]
    values = evenly_spaced(1000, 96)
    assert values == sorted(set(values))
    assert len(values) == 96 and values[0] == 0 and values[-1] == 999


def test_critical_window_prioritizes_loop_onset() -> None:
    response = list(range(20)) + [1, 2, 3, 4, 5, 6] * 100
    report = critical_window(response, finished=False, correct=False, max_window=128)
    assert report["region"] == "loop"
    assert report["loop_onset"] is not None
    assert 0 < report["stop"] - report["start"] <= 128
    assert report["repeat_offsets"] == sorted(report["repeat_offsets"])


def test_critical_window_rejects_unusable_response() -> None:
    with pytest.raises(ValueError, match="too short"):
        critical_window([1, 2, 3], finished=True, correct=False)


def test_exact_mcnemar_tracks_direction() -> None:
    left = {str(index): {"correct": index < 4} for index in range(8)}
    right = {str(index): {"correct": index in {0, 1, 2, 4, 5, 6}} for index in range(8)}
    report = exact_mcnemar(left, right)
    assert report["net"] == 2
    assert report["discordant"] == 4
    assert report["gained"] == ["4", "5", "6"]
    assert report["lost"] == ["3"]


def test_exact_mcnemar_requires_paired_population() -> None:
    with pytest.raises(ValueError, match="populations differ"):
        exact_mcnemar({"a": {"correct": True}}, {"b": {"correct": True}})


def test_problem_key_normalizes_presentation_noise() -> None:
    assert problem_key(r"Solve \left(x+1\right).") == problem_key("Solve(x+1).")


def test_gdn_readout_modules_accepts_peft_prefix_and_preserves_order() -> None:
    class FakeModel:
        def named_modules(self):
            for layer in reversed(GDN_READOUT_LAYERS):
                yield f"base_model.model.model.language_model.layers.{layer}.linear_attn.out_proj", object()

    resolved = gdn_readout_modules(FakeModel())
    assert [layer for layer, _ in resolved] == list(GDN_READOUT_LAYERS)


def test_gdn_readout_modules_rejects_incomplete_architecture() -> None:
    class FakeModel:
        def named_modules(self):
            yield "model.language_model.layers.2.linear_attn.out_proj", object()

    with pytest.raises(RuntimeError, match="missing"):
        gdn_readout_modules(FakeModel())
