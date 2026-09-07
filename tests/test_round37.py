from __future__ import annotations

import pytest
import torch
from types import SimpleNamespace

from eaimath.frontier37 import (
    GDN_READOUT_LAYERS,
    critical_window,
    evenly_spaced,
    exact_mcnemar,
    gdn_readout_modules,
    problem_key,
    ARMS,
    paired_seed_statistics,
    select_windows,
)
from eaimath.recurrent37 import differentiable_cache


def test_failed_cached_parity_uses_full_sequence_without_relaxing_tolerance():
    from eaimath.recurrent37 import audit_prefix_replay

    class Model:
        def named_modules(self):
            return []

        def __call__(self, input_ids, past_key_values, logits_to_keep, **kwargs):
            n = 1 if isinstance(logits_to_keep, int) else len(logits_to_keep)
            return SimpleNamespace(
                logits=torch.full((1, n, 4), 1.1 if past_key_values is not None else 1.),
                past_key_values=object(),
            )

    report = audit_prefix_replay(Model(), torch.arange(160), "cpu", (), chunk=16)
    assert report["selected_chunk"] == -1 and report["cache_rejected"]
    assert all(r["logit_relative_error"] > .02 for r in report["attempts"][:-1])
    assert report["attempts"][-1]["logit_relative_error"] == 0
    sticky = audit_prefix_replay(Model(), torch.arange(160), "cpu", (), chunk=-1)
    assert sticky["selected_chunk"] == -1 and len(sticky["attempts"]) == 1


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


def test_correct_repetitive_math_is_an_anchor_not_a_negative():
    answer = [1, 2, 3, 4, 5, 6] * 300
    record = critical_window(answer, correct=True, finished=True)
    assert record["region"] == "correct_anchor"
    assert record["repeat_offsets"] == [] and record["loop_onset"] is None
    assert record["stop"] == len(answer)


def test_isolated_notation_repetitions_are_not_a_loop():
    # Repeated notation separated by distinct calculations, rather than the
    # previous rule's four six-grams anywhere in a 256-token neighborhood.
    tokens = sum(([1, 2, 3, 4, 5, 6] + list(range(100 + i * 20, 120 + i * 20)) for i in range(20)), [])
    assert critical_window(tokens, finished=True, correct=False)["region"] == "finished_wrong_tail"


def test_split_quotas_prevent_validation_from_crowding_out_failures():
    records = []
    for split, n in (("train", 320), ("validation", 64)):
        for i in range(n):
            for policy in ("ta", "qwen"):
                records.append({"record_id": f"{split}-{i}-{policy}", "example_id": f"{split}-{i}",
                                "split": split, "correct": i >= 24, "finished": i >= 24,
                                "region": "correct_anchor" if i >= 24 else "loop",
                                "response_tokens": 32768 - i})
    selected = select_windows(records)
    train = [r for r in selected if r["split"] == "train"]
    val = [r for r in selected if r["split"] == "validation"]
    assert len(train) == 256 and len(val) == 64
    assert sum(not r["correct"] for r in train) == 48
    assert len({r["example_id"] for r in val if not r["correct"]}) == 24
    assert not {r["example_id"] for r in train} & {r["example_id"] for r in val}


def test_causal_controls_change_one_mechanism():
    def diff(a, b):
        return {key for key in ARMS[a] if ARMS[a][key] != ARMS[b][key]}
    assert diff("kd_all_r8", "lookahead_all_r8") == {"hidden_weight"}
    assert diff("gdn_kd_r16", "gdn_state_r16") == {"state_weight"}
    assert ARMS["gdn_state_r16"]["scope"] == ARMS["hart_gdn_r16"]["scope"]
    assert ARMS["gdn_state_r16"]["rank"] == ARMS["hart_gdn_r16"]["rank"]


def test_recurrent_cache_copy_does_not_destroy_saved_backward_state():
    class Layer:
        def __init__(self):
            self.recurrent_states = {0: torch.ones(2, 2)}
        def update_recurrent_state(self, new_state, state_idx=0):
            self.recurrent_states[state_idx].copy_(new_state)
            return self.recurrent_states[state_idx]
    layer = Layer()
    cached = layer.recurrent_states[0]
    weight = torch.nn.Parameter(torch.ones(2, 2))
    output = weight @ cached
    with differentiable_cache(SimpleNamespace(layers=[layer])):
        layer.update_recurrent_state(torch.full((2, 2), 2.))
    output.sum().backward()
    assert torch.equal(weight.grad, torch.full((2, 2), 2.))
    assert torch.equal(cached, torch.ones(2, 2))
    assert "update_recurrent_state" not in vars(layer)


def test_recurrent_cache_wrapper_restores_after_exception():
    layer = SimpleNamespace(recurrent_states={0: torch.ones(1)},
                            update_recurrent_state=lambda x, state_idx=0: x)
    original = layer.update_recurrent_state
    with pytest.raises(RuntimeError):
        with differentiable_cache(SimpleNamespace(layers=[layer])):
            raise RuntimeError("interrupted")
    assert layer.update_recurrent_state is original


def test_repeated_generations_do_not_double_statistical_sample_size():
    left = {str(i): {"correct": False} for i in range(100)}
    right = {str(i): {"correct": i < 20} for i in range(100)}
    single = paired_seed_statistics([left], [right])
    repeat = paired_seed_statistics([left, left], [right, right])
    assert single["clustered_95pct_interval"] == repeat["clustered_95pct_interval"]
    assert repeat["unique_questions"] == 100 and repeat["seeds"] == 2
    assert repeat["per_seed_net"] == [20, 20]
    assert repeat["supported_positive_at_95pct"]
