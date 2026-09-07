#!/usr/bin/env python3
"""CPU-only invariant checks for Round 37."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from eaimath.frontier37 import (
    ALL,
    ARMS,
    CONTROLS,
    GDN_READOUT_LAYERS,
    HIDDEN_LAYERS,
    POLICIES,
    TRAINED,
    critical_window,
    evenly_spaced,
    exact_mcnemar,
    gdn_readout_modules,
    target_modules,
)


def import_script(name: str) -> None:
    path = Path("scripts") / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def main() -> None:
    assert len(ARMS) == 6 and TRAINED == tuple(ARMS)
    assert ALL == CONTROLS + TRAINED and len(ALL) == len(set(ALL)) == 9
    assert set(POLICIES) == {"ta", "qwen"}
    assert all(row["temperature"] == 1.0 for row in POLICIES.values())
    assert HIDDEN_LAYERS == (3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 27, 28, 31, 32)
    assert GDN_READOUT_LAYERS == (2, 6, 10, 14, 18, 22, 26, 30)
    assert evenly_spaced(12, 1) == [11]
    assert evenly_spaced(4, 8) == [0, 1, 2, 3]
    assert len(evenly_spaced(100, 12)) == 12
    loop = [1, 2, 3, 4, 5, 6] * 60
    decision = critical_window(loop, finished=False, correct=False, max_window=128)
    assert decision["region"] == "loop" and decision["loop_onset"] is not None
    tail = critical_window(list(range(400)), finished=False, correct=False, max_window=128)
    assert tail["region"] == "truncated_tail" and tail["stop"] - tail["start"] == 128
    paired = exact_mcnemar(
        {"a": {"correct": True}, "b": {"correct": False}, "c": {"correct": False}},
        {"a": {"correct": False}, "b": {"correct": True}, "c": {"correct": True}},
    )
    assert paired["net"] == 1 and paired["discordant"] == 3
    assert target_modules("gdn") == ["in_proj_qkv", "in_proj_z", "out_proj"]
    assert "gate_proj" in target_modules("all")
    class FakeModel:
        def named_modules(self):
            for layer in reversed(GDN_READOUT_LAYERS):
                yield f"base_model.model.language_model.layers.{layer}.linear_attn.out_proj", object()

    assert [layer for layer, _ in gdn_readout_modules(FakeModel())] == list(GDN_READOUT_LAYERS)
    for script in (
        "152_prepare_round37.py",
        "153_codec_round37.py",
        "154_cache_round37.py",
        "155_train_round37.py",
        "156_select_round37.py",
        "157_collect_round37.py",
        "158_run_round37.py",
    ):
        import_script(script)
    print("Round 37 CPU smoke: PASS")


if __name__ == "__main__":
    main()
