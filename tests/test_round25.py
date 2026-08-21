from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eaimath.code_qat import GPTQCodeShift, materialize_codes, register_code_shifts
from eaimath.pack import pack_bits


ROOT = Path(__file__).resolve().parents[1]


def toy_entry() -> dict:
    codes = np.array([[0, 1, 2], [1, 2, 3], [3, 2, 1], [2, 1, 0]], dtype=np.uint32)
    return {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes, 2)),
        "scale": torch.tensor([[0.5, 0.25, 1.0], [0.125, 0.5, 0.25]], dtype=torch.float16),
        "shape": (3, 4),
        "code_shape": (4, 3),
        "bits": 2,
        "group": 2,
        "sym": False,
        "dtype": "torch.bfloat16",
        "zero_value": 1,
    }


def test_code_shift_starts_exactly_on_physical_codes() -> None:
    entry = toy_entry()
    module = GPTQCodeShift(entry, rank=2, radius=1, seed=1, device=torch.device("cpu"))
    output = module(torch.empty(3, 4, dtype=torch.bfloat16))
    codes = torch.tensor([[0, 1, 2], [1, 2, 3], [3, 2, 1], [2, 1, 0]])
    scales = entry["scale"].index_select(0, torch.tensor([0, 0, 1, 1]))
    expected = (scales * (codes - 1)).T.to(torch.bfloat16)
    assert torch.equal(output, expected)
    packed, stats = module.packed_codes(2)
    assert torch.equal(packed, entry["packed"])
    assert stats["changed_codes"] == 0


def test_code_shift_realizes_bounded_integer_changes() -> None:
    module = GPTQCodeShift(toy_entry(), rank=1, radius=1, seed=2, device=torch.device("cpu"))
    with torch.no_grad():
        module.left.fill_(2)
        module.right.fill_(2)
    _packed, stats = module.packed_codes(2)
    assert stats["changed_codes"] > 0
    assert stats["max_code_step"] <= 1


def test_registered_code_map_materializes_into_same_payload() -> None:
    class MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = MLP()

    class Root(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = Block()

    model = Root()
    entry = toy_entry()
    codes = torch.tensor([[0, 1, 2], [1, 2, 3], [3, 2, 1], [2, 1, 0]])
    scales = entry["scale"].index_select(0, torch.tensor([0, 0, 1, 1]))
    model.block.mlp.proj.weight.data.copy_((scales * (codes - 1)).T.to(torch.bfloat16))
    payload = {"state_dict": {"block.mlp.proj.weight": entry}}
    rows = register_code_shifts(model, payload, profile="all", rank=1, radius=1, seed=3)
    with torch.no_grad():
        rows[0].parametrization.left.fill_(2)
        rows[0].parametrization.right.fill_(2)
    totals = materialize_codes(payload, rows)
    assert totals["mlp"]["changed_codes"] > 0
    assert payload["state_dict"]["block.mlp.proj.weight"]["packed"].dtype == torch.uint8


def test_round25_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r25_trajectory_code_qat/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 28
    assert keys[0] == "preflight" and keys[-1] == "cleanup"
    runner = (ROOT / "scripts/run_round25.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND25_HEARTBEAT_SECONDS:-1800}"' in runner
    assert "--max-new-tokens 32768" in runner
    assert "--repetition-penalty 1.20" in runner
    assert "scripts/80_validate_code_qat.py" in runner
    assert "scripts/81_select_round25.py" in runner
