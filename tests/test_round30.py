from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from eaimath.frontier_physical import pack_structured_axis, unpack_structured_axis
from eaimath.structured_qad import (
    materialize_structured_recovery,
    register_structured_recovery,
)


ROOT = Path(__file__).resolve().parents[1]


class Tiny(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.proj = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.proj.weight.data.copy_(weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.proj(value)


def payload_and_model(mode: str):
    torch.manual_seed(30)
    source = torch.randn(8, 128, dtype=torch.float32) * 0.05
    ids = torch.tensor([0, 2, 5, 7])
    entry = pack_structured_axis(source, ids, axis=0)
    restored = unpack_structured_axis(entry)
    payload = {"state_dict": {"proj.weight": entry}, "report": {}, "recipe": "test"}
    model = Tiny(restored)
    rows = register_structured_recovery(
        model, payload, mode=mode, rank=2, radius=1, seed=30
    )
    return payload, model, rows, restored


def test_exact_structured_recovery_is_step_zero_identical_and_repackable() -> None:
    payload, model, rows, restored = payload_and_model("exact")
    assert torch.equal(model.proj.weight.detach(), restored)
    with torch.no_grad():
        rows[0].module.left.fill_(1.0)
        rows[0].module.right.fill_(1.0)
    report = materialize_structured_recovery(payload, rows)
    assert report["changed_codes"] > 0
    assert report["weights"] == 4 * 128


def test_continuous_recovery_preserves_zero_structure() -> None:
    payload, model, rows, _restored = payload_and_model("continuous")
    output = model(torch.randn(3, 128)).sum()
    output.backward()
    assert rows[0].module.right.grad is not None
    report = materialize_structured_recovery(payload, rows)
    assert report["tensors"] == 1
    restored = unpack_structured_axis(payload["state_dict"]["proj.weight"])
    assert torch.count_nonzero(restored[[1, 3, 4, 6]]) == 0


def test_round30_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r30_structured_recovery/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 63
    runner = (ROOT / "scripts/run_round30.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND30_GPU_MEMORY_UTILIZATION:-0.92}"' in runner
    assert "--top-k 256 --temperature 1" in runner
    assert "--max-new-tokens 32768" in runner
    assert "--max-new-tokens 65536" in runner
    for candidate in (
        "code_kl", "code_mixed", "code_geometry", "continuous_jsd", "progressive_kl"
    ):
        assert candidate in runner
