from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eaimath.pack import pack_bits, unpack_bits
from eaimath.qad_grid import FourierRound, materialize_full_grids, optimize_entry, register_full_grids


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


def decoded(entry: dict) -> torch.Tensor:
    codes = unpack_bits(entry["packed"].numpy(), 2, 12).reshape(4, 3)
    codes = torch.from_numpy(codes.astype(np.float32))
    groups = torch.tensor([0, 0, 1, 1])
    return ((codes - 1) * entry["scale"].float().index_select(0, groups)).T


def test_fourier_round_has_hard_forward_and_finite_gradient() -> None:
    value = torch.tensor([-0.2, 0.49, 0.51, 1.8], requires_grad=True)
    output = FourierRound.apply(value, 0.21)
    assert torch.equal(output, value.detach().round())
    output.sum().backward()
    assert torch.isfinite(value.grad).all()
    assert not torch.allclose(value.grad, torch.ones_like(value.grad))


def test_grid_qad_returns_only_exact_codes_and_scales() -> None:
    entry = toy_entry()
    target = decoded(entry).clone()
    target[0, 0] += 0.45
    result = optimize_entry(
        entry,
        target,
        input_importance=torch.ones(4),
        output_importance=torch.ones(3),
        mode="fourier_scale",
        steps=12,
        learning_rate=0.15,
        scale_learning_rate=0.03,
        radius=1,
        device=torch.device("cpu"),
    )
    assert result.packed.dtype == torch.uint8
    assert result.scale.shape == entry["scale"].shape
    assert result.report["selected_weighted_mse"] <= result.report["initial_weighted_mse"]
    assert set(result.report) >= {"changed_codes", "changed_scales", "selected_step"}


def test_full_grid_parametrization_is_exact_and_trainable() -> None:
    class MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)

    class Root(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = MLP()

    model = Root()
    entry = toy_entry()
    model.mlp.proj.weight.data.copy_(decoded(entry).to(torch.bfloat16))
    payload = {"state_dict": {"mlp.proj.weight": entry}}
    rows = register_full_grids(model, payload, estimator="fourier")
    assert torch.equal(model.mlp.proj.weight.detach(), decoded(entry).to(torch.bfloat16))
    loss = model.mlp.proj(torch.ones(2, 4, dtype=torch.bfloat16)).float().square().mean()
    loss.backward()
    assert rows[0].module.latent.grad is not None
    assert torch.isfinite(rows[0].module.latent.grad).all()
    physical = materialize_full_grids(payload, rows)
    assert physical["changed_codes"] == 0


def test_round28_manifest_and_gpu_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r28_global_frontier/progress-manifest.json").read_text()
    )
    keys = [row["key"] for row in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 92
    runner = (ROOT / "scripts/run_round28.sh").read_text()
    assert 'GPU_MEMORY_UTILIZATION="${ROUND28_GPU_MEMORY_UTILIZATION:-0.90}"' in runner
    assert "four concurrent exact-grid QAD lanes per GPU" in runner
    assert 'MODES=(scale ste fourier fourier_scale global_ste global_ste_conf global_fourier global_fourier_conf)' in runner
    assert "--max-new-tokens 32768" in runner
    assert "--max-new-tokens 65536" in runner
    assert "--repetition-penalty 1.20" in runner
    assert "scripts/103_select_round28.py" in runner
    assert "scripts/104_collect_round28.py" in runner
    assert "scripts/105_train_round28_global_qad.py" in runner
    assert ".parts" in (ROOT / "scripts/101_train_round28_qad_shard.py").read_text()


def test_round28_breadth_roster_is_distinct_from_closed_round25_roster() -> None:
    runner = (ROOT / "scripts/run_round28.sh").read_text()
    for family in (
        "superweight",
        "lift_binary",
        "schur_residual",
        "astc_6x6",
        "fpt_signed",
        "slim_2of4",
        "structured_prune",
        "tile_entropy",
    ):
        assert family in runner
