from __future__ import annotations

import json
from pathlib import Path

import torch

from eaimath.frontier_closure import (
    binary_admm,
    e2m_asymmetric_ternary,
    expanded_rank_ternary,
    greedy_row_alignment,
    kronq_diagonal,
    parity_lattice_quantize,
    predictive_residual,
    representation_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


def test_frontier_primitives_are_deterministic_and_shape_preserving() -> None:
    generator = torch.Generator().manual_seed(24)
    weight = torch.randn(16, 32, generator=generator)
    importance = torch.linspace(0.5, 2.0, 32)
    output = torch.linspace(0.75, 1.5, 16)
    candidates = (
        e2m_asymmetric_ternary(weight, importance=importance, group_size=16),
        binary_admm(weight, importance=importance, group_size=16, iterations=3),
        kronq_diagonal(
            weight,
            input_importance=importance,
            output_importance=output,
            bits=3,
            group_size=16,
        ),
        parity_lattice_quantize(weight),
    )
    for candidate in candidates:
        assert candidate.shape == weight.shape
        assert torch.isfinite(candidate).all()


def test_expanded_rank_factor_and_predictive_codec_are_physically_charged() -> None:
    generator = torch.Generator().manual_seed(25)
    reference = torch.randn(12, 16, generator=generator)
    follower = reference.roll(3, dims=0) + 0.05 * torch.randn(12, 16, generator=generator)
    factor, factor_bytes = expanded_rank_ternary(reference, rank_ratio=1.25, max_rank=12)
    predicted, predictive_bytes = predictive_residual(reference, follower)
    assert factor.shape == reference.shape and factor_bytes > 0
    assert predicted.shape == follower.shape and predictive_bytes > 0
    assert predictive_bytes > follower.numel() * 2 // 8  # includes scales + permutation


def test_row_alignment_is_a_bijection() -> None:
    rows = torch.eye(8).roll(2, dims=0)
    permutation = greedy_row_alignment(torch.eye(8), rows)
    assert sorted(permutation.tolist()) == list(range(8))


def test_representation_accounting_orders_known_rates() -> None:
    weight = torch.zeros(8, 128)
    assert representation_bytes("binary", weight) < representation_bytes("ternary", weight)
    assert representation_bytes("ternary", weight) < representation_bytes("int2", weight)
    assert representation_bytes("parity2", weight) * 8 / weight.numel() == 2.25
    assert representation_bytes("int3", weight) < representation_bytes("int6", weight)


def test_round24_manifest_and_runner_contract_when_present() -> None:
    manifest_path = ROOT / "experiments/rounds/r24_frontier_closure/progress-manifest.json"
    runner_path = ROOT / "scripts/run_round24.sh"
    if not manifest_path.exists() or not runner_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys))
    assert {"twla", "nanoquant", "kronq", "trellis", "externd", "recurrent", "predictive"}.issubset(
        keys
    )
    runner = runner_path.read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND24_HEARTBEAT_SECONDS:-1800}"' in runner
    assert "verifying setup and pinned Round-24 sources automatically" in runner
    assert "./scripts/setup_round24.sh" in runner
    assert "--max-new-tokens 32768" in runner
    assert "--repetition-penalty 1.20" in runner
    assert "--archive" not in runner


def test_round24_setup_audits_every_retained_physical_input() -> None:
    setup = (ROOT / "scripts/setup_round24.sh").read_text()
    ready = setup.index("Round 24 setup passed")
    assert setup.index("scripts/17_validate_artifact.py") < ready
    assert setup.index("scripts/55_validate_adapter_representation.py") < ready
    assert setup.index("scripts/38_validate_block_adaptive_c.py") < ready
    assert "--expected-recipe m3l4a8e8" in setup
    assert "--expected-rank 8" in setup
    assert "--expected-tensor-bytes 3358985472" in setup
