from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import torch

from eaimath.code_qat import GPTQCodeShift, materialize_codes, register_code_shifts
from eaimath.pack import pack_bits
from eaimath.tree_exhaustion import klt_quantize, log_scale_dpcm, tt_svd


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
    assert len(keys) == len(set(keys)) == 45
    assert keys[0] == "preflight" and keys[-1] == "cleanup"
    runner = (ROOT / "scripts/run_round25.sh").read_text()
    assert 'HEARTBEAT_SECONDS="${ROUND25_HEARTBEAT_SECONDS:-1800}"' in runner
    assert "--max-new-tokens 32768" in runner
    assert "--repetition-penalty 1.20" in runner
    assert "scripts/80_validate_code_qat.py" in runner
    assert "scripts/81_select_round25.py" in runner
    assert "scripts/84_probe_tree_family.py" in runner
    assert "scripts/85_freeze_tree_exhaustion.py" in runner
    assert "scripts/86_migrate_round25_progress.py" in runner
    assert '"${tag}_signal_n30_t32768_rp120" gate 30' in runner
    assert '"${tag}_signal_n30_t32768_rp120" signal 30' not in runner


def test_tree_exhaustion_primitives_preserve_shapes_and_charge_bytes() -> None:
    generator = torch.Generator().manual_seed(25)
    weight = torch.randn(16, 16, generator=generator)
    inputs = torch.randn(32, 16, generator=generator)
    dpcm, report = log_scale_dpcm(weight, bits=3, group=16)
    assert dpcm.shape == weight.shape
    assert report["candidate_bytes"] < report["ordinary_bytes"]
    assert klt_quantize(weight, inputs, bits=2).shape == weight.shape
    tensor = torch.randn(4, 4, 4, generator=generator)
    restored, physical = tt_svd(tensor, tuple(tensor.shape), rank=16)
    assert restored.shape == tensor.shape
    assert torch.allclose(restored, tensor, atol=1e-4, rtol=1e-4)
    assert physical > 0


def test_cross_domain_tree_preserves_post_reset_frontier_leaves() -> None:
    namespace = runpy.run_path(str(ROOT / "scripts/render_out_of_box.py"))
    open_nodes = []
    statuses = []

    def visit(node: dict) -> None:
        statuses.append(node["status"])
        if node["status"] == "OPEN":
            open_nodes.append(node["label"])
        for child in node.get("children", []):
            visit(child)

    for field in namespace["FIELDS"]:
        visit(field["root"])
    assert set(statuses) <= {"BUILT", "OPEN", "DEAD"}
    assert "CKA-QAD plus GDN state-trajectory alignment" in open_nodes
    built_nodes = []

    def collect_built(node: dict) -> None:
        if node["status"] == "BUILT":
            built_nodes.append(node["label"])
        for child in node.get("children", []):
            collect_built(child)

    for field in namespace["FIELDS"]:
        collect_built(field["root"])
    assert {
        "Hybrid-aware structured prune → KD → W4",
        "ASTC 6×6 fixed-block weight texture",
        "SLiM joint 2:4 W4 plus analytic low-rank correction",
        "Tile-parallel rANS decoded into GEMM shared memory",
        "PATCH adaptive dense/2:4 tile allocation",
    } <= set(built_nodes)
    dead_nodes = []

    def collect_dead(node: dict) -> None:
        if node["status"] == "DEAD":
            dead_nodes.append(node["label"])
        for child in node.get("children", []):
            collect_dead(child)

    for field in namespace["FIELDS"]:
        collect_dead(field["root"])
    assert {
        "Full-weight fixed-grid quantization-aware distillation",
        "StableQAT backward estimator",
        "LiftQuant dimensional lifting",
        "SchurQuant discrete residual optimization",
    } <= set(dead_nodes)


def test_archived_round25_summary_freezes_the_negative_frontier_result() -> None:
    summary = json.loads(
        (ROOT / "experiments/rounds/r25_trajectory_code_qat/archived-summary.json").read_text()
    )
    assert summary["status"] == "complete"
    assert summary["completed_stages"] == 45
    passed = {name for name, row in summary["tree_screens"].items() if row["passed"]}
    assert passed == {"butterfly", "sparse_residual"}
    winner = summary["direct_code_qat"]["b_code_gdn_r8_d1_tail"]["checkpoint"]
    incumbent = summary["controls"]["r18_checkpoint"]
    assert winner["accuracy"] < incumbent["accuracy"]
    assert summary["verdict"]["frontier_moved"] is False
