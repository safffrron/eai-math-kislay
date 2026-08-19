from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from eaimath.artifact_refine import (
    profile_matches,
    project_gptq_entry,
    project_quant_entry,
    resolved_recipe_from_report,
    stochastic_project_gptq_entry,
    stochastic_project_quant_entry,
)
from eaimath.pack import (
    pack_bits,
    pack_adaptive_codebook,
    pack_tensor,
    state_dict_bytes,
    unpack_adaptive_codebook,
    unpack_tensor,
)

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_adaptive_codebook_roundtrip_and_selector_is_physically_charged() -> None:
    generator = torch.Generator().manual_seed(21)
    weight = torch.randn(8, 128, generator=generator, dtype=torch.float32)
    importance = torch.linspace(0.5, 2.0, 128)
    entry, report = pack_adaptive_codebook(
        weight, bits=4, group_size=128, importance=importance, iterations=2
    )
    restored = unpack_adaptive_codebook(entry)
    assert restored.shape == weight.shape
    assert torch.isfinite(restored).all()
    assert entry["selector_encoding"] == "scale_sign"
    assert report["codebook_bytes"] == 64
    assert state_dict_bytes({"weight": entry}) == 512 + 16 + 64
    signs = torch.signbit(entry["scale"])
    assert int(signs.sum()) == report["selector_one_groups"]


def test_grid_projection_preserves_scale_and_changes_only_codes() -> None:
    weight = torch.tensor([[0.1, -0.2, 0.3, -0.4] * 32], dtype=torch.float32)
    entry = pack_tensor(weight, bits=4, group_size=128)
    base = unpack_tensor(entry).float()
    adapted = base + entry["scale"].float().reshape(-1, 1).expand_as(base) * 1.1
    updated, report = project_quant_entry(entry, adapted, alpha=1.0)
    assert torch.equal(updated["scale"], entry["scale"])
    assert report["changed_codes"] > 0
    assert not torch.equal(updated["packed"], entry["packed"])


def test_gptq_projection_preserves_grid_metadata() -> None:
    import numpy as np

    codes = np.array([[4, 5], [3, 6], [7, 0], [4, 4]], dtype=np.uint32)
    entry = {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes, 3)),
        "scale": torch.tensor([[0.5, 0.25], [1.0, 2.0]], dtype=torch.float16),
        "shape": (2, 4),
        "code_shape": (4, 2),
        "bits": 3,
        "group": 2,
        "sym": True,
        "dtype": "torch.bfloat16",
        "zero_value": 4,
    }
    from eaimath.artifact import unpack_gptq_entry

    base = unpack_gptq_entry(entry).float()
    adapted = base + 2.0
    updated, report = project_gptq_entry(entry, adapted, alpha=1.0)
    assert torch.equal(updated["scale"], entry["scale"])
    assert updated["zero_value"] == entry["zero_value"]
    assert report["changed_codes"] > 0
    assert not torch.equal(updated["packed"], entry["packed"])


def test_projection_profiles_are_component_exact() -> None:
    assert profile_matches("model.layers.0.mlp.gate_proj.weight", "all")
    assert not profile_matches("model.layers.0.mlp.gate_proj.weight", "attention")
    assert profile_matches("model.layers.0.linear_attn.in_proj_qkv.weight", "gdn")
    assert profile_matches("model.layers.0.self_attn.q_proj.weight", "attention")
    assert not profile_matches("model.embed_tokens.weight", "all")


def test_refined_recipe_is_recovered_from_legacy_and_new_sidecars() -> None:
    grid = {
        "recipe": "m3l4a8e8",
        "refinement": "frozen_grid_adapter_projection_v1",
        "refinement_profile": "all",
        "refinement_alpha": 0.5,
    }
    assert resolved_recipe_from_report(grid) == "m3l4a8e8+grid-all-a0.5"
    grid["recipe"] = "m3l4a8e8+grid-all-a0.5"
    assert resolved_recipe_from_report(grid) == "m3l4a8e8+grid-all-a0.5"
    aaac = {
        "recipe": "m3l4a8e8",
        "refinement": "dual_adaptive_codebook_v1",
        "refinement_mode": "activation",
    }
    assert resolved_recipe_from_report(aaac) == "m3l4a8e8+aaac-gdn-activation"


def test_stochastic_projection_is_reproducible_and_preserves_substep_updates() -> None:
    weight = torch.linspace(-1, 1, 128, dtype=torch.float32).reshape(1, 128)
    entry = pack_tensor(weight, bits=3, group_size=128)
    base = unpack_tensor(entry).float()
    step = entry["scale"].float().reshape(-1, 1).expand_as(base)
    adapted = base + 0.25 * step
    first, report = stochastic_project_quant_entry(entry, adapted, alpha=1.0, seed=2201)
    second, _ = stochastic_project_quant_entry(entry, adapted, alpha=1.0, seed=2201)
    other, _ = stochastic_project_quant_entry(entry, adapted, alpha=1.0, seed=2202)
    assert report["changed_codes"] > 0
    assert torch.equal(first["packed"], second["packed"])
    assert not torch.equal(first["packed"], other["packed"])


def test_stochastic_projection_makes_no_fake_change_for_zero_delta() -> None:
    weight = torch.linspace(-1, 1, 128, dtype=torch.float32).reshape(1, 128)
    entry = pack_tensor(weight, bits=3, group_size=128)
    base = unpack_tensor(entry)
    updated, report = stochastic_project_quant_entry(entry, base, alpha=2.0, seed=2201)
    assert report["changed_codes"] == 0
    assert torch.equal(updated["packed"], entry["packed"])


def test_stochastic_gptq_projection_anchors_at_exact_old_codes() -> None:
    import numpy as np

    codes = np.array([[4, 5], [3, 6], [7, 0], [4, 4]], dtype=np.uint32)
    entry = {
        "kind": "gptq_codes",
        "packed": torch.from_numpy(pack_bits(codes, 3)),
        "scale": torch.tensor([[0.5, 0.25], [1.0, 2.0]], dtype=torch.float16),
        "shape": (2, 4),
        "code_shape": (4, 2),
        "bits": 3,
        "group": 2,
        "sym": True,
        "dtype": "torch.bfloat16",
        "zero_value": 4,
    }
    from eaimath.artifact import unpack_gptq_entry

    base = unpack_gptq_entry(entry)
    unchanged, report = stochastic_project_gptq_entry(entry, base, alpha=2.0, seed=2201)
    assert report["changed_codes"] == 0
    assert torch.equal(unchanged["packed"], entry["packed"])


def test_round21_manifest_and_runner_contract() -> None:
    manifest_path = ROOT / "experiments/rounds/r21_grid_codebooks/progress-manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys))
    assert len([key for key in keys if key.endswith("_n560")]) == 8
    runner = (ROOT / "scripts/run_round21.sh").read_text()
    assert "B_CEILING_BYTES=1682400000" in runner
    assert 'local artifact="$ARTIFACT_ROOT/$tag.ptz"' not in runner
    assert 'skip_stage "${task}_n560" "physical artifact exceeds Bucket-B ceiling"' in runner
    assert "grid_all_a40" in runner
    assert "aaac_gdn_activation" in runner
    assert 'HEARTBEAT_SECONDS="${ROUND21_HEARTBEAT_SECONDS:-600}"' in runner
