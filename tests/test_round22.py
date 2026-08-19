from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from eaimath.artifact_refine import resolved_recipe_from_report

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qwen35_gdn_family_partition_is_exact() -> None:
    module = load_script("64_build_aaac_codec_family.py")
    prefix = "model.language_model.layers.0.linear_attn"
    assert module.family(f"{prefix}.in_proj_qkv.weight") == "qkv"
    assert module.family(f"{prefix}.in_proj_z.weight") == "z"
    assert module.family(f"{prefix}.out_proj.weight") == "out"
    assert module.family(f"{prefix}.in_proj_a.weight") is None
    assert module.family("model.language_model.layers.0.mlp.up_proj.weight") is None


def test_stochastic_tensor_seed_is_stable_and_name_specific() -> None:
    module = load_script("65_build_stochastic_grid_family.py")
    first = module.tensor_seed(2201, "layers.0.mlp.up_proj.weight")
    assert first == module.tensor_seed(2201, "layers.0.mlp.up_proj.weight")
    assert first != module.tensor_seed(2202, "layers.0.mlp.up_proj.weight")
    assert first != module.tensor_seed(2201, "layers.1.mlp.up_proj.weight")


def test_stochastic_legacy_recipe_resolution() -> None:
    report = {
        "recipe": "m3l4a8e8",
        "refinement": "stochastic_grid_adapter_projection_v1",
        "refinement_profile": "all",
        "refinement_gain": 1.0,
        "refinement_seed": 2201,
    }
    assert resolved_recipe_from_report(report) == "m3l4a8e8+stochastic-all-g1-s2201"


def test_round22_manifest_and_runner_contract() -> None:
    manifest = json.loads(
        (ROOT / "experiments/rounds/r22_entropy_stochastic/progress-manifest.json").read_text()
    )
    keys = [task["key"] for task in manifest["tasks"]]
    assert len(keys) == len(set(keys)) == 42
    assert len([key for key in keys if key.endswith("_n560")]) == 9
    runner = (ROOT / "scripts/run_round22.sh").read_text()
    assert "B_CEILING_BYTES=1682400000" in runner
    assert 'local artifact="$ARTIFACT_ROOT/$tag.ptc"' not in runner
    assert "aaac_act_full_lzma" in runner
    assert "sr_all_g10_s2202" in runner
    assert 'HEARTBEAT_SECONDS="${ROUND22_HEARTBEAT_SECONDS:-600}"' in runner
    assert 'skip_stage "${task}_n560" "physical artifact exceeds Bucket-B ceiling"' in runner
