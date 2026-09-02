from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import pytest

from eaimath.frontier36 import (fixed_choice, layer_index, resolve_safetensor_files,
                                role, viterbi_binary)


ROOT = Path(__file__).parents[1]


def load_script(name):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qwen_hybrid_role_and_half_classification():
    assert role("model.language_model.layers.0.linear_attn.out_proj.weight") == "gdn"
    assert role("model.language_model.layers.3.self_attn.q_proj.weight") == "full"
    assert role("model.language_model.layers.31.mlp.down_proj.weight") == "mlp"
    assert layer_index("model.language_model.layers.31.mlp.down_proj.weight") == 31
    assert fixed_choice("x_early", "model.language_model.layers.15.mlp.down_proj.weight")
    assert fixed_choice("x_late", "model.language_model.layers.16.mlp.down_proj.weight")


def test_viterbi_penalty_changes_fragmented_local_choices():
    costs=[(0.,4.),(4.,0.),(0.,4.)]
    assert viterbi_binary(costs,0.) == [0,1,0]
    assert viterbi_binary(costs,5.) == [0,0,0]


def test_viterbi_rejects_invalid_inputs():
    with pytest.raises(ValueError): viterbi_binary([],1.)
    with pytest.raises(ValueError): viterbi_binary([(0.,1.)],-1.)


def test_source_checkpoint_accepts_single_safetensors_file(tmp_path):
    model = tmp_path / "model.safetensors"
    model.touch()
    assert resolve_safetensor_files(tmp_path) == [model]
    assert resolve_safetensor_files(tmp_path, "any.weight") == [model]


def test_source_checkpoint_resolves_and_validates_sharded_index(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    shard.touch()
    index = {"weight_map": {"layer.weight": shard.name}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert resolve_safetensor_files(tmp_path) == [shard]
    assert resolve_safetensor_files(tmp_path, "layer.weight") == [shard]
    shard.unlink()
    with pytest.raises(FileNotFoundError, match="references missing files"):
        resolve_safetensor_files(tmp_path)


def test_fresh_benchmark_rejects_only_rimo_overlap():
    prepare = load_script("147_prepare_round36.py")
    values = [
        {"problem_id": "one", "problem": "new problem", "answer": "7"},
        {"problem_id": "two", "problem": "old problem", "answer": "8"},
    ]
    # Use the production normalizer because punctuation/spacing rules are part
    # of the overlap contract.
    from eaimath.frontier35 import problem_key
    blocked = {problem_key("old problem")}
    fresh, overlap = prepare.fresh_rimo_rows(values, blocked)
    assert [row["example_id"] for row in fresh] == ["r36-rimo:one"]
    assert [row["example_id"] for row in overlap] == ["r36-rimo:two"]


def test_round36_runner_and_collector_use_truthful_benchmark_labels():
    prepare = load_script("147_prepare_round36.py")
    runner = (ROOT / "scripts/149_run_round36.py").read_text()
    collector = (ROOT / "scripts/148_collect_round36.py").read_text()
    setup = (ROOT / "scripts/setup_round36.sh").read_text()
    reset = json.loads((ROOT / "experiments/rounds/r27_measurement_reset/archived-summary.json").read_text())
    assert prepare.LEGACY_CONTEST_SHA256 == reset["provenance"]["snapshots"]["legacy_holdout_dev"]["sha256"]
    assert str(prepare.LEGACY_CONTEST) in setup
    assert "rimo335_s1" in runner and "contest63_s2" in runner
    assert "rimo335_s1" in collector and '"post_nomination"' in collector
    assert "fresh398" not in runner + collector
    assert 'f"audit-{name}-{suite}"' in runner
