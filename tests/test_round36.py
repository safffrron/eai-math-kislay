from __future__ import annotations

import json

import pytest

from eaimath.frontier36 import (fixed_choice, layer_index, resolve_safetensor_files,
                                role, viterbi_binary)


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
