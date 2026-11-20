import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

spec = importlib.util.spec_from_file_location('compare_restores', Path(__file__).resolve().parents[1] / 'scripts/compare_restores.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def model(path, shard):
    path.mkdir()
    save_file({'weight': torch.tensor([0., -0.], dtype=torch.bfloat16)}, path/shard)
    (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight':shard}}))
    for n in ('config.json','tokenizer.json','tokenizer_config.json','generation_config.json','preprocessor_config.json','chat_template.jinja'):
        (path/n).write_text('test')


def test_all_weights_and_runtime_assets_compared(tmp_path):
    a, b = tmp_path/'old', tmp_path/'new'
    model(a, 'a.safetensors')
    model(b, 'b.safetensors')
    helper.compare(a, b)
    (b/'tokenizer.json').write_text('changed')
    with pytest.raises(ValueError, match='asset mismatch'):
        helper.compare(a, b)
    (b/'tokenizer.json').write_text('test')
    save_file({'weight': torch.zeros(2, dtype=torch.bfloat16)}, b/'b.safetensors')
    with pytest.raises(ValueError, match='tensor mismatches'):
        helper.compare(a, b)
