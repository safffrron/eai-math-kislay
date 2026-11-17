"""Pinned numerical sources, imported without installing their training stacks."""
import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

ROOT = Path('.work/r52/vendor')
PINS = {
    'water': ('https://github.com/egorlifar/watersic.git', 'f837398c4a3c0287a2296817791577c34fcbb5e9'),
    'deletion': ('https://github.com/agentic-learning-ai-lab/deleting-weights.git', '94f0340ebb574f95bb41d844165253a6785e215e'),
    'babai': ('https://github.com/IST-DASLab/GPTQ-Babai.git', '02d915ef1c6493f971732718746e723edd592c06'),
}


def source(name, install=False):
    root = ROOT / name
    url, revision = PINS[name]
    if not root.exists() and install:
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', url, str(root)], check=True)
        subprocess.run(['git', '-C', str(root), 'checkout', '--detach', revision], check=True)
    if not root.is_dir():
        raise FileNotFoundError(f'{root}: run ./scripts/setup_round52.sh')
    if subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip() != revision:
        raise ValueError('Pinned numerical source changed: ' + name)
    if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Modified author numerical source: ' + name)
    return root.resolve()


@lru_cache(None)
def numerical(name):
    root = source(name)
    files = {'water': 'quant_layerwise/methods/zsic.py',
             'deletion': 'src/learnable_sparsity/differentiable_mask.py'}
    if name in files:
        spec = importlib.util.spec_from_file_location('eai_r52_author_' + name, root / files[name])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    sys.path.insert(0, str(root / 'quantization'))
    module = importlib.import_module('gptq_core')
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError('GPTQ-Babai import namespace collision')
    return module
