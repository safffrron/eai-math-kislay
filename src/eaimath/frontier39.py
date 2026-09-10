"""R39: long-horizon codebook continuation and physically charged state repair."""
import importlib.util
import math
from pathlib import Path

from eaimath.frontier38 import (atomic_json, atomic_torch, read_rows, write_rows,
    sha, SOURCE, XGDN, R34, A_CEILING, B_CEILING)

ROOT = Path('checkpoints/r39')
DATA = Path('data/r39')
EVIDENCE = Path('experiments/rounds/r39_horizon_residual/runtime')
A_PARENT = Path('checkpoints/r38/artifacts/a_direct.pt')
OLD = Path('experiments/rounds/r38_learned_representation/runtime')
A_ARMS = ('short_kd', 'long_kd', 'long_answer', 'long_residual')
B_ARMS = ('full', 'repair')
FORMAT = 'eaimath-centroid-residual-v1'


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts') / (name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unpack(entry):
    from eaimath.frontier38 import unpack_entry
    if entry['kind'] != 'centroid_residual':
        return unpack_entry(entry)
    return (unpack_entry(entry['base']).float() +
            entry['left'].float() @ entry['right'].float()).bfloat16()


def trainable_linear(linear, entry, rank=0):
    import torch
    import torch.nn.functional as F
    from eaimath.frontier38 import make_centroid_linear, _ste_ops
    Round, _ = _ste_ops()
    base = make_centroid_linear(linear, entry)
    if not rank:
        return base

    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.left = torch.nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))
            self.right = torch.nn.Parameter(torch.randn(rank, linear.in_features, device=linear.weight.device)
                                            / math.sqrt(linear.in_features))

        def forward(self, x):
            c = Round.apply(self.base.centers, 1.)
            weight = c.gather(1, self.base.codes.long()).reshape(linear.out_features, linear.in_features)
            delta = Round.apply(self.left, 1.) @ Round.apply(self.right, 1.)
            weight = Round.apply(weight + delta, 1.).to(x.dtype)
            return F.linear(x, weight, self.base.bias)

        def entry(self):
            return {'kind': 'centroid_residual', 'base': self.base.entry(),
                    'left': self.left.detach().bfloat16().cpu(),
                    'right': self.right.detach().bfloat16().cpu()}
    return Residual()


def install_payload(model, payload, tokenizer):
    import torch
    from eaimath.artifact import EXCLUDED
    from eaimath.pack import unpack_tensor
    from eaimath.embedding_predictor import predict_token_rows
    targets = model.state_dict()
    predicted = predict_token_rows(payload['embedding_predictor'], tokenizer)
    restored = set()
    with torch.no_grad():
        for name, entry in payload['entries'].items():
            if entry['kind'] == 'selected_embeddings':
                value = predicted.clone()
                value.index_copy_(0, payload['keep_ids'].long(), unpack_tensor(entry['selected']))
            else:
                value = unpack(entry)
            targets[name].copy_(value)
            restored.add(name)
        for alias, canonical in payload['aliases'].items():
            targets[alias].copy_(targets[canonical])
            restored.add(alias)
    missing = [n for n in targets if not EXCLUDED.search(n) and n not in restored]
    if missing:
        raise ValueError(f'missing text tensors: {missing[:5]}')


def supervision(prefix, continuation, keep, count=256, max_length=16384):
    """Complete exact trajectory, never splice away context or label failed prefix."""
    if not prefix or not continuation or len(prefix)+len(continuation) > max_length:
        return None
    candidates = [i for i, t in enumerate(continuation) if t in keep]
    if len(candidates) < 128:
        return None
    count = min(count, len(candidates))
    # Half broad coverage, half actual completion tail, then fill overlaps.
    broad = [candidates[round(i*(len(candidates)-1)/max(1,count//2-1))] for i in range(count//2)]
    selected = set(broad + candidates[-(count-count//2):])
    for p in reversed(candidates):
        if len(selected) == count:
            break
        selected.add(p)
    positions = sorted(selected)
    return {'ids': prefix+continuation,
            'positions': [len(prefix)+p-1 for p in positions],
            'targets': [continuation[p] for p in positions]}


def selected_positions(length, prompt_length, n=256):
    """Causal target positions: completion only, including the actual last token."""
    import torch
    start, stop = max(0,prompt_length-1), length-2
    if stop < start:
        return torch.empty(0, dtype=torch.long)
    count = min(n, stop-start+1)
    broad = torch.linspace(start, stop, max(1,count//2)).long().tolist()
    chosen = set(broad + list(range(stop-(count-count//2)+1, stop+1)))
    for p in range(stop,start-1,-1):
        if len(chosen) == count:
            break
        chosen.add(p)
    return torch.tensor(sorted(chosen), dtype=torch.long)
