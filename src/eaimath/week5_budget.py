"""Budgeted AutoRound/GPTQ MLP hybrids; a lossy experiment, not lossless reuse.

Protect every AutoRound GDN/attention/embedding entry. Substitute only selected
MLP matrices with the retained calibrated R13 three-bit representation. Ranking
is an explicitly imperfect decoded-weight perturbation proxy, not math accuracy.
"""
import math

import torch

from .week5_container import encode_bytes, raw_tensor
from .week5_restore import decode_entry


POLICIES = ('min_change', 'protect_down', 'spread_depth')

def stream_bytes(value):
    if torch.is_tensor(value):
        return len(encode_bytes(raw_tensor(value), value.element_size())[0])
    if isinstance(value, dict):
        return sum(stream_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(stream_bytes(v) for v in value)
    return 0


def measure_options(high, low):
    rows = []
    for name, entry in high.items():
        if '.mlp.' not in name or entry['kind'] != 'gptq_codes':
            continue
        other = low[name]
        if entry['bits'] != 4 or other['kind'] != 'gptq_codes' or other['bits'] != 3:
            raise ValueError(f'Expected calibrated MLP4 -> MLP3 pair: {name}')
        a, b = decode_entry(entry).float(), decode_entry(other).float()
        if a.shape != b.shape:
            raise ValueError(f'Mismatched MLP shapes: {name}')
        nmse = float((a-b).square().mean() / a.square().mean().clamp_min(1e-30))
        saving = stream_bytes(entry)-stream_bytes(other)
        rows.append(dict(name=name, layer=int(name.split('.layers.')[1].split('.')[0]),
                         down='.down_proj.' in name, nmse=nmse, saving=saving,
                         priority=nmse/max(saving, 1)))
        print(f'[Week5 budget] {len(rows)} MLPs: {name}; saving={saving:,}; change={nmse:.5f}', flush=True)
    if not rows:
        raise ValueError('No calibrated MLP substitution options')
    return rows


def select(rows, required_saving, policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    if required_saving <= 0:
        return []
    remaining = [r for r in rows if r['saving'] > 0 and math.isfinite(r['nmse'])]
    chosen, saved, depth = [], 0, {}
    while remaining and saved < required_saving:
        def key(row):
            if policy == 'protect_down':
                return (row['down'], row['priority'], row['name'])
            if policy == 'spread_depth':
                return (depth.get(row['layer'], 0), row['priority'], row['name'])
            return (row['priority'], row['name'])
        row = min(remaining, key=key)
        chosen.append(row['name']); saved += row['saving']
        depth[row['layer']] = depth.get(row['layer'], 0)+1
        remaining.remove(row)
    if saved < required_saving:
        raise ValueError(f'All MLP substitutions save only {saved:,}, need {required_saving:,}; no silent GDN downgrade')
    return chosen


def hybrid(high, low, names):
    entries = dict(high['state_dict'])
    if not names:
        raise ValueError('Empty substitution is not a new candidate')
    for name in names:
        if '.mlp.' not in name or low['state_dict'][name].get('bits') != 3:
            raise ValueError(f'Forbidden substitution: {name}')
        entries[name] = low['state_dict'][name]
    return {**high, 'state_dict': entries}
