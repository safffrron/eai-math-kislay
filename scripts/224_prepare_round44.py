#!/usr/bin/env python3
"""Freeze R44 data, build full-vocabulary six-bit C and restore local packages."""
import argparse
import json
import os
import random
import re
import tempfile
from pathlib import Path

from eaimath import frontier44 as f


def data():
    manifest = f.DATA/'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if any(not Path(p).is_file() or f.sha(p) != h for p, h in saved['files'].items()):
            raise ValueError('R44 frozen data changed')
        return
    rows = f.read_rows('data/r42/natural_train.jsonl')
    # Full-context controls: no online selection based on final answer success.
    rows = [r for r in rows if r['prompt_length'] < 1400 and
            r['prompt_length']+2 < len(r['ids']) <= f.CONTEXT]
    random.Random(f.SEED).shuffle(rows)
    if len(rows) < f.STEPS:
        raise ValueError(f'Need {f.STEPS} complete <=8k natural solutions; found {len(rows)}')
    train = rows[:f.STEPS]
    if len({r['example_id'] for r in train})!=len(train):
        raise ValueError('Duplicate training IDs')
    validation = f.read_rows('data/r42/natural_val.jsonl')
    validation = [r for r in validation if r['prompt_length']+2 < len(r['ids']) <= f.CONTEXT]
    if len(validation) < 16:
        raise ValueError('Need16 complete natural validation problems')
    files = {'offline.jsonl': train, 'validation.jsonl': validation[:16],
             'rollout.jsonl': [{k:r[k] for k in ('example_id','problem','answer')} for r in train]}
    for name, source in {'dev':'dev128', 'main':'main', 'gsm':'gsm', 'formal':'formal'}.items():
        files[name+'.jsonl'] = f.read_rows(f'data/r43/{source}.jsonl')
    # Revisit the untuned recent-contest panel with all three parents. Historical
    # prior evaluations exist; call it a confirmation panel, not unseen holdout.
    from eaimath.data import load_suite
    files['contest.jsonl'] = [dict(example_id=r.example_id, problem=r.problem, answer=r.answer)
                             for r in load_suite(['holdout'])]
    train_ids = {r['example_id'] for r in train}
    normalize=lambda text:re.sub(r'\s+','',text).casefold()
    train_text={normalize(r['problem']) for r in train}
    for name in ('validation','dev','main','gsm','formal','contest'):
        panel=files[name+'.jsonl']
        if len({r['example_id'] for r in panel})!=len(panel):
            raise ValueError('Duplicate evaluation IDs in '+name)
        if train_ids & {r['example_id'] for r in panel} or train_text & {normalize(r['problem']) for r in panel}:
            raise ValueError('Training/evaluation ID or normalized-text overlap in '+name)
    for name, rs in files.items():
        f.write_rows(f.DATA/name, rs)
    report = dict(version=1, seed=f.SEED, counts={k:len(v) for k,v in files.items()},
                  files={str(f.DATA/k):f.sha(f.DATA/k) for k in files},
                  source_hashes={p:f.sha(p) for p in ('data/r42/natural_train.jsonl','data/r42/natural_val.jsonl')},
                  training='512 reused disjoint natural source problems; complete <=8k solutions. No benchmark answers used in training.',
                  evaluation='Main/GSM/formal/dev exposed; recent-contest panel historically evaluated but not used for training or selection. Actual counts frozen in manifest; no fresh/pretraining-clean claim.',
                  limitations='Answer-verified source solutions, not proof-certified. Online paths all retained including wrong/truncated; teacher divergence only, no wrong-answer CE.')
    f.atomic_json(manifest, report)
    f.atomic_json(f.EVIDENCE/'data_population.json', report)


def c6():
    import torch
    from eaimath.frontier36 import resolve_safetensor_files
    from safetensors import safe_open
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container
    from eaimath.frontier39 import script
    dest = f.ROOT/'packages/c_uniform6'
    if dest.exists():
        report = json.loads((f.EVIDENCE/'package_c_uniform6.json').read_text())
        if f.sha(dest/'model.safetensors') != report['sha256']:
            raise ValueError('C6 package changed')
        return
    torch.set_num_threads(8)
    state = {}; aliases = {}
    for path in resolve_safetensor_files(f.SOURCE):
        with safe_open(str(path), framework='pt', device='cpu') as source:
            for key in source.keys():
                if not (key.startswith('model.language_model.') or key == 'lm_head.weight'):
                    continue
                tensor = source.get_tensor(key)
                state[key] = pack_tensor(tensor, bits=6 if tensor.ndim == 2 else 16, group_size=128)
                if len(state) % 50 == 0:
                    print(f'[R44 C6] {len(state)} text tensors packed', flush=True)
    if 'model.language_model.embed_tokens.weight' not in state:
        raise ValueError('C6 source embedding not found')
    if 'lm_head.weight' not in state:
        aliases['lm_head.weight'] = 'model.language_model.embed_tokens.weight'
    payload = dict(state_dict=state, aliases=aliases, method='uniform6-full-vocab-g128',
                   source=str(f.SOURCE))
    assets = script('183_prepare_week5_candidates').runtime_assets(f.SOURCE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-', dir=dest.parent) as tmp:
        ready = Path(tmp)/'ready'
        report = write_container(payload, assets, ready, target=40, candidate='c_uniform6')
        f.atomic_json(f.EVIDENCE/'package_c_uniform6.json', report)
        os.rename(ready, dest)


def restore(name):
    from eaimath.week5_restore import reconstruct
    source = f.package_path(name)
    out = f.ROOT/'restores'/name
    if out.exists():
        if json.loads((out/'r44-restore.json').read_text())['compressed_sha256'] != f.sha(source):
            raise ValueError('Restore source changed')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=out.parent) as tmp:
        ready = Path(tmp)/'ready'
        report = reconstruct(source.parent, ready)
        f.atomic_json(ready/'r44-restore.json', report)
        os.rename(ready, out)
    f.atomic_json(f.EVIDENCE/f'restore_{name}.json', report)


def assemble(name):
    rows = f.assemble_rollouts(f.read_rows(f.DATA/'rollout.jsonl'),
                              f.read_rows(f.EVIDENCE/name/'generations.jsonl'))
    f.write_rows(f.DATA/f'{name}.jsonl', rows)
    f.atomic_json(f.EVIDENCE/f'{name}_population.json', dict(n=len(rows),
        correct=sum(r['rollout_correct'] for r in rows),
        finished=sum(r['rollout_finished'] for r in rows),
        beyond_training_context=sum(len(r['ids'])>f.CONTEXT for r in rows),
        tokens=sum(len(r['ids'])-r['prompt_length'] for r in rows),
        data_sha256=f.sha(f.DATA/f'{name}.jsonl')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('data','c6','restore','assemble'))
    p.add_argument('name', nargs='?')
    a = p.parse_args()
    if a.action == 'data': data()
    elif a.action == 'c6': c6()
    elif a.action == 'restore': restore(a.name)
    else: assemble(a.name)
