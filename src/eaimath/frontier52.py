"""Final A/B campaign: entropy PTQ, deletion masks, output-aware recovery."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from . import frontier51 as old
from .frontier38 import (atomic_json, atomic_torch as atomic_torch, read_rows as read_rows,
    write_rows as write_rows, sha, set_module as set_module)
from .frontier39 import script

ROOT = Path('checkpoints/r52')
DATA = Path('data/r52')
EVIDENCE = Path('experiments/rounds/r52_final_frontier/runtime')
SOURCE = old.SOURCE
VERSION = 1
TRAIN_SEED = 5201
SEEDS = old.SEEDS
PANELS = ('hmmt_dev', 'hmmt_nov', 'transfer', 'fresh')
ACCUM = 4
DEFAULT_CONTROLS = {
    **old.parents(), 'b_sparse32': old.package('b_sparse30k_s32'),
    'b_submitted': Path('checkpoints/r43/packages/b_tile'),
    'b_r46': Path('checkpoints/r46/packages/b_matched_ce'),
}
BUILDS = {}
for band in 'ab':
    for method in ('water', 'water_drift', 'hptq', 'aqlm_best'):
        BUILDS[f'{band}_{method}'] = dict(band=band, method=method, parent=band+'_parent',
            calibration_examples=32, calibration_length=4096, positions_per_example=256,
            physical_goal=850_000_000 if band=='a' else 1_710_000_000)
for label, factor in (('quarter', .25), ('half', .5)):
    BUILDS['b_sparse_'+label] = dict(band='b', method='shrink', parent='b_sparse32', factor=factor)

# Four deletion trajectories: author mask mechanism, native objectives and data.
TRAJECTORIES = {
    'b_delete_ce': dict(parent='b_parent', method='deletion', objective='ce', steps=[32,128,256], lr=1e-4),
    'b_delete_anchor': dict(parent='b_parent', method='deletion', objective='ce_anchor', steps=[32,128,256], lr=1e-4),
    'b_sparse_delete': dict(parent='b_sparse32', method='deletion', objective='ce_anchor', steps=[32,128], lr=1e-4),
    'a_new_delete': dict(parent='a_selected', method='deletion', objective='ce_anchor', steps=[32,128], lr=1e-4),
    'b_output_kl1': dict(parent='b_parent', method='last_block', objective='source_kl', depth=1, steps=[32,128], lr=3e-5),
    'b_output_kl4': dict(parent='b_parent', method='last_block', objective='source_kl', depth=4, steps=[32,128], lr=3e-5),
    'b_output_hidden1': dict(parent='b_parent', method='last_block', objective='source_hidden', depth=1, steps=[32,128], lr=3e-5),
    'b_new_output': dict(parent='b_selected', method='last_block', objective='source_kl', depth=1, steps=[32,128], lr=3e-5),
}
ARMS = {f'{n}_s{s}': dict(v, trajectory=n, step=s, band=n[0]) for n,v in TRAJECTORIES.items() for s in v['steps']}


def controls():
    p = DATA/'parents.json'
    return {n:Path(v['path']) for n,v in json.loads(p.read_text()).items()} if p.exists() else DEFAULT_CONTROLS


def resolve_parent(name):
    if name.endswith('_selected'):
        return json.loads((EVIDENCE/'build-selection.json').read_text())[name]
    return name


def package(name):
    name = resolve_parent(name)
    return controls()[name] if name in controls() else ROOT/'packages'/name


def decode_entry(entry):
    if entry['kind'] in ('r52_water','r52_hptq'):
        from .entropy52 import decode
        return decode(entry)
    if entry['kind']=='r52_delete':
        import torch
        # Gate IDs are row-major, but QTIP can return column-major weights.
        # Own a row-major copy: reshaping a strided parent could mask a temporary.
        w=decode_entry(entry['base']).clone(memory_format=torch.contiguous_format)
        w.view(-1)[entry['deleted'].long()]=0
        return w
    if entry['kind']=='centroid_residual':
        return (decode_entry(entry['base']).float()+entry['left'].float()@entry['right'].float()).bfloat16()
    return old.decode_entry(entry)


def restore(source,destination):
    # old.restore captures legacy fallback, so intercept only new/nested kinds
    # and let that tested restorer install its normal R48/R51 dispatch.
    from . import week5_restore as legacy
    original=legacy.decode_entry
    def extra(e):
        if e['kind'] in ('r52_water','r52_hptq','r52_delete'):
            return decode_entry(e)
        return original(e)
    legacy.decode_entry=extra
    try: return old.restore(source,destination)
    finally: legacy.decode_entry=original


def restorer():
    mod=script('251_eval_round48')
    mod.f=SimpleNamespace(ROOT=ROOT,restore=restore,sha=sha,atomic_json=atomic_json)
    return mod


def recipe(name): return ARMS[name] if name in ARMS else BUILDS[name]


def publish(name,payload,assets,diagnostics):
    from .week5_container import write_container, CEILINGS
    spec=recipe(name); dest=package(name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError('Frozen R52 package exists: '+str(dest))
    with tempfile.TemporaryDirectory(prefix='.publish-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=10 if spec['band']=='a' else 20,
            candidate=name,effort='fast',reuse_from=package(spec['parent']))
        report.update(recipe=spec,version=VERSION,diagnostics=diagnostics,charged_directory_bytes=0)
        for _ in range(8):
            atomic_json(ready/'r52-build.json',report)
            charged=sum(p.stat().st_size for p in ready.rglob('*') if p.is_file())
            status='SIZE_PASS' if charged<=CEILINGS[report['target']] else 'SIZE_REJECTED'
            if report['charged_directory_bytes']==charged and report['status']==status: break
            report.update(charged_directory_bytes=charged,status=status)
        else: raise ValueError('Complete size accounting did not stabilize')
        os.rename(ready,dest)
    atomic_json(EVIDENCE/('build_'+name+'.json'),report)
    return report


def build_receipt(name):
    if name not in BUILDS and name not in ARMS: return None
    p=package(name)/'r52-build.json'
    if not p.exists(): return None
    r=json.loads(p.read_text())
    if r['version']!=VERSION or r['recipe']!=recipe(name): raise ValueError('R52 frozen recipe changed: '+name)
    if (package(name)/'model.safetensors').stat().st_size!=r['physical_bytes']: raise ValueError('Package changed: '+name)
    return r


def result_path(name,panel,seed): return EVIDENCE/f'{name}_{panel}_s{seed}'


def summary(name,panel='hmmt_dev',seed=SEEDS[0]):
    p=result_path(name,panel,seed)/'summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def decision(name,status,**details):
    atomic_json(EVIDENCE/('decision_'+name+'.json'),dict(status=status,**details))


def read_decision(name):
    p=EVIDENCE/('decision_'+name+'.json')
    return json.loads(p.read_text()) if p.exists() else {}


def code_identity():
    import importlib.metadata as md
    paths=[*Path('src/eaimath').glob('*52.py'),*Path('scripts').glob('*round52*.py')]
    return dict(files={str(p):sha(p) for p in sorted(paths)},
        versions={n:md.version(n) for n in ('torch','transformers','constriction','numpy')})


def require_setup():
    p=Path('.work/r52/setup-pass.json')
    if not p.exists() or json.loads(p.read_text())!=code_identity():
        raise SystemExit('Run ./scripts/setup_round52.sh once after pulling updated code')
