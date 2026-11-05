"""R50: stronger-teacher sequence distillation on retained physical frontiers.

No inference-time teacher, answer retrieval, or modification of prior releases.
Residual forward and offline export use exactly the same BF16 weight arithmetic.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import random
from . import frontier49 as old
from .frontier38 import atomic_json, atomic_torch, read_rows, write_rows, sha, set_module
from .frontier39 import script

ROOT = Path('checkpoints/r50')
DATA = Path('data/r50')
EVIDENCE = Path('experiments/rounds/r50_stronger_teacher/runtime')
VERSION = 1
SEED = 4510
TRAIN_SEED = 5001
TEACHER_ID = 'Qwen/Qwen3.5-9B'
TEACHER = ROOT/'teacher'
STEPS = (128, 384)
ACCUM = 4
POSITIONS = 64
PANELS = ('main', 'gsm', 'contest', 'contest_s4520')
PARENTS = {
    'a_parent': old.package('control_a_r44'),
    'b_parent': old.package('b_qtip_out4'),
    'b_qtip': old.package('qtip_b'),
    'c_parent': old.package('hqq_c_w6e4'),
    'c_uniform': old.package('control_c_uniform6'),
    'c_qtip': old.package('qtip_c'),
}
# Canonical/teacher pairs share accepted questions, order, capacity and schedule.
# The 8k/30k B pair alone changes the available prefix horizon.
TRAJECTORIES = {
    'b_canonical': dict(parent='b_parent', rank=16, target='canonical', context=30720),
    'b_teacher8k': dict(parent='b_parent', rank=16, target='teacher', context=8192),
    'b_teacher30k': dict(parent='b_parent', rank=16, target='teacher', context=30720),
    'c_canonical': dict(parent='c_parent', rank=32, target='canonical', context=30720),
    'c_teacher30k': dict(parent='c_parent', rank=32, target='teacher', context=30720),
    'c_uniform_teacher30k': dict(parent='c_uniform', rank=32, target='teacher', context=30720),
    'a_canonical': dict(parent='a_parent', rank=0, target='canonical', context=30720),
    'a_teacher30k': dict(parent='a_parent', rank=0, target='teacher', context=30720),
}
ARMS = {f'{name}_s{step}': dict(**spec, trajectory=name, step=step)
        for name, spec in TRAJECTORIES.items() for step in STEPS}
CONTROLS = PARENTS
BASELINES = dict(a='a_parent', b='b_parent', c='c_parent')


def band(name):
    return name[0]


def package(name):
    return PARENTS[name] if name in PARENTS else ROOT/'packages'/name


def decode_entry(entry):
    if entry['kind']=='centroid_residual':
        return (decode_entry(entry['base']).float()+entry['left'].float()@entry['right'].float()).bfloat16()
    return old.decode_entry(entry)


def parent_cache_name(package_path):
    source = Path(package_path).resolve()
    return next(('parent_'+name for name,path in PARENTS.items() if path.resolve()==source), None)


def is_shared_restore(path):
    return Path(path).resolve() in {(ROOT/'restores'/('parent_'+n)).resolve() for n in PARENTS}


def evaluation_module():
    module = script('251_eval_round48')
    module.f = SimpleNamespace(ROOT=ROOT, DATA=DATA, EVIDENCE=EVIDENCE, VERSION=VERSION,
        SEED=SEED, restore=old.restore, sha=sha, atomic_json=atomic_json,
        read_rows=read_rows, write_rows=write_rows)
    original_ready = module.ready
    def ready(name, package_path):
        import fcntl
        shared = parent_cache_name(package_path)
        # Opt-in prewarming: ordinary runs retain their bounded per-worker
        # behavior. Once warmed, all trajectories/control panels share one copy.
        if shared is None or (name!=shared and not (ROOT/'restores'/shared/'r48-restore.json').exists()):
            return original_ready(name, package_path)
        lockpath = ROOT/'locks'/(shared+'.lock'); lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            result = original_ready(shared,package_path)
        print('[R50] shared CPU-prepared parent ready: '+shared,flush=True)
        return result
    module.ready = ready
    return module


def panel_directory(name, panel):
    path = EVIDENCE/(name+'_'+panel)
    ref = path/'reuse.json'
    if ref.exists():
        row = json.loads(ref.read_text()); source = Path(row['source'])
        if sha(source/'summary.json') != row['sha256']:
            raise ValueError('Referenced result changed: '+str(source))
        return source
    return path


def summary(name, panel):
    path = panel_directory(name, panel)/'summary.json'
    return json.loads(path.read_text()) if path.exists() else None


def training_view(row, context, seed, positions=POSITIONS):
    """Keep the full preceding prefix. Never splice a late segment onto a prompt.

    Short arm truncates *training inputs*, without inventing EOS. Long arm
    includes real endings up to30k. Half the sampled sites emphasize the last
    quarter, half cover the whole available completion; only real next tokens.
    """
    import torch
    ids = row['ids'][:context]
    start, end = row['prompt_length']-1, len(ids)-1
    if not 0 <= start < end:
        raise ValueError('No valid completion labels')
    rng = random.Random(seed)
    tail = range(max(start, end-max(1, (end-start)//4)), end)
    chosen = set(rng.sample(tail, min(positions//2, len(tail))))
    rest = [i for i in range(start, end) if i not in chosen]
    chosen.update(rng.sample(rest, min(positions-len(chosen), len(rest))))
    return ids, torch.tensor(sorted(chosen), dtype=torch.long)


def accepted_response(row):
    # Outcome filtering, not proof verification. Do not train on an unclosed
    # thinking stream or a truncated solution even if it contains the answer.
    return bool(row['correct'] and row['finished'] and '</think>' in row['text'])


def choose_teacher(responses):
    # First correct draw, not shortest-correct selection: no brevity preference.
    return next((r for r in sorted(responses, key=lambda r: r['draw']) if accepted_response(r)), None)


def adaptive_entry_linear(linear, entry):
    """A: train every existing centroid and residual factor, preserve assignments.

    Retained A can nest several residuals. Preserve each BF16 rounding boundary
    recursively, rather than flattening/requantizing its successful parent.
    """
    import torch
    import torch.nn.functional as F
    from .frontier38 import make_centroid_linear

    class Tree(torch.nn.Module):
        def __init__(self, e):
            super().__init__(); self.template = e; self.kind = e['kind']
            if self.kind == 'centroid_residual':
                self.base = Tree(e['base'])
                self.left = torch.nn.Parameter(e['left'].float().to(linear.weight.device))
                self.right = torch.nn.Parameter(e['right'].float().to(linear.weight.device))
            elif self.kind == 'learned_centroids':
                self.codebook = make_centroid_linear(linear, e)
            else:
                raise ValueError('A training requires a learned-centroid tree, got '+self.kind)

        def weight(self):
            if self.kind == 'centroid_residual':
                return (self.base.weight().float() + self.left.bfloat16().float() @
                        self.right.bfloat16().float()).bfloat16()
            c = self.codebook.centers.bfloat16()
            return c.gather(1, self.codebook.codes.long()).reshape(linear.weight.shape)

        def entry(self):
            if self.kind == 'centroid_residual':
                return dict(kind=self.kind, base=self.base.entry(),
                    left=self.left.detach().bfloat16().cpu(), right=self.right.detach().bfloat16().cpu())
            return self.codebook.entry()

        def forward(self, x):
            return F.linear(x, self.weight().to(x.dtype), linear.bias)

        def parent_weight(self):
            return linear.weight.detach()
    return Tree(entry)


def install(model, spec, payload=None):
    import torch
    from .frontier44 import residual_linear
    model.requires_grad_(False); modules = {}
    entries = (payload.get('entries', payload.get('state_dict')) if payload else None)
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, torch.nn.Linear) or old.old.tensor_role(name+'.weight') not in ('mlp', 'gdn', 'attention'):
            continue
        if spec['rank']:
            wrapper = residual_linear(layer, spec['rank'])
        else:
            wrapper = adaptive_entry_linear(layer, entries[name+'.weight'])
        set_module(model, name, wrapper); modules[name] = wrapper
    if len(modules) != 200:
        raise ValueError(f'Expected200 native text projections; found{len(modules)}')
    return modules


def export_entries(payload, modules, spec):
    entries = payload.get('entries', payload.get('state_dict'))
    for name, module in modules.items():
        key = name+'.weight'
        entries[key] = (dict(kind='centroid_residual', base=entries[key], **module.factors())
                        if spec['rank'] else module.entry())
    return payload


def publish(name, payload, assets, report):
    import os
    import tempfile
    from .week5_container import write_container, CEILINGS
    dest = package(name); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError('Do not overwrite a frozen R50 package: '+str(dest))
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=dest.parent) as tmp:
        ready = Path(tmp)/'ready'
        result = write_container(payload, assets, ready, target={'a':10,'b':20,'c':40}[band(name)],
            candidate=name, effort='fast', reuse_from=package(ARMS[name]['parent']))
        result.update(version=VERSION, recipe=ARMS[name], training=report)
        # Reports live outside the submitted payload; size check charges every
        # file actually contained in the package directory.
        result['charged_directory_bytes'] = 0
        for _ in range(8):
            atomic_json(ready/'r50-build.json', result)
            charged = sum(p.stat().st_size for p in ready.rglob('*') if p.is_file())
            status = 'SIZE_PASS' if charged <= CEILINGS[result['target']] else 'SIZE_REJECTED'
            if result['charged_directory_bytes']==charged and result['status']==status:
                break
            result.update(charged_directory_bytes=charged,status=status)
        else:
            raise ValueError('Directory-size report did not stabilize')
        os.rename(ready, dest)
    atomic_json(EVIDENCE/('build_'+name+'.json'), result)
    return result


def build_receipt(name):
    p = package(name)/'r50-build.json'
    if not p.exists():
        return None
    value = json.loads(p.read_text())
    if value['recipe'] != ARMS[name] or value['version'] != VERSION:
        raise ValueError('R50 recipe changed; use a new experiment identity')
    if (package(name)/'model.safetensors').stat().st_size != value['physical_bytes']:
        raise ValueError('R50 package length changed')
    atomic_json(EVIDENCE/('build_'+name+'.json'), value)
    return value


def code_identity():
    import importlib.metadata as md
    paths = [Path(__file__), *sorted(Path('scripts').glob('*round50*.py'))]
    return dict(files={str(p.resolve()):sha(p) for p in paths},
                versions={n:md.version(n) for n in ('torch','transformers','vllm')})


def require_setup():
    p = Path('.work/r50/setup-pass.json')
    if not p.exists() or json.loads(p.read_text()) != code_identity():
        raise SystemExit('Run ./scripts/setup_round50.sh first.')
