"""R51: dense hard-math distillation and learned representation, A/B only."""
import json
from pathlib import Path
import random
from types import SimpleNamespace
from . import frontier50 as old
from .frontier38 import atomic_json,atomic_torch,read_rows,write_rows,sha,set_module
from .frontier39 import script

ROOT=Path('checkpoints/r51')
DATA=Path('data/r51')
EVIDENCE=Path('experiments/rounds/r51_dense_contest/runtime')
SOURCE=old.old.SOURCE
VERSION=1
TRAIN_SEED=5101
SEEDS=(5101,5102,5103)
STEPS=(128,384)
EARLY_STEP=32
ACCUM=4
DEFAULT_PARENTS={n:old.PARENTS[n] for n in ('a_parent','b_parent')}
TRAJECTORIES={}
for b,method,lr in (('a','centroids',5e-6),('b','residual',3e-5)):
    for name,context,sparse in (('sparse30k',30720,True),('dense8k',8192,False),('dense30k',30720,False)):
        TRAJECTORIES[b+'_'+name]=dict(parent=b+'_parent',method=method,context=context,sparse=sparse,protected=False,lr=lr)
TRAJECTORIES['a_joint30k']=dict(TRAJECTORIES['a_dense30k'],protected=True,protected_lr=1e-4)
TRAJECTORIES['b_trellis30k']=dict(TRAJECTORIES['b_dense30k'],method='trellis',lr=1e-3)
for b in 'ab':
    # Matched to dense30k: change only retention objective, not LR/data/capacity.
    TRAJECTORIES[b+'_trust30k']=dict(TRAJECTORIES[b+'_dense30k'],parent_kl=1.,anchor_positions=64)
BUILDS={b+'_aqlm':dict(parent=b+'_parent',method='upstream_aqlm',body_books=body,attention_books=attention,
    group=16,epochs=2,continuous_steps=12,beam=4) for b,body,attention in (('a',3,4),('b',6,8))}
for b in 'ab':
    TRAJECTORIES[b+'_aqlm_dense30k']=dict(parent=b+'_aqlm',method='additive',context=30720,
        sparse=False,protected=False,lr=1e-4)
    TRAJECTORIES[b+'_aqlm_dense8k']=dict(TRAJECTORIES[b+'_aqlm_dense30k'],context=8192)
    TRAJECTORIES[b+'_pv8k']=dict(TRAJECTORIES[b+'_aqlm_dense8k'],method='pv',lr=1e-4)
    for window in (1,4):
        source=f'{b}_block{window}'
        BUILDS[source]=dict(parent=b+'_parent',method='block_qat',window=window,
            train_examples=64,validation_examples=8,context=2048,epochs=4,
            weight_lr=2e-5 if b=='a' else 1e-5,quantizer_lr=1e-4,group=128,
            numerical_core='native_centroid_tree' if b=='a' else 'efficientqat_affine')
        TRAJECTORIES[source+'_dense30k']=dict(parent=source,method='centroids' if b=='a' else 'affine',
            context=30720,sparse=False,protected=False,lr=5e-6 if b=='a' else 1e-5)
def planned_steps():
    return tuple(sorted(set(STEPS)|({EARLY_STEP} if EARLY_STEP<max(STEPS) else set())))


def training_steps(name):
    # Already-started trajectories keep their original schedule. In particular,
    # do not invent a step32 export from a state that has passed that point.
    p=ROOT/'learning'/name/'contract.json'
    return tuple(json.loads(p.read_text())['steps']) if p.exists() else planned_steps()


ARMS={f'{name}_s{step}':dict(spec,trajectory=name,step=step) for name,spec in TRAJECTORIES.items() for step in planned_steps()}
PANELS=('hmmt_dev','hmmt_nov','transfer')


def parents():
    p=DATA/'parents.json'
    return {n:Path(v['path']) for n,v in json.loads(p.read_text()).items()} if p.exists() else DEFAULT_PARENTS


def package(name):
    return parents()[name] if name.endswith('_parent') else ROOT/'packages'/name


def decode_entry(entry):
    if entry['kind']=='r51_affine':
        from .block51 import affine_decode
        return affine_decode(entry)
    if entry['kind']=='r51_aqlm':
        from .additive51 import decode
        return decode(entry)
    if entry['kind']=='r51_trellis_lut':
        from .learning51 import decode_trellis
        return decode_trellis(entry)
    if entry['kind']=='centroid_residual':
        return (decode_entry(entry['base']).float()+entry['left'].float()@entry['right'].float()).bfloat16()
    return old.decode_entry(entry)


def restore(source,destination):
    from . import week5_restore as legacy
    original=legacy.decode_entry
    # Capture fallback before replacing: old.decode_entry calls this module too.
    def extended(e):
        if e['kind']=='r51_affine':
            from .block51 import affine_decode
            return affine_decode(e)
        if e['kind']=='r51_aqlm':
            from .additive51 import decode
            return decode(e)
        if e['kind']=='r51_trellis_lut':
            from .learning51 import decode_trellis
            return decode_trellis(e)
        if e['kind']=='centroid_residual':
            return (extended(e['base']).float()+e['left'].float()@e['right'].float()).bfloat16()
        if e['kind']=='r48_qtip':
            from .trellis48 import decode
            return decode(e)
        if e['kind']=='r48_upstream':return old.old.old.decode_upstream(e)
        if e['kind']=='r49_gain':return old.old.effective_weight(extended(e['base']),e['log_in'],e['log_out'])
        return original(e)
    legacy.decode_entry=extended
    try:return legacy.reconstruct(source,destination,decode_workers=4)
    finally:legacy.decode_entry=original


def restorer():
    module=script('251_eval_round48')
    module.f=SimpleNamespace(ROOT=ROOT,restore=restore,sha=sha,atomic_json=atomic_json)
    return module


def training_view(row,spec,index):
    import torch
    # Both long arms use exactly the same 8k->16k->30k curriculum. Therefore
    # sparse-vs-dense does not change prefix, order, optimizer steps or data.
    context=spec['context']
    if context>8192:
        context=8192 if index<32 else 16384 if index<96 else context
    ids=row['ids'][:context]
    positions=list(range(row['prompt_length']-1,len(ids)-1))
    if not positions:raise ValueError('No completion labels')
    if spec['sparse'] and len(positions)>64:
        positions=sorted(random.Random(TRAIN_SEED+index).sample(positions,64))
    return ids,torch.tensor(positions,dtype=torch.long)


def install(model,spec,payload,weight_audit=None):
    import torch
    from .frontier44 import residual_linear
    from .learning51 import trellis_linear
    from .additive51 import additive_linear
    entries=payload.get('entries',payload.get('state_dict'))
    model.requires_grad_(False);modules={};protected={}
    for name,layer in list(model.named_modules()):
        if isinstance(layer,torch.nn.Linear) and old.old.old.tensor_role(name+'.weight') in ('mlp','gdn','attention'):
            if spec['method']=='residual':
                original=entries[name+'.weight']
                wrapped=residual_linear(layer,16 if original['kind']!='centroid_residual' else original['left'].shape[1])
                wrapped.reuses_residual=original['kind']=='centroid_residual'
                if wrapped.reuses_residual:
                    # Continue an R50 correction, do not charge another rank16
                    # on top of an already near-ceiling parent.
                    with torch.no_grad():
                        wrapped.base.copy_(decode_entry(original['base']).to(layer.weight.device))
                        wrapped.left.copy_(original['left']);wrapped.right.copy_(original['right'])
            elif spec['method']=='trellis':
                wrapped=trellis_linear(layer,entries[name+'.weight'])
                if weight_audit is not None:
                    from .learning51 import audit_trellis_initialization
                    weight_audit[name]=audit_trellis_initialization(wrapped,layer.weight)
                    if len(weight_audit)%25==0:
                        print(f'[R51 trellis initialization] {len(weight_audit)}/200 projections audited',flush=True)
            elif spec['method']=='additive':wrapped=additive_linear(layer,entries[name+'.weight'])
            elif spec['method']=='affine':
                from .block51 import affine_linear
                e=entries[name+'.weight']
                wrapped=affine_linear(layer,bits=e['bits'],group=e['group'],entry=e,full=False)
            else:wrapped=old.adaptive_entry_linear(layer,entries[name+'.weight'])
            set_module(model,name,wrapped);modules[name]=wrapped
    if len(modules)!=200:raise ValueError(f'Expected200 native projections, found{len(modules)}')
    if spec['protected']:
        # Original named parameters only, excluding new wrapper internals and
        # the tied embedding/head. Preserve native BF16 parameter arithmetic.
        class BF16Parameter(torch.nn.Module):
            def forward(self,value):return value.bfloat16()
        from torch.nn.utils import parametrize
        for name,p in list(model.named_parameters()):
            if name in entries and old.old.old.tensor_role(name)=='protected':
                path,_,key=name.rpartition('.')
                owner=model.get_submodule(path)
                parametrize.register_parametrization(owner,key,BF16Parameter(),unsafe=True)
                master=getattr(owner.parametrizations,key).original
                master.data=master.data.float();master.requires_grad_(True)
                protected[name]=master
        if not protected:raise ValueError('No native protected parameters found')
    return modules,protected


def export_entries(payload,modules,protected,spec):
    from .pack import pack_tensor
    entries=payload.get('entries',payload.get('state_dict'))
    for name,module in modules.items():
        key=name+'.weight'
        entries[key]=(dict(kind='centroid_residual',base=entries[key]['base'] if module.reuses_residual else entries[key],**module.factors())
            if spec['method']=='residual' else module.entry())
    for name,value in protected.items():entries[name]=pack_tensor(value.detach().bfloat16().cpu(),bits=16)
    return payload


def publish(name,payload,assets,training):
    import os,tempfile
    from .week5_container import write_container,CEILINGS
    recipe=ARMS[name] if name in ARMS else BUILDS[name]
    dest=package(name);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError('Frozen R51 package already exists: '+str(dest))
    with tempfile.TemporaryDirectory(prefix='.publish-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=10 if name[0]=='a' else 20,
            candidate=name,effort='fast',reuse_from=package(recipe['parent']))
        report.update(recipe=recipe,version=VERSION,training=training,charged_directory_bytes=0)
        for _ in range(8):
            atomic_json(ready/'r51-build.json',report)
            charged=sum(p.stat().st_size for p in ready.rglob('*') if p.is_file())
            status='SIZE_PASS' if charged<=CEILINGS[report['target']] else 'SIZE_REJECTED'
            if report['charged_directory_bytes']==charged and report['status']==status:break
            report.update(charged_directory_bytes=charged,status=status)
        else:raise ValueError('Size accounting did not stabilize')
        os.rename(ready,dest)
    atomic_json(EVIDENCE/('build_'+name+'.json'),report)
    return report


def build_receipt(name):
    p=package(name)/'r51-build.json'
    if not p.exists():return None
    r=json.loads(p.read_text())
    recipe=ARMS[name] if name in ARMS else BUILDS[name]
    if r['recipe']!=recipe or r['version']!=VERSION:raise ValueError('Frozen R51 recipe changed')
    if (package(name)/'model.safetensors').stat().st_size!=r['physical_bytes']:raise ValueError('Package changed')
    return r


def result_path(name,panel,seed):return EVIDENCE/f'{name}_{panel}_s{seed}'


def summary(name,panel,seed=SEEDS[0]):
    p=result_path(name,panel,seed)/'summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def code_identity():
    import importlib.metadata as md
    paths=[Path(__file__),*[Path('src/eaimath')/(n+'51.py') for n in ('learning','additive','pv','block')],*sorted(Path('scripts').glob('*round51*.py'))]
    return dict(files={str(p):sha(p) for p in paths},versions={k:md.version(k) for k in ('torch','transformers','vllm')})


def require_setup():
    p=Path('.work/r51/setup-pass.json')
    if not p.exists() or json.loads(p.read_text())!=code_identity():raise SystemExit('Run ./scripts/setup_round51.sh first')
