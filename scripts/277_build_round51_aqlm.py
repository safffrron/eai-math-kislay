#!/usr/bin/env python3
"""Native-Qwen AQLM: one decoder layer's full XTX at a time, projection resume."""
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from eaimath import frontier51 as f
from eaimath.additive51 import fit,REVISION
from eaimath.model import load_model
from eaimath.week5_container import read_container


class CapturedLayer(Exception):pass


def capture(model,layer,modules,rows,device,max_length=2048):
    h={n:torch.zeros((m.in_features,m.in_features),device=device) for n,m in modules.items()}
    counts={n:0 for n in modules};handles=[]
    def hook(name):
        def accumulate(module,inputs):
            x=inputs[0].detach().reshape(-1,inputs[0].shape[-1]).float()
            h[name].addmm_(x.T,x);counts[name]+=len(x)
        return accumulate
    def stop(*args):raise CapturedLayer()
    for n,m in modules.items():handles.append(m.register_forward_pre_hook(hook(n)))
    handles.append(layer.register_forward_hook(stop))
    try:
        with torch.no_grad():
            for row in rows:
                ids=torch.tensor(row['ids'][:max_length],device=device)[None]
                try:model.model.language_model(input_ids=ids,use_cache=False)
                except CapturedLayer:pass
                else:raise RuntimeError('Calibration did not reach requested decoder layer')
    finally:
        for handle in handles:handle.remove()
    for n in h:
        if not counts[n]:raise ValueError('No calibration positions: '+n)
        h[n].div_(counts[n])
    return h,counts


def build(name,device='cuda:0'):
    if f.build_receipt(name):return
    spec=f.BUILDS[name];parent=f.package(spec['parent'])
    bound=json.loads((f.DATA/'parents.json').read_text())[spec['parent']]
    if f.sha(parent/'model.safetensors')!=bound['sha256']:raise ValueError('Frozen parent changed')
    work=f.ROOT/'additive'/name;work.mkdir(parents=True,exist_ok=True)
    source_files=f.old.old.old.resolve_safetensor_files(f.SOURCE)
    contract=dict(recipe=spec,source={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in source_files},
        inherited_parent_sha=bound['sha256'],train_sha=f.sha(f.DATA/'train.jsonl'),revision=REVISION,
        calibration_examples=32,calibration_length=2048,seed=f.TRAIN_SEED)
    marker=work/'contract.json'
    if marker.exists() and json.loads(marker.read_text())!=contract:raise ValueError('AQLM build contract changed')
    f.atomic_json(marker,contract)
    torch.set_num_threads(8)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    model=load_model(str(f.SOURCE),device='cpu',multimodal=True).eval().requires_grad_(False)
    model.model.language_model.to(device);model.model.language_model.set_attn_implementation('sdpa')
    rows=f.read_rows(f.DATA/'train.jsonl')[:32];reports={};count=0;began=time.monotonic()
    all_modules={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear)
        and f.old.old.old.tensor_role(n+'.weight') in ('mlp','gdn','attention')}
    if len(all_modules)!=200:raise ValueError('Expected 200 native compressed projections')
    for layer_id,layer in enumerate(model.model.language_model.layers):
        prefix=f'model.language_model.layers.{layer_id}.'
        modules={n:m for n,m in all_modules.items() if n.startswith(prefix)}
        pending={n:m for n,m in modules.items() if not (work/(n+'.pt')).exists()}
        moments,counts=capture(model,layer,pending,rows,device) if pending else ({},{})
        for n,m in modules.items():
            path=work/(n+'.pt');role=f.old.old.old.tensor_role(n+'.weight')
            if not path.exists():
                books=spec['attention_books'] if role=='attention' else spec['body_books']
                print(f'[R51 {name}] fitting {count+1}/200: {n}, shape{tuple(m.weight.shape)}, {books}books; full-XTX calibration',flush=True)
                entry,report=fit(m.weight,moments[n],books,seed=f.TRAIN_SEED+count,
                    epochs=spec['epochs'],steps=spec['continuous_steps'],beam=spec['beam'])
                report.update(calibration_positions=counts[n],role=role)
                f.atomic_torch(path,dict(entry=entry,report=report))
                del moments[n];gc.collect()
            saved=torch.load(path,map_location='cpu',weights_only=False);reports[n]=saved['report'];count+=1
            print(f'[R51 {name}] projection {count}/200; {n}; exported MSE{reports[n]["exported_bf16_mse"]:.6g}; '
                f'elapsed{(time.monotonic()-began)/3600:.2f}h',flush=True)
        del moments
    # Retain the parent's exact embedding/predictor/small dynamics. Replace all
    # 200 body projections with the source-model AQLM representation. Explicit
    # hybrid recipe, not a claim of paper-identical whole-model quantization.
    model=all_modules=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    payload,assets,_=read_container(parent,workers=4)
    entries=payload.get('entries',payload.get('state_dict'))
    for n in reports:entries[n+'.weight']=torch.load(work/(n+'.pt'),map_location='cpu',weights_only=False)['entry']
    f.publish(name,payload,assets,dict(contract=contract,projections=reports,direct_supervised_labels=0,
        prefix_tokens=0,trainable_parameters=0,note='AQLM activation-reconstruction PTQ; no end-to-end CE yet'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=f.BUILDS);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();build(a.name,a.device)
