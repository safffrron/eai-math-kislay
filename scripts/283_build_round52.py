#!/usr/bin/env python3
"""Physical entropy PTQ, projection-level resume, one layer's fields at a time."""
import argparse
import copy
import gc
import json
import tempfile
import time
from pathlib import Path
import torch
from eaimath import frontier52 as f
from eaimath import frontier48 as architecture
from eaimath.entropy52 import water_fit,hptq_fit,tensor_bytes
from eaimath.ptq52 import capture,covariance,fit_best,deployed_error
from eaimath.model import load_model
from eaimath.week5_container import read_container,write_container


def entropy_fit(weight,h,method,allowance,student_h=None,cross=None):
    rate=min(6.,max(.15,8*(allowance-16384)/weight.numel()))
    attempts=[]
    for attempt in range(5):
        if method.startswith('water'):entry,report=water_fit(weight,h,rate,student_h=student_h,cross=cross)
        else:entry,report=hptq_fit(weight,h,rate)
        size=tensor_bytes(entry)+4096
        attempts.append(dict(target_rate=rate,charged_estimate=size))
        if size<=allowance:
            report.update(attempts=attempts,allowance=allowance)
            return entry,report
        rate-=max(.15,8*(size-allowance)/weight.numel()+.05)
        if rate<.1:break
    raise ArithmeticError(f'No entropy representation fitted {allowance:,} bytes; attempts={attempts}')


def build(name,device='cuda:0'):
    if f.build_receipt(name):return
    if f.read_decision(name).get('status')=='PHYSICAL_REJECTED':return
    spec=f.BUILDS[name];parent=f.package(spec['parent'])
    torch.set_num_threads(8);torch.manual_seed(f.TRAIN_SEED)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    payload,assets,_=read_container(parent,workers=4)
    entries=payload.get('entries',payload.get('state_dict'))
    if spec['method']=='shrink':
        count=0
        for key,e in entries.items():
            if e['kind']=='centroid_residual':
                e['left']=(e['left'].float()*spec['factor']).bfloat16();count+=1
        if count!=200:raise ValueError(f'Expected 200 R51 outer residuals, got {count}')
        f.publish(name,payload,assets,dict(scaled_outer_residuals=count,factor=spec['factor'],no_training=True));return
    work=f.ROOT/'ptq'/name;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=f.VERSION,recipe=spec,parent_sha=f.sha(parent/'model.safetensors'),
        data=f.sha(f.DATA/'train.jsonl'),source={str(p):[p.stat().st_size,p.stat().st_mtime_ns]
            for p in architecture.resolve_safetensor_files(f.SOURCE)})
    marker=work/'contract.json'
    if marker.exists() and json.loads(marker.read_text())!=contract:raise ValueError('Frozen PTQ input changed')
    f.atomic_json(marker,contract)
    model=load_model(str(f.SOURCE),device='cpu',multimodal=True).eval().requires_grad_(False)
    student=copy.deepcopy(model) if spec['method']=='water_drift' else None
    for m in (model,student):
        if m is not None:
            m.model.language_model.to(device);m.model.language_model.set_attn_implementation('sdpa')
    modules={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear)
        and architecture.tensor_role(n+'.weight') in ('mlp','gdn','attention')}
    if len(modules)!=200:raise ValueError(f'Unexpected native projection count: {len(modules)}')
    # All non-body data (predictor, embedding rows, protected dynamics, assets)
    # are inherited exactly. Their actual compressed bytes reduce the budget.
    stripped=copy.deepcopy(payload);base_entries=stripped.get('entries',stripped.get('state_dict'))
    for n in modules:del base_entries[n+'.weight']
    with tempfile.TemporaryDirectory(prefix='overhead-',dir=work) as tmp:
        overhead=write_container(stripped,assets,Path(tmp)/'p',target=10 if name[0]=='a' else 20,
            candidate='overhead',effort='fast',reuse_from=parent)['physical_bytes']
    del stripped,entries,payload
    remaining=spec['physical_goal']-overhead-2_000_000
    if remaining<=0:raise ValueError('No physical body budget')
    def priority(n,m):
        role=architecture.tensor_role(n+'.weight')
        return m.weight.numel()*dict(mlp=1.,gdn=1.15,attention=1.1)[role]
    remaining_weight=sum(priority(n,m) for n,m in modules.items())
    rows=f.read_rows(f.DATA/'train.jsonl')[:spec['calibration_examples']]
    reports={};began=time.monotonic()
    for layer_id,layer in enumerate(model.model.language_model.layers):
        group={n:m for n,m in modules.items() if n.startswith(f'model.language_model.layers.{layer_id}.')}
        pending={n:m for n,m in group.items() if not (work/(n+'.pt')).exists()}
        fields=capture(model,layer,pending,rows,device,spec['calibration_length'],spec['positions_per_example']) if pending else {}
        student_fields=(capture(student,student.model.language_model.layers[layer_id],
            {n:student.get_submodule(n) for n in pending},rows,device,spec['calibration_length'],spec['positions_per_example'])
            if student is not None and pending else {})
        for n,m in group.items():
            path=work/(n+'.pt');allowance=int(remaining*priority(n,m)/remaining_weight)
            if not path.exists():
                h=covariance(fields[n],device=device);hs=cross=None
                if student is not None:
                    hs=covariance(student_fields[n],device=device);cross=covariance(fields[n],student_fields[n],device=device)
                print(f'[R52 {name}] {len(reports)+1}/200 {n}; allowance {allowance:,} bytes',flush=True)
                if spec['method']=='aqlm_best':
                    books=(4 if architecture.tensor_role(n+'.weight')=='attention' else 3) if name[0]=='a' else (8 if architecture.tensor_role(n+'.weight')=='attention' else 6)
                    entry,report=fit_best(m.weight,h,books,seed=f.TRAIN_SEED+len(reports))
                else:
                    try:entry,report=entropy_fit(m.weight,h,spec['method'],allowance,hs,cross)
                    except ArithmeticError as error:
                        f.decision(name,'PHYSICAL_REJECTED',reason=str(error),projection=n,completed_projections=len(reports));return
                report.update(calibration_positions=len(fields[n]),role=architecture.tensor_role(n+'.weight'))
                report.update(deployed_error(m.weight,f.decode_entry(entry),fields[n],student_fields.get(n)))
                f.atomic_torch(path,dict(entry=entry,report=report))
                del h,hs,cross
            saved=torch.load(path,map_location='cpu',weights_only=False);e=saved['entry'];reports[n]=saved['report']
            remaining-=tensor_bytes(e)+4096;remaining_weight-=priority(n,m)
            if student is not None:
                with torch.no_grad():student.get_submodule(n).weight.copy_(f.decode_entry(e).to(device))
            print(f'[R52 {name}] saved {len(reports)}/200; {(time.monotonic()-began)/3600:.2f}h',flush=True)
            fields.pop(n,None);student_fields.pop(n,None);del saved,e;gc.collect()
        del fields,student_fields
    model=student=modules=group=pending=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    payload,assets,_=read_container(parent,workers=4);entries=payload.get('entries',payload.get('state_dict'))
    for n in reports:entries[n+'.weight']=torch.load(work/(n+'.pt'),map_location='cpu',weights_only=False)['entry']
    f.publish(name,payload,assets,dict(contract=contract,projections=reports,overhead_bytes=overhead,
        scope='Source-body PTQ + exact inherited embedding/protected representation. Drift uses quantized earlier BODY layers, source embeddings; not full deployment drift.'))
    # Completed projection caches duplicate the standalone package. Remove only
    # these exact 200 files, after its exact container roundtrip has succeeded.
    for n in reports:(work/(n+'.pt')).unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=f.BUILDS);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();build(a.name,a.device)
