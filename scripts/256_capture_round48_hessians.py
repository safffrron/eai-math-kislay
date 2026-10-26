#!/usr/bin/env python3
"""One native no-cache Qwen pass per trace, full second moments for QTIP.

All Hessians stay on GPU during capture. A completed cache is shared across
trellis rates; no Llama forward or diagonal-only proxy. Separate author source.
"""
import argparse
import fcntl
import json
import torch
from eaimath import frontier48 as f
from eaimath.frontier38 import language, CaptureDone
from eaimath.model import load_model


def capture(source,source_name):
    torch.set_num_threads(8)
    root=f.ROOT/'hessians'/source_name;root.mkdir(parents=True,exist_ok=True)
    contract=dict(source=f.source_identity(source),calibration=f.sha(f.DATA/'calibration.jsonl'),
                  statistic='uncentered X.T X / positions; all input positions')
    marker=root/'complete.json'
    with (root/'capture.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if marker.exists():
            if json.loads(marker.read_text())['contract']!=contract:raise ValueError('Hessian source changed')
            return
        model=load_model(str(source),device='cuda:0',multimodal=True).eval()
        modules={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and
                 f.tensor_role(n+'.weight') in ('mlp','gdn','attention')}
        if len(modules)!=200:raise ValueError(f'Native Hessian scope {len(modules)}/200')
        needed=sum(m.in_features**2*4 for m in modules.values())
        print(f'[R48 QTIP] Hessian allocation {needed/1e9:.2f}GB + BF16 model/forward workspace',flush=True)
        h={n:torch.zeros(m.in_features,m.in_features,device='cuda',dtype=torch.float32) for n,m in modules.items()}
        counts={n:0 for n in modules};handles=[]
        def hook(name):
            def add(module,args):
                x=args[0].detach().reshape(-1,args[0].shape[-1]).float()
                h[name].addmm_(x.T,x);counts[name]+=len(x)
            return add
        for n,m in modules.items():handles.append(m.register_forward_pre_hook(hook(n)))
        def end(*args):raise CaptureDone()
        handles.append(language(model).layers[-1].register_forward_hook(end))
        rows=f.read_rows(f.DATA/'calibration.jsonl')
        try:
            with torch.inference_mode():
                for i,row in enumerate(rows,1):
                    try:model(input_ids=torch.tensor(row['input_ids'],device='cuda')[None],use_cache=False)
                    except CaptureDone:pass
                    if i%16==0:print(f'[R48 QTIP] native Hessians {i}/{len(rows)} traces',flush=True)
        finally:
            for handle in handles:handle.remove()
        for n in modules:
            if not counts[n]:raise ValueError('Unvisited projection '+n)
            f.atomic_torch(root/(f.fingerprint(n+'.weight')+'.pt'),(h.pop(n)/counts[n]).cpu())
        f.atomic_json(marker,dict(contract=contract,positions=counts,projections=len(modules),bytes=needed))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('source_name')
    a=p.parse_args();capture(a.source,a.source_name)
