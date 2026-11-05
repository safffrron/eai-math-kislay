#!/usr/bin/env python3
"""Matched sequence distillation, two generation-selected checkpoints, exact exports."""
import argparse
import gc
import json
import math
import random
import shutil
import time
import torch
import torch.nn.functional as F
from eaimath import frontier50 as f
from eaimath.model import load_model
from eaimath.week5_container import read_container
from eaimath.frontier38 import cpu_tree


def train(name, device='cuda:0'):
    spec=f.TRAJECTORIES[name]
    if all(f.build_receipt(f'{name}_s{s}') for s in f.STEPS):
        print('[R50 train] both completed exports reused: '+name,flush=True);return
    work=f.ROOT/'learning'/name;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=f.VERSION,recipe=spec,parent_sha=f.sha(f.package(spec['parent'])/'model.safetensors'),
        data=f.sha(f.DATA/'training-manifest.json'),steps=f.STEPS,accum=f.ACCUM,positions=f.POSITIONS,
        seed=f.TRAIN_SEED,anchor_fraction=.25,lr=3e-5 if spec['rank'] else 5e-6,
        selection='both128/384 exported; choose by independent development generation, never teacher KL')
    state_path=work/'resume.pt'
    saved=torch.load(state_path,map_location='cpu',weights_only=False) if state_path.exists() else None
    if saved and saved['contract']!=contract:raise ValueError('R50 training contract changed')
    torch.set_num_threads(8);torch.manual_seed(f.TRAIN_SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    model_path,_=f.evaluation_module().ready('train_'+name,f.package(spec['parent']))
    model=load_model(str(model_path),device='cpu',multimodal=True)
    # The vision tower is unused and remains on CPU; no second teacher is
    # resident during student training. This leaves room for long prefixes.
    model.model.language_model.to(device);model.lm_head.to(device)
    model.tie_weights()
    model.model.language_model.set_attn_implementation('sdpa')
    model.config.use_cache=False
    payload,assets,_=read_container(f.package(spec['parent']),workers=4)
    modules=f.install(model,spec,payload)
    del payload,assets
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(parameters.values(),lr=contract['lr'],weight_decay=0.,foreach=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    canonical=f.read_rows(f.DATA/'canonical_train.jsonl');teacher=f.read_rows(f.DATA/'teacher_train.jsonl')
    if [r['example_id'] for r in teacher]!=[r['example_id'] for r in canonical]:
        raise ValueError('Canonical/teacher training questions not matched')
    order=list(range(len(teacher)));random.Random(f.TRAIN_SEED).shuffle(order)
    start=0;history=[]
    def params_cpu():return {n:p.detach().cpu().clone() for n,p in parameters.items()}
    if saved:
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];history=saved['history']
        torch.set_rng_state(saved['rng'])
        if device.startswith('cuda'):torch.cuda.set_rng_state(saved['cuda_rng'],device)
        del saved
    def save(step):
        f.atomic_torch(state_path,dict(contract=contract,step=step,history=history,parameters=params_cpu(),
            optimizer=cpu_tree(optimizer.state_dict()),rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.startswith('cuda') else None))
    def export(step):
        candidate=f'{name}_s{step}'
        if f.build_receipt(candidate):return
        # Reload pristine representation: s384 must not nest s128 corrections.
        original,metadata,_=read_container(f.package(spec['parent']),workers=4)
        changed=0
        with torch.no_grad():
            for key,layer in modules.items():
                # The exact restored parent is already resident. Do not spend
                # minutes decoding every QTIP matrix again just for this count.
                before=layer.base if spec['rank'] else layer.parent_weight()
                after=layer.effective() if spec['rank'] else layer.weight()
                changed+=int((before!=after).sum())
        trained=f.export_entries(original,modules,spec)
        report=dict(contract=contract,step=step,history=history,
            changed_weight_elements=changed,trainable_parameters=sum(p.numel() for p in parameters.values()),
            max_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
        result=f.publish(candidate,trained,metadata,report)
        print(f'[R50 export] {candidate}: {result["status"]}; {result["charged_directory_bytes"]:,} bytes; changed{changed:,}',flush=True)
    # If interrupted after checkpointing an export step but before publication,
    # reproduce that exact export before advancing the optimizer.
    if start in f.STEPS:export(start)
    began=time.monotonic();model.train()
    for step in range(start,max(f.STEPS)):
        optimizer.zero_grad(set_to_none=True)
        lr=contract['lr']*(.1+.9*.5*(1+math.cos(math.pi*step/max(f.STEPS))))
        for group in optimizer.param_groups:group['lr']=lr
        losses=[];tokens=0;max_length=0;teacher_rows=0
        for micro in range(f.ACCUM):
            index=order[(step*f.ACCUM+micro)%len(order)]
            use_teacher=spec['target']=='teacher' and micro!=0  #25% matched canonical anchors
            row=(teacher if use_teacher else canonical)[index]
            ids,pos=f.training_view(row,spec['context'],f.TRAIN_SEED+step*f.ACCUM+micro)
            ids=torch.tensor(ids,device=device,dtype=torch.long)[None];pos=pos.to(device)
            logits=model(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
            loss=F.cross_entropy(logits.float(),ids[0,pos+1])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training CE; no skipped updates')
            (loss/f.ACCUM).backward()
            losses.append(float(loss.detach()));tokens+=ids.numel();max_length=max(max_length,ids.numel())
            teacher_rows+=int(use_teacher);del loss,logits,ids,pos
        norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1,ce=sum(losses)/len(losses),grad_norm=float(norm),lr=lr,
            prefix_tokens=tokens,max_length=max_length,teacher_rows=teacher_rows))
        if (step+1)%16==0:
            save(step+1)
            print(f'[R50 {name}] updates{step+1}/{max(f.STEPS)}; CE{history[-1]["ce"]:.4f}; '
                f'maxprefix{max_length}; {(time.monotonic()-began)/3600:.2f}h',flush=True)
        if step+1 in f.STEPS:export(step+1)
    f.atomic_json(f.EVIDENCE/('train_'+name+'.json'),dict(contract=contract,history=history,status='TRAINED'))
    model=modules=parameters=optimizer=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    # Own BF16 copy only; leave parent and optimizer state for reproducibility.
    if (not f.is_shared_restore(model_path) and model_path.is_dir() and not model_path.is_symlink()
            and (model_path/'r48-restore.json').exists()):
        shutil.rmtree(model_path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name',choices=f.TRAJECTORIES)
    p.add_argument('--device',default='cuda:0');a=p.parse_args();train(a.name,a.device)
