#!/usr/bin/env python3
"""Frozen-parent deletion masks or last-block output-aware low-rank recovery."""
import argparse
import gc
import json
import math
import time
import torch
from eaimath import frontier52 as f
from eaimath.frontier44 import residual_linear,eligible
from eaimath.frontier38 import cpu_tree
from eaimath.learning51 import completion_loss,initialization_probe,compare_initialization
from eaimath.learning52 import DeletedLinear,CrossHeadKL,training_view,wanda_norms
from eaimath.model import load_model
from eaimath.week5_container import read_container


def install(model,spec,rows,device,total_steps):
    model.requires_grad_(False);modules={}
    if spec['method']=='deletion':
        native={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.endswith('.mlp.gate_proj') and '.visual.' not in n}
        norms=wanda_norms(model,native,rows[:16],device)
        for n,m in native.items():modules[n]=DeletedLinear(m,norms[n],total_steps)
    else:
        count=len(model.model.language_model.layers)
        for n,m in list(model.named_modules()):
            if eligible(n,m) and int(n.split('.layers.')[1].split('.')[0])>=count-spec['depth']:
                modules[n]=residual_linear(m,rank=8)
    if not modules:raise ValueError('No trainables selected')
    for n,m in modules.items():f.set_module(model,n,m)
    return modules


def train(name,device='cuda:0',until_step=None):
    spec=f.TRAJECTORIES[name];steps=spec['steps'];target=until_step or max(steps)
    if target not in steps:raise ValueError('Unknown export step')
    if all(f.build_receipt(f'{name}_s{s}') for s in steps if s<=target):return
    torch.set_num_threads(8);torch.manual_seed(f.TRAIN_SEED)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    parent=f.package(spec['parent']);work=f.ROOT/'learning'/name;work.mkdir(parents=True,exist_ok=True)
    cp=work/'contract.json';state=work/'resume.pt'
    context=16384 if spec['method']=='deletion' else 30720
    contract=dict(version=f.VERSION,recipe=spec,parent_sha=f.sha(parent/'model.safetensors'),data_sha=f.sha(f.DATA/'train.jsonl'),
        context=context,ce_sites=256,kl_sites=64,accum=f.ACCUM,seed=f.TRAIN_SEED,
        sharpness=[100,1000],prior_strength=3.,init_sparsity=1/2048,weight_reg=1e-5,
        note='Frozen weights, trainable gate masks OR last-block rank8 residual; no new teacher rollouts')
    if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Frozen learning contract changed')
    f.atomic_json(cp,contract)
    model_path,_=f.restorer().ready('train_'+name,parent)
    def load(path):
        m=load_model(str(path),device='cpu',multimodal=True).eval().requires_grad_(False)
        m.model.language_model.to(device);m.lm_head.to(device);m.tie_weights()
        m.model.language_model.set_attn_implementation('sdpa');m.config.use_cache=False
        return m
    model=load(model_path);rows=f.read_rows(f.DATA/'train.jsonl')
    if len(rows)<max(steps)*f.ACCUM:raise ValueError('Insufficient frozen training examples')
    # New residuals must start exactly at the restored parent. Soft deletion
    # masks deliberately do not: hard/soft validation records that distinction.
    probe=torch.tensor(rows[0]['ids'][:128],device=device)
    before=initialization_probe(model.model.language_model,model.lm_head.weight,probe) if spec['method']!='deletion' and not state.exists() else None
    modules=install(model,spec,rows,device,max(steps))
    if before is not None:
        f.atomic_json(work/'initialization.json',compare_initialization(before,initialization_probe(model.model.language_model,model.lm_head.weight,probe)))
    del before,probe
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(parameters.values(),lr=spec['lr'],weight_decay=0.,foreach=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    teacher=load(f.SOURCE) if spec['method']=='last_block' else None
    start=0;history=[];validations=[]
    if state.exists():
        saved=torch.load(state,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Training state contract changed')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];history=saved['history'];validations=saved['validation']
        torch.set_rng_state(saved['rng'])
        if device.startswith('cuda'):torch.cuda.set_rng_state(saved['cuda_rng'],device)
        del saved
    if start>target:raise ValueError('Cannot recreate earlier export from later state')
    def schedule(step):
        if spec['method']=='deletion':
            for m in modules.values():m.mask.current_step=step
    def save(step):
        f.atomic_torch(state,dict(contract=contract,step=step,history=history,validation=validations,
            parameters={n:p.detach().cpu().clone() for n,p in parameters.items()},optimizer=cpu_tree(optimizer.state_dict()),
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.startswith('cuda') else None))
    def validate(step):
        if any(v['step']==step for v in validations):return
        report=dict(step=step)
        # Same held-out prefixes, hard deployment masks versus soft training.
        for mode in (('hard','soft') if spec['method']=='deletion' else ('hard',)):
            model.eval()
            for m in modules.values():m.train(mode=='soft')
            values=[]
            with torch.no_grad():
                for row in f.read_rows(f.DATA/'validation.jsonl')[:4]:
                    ids,pos=training_view(row,context=2048,sites=128)
                    ids=torch.tensor(ids,device=device);pos=pos.to(device)
                    h=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
                    values.append(float(completion_loss(h,model.lm_head.weight,ids,pos,32)))
            report[mode+'_ce']=sum(values)/len(values)
        if spec['method']=='deletion':report['deleted_values']=sum(int((m.mask.gate<=0).sum()) for m in modules.values())
        validations.append(report);model.train()
        print(f'[R52 {name}] diagnostic only: {report}',flush=True)
    def export(step):
        candidate=f'{name}_s{step}'
        if f.build_receipt(candidate):return
        payload,assets,_=read_container(parent,workers=4);entries=payload.get('entries',payload.get('state_dict'))
        for n,m in modules.items():
            key=n+'.weight'
            entries[key]=(m.entry(entries[key]) if spec['method']=='deletion' else dict(kind='centroid_residual',base=entries[key],**m.factors()))
        report=f.publish(candidate,payload,assets,dict(contract=contract,step=step,history=history,validation=validations,
            trainable_parameters=sum(p.numel() for p in parameters.values()),modules=list(modules),
            max_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None))
        print(f'[R52 export] {candidate}: {report["status"]}, {report["charged_directory_bytes"]:,} bytes',flush=True)
    schedule(start)
    if start==0:validate(0)
    if start in steps:validate(start);save(start);export(start)
    began=time.monotonic();model.train()
    for step in range(start,target):
        schedule(step);optimizer.zero_grad(set_to_none=True)
        factor=min(1.,(step+1)/8)*(.1+.9*.5*(1+math.cos(math.pi*step/max(steps))))
        for group in optimizer.param_groups:group['lr']=spec['lr']*factor
        losses=[];ces=[];tokens=labels=0
        for micro in range(f.ACCUM):
            row=rows[step*f.ACCUM+micro];ids,pos=training_view(row,context=context)
            ids=torch.tensor(ids,device=device);pos=pos.to(device)
            ap=pos[torch.linspace(0,len(pos)-1,min(64,len(pos)),device=device).long()]
            reference=None
            if teacher is not None:
                with torch.no_grad():reference=teacher.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0,ap].detach()
            elif spec['objective']=='ce_anchor':
                model.eval()
                for m in modules.values():m.bypass=True
                try:
                    with torch.no_grad():reference=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0,ap].detach()
                finally:
                    for m in modules.values():m.bypass=False
                    model.train()
            hidden=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
            ce=completion_loss(hidden,model.lm_head.weight,ids,pos,32)
            if spec['objective']=='source_hidden':
                loss=(hidden[ap].float()-reference.float()).square().mean()/reference.float().square().mean().clamp_min(1e-8)
            elif reference is not None:
                kl=CrossHeadKL.apply(hidden,model.lm_head.weight,reference,
                    teacher.lm_head.weight if teacher is not None else model.lm_head.weight,ap,32)
                loss=kl if teacher is not None else ce+kl
            else:loss=ce
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; no skipped updates')
            (loss/f.ACCUM).backward();losses.append(float(loss.detach()));ces.append(float(ce.detach()))
            tokens+=len(ids);labels+=len(pos)
            del hidden,reference,loss,ce,ids,pos,ap
        if spec['method']=='deletion':
            for m in modules.values():m.regularize(1e-5*(1-step/max(steps)))
        norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
        optimizer.step();schedule(step+1)
        history.append(dict(step=step+1,objective=sum(losses)/len(losses),ce=sum(ces)/len(ces),
            grad_norm=float(norm),prefix_tokens=tokens,ce_sites=labels,lr=spec['lr']*factor))
        if (step+1)%8==0:
            save(step+1)
            print(f'[R52 {name}] {step+1}/{max(steps)}; loss {history[-1]["objective"]:.5f}; elapsed {(time.monotonic()-began)/3600:.2f}h',flush=True)
        if step+1 in steps:validate(step+1);save(step+1);export(step+1)
    f.atomic_json(f.EVIDENCE/('train_'+name+'.json'),dict(contract=contract,history=history,validation=validations,completed_step=target))
    if target==max(steps):
        state.unlink(missing_ok=True)
        print('[R52] completed optimizer cache removed; all compressed snapshots and histories retained',flush=True)
    model=teacher=modules=parameters=optimizer=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=f.TRAJECTORIES);p.add_argument('--device',default='cuda:0');p.add_argument('--until-step',type=int)
    a=p.parse_args();train(a.name,a.device,a.until_step)
