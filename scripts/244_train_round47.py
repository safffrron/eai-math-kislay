#!/usr/bin/env python3
"""One pass over fresh mixed-outcome groups: matched CE or clipped RLOO + reference anchor.

No TRL/environment migration. Frozen quantized parent, BF16-exact residuals,
sampled full-completion coverage and on-policy physical refresh between waves.
"""
import argparse
import json
import math
import random
import time
import torch
import torch.nn.functional as F
from eaimath import frontier47 as f
from eaimath.frontier38 import set_module
from eaimath.model import load_model


def train(arm,wave,device='cuda:0'):
    spec=f.ARMS[arm];name=f.candidate(arm,wave);band=spec['band']
    work=f.ROOT/'learning'/name;receipt=f.EVIDENCE/f'train_{name}.json'
    datafile=f.DATA/f'selected_{band}_w{wave}.jsonl'
    previous=f.ROOT/'learning'/f.candidate(arm,wave-1)/'state.pt' if wave>1 else None
    contract=dict(version=1,arm=arm,wave=wave,parent_sha=f.sha(f.PARENTS[band]),data_sha=f.sha(datafile),
        previous_sha=f.sha(previous) if previous else None,rank=spec['rank'],positions=f.POSITIONS,
        lr=1e-5,lr_end=1e-6,clip=.2,trust=.02,reference_ce=.1,
        context=f.CONTEXT,steps='one update per selected question; four rollouts per RL update')
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['contract']!=contract or saved['factors_sha']!=f.sha(work/'factors.pt'):raise ValueError('Completed training changed')
        return
    rows=f.read_rows(datafile)
    if len(rows)<f.MIN_GROUPS:raise ValueError('Insufficient selected training groups')
    random.Random(f.SEED+wave).shuffle(rows)
    torch.set_num_threads(8);torch.manual_seed(f.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    student=load_model(str(f.ROOT/'restores'/band),device=device,multimodal=True)
    student.requires_grad_(False)
    for n,m in student.named_modules():
        if n.split('.')[-1] in ('visual','vision_tower'):
            m.to('cpu');break
    modules={}
    for n,m in list(student.named_modules()):
        if f.eligible(n,m):
            layer=f.residual_linear(m,spec['rank'])
            effective=layer.effective
            layer.anchor_only=False
            layer.effective=lambda layer=layer,effective=effective:layer.base if layer.anchor_only else effective()
            modules[n]=layer;set_module(student,n,layer)
    if not modules:raise ValueError('No trainable residuals')
    params={n:p for n,p in student.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(params.values(),lr=contract['lr'],weight_decay=0.,foreach=False)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    student.train()
    work.mkdir(parents=True,exist_ok=True)
    start=0;history=[]
    resume=work/'resume.pt'
    saved=None
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Resume training contract changed')
        start=saved['step'];history=saved['history']
    elif previous:
        saved=torch.load(previous,map_location='cpu',weights_only=False)
    if saved:
        with torch.no_grad():
            for n,p in params.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer'])
        del saved
    def snapshot(step):
        return dict(contract=contract,step=step,history=history,
            parameters={n:p.detach().cpu().clone() for n,p in params.items()},optimizer=optimizer.state_dict())
    def logps(row,pos):
        ids=torch.tensor(row['ids'],device=device)[None];pos=pos.to(device)
        logits=student(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        return -F.cross_entropy(logits.float(),ids[0,pos+1],reduction='none')
    began=time.time()
    # Compute the fixed original parent's reference only, without a second 4B
    # model. Cache the small log-prob arrays, not hidden states or logits.
    if spec['mode']=='rl':
        refpath=work/'reference.pt'
        if refpath.exists():
            reference=torch.load(refpath,map_location='cpu',weights_only=False)
            if reference['data_sha']!=contract['data_sha']:raise ValueError('Reference cache mismatch')
        else:
            for m in modules.values():m.anchor_only=True
            student.eval();values={}
            with torch.no_grad():
                for row in rows:
                    values[row['example_id']]=[logps(s,torch.tensor(s['positions'])).detach().cpu() for s in row['samples']]
            for m in modules.values():m.anchor_only=False
            student.train();reference=dict(data_sha=contract['data_sha'],values=values)
            f.atomic_torch(refpath,reference)
    for step,row in enumerate(rows[start:],start):
        optimizer.zero_grad(set_to_none=True)
        lr=contract['lr_end']+.5*(contract['lr']-contract['lr_end'])*(1+math.cos(math.pi*step/len(rows)))
        for group in optimizer.param_groups:group['lr']=lr
        stats={};scored=0
        if spec['mode']=='rl':
            adv=f.advantages([s['reward'] for s in row['samples']]);parts=[]
            for j,(sample,a) in enumerate(zip(row['samples'],adv)):
                pos=torch.tensor(sample['positions']);old=torch.tensor(sample['old_logps'],device=device)
                ref=reference['values'][row['example_id']][j].to(device)
                with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
                    new=logps(sample,pos)
                    loss,measure=f.policy_loss(new,old,ref,a,contract['clip'],contract['trust'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite policy loss')
                (loss/f.GROUP).backward();parts.append(measure);scored+=len(pos)
                del loss,new
            stats={k:sum(r[k] for r in parts)/len(parts) for k in parts[0]}
            # This catches a fundamentally mismatched sampler/logprob policy,
            # not ordinary later-wave drift away from the original reference.
            if step==0 and stats['log_ratio_abs']>1.:
                raise RuntimeError(f'Behavior-policy logprob mismatch: {stats}; do not train off the wrong policy')
        pos=f.sites(row['reference'],f.SEED+wave*10000+step)
        with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
            ce=-logps(row['reference'],pos).mean()
        if not torch.isfinite(ce):raise RuntimeError('Nonfinite canonical CE')
        (ce*(contract['reference_ce'] if spec['mode']=='rl' else 1.)).backward()
        scored+=len(pos);stats['ce']=float(ce.detach());del ce
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1,example_id=row['example_id'],**stats,lr=lr,
            gradient_norm=float(norm),scored_positions=scored,
            rewarded=sum(s['reward'] for s in row['samples'])))
        if (step+1)%8==0 or step+1==len(rows):
            f.atomic_torch(resume,snapshot(step+1))
        if (step+1)%16==0 or step+1==len(rows):
            print(f'[R47 {name}] {step+1}/{len(rows)} groups; {stats}; {(time.time()-began)/3600:.2f}h',flush=True)
    f.atomic_torch(work/'state.pt',snapshot(len(rows)))
    f.atomic_torch(work/'factors.pt',dict(factors={n:m.factors() for n,m in modules.items()}))
    f.atomic_json(receipt,dict(status='TRAINED',contract=contract,history=history,
        groups=len(rows),scored_positions=sum(r['scored_positions'] for r in history),
        factors_sha=f.sha(work/'factors.pt'),max_cuda_allocated=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        note='Fixed final pass export, no selection by evaluation score or declining training CE. '
             'CE/RL share questions, not FLOPs: RL learns four sampled trajectories plus .1 canonical CE. '
             'Uniform completion positions, original frozen-parent trust penalty; no teacher reference in inference prompts.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=f.ARMS)
    p.add_argument('wave',type=int,choices=(1,2,3));p.add_argument('--device',default='cuda:0')
    a=p.parse_args();train(a.arm,a.wave,a.device)
