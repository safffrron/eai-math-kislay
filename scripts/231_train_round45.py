#!/usr/bin/env python3
"""Matched verified CE versus witness-conditioned JSD, with correct-student anchors."""
import argparse
import json
import math
import random
import time
import torch
import torch.nn.functional as F
from eaimath import frontier45 as f
from eaimath.frontier38 import set_module
from eaimath.model import load_model
from eaimath.frontier39 import script


def ce_view(row, positions=f.POSITIONS):
    ids=row['ids'][:f.CONTEXT];prompt=row['prompt_length']
    if len(ids)<=prompt+1:raise ValueError('Empty CE completion')
    # Coverage across solution plus dense final-answer/EOS supervision.
    end=len(ids)-2
    sites=torch.cat((torch.linspace(prompt-1,end,max(1,positions//2)).long(),
                     torch.arange(max(prompt-1,end-positions//2+1),end+1))).unique()
    return ids,sites


def train(name,device):
    spec=f.ARMS[name];band=spec['band'];work=f.ROOT/'learning'/name
    receipt=f.EVIDENCE/f'train_{name}.json'
    data=f.DATA/f'repair_{band}.jsonl';anchors_path=f.DATA/f'anchors_{band}.jsonl'
    contract=dict(version=1,spec=spec,steps=f.STEPS,context=f.CONTEXT,positions=f.POSITIONS,
                  seed=f.SEED,parent_sha=f.sha(f.PARENTS[band]),data_sha=f.sha(data),
                  anchors_sha=f.sha(anchors_path),manifest_sha=f.sha(f.DATA/'manifest.json'),
                  lr=[3e-5,3e-6],anchor_fraction=.25)
    if receipt.exists():
        report=json.loads(receipt.read_text())
        if report['contract']!=contract:raise ValueError('Completed training contract changed')
        if report['status']=='TRAINED' and f.sha(work/'final.pt')!=report['factors_sha']:
            raise ValueError('Completed factors changed')
        return
    rows=f.read_rows(data);anchors=f.read_rows(anchors_path)
    if len(rows)<f.MIN_REPAIRS:
        f.atomic_json(receipt,dict(status='INSUFFICIENT_DISTINCT_FAILURES',contract=contract,n=len(rows)))
        print(f'RESEARCH REJECTION {name}: {len(rows)} distinct failures, need{f.MIN_REPAIRS}',flush=True);return
    torch.set_num_threads(8);torch.manual_seed(f.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    student=load_model(str(f.ROOT/'restores'/band),device=device,multimodal=True)
    teacher=load_model(str(f.SOURCE),device=device,multimodal=True) if spec['mode']=='witness_jsd' else None
    for model in (student,teacher):
        if model is None:continue
        model.requires_grad_(False)
        for n,m in model.named_modules():
            if n.split('.')[-1] in ('visual','vision_tower'):m.to('cpu');break
    if teacher is not None:teacher.eval()
    modules={}
    for n,m in list(student.named_modules()):
        if f.eligible(n,m):
            modules[n]=f.residual_linear(m,spec['rank']);set_module(student,n,modules[n])
    if not modules:raise ValueError('No trainable modules')
    params={n:p for n,p in student.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(params.values(),lr=3e-5,weight_decay=0.,foreach=False)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    student.train();work.mkdir(parents=True,exist_ok=True)
    def snapshot():return {n:p.detach().cpu().clone() for n,p in params.items()}
    start=0;history=[]
    if (work/'resume.pt').exists():
        saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Training resume contract changed')
        with torch.no_grad():
            for n,p in params.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];history=saved['history'];del saved
    def ce(row):
        ids,pos=ce_view(row);ids=torch.tensor(ids,device=device)[None];pos=pos.to(device)
        logits=student(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        return F.cross_entropy(logits.float(),ids[0,pos+1]),ids.shape[1]
    def repair(row,step):
        ids,pos=f.repair_view(row['wrong'],step)
        teacher_ids,teacher_pos=f.aligned_teacher(ids,len(row['wrong']['prompt_token_ids']),row['teacher_prompt'],pos)
        with torch.no_grad():
            target=teacher(input_ids=torch.tensor(teacher_ids,device=device)[None],use_cache=False,
                           logits_to_keep=teacher_pos.to(device)).logits[0]
        logits=student(input_ids=torch.tensor(ids,device=device)[None],use_cache=False,
                       logits_to_keep=pos.to(device)).logits[0]
        return f.divergence(logits,target,'jsd'),len(ids)
    validation=f.read_rows(f.DATA/'validation.jsonl')
    def validate(step):
        student.eval()
        with torch.no_grad():value=sum(float(ce(r)[0]) for r in validation)/len(validation)
        student.train();history.append(dict(step=step,validation_ce=value));return value
    if not start:validate(0)
    order=list(range(len(rows)));random.Random(f.SEED).shuffle(order)
    random.Random(f.SEED).shuffle(anchors)
    began=time.time();recent=[]
    for step in range(start,f.STEPS):
        optimizer.zero_grad(set_to_none=True)
        lr=3e-6+.5*(3e-5-3e-6)*(1+math.cos(math.pi*step/f.STEPS))
        for group in optimizer.param_groups:group['lr']=lr
        anchor=step%4==0
        # Advance the repair cursor only on treatment steps: otherwise a
        # population divisible by4 permanently loses one quarter to anchors.
        repair_index=max(0,step-step//4-1)
        row=rows[order[repair_index%len(order)]]
        with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
            if anchor:value,context=ce(anchors[(step//4)%len(anchors)])
            elif spec['mode']=='verified_ce':value,context=ce(row['reference'])
            else:value,context=repair(row,step)
        if not torch.isfinite(value):raise RuntimeError('Nonfinite training loss')
        value.backward();norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        optimizer.step()
        recent.append(dict(loss=float(value.detach()),context=context,anchor=anchor,gradient_norm=float(norm)))
        if (step+1)%64==0 or step+1==f.STEPS:
            stats={k:sum(r[k] for r in recent)/len(recent) for k in recent[0]};recent=[]
            history.append(dict(step=step+1,train=stats))
            v=validate(step+1) if (step+1)%256==0 or step+1==f.STEPS else None
            f.atomic_torch(work/'resume.pt',dict(contract=contract,step=step+1,parameters=snapshot(),
                optimizer=optimizer.state_dict(),history=history))
            print(f'[R45 {name}] {step+1}/{f.STEPS}; context_mean={stats["context"]:.0f}; '
                  f'loss={stats["loss"]:.5f}; val_ce={v}; {(time.time()-began)/3600:.2f}h',flush=True)
            if v is not None and v>max(history[0]['validation_ce']*2,history[0]['validation_ce']+1.):
                f.atomic_json(receipt,dict(status='COLLAPSE_STOP',contract=contract,history=history));return
    f.atomic_torch(work/'final.pt',dict(factors={n:m.factors() for n,m in modules.items()}))
    f.atomic_json(receipt,dict(status='TRAINED',contract=contract,history=history,distinct_failures=len(rows),
        steps=f.STEPS,factors_sha=f.sha(work/'final.pt'),modules=len(modules),
        max_cuda_allocated=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        limitation='Answer-verified not proof-verified; source witness privileged only to teacher; '
                   'student keeps full <=16k prefix; later suffixes remain untrained. Not GRPO/reward RL.'))


def package(name):
    from eaimath.week5_container import read_container
    from eaimath.week5_restore import decode_entry
    report=json.loads((f.EVIDENCE/f'train_{name}.json').read_text())
    if report['status']!='TRAINED':raise ValueError('Training not eligible for export')
    if f.package_path(name).exists():
        saved=json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
        if f.sha(f.package_path(name))!=saved['sha256']:raise ValueError('Package changed')
        return
    torch.set_num_threads(8)
    band=f.ARMS[name]['band'];payload,assets,_=read_container(f.PARENTS[band].parent)
    factors=torch.load(f.ROOT/'learning'/name/'final.pt',map_location='cpu',weights_only=False)['factors']
    state=f.entries(payload);changed=0
    for module,pair in factors.items():
        key=module+'.weight';base=state[key];entry=dict(kind='centroid_residual',base=base,**pair)
        before=decode_entry(base);after=decode_entry(entry)
        if not torch.isfinite(after).all():raise ValueError('Nonfinite deployed weights')
        changed+=int((before!=after).sum());state[key]=entry
    if not changed:raise ValueError('No BF16 changes after training')
    script('230_prepare_round45').write_package(name,payload,assets,f.TARGETS[band])
    path=f.EVIDENCE/f'package_{name}.json';saved=json.loads(path.read_text())
    saved.update(changed_bf16_weights=changed,factors_sha=report['factors_sha'],parent_sha=report['contract']['parent_sha'])
    f.atomic_json(path,saved)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train','package'))
    p.add_argument('name',choices=f.ARMS);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if a.action=='train':train(a.name,a.device)
    else:package(a.name)
