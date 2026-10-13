#!/usr/bin/env python3
"""Budgeted residual learning; two matched passes, optional deployed refresh."""
import argparse
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import torch
from eaimath import frontier44 as f
from eaimath.frontier38 import set_module
from eaimath.model import load_model
from eaimath.week5_container import read_container, write_container
from eaimath.week5_restore import decode_entry


def previous_name(arm):
    if arm.endswith('refresh_jsd'):
        return arm.replace('refresh_jsd','static_jsd')+'_p1'
    return arm+'_p1'


def input_file(arm, phase):
    spec = f.ARMS[arm]
    if spec['mode'].startswith('offline'):
        return f.DATA/'offline.jsonl'
    if phase == 1 or spec['mode'].startswith('static'):
        return f.DATA/f'rollout_{spec["band"]}.jsonl'
    return f.DATA/f'rollout_{previous_name(arm)}.jsonl'


def train(arm, phase, device):
    spec = f.ARMS[arm]; name = f.arm_name(arm, phase)
    work = f.ROOT/'learning'/name
    report_path = f.EVIDENCE/f'train_{name}.json'
    parent = f.PARENTS[spec['band']]
    data = input_file(arm, phase)
    contract = dict(version=1, arm=arm, phase=phase, spec=spec, data_sha=f.sha(data),
                    parent_sha=f.sha(parent), manifest_sha=f.sha(f.DATA/'manifest.json'),
                    steps=f.STEPS, context=f.CONTEXT, positions=f.POSITIONS, seed=f.SEED,
                    lr=[5e-5,5e-6], anchor_fraction=.25)
    if phase == 2:
        contract['previous_factors_sha'] = f.sha(f.ROOT/'learning'/previous_name(arm)/'final.pt')
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report['contract'] != contract or (report['status']=='TRAINED' and f.sha(work/'final.pt') != report['factors_sha']):
            raise ValueError('Completed R44 training identity changed')
        print('R44 completed training retained: '+name); return
    torch.set_num_threads(8); torch.manual_seed(f.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    student = load_model(str(f.ROOT/'restores'/spec['band']), device=device, multimodal=True)
    teacher = load_model(str(f.SOURCE), device=device, multimodal=True)
    modules = {}
    for model in (student,teacher):
        model.requires_grad_(False)
        for n,m in model.named_modules():
            if n.split('.')[-1] in ('visual','vision_tower'):
                m.to('cpu'); break
    for n,m in list(student.named_modules()):
        if f.eligible(n,m):
            modules[n] = f.residual_linear(m, spec['rank'])
            set_module(student,n,modules[n])
    if not modules:
        raise ValueError('No residual targets')
    trainable = {n:p for n,p in student.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=5e-5, weight_decay=0., foreach=False)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    student.train(); teacher.eval()
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    work.mkdir(parents=True, exist_ok=True)
    def snapshot(): return {n:p.detach().cpu().clone() for n,p in trainable.items()}
    def install(values):
        if set(values)!=set(trainable): raise ValueError('Trainable representation changed')
        with torch.no_grad():
            for n,p in trainable.items(): p.copy_(values[n])
    start=0; history=[]
    if (work/'resume.pt').exists():
        saved = torch.load(work/'resume.pt',map_location='cpu',weights_only=False)
        if saved['contract'] != contract: raise ValueError('Resume contract changed')
        install(saved['parameters']); optimizer.load_state_dict(saved['optimizer'])
        start=saved['step'];history=saved['history']; del saved
    elif phase==2:
        saved=torch.load(f.ROOT/'learning'/previous_name(arm)/'final.pt',map_location='cpu',weights_only=False)
        install(saved['parameters'])
        # Same optimizer-state continuation for all modes; only prefixes/loss differ.
        optimizer.load_state_dict(saved['optimizer']); del saved
    train=f.read_rows(data); anchors=f.read_rows(f.DATA/'offline.jsonl')
    val=f.read_rows(f.DATA/'validation.jsonl')
    if len(train)!=f.STEPS: raise ValueError('Training population not512 distinct problems')
    if len({r['example_id'] for r in train})!=len(train): raise ValueError('Duplicated training IDs')
    # Match question order across off/static/refreshed distributions.
    train.sort(key=lambda r:r['example_id']); anchors.sort(key=lambda r:r['example_id'])
    if [r['example_id'] for r in train] != [r['example_id'] for r in anchors]:
        raise ValueError('Unmatched off/on-policy questions')
    order=list(range(len(train)));random.Random(f.SEED+phase).shuffle(order)
    def loss(row, step, mode):
        ids,pos=f.prefix_view(row,step,context=f.CONTEXT,positions=f.POSITIONS)
        ids=torch.tensor(ids,device=device)[None];pos=pos.to(device)
        with torch.no_grad():
            target=teacher(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        actual=student(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0]
        return f.divergence(actual,target,mode), len(pos), ids.shape[1]
    def validate(step):
        student.eval()
        with torch.no_grad():
            value=sum(float(loss(row,1,'jsd')[0]) for row in val)/len(val)
        student.train()
        history.append(dict(step=step,validation_jsd=value))
        print(f'[R44 {name}] validation step{step}: {value:.6f}',flush=True)
        return value
    if not start: validate(0)
    baseline=history[0]['validation_jsd']; visited=set(); recent=[]; began=time.time()
    for step in range(start,f.STEPS):
        index=order[step]
        # Every fourth step is a common reference-prefix JSD anchor. This gives
        # the same anchor protection and number of steps to all four treatments.
        is_anchor=step%4==0
        row=anchors[index] if is_anchor else train[index]
        mode='jsd' if is_anchor else spec['mode']
        lr=5e-6+.5*(5e-5-5e-6)*(1+math.cos(math.pi*((phase-1)*f.STEPS+step)/(2*f.STEPS)))
        for group in optimizer.param_groups: group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
            value,npos,context=loss(row,step,mode)
        if not torch.isfinite(value): raise RuntimeError('Nonfinite training loss; no silent fallback')
        value.backward();norm=torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True)
        optimizer.step();visited.add(row['example_id'])
        recent.append(dict(loss=float(value.detach()),positions=npos,context=context,anchor=is_anchor,
                           gradient_norm=float(norm)))
        if (step+1)%128==0 or step+1==f.STEPS:
            stats={k:sum(r[k] for r in recent)/len(recent) for k in recent[0]}
            history.append(dict(step=step+1,train=stats));recent=[]
            v=validate(step+1)
            f.atomic_torch(work/'resume.pt',dict(contract=contract,step=step+1,parameters=snapshot(),
                optimizer=optimizer.state_dict(),history=history))
            print(f'[R44 {name}] {step+1}/{f.STEPS}, {(time.time()-began)/3600:.2f}h',flush=True)
            if v > max(baseline*2,baseline+.05):
                # Loud terminal research outcome, not a worker exception/restart loop.
                f.atomic_json(report_path,dict(status='COLLAPSE_STOP',contract=contract,step=step+1,history=history))
                print(f'RESEARCH REJECTION {name}: validation drift; no package or promotion',flush=True);return
    factors={n:m.factors() for n,m in modules.items()}
    f.atomic_torch(work/'final.pt',dict(parameters=snapshot(),optimizer=optimizer.state_dict(),factors=factors))
    f.atomic_json(report_path,dict(status='TRAINED',contract=contract,steps=f.STEPS,history=history,
        unique_questions=len({train[i]['example_id'] for i in order}),visited_this_invocation=len(visited),
        factor_bytes=sum(t.numel()*t.element_size() for pair in factors.values() for t in pair.values()),
        factors_sha=f.sha(work/'final.pt'),modules=len(modules),
        max_cuda_allocated=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        interpretation='No outcome CE or reward. Full-vocabulary divergence; late>8k states not trained. Physical package/free generation still required.'))


def package(arm,phase):
    name=f.arm_name(arm,phase);spec=f.ARMS[arm];dest=f.ROOT/'packages'/name
    report_path=f.EVIDENCE/f'package_{name}.json'
    train=json.loads((f.EVIDENCE/f'train_{name}.json').read_text())
    if train['status']!='TRAINED': raise ValueError('Training rejected; do not package')
    if dest.exists():
        report=json.loads(report_path.read_text())
        if f.sha(dest/'model.safetensors')!=report['sha256']: raise ValueError('Package changed')
        return
    torch.set_num_threads(8)
    payload,assets,_=read_container(f.PARENTS[spec['band']].parent)
    model_entries=f.entries(payload)
    state=torch.load(f.ROOT/'learning'/name/'final.pt',map_location='cpu',weights_only=False)
    changed=total=0
    for module,factors in state['factors'].items():
        key=module+'.weight'
        if key not in model_entries: raise ValueError('Residual target missing from compressed model: '+key)
        base=model_entries[key]
        entry=dict(kind='centroid_residual',base=base,**factors)
        original=decode_entry(base);updated=decode_entry(entry)
        if not torch.isfinite(updated).all(): raise ValueError('Nonfinite decoded residual')
        changed+=int((original!=updated).sum());total+=original.numel()
        model_entries[key]=entry
    del state
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=f.TARGETS[spec['band']],candidate=name)
        report.update(changed_bf16_weights=changed,total_residual_weights=total,
                      parent_sha256=f.sha(f.PARENTS[spec['band']]),factors_sha256=train['factors_sha'])
        f.atomic_json(report_path,report);os.rename(ready,dest)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','package'));p.add_argument('arm',choices=f.ARMS)
    p.add_argument('phase',type=int,choices=(1,2));p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.action=='train': train(args.arm,args.phase,args.device)
    else: package(args.arm,args.phase)
