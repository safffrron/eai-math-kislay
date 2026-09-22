#!/usr/bin/env python3
"""Native A code-coordinate descent; no dense latent masters or STE assignment."""
import argparse
import time
import torch
from eaimath.frontier43 import *
from eaimath.week5_container import read_container


def train(arm,until,device):
    torch.set_num_threads(8);torch.manual_seed(4307)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    work=ROOT/'learning'/arm;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=1,parent=sha(RETAINED['a_parent']),data=sha(DATA/'manifest.json'),arm=arm,
        fraction=FRACTION,backtrack=BACKTRACK,steps=SNAPSHOTS[-1],context=8192,positions=64,
        gradient_rows=4,probe_rows=4,objective='KL+.5 complete CE',seed=4307)
    # JSON encodes tuple as list; training checkpoints preserve exact Python data.
    saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False) if (work/'resume.pt').exists() else None
    if saved and saved['contract']!=contract:raise RuntimeError('R43 A training contract changed')
    payload,_,_=read_container(RETAINED['a_parent'].parent)
    entries=payload['entries'];history=saved['history'] if saved else []
    start=saved['step'] if saved else 0;changes=saved['changes'] if saved else {}
    entries.update(changes)
    output=ROOT/'artifacts'/f'{arm}_s{until}.pt'
    if start>=until or (saved and saved['stopped']):
        if output.exists() and (EVIDENCE/f'train_{arm}_s{until}.json').exists():return
        if start>until:raise RuntimeError('Cannot reconstruct an earlier endpoint from a later resume state')
        if not output.exists():atomic_torch(output,payload)
        atomic_json(EVIDENCE/f'train_{arm}_s{until}.json',dict(contract=contract,step=start,stopped=saved['stopped'],history=history,sha256=sha(output)))
        return
    student,teacher=models(ROOT/'restores/a_parent',device)
    for n,e in changes.items():copy_entry(student,n,e)
    names=sorted(n for n,e in entries.items() if e['kind']=='learned_centroids'
        and (arm!='a_codes_mlp' or '.mlp.' in n)
        and (arm!='a_codes_gdn' or '.linear_attn.' in n))
    if not names:raise RuntimeError('No eligible learned code tensors')
    # Shuffle once, then visit every eligible matrix before repeating any.
    random.Random(4307).shuffle(names)
    train_rows=read_rows(DATA/'train.jsonl');probes=read_rows(DATA/'accept.jsonl');val=read_rows(DATA/'validation.jsonl')
    baseline=saved['baseline'] if saved else values(student,teacher,val,device)
    stopped=False;began=time.time()
    for step in range(start,until):
        name=names[step%len(names)];entry=entries[name];param=student.get_parameter(name)
        batch=[train_rows[(step*4+i)%len(train_rows)] for i in range(4)]
        check=[probes[(step*4+i)%len(probes)] for i in range(4)]
        before=values(student,teacher,check,device)
        student.train();param.requires_grad_(True);param.grad=None
        losses=[]
        for row in batch:
            with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
                loss=loss_for(student,teacher,row,device)/len(batch)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite A proposal objective')
            loss.backward();losses.append(float(loss.detach()))
        if param.grad is None or not torch.isfinite(param.grad).all():raise RuntimeError('Missing/nonfinite native weight gradient')
        grad=param.grad.detach().float();param.grad=None;param.requires_grad_(False);student.eval()
        proposal=None if arm=='a_centers' else code_proposal(entry,grad)
        attempts=[];committed=False
        for scale in BACKTRACK:
            candidate,changed=center_proposal(entry,grad,scale) if arm=='a_centers' else apply_proposal(entry,proposal,scale)
            if not changed:break
            copy_entry(student,name,candidate)
            after=values(student,teacher,check,device);okay=accept(before,after)
            attempts.append(dict(scale=scale,changes=changed,after=after,accepted=okay))
            if okay:
                entries[name]=candidate;changes[name]=candidate;committed=True;break
            copy_entry(student,name,entry)
        del grad,proposal
        receipt=dict(step=step+1,name=name,gradient_ids=[r['example_id'] for r in batch],
            probe_ids=[r['example_id'] for r in check],gradient_loss=sum(losses),before=before,attempts=attempts,accepted=committed)
        if (step+1)%32==0:
            current=values(student,teacher,val,device)
            receipt['validation']=dict(initial=sum(baseline)/len(baseline),current=sum(current)/len(current))
            stopped=not all(math.isfinite(x) for x in current) or sum(current)>1.15*sum(baseline)
            print(f'[R43 {arm}] step {step+1}/{until}: validation {receipt["validation"]}; stop={stopped}',flush=True)
        history.append(receipt)
        # Bounded write volume: at most seven deterministic transactions replay
        # after an interruption; no completed pilot/final work is discarded.
        if (step+1)%8==0 or step+1==until or stopped:
            atomic_torch(work/'resume.pt',dict(contract=contract,step=step+1,changes=changes,history=history,baseline=baseline,stopped=stopped))
        if stopped:break
    atomic_torch(output,payload)
    atomic_json(EVIDENCE/f'train_{arm}_s{until}.json',dict(contract=contract,step=history[-1]['step'],stopped=stopped,
        history=history,sha256=sha(output),elapsed_hours=(time.time()-began)/3600,
        accepted=sum(r['accepted'] for r in history),attempted=len(history),
        note='Accept/probe losses are optimized calibration data, not generalization evidence. Native BF16 parameter gradients; no STE code updates.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=A_ARMS);p.add_argument('--until',type=int,choices=SNAPSHOTS,required=True)
    p.add_argument('--device',default='cuda:0');a=p.parse_args();train(a.arm,a.until,a.device)
