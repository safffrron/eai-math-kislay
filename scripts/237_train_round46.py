#!/usr/bin/env python3
"""Exact R45 early-step probe, and matched canonical-solution/verified-continuation CE."""
import argparse
import json
import math
import random
import time
import torch
import torch.nn.functional as F
from eaimath import frontier46 as f
from eaimath.frontier38 import set_module
from eaimath.model import load_model


def train(name, device='cuda:0'):
    spec = f.ARMS[name]
    band, early = spec['band'], spec['mode'] == 'early'
    work = f.ROOT/'learning'/name
    receipt = f.EVIDENCE/f'train_{name}.json'
    repair_file = f.DATA/(f'repair_{band}.jsonl' if early else f'accepted_train_{band}.jsonl')
    steps, seed = (f.EARLY_STEPS, 4501) if early else (f.STEPS, f.SEED)
    horizon = 1024 if early else steps
    contract = dict(version=1, spec=spec, steps=steps, lr_horizon=horizon, seed=seed,
        parent_sha=f.sha(f.PARENTS[band]), train_sha=f.sha(repair_file),
        anchors_sha=f.sha(f.DATA/f'anchors_{band}.jsonl'), validation_sha=f.sha(f.DATA/'validation.jsonl'),
        context=f.CONTEXT, positions=f.POSITIONS, lr=[3e-5, 3e-6] if early else [1e-5, 1e-6],
        preservation='R45 every fourth step' if early else 'one anchor + one treatment every step, half loss each')
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record['contract'] != contract:
            raise ValueError('Completed training contract changed')
        if record['status'] == 'TRAINED' and f.sha(work/record['export_file']) != record['factors_sha']:
            raise ValueError('Completed factors changed')
        return
    rows = f.read_rows(repair_file)
    if not early and len(rows) < f.MIN_TRAIN:
        f.atomic_json(receipt, dict(status='INSUFFICIENT_VERIFIED_REPAIRS', contract=contract, n=len(rows)))
        print(f'RESEARCH REJECTION {name}: {len(rows)} distinct training repairs; need {f.MIN_TRAIN}', flush=True)
        return
    anchors = f.read_rows(f.DATA/f'anchors_{band}.jsonl')
    validation = f.read_rows(f.DATA/'validation.jsonl')
    heldout = [] if early else f.read_rows(f.DATA/f'accepted_val_{band}.jsonl')
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    student = load_model(str(f.ROOT/'restores'/band), device=device, multimodal=True)
    student.requires_grad_(False)
    for n, m in student.named_modules():
        if n.split('.')[-1] in ('visual', 'vision_tower'):
            m.to('cpu')
            break
    modules = {}
    for n, m in list(student.named_modules()):
        if f.eligible(n, m):
            modules[n] = f.residual_linear(m, spec['rank'])
            set_module(student, n, modules[n])
    if not modules:
        raise ValueError('No trainable modules')
    params = {n:p for n,p in student.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=contract['lr'][0], weight_decay=0., foreach=False)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    student.train()
    work.mkdir(parents=True, exist_ok=True)
    def snapshot():
        return {n:p.detach().cpu().clone() for n,p in params.items()}
    def factors():
        return dict(factors={n:m.factors() for n,m in modules.items()})
    start, history, best, best_step = 0, [], float('inf'), None
    if (work/'resume.pt').exists():
        saved = torch.load(work/'resume.pt', map_location='cpu', weights_only=False)
        if saved['contract'] != contract:
            raise ValueError('Training resume contract changed')
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer'])
        start, history, best, best_step = saved['step'], saved['history'], saved['best'], saved['best_step']
        del saved
    def loss(row):
        ids, pos = f.target_sites(row)
        ids = torch.tensor(ids, device=device)[None]
        pos = pos.to(device)
        logits = student(input_ids=ids, use_cache=False, logits_to_keep=pos).logits[0]
        return F.cross_entropy(logits.float(), ids[0,pos+1])
    def validate(step):
        student.eval()
        with torch.no_grad():
            natural = sum(float(loss(r)) for r in validation)/len(validation)
            repair = (sum(float(loss(r['continuation'])) for r in heldout)/len(heldout)) if heldout else None
        student.train()
        history.append(dict(step=step, validation_ce=natural, heldout_repair_ce=repair))
        return natural
    if not start:
        validate(0)
    # The early probe exactly retains the R45 data order, seed and LR horizon.
    if early:
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        random.Random(seed).shuffle(anchors)
    else:
        order = f.shuffled_cycle(rows, steps, seed)
        anchor_order = f.shuffled_cycle(anchors, steps, seed+1)
    began, recent = time.time(), []
    for step in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        lo, hi = contract['lr'][1], contract['lr'][0]
        lr = lo + .5*(hi-lo)*(1+math.cos(math.pi*step/horizon))
        for group in optimizer.param_groups:
            group['lr'] = lr
        if early:
            is_anchor = step % 4 == 0
            r = anchors[(step//4)%len(anchors)] if is_anchor else rows[order[max(0,step-step//4-1)%len(order)]]['reference']
            batch = [('anchor' if is_anchor else 'treatment', r, 1.)]
        else:
            row = rows[order[step]]
            treatment = row['reference'] if spec['mode'] == 'matched_ce' else row['continuation']
            batch = [('treatment', treatment, .5), ('anchor', anchors[anchor_order[step]], .5)]
        measured = {}
        for kind, row, weight in batch:
            with torch.autograd.graph.save_on_cpu(pin_memory=str(device).startswith('cuda')):
                value = loss(row)
            if not torch.isfinite(value):
                raise RuntimeError('Nonfinite training loss')
            (weight*value).backward()
            measured[kind] = float(value.detach())
            del value
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        optimizer.step()
        recent.append(dict(**measured, gradient_norm=float(norm)))
        if (step+1)%64 == 0 or step+1 == steps:
            stats = {k:sum(r[k] for r in recent if k in r)/sum(k in r for r in recent)
                     for k in {k for r in recent for k in r}}
            recent = []
            history.append(dict(step=step+1, train=stats))
            v = validate(step+1) if (step+1)%128 == 0 or step+1 == steps else None
            if v is not None and v < best:
                best, best_step = v, step+1
                f.atomic_torch(work/'best.pt', factors())
            if early and v is not None:
                f.atomic_torch(work/f'step{step+1}.pt', factors())
            f.atomic_torch(work/'resume.pt', dict(contract=contract, step=step+1, parameters=snapshot(),
                optimizer=optimizer.state_dict(), history=history, best=best, best_step=best_step))
            print(f'[R46 {name}] {step+1}/{steps}; {stats}; val_ce={v}; best_step={best_step}; '
                  f'{(time.time()-began)/3600:.2f}h', flush=True)
            if v is not None and v > max(history[0]['validation_ce']*2, history[0]['validation_ce']+1.):
                f.atomic_json(receipt, dict(status='COLLAPSE_STOP', contract=contract, history=history))
                return
    f.atomic_torch(work/'final.pt', factors())
    export = 'final.pt' if early else 'best.pt'
    selected = steps if early else best_step
    f.atomic_json(receipt, dict(status='TRAINED', contract=contract, history=history,
        export_file=export, selected_step=selected, best_validation_step=best_step,
        factors_sha=f.sha(work/export), distinct_treatments=len(rows),
        anchors_used=min(len(anchors), steps//4 if early else steps),
        max_cuda_allocated=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        note='c_ce256 exports the fixed R45-equivalent step256, not a dev-selected step. '
             'Matched arms export best natural-validation CE; held-out repair CE is diagnostic only. '
             'No privileged context or wrong-prefix CE labels in the student.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=f.ARMS)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    train(a.name, a.device)
