#!/usr/bin/env python3
"""Exchange MLP precision using whole-model probe loss, not weight error alone."""
import argparse
import time
import torch
from eaimath.frontier43 import *
from eaimath.week5_container import read_container,write_container
from eaimath.artifact import load_artifact


def run(arm,device):
    torch.set_num_threads(8);torch.manual_seed(4317)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    base,assets,_=read_container(RETAINED['b_whole'].parent)
    high,_,_=read_container(Path('checkpoints/r42/packages/x_gdn'))
    low=script('183_prepare_week5_candidates').deploy_payload(load_artifact(R13),'r13')
    # Reuse exact encoded tensor costs, not the activation/weight ranking itself.
    costrows={}
    for p in Path('experiments/rounds/r42_constraint_codes/runtime/budget-options').glob('*.json'):
        r=json.loads(p.read_text())['whole'];costrows[r['name']]=r['saving']
    names=sorted(n for n,e in high['state_dict'].items() if '.mlp.' in n and '.down_proj.' not in n and e.get('bits')==4)
    if len(names)!=64 or not all(n in costrows for n in names):raise RuntimeError('Need retained R42 exact MLP code-stream costs')
    work=ROOT/'learning'/arm;work.mkdir(parents=True,exist_ok=True)
    ce=.5 if arm.endswith('_ce') else 0.
    contract=dict(version=1,base=sha(RETAINED['b_whole']),high=sha('checkpoints/r42/packages/x_gdn/model.safetensors'),
        low=sha(R13),data=sha(DATA/'manifest.json'),costs=costrows,arm=arm,ce=ce,steps=B_STEPS,seed=4317)
    saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False) if (work/'resume.pt').exists() else None
    if saved and saved['contract']!=contract:raise RuntimeError('B exchange contract changed')
    initial={n for n in names if base['state_dict'][n]['bits']==3}
    selected=set(saved['selected']) if saved else set(initial);history=saved['history'] if saved else []
    start=saved['step'] if saved else 0;stopped=saved['stopped'] if saved else False
    student,teacher=models(ROOT/'restores/b_whole',device)
    for n in names:
        if (n in selected)!=(n in initial):copy_entry(student,n,low['state_dict'][n] if n in selected else high['state_dict'][n])
    probe=read_rows(DATA/'accept.jsonl');val=read_rows(DATA/'validation.jsonl')
    baseline=saved['baseline'] if saved else values(student,teacher,val,device,ce)
    initial_size=json.loads(Path('experiments/rounds/r42_constraint_codes/runtime/package_b_whole_weight.json').read_text())['physical_bytes']
    initial_savings=sum(costrows[n] for n in initial);began=time.time()
    for step in range(start,B_STEPS):
        if stopped:break
        rows=[probe[(step*4+i)%len(probe)] for i in range(4)]
        before=values(student,teacher,rows,device,ce)
        pairs=[(up,down) for up in sorted(selected) for down in names if down not in selected
            if initial_size+initial_savings-(sum(costrows[n] for n in selected)-costrows[up]+costrows[down])<=B_TARGET-1_000_000]
        rng=random.Random(4317+step);rng.shuffle(pairs);attempts=[];best=None
        for up,down in pairs[:8]:
            copy_entry(student,up,high['state_dict'][up]);copy_entry(student,down,low['state_dict'][down])
            after=values(student,teacher,rows,device,ce);okay=accept(before,after)
            attempts.append(dict(up=up,down=down,after=after,accepted_probe=okay))
            if okay and (best is None or sum(after)<sum(best['after'])):best=attempts[-1]
            copy_entry(student,up,low['state_dict'][up]);copy_entry(student,down,high['state_dict'][down])
        if best:
            selected.remove(best['up']);selected.add(best['down'])
            copy_entry(student,best['up'],high['state_dict'][best['up']]);copy_entry(student,best['down'],low['state_dict'][best['down']])
        receipt=dict(step=step+1,before=before,probe_ids=[r['example_id'] for r in rows],attempts=attempts,commit=best)
        if (step+1)%8==0:
            current=values(student,teacher,val,device,ce);stopped=sum(current)>1.15*sum(baseline) or not all(math.isfinite(x) for x in current)
            receipt['validation']=dict(initial=sum(baseline)/len(baseline),current=sum(current)/len(current))
            print(f'[R43 {arm}] {step+1}/{B_STEPS}, accepted {sum(bool(r["commit"]) for r in history)+bool(best)}, stop={stopped}',flush=True)
        history.append(receipt)
        atomic_torch(work/'resume.pt',dict(contract=contract,step=step+1,selected=sorted(selected),history=history,baseline=baseline,stopped=stopped))
    # Measure final self-contained stream before declaring it eligible. If
    # entropy/metadata defeats the proxy, undo whole most-recent exchanges.
    del student,teacher
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    from tempfile import TemporaryDirectory
    size_attempts=[];commits=[r['commit'] for r in history if r['commit']]
    for rewind in range(len(commits)+1):
        entries=dict(base['state_dict'])
        for n in names:entries[n]=low['state_dict'][n] if n in selected else high['state_dict'][n]
        payload={**base,'state_dict':entries}
        with TemporaryDirectory(prefix='r43-size-') as tmp:
            measured=write_container(payload,assets,Path(tmp)/'package',target=20,candidate=arm)
        size_attempts.append(dict(rewound=rewind,physical_bytes=measured['physical_bytes'],status=measured['status']))
        if measured['physical_bytes']<=B_TARGET:break
        if rewind==len(commits):raise RuntimeError('Even unchanged retained B no longer fits its build contract')
        c=commits[-1-rewind];selected.remove(c['down']);selected.add(c['up'])
    artifact=ROOT/'artifacts'/f'{arm}.pt';atomic_torch(artifact,payload)
    atomic_json(EVIDENCE/f'train_{arm}.json',dict(contract=contract,history=history,step=len(history),stopped=stopped,
        accepted=sum(bool(r['commit']) for r in history),rewound=rewind,physical_measurements=size_attempts,
        original_low=sorted(initial),final_low=sorted(selected),sha256=sha(artifact),elapsed_hours=(time.time()-began)/3600,
        note='GDN/full-attention/embeddings/down projections unchanged. Acceptance data optimized; no benchmark selected swaps. Final package remeasures independently.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=B_ARMS);p.add_argument('--device',default='cuda:0');a=p.parse_args();run(a.arm,a.device)
