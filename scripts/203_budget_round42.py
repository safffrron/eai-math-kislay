#!/usr/bin/env python3
"""Budget x_gdn itself: whole/row weight controls and activation-weighted rows."""
import argparse
import json
import os
import tempfile
import torch
from eaimath.frontier42 import *
from eaimath.week5_container import write_container,read_container,assert_exact
from eaimath.week5_budget import stream_bytes
from eaimath.week5_restore import decode_entry
from eaimath.artifact import load_artifact


def capture(device):
    from eaimath.model import load_model
    path=ROOT/'importance.pt'
    if path.exists():
        report=torch.load(path,map_location='cpu',weights_only=False)
        if report['data_sha']!=sha(DATA/'manifest.json'):raise RuntimeError('Importance source changed')
        print('Retained importance cache');return
    model=load_model(str(ROOT/'restores/x_gdn'),device=device,multimodal=True);model.eval()
    rows=read_rows(DATA/'natural_train.jsonl')[:64]+read_rows(DATA/'constraints.jsonl')[:64]
    sums={};counts={};handles=[];positions=None
    def hook(name):
        def run(module,inputs):
            x=inputs[0][0,positions].detach().float()
            # Equal contribution per problem, rather than long traces drowning
            # the independent short symbolic curriculum in token counts.
            moment=x.square().mean(0).cpu()
            sums[name]=sums.get(name,torch.zeros_like(moment))+moment
            counts[name]=counts.get(name,0)+1
        return run
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.Linear) and '.mlp.' in name and '.layers.' in name and not any(x in name for x in ('visual','mtp')):
            handles.append(module.register_forward_pre_hook(hook(name+'.weight')))
    with torch.inference_mode():
        for i,row in enumerate(rows):
            ids=torch.tensor(row['ids'][:8192],device=device)
            positions=selected_positions(len(ids),row['prompt_length'],256).to(device)
            model(input_ids=ids[None],use_cache=False,logits_to_keep=1)
            if (i+1)%32==0:print(f'[R42 importance] {i+1}/{len(rows)}',flush=True)
    for h in handles:h.remove()
    if len(sums)!=96 or set(counts.values())!={128}:raise RuntimeError('Incomplete native MLP capture')
    atomic_torch(path,dict(moments={k:v/counts[k] for k,v in sums.items()},counts=counts,data_sha=sha(DATA/'manifest.json')))
    atomic_json(EVIDENCE/'importance.json',dict(modules=len(sums),natural=64,synthetic=64,
        objective='Diagonal activation-weighted output-error proxy. Not measured mathematical damage.',sha256=sha(path)))


def options(high,low,moments):
    cache=EVIDENCE/'budget-options';cache.mkdir(parents=True,exist_ok=True)
    rows=[];whole=[]
    for name,entry in sorted(high['state_dict'].items()):
        if '.mlp.' not in name or entry.get('kind')!='gptq_codes':continue
        old=low['state_dict'][name]
        if entry['bits']!=4 or old.get('bits')!=3:raise RuntimeError(f'Expected actual x_gdn4/R13 MLP3: {name}')
        dest=cache/(name+'.json')
        if dest.exists():
            r=json.loads(dest.read_text());rows.extend(r['tiles']);whole.append(r['whole']);continue
        a=decode_entry(entry).float();b=decode_entry(old).float();diff=(a-b).square()
        moment=moments[name].float()
        if moment.numel()!=a.shape[1]:raise RuntimeError('Importance/input width mismatch')
        tiles=[];hi_arrays=gptq_arrays(entry);lo_arrays=gptq_arrays(old)
        for i,start in enumerate(range(0,len(a),TILE)):
            stop=min(start+TILE,len(a))
            # Total error (not unweighted per-block NMSE) makes differently sized
            # matrices comparable; each layer's own activation units are retained.
            tiles.append(dict(name=name,tile=i,down='.down_proj.' in name,
                weight=float(diff[start:stop].sum()),activation=float((diff[start:stop]*moment).sum()),
                saving=stream_bytes(crop_gptq(entry,start,stop,hi_arrays))-stream_bytes(crop_gptq(old,start,stop,lo_arrays))))
        w=dict(name=name,tile=-1,down='.down_proj.' in name,weight=float(diff.sum()),
            activation=float((diff*moment).sum()),saving=stream_bytes(entry)-stream_bytes(old))
        atomic_json(dest,dict(tiles=tiles,whole=w));rows.extend(tiles);whole.append(w)
        print(f'[R42 budget options] {len(whole)}/96 MLPs; {len(rows)} tiles',flush=True)
    if len(whole)!=96:raise RuntimeError('Expected96 native MLP matrices')
    return rows,whole


def build():
    torch.set_num_threads(8)
    high,assets,_=read_container(ROOT/'packages/x_gdn')
    low=script('183_prepare_week5_candidates').deploy_payload(load_artifact(R13),'r13_control')
    moments=torch.load(ROOT/'importance.pt',map_location='cpu',weights_only=False)['moments']
    contract=dict(version=1,high=sha(ROOT/'packages/x_gdn/model.safetensors'),low=sha(R13),
        importance=sha(ROOT/'importance.pt'),tile=TILE,target=B_TARGET)
    cp=EVIDENCE/'budget-contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise RuntimeError('R42 budget inputs changed')
    atomic_json(cp,contract)
    tiles,whole=options(high,low,moments)
    base_size=(ROOT/'packages/x_gdn/model.safetensors').stat().st_size
    for arm in B_ARMS:
        dest=ROOT/'packages'/arm;rp=EVIDENCE/f'package_{arm}.json'
        if dest.exists() and rp.exists():
            report=json.loads(rp.read_text())
            if sha(dest/'model.safetensors')!=report['sha256']:raise RuntimeError('Completed B package changed')
            continue
        available=whole if arm=='b_whole_weight' else tiles
        required=base_size-B_TARGET+2_000_000
        attempts=[];report=None
        # Exact encoding is authoritative. Proxy stream sums omit metadata and
        # cross-row coding effects; bounded deterministic extra cuts use no eval.
        for attempt in range(4):
            chosen=budget_select(available,required,arm);mapping={}
            for r in chosen:mapping.setdefault(r['name'],set()).add(r['tile'])
            entries=dict(high['state_dict'])
            for name,indices in mapping.items():
                entries[name]=low['state_dict'][name] if arm=='b_whole_weight' else mixed_rows(entries[name],low['state_dict'][name],indices)
            candidate={**high,'state_dict':entries}
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.budget-',dir=dest.parent) as tmp:
                report=write_container(candidate,assets,Path(tmp)/'ready',target=20,candidate=arm)
                attempts.append(dict(required=required,actual=report['physical_bytes'],selected=len(chosen)))
                if report['physical_bytes']<=B_TARGET or attempt==3:
                    # All untouched entries (including GDN) remain byte-identical.
                    for n,e in high['state_dict'].items():
                        if n not in mapping:assert_exact(e,entries[n])
                    if dest.exists():raise RuntimeError('Uncommitted B destination exists; do not overwrite')
                    report.update(selection=arm,selected=[dict(name=r['name'],tile=r['tile']) for r in chosen],
                        attempts=attempts,protected='All GDN/full attention/embeddings untouched; MLP down projection last',
                        criterion='Unseen training diagonal activation proxy' if arm.endswith('activation') else 'Weight SSE',
                        method='Row-wise calibrated4/3 mixture' if arm!='b_whole_weight' else 'Whole calibrated MLP4/3 mixture')
                    atomic_json(rp,report);os.rename(Path(tmp)/'ready',dest);break
            required+=max(2_000_000,report['physical_bytes']-B_TARGET+2_000_000)
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['capture','build']);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    capture(a.device) if a.action=='capture' else build()
