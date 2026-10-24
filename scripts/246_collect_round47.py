#!/usr/bin/env python3
"""Paired outcomes, reward yields, clip/trust diagnostics and representative failures."""
import json
import math
import random
from pathlib import Path
from eaimath import frontier47 as f
from eaimath.frontier39 import script


def generations(key):
    receipt=f.EVIDENCE/key/'reuse.json'
    path=Path(json.loads(receipt.read_text())['generations']) if receipt.exists() else f.EVIDENCE/key/'generations.jsonl'
    return f.read_rows(path)


def main():
    runs={p.parent.name:json.loads(p.read_text()) for p in sorted(f.EVIDENCE.glob('*/summary.json'))}
    meta={p.stem:json.loads(p.read_text()) for pattern in ('package_*.json','train_*.json','mining_*.json') for p in sorted(f.EVIDENCE.glob(pattern))}
    rows={k:generations(k) for k in runs};paired={};examples={}
    compare=script('233_collect_round45').paired
    for arm in f.ARMS:
        new=f.candidate(arm,f.WAVES)
        for suffix,_,_ in f.PANELS:
            key=new+'_'+suffix;base=arm[0]+'_'+suffix
            if key not in rows or base not in rows:continue
            r=compare(rows[key],rows[base]);n=r['wins']+r['losses']
            r['paired_exact_p']=min(1.,2*sum(math.comb(n,i) for i in range(min(r['wins'],r['losses'])+1))/2**n) if n else 1.
            paired[key]=r
            a={r['example_id']:r for r in rows[key]};b={r['example_id']:r for r in rows[base]}
            examples[key]={kind:[dict(example_id=i,problem=a[i]['problem'],gold=a[i]['gold'],
                parent_prediction=b[i]['predicted'],new_prediction=a[i]['predicted'],
                parent_tail=b[i]['response'][-5000:],new_tail=a[i]['response'][-5000:])
                for i in sorted(r[kind+'_ids'],key=f.fingerprint)[:8]] for kind in ('win','loss')}
    for band in f.PARENTS:
        for suffix,_,_ in f.PANELS:
            new=f.candidate(band+'_rl',f.WAVES)+'_'+suffix;old=f.candidate(band+'_ce',f.WAVES)+'_'+suffix
            if new in rows and old in rows:paired[band+'_rl_vs_ce_'+suffix]=compare(rows[new],rows[old])
    failures={}
    for key,rr in rows.items():
        group={}
        for row in sorted(rr,key=lambda r:f.fingerprint(r['example_id'])):
            if row['correct']:continue
            kind='budget' if not row['finished'] else 'unparsed' if row['predicted'] is None else 'finished_wrong'
            if len(group.setdefault(kind,[]))<8:
                group[kind].append({**{k:v for k,v in row.items() if k!='response'},
                    'response_head':row['response'][:2000],'response_tail':row['response'][-5000:]})
        failures[key]=group
    # Cluster the two contest draws by question; no claim that 126 draws are
    # independent questions. GSM400 has families and is also not IID.
    clustered={}
    import numpy as np
    for arm in f.ARMS:
        name=f.candidate(arm,f.WAVES);deltas={}
        for panel in ('contest','contest_s4520'):
            new=name+'_'+panel;old=arm[0]+'_'+panel
            if new not in rows or old not in rows:break
            before={r['example_id']:r for r in rows[old]}
            for r in rows[new]:deltas.setdefault(r['example_id'],[]).append(int(r['correct'])-int(before[r['example_id']]['correct']))
        if deltas and all(len(v)==2 for v in deltas.values()):
            delta=np.array([sum(v)/2 for v in deltas.values()]);rng=np.random.default_rng(f.SEED)
            boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
            clustered[name]=dict(questions=len(delta),mean_delta=float(delta.mean()),
                bootstrap_95=list(map(float,np.quantile(boot,[.025,.975]))))
    evidence=dict(round=47,runs=runs,metadata=meta,paired=paired,contest_question_clusters=clustered,
        responses=sum(len(r) for r in rows.values()),reused_responses=sum(len(rows[k]) for k,r in runs.items() if 'reused_from' in r),
        training_data=json.loads((f.DATA/'manifest.json').read_text()) if (f.DATA/'manifest.json').exists() else None,
        caveats=['Main/dev reused across research; fresh256 not used for training or choosing steps.',
                 'Contest two seeds share63questions; GSM400 has50related families; per-panel exact p is descriptive, not multiplicity-adjusted.',
                 'Outcome reward is exact numeric agreement, not proof certification. TRAIN splits only, not claimed pretraining-clean.',
                 'Training uses unfiltered T1 softmax <=15360 new tokens; evaluation remains T1 p.95 k20 pp1.5 at32000.',
                 'RL: clipped token-mean RLOO surrogate, sampled log-ratio-square trust penalty and .1 canonical CE; NOT a faithful DAPO replication.',
                 'No TA result, new submission, guaranteed perfect score or algorithmic-novelty claim.'])
    f.atomic_json(f.EVIDENCE/'evidence.json',evidence)
    f.atomic_json(f.EVIDENCE/'failure-examples.json',dict(failures=failures,paired=examples,
        sampling='Deterministic hashed question ordering; up to8 per outcome category, not prevalence estimates. Full responses retained.'))
    lines=['ROUND 47 EVIDENCE','Three physical policy refreshes; clean numeric-reward RL vs matched-question canonical CE',
           'run                                             n     acc   trunc    mean tok']
    for key,r in runs.items():lines.append(f'{key:45} {r["n"]:4} {r["accuracy"]:7.3f} {r["trunc"]:7.3f} {r["mean_tokens"]:11.0f}')
    lines+=['','MINING / TRAINING / SIZE']
    for key,r in meta.items():
        if key.startswith('mining_'):lines.append(f'{key}: mixed {r["mixed"]}/{r["total"]}, selected {r["selected"]}; incomplete {r["incomplete"]}; success {r["success"]:.3f}; tokens {r["tokens"]:,}')
        elif key.startswith('package_'):lines.append(f'{key}: {r["status"]}; {r["physical_bytes"]:,} bytes; margin {r["margin_bytes"]:,}; changed {r["changed_bf16_weights"]:,}')
        else:
            h=r['history'];last=h[-min(16,len(h)):]
            lines.append(f'{key}: {r["groups"]} groups, {r["scored_positions"]:,} scored positions; CE {sum(x["ce"] for x in last)/len(last):.4f}; '
                         f'clip {sum(x.get("clip_fraction",0) for x in last)/len(last):.3f}; trust {sum(x.get("trust",0) for x in last)/len(last):.4f}')
    lines+=['','PAIRED FLIPS']+[f'{k}: new-only {r["wins"]}; old-only {r["losses"]}; net {r["net"]:+}' for k,r in paired.items()]
    lines+=['','CONTEST QUESTION-CLUSTER DELTAS',json.dumps(clustered,indent=2),
            'Send evidence.json, failure-examples.json and final-evidence.txt. Historical scores unchanged.']
    text='\n'.join(lines)+'\n';(f.EVIDENCE/'final-evidence.txt').write_text(text);print(text)


if __name__=='__main__':main()
