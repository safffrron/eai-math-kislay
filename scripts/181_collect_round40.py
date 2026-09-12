#!/usr/bin/env python3
"""Training mechanisms, independent acquisition, paired outcomes and raw errors."""
import json
import random
from collections import Counter
from eaimath.frontier40 import *


def main():
    summary=script('174_collect_round39').summarize
    evidence={}; failures={}; raw={}
    lines=['ROUND 40 EVIDENCE','Five A mechanisms + three independent B populations/samplers.',
        'Fresh numeric DeepMath audit is NOT the R39 Omni population. Frozen scorer; compare same-run references.']
    for p in sorted(EVIDENCE.glob('*training.json')):
        report=json.loads(p.read_text());evidence[p.name]=report
        lines+=['',p.name,json.dumps(report,indent=2)]
    for name in ('acquisition.json','nomination.json',*(f'physical_b_{a}.json' for a in B_ARMS)):
        p=EVIDENCE/name
        if p.exists():
            report=json.loads(p.read_text());evidence[name]=report
            lines+=['',name,json.dumps({k:v for k,v in report.items() if k!='inputs'},indent=2)]
    problems={r['example_id']:r.get('problem') for p in DATA.glob('*.jsonl') for r in read_rows(p) if 'problem' in r}
    lines+=['',f"{'candidate':40} {'n':>5} {'acc':>7} {'trunc':>7} {'finished wrong':>15} {'mean tok':>10}"]
    for p in sorted(EVIDENCE.glob('*/generations.jsonl')):
        rows=read_rows(p);name=p.parent.name;s=summary(rows);evidence[name]=s
        raw[name]={r['example_id']:{'correct':r['correct'],'finished':r['finished'],
            'example_id':r['example_id'],'problem':problems.get(r['example_id']),
            'gold':r['gold'],'predicted':r.get('predicted'),'tokens':r['num_generated_tokens'],
            'response_head':r['response'][:1600],'response_tail':r['response'][-3200:]} for r in rows}
        categories={}
        for r in rows:
            if r['correct']:continue
            category='budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong'
            categories.setdefault(category,[]).append(r['example_id'])
        rng=random.Random(4009)
        examples=[{**raw[name][i],'category':category} for category,ids in sorted(categories.items()) for i in rng.sample(sorted(ids),min(4,len(ids)))]
        failures[name]={'taxonomy':s['wrong_taxonomy'],'examples':examples,'warning':'Stratified selected excerpts, not a prevalence estimate or a complete trajectory.'}
        lines.append(f"{name:40} {s['n']:5} {s['accuracy']:7.3f} {s['trunc']:7.3f} {s['wrong_taxonomy'].get('finished_wrong',0):15} {s['mean_tokens']:10.0f}")
    pairs=[]
    for seed in (4010,4020):
        for who in ('r39_short','r39_answer','nominee1','nominee2'):pairs.append((f'a_{who}_audit_s{seed}',f'a_reference_audit_s{seed}'))
        for who in ('prior','nominee1','nominee2'):pairs.append((f'b_{who}_audit_s{seed}',f'b_reference_audit_s{seed}'))
    pairs += [(f'b_{who}_qwen','b_reference_qwen') for who in ('prior','nominee1','nominee2')]
    pairs += [(f'a_{a}_{s}',f'a_parent_{s}') for a in A_ARMS for s in ('gate','dev')]
    pairs += [(f'b_{a}_{s}',f'b_x_gdn_{s}') for a in ('prior',*B_ARMS) for s in ('gate','dev','main')]
    lines+=['','PAIRED FLIPS AND TRANSITIONS (not pooled independent seeds)']
    for new,ref in pairs:
        if new not in raw or ref not in raw:continue
        x,y=raw[new],raw[ref]
        if set(x)!=set(y):raise RuntimeError('Incomplete paired population '+new)
        lost=[i for i in x if y[i]['correct'] and not x[i]['correct']];won=[i for i in x if x[i]['correct'] and not y[i]['correct']]
        transitions=Counter(('correct' if y[i]['correct'] else 'wrong_finished' if y[i]['finished'] else 'wrong_truncated')+' -> '+('correct' if x[i]['correct'] else 'wrong_finished' if x[i]['finished'] else 'wrong_truncated') for i in x)
        evidence[new]['paired']={'reference':ref,'lost_ids':lost,'won_ids':won,'transitions':dict(transitions)}
        failures[new]['paired_examples']=[{'direction':direction,'reference':y[i],'candidate':x[i]} for direction,ids in (('lost',lost),('won',won)) for i in random.Random(4011).sample(sorted(ids),min(3,len(ids)))]
        lines.append(f'{new}: lost{len(lost)} won{len(won)} net{len(won)-len(lost):+}; '+json.dumps(dict(transitions)))
    atomic_json(EVIDENCE/'evidence.json',evidence);atomic_json(EVIDENCE/'failure-examples.json',failures)
    lines+=['','Attach final-evidence.txt AND evidence.json AND failure-examples.json for the review.']
    (EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':main()
