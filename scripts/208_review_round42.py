#!/usr/bin/env python3
"""Review supplied R42 evidence; preserve scorer results and archive selected excerpts."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path('experiments/rounds/r42_constraint_codes')


def paired_delta(row):
    p=row['paired'];d={i:-1 for i in p['lost_ids']}
    assert not set(d)&set(p['won_ids'])
    d.update({i:1 for i in p['won_ids']});return d


def interval(delta,n,seed=4243):
    nonzero={k:v for k,v in delta.items() if v}
    counts=Counter(nonzero.values());counts[0]+=n-len(nonzero)
    assert counts[0]>=0
    values=np.array(sorted(counts));probs=np.array([counts[x] for x in values])/n
    sims=np.random.default_rng(seed).multinomial(n,probs,50000)@values/n
    return dict(mean_delta=sum(nonzero.values())/n,question_bootstrap95=np.quantile(sims,[.025,.975]).tolist())


def review(e,f,text):
    runs={k:v for k,v in e.items() if isinstance(v,dict) and 'accuracy' in v}
    assert set(runs)==set(f)
    for k,r in runs.items():
        assert math.isclose(r['accuracy'],r['correct']/r['n'])
        assert sum(r['wrong_taxonomy'].values())==r['n']-r['correct']
        assert r['wrong_taxonomy']==f[k]['taxonomy']
        if 'paired' in r:
            assert sum(paired_delta(r).values())==r['correct']-runs[r['paired']['reference']]['correct']
        if r.get('reused_from'):
            original=runs[r['reused_from']]
            for key in ('n','correct','trunc','mean_tokens','wrong_taxonomy'):assert r[key]==original[key]
    unique={k:r for k,r in runs.items() if not r.get('reused_from')}
    assert sum(r['n'] for r in runs.values())==e['reported_rows_including_reused']
    assert sum(r['n'] for r in unique.values())==e['total_responses']
    assert round(sum(r['n']*r['mean_tokens'] for r in unique.values()))==e['generated_tokens']
    main={};audits={}
    for k,r in runs.items():
        if k.endswith('_main') and 'paired' in r:
            p=r['paired'];lost=len(p['lost_ids']);won=len(p['won_ids']);n=lost+won
            main[k]={**interval(paired_delta(r),r['n']), 'lost':lost,'won':won,
                'mcnemar_exact_two_sided':min(1.,2*sum(math.comb(n,j) for j in range(min(lost,won)+1))/2**n)}
        if k.endswith('_audit_s4220') and 'paired' in r:
            other=k.removesuffix('4220')+'4230';d=Counter()
            for s in (k,other):
                for i,v in paired_delta(runs[s]).items():d[i]+=v/2
            audits[k]=interval(d,r['n'])
            assert all(value==e['paired_question_clusters'][k][key] for key,value in audits[k].items())
    direct={}
    for arm in ('b_whole_weight','b_tile_weight','b_tile_activation'):
        delta=Counter()
        for seed in (4220,4230):
            for candidate,sign in ((arm,1),('x_gdn',-1)):
                for i,v in paired_delta(runs[f'{candidate}_audit_s{seed}']).items():delta[i]+=sign*v/2
        direct[arm]=interval(delta,256)
    histories={}
    for k,r in e.items():
        if k.startswith('train_') and k.endswith('s6144.json'):
            h=r['history'];histories[r['arm']]=dict(first_step=h[0],last_step=h[-1],
                first_reported_validation=h[0]['teacher_forced_validation'],
                final_validation=h[-1]['teacher_forced_validation'],
                code_changes=r['code_changes'],weighted_change=r['parameter_weighted_change'],exposures=r['exposures'])
    progress=re.findall(r'\[R42 PROGRESS\] (\d+)/121 stages \| ([\d.]+)h',text)
    assert progress[-1][0]=='121' and 'ROUND 42 COMPLETE' in text
    return dict(status='COMPLETE_REVIEWED',stages=121,elapsed_hours=float(progress[-1][1]),
        reported_runs=len(runs),executed_generation_runs=len(unique),response_rows=e['total_responses'],
        reused_rows=e['reported_rows_including_reused']-e['total_responses'],generated_tokens=e['generated_tokens'],
        movable_arm_generated_tokens=round(sum(r['n']*r['mean_tokens'] for k,r in unique.items() if 'a_move' in k)),
        main_paired=main,audit_paired_recomputed=audits,b_vs_xgdn_audit=direct,training=histories,
        limitations=['Counts/taxonomies/paired IDs internally reconciled, not independently rescored from full generations.',
            'Failure excerpts are stratified; cannot estimate prevalence or repair full scores from them.',
            'Audit is same-source numeric DeepMath256, not previous Omni; seeds share questions.',
            'No multiple-comparison adjustment; one training seed per arm; main is repeatedly exposed.',
            'Some numeric-source labels mismatch yes/no questions. Frozen verifier scores unchanged.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('failures',type=Path);p.add_argument('log',type=Path);a=p.parse_args()
    e=json.loads(a.evidence.read_text());f=json.loads(a.failures.read_text());report=review(e,f,a.log.read_text())
    report['sources']={k:dict(bytes=v.stat().st_size,sha256=hashlib.sha256(v.read_bytes()).hexdigest())
        for k,v in [('evidence',a.evidence),('failures',a.failures),('terminal',a.log)]}
    wanted={'a_parent_formal':['constraint42:8770f4bc57aa38100d5d'],
        'a_fixed_constraint_formal':['constraint42:4b4fdfcc201720e24c2d','constraint42:a75fb1d62460bbfc96fa','constraint42:e445c1932c973ca7aeed'],
        'a_fixed_constraint_main':['math500:84','math500:269'],
        'a_move_main':['math500:142'], 'a_move_constraint_main':['math500:346','math500:277'],
        'b_whole_weight_main':['math500:475','math500:168','math500:246','math500:74'],
        'b_whole_weight_audit_s4220':['deepmath:35037','deepmath:32644'],
        'b_whole_weight_audit_s4230':['deepmath:43656','deepmath:36171','deepmath:11506'],
        'bf16_formal':['constraint42:985fc892210b6a72b7af']}
    excerpts={}
    for run,ids in wanted.items():
        rows=f[run]['examples']+f[run].get('paired_examples',[])
        excerpts[run]=[r for r in rows if r['example_id'] in ids]
        assert set(ids)<={r['example_id'] for r in excerpts[run]}
    for name,data in [('reviewed-evidence.json',e),('reviewed-response-metrics.json',report),('reviewed-failure-excerpts.json',excerpts)]:
        (ROOT/name).write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('training','audit_paired_recomputed')},indent=2))


if __name__=='__main__':main()
