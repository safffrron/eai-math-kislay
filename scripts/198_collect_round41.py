#!/usr/bin/env python3
"""Collect physical sizes, learning exposure, paired transfer and failure excerpts."""
import json
import random
from collections import Counter
import numpy as np
from eaimath.frontier41 import *


def main():
    evidence={};raw={};failures={}
    for p in sorted(EVIDENCE.glob('*.json')):
        if p.name in ('evidence.json','failure-examples.json'):continue
        evidence[p.name]=json.loads(p.read_text())
    lines=['ROUND 41 EVIDENCE','Full-vocabulary TA-style32000 primary; legacy masked32768 diagnostic is separate.',
           'Size passing is local eligibility only; no automatic submission, proof-quality or frontier certificate.']
    for name in (*RETAINED,*A_ARMS,*B_ARMS):
        if report:=evidence.get(f'package_{name}.json'):
            lines.append(f'{name}: {report["status"]}, {report["physical_bytes"]:,} bytes, margin {report["margin_bytes"]:,}, exact={report["exact_roundtrip"]}')
    for name in A_ARMS+B_ARMS:
        if report:=evidence.get(f'{name}_training.json'):
            lines.append(f'{name}: best step {report["best_step"]}, visited {report["visited_unique"]} distinct, hard visited {report["hard_visited_unique"]}; '+json.dumps(report['history']))
    lines+=['ACQUISITION '+json.dumps(evidence.get('acquisition.json',{})),
            f'{"run":38} {"n":>5} {"acc":>7} {"trunc":>7} {"tokens":>9}']
    for path in sorted(EVIDENCE.glob('*/generations.jsonl')):
        rows=read_rows(path);name=path.parent.name;raw[name]={r['example_id']:r for r in rows}
        report=summary(rows);evidence[name]=report
        lines.append(f'{name:38} {report["n"]:5} {report["accuracy"]:7.3f} {report["trunc"]:7.3f} {report["mean_tokens"]:9.0f}')
        selected=[];rng=random.Random(4109)
        for kind in ('budget_exhausted','finished_wrong','unparsed'):
            pool=[r for r in rows if not r['correct'] and ('budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong')==kind]
            for r in rng.sample(pool,min(4,len(pool))):
                selected.append({**{k:v for k,v in r.items() if k!='response'},'category':kind,
                    'response_head':r['response'][:1600],'response_tail':r['response'][-3200:]})
        failures[name]=dict(taxonomy=report['wrong_taxonomy'],examples=selected,warning='Stratified excerpts, not full trajectories or unbiased prevalence.')
    for name,rs in raw.items():
        if name=='b_acquire':continue
        if name.startswith('legacy_'):ref='legacy_r39_parent_s'+name.rsplit('_s',1)[1]
        else:
            suffix='_audit_s'+name.rsplit('_s',1)[1] if '_audit_s' in name else '_main' if name.endswith('_main') else '_dev'
            ref=('week5_b' if name.startswith(('b_','r34','x_gdn','week5_b')) else 'r40_ce')+suffix
        if name==ref or ref not in raw:continue
        baseline=raw[ref]
        if set(rs)!=set(baseline):raise RuntimeError('Unmatched IDs '+name)
        lost=[i for i in rs if baseline[i]['correct'] and not rs[i]['correct']]
        won=[i for i in rs if rs[i]['correct'] and not baseline[i]['correct']]
        evidence[name]['paired']=dict(reference=ref,lost_ids=lost,won_ids=won)
        failures[name]['paired_examples']=[dict(direction=d,example_id=i,
            reference={k:v for k,v in baseline[i].items() if k!='response'},
            reference_tail=baseline[i]['response'][-3200:],candidate_tail=rs[i]['response'][-3200:])
            for d,ids in [('lost',lost),('won',won)] for i in random.Random(4111).sample(ids,min(3,len(ids)))]
        lines.append(f'PAIRED {name} vs {ref}: lost{len(lost)} won{len(won)} net{len(won)-len(lost):+}')
    clusters={}
    for name in sorted(raw):
        if not name.endswith('_audit_s4110') or 'paired' not in evidence[name]:continue
        other=name.removesuffix('4110')+'4120'
        if other not in evidence or 'paired' not in evidence[other]:continue
        delta=Counter()
        for key in (name,other):
            for i in evidence[key]['paired']['lost_ids']:delta[i]-=.5
            for i in evidence[key]['paired']['won_ids']:delta[i]+=.5
        n=evidence[name]['n'];counts=Counter(delta.values());counts[0.]+=n-len(delta)
        values=np.array(sorted(counts));freq=np.array([counts[v] for v in values])/n
        samples=np.random.default_rng(4140).multinomial(n,freq,size=50000)@values/n
        result=dict(mean_delta=sum(delta.values())/n,question_bootstrap_95=np.quantile(samples,[.025,.975]).tolist(),
            n_unique=n,method='two fixed seeds averaged within each question;50k clustered draws, not independent2n')
        clusters[name.removesuffix('_audit_s4110')]=result;lines.append('CLUSTER '+name+' '+json.dumps(result))
    evidence['paired_question_clusters']=clusters
    atomic_json(EVIDENCE/'evidence.json',evidence);atomic_json(EVIDENCE/'failure-examples.json',failures)
    (EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
    print('Attach evidence.json, failure-examples.json and final-evidence.txt; original generations remain on Pandu.')


if __name__=='__main__':main()
