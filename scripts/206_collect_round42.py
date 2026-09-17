#!/usr/bin/env python3
"""Collect outcome transfer, individual failures and repeated-question uncertainty."""
import json
import random
from collections import Counter
import numpy as np
from eaimath.frontier42 import *


def main():
    evidence={p.name:json.loads(p.read_text()) for p in sorted(EVIDENCE.glob('*.json')) if p.name not in ('evidence.json','failure-examples.json')}
    raw={};failures={};lines=['ROUND 42 EVIDENCE','Four A causal arms/two training waves; three actual-byte B controls. No submission/checkpoint implied.']
    lines.append('AUDIT POPULATION '+json.dumps(evidence.get('data_population.json',{}).get('audit',{'source':'legacy manifest; inspect data/r42/manifest.json'})))
    for p in sorted(EVIDENCE.glob('package_*.json')):
        r=json.loads(p.read_text());lines.append(f'{r["candidate"]}: {r["status"]}; {r["physical_bytes"]:,} bytes; margin {r["margin_bytes"]:,}')
    for p in sorted(EVIDENCE.glob('train_*.json')):
        r=json.loads(p.read_text());lines.append(f'{p.stem}: '+json.dumps({k:r[k] for k in ('exposures','code_changes','parameter_weighted_change')}))
        lines.append('HISTORY '+json.dumps(r['history']))
    for p in sorted(EVIDENCE.glob('rollout_population_*.json')):lines.append(p.stem+' '+p.read_text())
    lines.append(f'{"run":42} {"n":>5} {"acc":>7} {"trunc":>7} {"tokens":>9}')
    for path in sorted(EVIDENCE.glob('*/generations.jsonl')):
        name=path.parent.name;rows=read_rows(path);raw[name]={r['example_id']:r for r in rows}
        report=summary(rows)
        receipt_path=path.parent/'summary.json'
        receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        report.update({k:receipt[k] for k in ('model','seed','dataset','policy','reused_from') if k in receipt})
        evidence[name]=report
        lines.append(f'{name:42} {report["n"]:5} {report["accuracy"]:7.3f} {report["trunc"]:7.3f} {report["mean_tokens"]:9.0f}')
        examples=[];rng=random.Random(4241)
        for kind in ('budget_exhausted','finished_wrong','unparsed'):
            group=[r for r in rows if not r['correct'] and ('budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong')==kind]
            for r in rng.sample(group,min(6,len(group))):
                examples.append({**{k:v for k,v in r.items() if k not in ('response','prompt_token_ids','generated_token_ids')},
                    'category':kind,'response_head':r['response'][:2400],'response_tail':r['response'][-4800:]})
        failures[name]=dict(taxonomy=report['wrong_taxonomy'],examples=examples,warning='Stratified excerpts, not unbiased category prevalence or complete proofs.')
    for name,rows in raw.items():
        suffix=next((s for s in ('_main','_formal','_audit_s4220','_audit_s4230') if name.endswith(s)),None)
        if suffix is None:continue
        ref=('b_parent' if name.startswith(('b_','x_gdn')) else 'a_parent')+suffix
        if name==ref or ref not in raw:continue
        if set(rows)!=set(raw[ref]):raise RuntimeError('Paired ID mismatch '+name)
        lost=[i for i in rows if raw[ref][i]['correct'] and not rows[i]['correct']]
        won=[i for i in rows if rows[i]['correct'] and not raw[ref][i]['correct']]
        evidence[name]['paired']=dict(reference=ref,lost_ids=lost,won_ids=won)
        failures[name]['paired_examples']=[dict(direction=d,example_id=i,
            problem=rows[i]['problem'],gold=rows[i]['gold'],reference_tail=raw[ref][i]['response'][-4800:],candidate_tail=rows[i]['response'][-4800:])
            for d,ids in [('lost',lost),('won',won)] for i in random.Random(4242).sample(ids,min(6,len(ids)))]
        lines.append(f'PAIRED {name} vs {ref}: lost{len(lost)} won{len(won)} net{len(won)-len(lost):+}')
    clusters={}
    for name in raw:
        if not name.endswith('_audit_s4220') or 'paired' not in evidence[name]:continue
        other=name.removesuffix('4220')+'4230'
        if other not in evidence:continue
        delta=Counter()
        for key in (name,other):
            for i in evidence[key]['paired']['lost_ids']:delta[i]-=.5
            for i in evidence[key]['paired']['won_ids']:delta[i]+=.5
        n=evidence[name]['n'];counts=Counter(delta.values());counts[0.]+=n-len(delta)
        values=np.array(sorted(counts));probs=np.array([counts[v] for v in values])/n
        samples=np.random.default_rng(4243).multinomial(n,probs,size=50000)@values/n
        r=dict(mean_delta=sum(delta.values())/n,question_bootstrap95=np.quantile(samples,[.025,.975]).tolist(),unique_questions=n)
        clusters[name]=r;lines.append('CLUSTER '+name+' '+json.dumps(r))
    evidence['paired_question_clusters']=clusters
    contrasts={}
    comparisons={'move_only':{'a_move':1,'a_fixed':-1},
        'constraint_fixed':{'a_fixed_constraint':1,'a_fixed':-1},
        'constraint_movable':{'a_move_constraint':1,'a_move':-1},
        'interaction':{'a_move_constraint':1,'a_move':-1,'a_fixed_constraint':-1,'a_fixed':1}}
    for name,weights in comparisons.items():
        if not all(n+'_audit_s4220' in raw and n+'_audit_s4230' in raw for n in weights):continue
        ids=sorted(raw['a_fixed_audit_s4220'])
        values=np.array([sum(w*sum(raw[n+'_audit_s'+str(s)][i]['correct'] for s in (4220,4230))/2 for n,w in weights.items()) for i in ids])
        counts=Counter(values);v=np.array(sorted(counts));prob=np.array([counts[x] for x in v])/len(ids)
        samples=np.random.default_rng(4244).multinomial(len(ids),prob,size=50000)@v/len(ids)
        contrasts[name]=dict(mean_delta=float(values.mean()),bootstrap95=np.quantile(samples,[.025,.975]).tolist(),
            endpoint_steps=STEPS,warning='Same final step, not dev-selected steps; physical eligibility checked separately.')
        lines.append('A FACTORIAL '+name+' '+json.dumps(contrasts[name]))
    evidence['a_factorial_contrasts']=contrasts
    evidence['reported_rows_including_reused']=sum(len(rs) for rs in raw.values())
    generated={n:rs for n,rs in raw.items() if 'reused_from' not in evidence[n]}
    evidence['total_responses']=sum(len(rs) for rs in generated.values())
    evidence['generated_tokens']=sum(r['num_generated_tokens'] for rs in generated.values() for r in rs.values())
    lines.append('GENERATION TOTALS '+json.dumps({k:evidence[k] for k in ('reported_rows_including_reused','total_responses','generated_tokens')}))
    lines.append('NOMINATION '+json.dumps(evidence.get('nomination.json',{})))
    lines.append('SIZE_REJECTED is not a valid A/B submission. Research vLLM0.19.1 is not official eval.sh verification.')
    atomic_json(EVIDENCE/'evidence.json',evidence);atomic_json(EVIDENCE/'failure-examples.json',failures)
    (EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
    print('Attach evidence.json, failure-examples.json and final-evidence.txt. Full generations retained.')


if __name__=='__main__':main()
