#!/usr/bin/env python3
"""R43 paired generation, GSM family clusters and accepted-update diagnostics."""
import json
from collections import Counter
import numpy as np
from eaimath.frontier43 import *


def cluster_interval(groups):
    values=np.array([np.mean(v) for v in groups.values()],dtype=float)
    if not len(values):return None
    rng=np.random.default_rng(4343)
    # Resample independent original problem families, keeping seeds/instances
    # and both difficulty variants together, rather than counting as IID rows.
    means=np.concatenate([values[rng.integers(0,len(values),(1000,len(values)))].mean(1) for _ in range(20)])
    return dict(families=len(values),family_mean_delta=float(values.mean()),bootstrap95=np.quantile(means,[.025,.975]).tolist())


def main():
    evidence={p.name:json.loads(p.read_text()) for p in sorted(EVIDENCE.glob('*.json')) if p.name not in ('evidence.json','failure-examples.json')}
    lines=['ROUND 43 EVIDENCE','Accepted native code edits / globally measured precision exchanges. No submission implied.']
    raw={};failures={}
    for p in sorted(EVIDENCE.glob('package_*.json')):
        r=json.loads(p.read_text());lines.append(f'{r["candidate"]}: {r["status"]}, {r["physical_bytes"]:,} bytes; margin {r["margin_bytes"]:,}')
    for p in sorted(EVIDENCE.glob('train_*.json')):
        r=json.loads(p.read_text());h=r['history']
        accepted=sum(bool(x.get('accepted',x.get('commit'))) for x in h)
        changes=sum(a['changes'] for x in h for a in x.get('attempts',[]) if a.get('accepted'))
        if 'final_low' in r:
            net=len(set(r['original_low']) ^ set(r['final_low']))
            lines.append(f'{p.stem}: {accepted}/{len(h)} precision exchanges accepted; {net} net changed matrix precisions; stopped={r["stopped"]}')
        else:
            lines.append(f'{p.stem}: {accepted}/{len(h)} transactions accepted; {changes:,} cumulative committed symbol/center changes; stopped={r["stopped"]}')
        lines.append('VALIDATION '+json.dumps([dict(step=x['step'],**x['validation']) for x in h if 'validation' in x]))
        if 'physical_measurements' in r:lines.append('EXCHANGE PHYSICAL '+json.dumps(r['physical_measurements']))
    for path in sorted(EVIDENCE.glob('*/generations.jsonl')):
        name=path.parent.name;rs=read_rows(path);raw[name]={r['example_id']:r for r in rs};result=summary(rs)
        receipt=json.loads((path.parent/'summary.json').read_text());result.update({k:v for k,v in receipt.items() if k not in result})
        evidence[name]=result;lines.append(f'{name:44} {result["correct"]:4}/{result["n"]:<4} {result["accuracy"]:.4f} trunc={result["trunc"]:.3f} tokens={result["mean_tokens"]:.0f}')
        examples=[]
        for category in ('budget_exhausted','finished_wrong','unparsed'):
            pool=[r for r in rs if not r['correct'] and ('budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong')==category]
            for r in random.Random(4344).sample(pool,min(6,len(pool))):
                examples.append({k:v for k,v in r.items() if k!='response'}|dict(category=category,response_head=r['response'][:2400],response_tail=r['response'][-6000:]))
        failures[name]=dict(taxonomy=result['wrong_taxonomy'],examples=examples)
    suffixes=('_main','_formal','_gsm_s4320','_gsm_s4330','_audit_diagnostic')
    for name,rs in raw.items():
        suffix=next((s for s in suffixes if name.endswith(s)),None)
        if suffix is None:continue
        refs=['b_parent','b_whole'] if name.startswith('b_') else ['a_parent']
        evidence[name]['paired']={};failures[name]['paired_examples']=[]
        for ref in refs:
            key=ref+suffix
            if key==name or key not in raw:continue
            if set(rs)!=set(raw[key]):raise RuntimeError('Incomplete paired population '+name)
            lost=[i for i in rs if raw[key][i]['correct'] and not rs[i]['correct']]
            won=[i for i in rs if rs[i]['correct'] and not raw[key][i]['correct']]
            evidence[name]['paired'][ref]=dict(lost_ids=lost,won_ids=won,net=len(won)-len(lost))
            lines.append(f'PAIRED {name} vs {ref}: lost={len(lost)}, won={len(won)}, net={len(won)-len(lost):+}')
            for direction,ids in (('lost',lost),('won',won)):
                for i in random.Random(4345).sample(ids,min(4,len(ids))):
                    failures[name]['paired_examples'].append(dict(reference=ref,direction=direction,example_id=i,problem=rs[i]['problem'],gold=rs[i]['gold'],reference_tail=raw[key][i]['response'][-6000:],candidate_tail=rs[i]['response'][-6000:]))
    gsm={r['example_id']:r for r in read_rows(DATA/'gsm.jsonl')};clusters={}
    for name in sorted(raw):
        if not name.endswith('_gsm_s4320'):continue
        base=name.removesuffix('_gsm_s4320')
        for ref in (['b_parent','b_whole'] if base.startswith('b_') else ['a_parent']):
            if base==ref:continue
            if not all(n+f'_gsm_s{s}' in raw for n in (base,ref) for s in (4320,4330)):continue
            for variant in ('main','p2','combined'):
                groups={}
                for i,r in gsm.items():
                    if variant!='combined' and r['variant']!=variant:continue
                    for seed in (4320,4330):
                        groups.setdefault(r['family'],[]).append(int(raw[base+f'_gsm_s{seed}'][i]['correct'])-int(raw[ref+f'_gsm_s{seed}'][i]['correct']))
                key=f'{base}_vs_{ref}_{variant}';clusters[key]=cluster_interval(groups)
                lines.append('FAMILY CLUSTER '+key+' '+json.dumps(clusters[key]))
    evidence['gsm_family_clusters']=clusters
    evidence['total_responses']=sum(len(rs) for k,rs in raw.items() if not evidence[k].get('reused_from'))
    evidence['total_generated_tokens']=sum(r['num_generated_tokens'] for k,rs in raw.items() if not evidence[k].get('reused_from') for r in rs.values())
    lines+=['PILOT '+json.dumps(evidence.get('pilot_decision.json',{})), 'NOMINATION '+json.dumps(evidence.get('nomination.json',{})),
        'External GSM is project-fresh, not pretraining-clean or a published-protocol replication. Audit subset is POST-HOC DIAGNOSTIC only.',
        'Loss acceptance is optimized calibration, not math correctness. Physical fit is not official vLLM0.22 eval.sh certification.',
        'Attach evidence.json, failure-examples.json, final-evidence.txt. Full response text remains on Pandu.']
    atomic_json(EVIDENCE/'evidence.json',evidence);atomic_json(EVIDENCE/'failure-examples.json',failures)
    (EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':main()
