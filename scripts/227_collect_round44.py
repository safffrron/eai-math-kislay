#!/usr/bin/env python3
"""R44 physical results, paired math transfer, objective drift and raw failures."""
import json
import random
from collections import defaultdict
import numpy as np
from eaimath import frontier44 as f
from eaimath.frontier41 import summary


def interval(groups):
    values=np.array([np.mean(v) for v in groups.values()],dtype=float)
    if not len(values):return None
    rng=np.random.default_rng(4444)
    means=rng.choice(values,size=(10000,len(values)),replace=True).mean(1)
    return dict(clusters=len(values),mean_delta=float(values.mean()),
                bootstrap95=np.quantile(means,[.025,.975]).tolist(),exploratory=True)


def main():
    evidence={p.name:json.loads(p.read_text()) for p in sorted(f.EVIDENCE.glob('*.json'))
              if p.name not in ('evidence.json','failure-examples.json')}
    lines=['ROUND 44 EVIDENCE','12 charged-residual treatments across A/B/C; independent full-vocab6-bit C baseline.']
    for band,path in f.PARENTS.items():
        evidence['parent_'+band]=dict(path=str(path),physical_bytes=path.stat().st_size,sha256=f.sha(path))
    for key,r in evidence.copy().items():
        if key.startswith('package_'):
            lines.append(f'{r["candidate"]}: {r["status"]}, {r["physical_bytes"]:,} bytes; changed BF16 weights {r.get("changed_bf16_weights","baseline")}')
        if key.startswith('train_'):
            lines.append(key+': '+r['status'])
            lines.append('VALIDATION '+json.dumps([h for h in r['history'] if 'validation_jsd' in h]))
    raw={};failures={}
    for path in sorted(f.EVIDENCE.glob('*/generations.jsonl')):
        name=path.parent.name;rs=f.read_rows(path)
        if len({r['example_id'] for r in rs})!=len(rs):raise ValueError('Duplicate evaluation IDs '+name)
        raw[name]={r['example_id']:r for r in rs}
        receipt=json.loads((path.parent/'summary.json').read_text());result={**receipt,**summary(rs)}
        # Separate contest-MATH composition rather than only reporting main560.
        groups=defaultdict(list)
        for r in rs:groups[r['example_id'].split(':',1)[0]].append(r)
        result['by_source']={g:summary(rows) for g,rows in groups.items()}
        evidence[name]=result
        lines.append(f'{name:42} {result["correct"]:4}/{result["n"]:<4} acc={result["accuracy"]:.4f} trunc={result["trunc"]:.3f} tokens={result["mean_tokens"]:.0f}')
        if name.endswith('_main'):lines.append('MAIN BY SOURCE '+json.dumps(result['by_source']))
        examples=[]
        for category in ('budget_exhausted','finished_wrong','unparsed'):
            pool=[r for r in rs if not r['correct'] and ('budget_exhausted' if not r['finished'] else
                  'unparsed' if r.get('predicted') is None else 'finished_wrong')==category]
            for r in random.Random(4445).sample(pool,min(6,len(pool))):
                examples.append({k:r[k] for k in ('example_id','problem','gold','predicted','finished','num_generated_tokens')}|
                                dict(category=category,response_head=r['response'][:2400],response_tail=r['response'][-6000:]))
        failures[name]=dict(taxonomy=result['wrong_taxonomy'],examples=examples)
    panels=('main','gsm_s4410','gsm_s4420','contest_s4410','contest_s4420')
    for name,rs in raw.items():
        suffix=next((s for s in panels if name.endswith('_'+s)),None)
        band=name[:1]
        if suffix is None or band not in f.PARENTS or name==band+'_'+suffix:continue
        parent=raw[band+'_'+suffix]
        if set(parent)!=set(rs):raise ValueError('Paired IDs mismatch '+name)
        wins=[i for i in rs if rs[i]['correct'] and not parent[i]['correct']]
        losses=[i for i in rs if parent[i]['correct'] and not rs[i]['correct']]
        evidence[name]['paired_parent']=dict(won=wins,lost=losses,net=len(wins)-len(losses))
        lines.append(f'PAIRED {name}: won={len(wins)}, lost={len(losses)}, net={len(wins)-len(losses):+}')
        failures[name]['paired_examples']=[dict(direction=direction,example_id=i,problem=rs[i]['problem'],gold=rs[i]['gold'],
            parent_tail=parent[i]['response'][-6000:],candidate_tail=rs[i]['response'][-6000:])
            for direction,ids in [('won',wins),('lost',losses)] for i in random.Random(4446).sample(ids,min(5,len(ids)))]
    families={r['example_id']:r.get('family',r['example_id']) for r in f.read_rows(f.DATA/'gsm.jsonl')}
    clusters={}
    for name in raw:
        if not name.endswith('_gsm_s4410') or name[:1] not in f.PARENTS:continue
        model=name.removesuffix('_gsm_s4410');band=model[:1]
        if model==band:continue
        groups=defaultdict(list)
        for seed in (4410,4420):
            current=raw.get(f'{model}_gsm_s{seed}');parent=raw.get(f'{band}_gsm_s{seed}')
            if current is None or parent is None:raise ValueError('Missing matched GSM seed')
            for i in current:groups[families[i]].append(int(current[i]['correct'])-int(parent[i]['correct']))
        clusters[model]=interval(groups);lines.append('GSM FAMILY CLUSTER '+model+' '+json.dumps(clusters[model]))
    evidence['gsm_family_intervals']=clusters
    evidence['responses']=sum(len(r) for r in raw.values())
    evidence['generated_tokens']=sum(r['num_generated_tokens'] for rows in raw.values() for r in rows.values())
    lines+=['NOMINATION '+json.dumps(evidence.get('nomination.json',{})),
        'No independent-new-dataset or official-runtime claim. GSM clusters keep repeated seeds/variants together.',
        'Prefixes past8k not trained; generation uses32000 tokens per question. Look at finished-wrong examples, not only truncation.',
        'Shared static/refreshed JSD pass1 is evaluated once. Prefix refresh and loss are controlled contrasts, not a novel-algorithm claim.',
        'Attach evidence.json, failure-examples.json and final-evidence.txt. Full generations retained on Pandu.']
    f.atomic_json(f.EVIDENCE/'evidence.json',evidence);f.atomic_json(f.EVIDENCE/'failure-examples.json',failures)
    (f.EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':main()
