#!/usr/bin/env python3
"""Freeze new source data; screen B with actual current-policy student outcomes."""
import argparse
from collections import Counter
import json
import re
from eaimath.frontier41 import *


def assemble_b():
    rows=read_rows(DATA/'b_pool_encoded.jsonl')
    outcomes={r['example_id']:r for r in read_rows(EVIDENCE/'b_acquire/generations.jsonl')}
    if set(outcomes)!={r['example_id'] for r in rows}:raise RuntimeError('Incomplete B acquisition; no partial training')
    partitions={'train':[], 'val':[]}
    for row in rows:
        held=int(__import__('hashlib').sha256(('r41:'+row['example_id']).encode()).hexdigest(),16)%8==0
        partitions['val' if held else 'train'].append({**row,'region':'anchor' if outcomes[row['example_id']]['correct'] else 'hard'})
    counts={part:dict(Counter(r['region'] for r in rs)) for part,rs in partitions.items()}
    adequate=(counts['train'].get('hard',0)>=128 and counts['val'].get('hard',0)>=32 and
              counts['train'].get('anchor',0)>=128 and counts['val'].get('anchor',0)>=16)
    for part,rs in partitions.items():write_rows(DATA/f'b_{part}.jsonl',rs)
    report=dict(status='READY' if adequate else 'UNDERPOWERED_NOT_TRAINED',counts=counts,
                method='New2048 source problems, verified complete source solutions<=16k, student32k full-vocab outcomes. No old27-ID pool.',
                outcomes_sha=sha(EVIDENCE/'b_acquire/generations.jsonl'))
    atomic_json(EVIDENCE/'acquisition.json',report);print(json.dumps(report,indent=2))


def prepare():
    manifest=DATA/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if not all(Path(p).is_file() and sha(p)==h for p,h in saved['files'].items()):raise RuntimeError('R41 frozen data changed')
        print('R41 frozen data verified');return
    from datasets import load_dataset
    from eaimath.model import load_tokenizer
    from eaimath.answers import extract_answer,answers_match
    prep=script('161_prepare_round38');ex=prep.Exclusion();history={};reject=Counter()
    for p in sorted(Path('data').rglob('*.jsonl')):
        if DATA in p.parents or p.stat().st_size>100_000_000:continue
        for r in read_rows(p):
            problem=r.get('problem') or r.get('question')
            if problem:ex.add(problem)
        history[str(p)]=sha(p)
    revisions=json.loads(Path('data/r38/source-revisions.json').read_text())
    # Reserve different-source audit BEFORE any new DeepMath training selection.
    omni=load_dataset('martheballon/Omni-MATH-2',revision=revisions['martheballon/Omni-MATH-2'],split='train')
    eligible=[]
    for r in omni:
        answer=str(r['answer']).strip();problem=r['problem']
        if r.get('tags') or re.search(r'aime|hmmt|math.?500',str(r.get('source','')),re.I):continue
        if not re.fullmatch(r'-?\d+(?:/\d+)?',answer):continue
        flags=quality_flags(problem,answer)
        if flags:reject.update(flags);continue
        if ex.contains(problem):continue
        eligible.append(dict(example_id=f"omni2:{r['id']}",problem=problem,answer=answer,
            source='Omni-MATH-2',metadata=dict(topic=str(r['domain']),difficulty=float(r['difficulty']))))
    audit=[]
    for r in prep.balanced(eligible,len(eligible),4101):
        if ex.contains(r['problem']):continue
        ex.add(r['problem']);audit.append(r)
        if len(audit)==200:break
    if len(audit)!=200:raise RuntimeError(f'Only {len(audit)} fresh Omni questions; do not reuse exposed IDs')
    tokenizer=load_tokenizer(str(SOURCE))
    ds=load_dataset('zwhe99/DeepMath-103K',revision=revisions['zwhe99/DeepMath-103K'],split='train')
    eligible=[]
    for i,r in enumerate(ds):
        if not 5.5<=float(r['difficulty'])<=9.5 or quality_flags(r['question'],str(r['final_answer'])):continue
        eligible.append(dict(example_id=f'deepmath:{i}',problem=r['question'],answer=str(r['final_answer']),
            solutions=[r.get(f'r1_solution_{j}','') for j in (1,2,3)],source='DeepMath-103K',
            metadata=dict(topic=str(r.get('topic','math')),difficulty=float(r['difficulty']))))
    a=[];b=[];dev=[]
    for r in prep.balanced(eligible,len(eligible),4102):
        if ex.contains(r['problem']):continue
        sols=[s for s in r['solutions'] if s and answers_match(extract_answer(s),r['answer'])]
        if not sols:reject['no_verified_solution']+=1;continue
        r={**r,'solutions':sols};enc=encoded(tokenizer,r)
        if enc['prompt_length']>=1400 or len(enc['ids'])>16384:reject['prompt_or_complete_length']+=1;continue
        if len(dev)<100:
            dev.append({k:v for k,v in r.items() if k!='solutions'})
        elif len(b)<2048 and r['metadata']['difficulty']>=7.5:
            b.append((r,enc))
        elif len(a)<2176:
            a.append(enc)
        else:continue
        ex.add(r['problem'])
        if (len(a)+len(b))%256==0:print(f'[R41 data] A {len(a)}/2176 B {len(b)}/2048',flush=True)
        if len(a)==2176 and len(b)==2048:break
    if len(a)!=2176 or len(b)!=2048 or len(dev)!=100:raise RuntimeError('Insufficient verified distinct data; no silent substitution')
    files={'a_train.jsonl':a[128:],'a_val.jsonl':a[:128], 'dev100.jsonl':dev,'audit200.jsonl':audit,
           'b_pool.jsonl':[{k:v for k,v in r.items() if k!='solutions'} for r,e in b],
           'b_pool_encoded.jsonl':[e for r,e in b],
           'legacy300.jsonl':read_rows('data/r40/audit300.jsonl'),
           'main.jsonl':read_rows('data/r40/main.jsonl')}
    for name,rs in files.items():write_rows(DATA/name,rs)
    atomic_json(manifest,dict(revisions=revisions,historical_exclusions=history,quality_rejections=dict(reject),
        counts={k:len(v) for k,v in files.items()},files={str(DATA/k):sha(DATA/k) for k in files},
        warning='Heuristic hygiene only; not semantic/pretraining-clean or proof-verified. Audit never enters training.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['data','assemble']);a=p.parse_args()
    assemble_b() if a.action=='assemble' else prepare()
