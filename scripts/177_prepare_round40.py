#!/usr/bin/env python3
"""New non-evaluation A data and independent retained B full/repair pools."""
import json
import re
from collections import Counter
from pathlib import Path
from eaimath.frontier40 import *


def assemble_b():
    keep=set(json.loads(Path(str(XGDN)+'.keep_ids.json').read_text()))
    prior=Path('experiments/rounds/r38_learned_representation/runtime')
    paths=sorted((prior/'repairs').glob('shard*/*.json'))+sorted((OLD/'repairs').glob('*.json'))
    if not paths:
        raise RuntimeError('Retained R38/R39 teacher attempts missing; no new retry campaign is scheduled')
    grouped={}; rejects=Counter(); inputs={str(p):sha(p) for p in paths}
    for p in paths:
        item=json.loads(p.read_text());grouped.setdefault(item['example_id'],[]).extend(item['attempts'])
    pools={'full':[], 'repair':[]}; combinations=Counter()
    for example_id,values in grouped.items():
        selected,counts=choose_independent(values,keep);rejects.update(counts)
        combinations['+'.join(sorted(selected)) or 'neither']+=1
        for side,r in selected.items():
            r.update(example_id=example_id,region='hard');pools[side].append(r)
    anchors=[]
    rollout=prior/'student_rollouts/generations.jsonl';inputs[str(rollout)]=sha(rollout)
    for row in read_rows(rollout):
        if row['correct'] and row['finished']:
            r=supervision(row['prompt_token_ids'],row['generated_token_ids'],keep)
            if r:
                r.update(example_id=row['example_id'],region='anchor');anchors.append(r)
    anchors.sort(key=lambda r:r['example_id'])
    anchor_train=[r for r in anchors if not heldout(r['example_id'])][:512]
    anchor_val=[r for r in anchors if heldout(r['example_id'])][:64]
    if len(anchor_train)<128 or len(anchor_val)<16:
        raise RuntimeError('Missing retained complete anchors')
    report={'inputs':inputs,'attempt_rejections':dict(rejects),'distinct_populations':dict(combinations),'arms':{}}
    for arm in B_ARMS:
        side='repair' if arm.startswith('repair') else 'full'
        htrain=sorted([r for r in pools[side] if not heldout(r['example_id'])],key=lambda r:r['example_id'])
        hval=sorted([r for r in pools[side] if heldout(r['example_id'])],key=lambda r:r['example_id'])
        train=htrain+anchor_train; val=hval+anchor_val
        enabled=len(htrain)>=8 and len(hval)>=2
        write_rows(DATA/f'b_{arm}_train.jsonl',train);write_rows(DATA/f'b_{arm}_val.jsonl',val)
        report['arms'][arm]={'enabled':enabled,'hard_train':len(htrain),'hard_val':len(hval),
            'anchor_train':len(anchor_train),'anchor_val':len(anchor_val),
            'adequately_populated':len(htrain)>=128,
            'steps':len(training_order(train,arm!='full_uniform')) if enabled else 0}
    atomic_json(EVIDENCE/'acquisition.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='inputs'},indent=2),flush=True)


def main():
    path=DATA/'manifest.json'
    if path.exists():
        d=json.loads(path.read_text())
        if not all(Path(p).is_file() and sha(p)==h for p,h in d['files'].items()):
            raise RuntimeError('R40 frozen data changed')
        if sha(EVIDENCE/'acquisition.json')!=d['acquisition']:
            raise RuntimeError('R40 acquisition report changed')
        print('R40 frozen data verified');return
    from datasets import load_dataset
    from eaimath.answers import answers_match,extract_answer
    prep=script('161_prepare_round38'); exclusion=prep.Exclusion()
    history={}
    for p in sorted(Path('data').rglob('*.jsonl')):
        if DATA in p.parents or p.stat().st_size>100_000_000: continue
        for r in read_rows(p):
            problem=r.get('problem') or r.get('question')
            if problem: exclusion.add(problem)
        history[str(p)]=sha(p)
    revision=json.loads(Path('data/r38/source-revisions.json').read_text())['zwhe99/DeepMath-103K']
    ds=load_dataset('zwhe99/DeepMath-103K',revision=revision,split='train')
    eligible=[]
    for i,r in enumerate(ds):
        if not 5.5<=float(r['difficulty'])<=8.5 or exclusion.contains(r['question']):continue
        eligible.append({'example_id':f'deepmath:{i}','problem':r['question'],'answer':str(r['final_answer']),
            'solutions':[r.get(f'r1_solution_{j}','') for j in range(1,4)],
            'metadata':{'difficulty':float(r['difficulty']),'topic':str(r.get('topic','math'))},'source':'DeepMath-103K'})
    numeric=[r for r in eligible if float(r['metadata']['difficulty'])>=6.5 and re.fullmatch(r'-?\d+(?:/\d+)?',r['answer'].strip())]
    audit=[]
    for r in prep.balanced(numeric,min(5000,len(numeric)),4001):
        if exclusion.contains(r['problem']):continue
        exclusion.add(r['problem']);audit.append({k:v for k,v in r.items() if k!='solutions'})
        if len(audit)==300:break
    chosen=[]
    for r in prep.balanced(eligible,min(16000,len(eligible)),4002):
        if exclusion.contains(r['problem']):continue
        verified=[s for s in r['solutions'] if s and answers_match(extract_answer(s),r['answer'])]
        if not verified:continue
        r={**r,'solutions':verified};chosen.append(r);exclusion.add(r['problem'])
        if len(chosen)%256==0:print(f'[R40 data] {len(chosen)}/2176 verified nonduplicate source problems',flush=True)
        if len(chosen)==2176:break
    if len(audit)!=300 or len(chosen)!=2176:
        raise RuntimeError(f'Insufficient new nonduplicate data: audit{len(audit)} training+val{len(chosen)}; do not reuse exposed questions')
    files={'a_train.jsonl':chosen[128:],'a_val.jsonl':chosen[:128],
        'a_repeat.jsonl':read_rows('data/r39/a_train.jsonl'),'audit300.jsonl':audit,
        'gate.jsonl':read_rows('data/r39/gate.jsonl'),'dev.jsonl':read_rows('data/r39/dev.jsonl'),
        'main.jsonl':read_rows('data/r39/main.jsonl')}
    for name,rows in files.items():write_rows(DATA/name,rows)
    assemble_b()
    atomic_json(path,{'revision':revision,'history':history,'audit':'New numeric DeepMath difficulty6.5–8.5, same source as new train but disjoint IDs/text; not pretraining-clean or comparable to R39 Omni',
        'files':{str(p):sha(p) for p in sorted(DATA.glob('*.jsonl'))},'acquisition':sha(EVIDENCE/'acquisition.json')})
    print('R40 data frozen:2048 new A train/128 val;300 new numeric audit; B independent pools.',flush=True)

if __name__=='__main__':main()
