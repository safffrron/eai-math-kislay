#!/usr/bin/env python3
"""Freeze public TRAIN splits, restore cached students, or export charged R47 residuals."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from eaimath import frontier47 as f
from eaimath.frontier39 import script


def source_row(row, source, key):
    from eaimath.answers import extract_boxed
    problem=row.get('problem',row.get('question','')).strip()
    solution=row.get('solution',row.get('answer','')).strip()
    if not problem or re.search(r'\[asy\]|prove\b|show that|construct\b|find (?:a|an) (?:sequence|example)',problem,re.I):
        return None
    if source=='gsm':
        if solution.count('####')!=1:return None
        solution,answer=solution.split('####')
        solution=re.sub(r'<<[^>]+>>','',solution).strip()
        answer=answer.strip()
    else:
        answer=extract_boxed(solution)
    numeric=f.number(answer)
    if numeric is None:return None
    answer=str(numeric.numerator) if numeric.denominator==1 else str(numeric)
    return dict(example_id=f'r47:{source}:{key}',source=source,problem=problem,
                answer=answer,solution=solution,source_split='train')


def tokenize(row,tok):
    from eaimath.frontier35 import single_sequence_ids
    instruction=script('188_eval_week5_budget').INSTRUCTION
    prompt=single_sequence_ids(tok.apply_chat_template([dict(role='user',content=instruction+'\n\nProblem:\n'+row['problem'])],
                tokenize=True,add_generation_prompt=True,enable_thinking=True))
    completion=tok.encode(row['solution']+'\n</think>\n\\boxed{'+row['answer']+'}<|im_end|>',add_special_tokens=False)
    if len(prompt)>f.CONTEXT-f.OUTPUT or not completion or len(prompt)+len(completion)>f.CONTEXT:
        return None
    return {**row,'ids':prompt+completion,'prompt_length':len(prompt),'prompt_ids':prompt}


def data():
    receipt=f.DATA/'manifest.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['design']!=dict(waves=f.WAVES,pool=f.POOL,context=f.CONTEXT):raise ValueError('Data design changed')
        for p,h in saved['files'].items():
            if f.sha(p)!=h:raise ValueError('Frozen R47 data changed: '+p)
        return
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(f.SOURCE,local_files_only=True)
    f.DATA.mkdir(parents=True,exist_ok=True)
    forbidden=set()
    for name in ('dev','main','gsm','contest'):
        shutil.copyfile(f.PREVIOUS_DATA/(name+'.jsonl'),f.DATA/(name+'.jsonl'))
        forbidden.update(f.normalized(r['problem']) for r in f.read_rows(f.DATA/(name+'.jsonl')))
    revisions={}; accepted={'math':[],'gsm':[]}; rejected={}; seen=set(forbidden)
    configs={'math':('EleutherAI/hendrycks_math',('algebra','counting_and_probability','geometry',
        'intermediate_algebra','number_theory','prealgebra','precalculus')),
        'gsm':('openai/gsm8k',('main',))}
    # Pin once before downloading. Partial setup reuses these revisions too.
    pins=f.DATA/'source-revisions.json'
    if pins.exists():revisions=json.loads(pins.read_text())
    else:
        revisions={repo:HfApi().dataset_info(repo).sha for repo,_ in configs.values()}
        f.atomic_json(pins,revisions)
    for source,(repo,names) in configs.items():
        rejected[source]=0
        for config in names:
            rows=load_dataset(repo,config,split='train',revision=revisions[repo])
            for i,r in enumerate(rows):
                row=source_row(r,source,f'{config}:{i}')
                if row is None or f.normalized(row['problem']) in seen:
                    rejected[source]+=1;continue
                tokenized=tokenize(row,tok)
                if tokenized is None:
                    rejected[source]+=1;continue
                seen.add(f.normalized(row['problem']));accepted[source].append(tokenized)
        random.Random(f.SEED).shuffle(accepted[source])
    fresh=[];waves=[[] for _ in range(f.WAVES)]
    for source,rows in accepted.items():
        needed=128+f.WAVES*(f.POOL//2)
        if len(rows)<needed:raise ValueError(f'{source}: only {len(rows)} eligible train questions; need {needed}; no silent smaller run')
        fresh+=rows[:128]
        for w in range(f.WAVES):waves[w]+=rows[128+w*(f.POOL//2):128+(w+1)*(f.POOL//2)]
    # Fresh confirmation labels/solutions never enter rollout or training files.
    f.write_rows(f.DATA/'fresh.jsonl',[{k:r[k] for k in ('example_id','problem','answer','source')} for r in fresh])
    for w,rows in enumerate(waves,1):
        random.Random(f.SEED+w).shuffle(rows)
        f.write_rows(f.DATA/f'pool{w}.jsonl',rows)
    f.atomic_json(receipt,dict(design=dict(waves=f.WAVES,pool=f.POOL,context=f.CONTEXT),
        revisions=revisions,eligible={k:len(v) for k,v in accepted.items()},rejected=rejected,
        files={str(p):f.sha(p) for p in f.DATA.glob('*.jsonl')},
        note='Official TRAIN splits only; exact-normalized exclusion against current evaluation panels. '
             'Fresh256 withheld before sampling, not claimed pretraining-unseen. Exact numeric labels are not proof-certified.'))


def restore(name):
    from eaimath.week5_restore import reconstruct
    dest=f.ROOT/'restores'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Source packages immutable during a run. Hash once per completed restore,
    # not once per restart: cheap stat identity catches changed source files.
    source=f.package_path(name); stat=source.stat()
    identity=dict(path=str(source),size=stat.st_size,mtime_ns=stat.st_mtime_ns)
    locks=dest.parent/'.locks';locks.mkdir(exist_ok=True)
    with (locks/(name+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if dest.exists():
            if json.loads((dest/'r47-restore.json').read_text())['source']!=identity:
                raise ValueError('Restore source changed: '+name)
            return
        with tempfile.TemporaryDirectory(prefix='.restore-',dir=dest.parent) as tmp:
            ready=Path(tmp)/'ready'
            report=reconstruct(source.parent,ready,decode_workers=int(os.environ.get('R47_RESTORE_WORKERS','4')))
            f.atomic_json(ready/'r47-restore.json',dict(source=identity,sha256=f.sha(source),report=report))
            os.rename(ready,dest)


def package(name):
    import torch
    from eaimath.week5_container import read_container,write_container
    from eaimath.week5_restore import decode_entry
    arm,w=name.rsplit('_w',1);band=f.ARMS[arm]['band']
    factors_path=f.ROOT/'learning'/name/'factors.pt'
    dest=f.package_path(name).parent
    receipt=f.EVIDENCE/f'package_{name}.json'
    if dest.exists():
        report=json.loads(receipt.read_text())
        if report['factors_sha']!=f.sha(factors_path):raise ValueError('Factors changed after export')
        return
    torch.set_num_threads(8)
    payload,assets,_=read_container(f.PARENTS[band].parent)
    state=f.entries(payload)
    factors=torch.load(factors_path,map_location='cpu',weights_only=False)['factors']
    changed=0
    for module,pair in factors.items():
        key=module+'.weight';base=state[key]
        entry=dict(kind='centroid_residual',base=base,**pair)
        before,after=decode_entry(base),decode_entry(entry)
        if not torch.isfinite(after).all():raise ValueError('Nonfinite export')
        changed+=int((before!=after).sum());state[key]=entry
    if not changed:raise ValueError('No deployed weight changed')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=20 if band=='b' else 40,
                               candidate=name,reuse_from=f.PARENTS[band].parent)
        report.update(factors_sha=f.sha(factors_path),changed_bf16_weights=changed,
                      parent_sha=f.sha(f.PARENTS[band]))
        f.atomic_json(receipt,report);os.rename(ready,dest)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('data','restore','package','ready'))
    p.add_argument('name',nargs='?');p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.action=='ready':
        restore(a.name)
        cmd=a.command[1:] if a.command[:1]==['--'] else a.command
        if not cmd:raise ValueError('Missing GPU command')
        os.execvp(cmd[0],cmd)
    elif a.action=='data':data()
    else:globals()[a.action](a.name)
