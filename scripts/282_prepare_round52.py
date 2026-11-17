#!/usr/bin/env python3
"""CPU preparation once; no CUDA-stack upgrades, no old-run mutation."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from eaimath import frontier52 as f


def setup():
    core=('torch','transformers','vllm','gptqmodel','protobuf','numpy')
    before={n:md.version(n) for n in core}
    try:version=md.version('constriction')
    except md.PackageNotFoundError:version=None
    if version is None:
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','constriction==0.4.2'],check=True)
    elif version!='0.4.2':raise ValueError('R52 requires constriction==0.4.2; refuses silent replacement of another version')
    from eaimath.vendor52 import PINS,source,numerical
    for name in PINS:source(name,install=True)
    from eaimath.additive51 import upstream
    upstream(install=True)
    numerical('babai')  # Catch missing transitive imports before a full build.
    subprocess.run([sys.executable,'scripts/288_smoke_round52.py'],check=True)
    if before!={n:md.version(n) for n in core}:raise ValueError('Verified core stack changed')
    f.atomic_json(Path('.work/r52/setup-pass.json'),f.code_identity())
    print('R52 setup PASS. Pinned numerical cores + native CPU integration. CUDA smoke runs on the selected GPU; no full4B capacity claim.',flush=True)


def stat(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)


def verify_data():
    saved=json.loads((f.DATA/'manifest.json').read_text())
    for path,s in saved['stats'].items():
        if stat(path)!=s:raise ValueError('Frozen input changed: '+path)
    parents=json.loads((f.DATA/'parents.json').read_text())
    for row in parents.values():
        if stat(Path(row['path'])/'model.safetensors')!=row['stat']:raise ValueError('Frozen parent changed: '+row['path'])
    return saved


def prepare():
    if (f.DATA/'manifest.json').exists():verify_data();print('[R52 CPU] frozen preparation reused via small receipts');return
    from eaimath.week5_container import CEILINGS
    parents={};missing=[]
    for name,path in f.DEFAULT_CONTROLS.items():
        model=path/'model.safetensors'
        if not model.exists():
            if name in ('a_parent','b_parent','b_sparse32'):raise FileNotFoundError(str(model))
            missing.append(dict(name=name,path=str(path),status='NOT_AVAILABLE'));continue
        size=sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and '.cache' not in p.parts)
        if size>CEILINGS[10 if name[0]=='a' else 20]:raise ValueError('Oversized retained control: '+name)
        parents[name]=dict(path=str(path),sha256=f.sha(model),charged_bytes=size,stat=stat(model))
    f.atomic_json(f.DATA/'parents.json',parents)
    for panel in (*f.old.PANELS,'train','validation'):
        src=f.old.DATA/(panel+'.jsonl');dest=f.DATA/src.name
        if dest.exists() and f.sha(dest)!=f.sha(src):raise ValueError('Partial R52 data disagrees with R51')
        if not dest.exists():shutil.copy2(src,dest)
    # Do not buy new teacher rollouts or call exposed HMMT questions unseen.
    # Reserve a separate hard audit, using the same pinned Omni revision and
    # cached exact/shingle exclusion mechanism as R51.
    if not (f.DATA/'fresh.jsonl').exists():
        from datasets import load_dataset
        prep=f.script('271_prepare_round51');history,inputs=prep.historical_questions()
        exclusion=f.script('161_prepare_round38').Exclusion()
        for q in sorted(history):exclusion.add(q)
        for panel in (*f.old.PANELS,'train','validation'):
            for row in f.read_rows(f.DATA/(panel+'.jsonl')):exclusion.add(row['problem'])
        revisions=json.loads((f.old.DATA/'source-revisions.json').read_text());repo='martheballon/Omni-MATH-2'
        pool=[]
        for row in load_dataset(repo,split='train',revision=revisions[repo]):
            if row.get('tags') or re.search(r'aime|hmmt|math.?500',str(row.get('source','')),re.I):continue
            if float(row['difficulty'])<5 or exclusion.contains(row['problem']):continue
            if re.search(r'\[asy\]|diagram|figure|\bprove\b',row['problem'],re.I):continue
            pool.append(dict(example_id='omni2:'+str(row['id']),problem=row['problem'],answer=str(row['answer']),
                source=repo,difficulty=float(row['difficulty']),topic=str(row['domain']),exposed_in_history=False))
        random.Random(f.TRAIN_SEED).shuffle(pool);fresh=[]
        for row in pool:
            if exclusion.contains(row['problem']):continue
            exclusion.add(row['problem']);fresh.append(row)
            if len(fresh)==128:break
        if len(fresh)!=128:raise ValueError(f'Only {len(fresh)} unseen hard audit questions; no exposed replacements')
        f.write_rows(f.DATA/'fresh.jsonl',fresh)
        f.atomic_json(f.DATA/'fresh-provenance.json',dict(revision=revisions[repo],historical_inputs=inputs,
            hygiene='Exact/5-token-shingle containment; not proof of semantic or pretraining independence'))
    files=[f.DATA/(n+'.jsonl') for n in (*f.PANELS,'train','validation')]+[f.DATA/'parents.json',f.DATA/'fresh-provenance.json']
    f.atomic_json(f.DATA/'manifest.json',dict(version=f.VERSION,stats={str(p):stat(p) for p in files},
        hashes={str(p):f.sha(p) for p in files},missing_optional_controls=missing,
        policy='HMMT dev63 drives selection; Nov30/old hard128 are exposed confirmation; new hard128 never tunes models. Single attempt, not pass@k.',
        training='Reuse R51 verified-answer R1/QwQ demonstrations; 256 uniform CE sites, <=16k prefix, no fabricated EOS.'))
    print('[R52 CPU] preparation complete; retained controls and exact R51 data frozen; new hard128 reserved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('setup','cpu'));a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import fcntl
    lockpath=Path('.work/r52/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R52 active; preparation cannot change inputs')
        setup() if a.action=='setup' else prepare()
