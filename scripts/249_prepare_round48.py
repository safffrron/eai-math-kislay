#!/usr/bin/env python3
"""Pin numerical cores without CUDA-stack changes; freeze independent R48 inputs."""
import argparse
import importlib
import importlib.metadata as md
import importlib.util
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from eaimath import frontier48 as f
from eaimath.frontier39 import script


def ensure_auxiliary_dependencies():
    # HQQ imports this for colored logging. It is not part of the existing
    # GPTQ/vLLM environment; install only this dependency-free Python package.
    # Never install HQQ/SINQ requirements wholesale over the verified CUDA stack.
    if importlib.util.find_spec('termcolor') is None:
        print('[R48 setup] Installing missing logging dependency termcolor==2.4.0 '
              'with --no-deps; Torch/Transformers/vLLM are not changed.',flush=True)
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','termcolor==2.4.0'],check=True)
        importlib.invalidate_caches()
    module=importlib.import_module('termcolor')
    if not callable(getattr(module,'colored',None)):
        raise RuntimeError('termcolor is installed but its colored API is unavailable')


def setup():
    # An unsuccessful rerun must never leave an earlier PASS authorizing work.
    f.SETUP_RECEIPT.unlink(missing_ok=True)
    for name,version in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1','gptqmodel':'7.3.2'}.items():
        actual=md.version(name).split('+')[0]
        if actual!=version:raise ValueError(f'{name}={actual}; expected {version}. No environment changes made.')
    ensure_auxiliary_dependencies()
    f.resolve_safetensor_files(f.SOURCE)
    f.assets_from(f.SOURCE)
    from eaimath.trellis48 import PIN
    for name,(url,commit) in {**f.PINS,'qtip':PIN}.items():
        dest=f.VENDOR/name
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(['git','init','-q',str(dest)],check=True)
            subprocess.run(['git','-C',str(dest),'remote','add','origin',url],check=True)
        actual=subprocess.run(['git','-C',str(dest),'rev-parse','HEAD'],capture_output=True,text=True)
        if actual.returncode:
            subprocess.run(['git','-C',str(dest),'fetch','--depth','1','origin',commit],check=True)
            subprocess.run(['git','-C',str(dest),'checkout','--detach',commit],check=True)
        if subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()!=commit:
            raise ValueError(f'Wrong source revision in {dest}; no automatic reset')
        if subprocess.check_output(['git','-C',str(dest),'status','--porcelain','--untracked-files=no'],text=True).strip():
            raise ValueError(f'Modified upstream source: {dest}')
    # Validate numerical cores and portable decoder on CPU. Full4B/CUDA is separate.
    import torch
    torch.set_num_threads(4)
    for method in f.PINS:
        cases={(f.width(r,role),r['group']) for r in f.ARMS.values() if r['method']==method
               for role in ('mlp','gdn','attention')}
        for bits,group in sorted(cases):
            w=torch.randn(32,256,generator=torch.Generator().manual_seed(4801)).bfloat16()
            f.quantize_upstream(w,method,bits,group,'cpu')
        print(f'[R48 setup] {method}: all {len(cases)} configured bit/group combinations passed',flush=True)
    for method in ('gptq','gptaq'):
        for bits in (3,4):
            actual=f.gptq_config(dict(method=method,bits=bits,group=128))
            print(f'[R48 setup] Real {type(actual).__name__}: {method}, bits={bits}, '
                  f'gptaq={getattr(actual,"gptaq",None)}',flush=True)
    from eaimath import trellis48
    torch.set_grad_enabled(False)
    disabled=torch._dynamo.config.disable
    try:
        torch._dynamo.config.disable=True
        entry,report=trellis48.quantize(torch.randn(16,128).bfloat16(),torch.eye(128),3,8,4801,'cpu')
    finally:torch._dynamo.config.disable=disabled
    assert report['exact_trellis_roundtrip'] and torch.isfinite(trellis48.decode(entry)).all()
    print('R48 setup PASS: pinned HQQ/SINQ/QTIP cores, exact tiny BF16 exports, real GPTAQ option. '
          'verified CUDA stack unchanged; no full-model CUDA claim. R47 untouched.',flush=True)


def data(traces):
    required=[Path(traces),Path('data/r47/fresh.jsonl'),Path('data/r47/source-revisions.json')]
    required += [Path('data/r45')/(n+'.jsonl') for n in f.PANELS]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:raise FileNotFoundError('R48 retained inputs missing: '+', '.join(missing))
    receipt=f.DATA/'manifest.json'
    inputs=[Path(traces)]+[Path('data/r45')/(n+'.jsonl') for n in f.PANELS]+[Path('data/r47/fresh.jsonl')]
    identity={**f.source_identity(f.SOURCE),**{str(p):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in inputs}}
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['input_identity']!=identity:raise ValueError('Frozen R48 source/data changed')
        if any(f.sha(p)!=h for p,h in old['files'].items()):raise ValueError('Frozen R48 panel/calibration changed')
        expansion(traces)
        return
    from transformers import AutoTokenizer
    from eaimath.frontier47 import normalized
    f.DATA.mkdir(parents=True,exist_ok=True)
    forbidden=set()
    for n in f.PANELS:
        rows=f.read_rows(Path('data/r45')/(n+'.jsonl'))
        f.write_rows(f.DATA/(n+'.jsonl'),rows)
        forbidden.update(normalized(r['problem']) for r in rows)
    fresh=f.read_rows(Path('data/r47/fresh.jsonl'))
    forbidden.update(normalized(r['problem']) for r in fresh)
    # Keep frozen R47 confirmation separate; not used for calibration or ranking.
    f.write_rows(f.DATA/'r47_fresh_reserved.jsonl',fresh)
    build=script('10_build_gptq')
    rows,stats=build._read_trace_rows([Path(traces)])
    rows=[r for r in rows if normalized(r['problem']) not in forbidden]
    if len(rows)<512:raise ValueError(f'Need 512 disjoint calibration traces; only {len(rows)} remain')
    random.Random(4801).shuffle(rows)
    selected=rows[:512]
    tokenizer=AutoTokenizer.from_pretrained(f.SOURCE,local_files_only=True)
    calibration=[]
    for row in selected:
        ids=tokenizer(build._format_trace(tokenizer,row),add_special_tokens=False)['input_ids'][:4096]
        if len(ids)<128:raise ValueError('Unusable short calibration trace')
        calibration.append(dict(input_ids=ids,attention_mask=[1]*len(ids)))
    f.write_rows(f.DATA/'calibration.jsonl',calibration)
    f.write_rows(f.DATA/'calibration-selection.jsonl',selected)
    f.atomic_json(receipt,dict(input_identity=identity,source_sha256={p:f.sha(p) for p in f.source_identity(f.SOURCE)},
        files={str(p):f.sha(p) for p in f.DATA.glob('*.jsonl')},seed=4801,traces=512,
        tokens=sum(len(r['input_ids']) for r in calibration),read_stats=stats,
        exclusion='Exact normalized questions against dev/main/GSM/contest and R47 fresh. '
                  'Original train-only trace reader retained; not a near-duplicate or pretraining audit.'))
    expansion(traces)


def question_hash(problem):
    from eaimath.frontier47 import normalized
    return hashlib.sha256(normalized(str(problem)).encode()).hexdigest()


def scan_questions(path,cache):
    """One streaming read/hash, small per-file question cache; never load GB JSONL."""
    path=Path(path);stat=path.stat()
    identity=dict(path=str(path.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    dest=Path(cache)/(f.fingerprint(str(path.resolve()))+'.json')
    if dest.exists():
        result=json.loads(dest.read_text())
        if result['identity']==identity:return result,True
    digest=hashlib.sha256();questions=set();read=0;last=time.monotonic()
    with path.open('rb') as handle:
        for line_number,line in enumerate(handle,1):
            digest.update(line);read+=len(line)
            if line.strip():
                try:row=json.loads(line)
                except (ValueError,UnicodeDecodeError) as exc:
                    raise ValueError(f'Invalid historical JSONL {path}:{line_number}; do not silently omit exclusions') from exc
                if isinstance(row,dict):
                    problem=row.get('problem') or row.get('question')
                    if problem:questions.add(question_hash(problem))
            if time.monotonic()-last>=30:
                print(f'[R48 data] scanning {path}: {read/1e6:.0f}/{stat.st_size/1e6:.0f}MB',flush=True)
                last=time.monotonic()
    after=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Historical data changed during scan: '+str(path))
    result=dict(identity=identity,sha256=digest.hexdigest(),questions=sorted(questions))
    f.atomic_json(dest,result);return result,False


def expansion(traces):
    """Independent supplemental manifest: do not invalidate completed tranche1 data."""
    receipt=f.DATA/'mega-manifest.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        for p,h in saved['files'].items():
            if f.sha(p)!=h:raise ValueError('R48 expanded frozen data changed: '+p)
        return
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from eaimath.frontier35 import single_sequence_ids
    build=script('10_build_gptq');prepare=script('242_prepare_round47')
    tokenizer=AutoTokenizer.from_pretrained(f.SOURCE,local_files_only=True)
    selected=f.read_rows(f.DATA/'calibration-selection.jsonl')[:128]
    long=[]
    for row in selected:
        ids=single_sequence_ids(tokenizer(build._format_trace(tokenizer,row),add_special_tokens=False))[:16384]
        long.append(dict(input_ids=ids,attention_mask=[1]*len(ids)))
    f.write_rows(f.DATA/'calibration-long.jsonl',long)
    forbidden=set()
    # Exclude ALL recorded training/evaluation questions, not only the chosen 512.
    # Current repo data files include earlier-round train panels and rollouts.
    input_hashes={}
    paths=[p for p in sorted(Path('data').rglob('*.jsonl')) if not p.is_relative_to(f.DATA)]
    print(f'[R48 data] Exclusion scan: {len(paths)} files / {sum(p.stat().st_size for p in paths)/1e9:.2f}GB; '
          'completed files are cached for resume.',flush=True)
    for i,path in enumerate(paths,1):
        result,reused=scan_questions(path,f.DATA/'.exclusion-cache')
        input_hashes[str(path)]=result['sha256'];forbidden.update(result['questions'])
        if not reused or i%50==0 or i==len(paths):
            print(f'[R48 data] {i}/{len(paths)} exclusions: {"cached" if reused else "scanned"} {path}',flush=True)
    # Do not exclude our own fresh1024 if an interruption left it just before
    # the completion manifest; rebuilding must select the same reserved rows.
    for name in (*f.PANELS,'r47_fresh_reserved','calibration-selection'):
        path=f.DATA/(name+'.jsonl')
        for r in f.read_rows(path):
            if r.get('problem'):forbidden.add(question_hash(r['problem']))
    revisions=json.loads(Path('data/r47/source-revisions.json').read_text())
    configs={'math':('EleutherAI/hendrycks_math',('algebra','counting_and_probability','geometry',
        'intermediate_algebra','number_theory','prealgebra','precalculus')), 'gsm':('openai/gsm8k',('main',))}
    fresh=[];available={}
    for source,(repo,names) in configs.items():
        pool=[]
        for config in names:
            for i,r in enumerate(load_dataset(repo,config,split='train',revision=revisions[repo])):
                row=prepare.source_row(r,source,f'{config}:{i}')
                if row is None or question_hash(row['problem']) in forbidden:continue
                forbidden.add(question_hash(row['problem']))
                row={k:row[k] for k in ('example_id','problem','answer','source')}
                row['example_id']=row['example_id'].replace('r47:','r48fresh:')
                pool.append(row)
        random.Random(4808).shuffle(pool);available[source]=len(pool)
        fresh+=pool[:512]
    # Lack of unseen data blocks confirmation, not independent compression work.
    enough=all(v>=512 for v in available.values())
    if enough:f.write_rows(f.DATA/'fresh1024.jsonl',fresh)
    else:print(f'[R48 WARNING] fresh1024 blocked: available={available}. No training overlap or reduced panel silently allowed.',flush=True)
    f.write_rows(f.DATA/'contest_s4520.jsonl',f.read_rows(f.DATA/'contest.jsonl'))
    f.atomic_json(receipt,dict(files={str(f.DATA/n):f.sha(f.DATA/n) for n in
        ('fresh1024.jsonl','contest_s4520.jsonl','calibration-long.jsonl') if (f.DATA/n).exists()},revisions=revisions,
        confirmation_status='RESERVED_1024' if enough else 'BLOCKED_INSUFFICIENT_UNSEEN_ROWS',
        exclusion_inputs=input_hashes,available=available,seed=4808,
        long_tokens=sum(len(r['input_ids']) for r in long),long_traces=len(long),
        note='Fresh1024 reserved before R48 generation; exact-normalized exclusion across existing data JSONL. '
             'Not near-duplicate/pretraining-clean certification. Long calibration128x16k versus512x4k: actual tokens differ.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('setup','data'))
    p.add_argument('--traces',default='data/traces.jsonl');a=p.parse_args()
    setup() if a.action=='setup' else data(a.traces)
