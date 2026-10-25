#!/usr/bin/env python3
"""Pin two numerical cores without pip changes; freeze independent R48 inputs."""
import argparse
import importlib.metadata as md
import json
import random
import subprocess
from pathlib import Path
from eaimath import frontier48 as f
from eaimath.frontier39 import script


def setup():
    for name,version in {'torch':'2.10.0','transformers':'5.14.1','vllm':'0.19.1','gptqmodel':'7.3.2'}.items():
        actual=md.version(name).split('+')[0]
        if actual!=version:raise ValueError(f'{name}={actual}; expected {version}. No environment changes made.')
    import termcolor  # HQQ dependency already supplied by the research environment.
    del termcolor
    f.resolve_safetensor_files(f.SOURCE)
    f.assets_from(f.SOURCE)
    for name,(url,commit) in f.PINS.items():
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
        for bits in (1,1.58,3,4):
            if method=='sinq' and bits in (1,1.58):continue
            w=torch.randn(32,256,generator=torch.Generator().manual_seed(4801)).bfloat16()
            f.quantize_upstream(w,method,bits,128,'cpu')
    from gptqmodel import GPTQConfig
    from gptqmodel.quantization import config
    options=f.gptaq_kwargs(GPTQConfig,config)
    GPTQConfig(bits=3,group_size=128,sym=True,desc_act=True,**options)
    print('R48 setup PASS: pinned HQQ/SINQ cores, exact tiny BF16 exports, real GPTAQ option. '
          'eai unchanged; no full-model CUDA claim. R47 untouched.',flush=True)


def data(traces):
    receipt=f.DATA/'manifest.json'
    inputs=[Path(traces)]+[Path('data/r45')/(n+'.jsonl') for n in f.PANELS]+[Path('data/r47/fresh.jsonl')]
    identity={**f.source_identity(f.SOURCE),**{str(p):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in inputs}}
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['input_identity']!=identity:raise ValueError('Frozen R48 source/data changed')
        if any(f.sha(p)!=h for p,h in old['files'].items()):raise ValueError('Frozen R48 panel/calibration changed')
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


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('setup','data'))
    p.add_argument('--traces',default='data/traces.jsonl');a=p.parse_args()
    setup() if a.action=='setup' else data(a.traces)
