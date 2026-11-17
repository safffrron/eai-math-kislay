#!/usr/bin/env python3
"""Same R51 sampling/grading; exact-contract reuse, no selective regrading."""
import argparse
import json
from pathlib import Path
from eaimath import frontier52 as f
from eaimath import frontier48 as architecture

engine=f.script('273_eval_round51')
original_contract=engine.evaluation_contract
# The old function's f is a module global, so replace the source resolver in an
# explicit adapter rather than relying on an accidental old.old.old chain.
def evaluation_contract(name,panel,seed,model_override=None):
    import importlib.metadata as md
    path=f.package(name) if model_override is None else Path(model_override)
    files=[path/'model.safetensors'] if model_override is None else architecture.resolve_safetensor_files(path)
    return dict(version=f.VERSION,model={str(p.resolve()):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in files},
        panel=f.sha(f.DATA/(panel+'.jsonl')),seed=seed,max_tokens=32000,temperature=1.,top_p=.95,top_k=20,
        presence_penalty=1.5,repetition_penalty=1.,thinking=True,dtype='bfloat16',vllm=md.version('vllm'),batch=8,
        v1_multiprocessing=False,enforce_eager=False)
engine.f=f;engine.evaluation_contract=evaluation_contract


def reuse(name,panel,seed):
    aliases={'a_parent':'a_parent','b_parent':'b_parent','b_sparse32':'b_sparse30k_s32','source4b':'source4b'}
    if name not in aliases or panel not in f.old.PANELS:return False
    source=f.old.result_path(aliases[name],panel,seed);dest=f.result_path(name,panel,seed)
    if (dest/'contract.json').exists():return False
    if not all((source/n).exists() for n in ('contract.json','summary.json','generations.jsonl')):return False
    current=evaluation_contract(name,panel,seed,f.SOURCE if name=='source4b' else None)
    saved=json.loads((source/'contract.json').read_text());s=json.loads((source/'summary.json').read_text())
    if saved!=current or s.get('contract')!=current or s.get('n')!=s.get('expected_n') or s.get('status')!='COMPLETE_LOCAL_NOT_TA_CERTIFIED':return False
    raw=source/'generations.jsonl';stat=raw.stat()
    if s.get('generations_stat')!=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns):return False
    dest.mkdir(parents=True,exist_ok=True)
    # Link immutable raw evidence, but copy the small receipts. No duplicating
    # multi-GB responses and no write to an older experiment.
    link=dest/'generations.jsonl'
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve()!=raw.resolve():raise ValueError('Partial reuse conflicts with local generations')
    else:link.symlink_to(raw.resolve())
    f.atomic_json(dest/'summary.json',s);f.atomic_json(dest/'contract.json',current)
    f.atomic_json(dest/'reused.json',dict(source=str(source),rule='exact model stats, panel hash, seed, runtime and sampling contract'))
    return True


def completed(name,panel,seed=f.SEEDS[0],model_override=None):
    reuse(name,panel,seed)
    return engine.completed(name,panel,seed,model_override)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('panel',choices=f.PANELS)
    p.add_argument('--seed',type=int,default=f.SEEDS[0]);p.add_argument('--gpu-memory-utilization',type=float,default=.9)
    p.add_argument('--max-num-seqs',type=int,default=32);p.add_argument('--model');a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid memory/concurrency')
    if not completed(a.name,a.panel,a.seed,a.model):engine.evaluate(a.name,a.panel,a.seed,a.gpu_memory_utilization,a.max_num_seqs,a.model)
