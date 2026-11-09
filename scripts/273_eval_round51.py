#!/usr/bin/env python3
"""HMMT-led, single-attempt32k evaluation, saved every8 questions."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import time
from eaimath import frontier51 as f


def evaluation_contract(name,panel,seed,model_override=None):
    path=f.package(name) if model_override is None else Path(model_override)
    files=[path/'model.safetensors'] if model_override is None else f.old.old.old.resolve_safetensor_files(path)
    return dict(version=f.VERSION,model={str(p.resolve()):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in files},
        panel=f.sha(f.DATA/(panel+'.jsonl')),seed=seed,max_tokens=32000,temperature=1.,top_p=.95,top_k=20,
        presence_penalty=1.5,repetition_penalty=1.,thinking=True,dtype='bfloat16',vllm=md.version('vllm'),batch=8,
        v1_multiprocessing=False,enforce_eager=False)


def completed(name,panel,seed=f.SEEDS[0],model_override=None):
    """Small receipts/stat checks only: no weight hashing, raw-text scan or GPU."""
    dest=f.result_path(name,panel,seed)
    if not all((dest/n).is_file() for n in ('summary.json','contract.json','generations.jsonl')):return False
    if (dest/'pending-generations.jsonl').exists():return False
    s=json.loads((dest/'summary.json').read_text());saved=json.loads((dest/'contract.json').read_text())
    if s.get('status')!='COMPLETE_LOCAL_NOT_TA_CERTIFIED' or s.get('n',0)<=0 or s.get('n')!=s.get('expected_n'):return False
    current=evaluation_contract(name,panel,seed,model_override)
    if saved!=current or s.get('contract')!=current:raise ValueError('Evaluation contract changed: '+str(dest))
    stat=(dest/'generations.jsonl').stat()
    if stat.st_size==0:return False
    recorded=s.get('generations_stat')
    if recorded and recorded!=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns):
        raise ValueError('Completed generations changed: '+str(dest))
    return True


def evaluate(name,panel,seed,memory=.90,concurrency=32,model_override=None):
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
    if completed(name,panel,seed,model_override):return
    dest=f.result_path(name,panel,seed);rows=f.read_rows(f.DATA/(panel+'.jsonl'))
    path=f.package(name) if model_override is None else Path(model_override)
    contract=evaluation_contract(name,panel,seed,model_override)
    marker=dest/'contract.json'
    if marker.exists() and json.loads(marker.read_text())!=contract:raise ValueError('Evaluation contract changed: '+str(dest))
    f.atomic_json(marker,contract)
    output=dest/'generations.jsonl';results=f.read_rows(output) if output.exists() else []
    batch_io=f.script('251_eval_round48');pending=dest/'pending-generations.jsonl'
    results=batch_io.grade_pending(rows,results,output,pending)
    offset=batch_io.resumable(rows,results)
    if offset==len(rows) and (dest/'summary.json').exists():return
    digest=None
    if offset<len(rows):
        if model_override is not None:model=path
        else:
            digest=f.sha(path/'model.safetensors')
            shared=f.ROOT/'restores'/('parent_'+digest[:12])
            model,_=f.restorer().ready(shared.name if shared.exists() else name,path)
        from transformers import AutoTokenizer
        from vllm import LLM,SamplingParams
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
        prompts=[tokenizer.apply_chat_template([dict(role='user',content=f.script('188_eval_week5_budget').INSTRUCTION+
            '\n\nProblem:\n'+r['problem'])],tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in rows]
        maxlen=max(33000,32000+max(len(tokenizer.encode(p,add_special_tokens=False)) for p in prompts))
        llm=LLM(model=str(model),dtype='bfloat16',tensor_parallel_size=1,trust_remote_code=False,
            gpu_memory_utilization=memory,max_num_seqs=concurrency,max_model_len=maxlen,seed=seed,enforce_eager=False)
        began=time.monotonic()
        for start in range(offset,len(rows),8):
            batch=rows[start:start+8]
            params=[SamplingParams(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=1.5,
                repetition_penalty=1.,max_tokens=32000,seed=seed) for r in batch]
            responses=llm.generate(prompts[start:start+8],params)
            if len(responses)!=len(batch):raise ValueError('Missing generation responses')
            raw=[]
            for r,response in zip(batch,responses):
                out=response.outputs[0]
                raw.append(dict(example_id=r['example_id'],problem=r['problem'],expected=r['answer'],source=r['source'],
                    exposed_in_history=r.get('exposed_in_history'),topics=r.get('topics',r.get('topic')),
                    text=out.text,finished=out.finish_reason!='length',finish_reason=out.finish_reason,tokens=len(out.token_ids),
                    stop_reason=out.stop_reason,final_token_ids=list(out.token_ids[-16:]),
                    runtime=dict(memory_fraction=memory,max_num_seqs=concurrency,batch_start=start)))
            batch_io.atomic_rows(pending,raw)
            results=batch_io.grade_pending(rows,results,output,pending)
            print(f'[R51 {name}/{panel}/seed{seed}] saved{len(results)}/{len(rows)}; {(time.monotonic()-began)/60:.1f}min',flush=True)
    if digest is None and model_override is None:digest=f.sha(path/'model.safetensors')
    by_source={}
    for source in sorted({r['source'] for r in results}):
        part=[r for r in results if r['source']==source]
        by_source[source]=dict(n=len(part),correct=sum(r['correct'] for r in part),
            accuracy=sum(r['correct'] for r in part)/len(part),truncated=sum(not r['finished'] for r in part))
    f.atomic_json(dest/'summary.json',dict(status='COMPLETE_LOCAL_NOT_TA_CERTIFIED',n=len(results),expected_n=len(rows),
        by_source=by_source,
        correct=sum(r['correct'] for r in results),accuracy=sum(r['correct'] for r in results)/len(rows),
        parse=sum(r['prediction'] is not None for r in results)/len(rows),
        truncation=sum(not r['finished'] for r in results)/len(rows),mean_tokens=sum(r['tokens'] for r in results)/len(rows),
        package_sha256=digest,contract=contract,
        generations_stat=dict(bytes=output.stat().st_size,mtime_ns=output.stat().st_mtime_ns)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('panel',choices=f.PANELS)
    p.add_argument('--seed',type=int,default=f.SEEDS[0]);p.add_argument('--gpu-memory-utilization',type=float,default=.9)
    p.add_argument('--max-num-seqs',type=int,default=32);p.add_argument('--model')
    a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid GPU memory/concurrency')
    evaluate(a.name,a.panel,a.seed,a.gpu_memory_utilization,a.max_num_seqs,a.model)
