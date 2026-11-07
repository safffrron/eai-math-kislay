#!/usr/bin/env python3
"""Batch-resumable full-vocabulary evaluation and cached offline restoration."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import tempfile
import time
from eaimath import frontier48 as f
from eaimath.frontier39 import script


def atomic_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    f.write_rows(tmp,rows);os.replace(tmp,path)


def resumable(rows, existing):
    if len({r['example_id'] for r in rows})!=len(rows):raise ValueError('Duplicate evaluation IDs')
    if [r['example_id'] for r in existing]!=[r['example_id'] for r in rows[:len(existing)]]:
        raise ValueError('Partial evaluation is not a prefix of frozen panel')
    if len(existing)>len(rows):raise ValueError('Too many saved responses')
    return len(existing)


def grade_pending(rows, results, output, pending):
    """Commit a durable generated batch; grader errors leave it replayable."""
    if not pending.exists():return results
    from eaimath.answers import extract_boxed,answers_match
    offset=resumable(rows,results)
    raw=f.read_rows(pending)
    if not raw:raise ValueError('Empty pending generation batch')
    first=raw[0]['runtime']['batch_start'];end=first+len(raw)
    if first<0 or end>len(rows):raise ValueError('Pending batch outside frozen panel')
    for saved,row in zip(raw,rows[first:end]):
        if (saved['example_id'],saved['problem'],saved['expected'],saved['runtime']['batch_start'])!=(
                row['example_id'],row['problem'],row['answer'],first):
            raise ValueError('Pending batch does not match frozen panel')
    if offset==end:
        # Crash after atomic result commit but before removing the raw batch.
        if any(any(done.get(k)!=v for k,v in saved.items()) for saved,done in zip(raw,results[first:end])):
            raise ValueError('Pending batch differs from committed responses')
    elif offset==first:
        graded=[]
        for saved in raw:
            answer=extract_boxed(saved['text'].rsplit('</think>',1)[-1])
            graded.append(dict(saved,prediction=answer,
                correct=bool(answer is not None and answers_match(answer,saved['expected']))))
        results=results+graded
        atomic_rows(output,results)
    else:raise ValueError('Pending batch is not the next ungraded batch')
    pending.unlink()
    return results


def collapsed_dev(panel, results):
    return (panel=='dev' and len(results)==32 and
            not any(r['prediction'] is not None for r in results) and
            sum(not r['finished'] for r in results)>=29)


def ready(name,package):
    dest=f.ROOT/'restores'/name
    p=Path(package)/'model.safetensors'
    identity=dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
    marker=dest/'r48-restore.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['source']!=identity:raise ValueError('Restored parent changed')
        return dest,saved['sha256']
    if dest.exists():raise ValueError('Restore without completion marker: '+str(dest))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-',dir=dest.parent) as tmp:
        staged=Path(tmp)/'ready';report=f.restore(package,staged)
        digest=f.sha(p)
        f.atomic_json(staged/'r48-restore.json',dict(source=identity,sha256=digest,report=report))
        os.rename(staged,dest)
    return dest,digest


def evaluate(args):
    path=f.DATA/(args.panel+'.jsonl');rows=f.read_rows(path)
    dest=f.EVIDENCE/(args.name+'_'+args.panel)
    artifact=Path(args.package)/'model.safetensors'
    stat=artifact.stat()
    seed=4520 if args.panel=='contest_s4520' else f.SEED
    contract=dict(version=f.VERSION,package=str(artifact.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
        examples=f.sha(path),seed=seed,max_tokens=32000,batch='dev32_then64; other64',temperature=1.,top_p=.95,top_k=20,
        presence_penalty=1.5,repetition_penalty=1.,thinking=True,dtype='bfloat16',
        vllm=md.version('vllm'))
    marker=dest/'contract.json'
    if marker.exists() and json.loads(marker.read_text())!=contract:raise ValueError('Frozen evaluation contract changed')
    f.atomic_json(marker,contract)
    output=dest/'generations.jsonl';results=f.read_rows(output) if output.exists() else []
    pending=dest/'pending-generations.jsonl'
    if pending.exists():
        results=grade_pending(rows,results,output,pending)
        print(f'[R48 {args.name}/{args.panel}] recovered saved raw batch; {len(results)}/{len(rows)} graded',flush=True)
    if (dest/'summary.json').exists() and json.loads((dest/'summary.json').read_text()).get('status')=='COLLAPSED_DEV32':
        print('Reuse predeclared incoherence stop; not a full dev result',flush=True);return
    offset=resumable(rows,results)
    if offset==len(rows) and (dest/'summary.json').exists():
        print(f'[R48] reuse completed {args.name}/{args.panel}',flush=True);return
    needs_generation=offset<len(rows) and not collapsed_dev(args.panel,results)
    if needs_generation:
        model,digest=ready(args.name,args.package)
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
        prompts=[tokenizer.apply_chat_template([dict(role='user',content=script('188_eval_week5_budget').INSTRUCTION+
            '\n\nProblem:\n'+r['problem'].strip())],tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in rows]
        maxlen=max(33000,32000+max(len(tokenizer(t,add_special_tokens=False)['input_ids']) for t in prompts))
        llm=LLM(model=str(model),dtype='bfloat16',tensor_parallel_size=1,trust_remote_code=False,
            gpu_memory_utilization=args.gpu_memory_utilization,max_num_seqs=args.max_num_seqs,
            max_model_len=maxlen,seed=seed)
        start=time.monotonic()
        first=offset
        while first<len(rows):
            size=32 if args.panel=='dev' and first==0 else 64
            batch=rows[first:first+size]
            params=[SamplingParams(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=1.5,
                repetition_penalty=1.,max_tokens=32000,seed=seed) for _ in batch]
            responses=llm.generate(prompts[first:first+size],params)
            if len(responses)!=len(batch):raise ValueError('Incomplete response batch')
            raw=[]
            for row,response in zip(batch,responses):
                out=response.outputs[0]
                raw.append(dict(example_id=row['example_id'],problem=row['problem'],expected=row['answer'],
                    text=out.text,finished=out.finish_reason!='length',tokens=len(out.token_ids),
                    finish_reason=out.finish_reason,stop_reason=out.stop_reason,final_token_ids=list(out.token_ids[-16:]),
                    runtime=dict(batch_start=first,memory_fraction=args.gpu_memory_utilization,max_num_seqs=args.max_num_seqs)))
            atomic_rows(pending,raw)
            results=grade_pending(rows,results,output,pending)
            print(f'[R48 {args.name}/{args.panel}] saved {len(results)}/{len(rows)} questions; '
                  f'{(time.monotonic()-start)/60:.1f}min this invocation',flush=True)
            first+=len(batch)
            if collapsed_dev(args.panel,results):
                break
    else:
        # A saved raw batch can finish the panel without loading any model.
        digest=f.sha(artifact)
    f.atomic_json(dest/'summary.json',dict(n=len(results),correct=sum(r['correct'] for r in results),
        accuracy=sum(r['correct'] for r in results)/len(results),parse=sum(r['prediction'] is not None for r in results)/len(results),
        truncation=sum(not r['finished'] for r in results)/len(results),mean_tokens=sum(r['tokens'] for r in results)/len(results),
        package_sha256=digest,contract=contract,gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,expected_n=len(rows),
        status='COLLAPSED_DEV32' if len(results)<len(rows) else 'LOCAL_RESEARCH; not official-runtime certification'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name');p.add_argument('panel',choices=f.PANELS+f.CONFIRM_PANELS);p.add_argument('--package',required=True)
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=32)
    a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid GPU memory/concurrency')
    evaluate(a)
