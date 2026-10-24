#!/usr/bin/env python3
"""Resumable four-attempt outcome groups from the current, physically exported RL policy."""
import argparse
import json
import math
from eaimath import frontier47 as f


def generate(band,wave,memory=.92,concurrency=32):
    from vllm import LLM,SamplingParams
    from eaimath.frontier39 import script
    source=band if wave==1 else f.candidate(band+'_rl',wave-1)
    root=f.EVIDENCE/f'rollout_{band}_w{wave}'
    contract=dict(source=source,source_sha=f.sha(f.package_path(source)),pool_sha=f.sha(f.DATA/f'pool{wave}.jsonl'),
        temperature=1.,top_p=1.,top_k=-1,presence_penalty=0.,repetition_penalty=1.,
        max_tokens=f.OUTPUT,group=f.GROUP,seed=f.SEED+wave,memory=memory,concurrency=concurrency)
    receipt=root/'contract.json'
    if receipt.exists() and json.loads(receipt.read_text())!=contract:
        # Completed batches retain their precise batching/memory provenance;
        # changing only resource settings is safe with per-question RNG seeds.
        old=json.loads(receipt.read_text())
        if {k:v for k,v in old.items() if k not in ('memory','concurrency')} != {k:v for k,v in contract.items() if k not in ('memory','concurrency')}:
            raise ValueError('Rollout policy/data changed')
    f.atomic_json(receipt,contract)
    pool=f.read_rows(f.DATA/f'pool{wave}.jsonl')
    batches=[pool[i:i+8] for i in range(0,len(pool),8)]
    pending=[i for i in range(len(batches)) if not (root/f'batch{i:04}.json').exists()]
    if pending:
        script('242_prepare_round47').restore(source)
        llm=LLM(model=str(f.ROOT/'restores'/source),dtype='bfloat16',tensor_parallel_size=1,
            max_model_len=f.CONTEXT,gpu_memory_utilization=memory,max_num_seqs=concurrency,
            trust_remote_code=False,seed=f.SEED+wave)
        for i in pending:
            batch=batches[i]
            params=[SamplingParams(n=f.GROUP,temperature=1.,top_p=1.,top_k=-1,min_p=0.,
                presence_penalty=0.,repetition_penalty=1.,max_tokens=f.OUTPUT,logprobs=1,
                seed=int(f.fingerprint(str(f.SEED+wave)+r['example_id'])[:8],16)) for r in batch]
            outputs=llm.generate([{'prompt_token_ids':r['prompt_ids']} for r in batch],params)
            if len(outputs)!=len(batch):raise ValueError('Incomplete rollout batch')
            result=[]
            for row,out in zip(batch,outputs):
                if len(out.outputs)!=f.GROUP:raise ValueError('Incomplete attempt group')
                samples=[]
                for j,s in enumerate(out.outputs):
                    tokens=list(s.token_ids)
                    training=dict(ids=row['prompt_ids']+tokens,prompt_length=len(row['prompt_ids']))
                    positions=f.sites(training,int(f.fingerprint(row['example_id']+f':{wave}:{j}')[:8],16)).tolist()
                    if s.logprobs is None or len(s.logprobs)!=len(tokens):raise ValueError('Missing behavior logprobs')
                    logps=[float(s.logprobs[p-training['prompt_length']+1][training['ids'][p+1]].logprob) for p in positions]
                    if not all(math.isfinite(x) for x in logps):raise ValueError('Nonfinite behavior logprob')
                    samples.append(dict(**training,positions=positions,old_logps=logps,text=s.text,
                        finished=s.finish_reason=='stop',finish_reason=s.finish_reason,
                        reward=f.reward(s.text,row['answer']),tokens=len(tokens)))
                result.append(dict(example_id=row['example_id'],source=row['source'],problem=row['problem'],
                    answer=row['answer'],reference={k:row[k] for k in ('ids','prompt_length')},samples=samples))
            f.atomic_json(root/f'batch{i:04}.json',dict(contract=contract,rows=result))
            if (i+1)%8==0 or i+1==len(batches):print(f'[R47 {band} wave{wave}] {i+1}/{len(batches)} rollout batches',flush=True)
    allrows=[]
    for i,batch in enumerate(batches):
        rows=json.loads((root/f'batch{i:04}.json').read_text())['rows']
        if [r['example_id'] for r in rows]!=[r['example_id'] for r in batch]:raise ValueError('Cached rollout IDs changed')
        allrows+=rows
    selected,report=f.selected_groups(allrows)
    report.update(source=source,source_sha=contract['source_sha'],wave=wave,
        success=sum(s['reward'] for r in allrows for s in r['samples'])/(len(allrows)*f.GROUP),
        tokens=sum(s['tokens'] for r in allrows for s in r['samples']),
        status='READY' if len(selected)>=f.MIN_GROUPS else 'NO_RELIABLE_MIXED_POPULATION',
        notes='All incomplete groups excluded, not relabeled wrong. Correct-answer reward does not certify reasoning. '
              'No length reward. Same selected question IDs and canonical references for CE and RL.')
    f.write_rows(f.DATA/f'selected_{band}_w{wave}.jsonl',selected)
    f.atomic_json(f.EVIDENCE/f'mining_{band}_w{wave}.json',report)
    print(json.dumps(report,indent=2),flush=True)
    if report['status']!='READY':raise RuntimeError('Too few mixed-outcome groups; evidence retained, no pretend training')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('band',choices=('b','c'));p.add_argument('wave',type=int,choices=(1,2,3))
    p.add_argument('--gpu-memory-utilization',type=float,default=.92);p.add_argument('--max-num-seqs',type=int,default=32)
    a=p.parse_args();generate(a.band,a.wave,a.gpu_memory_utilization,a.max_num_seqs)
