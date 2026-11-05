#!/usr/bin/env python3
"""Two30k thinking draws per TRAIN question; outcome-checked teacher, cached per job."""
import argparse
import json
from pathlib import Path
from eaimath import frontier50 as f


def jobs_for_shard(rows, shard, shards):
    jobs = [(r, draw) for r in rows for draw in range(2)]
    return [(r,d) for i,(r,d) in enumerate(jobs) if i % shards == shard]


def freeze_contract(write=False):
    import importlib.metadata as md
    contract = dict(pool=f.sha(f.DATA/'pool.jsonl'), teacher=json.loads((f.DATA/'teacher-revision.json').read_text()),
        draws=2,max_tokens=30000,temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5,
        seed=f.TRAIN_SEED,vllm=md.version('vllm'),version=f.VERSION)
    marker = f.DATA/'teacher-contract.json'
    # Parent freezes this before parallel workers. Shard count/memory are not
    # semantic identities; job seeds are question+draw stable across resumes.
    if marker.exists() and json.loads(marker.read_text()) != contract:
        raise ValueError('Teacher generation contract changed')
    if not marker.exists() and write:
        f.atomic_json(marker, contract)
    elif not marker.exists():
        raise ValueError('Freeze teacher contract in parent before launching parallel workers')


def generate(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from eaimath.answers import extract_boxed, answers_match
    freeze_contract()
    rows = f.read_rows(f.DATA/'pool.jsonl')
    jobs = []
    for row, draw in jobs_for_shard(rows,args.shard,args.shards):
        key = f.old.old.fingerprint(row['example_id'])+f'-{draw}'
        path = f.DATA/'teacher-jobs'/(key+'.json')
        if not path.exists():
            jobs.append((row,draw,path))
    if not jobs:
        print('[R50 teacher] all assigned responses cached.',flush=True); return
    tokenizer = AutoTokenizer.from_pretrained(f.TEACHER,local_files_only=True)
    instruction = f.script('188_eval_week5_budget').INSTRUCTION
    llm = LLM(model=str(f.TEACHER),dtype='bfloat16',tensor_parallel_size=1,trust_remote_code=False,
        gpu_memory_utilization=args.gpu_memory_utilization,max_num_seqs=min(8,args.max_num_seqs),
        max_model_len=32768,seed=f.TRAIN_SEED)
    for start in range(0,len(jobs),8):
        batch=jobs[start:start+8]
        prompts=[tokenizer.apply_chat_template([dict(role='user',content=instruction+'\n\nProblem:\n'+r['problem'])],
            tokenize=False,add_generation_prompt=True,enable_thinking=True) for r,_,_ in batch]
        if max(len(tokenizer.encode(p,add_special_tokens=False)) for p in prompts)>2768:
            raise ValueError('Teacher prompt exceeds32768 context with30k output; explicit data change required')
        seeds=[f.TRAIN_SEED+int(f.old.old.fingerprint(r['example_id'])[:8],16)%1000000+d for r,d,_ in batch]
        params=[SamplingParams(temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5,
            repetition_penalty=1.,max_tokens=30000,seed=s) for s in seeds]
        outputs=llm.generate(prompts,params)
        if len(outputs)!=len(batch):raise ValueError('Incomplete teacher response batch')
        for (row,draw,path),response,seed in zip(batch,outputs,seeds):
            out=response.outputs[0]; answer=extract_boxed(out.text.rsplit('</think>',1)[-1])
            f.atomic_json(path,dict(example_id=row['example_id'],draw=draw,seed=seed,text=out.text,
                prediction=answer,correct=bool(answer is not None and answers_match(answer,row['answer'])),
                finished=out.finish_reason!='length',tokens=len(out.token_ids),finish_reason=out.finish_reason))
        print(f'[R50 teacher shard{args.shard}] saved{min(start+8,len(jobs))}/{len(jobs)} pending draws',flush=True)


def assemble():
    receipt=f.DATA/'training-manifest.json'
    if receipt.exists():
        for p,h in json.loads(receipt.read_text())['files'].items():
            if f.sha(p)!=h:raise ValueError('Frozen distillation data changed')
        return
    from transformers import AutoTokenizer
    from eaimath.frontier35 import single_sequence_ids
    tok=AutoTokenizer.from_pretrained(f.old.SOURCE,local_files_only=True)
    instruction=f.script('188_eval_week5_budget').INSTRUCTION
    rows=f.read_rows(f.DATA/'pool.jsonl'); teacher=[];canonical=[];rejected=[]
    for row in rows:
        paths=[f.DATA/'teacher-jobs'/(f.old.old.fingerprint(row['example_id'])+f'-{d}.json') for d in range(2)]
        if not all(p.exists() for p in paths):raise ValueError('Teacher jobs incomplete; resume runner')
        chosen=f.choose_teacher([json.loads(p.read_text()) for p in paths])
        if chosen is None:
            rejected.append(row['example_id']);continue
        prompt=single_sequence_ids(tok.apply_chat_template([dict(role='user',content=instruction+'\n\nProblem:\n'+row['problem'])],
            tokenize=True,add_generation_prompt=True,enable_thinking=True))
        bodies=[chosen['text'],row['solution']+'\n</think>\n\\boxed{'+row['answer']+'}']
        encoded=[]
        for body in bodies:
            ids=prompt+tok.encode(body,add_special_tokens=False)+[tok.eos_token_id]
            encoded.append(dict(example_id=row['example_id'],source=row['source'],ids=ids,prompt_length=len(prompt)))
        # Keep every verified long response; the horizon arm intentionally may
        # not train its ending. No fake EOS is appended at the prefix boundary.
        if len(prompt)>=8000:raise ValueError('Training prompt leaves no8k completion')
        teacher.append(encoded[0]);canonical.append(encoded[1])
    counts={s:sum(r['source']==s for r in teacher) for s in ('math','gsm')}
    if len(teacher)<256 or counts['math']<128:
        raise ValueError(f'Insufficient verified teacher yield: {counts}; no silent tiny training run')
    f.write_rows(f.DATA/'teacher_train.jsonl',teacher);f.write_rows(f.DATA/'canonical_train.jsonl',canonical)
    lengths=sorted(len(r['ids']) for r in teacher)
    report=dict(version=f.VERSION,accepted=len(teacher),by_source=counts,rejected=len(rejected),
        tokens=sum(lengths),max_length=max(lengths),over8k=sum(n>8192 for n in lengths),
        over16k=sum(n>16384 for n in lengths),over24k=sum(n>24576 for n in lengths),
        over30k=sum(n>30720 for n in lengths),selection='first completed answer-matching draw; not shortest',
        note='Answer verified, not proof certified. Same questions for canonical and teacher targets. '
             'Tokenized with student tokenizer; no teacher-tokenizer compatibility assumption.',
        files={str(f.DATA/(n+'_train.jsonl')):f.sha(f.DATA/(n+'_train.jsonl')) for n in ('teacher','canonical')})
    f.atomic_json(receipt,report);print(json.dumps(report,indent=2),flush=True)


def audit(args):
    """Measure the proposed teacher against the actual adapted4B source.

    These evaluation outputs are never fed into assemble() or training.
    """
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from eaimath.answers import extract_boxed,answers_match
    import importlib.metadata as md
    model=f.TEACHER if args.audit=='teacher9b' else f.old.SOURCE
    pending=[]
    for panel in ('dev','contest'):
        dest=f.EVIDENCE/'diagnostics'/(args.audit+'_'+panel)
        contract=dict(model=str(model),panel_sha=f.sha(f.DATA/(panel+'.jsonl')),seed=f.SEED,
            max_tokens=32000,vllm=md.version('vllm'),temperature=1.,top_p=.95,top_k=20,
            presence_penalty=1.5,repetition_penalty=1.,dtype='bfloat16',thinking=True)
        path=dest/'contract.json'
        if path.exists() and json.loads(path.read_text())!=contract:raise ValueError('Diagnostic contract changed')
        f.atomic_json(path,contract)
        if not (dest/'summary.json').exists():pending.append((panel,dest,contract))
    if not pending:return
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    llm=LLM(model=str(model),dtype='bfloat16',tensor_parallel_size=1,trust_remote_code=False,
        gpu_memory_utilization=args.gpu_memory_utilization,max_num_seqs=min(8,args.max_num_seqs),
        max_model_len=34000,seed=f.SEED)
    instruction=f.script('188_eval_week5_budget').INSTRUCTION
    for panel,dest,contract in pending:
        rows=f.read_rows(f.DATA/(panel+'.jsonl'));output=dest/'generations.jsonl'
        results=f.read_rows(output) if output.exists() else []
        if [r['example_id'] for r in results]!=[r['example_id'] for r in rows[:len(results)]]:
            raise ValueError('Diagnostic partial response IDs changed')
        for start in range(len(results),len(rows),8):
            batch=rows[start:start+8]
            prompts=[tok.apply_chat_template([dict(role='user',content=instruction+'\n\nProblem:\n'+r['problem'])],
                tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in batch]
            params=[SamplingParams(temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5,
                repetition_penalty=1.,max_tokens=32000,seed=f.SEED) for _ in batch]
            responses=llm.generate(prompts,params)
            if len(responses)!=len(batch):raise ValueError('Incomplete diagnostic batch')
            for row,response in zip(batch,responses):
                out=response.outputs[0];answer=extract_boxed(out.text.rsplit('</think>',1)[-1])
                results.append(dict(example_id=row['example_id'],prediction=answer,expected=row['answer'],
                    correct=bool(answer is not None and answers_match(answer,row['answer'])),
                    text=out.text,tokens=len(out.token_ids),finished=out.finish_reason!='length'))
            f.write_rows(output,results)
        f.atomic_json(dest/'summary.json',dict(n=len(results),correct=sum(r['correct'] for r in results),
            accuracy=sum(r['correct'] for r in results)/len(results),contract=contract,
            note='Uncompressed diagnostic only, not a size-eligible candidate; never used as training data.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assemble',action='store_true')
    p.add_argument('--freeze-contract',action='store_true')
    p.add_argument('--audit',choices=('teacher9b','source4b'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=8)
    a=p.parse_args()
    if not 0<=a.shard<a.shards or not 0<a.gpu_memory_utilization<1:p.error('Invalid shard/memory')
    if a.freeze_contract:freeze_contract(write=True)
    elif a.assemble:assemble()
    elif a.audit:audit(a)
    else:generate(a)
