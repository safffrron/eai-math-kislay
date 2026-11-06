#!/usr/bin/env python3
"""CPU-only freeze of hard teacher data, HMMT panels and retained parents."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from eaimath import frontier51 as f

REPOS=('nvidia/OpenMathReasoning','martheballon/Omni-MATH-2',
       'MathArena/hmmt_feb_2025','MathArena/hmmt_feb_2026','MathArena/hmmt_nov_2025')


def setup():
    from eaimath.additive51 import upstream,smoke
    upstream(install=True);smoke()
    from eaimath import block51,pv51
    block51.upstream(install=True);block51.smoke();pv51.smoke()
    f.old.old.old.resolve_safetensor_files(f.SOURCE)
    for name,path in f.parents().items():
        if not (path/'model.safetensors').is_file():raise FileNotFoundError(str(path/'model.safetensors'))
    subprocess.run([sys.executable,'scripts/276_smoke_round51.py'],check=True)
    f.atomic_json(Path('.work/r51/setup-pass.json'),f.code_identity())
    print('R51 setup PASS: existing packages unchanged; tiny native tests, NOT full4B CUDA capacity certification.',flush=True)


def bind_parents(a=None,b=None):
    path=f.DATA/'parents.json'
    if path.exists() and a is None and b is None:return
    if (any((f.ROOT/'learning').glob('*/contract.json')) or any((f.ROOT/'additive').glob('*/contract.json'))
            or any((f.ROOT/'blocks').glob('*/contract.json'))
            or any((f.EVIDENCE).glob('*_s*/contract.json'))):
        raise ValueError('R51 already started: cannot rebase a frozen experiment')
    values=f.parents().copy()
    for name,value in (('a_parent',a),('b_parent',b)):
        if value:values[name]=Path(value)
    result={}
    from eaimath.week5_container import CEILINGS
    for name,p in values.items():
        charged=sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and '.cache' not in x.parts)
        if charged>CEILINGS[10 if name[0]=='a' else 20]:raise ValueError('Oversize parent: '+str(p))
        result[name]=dict(path=str(p),sha256=f.sha(p/'model.safetensors'),charged_bytes=charged)
    f.atomic_json(path,result)
    print('[R51] parents frozen: '+str({n:v['path'] for n,v in result.items()}),flush=True)


def historical_questions():
    """Cache question text, not huge reasoning output; never write older data."""
    unique=set();inputs={};root=f.DATA/'.history';root.mkdir(parents=True,exist_ok=True)
    files=[p for p in sorted(Path('data').rglob('*.jsonl')) if not p.is_relative_to(f.DATA)]
    for i,p in enumerate(files,1):
        s=p.stat();identity=dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
        cache=root/(hashlib.sha256(str(p.resolve()).encode()).hexdigest()+'.json')
        saved=json.loads(cache.read_text()) if cache.exists() else None
        if not saved or saved['identity']!=identity:
            questions=set();h=hashlib.sha256()
            with p.open('rb') as handle:
                for line in handle:
                    h.update(line)
                    if not line.strip():continue
                    row=json.loads(line)
                    q=row.get('problem') or row.get('question')
                    if q:questions.add(str(q))
            saved=dict(identity=identity,sha256=h.hexdigest(),questions=sorted(questions))
            f.atomic_json(cache,saved)
        unique.update(saved['questions']);inputs[str(p)]=saved['sha256']
        if i%50==0 or i==len(files):print(f'[R51 CPU] historical question snapshots {i}/{len(files)}',flush=True)
    return unique,inputs


def teacher_record(raw):
    from eaimath.answers import extract_boxed,answers_match
    problem=str(raw.get('problem','')).strip();answer=str(raw.get('expected_answer','')).strip()
    solution=str(raw.get('generated_solution','')).strip()
    source=str(raw.get('problem_source',''))
    if (raw.get('inference_mode')!='cot' or raw.get('problem_type')!='has_answer_extracted'
            or source not in ('aops_c4_high_school_math','aops_c6_high_school_olympiads')):
        return None,'not_answered_highschool_cot'
    if raw.get('generation_model') not in ('DeepSeek-R1','QwQ-32B'):
        return None,'unexpected_teacher'
    if re.search(r'\[asy\]|<image|diagram|figure|\bprove\b|show that|\bHMMT\b',problem,re.I):
        return None,'proof_visual_or_hmmt_reference'
    if not problem or not answer or '</think>' not in solution:return None,'missing_final'
    if not answers_match(extract_boxed(solution.rsplit('</think>',1)[-1]),answer):return None,'answer_mismatch'
    try:rate=float(raw['pass_rate_72b_tir'])
    except (ValueError,TypeError,KeyError):return None,'unknown_difficulty'
    if not 0<=rate<=1:return None,'bad_difficulty'
    solution=re.sub(r'^\s*<think>\s*','',solution)
    ident=hashlib.sha256(problem.encode()).hexdigest()
    return dict(example_id='omr:'+ident,problem=problem,answer=answer,solution=solution,
        source='OpenMathReasoning',teacher=str(raw.get('generation_model','')),
        original_source=source,pass_rate_72b_tir=rate),None


def encode(tokenizer,row):
    from eaimath.frontier35 import single_sequence_ids
    instruction=f.script('188_eval_week5_budget').INSTRUCTION
    prompt=single_sequence_ids(tokenizer.apply_chat_template([dict(role='user',content=instruction+'\n\nProblem:\n'+row['problem'])],
        tokenize=True,add_generation_prompt=True,enable_thinking=True))
    ids=prompt+tokenizer.encode(row['solution'],add_special_tokens=False)+[tokenizer.eos_token_id]
    # Retain complete <=30k demonstrations. Training prefixes may truncate, but
    # no fabricated EOS/final answer is appended at those truncated boundaries.
    if len(prompt)>2048 or not 512<=len(ids)<=30720:return None
    return {**{k:v for k,v in row.items() if k!='solution'},'ids':ids,'prompt_length':len(prompt)}


def prepare_data():
    manifest=f.DATA/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        for path,digest in saved['files'].items():
            if f.sha(path)!=digest:raise ValueError('Frozen data changed: '+path)
        print('[R51 CPU] frozen data reused, no network or rescan',flush=True);return
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    revpath=f.DATA/'source-revisions.json'
    if not revpath.exists():f.atomic_json(revpath,{r:HfApi().dataset_info(r).sha for r in REPOS})
    revisions=json.loads(revpath.read_text())
    historical,inputs=historical_questions()
    exclusion=f.script('161_prepare_round38').Exclusion()
    for q in sorted(historical):exclusion.add(q)
    panels={'hmmt_dev':[],'hmmt_nov':[]}
    for repo in REPOS[2:]:
        rows=load_dataset(repo,split='train',revision=revisions[repo])
        panel='hmmt_nov' if 'nov' in repo else 'hmmt_dev'
        for i,r in enumerate(rows):
            row=dict(example_id=repo+':'+str(r.get('problem_idx',i)),problem=r['problem'],answer=str(r['answer']),
                source=repo,topics=r.get('problem_type',[]),exposed_in_history=exclusion.contains(r['problem']))
            panels[panel].append(row)
        for r in rows:exclusion.add(r['problem'])
    if len(panels['hmmt_dev'])!=63 or len(panels['hmmt_nov'])!=30:
        raise ValueError('HMMT editions changed cardinality; inspect pinned sources')
    # Reserve a different-source hard audit before training-data selection.
    omni=load_dataset(REPOS[1],split='train',revision=revisions[REPOS[1]])
    pool=[]
    for r in omni:
        if r.get('tags') or re.search(r'aime|hmmt|math.?500',str(r.get('source','')),re.I):continue
        if float(r['difficulty'])<5 or exclusion.contains(r['problem']):continue
        if re.search(r'\[asy\]|diagram|figure|\bprove\b',r['problem'],re.I):continue
        pool.append(dict(example_id='omni2:'+str(r['id']),problem=r['problem'],answer=str(r['answer']),source=REPOS[1],
            difficulty=float(r['difficulty']),topic=str(r['domain'])))
    random.Random(f.TRAIN_SEED).shuffle(pool);transfer=[]
    for r in pool:
        if exclusion.contains(r['problem']):continue
        exclusion.add(r['problem']);transfer.append(r)
        if len(transfer)==128:break
    if len(transfer)!=128:raise ValueError('Need128 unseen hard transfer questions; no exposed replacements')
    panels['transfer']=transfer
    for name,rows in panels.items():f.write_rows(f.DATA/(name+'.jsonl'),rows)
    # Pin and resume streaming before downloading the multi-million-row corpus.
    # Accepted rows persist every32 additions; iteration skips previously read
    # records on resume. No full corpus is materialized on disk.
    selected_path=f.DATA/'selection.json'
    saved=json.loads(selected_path.read_text()) if selected_path.exists() else dict(next_index=0,rows=[],reject={})
    selected=saved['rows'];rejections=Counter(saved['reject'])
    for r in selected:exclusion.add(r['problem'])
    tokenizer=AutoTokenizer.from_pretrained(f.SOURCE,local_files_only=True)
    quotas={'hard':1200,'medium':400};counts=Counter('hard' if r['pass_rate_72b_tir']<=.5 else 'medium' for r in selected)
    stream=load_dataset(REPOS[0],split='cot',revision=revisions[REPOS[0]],streaming=True)
    stream=stream.shuffle(seed=f.TRAIN_SEED,buffer_size=2048).skip(saved['next_index'])
    last_index=saved['next_index']
    def save():f.atomic_json(selected_path,dict(next_index=last_index,rows=selected,reject=dict(rejections)))
    for i,raw in enumerate(stream,start=saved['next_index']):
        if all(counts[k]>=quotas[k] for k in quotas):break
        last_index=i+1
        row,reason=teacher_record(raw)
        if row is None:rejections[reason]+=1
        else:
            group='hard' if row['pass_rate_72b_tir']<=.5 else 'medium'
            if counts[group]>=quotas[group]:rejections['quota_full']+=1
            elif exclusion.contains(row['problem']):rejections['exact_or_near_overlap']+=1
            else:
                encoded=encode(tokenizer,row)
                if encoded is None:rejections['length']+=1
                else:
                    selected.append(encoded);exclusion.add(row['problem']);counts[group]+=1
                    if len(selected)%32==0:save();print(f'[R51 CPU] accepted{len(selected)}/1600; scanned{last_index}; {dict(counts)}',flush=True)
        if last_index%2000==0:save()
        if last_index>=200000:break
    save()
    if not all(counts[k]>=quotas[k] for k in quotas):raise ValueError(f'Insufficient eligible teacher data after{last_index}: {dict(counts)}. No silent smaller run.')
    random.Random(f.TRAIN_SEED).shuffle(selected)
    # Stratified validation64; 1536 training examples =384updates x4sequences.
    train=[];validation=[];val_counts=Counter()
    for r in selected:
        group='hard' if r['pass_rate_72b_tir']<=.5 else 'medium'
        if val_counts[group]<(48 if group=='hard' else 16):validation.append(r);val_counts[group]+=1
        else:train.append(r)
    f.write_rows(f.DATA/'train.jsonl',train);f.write_rows(f.DATA/'validation.jsonl',validation)
    files=[f.DATA/(p+'.jsonl') for p in (*f.PANELS,'train','validation')]
    lengths=sorted(len(r['ids'])-r['prompt_length'] for r in train)
    f.atomic_json(manifest,dict(version=f.VERSION,revisions=revisions,files={str(p):f.sha(p) for p in files},
        historical_inputs=inputs,train=len(train),validation=len(validation),reject=dict(rejections),
        teachers=dict(Counter(r['teacher'] for r in train)),completion_tokens=sum(lengths),
        lengths=dict(min=min(lengths),median=lengths[len(lengths)//2],max=max(lengths)),
        hygiene='Exact/5-token-shingle70%containment against historical questions and all reserved panels; heuristic, not semantic/pretraining-clean.',
        verification='Final answer matches upstream expected_answer; NOT proof verification. pass_rate_72b_tir is only a difficulty proxy.',
        selection='HMMT Feb2025/Feb2026 development; Nov2025 and independent hard Omni128 for confirmation only.'))


def prewarm():
    for name,path in f.parents().items():
        digest=f.sha(path/'model.safetensors')[:12]
        f.restorer().ready('parent_'+digest,path)
    print('[R51 CPU] two shared BF16 parents ready (~17GiB); no GPU allocated',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('setup','cpu','parents','data','prewarm'))
    p.add_argument('--a');p.add_argument('--b');p.add_argument('--prewarm',action='store_true');args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import fcntl
    lockpath=Path('.work/r51/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R51 already active; do not change its frozen inputs')
        if args.action=='setup':setup()
        elif args.action=='parents':bind_parents(args.a,args.b)
        else:
            bind_parents()
            if args.action in ('cpu','data'):prepare_data()
            if args.action=='prewarm' or args.prewarm:prewarm()
