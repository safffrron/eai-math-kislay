#!/usr/bin/env python3
"""Freeze R45 inputs, mine verified repair pairs and build physical diagnostics."""
import argparse
from collections import Counter
import json
import os
import random
import tempfile
from pathlib import Path

from eaimath import frontier45 as f
from eaimath.frontier35 import single_sequence_ids
from eaimath.frontier39 import script


def source():
    from huggingface_hub import HfApi, snapshot_download
    from eaimath.frontier36 import resolve_safetensor_files
    receipt = f.EVIDENCE/'original_source.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        resolve_safetensor_files(record['path'])
        return
    pin = f.EVIDENCE/'original_revision.json'
    if not pin.exists():
        f.atomic_json(pin, dict(repo=f.ORIGINAL_ID, revision=HfApi().model_info(f.ORIGINAL_ID).sha))
    revision = json.loads(pin.read_text())['revision']
    path = snapshot_download(f.ORIGINAL_ID, revision=revision,
        allow_patterns=['*.json', '*.safetensors', '*.jinja', 'merges.txt', 'vocab.txt', 'tokenizer.model'])
    resolve_safetensor_files(path)
    f.atomic_json(receipt, dict(repo=f.ORIGINAL_ID, revision=revision, path=path,
        note='Research download only; cached immutable revision. No submitted repository is modified.'))


def data():
    from transformers import AutoTokenizer
    from eaimath.answers import extract_answer, answers_match
    receipt = f.DATA/'manifest.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if any(not Path(p).exists() or f.sha(p) != h for p,h in record['files'].items()):
            raise ValueError('Frozen R45 data changed')
        return
    tokenizer = AutoTokenizer.from_pretrained(f.SOURCE, local_files_only=True)
    raw = f.read_rows('data/r42/natural_train.jsonl')
    random.Random(f.SEED).shuffle(raw)
    train = []
    for row in raw:
        if len(row['ids']) > 8192 or row['prompt_length'] >= 1400:
            continue
        answer = extract_answer(tokenizer.decode(row['ids'][row['prompt_length']:], skip_special_tokens=True))
        if answer is not None and answers_match(answer, row['answer']):
            train.append(row)
        if len(train) == 1024:
            break
    if len(train) < 512:
        raise ValueError(f'Need >=512 answer-verified complete references; found {len(train)}')
    val = f.read_rows('data/r42/natural_val.jsonl')
    if len(val) < 64:
        raise ValueError('Expected retained64 validation problems')
    files = {'reference.jsonl':train, 'validation.jsonl':val[:16],
             'rollout.jsonl':[{k:r[k] for k in ('example_id','problem','answer')} for r in train]}
    for name in ('dev','main','gsm','contest'):
        files[name+'.jsonl'] = f.read_rows(f'data/r44/{name}.jsonl')
    files['dev.jsonl'] += [{k:r[k] for k in ('example_id','problem','answer')} for r in val[16:64]]
    ids = {r['example_id'] for r in train}; texts = {f.normalize(r['problem']) for r in train}
    if len(ids) != len(train) or len(texts) != len(train):
        raise ValueError('Duplicate training problem')
    for key in ('validation','dev','main','gsm','contest'):
        panel = files[key+'.jsonl']
        if len({r['example_id'] for r in panel}) != len(panel):
            raise ValueError('Duplicate evaluation ID: '+key)
        if ids & {r['example_id'] for r in panel} or texts & {f.normalize(r['problem']) for r in panel}:
            raise ValueError('Training/evaluation overlap: '+key)
    for name, rows in files.items():
        f.write_rows(f.DATA/name, rows)
    f.atomic_json(receipt, dict(seed=f.SEED, counts={k:len(v) for k,v in files.items()},
        files={str(f.DATA/k):f.sha(f.DATA/k) for k in files},
        note='Reused DeepMath training pool, not new unseen problems. Source answer-verified, not proof-certified. '
             'Dev176 combines exposed dev128 and48 previously reserved natural validation questions; '
             'first16 reserved for validation. Raw GSM labels unchanged.'))


def mine(band):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(f.SOURCE, local_files_only=True)
    refs = f.read_rows(f.DATA/'reference.jsonl')
    paths = [f.EVIDENCE/f'rollout_{band}_s{seed}'/'generations.jsonl' for seed in (4501,4502)]
    outputs = [r for p in paths for r in f.read_rows(p)]
    for p in paths:
        rows = f.read_rows(p)
        if len(rows) != len(refs) or {r['example_id'] for r in rows} != {r['example_id'] for r in refs}:
            raise ValueError('Incomplete training rollout: '+str(p))
    pairs, report = f.select_repairs(refs, outputs)
    rows = []
    instruction = script('188_eval_week5_budget').INSTRUCTION
    for pair in pairs:
        ref, wrong = pair['reference'], pair['rollout']
        witness = tokenizer.decode(ref['ids'][ref['prompt_length']:], skip_special_tokens=True)
        teacher_prompt = single_sequence_ids(tokenizer.apply_chat_template([
            dict(role='system',content='Training-only mathematical reference. The worked solution below has an '
                 'answer matching the source label, but its steps may still need checking. Use it to correct '
                 'mistakes in the ongoing reasoning; do not blindly continue an incorrect derivation.\n'+witness),
            dict(role='user',content=instruction+'\n\nProblem:\n'+ref['problem'].strip())],
            tokenize=True,add_generation_prompt=True,enable_thinking=True))
        rows.append(dict(example_id=ref['example_id'],reference=ref,wrong=wrong,teacher_prompt=teacher_prompt))
    # Correct student solutions are preservation anchors, NOT wrong-answer CE.
    anchors = {}
    for row in outputs:
        ids = row['prompt_token_ids'] + row['generated_token_ids']
        if row['correct'] and row['finished'] and len(ids) <= f.CONTEXT:
            key = row['example_id']
            if key not in anchors or len(ids)<len(anchors[key]['ids']):
                anchors[key] = dict(example_id=key,ids=ids,prompt_length=len(row['prompt_token_ids']))
    if not anchors:
        anchors = {r['example_id']:r for r in refs}
    f.write_rows(f.DATA/f'repair_{band}.jsonl',rows)
    f.write_rows(f.DATA/f'anchors_{band}.jsonl',list(anchors.values()))
    report.update(status='READY' if len(rows)>=f.MIN_REPAIRS else 'INSUFFICIENT_DISTINCT_FAILURES',
        minimum=f.MIN_REPAIRS,anchors=len(anchors),
        failures_beyond16k=sum(len(r['wrong']['prompt_token_ids'])+len(r['wrong']['generated_token_ids'])>f.CONTEXT for r in rows),
        max_teacher_context=max((len(r['teacher_prompt'])+min(len(r['wrong']['generated_token_ids']),
            f.CONTEXT-len(r['wrong']['prompt_token_ids'])) for r in rows),default=0),
        input_sha256={str(p):f.sha(p) for p in paths},
        note='Witness from answer-verified source, not necessarily successful same-student rollout. '
             'No wrong-token CE. >16k suffixes remain untrained and explicitly counted.')
    f.atomic_json(f.EVIDENCE/f'mining_{band}.json',report)
    print(json.dumps(report,indent=2),flush=True)


def source_tensor(name, original=False):
    from safetensors import safe_open
    from eaimath.frontier36 import resolve_safetensor_files
    for path in resolve_safetensor_files(f.original_path() if original else f.SOURCE):
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            if name in handle.keys():
                return handle.get_tensor(name)
    raise ValueError('Missing source tensor: '+name)


def write_package(name,payload,assets,target):
    from eaimath.week5_container import write_container
    dest=f.ROOT/'packages'/name;dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=target,candidate=name)
        if name==f.DIAGNOSTIC:
            report['status']='INELIGIBLE_CAUSAL_DIAGNOSTIC'
        f.atomic_json(f.EVIDENCE/f'package_{name}.json',report)
        os.rename(ready,dest)
    print(json.dumps(report,indent=2),flush=True)


def build(name):
    import torch
    from eaimath.week5_container import read_container
    from eaimath.pack import pack_tensor
    torch.set_num_threads(8)
    if f.package_path(name).exists():
        report=json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
        if f.sha(f.package_path(name))!=report['sha256']:raise ValueError('Package changed')
        return
    if name=='c_original6':
        from safetensors import safe_open
        from eaimath.frontier36 import resolve_safetensor_files
        state={}
        for path in resolve_safetensor_files(f.original_path()):
            with safe_open(str(path),framework='pt',device='cpu') as handle:
                for key in handle.keys():
                    if key.startswith('model.language_model.') or key=='lm_head.weight':
                        tensor=handle.get_tensor(key)
                        state[key]=pack_tensor(tensor,bits=6 if tensor.ndim==2 else 16,group_size=128)
                        if len(state)%50==0:print(f'[R45 C6] {len(state)} tensors',flush=True)
        payload=dict(state_dict=state,aliases={} if 'lm_head.weight' in state else
                     {'lm_head.weight':'model.language_model.embed_tokens.weight'},method='original-qwen-full-vocab6')
        assets=script('183_prepare_week5_candidates').runtime_assets(f.original_path())
        write_package(name,payload,assets,40);return
    source=f.R44_B if name.startswith('b_scale') else f.PARENTS['b']
    payload,assets,_=read_container(source.parent)
    state=f.entries(payload)
    if name.startswith('b_scale'):
        alpha=.25 if name=='b_scale25' else .5
        count=0
        for key,entry in state.items():
            if entry['kind']=='centroid_residual':
                state[key]={**entry,'left':(entry['left'].float()*alpha).bfloat16()};count+=1
        if count!=200:raise ValueError(f'Expected200 R44 outer residuals, found{count}')
        payload['r45_scaled_outer_residual']=alpha
    else:
        key='model.language_model.embed_tokens.weight'
        if payload['aliases'].get('lm_head.weight')!=key:
            raise ValueError('Embedding diagnostic requires the tied head contract')
        embed=source_tensor(key)
        if name==f.DIAGNOSTIC:
            state[key]=dict(kind='raw',data=embed)
            payload.pop('input_embedding_extension',None)
        elif name=='b_token_rows':
            # Select strictly by independent TRAINING token frequency, never test mistakes.
            counts=Counter(t for r in f.read_rows(f.DATA/'reference.jsonl') for t in r['ids'])
            entry=state[key]
            kept=payload.get('keep_ids') if entry['kind']=='selected_embeddings' else entry.get('row_ids')
            if kept is None:raise ValueError('No selected embedding-row map')
            excluded=set(kept.tolist())
            old=payload.get('input_embedding_extension')
            existing=[] if old is None else old['entry']['row_ids'].tolist()
            excluded.update(existing)
            new=[t for t,_ in counts.most_common() if t not in excluded and t<embed.shape[0]][:1536]
            ids=torch.tensor(sorted(existing+new),dtype=torch.int64)
            payload['input_embedding_extension']=dict(target=key,entry=dict(kind='raw_rows',
                row_ids=ids,data=embed.index_select(0,ids).bfloat16()))
            f.atomic_json(f.EVIDENCE/'token_rows.json',dict(new_rows=len(new),total_rows=len(ids),
                tensor_bytes=len(ids)*(8+2*embed.shape[1]),selection='training-token frequency only',
                affects='tied input embeddings AND output head; not just input'))
        else:raise ValueError(name)
    write_package(name,payload,assets,20)


def restore(name):
    from eaimath.week5_restore import reconstruct
    dest=f.ROOT/'restores'/name
    if dest.exists():return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-',dir=dest.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=reconstruct(f.package_path(name).parent,ready,allow_oversized_research=name==f.DIAGNOSTIC)
        f.atomic_json(ready/'r45-restore.json',report);os.rename(ready,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('source','data','mine','build','restore'));p.add_argument('name',nargs='?')
    a=p.parse_args()
    if a.action in ('source','data'):globals()[a.action]()
    else:globals()[a.action](a.name)
