#!/usr/bin/env python3
"""Later exact-prefix teacher retries and complete-trajectory matched supervision."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from eaimath.frontier39 import *


def generate(args):
    from vllm import LLM
    from eaimath.answers import answers_match, extract_answer
    from eaimath.model import load_tokenizer
    from eaimath.vllm_backend import build_sampling_params
    rows = read_rows(OLD/'student_rollouts/generations.jsonl')
    failures = [r for r in rows if not(r['correct'] and r['finished'])][args.shard::args.shards]
    directory = EVIDENCE/'repairs'
    directory.mkdir(parents=True,exist_ok=True)
    pending = [(r,seed) for r in failures for seed in (3905,3906)
               if not(directory/f"{r['example_id'].replace(':','_')}_s{seed}.json").exists()]
    if not pending:
        return
    tokenizer = load_tokenizer(str(SOURCE))
    keep = json.loads(Path(str(XGDN)+'.keep_ids.json').read_text())
    llm = LLM(model=str(SOURCE),dtype='bfloat16',gpu_memory_utilization=.92,
              max_model_len=49152,max_num_seqs=16,trust_remote_code=True,seed=3905)
    for seed in (3905,3906):
        batch = [r for r,s in pending if s==seed]
        params = build_sampling_params(max_new_tokens=32768,temperature=1.,top_p=1.,top_k=-1,
            presence_penalty=0.,repetition_penalty=1.,seed=seed,allowed_token_ids=keep,
            stop_token_ids=(248044,248046))
        for start in range(0,len(batch),4):
            requests, meta = [], []
            current = batch[start:start+4]
            for row in current:
                prompt,generated = row['prompt_token_ids'],row['generated_token_ids']
                if not prompt or generated is None:
                    raise RuntimeError('R38 exact token IDs are required for repair')
                for cut in (0,2048,4096):
                    if cut and len(generated)<cut+128:
                        continue
                    prefix = prompt+generated[:cut]
                    if len(prefix)+32768 > 49152:
                        continue
                    requests.append({'prompt_token_ids':prefix})
                    meta.append((row,cut,prefix))
            results = {r['example_id']:[] for r in current}
            outputs = llm.generate(requests,params) if requests else []
            for output,(row,cut,prefix) in zip(outputs,meta):
                completion = output.outputs[0]
                text = tokenizer.decode(prefix[len(row['prompt_token_ids']):],skip_special_tokens=False)+completion.text
                results[row['example_id']].append({'seed':seed,'cut':cut,'prefix_ids':prefix,
                    'continuation_ids':list(completion.token_ids),'response':completion.text,
                    'correct':answers_match(extract_answer(text),row['gold']),
                    'finished':completion.finish_reason!='length',
                    'box_backspace_flag':'\x08oxed' in text,'verifier':'unchanged answers.py'})
            for row in current:
                atomic_json(directory/f"{row['example_id'].replace(':','_')}_s{seed}.json",
                    {'example_id':row['example_id'],'attempts':results[row['example_id']]})
            print(f'[R39 repairs] seed{seed} shard{args.shard}: {min(start+4,len(batch))}/{len(batch)}',flush=True)


def assemble():
    keep = set(json.loads(Path(str(XGDN)+'.keep_ids.json').read_text()))
    attempts, by_cut = {}, Counter()
    paths = sorted((OLD/'repairs').glob('shard*/*.json'))+sorted((EVIDENCE/'repairs').glob('*.json'))
    for path in paths:
        item = json.loads(path.read_text())
        for a in item['attempts']:
            cut = a['cut']
            by_cut[f'cut{cut}_attempted'] += 1
            by_cut[f'cut{cut}_correct_finished'] += bool(a['correct'] and a['finished'])
            attempts.setdefault(item['example_id'],[]).append(a)
    pairs, rejected = [],Counter()
    for example_id,values in attempts.items():
        eligible = []
        for a in values:
            if not(a['correct'] and a['finished']):
                rejected['not_verified_finished'] += 1
                continue
            record = supervision(a['prefix_ids'],a['continuation_ids'],keep)
            if record is None:
                rejected['over_16k_or_under_128_usable_labels'] += 1
                continue
            eligible.append((a,record))
        full = [x for x in eligible if x[0]['cut']==0]
        repairs = [x for x in eligible if x[0]['cut']>0]
        if not full or not repairs:
            rejected['problem_missing_matched_side'] += 1
            continue
        f = min(full,key=lambda x:len(x[1]['ids']))
        # Prefer the later tested intervention; no access to eval labels.
        r = min(repairs,key=lambda x:(-x[0]['cut'],len(x[1]['ids'])))
        count = min(len(f[1]['targets']),len(r[1]['targets']))
        matched = []
        for a,_ in (f,r):
            record = supervision(a['prefix_ids'],a['continuation_ids'],keep,count)
            record.update(example_id=example_id,region='repair',cut=a['cut'])
            matched.append(record)
        pairs.append(matched)
    pairs.sort(key=lambda p:hashlib.sha256(p[0]['example_id'].encode()).hexdigest())
    anchors = []
    for row in read_rows(OLD/'student_rollouts/generations.jsonl'):
        if row['correct'] and row['finished']:
            record = supervision(row['prompt_token_ids'],row['generated_token_ids'],keep)
            if record:
                record.update(example_id=row['example_id'],region='anchor',cut=0)
                anchors.append(record)
    anchors.sort(key=lambda p:hashlib.sha256(p['example_id'].encode()).hexdigest())
    anchors = anchors[:576]
    if len(anchors)<320:
        raise RuntimeError(f'Only {len(anchors)} complete <=16k anchors; need320; do not fabricate a training population')
    valn = min(max(4,len(pairs)//8),len(pairs))
    for i,arm in enumerate(B_ARMS):
        records = [p[i] for p in pairs]
        write_rows(DATA/f'b_{arm}_train.jsonl',records[valn:]+anchors[64:])
        write_rows(DATA/f'b_{arm}_val.jsonl',records[:valn]+anchors[:64])
    report = {'matched_pairs':len(pairs),'matched_train':len(pairs)-valn,'matched_val':valn,
        'anchor_train':len(anchors)-64,'anchor_val':64,'cut_yield':dict(by_cut),'rejections':dict(rejected),
        'repair_contrast_enabled':len(pairs)>=32,'adequately_populated_repair_test':len(pairs)>=128,
        'note':'Both arms have identical problem IDs and label counts. Train full arm with anchors even if repair contrast disabled; <128 pairs is explicitly exploratory, not evidence of saturation. Historical R38 thresholds unchanged.'}
    atomic_json(EVIDENCE/'repair-yield.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['generate','assemble'])
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    generate(args) if args.mode=='generate' else assemble()
