#!/usr/bin/env python3
"""Fresh natural math, held-out compositions, and verified constraint contrasts."""
import argparse
import json
import re
from collections import Counter
from eaimath.frontier42 import *


def reserve_audit(eligible, exclusion, prep, count=256):
    """Reserve unseen DeepMath confirmation BEFORE selecting dev/training.

    The previous numeric Omni pool had only six unused items on Pandu. This
    deliberately changes source, not overlap thresholds or the sample count.
    """
    pool=[r for r in eligible if 6.5<=r['metadata']['difficulty']<=8.5
          and re.fullmatch(r'-?\d+(?:/\d+)?',r['answer'].strip())]
    audit=[];rejected=Counter()
    for row in prep.balanced(pool,len(pool),4201):
        if exclusion.contains(row['problem']):
            rejected['historical_or_within_audit_overlap']+=1;continue
        audit.append({k:v for k,v in row.items() if k!='solutions'})
        exclusion.add(row['problem'])
        if len(audit)==count:break
    if len(audit)!=count:
        raise RuntimeError(f'Fresh DeepMath audit has {len(audit)}/{count}; numeric pool={len(pool)}, rejections={dict(rejected)}. No exposed-set substitution.')
    return audit,dict(source='DeepMath-103K',difficulty=[6.5,8.5],numeric_answers=True,
        eligible_numeric_pool=len(pool),selected=len(audit),rejected=dict(rejected),
        reason='Configured fresh numeric Omni pool exhausted: Pandu found6/256 before any R42 training.',
        limitation='Same dataset source as training, with disjoint problems; not cross-source transfer or pretraining-clean. Compare same-run controls, not earlier Omni accuracy.')


def prepare():
    manifest=DATA/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if not all(Path(p).is_file() and sha(p)==h for p,h in saved['files'].items()):
            raise RuntimeError('Frozen R42 data changed')
        print('R42 frozen data verified');
        atomic_json(EVIDENCE/'data_population.json',saved)
        return
    from datasets import load_dataset
    from eaimath.model import load_tokenizer
    from eaimath.answers import extract_answer,answers_match
    prep=script('161_prepare_round38');ex=prep.Exclusion();history={}
    for p in sorted(Path('data').rglob('*.jsonl')):
        if DATA in p.parents or p.stat().st_size>100_000_000:continue
        for r in read_rows(p):
            q=r.get('problem') or r.get('question')
            if q:ex.add(q)
        history[str(p)]=sha(p)
    revisions=json.loads(Path('data/r38/source-revisions.json').read_text())
    ds=load_dataset('zwhe99/DeepMath-103K',revision=revisions['zwhe99/DeepMath-103K'],split='train')
    eligible=[]
    for i,r in enumerate(ds):
        if not 5.5<=float(r['difficulty'])<=9.5 or quality_flags(r['question'],str(r['final_answer'])):continue
        eligible.append(dict(example_id=f'deepmath:{i}',problem=r['question'],answer=str(r['final_answer']),
            solutions=[r.get(f'r1_solution_{j}','') for j in (1,2,3)],source='DeepMath-103K',
            metadata=dict(topic=str(r.get('topic','math')),difficulty=float(r['difficulty']))))
    audit,audit_report=reserve_audit(eligible,ex,prep)
    print('[R42 audit] '+json.dumps(audit_report),flush=True)
    tokenizer=load_tokenizer(str(SOURCE));natural=[];dev=[];reject=Counter()
    for r in prep.balanced(eligible,len(eligible),4202):
        if ex.contains(r['problem']):continue
        solutions=[s for s in r['solutions'] if s and answers_match(extract_answer(s),r['answer'])]
        if not solutions:reject['no_verified_answer']+=1;continue
        enc=encoded(tokenizer,{**r,'solutions':solutions})
        if enc['prompt_length']>=1400 or len(enc['ids'])>16384:reject['length']+=1;continue
        if len(dev)<128:dev.append({k:v for k,v in r.items() if k!='solutions'})
        else:natural.append(enc)
        ex.add(r['problem'])
        if len(natural) and len(natural)%256==0:print(f'[R42 data] {len(natural)}/2112 natural solutions',flush=True)
        if len(natural)==2112:break
    if len(natural)!=2112:raise RuntimeError('Insufficient new complete natural solutions')
    constraints=constraint_set(2048,4203);formal_holdout=constraint_set(128,4204,heldout=True)
    # These generators are independent of received math500/AIME failure IDs.
    files={'natural_train.jsonl':natural[64:],'natural_val.jsonl':natural[:64],
        'constraints.jsonl':[encode_constraint(tokenizer,r) for r in constraints],
        'constraint_certificates.jsonl':constraints,'formal_holdout.jsonl':formal_holdout,
        'rollout512.jsonl':[{k:r[k] for k in ('example_id','problem','answer')} for r in natural[64:576]],
        'dev128.jsonl':dev,'audit256.jsonl':audit,'main.jsonl':read_rows('data/r40/main.jsonl')}
    for name,rows in files.items():write_rows(DATA/name,rows)
    population=dict(version=2,revisions=revisions,historical_exclusions=history,audit=audit_report,
        rejected=dict(reject),counts={k:len(v) for k,v in files.items()},
        files={str(DATA/k):sha(DATA/k) for k in files},
        warning='Natural source solutions final-answer verified, not proof-certified. Synthetic steps exactly constructed. DeepMath audit shares source with training, not question IDs/text; may overlap pretraining.')
    atomic_json(manifest,population)
    atomic_json(EVIDENCE/'data_population.json',population)


def assemble(arm=None):
    keys=[f'rollout_{arm}'] if arm else ['rollout_parent_s4205','rollout_parent_s4206','rollout_hidden_s4205']
    sources={k:read_rows(EVIDENCE/k/'generations.jsonl') for k in keys}
    expected=read_rows(DATA/'rollout512.jsonl');indexed={k:{r['example_id']:r for r in rows} for k,rows in sources.items()}
    for k,rows in indexed.items():
        if len(rows)!=512 or set(rows)!={r['example_id'] for r in expected}:raise RuntimeError('Incomplete rollout '+k)
    output=[];selected=Counter();coverage={k:sum(r['correct'] and r['finished'] for r in rs) for k,rs in sources.items()}
    for i,r in enumerate(expected):
        candidates=[(k,indexed[k][r['example_id']]) for k in keys]
        good=[(k,v) for k,v in candidates if v['correct'] and v['finished']]
        # Rotate among successes, not shortest-answer filtering. If none, teacher
        # KL alone on the student's actual prefix; never label its wrong text gold.
        key,row=(good or candidates)[i%len(good or candidates)]
        ids=row['prompt_token_ids']+row['generated_token_ids']
        output.append(dict(example_id=r['example_id'],problem=r['problem'],answer=r['answer'],ids=ids,
            prompt_length=len(row['prompt_token_ids']),ce_ok=bool(row['correct'] and row['finished']),source=key))
        selected[key]+=1
    name=arm or 'initial';write_rows(DATA/f'onpolicy_{name}.jsonl',output)
    base=set(r['example_id'] for r in sources[keys[0]] if r['correct'] and r['finished'])
    report=dict(count=512,selected=dict(selected),correct_counts=coverage,
        verified_success_union=len({r['example_id'] for rs in sources.values() for r in rs if r['correct'] and r['finished']}),
        selected_verified=sum(r['ce_ok'] for r in output),sources={k:sha(EVIDENCE/k/'generations.jsonl') for k in keys},
        selection='Training-only outcome union, rotated correct paths; failed student paths KL only. Two parent samples control sampling diversity.')
    if not arm:
        second={r['example_id'] for r in sources[keys[1]] if r['correct'] and r['finished']}
        other={r['example_id'] for r in sources[keys[2]] if r['correct'] and r['finished']}
        report.update(parent_two_sample_union=len(base|second),parent_hidden_union=len(base|other),hidden_extra_over_two_parent=len(other-(base|second)))
    atomic_json(EVIDENCE/f'rollout_population_{name}.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['data','assemble']);p.add_argument('--arm',choices=A_ARMS);a=p.parse_args()
    prepare() if a.action=='data' else assemble(a.arm)
