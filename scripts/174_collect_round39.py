#!/usr/bin/env python3
"""Actual physical costs, learning curves, paired flips, and raw failure excerpts."""
import json
from collections import Counter
from eaimath.frontier39 import *


def summarize(rows):
    n=len(rows)
    wrong=[r for r in rows if not r['correct']]
    category=lambda r:'budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong'
    return {'n':n,'correct':sum(bool(r['correct']) for r in rows),
        'accuracy':sum(bool(r['correct']) for r in rows)/n,
        'parse':sum(r.get('predicted') is not None for r in rows)/n,
        'trunc':sum(not r['finished'] for r in rows)/n,
        'mean_tokens':sum(r['num_generated_tokens'] for r in rows)/n,
        'wrong_taxonomy':dict(Counter(category(r) for r in wrong)),
        'correct_truncated':sum(bool(r['correct']) and not r['finished'] for r in rows)}


def main():
    lines=['ROUND 39 EVIDENCE','design: four continued A representations + matched complete-solution/later-prefix B learning',
           'Headline scorer unchanged. New numeric-only Omni audit is narrower than R38 Omni; compare same-run controls.']
    evidence={}
    for name in ('repair-yield.json','nomination.json',*(f'a_{a}_training.json' for a in A_ARMS),
                 *(f'b_{a}_training.json' for a in B_ARMS),*(f'physical_b_{a}.json' for a in B_ARMS)):
        p=EVIDENCE/name
        if p.exists():
            report=json.loads(p.read_text())
            evidence[name]=report
            lines += ['',name,json.dumps(report,indent=2)]
    raw={}
    problems={r['example_id']:r['problem'] for p in DATA.glob('*.jsonl') for r in read_rows(p) if 'problem' in r}
    failures={}
    lines += ['',f"{'candidate':38} {'n':>5} {'acc':>7} {'parse':>7} {'trunc':>7} {'tokens':>9}"]
    for p in sorted(EVIDENCE.glob('*/generations.jsonl')):
        name=p.parent.name
        rows=read_rows(p)
        if not rows:
            continue
        raw[name]={r['example_id']:r for r in rows}
        summary=summarize(rows)
        evidence[name]=summary
        lines.append(f"{name:38} {summary['n']:5} {summary['accuracy']:7.3f} {summary['parse']:7.3f} {summary['trunc']:7.3f} {summary['mean_tokens']:9.0f}")
        examples=[]
        for category in ('budget_exhausted','finished_wrong','unparsed'):
            eligible=[r for r in rows if not r['correct'] and
                ('budget_exhausted' if not r['finished'] else 'unparsed' if r.get('predicted') is None else 'finished_wrong')==category]
            for r in eligible[:4]:
                examples.append({'example_id':r['example_id'],'category':category,'problem':problems.get(r['example_id']),
                    'gold':r['gold'],'predicted':r.get('predicted'),'tokens':r['num_generated_tokens'],
                    'response_head':r['response'][:1600],'response_tail':r['response'][-3200:]})
        failures[name]={'taxonomy':summary['wrong_taxonomy'],'examples':examples,
            'warning':'Selected wrong responses, not a random sample. Taxonomy is termination-based, not proof of mathematical cause.'}
    lines += ['','PAIRED FLIPS (same question IDs, seed, policy)']
    pairs=[]
    for seed in (3910,3920):
        for band in ('a','b'):
            pairs.append((f'{band}_nominee_audit_s{seed}',f'{band}_reference_audit_s{seed}'))
    pairs.append(('b_nominee_qwen','b_reference_qwen'))
    for a in A_ARMS:
        pairs += [(f'a_{a}_{s}',f'a_parent_{s}') for s in ('gate','dev')]
    for a in B_ARMS:
        pairs += [(f'b_{a}_{s}',f'b_x_gdn_{s}') for s in ('gate','dev','main')]
    for new,reference in pairs:
        if new not in raw or reference not in raw:
            continue
        x,y=raw[new],raw[reference]
        assert set(x)==set(y),'incomplete paired populations'
        lost=[i for i in x if y[i]['correct'] and not x[i]['correct']]
        won=[i for i in x if x[i]['correct'] and not y[i]['correct']]
        evidence[new]['paired']={'reference':reference,'lost':len(lost),'won':len(won),'lost_ids':lost,'won_ids':won}
        lines.append(f'{new}: reference-only={len(lost)}; new-only={len(won)}; net={len(won)-len(lost)}')
    audit=json.loads((EVIDENCE/'verifier-audit.json').read_text())
    evidence['prior_scorer_audit']={k:{x:v[x] for x in ('n','original_correct','flags')} for k,v in audit['runs'].items()}
    lines += ['','R38 VERIFIER AUDIT (flags, not corrected scores)',json.dumps(evidence['prior_scorer_audit'],indent=2),
              '',f'Failure examples: {EVIDENCE / "failure-examples.json"}',
              'Full trajectories and IDs retained. Read mathematical failures before choosing a next mechanism.']
    atomic_json(EVIDENCE/'evidence.json',evidence)
    atomic_json(EVIDENCE/'failure-examples.json',failures)
    text='\n'.join(lines)+'\n'
    (EVIDENCE/'final-evidence.txt').write_text(text)
    print(text)


if __name__=='__main__':
    main()
