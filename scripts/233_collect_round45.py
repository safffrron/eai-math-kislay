#!/usr/bin/env python3
"""Collect paired accuracy, training curves, physical bytes and raw failure excerpts."""
import json
from pathlib import Path
from eaimath import frontier45 as f


def paired(new,old):
    a={r['example_id']:r for r in new};b={r['example_id']:r for r in old}
    if a.keys()!=b.keys():raise ValueError('Paired populations differ')
    wins=[k for k in a if a[k]['correct'] and not b[k]['correct']]
    losses=[k for k in a if b[k]['correct'] and not a[k]['correct']]
    return dict(n=len(a),wins=len(wins),losses=len(losses),net=len(wins)-len(losses),
                win_ids=wins,loss_ids=losses)


def main():
    runs={p.parent.name:json.loads(p.read_text()) for p in sorted(f.EVIDENCE.glob('*/summary.json'))}
    metadata={p.stem:json.loads(p.read_text()) for pattern in ('package_*.json','train_*.json','mining_*.json')
              for p in sorted(f.EVIDENCE.glob(pattern))}
    for name in ('nomination','lexical_decision','original_source','token_rows'):
        p=f.EVIDENCE/(name+'.json')
        if p.exists():metadata[name]=json.loads(p.read_text())
    contrasts={};failures={};responses={}
    for key in runs:
        rows=f.read_rows(f.EVIDENCE/key/'generations.jsonl');responses[key]=rows
        if key.startswith('rollout_'):continue
        groups={}
        for row in rows:
            if row['correct']:continue
            category='budget' if not row['finished'] else 'unparsed' if row['predicted'] is None else 'finished_wrong'
            if len(groups.setdefault(category,[]))<8:
                groups[category].append({**{k:v for k,v in row.items() if k not in ('response','prompt_token_ids','generated_token_ids')},
                    'response_head':row['response'][:1500],'response_tail':row['response'][-4500:]})
        failures[key]=groups
    for band in ('b','c'):
        for panel in ('main','gsm','contest','gsm_s4520','contest_s4520'):
            key=f'{band}_winner_{panel}';base=f'{band}_{panel}'
            if key in responses and base in responses:contrasts[key]=paired(responses[key],responses[base])
    # Teachers are compared explicitly to BOTH parents; no first-letter shortcut.
    for teacher in ('short','original'):
        for band in ('b','c'):
            for panel in ('main','gsm','contest'):
                key=f'{teacher}_{panel}';base=f'{band}_{panel}'
                if key in responses and base in responses:
                    contrasts[key+'_vs_'+band]=paired(responses[key],responses[base])
    paired_examples={}
    for band in ('b','c'):
        for panel in ('main','gsm','contest'):
            key=f'{band}_winner_{panel}'
            if key not in contrasts:continue
            new={r['example_id']:r for r in responses[key]};old={r['example_id']:r for r in responses[f'{band}_{panel}']}
            paired_examples[key]={kind:[dict(example_id=k,problem=new[k]['problem'],gold=new[k]['gold'],
                parent_prediction=old[k]['predicted'],new_prediction=new[k]['predicted'],
                parent_tail=old[k]['response'][-4500:],new_tail=new[k]['response'][-4500:])
                for k in contrasts[key][kind+'_ids'][:8]] for kind in ('win','loss')}
    evidence=dict(round=45,runs=runs,metadata=metadata,paired=contrasts,
        generations=sum(len(r) for r in responses.values()),
        tokens=sum(r['num_generated_tokens'] for rows in responses.values() for r in rows),
        caveats=['Repeated GSM families/seeds are correlated; no IID confidence claim.',
                 'Source solutions answer-verified, not proof-certified. Raw benchmark labels unchanged.',
                 'No TA-runtime certification, hidden-score or novelty claim. Diagnostic embedding swap is ineligible.',
                 'Runtime memory/concurrency is preserved per shard; changed batching can alter stochastic generations.'])
    f.atomic_json(f.EVIDENCE/'evidence.json',evidence)
    f.atomic_json(f.EVIDENCE/'failure-examples.json',dict(failures=failures,paired=paired_examples,
        note='Sampled excerpts; full generations retained in each runtime run directory.'))
    lines=['ROUND 45 EVIDENCE','Source/lexical causal tests + answer-verified CE versus privileged repair',
           'run                                           n     acc   trunc   mean tokens']
    for key,r in runs.items():
        if key.startswith('rollout_'):continue
        lines.append(f'{key:44} {r["n"]:4} {r["accuracy"]:7.3f} {r["trunc"]:7.3f} {r["mean_tokens"]:11.0f}')
    lines+=['','PHYSICAL / TRAINING / MINING']
    for key,r in metadata.items():
        if key.startswith('package_'):lines.append(f'{key}: {r["status"]}; {r["physical_bytes"]:,} bytes; margin {r["margin_bytes"]:,}')
        if key.startswith('train_'):lines.append(f'{key}: {r["status"]}; distinct failures={r.get("distinct_failures",r.get("n"))}')
        if key.startswith('mining_'):lines.append(f'{key}: {r["status"]}; {r["distinct_failed"]} distinct failed, {r["mixed_student_outcomes"]} mixed-outcome questions')
    lines+=['','PAIRED AGAINST SAME-ROUND PARENTS']
    lines += [f'{key}: new-only={r["wins"]}; parent-only={r["losses"]}; net={r["net"]:+}' for key,r in contrasts.items()]
    lines += ['',f'Total responses {evidence["generations"]:,}; output tokens {evidence["tokens"]:,}',
              'Paste evidence.json, failure-examples.json and this file. This collection precedes final cache cleanup.']
    text='\n'.join(lines)+'\n';(f.EVIDENCE/'final-evidence.txt').write_text(text);print(text)


if __name__=='__main__':main()
