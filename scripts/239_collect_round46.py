#!/usr/bin/env python3
"""All-contender R46 evidence, including real repair yield and matched treatment effects."""
import json
from collections import Counter
from pathlib import Path
from eaimath import frontier46 as f
from eaimath.frontier39 import script


def main():
    runs = {p.parent.name:json.loads(p.read_text()) for p in sorted(f.EVIDENCE.glob('*/summary.json'))}
    metadata = {p.stem:json.loads(p.read_text()) for pattern in ('package_*.json','train_*.json','mining_*.json')
                for p in sorted(f.EVIDENCE.glob(pattern))}
    responses = {key:f.read_rows(f.generations_path(key)) for key in runs}
    pair = script('233_collect_round45').paired
    paired = {}
    for name in f.ROSTER:
        if name in f.PARENTS:
            continue
        band = name[0]
        for suffix,_,_ in f.PANELS:
            key, base = name+'_'+suffix, band+'_'+suffix
            if key in responses and base in responses:
                paired[key] = pair(responses[key],responses[base])
    for band in f.PARENTS:
        for suffix,_,_ in f.PANELS:
            new, old = f'{band}_repair_ce_{suffix}', f'{band}_matched_ce_{suffix}'
            if new in responses and old in responses:
                paired[f'{band}_repair_vs_matched_{suffix}'] = pair(responses[new],responses[old])
    failures = {}
    for key, rows in responses.items():
        groups = {}
        for row in rows:
            if row['correct']:
                continue
            category = 'budget' if not row['finished'] else 'unparsed' if row['predicted'] is None else 'finished_wrong'
            if len(groups.setdefault(category,[])) < 8:
                groups[category].append({**{k:v for k,v in row.items() if k != 'response'},
                    'response_head':row['response'][:1500], 'response_tail':row['response'][-4500:]})
        failures[key] = groups
    examples = {}
    for key, stats in paired.items():
        if '_repair_vs_matched_' in key:
            band, suffix = key.split('_repair_vs_matched_')
            new, old = f'{band}_repair_ce_{suffix}', f'{band}_matched_ce_{suffix}'
        else:
            new, old = key, key[0]+'_'+key.rsplit('_',1)[-1]
            if key.endswith('_s4520'):
                old = key[0]+'_contest_s4520'
        if new not in responses or old not in responses:
            continue
        a = {r['example_id']:r for r in responses[new]}
        b = {r['example_id']:r for r in responses[old]}
        examples[key] = {kind:[dict(example_id=i,problem=a[i]['problem'],gold=a[i]['gold'],
            parent_prediction=b[i]['predicted'],new_prediction=a[i]['predicted'],
            parent_tail=b[i]['response'][-3500:],new_tail=a[i]['response'][-3500:])
            for i in stats[kind+'_ids'][:5]] for kind in ('win','loss')}
    repair_examples = {band:json.loads(p.read_text()) for band in f.PARENTS
                       if (p:=f.EVIDENCE/f'repair_examples_{band}.json').exists()}
    progress = json.loads(Path('.work/r46/progress.json').read_text())
    evidence = dict(round=46,runs=runs,metadata=metadata,paired=paired,
        generation_responses=sum(r['n'] for r in runs.values()),
        reused_responses=sum(r['n'] for r in runs.values() if r.get('reused_from')),
        progress=Counter('skipped' if str(v).startswith('SKIPPED') else 'done' for v in progress['done'].values()),
        caveats=['No development nomination: every eligible trained contender receives all four confirmation panels.',
          'GSM is one seed on400 family-related questions; contests two seeds on63 questions, not126 independent items.',
          'Matching R45 controls may be reused; per-run provenance and actual runtime are preserved. No pristine holdout claim.',
          'Answer-verified repair is not proof-certified. Verification is training-only; no test labels used for model training.',
          'Blind/witness first-attempt comparison is equal-budget. Witness best-of-two yield is not that comparison.',
          'No TA-runtime verification, official-score or algorithmic-novelty claim.'])
    f.atomic_json(f.EVIDENCE/'evidence.json', evidence)
    f.atomic_json(f.EVIDENCE/'failure-examples.json',dict(failures=failures,paired=examples,repair_examples=repair_examples,
        note='Sampled excerpts; original full generations retained. Scores/labels unchanged.'))
    lines = ['ROUND 46 EVIDENCE', 'All-contender confirmation + early C + verified continuation versus matched solution CE',
             'run                                         n     acc   trunc   mean tokens   origin']
    for key,r in runs.items():
        lines.append(f'{key:42} {r["n"]:4} {r["accuracy"]:7.3f} {r["trunc"]:7.3f} {r["mean_tokens"]:13.0f}   '+
                     ('R45 reuse' if r.get('reused_from') else 'R46 new'))
    lines += ['', 'TEACHER REPAIR DIAGNOSTIC / TRAINING / SIZE']
    for key,r in metadata.items():
        if key.startswith('mining_'):
            lines.append(f'{key}: {r["status"]}; first-attempt blind/witness {r["blind_first_pass"]}/{r["witness_first_pass"]}; '
                         f'witness-only/blind-only {r["witness_only"]}/{r["blind_only"]}; '
                         f'train/heldout {r["train"]}/{r["heldout"]}')
        elif key.startswith('train_'):
            lines.append(f'{key}: {r["status"]}; exported step {r.get("selected_step")}; '
                         f'natural validation '+str([(h['step'],round(h['validation_ce'],5)) for h in r.get('history',[]) if 'validation_ce' in h]))
        else:
            lines.append(f'{key}: {r["status"]}; {r["physical_bytes"]:,} bytes; margin {r["margin_bytes"]:,}; '
                         f'reused encoded streams {r.get("reused_encoded_streams",0)}')
    lines += ['', 'PAIRED — NEW-ONLY / BASE-ONLY / NET']
    lines += [f'{k}: {r["wins"]}/{r["losses"]}/{r["net"]:+}' for k,r in paired.items()]
    lines += ['', 'Evidence collection precedes final cleanup. Paste evidence.json, failure-examples.json, final-evidence.txt.']
    text = '\n'.join(lines)+'\n'
    (f.EVIDENCE/'final-evidence.txt').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
