#!/usr/bin/env python3
"""Physical results, paired flips, wrong-answer mechanisms and compact trace excerpts."""
import collections
import json
from eaimath import frontier49 as f


def source(example_id):
    if example_id.startswith('gsm43:'):
        return 'gsm_variants'
    if example_id.startswith('r49:'):
        return example_id.split(':')[1]
    return example_id.split(':')[0]


def collect():
    candidates, failures, paired, correctness = {}, {}, {}, {}
    lines = ['ROUND49 PRECISION/RECOVERY EVIDENCE',
        '16 new configurations: A4/B6/C6; seven controls. Size/screen/identity stops are explicit.',
        'candidate                     panel           n  correct     acc  trunc_wrong finished_wrong']
    for name in (*f.ARMS, *f.CONTROLS):
        bp = f.EVIDENCE/('build_'+name+'.json')
        dp = f.EVIDENCE/('decision_'+name+'.json')
        build = json.loads(bp.read_text()) if bp.exists() else None
        status = json.loads(dp.read_text()) if dp.exists() else None
        candidates[name] = dict(build=build, decision=status, panels={})
        if build:
            lines.append(f'{name}: {build["status"]}; {build["physical_bytes"]:,} bytes; margin {build["margin_bytes"]:,}')
            if build.get('training'):
                t = build['training']
                lines.append(f'  gain recovery selected step{t["selected_step"]}; changed weights{t["changed_weight_elements"]:,}; '
                             f'CUDA allocated peak{(t["max_cuda_allocated"] or 0)/1e9:.2f}GB')
        if status and status['status'] not in ('PANELS_COMPLETE', 'CONFIRMED'):
            lines.append(f'  decision: {status["status"]}')
        for panel in ('dev', *f.PANELS, 'fresh1024'):
            directory = f.panel_directory(name, panel)
            s = f.summary(name, panel)
            if not s:
                continue
            rows = f.read_rows(directory/'generations.jsonl')
            if len(rows) != s['n'] or len({r['example_id'] for r in rows}) != len(rows):
                raise ValueError('Response count/identity mismatch: '+str(directory))
            if sum(r['correct'] for r in rows) != s['correct']:
                raise ValueError('Score/response mismatch: '+str(directory))
            wrong = [r for r in rows if not r['correct']]
            trunc = sum(not r['finished'] for r in wrong)
            counts, families = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
            for r in rows:
                counts[source(r['example_id'])][0] += int(r['correct']); counts[source(r['example_id'])][1] += 1
                if r['example_id'].startswith('gsm43:'):
                    key = r['example_id'].split(':')[2]
                    families[key][0] += int(r['correct']); families[key][1] += 1
            value = dict(s, wrong_truncated=trunc, wrong_finished=len(wrong)-trunc,
                source_counts=dict(counts), gsm_family_counts=dict(families),
                raw_generations=str(directory/'generations.jsonl'),
                reused_from_round48=directory.is_relative_to(f.old.EVIDENCE))
            candidates[name]['panels'][panel] = value
            key = name+'_'+panel
            correctness[key] = {r['example_id']: bool(r['correct']) for r in rows}
            excerpts = []
            for row in sorted(wrong, key=lambda r: f.old.fingerprint(r['example_id']))[:8]:
                sample = {k: v for k, v in row.items() if k != 'text'}
                sample.update(text_prefix=row['text'][:1000], text_suffix=row['text'][-4000:],
                    full_text_characters=len(row['text']), raw_generations=str(directory/'generations.jsonl'))
                excerpts.append(sample)
            failures[key] = dict(total=len(wrong), truncated=trunc,
                no_box=sum(r['prediction'] is None for r in wrong), examples=excerpts,
                note='Deterministic wrong-answer excerpts; full traces retained at raw_generations. No selective rescoring.')
            lines.append(f'{name:<29} {panel:<13} {s["n"]:5} {s["correct"]:8} {s["accuracy"]:7.3f} {trunc:12} {len(wrong)-trunc:14}')
    for name in f.ARMS:
        baseline = f.BASELINES[f.band(name)]
        for panel in (*f.PANELS, 'fresh1024'):
            a, b = correctness.get(baseline+'_'+panel), correctness.get(name+'_'+panel)
            if a is None or b is None or a.keys() != b.keys():
                continue
            paired[name+'_'+panel] = dict(baseline=baseline, n=len(a),
                baseline_only=sum(a[k] and not b[k] for k in a), new_only=sum(b[k] and not a[k] for k in a))
    path = f.EVIDENCE/'nomination.json'
    nomination = json.loads(path.read_text()) if path.exists() else None
    terminal = {'SIZE_REJECTED', 'SCREEN_REJECTED', 'IDENTITY_SELECTED', 'BLOCKED_PARENT_SIZE'}
    initial_complete = all(set(f.PANELS) <= row['panels'].keys() or
        (row['decision'] or {}).get('status') in terminal for row in candidates.values())
    confirmed = nomination is not None and all('fresh1024' in candidates[n]['panels'] for n in nomination['selected'])
    status = 'COMPLETE' if initial_complete and confirmed else 'PARTIAL'
    lines += [f'ROUND49 {status}', 'Main/dev are exposed; GSM has50related families; two contest seeds share63questions.',
              'Fresh1024 reserved before this round; exact exclusions, not pretraining-clean certification. No official-runtime claim.']
    f.atomic_json(f.EVIDENCE/'evidence.json', dict(status=status, candidates=candidates, nomination=nomination, paired_flips=paired))
    f.atomic_json(f.EVIDENCE/'failure-examples.json', failures)
    text = '\n'.join(lines)+'\n'
    (f.EVIDENCE/'final-evidence.txt').write_text(text)
    print(text)


if __name__ == '__main__':
    collect()
