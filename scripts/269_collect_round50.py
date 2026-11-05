#!/usr/bin/env python3
"""R50 physical eligibility, teacher yield, generation results and failure excerpts."""
import json
from eaimath import frontier50 as f


def collect():
    candidates={};failures={};correctness={};paired={}
    lines=['ROUND50 STRONGER-TEACHER EVIDENCE',
        '8 matched learning trajectories; two physical exports each. Generation selection, not teacher-KL veto.',
        'candidate                            panel          n correct accuracy trunc_wrong finished_wrong']
    for name in (*f.ARMS,*f.CONTROLS):
        build=f.build_receipt(name) if name in f.ARMS else None
        dp=f.EVIDENCE/('decision_'+name+'.json');decision=json.loads(dp.read_text()) if dp.exists() else None
        candidates[name]=dict(build=build,decision=decision,panels={})
        if build:
            lines.append(f'{name}: {build["status"]}; directory{build["charged_directory_bytes"]:,} bytes; '
                f'changed weights{build["training"]["changed_weight_elements"]:,}; '
                f'trainable parameters{build["training"]["trainable_parameters"]:,}')
        if decision and decision['status'] not in ('PANELS_COMPLETE','CONFIRMED'):
            lines.append('  '+str(decision))
        for panel in ('dev',*f.PANELS,'fresh256'):
            summary=f.summary(name,panel)
            if summary is None:continue
            directory=f.panel_directory(name,panel);rows=f.read_rows(directory/'generations.jsonl')
            if len(rows)!=summary['n'] or sum(r['correct'] for r in rows)!=summary['correct']:
                raise ValueError('Summary/raw mismatch: '+str(directory))
            wrong=[r for r in rows if not r['correct']];trunc=sum(not r['finished'] for r in wrong)
            candidates[name]['panels'][panel]=dict(summary,wrong_truncated=trunc,wrong_finished=len(wrong)-trunc,
                raw_generations=str(directory/'generations.jsonl'))
            correctness[name+'_'+panel]={r['example_id']:r['correct'] for r in rows}
            excerpts=[]
            for r in sorted(wrong,key=lambda r:f.old.old.fingerprint(r['example_id']))[:8]:
                excerpts.append({**{k:v for k,v in r.items() if k!='text'},
                    'text_prefix':r['text'][:1000],'text_suffix':r['text'][-4000:],
                    'full_text_characters':len(r['text']),'raw_generations':str(directory/'generations.jsonl')})
            failures[name+'_'+panel]=dict(total=len(wrong),truncated=trunc,examples=excerpts)
            lines.append(f'{name:<36} {panel:<12} {summary["n"]:5} {summary["correct"]:7} '
                f'{summary["accuracy"]:8.3f} {trunc:11} {len(wrong)-trunc:14}')
    for name,spec in f.ARMS.items():
        for panel in (*f.PANELS,'fresh256'):
            a=correctness.get(spec['parent']+'_'+panel);b=correctness.get(name+'_'+panel)
            if a is not None and b is not None and a.keys()==b.keys():
                paired[name+'_'+panel]=dict(baseline=spec['parent'],n=len(a),
                    baseline_only=sum(a[k] and not b[k] for k in a),new_only=sum(b[k] and not a[k] for k in a))
    mp=f.DATA/'training-manifest.json';teacher=json.loads(mp.read_text()) if mp.exists() else None
    np=f.EVIDENCE/'nomination.json';nomination=json.loads(np.read_text()) if np.exists() else None
    terminal={'DEV_NOT_SELECTED','SIZE_REJECTED'}
    initial=all(set(f.PANELS)<=r['panels'].keys() or (r['decision'] or {}).get('status') in terminal for r in candidates.values())
    complete=initial and nomination and all('fresh256' in candidates[n]['panels'] for n in nomination['selected'])
    diagnostics={}
    for p in sorted((f.EVIDENCE/'diagnostics').glob('*/summary.json')):
        diagnostics[p.parent.name]=json.loads(p.read_text())
        lines.append('UNCOMPRESSED DIAGNOSTIC '+p.parent.name+': '+json.dumps(diagnostics[p.parent.name]))
    complete=bool(complete and teacher and all(n+'_'+p in diagnostics for n in ('teacher9b','source4b') for p in ('dev','contest')))
    status='COMPLETE' if complete else 'PARTIAL'
    if teacher:lines.append('TEACHER DATA: '+json.dumps({k:v for k,v in teacher.items() if k!='files'}))
    lines.extend([f'ROUND50 {status}',
        'Contest two seeds share63questions. Main/GSM/contest exposed; dev selects update, new hard fresh256 selects nothing.',
        'All reported accuracy is local BF16 research policy, not official-runtime certification. Teacher answer verification is not proof verification.'])
    f.atomic_json(f.EVIDENCE/'evidence.json',dict(status=status,candidates=candidates,teacher=teacher,
        nomination=nomination,paired_flips=paired,diagnostics=diagnostics))
    f.atomic_json(f.EVIDENCE/'failure-examples.json',failures)
    text='\n'.join(lines)+'\n';(f.EVIDENCE/'final-evidence.txt').write_text(text);print(text)


if __name__=='__main__':collect()
