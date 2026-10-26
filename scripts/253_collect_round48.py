#!/usr/bin/env python3
"""Collect only observed R48 evidence; absent ports and absent scores stay absent."""
import json
from eaimath import frontier48 as f


def collect():
    rows={};failures={};lines=['ROUND48 MEGA EVIDENCE',
        '33 configurations: HQQ/SINQ/GPTQ/GPTAQ/QTIP + attributed QUASAR/Nota sources. Not all literature methods.',
        'candidate                 panel       n   correct  accuracy  parse   trunc']
    names=list(f.ARMS)+sorted({p.name.rsplit('_',1)[0] for p in f.EVIDENCE.glob('control_*_main')})
    for name in names:
        receipt=f.EVIDENCE/('build_'+name+'.json')
        build=json.loads(receipt.read_text()) if receipt.exists() else None
        rows[name]=dict(build=build,panels={})
        if build:
            lines.append(f'{name}: {build["status"]}, {build["physical_bytes"]:,}B; '
                         f'margin {build["margin_bytes"]:,}; {build["projections"]}/200 projections')
            if name.startswith('sinq'):
                gates=sum(e.get('upstream_kurtosis_rtn_gate',False) for e in build.get('errors',[]))
                lines.append(f'  upstream SINQ kurtosis gate selected RTN in {gates}/200 projections')
        for panel in f.PANELS+f.CONFIRM_PANELS:
            path=f.EVIDENCE/(name+'_'+panel)
            if not (path/'summary.json').exists():continue
            summary=json.loads((path/'summary.json').read_text());raw=f.read_rows(path/'generations.jsonl')
            if len(raw)!=summary['n']:raise ValueError('Incomplete evidence: '+str(path))
            rows[name]['panels'][panel]=summary
            if summary.get('status')=='COLLAPSED_DEV32':lines.append(f'{name}: COLLAPSED_DEV32, not a complete dev/main score')
            lines.append(f'{name:<25} {panel:<9} {summary["n"]:5} {summary["correct"]:8} '
                         f'{summary["accuracy"]:9.3f} {summary["parse"]:6.3f} {summary["truncation"]:7.3f}')
            wrong=[r for r in raw if not r['correct']]
            failures[name+'_'+panel]=dict(total=len(wrong),truncated=sum(not r['finished'] for r in wrong),
                no_box=sum(r['prediction'] is None for r in wrong),
                examples=sorted(wrong,key=lambda r:f.fingerprint(r['example_id']))[:12],
                note='Deterministic sample, not a proved mathematical-error taxonomy; inspect raw reasoning.')
    comparisons={}
    for name,item in rows.items():
        if name not in f.ARMS:continue
        band=f.ARMS[name]['band']
        incumbent={'a':'control_a_r44','b':'control_b_tile','c':'control_c_uniform6'}[band]
        for baseline in ('gptq_'+band,incumbent):
            for panel in f.PANELS+f.CONFIRM_PANELS:
                paths=[f.EVIDENCE/(n+'_'+panel)/'generations.jsonl' for n in (baseline,name)]
                if baseline==name or not all(p.is_file() for p in paths):continue
                a,b=[{r['example_id']:r for r in f.read_rows(p)} for p in paths]
                if a.keys()!=b.keys():continue
                key=name+'_'+panel+('_vs_'+baseline if baseline==incumbent else '')
                comparisons[key]=dict(baseline=baseline,n=len(a),
                    baseline_only=sum(a[k]['correct'] and not b[k]['correct'] for k in a),
                    new_only=sum(b[k]['correct'] and not a[k]['correct'] for k in a))
    complete=[name for name,row in rows.items() if
        (row['build'] and row['build']['status']=='SIZE_REJECTED') or
        row['panels'].get('dev',{}).get('status')=='COLLAPSED_DEV32' or set(f.PANELS)<=row['panels'].keys()]
    nomination=f.EVIDENCE/'nomination.json'
    nominated=json.loads(nomination.read_text()) if nomination.exists() else None
    confirmed=nominated is not None and all(set(f.CONFIRM_PANELS)<=rows[n]['panels'].keys() for n in nominated['packages'])
    status='MEGA_COMPLETE' if all(n in complete for n in f.ARMS) and confirmed else 'PARTIAL_CAMPAIGN'
    f.atomic_json(f.EVIDENCE/'evidence.json',dict(status=status,completed_candidates=complete,nomination=nominated,
        candidates=rows,paired_flips=comparisons,
        note='No claim of exhaustiveness, author-checkpoint training novelty or official leaderboard performance.'))
    f.atomic_json(f.EVIDENCE/'failure-examples.json',failures)
    text='\n'.join(lines)+'\n';(f.EVIDENCE/'final-evidence.txt').write_text(text)
    print(text)


if __name__=='__main__':collect()
