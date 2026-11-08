#!/usr/bin/env python3
"""HMMT-first evidence, actual label exposure, paired failures, no seed inflation."""
import json
from eaimath import frontier51 as f


def collect():
    candidates={};failures={};maps={};paired={}
    lines=['ROUND51 DENSE CONTEST EVIDENCE','A/B only;HMMT dev63 drives selection, not main/GSM. Scores are single-attempt local accuracy.',
           'candidate                       panel       seed   correct/n    accuracy    trunc    mean tok']
    for name in (*f.ARMS,*f.BUILDS,*f.parents(),'source4b'):
        build=f.build_receipt(name) if name in f.ARMS or name in f.BUILDS else None
        dp=f.EVIDENCE/('decision_'+name+'.json')
        candidates[name]=dict(build=build,decision=json.loads(dp.read_text()) if dp.exists() else None,panels={})
        if build:
            t=build['training'];lines.append(f'{name}: {build["status"]}; {build["charged_directory_bytes"]:,}bytes; '
                f'labels{t["direct_supervised_labels"]:,}; prefix{t["prefix_tokens"]:,}; learned params{t["trainable_parameters"]:,}')
            if t.get('parent_anchor_labels'):lines.append(f'  parent-KL labels {t["parent_anchor_labels"]:,}; initialization {t.get("initialization")}')
        elif candidates[name]['decision']:
            lines.append(f'{name}: '+candidates[name]['decision']['status'])
        for panel in f.PANELS:
            for seed in f.SEEDS if panel=='hmmt_dev' else f.SEEDS[:1]:
                s=f.summary(name,panel,seed)
                if not s:continue
                path=f.result_path(name,panel,seed)/'generations.jsonl';rows=f.read_rows(path)
                if len(rows)!=s['n'] or sum(r['correct'] for r in rows)!=s['correct']:raise ValueError('Raw/summary mismatch: '+str(path))
                key=panel+'_s'+str(seed);candidates[name]['panels'][key]=s
                maps[name+'_'+key]={r['example_id']:r['correct'] for r in rows}
                wrong=[r for r in rows if not r['correct']]
                failures[name+'_'+key]=dict(wrong=len(wrong),truncated=sum(not r['finished'] for r in wrong),
                    finished_wrong=sum(r['finished'] for r in wrong),unparsed=sum(r['prediction'] is None for r in wrong),
                    raw_file=str(path),examples=[dict({k:v for k,v in r.items() if k!='text'},
                        text_prefix=r['text'][:1500],text_suffix=r['text'][-6000:],text_characters=len(r['text']))
                        for r in sorted(wrong,key=lambda r:f.old.old.old.fingerprint(r['example_id']))[:10]])
                lines.append(f'{name:<31} {panel:<11} {seed:4} {s["correct"]:4}/{s["n"]:<3}     {s["accuracy"]:.4f}    {s["truncation"]:.3f}   {s["mean_tokens"]:.0f}')
        dev=[candidates[name]['panels'].get('hmmt_dev_s'+str(seed)) for seed in f.SEEDS]
        if all(dev):
            # 63 independent questions, not189. Store per-question mean for
            # paired/question-clustered analysis; never select best response.
            keys=maps[name+'_hmmt_dev_s'+str(f.SEEDS[0])]
            means={k:sum(maps[name+'_hmmt_dev_s'+str(seed)][k] for seed in f.SEEDS)/len(f.SEEDS) for k in keys}
            candidates[name]['hmmt_mean_single_attempt']=sum(means.values())/len(means)
            candidates[name]['hmmt_question_means']=means
            lines.append(f'  three-seed HMMT mean={sum(means.values())/len(means):.4f}; unique_questions={len(means)} (not189)')
    for name,spec in {**f.ARMS,**f.BUILDS}.items():
        for panel in f.PANELS:
            for seed in f.SEEDS if panel=='hmmt_dev' else f.SEEDS[:1]:
                key=panel+'_s'+str(seed);a=maps.get(spec['parent']+'_'+key);b=maps.get(name+'_'+key)
                if a is not None and b is not None and a.keys()==b.keys():
                    paired[name+'_'+key]=dict(parent=spec['parent'],parent_only=sum(a[k] and not b[k] for k in a),
                        new_only=sum(b[k] and not a[k] for k in a),n=len(a))
    np=f.EVIDENCE/'nomination.json';nomination=json.loads(np.read_text()) if np.exists() else None
    all_screen=all((r['build'] and r['build']['status']=='SIZE_REJECTED')
        or (r['decision'] and r['decision']['status'] in ('PARENT_SIZE_REJECTED','EARLY_REJECTED_UNRUN','LEGACY_NOT_SCHEDULED'))
        or 'hmmt_dev_s5101' in r['panels'] for r in candidates.values())
    confirmation_keys={'hmmt_dev_s'+str(s) for s in f.SEEDS}|{'hmmt_nov_s5101','transfer_s5101'}
    complete=bool(all_screen and nomination and all(confirmation_keys<=candidates[n]['panels'].keys() for n in nomination['selected']))
    status='COMPLETE' if complete else 'PARTIAL'
    data=json.loads((f.DATA/'manifest.json').read_text()) if (f.DATA/'manifest.json').exists() else None
    lines += ['ROUND51 '+status,'HMMT development is exposed/selection-biased. Nov and transfer select nothing. No official score or frontier claim without review.']
    early={p.stem.removeprefix('early_'):json.loads(p.read_text()) for p in f.EVIDENCE.glob('early_*.json')}
    f.atomic_json(f.EVIDENCE/'evidence.json',dict(status=status,candidates=candidates,paired_flips=paired,nomination=nomination,data=data,early_decisions=early))
    f.atomic_json(f.EVIDENCE/'failure-examples.json',failures)
    text='\n'.join(lines)+'\n';(f.EVIDENCE/'final-evidence.txt').write_text(text);print(text)


if __name__=='__main__':collect()
