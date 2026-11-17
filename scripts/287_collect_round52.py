#!/usr/bin/env python3
"""Collect physical eligibility, paired task outcomes, and diagnostic histories."""
import argparse
import json
import tarfile
from eaimath import frontier52 as f


def collect(complete=False):
    names=list(dict.fromkeys([*f.controls(),'source4b',*f.BUILDS,*f.ARMS]))
    evidence=dict(status='COMPLETE_LOCAL_NOT_TA_CERTIFIED' if complete else 'PARTIAL',
        design='Entropy-coded WaterSIC / block-prefix Qronos; HPTQ-style Babai; best-BF16 AQLM; learned deletion; output-aware final-block recovery',
        candidates={},paired={},training={},builds={},decisions={},contracts={},
        caution='HMMT dev is reused development. Seed replicates are correlated, not189 independent questions. Confirmation is not a hidden TA result.')
    failures={};lines=['ROUND 52 EVIDENCE',evidence['design'],'candidate                           bytes      dev seeds          Nov30 transfer128 fresh128']
    for n in names:
        build=f.build_receipt(n)
        if build:evidence['builds'][n]=build
        d=f.read_decision(n)
        if d:evidence['decisions'][n]=d
        panels={}
        for panel in f.PANELS:
            for seed in (f.SEEDS if panel=='hmmt_dev' else (f.SEEDS[0],)):
                s=f.summary(n,panel,seed)
                if not s:continue
                key=f'{panel}_s{seed}';panels[key]=s
                path=f.result_path(n,panel,seed)/'generations.jsonl'
                raw=f.read_rows(path)
                failures[n+'_'+key]=[dict(r,text=r.get('text','')[:3000],
                    final_excerpt=r.get('text','')[-5000:],full_text_local_path=str(path)) for r in raw if not r.get('correct')][:12]
                if n!='source4b':
                    reference=f.result_path(n[0]+'_parent',panel,seed)/'generations.jsonl'
                    if reference.exists():
                        base={r['example_id']:r for r in f.read_rows(reference)}
                        if set(base)!=set(r['example_id'] for r in raw):raise ValueError('Unmatched paired panel')
                        wins=[r['example_id'] for r in raw if r['correct'] and not base[r['example_id']]['correct']]
                        losses=[r['example_id'] for r in raw if not r['correct'] and base[r['example_id']]['correct']]
                        evidence['paired'][n+'_'+key]=dict(new_only=wins,parent_only=losses,discordant=len(wins)+len(losses))
        if not panels and not build and not d:continue
        evidence['candidates'][n]=panels
        def score(p,s=f.SEEDS[0]):
            row=panels.get(f'{p}_s{s}');return f'{row["correct"]}/{row["n"]}' if row else '—'
        size=str(build['charged_directory_bytes']) if build else 'retained'
        lines.append(f'{n:34s} {size:>10s} {" / ".join(score("hmmt_dev",s) for s in f.SEEDS):20s} {score("hmmt_nov"):>8s} {score("transfer"):>11s} {score("fresh"):>8s}')
        if build:lines.append('  '+build['status']+'; '+str(build['recipe']))
        if d and d['status']!='SCREENED':lines.append('  '+str(d))
    for n in f.TRAJECTORIES:
        p=f.EVIDENCE/('train_'+n+'.json')
        if p.exists():evidence['training'][n]=json.loads(p.read_text())
    for name in ('build-selection','nomination'):
        p=f.EVIDENCE/(name+'.json')
        if p.exists():evidence[name]=json.loads(p.read_text())
    if complete:
        if 'nomination' not in evidence:raise ValueError('Cannot certify completion without frozen nomination')
        ev=f.script('285_eval_round52')
        for n in evidence['nomination']['selected']:
            for panel in f.PANELS:
                for seed in (f.SEEDS if panel=='hmmt_dev' else (f.SEEDS[0],)):
                    if not ev.completed(n,panel,seed):raise ValueError('Incomplete finalist panel: '+str((n,panel,seed)))
        final={}
        for n in evidence['nomination']['selected']:
            p=f.package(n);final[n]=dict(path=str(p),sha256=f.sha(p/'model.safetensors'),
                charged_directory_bytes=sum(x.stat().st_size for x in p.rglob('*') if x.is_file() and '.cache' not in x.parts))
        evidence['finalist_packages']=final
    lines+=['','DECISIONS: '+str(evidence['decisions']),evidence['caution'],evidence['status']]
    f.atomic_json(f.EVIDENCE/'evidence.json',evidence);f.atomic_json(f.EVIDENCE/'failure-examples.json',failures)
    (f.EVIDENCE/'final-evidence.txt').write_text('\n'.join(lines)+'\n')
    # Bounded supporting inputs, never checkpoints or many-GB raw generations.
    with tarfile.open(f.EVIDENCE/'analysis-details.tar.gz','w:gz') as archive:
        for p in sorted(f.EVIDENCE.glob('*.json')):archive.add(p,arcname='runtime/'+p.name)
        archive.add(f.DATA/'manifest.json',arcname='data/manifest.json')
        for p in sorted((f.ROOT/'learning').glob('*/initialization.json')):archive.add(p,arcname='learning/'+p.parent.name+'/'+p.name)
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');a=p.parse_args();collect(a.complete)
