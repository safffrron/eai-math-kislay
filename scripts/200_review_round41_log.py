#!/usr/bin/env python3
"""Archive R41 terminal evidence without claiming access to unsupplied raw rows."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def parse(text):
    text=text.replace('\r\n','\n').replace('\r','\n')
    block=text.rsplit('ROUND 41 EVIDENCE',1)[1]
    packages={m[0]:dict(status=m[1],physical_bytes=int(m[2].replace(',','')),
        margin_bytes=int(m[3].replace(',','')),exact_roundtrip=m[4]=='True')
        for m in re.findall(r'^(\w+): (SIZE_PASS|SIZE_REJECTED), ([\d,]+) bytes, margin (-?[\d,]+), exact=(True|False)$',block,re.M)}
    runs={}
    for name,n,acc,trunc,tokens in re.findall(r'^(\w+)\s+(\d+)\s+(0\.\d+)\s+(0\.\d+)\s+(\d+)\s*$',block,re.M):
        n=int(n);correct=round(float(acc)*n)
        # A 3-decimal accuracy identifies counts uniquely for n<=560, not n2048.
        runs[name]=dict(n=n,accuracy_printed=float(acc),truncation_printed=float(trunc),mean_tokens_printed=int(tokens),
            correct_inferred=correct if n<=560 else None)
    for name,ref,lost,won,net in re.findall(r'^PAIRED (\w+) vs (\w+): lost(\d+) won(\d+) net([+-]\d+)$',block,re.M):
        lost,won,net=map(int,(lost,won,net))
        assert won-lost==net
        assert runs[name]['correct_inferred']-runs[ref]['correct_inferred']==net
        runs[name]['paired']=dict(reference=ref,lost=lost,won=won,net=net)
    training={}
    for m in re.finditer(r'^(\w+): best step (\d+), visited (\d+) distinct, hard visited (\d+); (.*?)(?=^\w+: best step|^ACQUISITION)',block,re.M|re.S):
        history=json.loads(m[5].replace('\n',''))
        vals=[r for r in history if 'validation' in r]
        batches=[r['train'] for r in history if 'train' in r]
        training[m[1]]=dict(best_step=int(m[2]),visited_unique=int(m[3]),hard_visited_unique=int(m[4]),history=history,
            initial_validation=vals[0]['validation'],final_validation=vals[-1]['validation'],
            relative_validation_reduction=1-vals[-1]['validation']/vals[0]['validation'],
            mean_complete=sum(r['complete'] for r in batches)/len(batches))
    acquisition=json.loads(re.search(r'^ACQUISITION (.*?)(?=^run\s+n)',block,re.M|re.S)[1].replace('\n',''))
    clusters={}
    for m in re.finditer(r'^CLUSTER (\w+) (.*?)(?=^CLUSTER|^ROUND 41 COMPLETE|\Z)',block,re.M|re.S):
        clusters[m[1]]=json.loads(m[2].replace('\n',''))
    progress=re.findall(r'\[R41 PROGRESS\] (\d+)/91 stages \| ([\d.]+)h',text)
    nominees={'a_nominee1':'a_hidden8','a_nominee2':'a_ce16','b_nominee1':'b_uniform','b_nominee2':'b_balanced'}
    # Reconstruct the documented dev-accuracy/lexical rule, not an unseen receipt.
    for band,names in [('a',['a_ce8','a_hidden8','a_relation8','a_ce16']),('b',['b_uniform','b_balanced'])]:
        selected=sorted(names,key=lambda n:(-runs[n+'_dev']['accuracy_printed'],n))[:2]
        assert selected==[nominees[band+'_nominee1'],nominees[band+'_nominee2']]
    assert len(runs)==53 and len(training)==6 and len(packages)==13
    return dict(status='COMPLETE_TERMINAL_EVIDENCE' if 'ROUND 41 COMPLETE' in block else 'INCOMPLETE',
        completed_stages=int(progress[-1][0]),elapsed_hours_printed=float(progress[-1][1]),
        evaluation_runs=len(runs),response_rows=sum(r['n'] for r in runs.values()),
        output_tokens_approx=sum(r['n']*r['mean_tokens_printed'] for r in runs.values()),
        limitations=['Terminal-rounded rates/tokens, not raw response JSON.',
            'Counts inferred only where printed precision identifies an integer uniquely.',
            'Clusters transcribed, not independently recomputed without paired IDs.',
            'Nominee names reconstructed from code and dev scores; nomination receipt pending.',
            'No raw mathematical failure excerpts or artifact hashes supplied.'],
        nominees_inferred=nominees,packages=packages,training=training,acquisition=acquisition,runs=runs,clusters_reported=clusters)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('log',type=Path);a=p.parse_args()
    result=parse(a.log.read_text())
    result['source']=dict(name=a.log.name,sha256=hashlib.sha256(a.log.read_bytes()).hexdigest(),bytes=a.log.stat().st_size)
    print(json.dumps(result,indent=2))
