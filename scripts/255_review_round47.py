#!/usr/bin/env python3
"""Import supplied R47 evidence into a review namespace, never a runtime path."""
import argparse
import hashlib
import json
from pathlib import Path


def review(evidence, failures, final_text, destination):
    paths=list(map(Path,(evidence,failures,final_text)))
    data=json.loads(paths[0].read_text()); sample=json.loads(paths[1].read_text())
    if data['round'] not in (47,'47','r47','r47_outcome_learning'):
        raise ValueError('Not Round47 evidence')
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    selected={}
    for key in ('b_ce_w3_fresh','b_rl_w3_fresh','c_ce_w3_gsm','c_ce_w3_fresh','c_rl_w3_fresh','b_ce_w3_main'):
        selected[key]={side:sample['paired'][key][side][:2] for side in ('win','loss')}
    manifest={str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths}
    for name,value in [('reviewed-evidence.json',data),('reviewed-failure-excerpts.json',selected),
                       ('review-inputs.json',manifest)]:
        (destination/name).write_text(json.dumps(value,indent=2)+'\n')
    (destination/'reviewed-final-evidence.txt').write_text(paths[2].read_text())
    for band in 'bc':
        for arm in ('', '_ce_w3','_rl_w3'):
            key=band+arm
            print(key,[(p,data['runs'][key+'_'+p]['correct'],data['runs'][key+'_'+p]['n'])
                       for p in ('main','gsm','contest','contest_s4520','fresh')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evidence','failures','final_text'):p.add_argument(name,type=Path)
    p.add_argument('--destination',default='experiments/rounds/r47_outcome_learning')
    a=p.parse_args();review(a.evidence,a.failures,a.final_text,a.destination)
