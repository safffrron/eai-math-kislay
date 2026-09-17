#!/usr/bin/env python3
"""Self-contained R42 containers and atomic offline BF16 restores; no upload."""
import argparse
import json
import os
import tempfile
import torch
from eaimath.frontier42 import *
from eaimath.artifact import load_artifact
from eaimath.week5_container import write_container,read_container,assert_exact,CEILINGS


def main():
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--restore',action='store_true');a=p.parse_args()
    name=a.name;allowed=set(RETAINED)|set(B_ARMS)|{f'{arm}_s{s}' for arm in A_ARMS for s in SNAPSHOTS}
    if name not in allowed:raise ValueError('Unknown R42 model')
    torch.set_num_threads(8);dest=ROOT/'packages'/name;rp=EVIDENCE/f'package_{name}.json'
    if a.restore:
        from eaimath.week5_restore import reconstruct
        if not rp.exists():raise RuntimeError('Package report missing')
        out=ROOT/'restores'/name;out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            report=json.loads((out/'r42-restore.json').read_text())
            if report['compressed_sha256']!=sha(dest/'model.safetensors'):raise RuntimeError('Restore identity changed')
        else:
            with tempfile.TemporaryDirectory(prefix='.restore-',dir=out.parent) as tmp:
                report=reconstruct(dest,Path(tmp)/'ready',allow_oversized_research=True)
                atomic_json(Path(tmp)/'ready/r42-restore.json',report);os.rename(Path(tmp)/'ready',out)
        atomic_json(EVIDENCE/f'restore_{name}.json',report);print(json.dumps(report));return
    source=RETAINED.get(name,ROOT/'artifacts'/f'{name}.pt')
    if dest.exists():
        if not rp.exists():raise RuntimeError('Package lacks committed report')
        report=json.loads(rp.read_text())
        if sha(dest/'model.safetensors')!=report['sha256']:raise RuntimeError('Completed package changed')
        if source.exists() and report.get('source_sha256')!=sha(source):raise RuntimeError('Source changed')
        print('Retained package '+name);return
    target=20 if name in ('x_gdn','b_parent') or name in B_ARMS else 10
    payload=read_container(source.parent)[0] if source.suffix=='.safetensors' else load_artifact(source) if source.suffix=='.ptz' else torch.load(source,map_location='cpu',weights_only=False)
    prep=script('183_prepare_week5_candidates');payload=prep.deploy_payload(payload,name);assets=prep.runtime_assets(SOURCE)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-',dir=dest.parent) as tmp:
        report=write_container(payload,assets,Path(tmp)/'ready',target=target,candidate=name)
        report.update(source=str(source),source_sha256=sha(source),submission_status='NOT_UPLOADED')
        # Receipt is outside the charged model directory; publish it first. If
        # interrupted before rename, an absent destination is rebuilt safely.
        atomic_json(rp,report);os.rename(Path(tmp)/'ready',dest)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
