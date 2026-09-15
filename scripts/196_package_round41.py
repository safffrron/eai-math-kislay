#!/usr/bin/env python3
"""Lossless current-budget audit. No uploads, pruning, or previous-week changes."""
import argparse
import json
import os
import tempfile
import torch
from safetensors import safe_open
from eaimath.frontier41 import *
from eaimath.artifact import load_artifact
from eaimath.week5_container import write_container,read_container,assert_exact,CEILINGS


def main():
    p=argparse.ArgumentParser();p.add_argument('name',choices=tuple(RETAINED)+A_ARMS+B_ARMS);p.add_argument('--restore',action='store_true');args=p.parse_args()
    name=args.name;source=RETAINED.get(name,ROOT/'artifacts'/f'{name}.pt')
    if args.restore:
        from eaimath.week5_restore import reconstruct
        torch.set_num_threads(8)
        out=ROOT/'restores'/name;package=ROOT/'packages'/name
        if out.exists():
            report=json.loads((out/'r41-restore.json').read_text())
            if report['compressed_sha256']!=sha(package/'model.safetensors'):raise RuntimeError('Restore source changed')
        else:
            out.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.restoring-',dir=out.parent) as tmp:
                report=reconstruct(package,Path(tmp)/'ready',allow_oversized_research=True)
                atomic_json(Path(tmp)/'ready/r41-restore.json',report)
                os.rename(Path(tmp)/'ready',out)
        atomic_json(EVIDENCE/f'restore_{name}.json',report);print(json.dumps(report,indent=2));return
    target=20 if name in ('x_gdn','r34','week5_b') or name.startswith('b_') else 10
    torch.set_num_threads(8)
    payload=(read_container(source.parent)[0] if source.suffix=='.safetensors' else
             load_artifact(source) if source.suffix=='.ptz' else torch.load(source,map_location='cpu',weights_only=False))
    prep=script('183_prepare_week5_candidates');payload=prep.deploy_payload(payload,name);assets=prep.runtime_assets(SOURCE)
    dest=ROOT/'packages'/name;report_path=EVIDENCE/f'package_{name}.json'
    if dest.exists():
        restored,restored_assets,manifest=read_container(dest)
        assert_exact(payload,restored)
        if restored_assets!=assets or manifest['candidate']!=name:raise RuntimeError('Existing package contract changed')
        with safe_open(dest/'model.safetensors',framework='pt',device='cpu') as f:
            measured=sum(f.get_tensor(k).numel() for k in f.keys())
        size=(dest/'model.safetensors').stat().st_size
        report=dict(candidate=name,target=target,physical_bytes=size,ta_tensor_bytes=measured,
            size_frac=measured/(8.0585*1024**3),sha256=sha(dest/'model.safetensors'),
            conservative_ceiling=CEILINGS[target],margin_bytes=CEILINGS[target]-size,
            exact_roundtrip=True,status='SIZE_PASS' if size<=CEILINGS[target] else 'SIZE_REJECTED')
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.packing-',dir=dest.parent) as tmp:
            report=write_container(payload,assets,Path(tmp)/'ready',target=target,candidate=name,effort='balanced')
            os.rename(Path(tmp)/'ready',dest)
    report.update(source=str(source),source_sha256=sha(source),submission_status='NOT_UPLOADED; local research size audit only')
    atomic_json(report_path,report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
