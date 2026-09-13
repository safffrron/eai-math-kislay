#!/usr/bin/env python3
"""Copy frozen training inputs into an explicit local reproduction directory.

Never uploads datasets; no evaluation files, base weights or B reserves copied.
"""
import argparse
import json
from pathlib import Path
import shutil
import torch
from eaimath.week5_container import read_container,file_sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--target',type=int,choices=(10,20),default=10)
    args=p.parse_args()
    files=['traces.jsonl','r38/a_train512.jsonl','r38/a_val64.jsonl','r38/manifest.json',
           'r39/a_train.jsonl','r39/a_val.jsonl','r39/manifest.json']
    if args.target==20:files=['traces.jsonl','r35/gold.jsonl']
    missing=[str(Path('data')/f) for f in files if not (Path('data')/f).is_file()]
    if missing:raise FileNotFoundError('Frozen training inputs missing:\n'+'\n'.join(missing))
    if args.output.exists() and any(args.output.iterdir()):raise FileExistsError(args.output)
    if args.target==10:payload,_,_=read_container('checkpoints/week05-staging/a_long_kd')
    args.output.mkdir(parents=True,exist_ok=True)
    for file in files:
        dest=args.output/file;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path('data')/file,dest)
    if args.target==10:torch.save({k:payload[k] for k in ('keep_ids','embedding_predictor')},args.output/'shared.pt')
    (args.output/'input-hashes.json').write_text(json.dumps(
        {str(f.relative_to(args.output)):file_sha(f) for f in sorted(args.output.rglob('*')) if f.is_file()},indent=2)+'\n')
    print(f'Local calibration prepared: {args.output}. No uploads. Do not place training data in the HF submission.')


if __name__=='__main__':main()
