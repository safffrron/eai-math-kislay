#!/usr/bin/env python3
"""Upload one explicitly selected Week05 model; never replace a different model."""
import argparse
import json
from pathlib import Path

from eaimath.week5_container import file_sha

REPO='safffrron/25M2111-Week05-Compression10-Submission01'
SHA='d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338'
BYTES=847371973
B_SHA='c188ad0e9ab98647539ad2dfdea28dacf3830d3e2cfbfd4aab379ab8317d3fce'
B_BYTES=1709568267


def field(value,key):
    return value.get(key) if isinstance(value,dict) else getattr(value,key,None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',type=int,choices=(10,20),default=10)
    p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    repo=REPO if args.target==10 else REPO.replace('Compression10','Compression20')
    sha,size=(SHA,BYTES) if args.target==10 else (B_SHA,B_BYTES)
    checkpoint=args.checkpoint or Path('checkpoints/week05-staging/a_long_kd/model.safetensors' if args.target==10
                                      else 'checkpoints/week05-budget/b_budget_protect_down/model.safetensors')
    if checkpoint.stat().st_size!=size or file_sha(checkpoint)!=sha:
        raise ValueError('Not the frozen selected size-passing file; no upload')
    from huggingface_hub import HfApi
    api=HfApi()
    if api.whoami()['name']!='safffrron':raise RuntimeError('Log in as safffrron with hf auth login')
    api.create_repo(repo,repo_type='model',private=False,exist_ok=True)
    info=api.model_info(repo,files_metadata=True)
    if info.private:raise RuntimeError('Existing repository is private; explicitly make the Week05 repository public first')
    files={s.rfilename:s for s in info.siblings}
    extras=set(files)-{'.gitattributes','model.safetensors'}
    if extras:raise RuntimeError(f'Unexpected HF files {sorted(extras)}; refusing to erase/replace anything')
    if 'model.safetensors' in files:
        if field(files['model.safetensors'].lfs,'sha256')!=sha:
            raise RuntimeError('Existing remote model differs. Refusing overwrite: submitted checkpoints must remain frozen')
        print('Identical checkpoint already exists; no changes made.')
    else:
        api.upload_file(path_or_fileobj=str(checkpoint),path_in_repo='model.safetensors',repo_id=repo,
                        repo_type='model',commit_message=f'Week05 Compression{args.target}: frozen selected checkpoint')
    info=api.model_info(repo,files_metadata=True)
    remote=next(s for s in info.siblings if s.rfilename=='model.safetensors')
    if field(remote.lfs,'sha256')!=sha or remote.size!=size:
        raise RuntimeError('Remote LFS hash/size verification failed')
    receipt=dict(repo=repo,revision=info.sha,url=f'https://huggingface.co/{repo}',
                 sha256=sha,bytes=size,status='HF_UPLOADED_AND_HASH_VERIFIED; form and TA-runtime smoke not implied')
    path=Path('experiments/weekly/week05/runtime')/('a-upload-receipt.json' if args.target==10 else 'b-upload-receipt.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
