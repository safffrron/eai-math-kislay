#!/usr/bin/env python3
"""Upload only the selected 10% model; refuse to replace an existing model."""
import argparse
import json
from pathlib import Path

from eaimath.week5_container import file_sha

REPO='safffrron/25M2111-Week05-Compression10-Submission01'
SHA='d47a75531e1bfac0482606e705a3e7366c1e3494fa76b25c0cfcd391843f4338'
BYTES=847371973


def field(value,key):
    return value.get(key) if isinstance(value,dict) else getattr(value,key,None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/week05-staging/a_long_kd/model.safetensors'))
    args=p.parse_args()
    if args.checkpoint.stat().st_size!=BYTES or file_sha(args.checkpoint)!=SHA:
        raise ValueError('Not the frozen size-passing A long-KD file; no upload')
    from huggingface_hub import HfApi
    api=HfApi()
    if api.whoami()['name']!='safffrron':raise RuntimeError('Log in as safffrron with hf auth login')
    api.create_repo(REPO,repo_type='model',private=False,exist_ok=True)
    info=api.model_info(REPO,files_metadata=True)
    if info.private:raise RuntimeError('Existing repository is private; explicitly make the Week05 repository public first')
    files={s.rfilename:s for s in info.siblings}
    extras=set(files)-{'.gitattributes','model.safetensors'}
    if extras:raise RuntimeError(f'Unexpected HF files {sorted(extras)}; refusing to erase/replace anything')
    if 'model.safetensors' in files:
        if field(files['model.safetensors'].lfs,'sha256')!=SHA:
            raise RuntimeError('Existing remote model differs. Refusing overwrite: submitted checkpoints must remain frozen')
        print('Identical checkpoint already exists; no changes made.')
    else:
        api.upload_file(path_or_fileobj=str(args.checkpoint),path_in_repo='model.safetensors',repo_id=REPO,
                        repo_type='model',commit_message='Week05 Compression10: frozen learned-codebook checkpoint')
    info=api.model_info(REPO,files_metadata=True)
    remote=next(s for s in info.siblings if s.rfilename=='model.safetensors')
    if field(remote.lfs,'sha256')!=SHA or remote.size!=BYTES:
        raise RuntimeError('Remote LFS hash/size verification failed')
    receipt=dict(repo=REPO,revision=info.sha,url=f'https://huggingface.co/{REPO}',
                 sha256=SHA,bytes=BYTES,status='HF_UPLOADED_AND_HASH_VERIFIED; form and TA-runtime smoke not implied')
    path=Path('experiments/weekly/week05/runtime/a-upload-receipt.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
