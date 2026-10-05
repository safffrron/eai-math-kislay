#!/usr/bin/env python3
"""Publish only the prepared Midsem checkpoint; never overwrite a different model."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def field(value, key):
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('target', type=int, choices=(10,20,40))
    args = p.parse_args()
    from eaimath.week5_container import file_sha
    from huggingface_hub import HfApi
    prepared = ROOT/f'experiments/midsem/runtime/prepared-{args.target}.json'
    r = json.loads(prepared.read_text()); path = ROOT/r['source']
    if file_sha(path) != r['sha256'] or path.stat().st_size != r['physical_bytes']:
        raise ValueError('Prepared model changed; no upload')
    selected = json.loads((ROOT/'submissions/midsem/selection.json').read_text())[str(args.target)]
    if r['candidate'] != selected['candidate'] or r['physical_bytes'] > selected['ceiling']:
        raise ValueError('Wrong candidate/size')
    if args.target in (10,20) and (r['sha256'] != selected['sha256'] or r['physical_bytes'] != selected['bytes']):
        raise ValueError('Not the frozen selected R43 package')
    repo = f'safffrron/25M2111-Week08-Compression{args.target}-Submission01'
    api = HfApi()
    if api.whoami()['name'] != 'safffrron': raise RuntimeError('Use hf auth login as safffrron')
    api.create_repo(repo, repo_type='model', private=False, exist_ok=True)
    info = api.model_info(repo, files_metadata=True)
    if info.private: raise RuntimeError('Existing Midsem repository must be public')
    files = {s.rfilename: s for s in info.siblings}
    if set(files)-{'.gitattributes','model.safetensors'}:
        raise RuntimeError('Unexpected remote files; refusing to delete them automatically')
    if 'model.safetensors' in files:
        if field(files['model.safetensors'].lfs,'sha256') != r['sha256']:
            raise RuntimeError('A different model already exists; frozen submissions must not be overwritten')
    else:
        api.upload_file(path_or_fileobj=str(path), path_in_repo='model.safetensors', repo_id=repo,
                        commit_message=f'Midsem Compression{args.target}: {r["candidate"]}')
    info = api.model_info(repo, files_metadata=True)
    remote = next(s for s in info.siblings if s.rfilename == 'model.safetensors')
    if field(remote.lfs,'sha256') != r['sha256'] or remote.size != r['physical_bytes']:
        raise RuntimeError('Remote hash/size mismatch')
    receipt = dict(r, revision=info.sha, status='UPLOADED_HASH_VERIFIED_NOT_OFFICIALLY_EVALUATED_NOT_FORM_SUBMITTED')
    (prepared.parent/f'upload-{args.target}.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()
