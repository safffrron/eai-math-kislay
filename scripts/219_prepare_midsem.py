#!/usr/bin/env python3
"""Verify exact A/B packages or rebuild the distinct C candidate on Pandu.

No uploads, forms, prior-week changes, package installation, or research cleanup.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', type=int, choices=(10,20,40))
    p.add_argument('--gpu', type=int, default=0, help='Physical GPU for the C build')
    p.add_argument('--restore', action='store_true', help='Also run exported offline decompression on CPU')
    args = p.parse_args()
    if args.gpu < 0: p.error('GPU must be nonnegative')
    os.chdir(ROOT)
    from eaimath.week5_container import file_sha, read_container, CEILINGS
    selected = json.loads((ROOT/'submissions/midsem/selection.json').read_text())[str(args.target)]
    # Export anew so a stale local code snapshot cannot mask an update.
    import tempfile
    parent = ROOT/'.work/midsem/exports'; parent.mkdir(parents=True, exist_ok=True)
    code = Path(tempfile.mkdtemp(prefix=f'c{args.target}-', dir=parent))/'Submission01'
    module('220_export_midsem_code').export(args.target, code)
    source = ROOT/selected['source']
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
               CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    if args.target == 40 and not source.exists():
        print(f'Building unsubmitted R16 recipe on physical GPU {args.gpu}; no prior accuracy assumed.', flush=True)
        subprocess.run([sys.executable, str(code/'compress.py'), '--model_name', 'Qwen/Qwen3.5-4B',
            '--checkpoint_path', str(ROOT/'checkpoints/r14_qwen3.5_short2500'), '--prepared_source',
            '--output_path', str(source.parent), '--calibration_dir', str(ROOT/'data'),
            '--work_dir', str(ROOT/'checkpoints/midsem/c-build'), '--device', 'cuda:0'], env=env, check=True)
    if not source.is_file(): raise FileNotFoundError(source)
    size = source.stat().st_size; digest = file_sha(source)
    if args.target in (10,20) and (size != selected['bytes'] or digest != selected['sha256']):
        raise ValueError('Not the exact selected R43 model; no substitution permitted')
    if size > CEILINGS[args.target]: raise ValueError('Complete package exceeds conservative target')
    payload, assets, manifest = read_container(source.parent)
    if manifest['candidate'] != selected['candidate'] or manifest['target'] != args.target:
        raise ValueError('Checkpoint candidate/target mismatch')
    if not {'config.json','tokenizer.json','tokenizer_config.json'} <= assets.keys():
        raise ValueError('Offline assets missing')
    del payload, assets
    report = dict(target=args.target, candidate=selected['candidate'], source=str(source.relative_to(ROOT)),
                  sha256=digest, physical_bytes=size, margin=CEILINGS[args.target]-size,
                  status='PREPARED_NOT_OFFICIALLY_VERIFIED', exported_code=str(code),
                  github=f'https://github.com/safffrron/CS6013/tree/main/25M2111/Week08/Compression_{args.target}/Submission01',
                  huggingface=f'https://huggingface.co/safffrron/25M2111-Week08-Compression{args.target}-Submission01')
    if args.restore:
        out = ROOT/f'checkpoints/midsem/restores/c{args.target}'
        subprocess.run([sys.executable, str(code/'decompress.py'), '--model_name', 'Qwen/Qwen3.5-4B',
            '--checkpoint_path', str(source.parent), '--output_path', str(out)], env=env, check=True)
        report['offline_restore'] = str(out)
    dest = ROOT/f'experiments/midsem/runtime/prepared-{args.target}.json'
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
