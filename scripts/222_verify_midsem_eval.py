#!/usr/bin/env python3
"""Run unmodified official eval.sh with Week08 URLs for Midsem.

The TA explicitly approved week8 verification and the same WeekNN submission
on 5 October. Only the established cu129 dependency source is configured.
No evaluator naming/scoring changes and no form submission.
"""
import argparse
import csv
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def helpers():
    spec = importlib.util.spec_from_file_location('week5_verify', ROOT/'scripts/192_verify_week5_eval.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def urls(target):
    return (f'https://github.com/safffrron/CS6013/tree/main/25M2111/Week08/Compression_{target}/Submission01',
            f'https://huggingface.co/safffrron/25M2111-Week08-Compression{target}-Submission01')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', type=int, choices=(10,20,40))
    p.add_argument('gpu', type=int, help='One free physical GPU, 90%% serving memory utilization')
    args = p.parse_args()
    if not sys.platform.startswith('linux') or platform.machine() not in ('x86_64','AMD64') or args.gpu < 0:
        p.error('Run on Pandu/Linux x86_64 with a nonnegative physical GPU ID')
    for name in ('uv','git','curl','nvidia-smi'):
        if not shutil.which(name): p.error(f'Missing {name}')
    helper = helpers(); helper.urls = urls
    uploaded = json.loads((ROOT/f'experiments/midsem/runtime/upload-{args.target}.json').read_text())
    token = os.environ.get('GITHUB_TOKEN') or getpass.getpass('GitHub read token (hidden; never paste in chat): ')
    if not token.strip(): p.error('The course downloader needs repository read access')
    env = helper.evaluation_env(args.gpu, token)
    parent = ROOT/'.work/midsem-official'; parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f'compression{args.target}-', dir=parent)); course = run/'evaluator'
    subprocess.run(['git','clone','--depth','1','--branch','public-release',helper.EVALUATOR,str(course)],check=True)
    revision = subprocess.check_output(['git','-C',str(course),'rev-parse','HEAD'],text=True).strip()
    if revision != helper.REVISION:
        raise RuntimeError(f'Evaluator changed to {revision}; review before running verification')
    # Verify the actual downloaded HF revision still matches the prepared model.
    from huggingface_hub import HfApi
    info = HfApi().model_info(f'safffrron/25M2111-Week08-Compression{args.target}-Submission01', files_metadata=True)
    model = next(s for s in info.siblings if s.rfilename == 'model.safetensors')
    lfs_sha = model.lfs['sha256'] if isinstance(model.lfs, dict) else model.lfs.sha256
    if lfs_sha != uploaded['sha256'] or model.size != uploaded['physical_bytes']:
        raise RuntimeError('Published HF model changed since upload')
    original = (course/'eval.sh').read_text()
    (run/'official-eval.sh').write_text(original)
    subprocess.run(['bash','-n',str(course/'eval.sh')],check=True)
    dependency = helper.pin_cuda_wheel(course)
    entry = course/'entry.csv'; results = course/'Week08.results.csv'
    with entry.open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['Name','Roll no.','Compression Target','GitHub URL','HuggingFace URL'])
        writer.writerow(['Local verification','25M2111',f'{args.target}%',*urls(args.target)])
    print(f'Workspace: {run}\nUNMODIFIED official eval.sh; Week08 names per TA clarification.\n'
          f'Physical GPU {args.gpu}; temperature1,32000 tokens,thinking. Not a hidden-test score.',flush=True)
    try:
        helper.check_runtime(course,env)
        code=subprocess.run(['bash','eval.sh',str(entry),str(results),'--week','8'],cwd=course,env=env).returncode
    except subprocess.CalledProcessError as exc: code=exc.returncode
    result=helper.read_result(results,args.target)
    unchanged=(course/'eval.sh').read_text()==original
    passed=result.pop('verified') and code==0 and unchanged
    receipt=dict(**result,verified=passed,unmodified_official_eval_pass=passed,
        status='PASS_OFFICIAL_RUNTIME' if passed else 'FAILED',exit_code=code,
        evaluator_commit=revision,workspace=str(run),target=args.target,hf_revision=info.sha,
        model_sha256=uploaded['sha256'],dependency_source_change=dependency,
        official_eval_sha256=hashlib.sha256(original.encode()).hexdigest(),
        eval_sh_unchanged=unchanged,
        scope='Unmodified official eval.sh, Week08, disclosed cu129 dependency source. No form submission.')
    (run/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (ROOT/f'experiments/midsem/runtime/official-{args.target}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    if not passed: raise SystemExit('Verification failed; do not submit yet. Send receipt and failure log.')


if __name__=='__main__': main()
