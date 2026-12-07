"""Run the weekly evaluator against one published final pair; not a form submission."""
import argparse
import csv
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = '31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64'
ARCHIVE = '298a9c5455571aba7882b95fdfc51e1457af2a1f'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', type=int, choices=(10, 20))
    p.add_argument('gpu', help='Physical GPU index, or auto for the emptiest available GPU')
    p.add_argument('--git-helper', action='store_true', help='Use configured Git credentials without exposing their value to eval.sh')
    p.add_argument('--wait-for-upload',action='store_true')
    a = p.parse_args()
    if not shutil.which('uv'):
        p.error('Activate the eai environment first.')
    t = a.target
    urls = (f'https://github.com/safffrron/CS6013/tree/main/25M2111/Week09/Compression_{t}/Submission01',
            f'https://huggingface.co/safffrron/25M2111-Week09-Compression{t}-Submission01')
    helpers = {'__name__': 'week5_helpers', '__file__': str(ROOT/'scripts/192_verify_week5_eval.py')}
    exec(subprocess.check_output(['git','show',ARCHIVE+':scripts/192_verify_week5_eval.py'],cwd=ROOT),helpers)
    token = 'use-git-helper' if a.git_helper else (os.getenv('GITHUB_TOKEN') or getpass.getpass('Read-only GitHub token (hidden): '))
    if not token:
        p.error('The submission repository is private; read access is required.')
    env = helpers['evaluation_env'](a.gpu,token)
    if a.git_helper:
        clean='https://github.com/safffrron/CS6013'
        env.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='url.'+clean+'.insteadOf',
                   GIT_CONFIG_VALUE_0='https://safffrron:use-git-helper@github.com/safffrron/CS6013',
                   GIT_TERMINAL_PROMPT='0')
    env['VLLM_GPU_MEMORY_UTILIZATION']='0.75'
    from huggingface_hub import HfApi
    from urllib.parse import urlparse
    expected={10:'86aed58da1cbcdc6c800780390a02c3f26c755464728bb04702c09871ad781ee',
              20:'6eb5f1843d7ad6781977d810066e3a6e558ef831659b50d46d9933d0eb95f7ba'}[t]
    for i in range(121 if a.wait_for_upload else 1):
        info=HfApi(token=False).model_info(urlparse(urls[1]).path.strip('/'),files_metadata=True)
        weight=next((s for s in info.siblings if s.rfilename=='model.safetensors'),None)
        if weight:
            if weight.lfs.sha256!=expected: raise SystemExit('Published checkpoint hash mismatch')
            break
        if not a.wait_for_upload: raise SystemExit('Published weight absent')
        time.sleep(15)
    else: raise SystemExit('Upload not yet verified; rerun later.')
    base = ROOT/'.work/week09-verification'
    base.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f'compression{t}-',dir=base))
    course = run/'course'
    subprocess.run(['git','clone','--quiet','--branch','public-release',helpers['EVALUATOR'],str(course)],check=True)
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=course,text=True).strip()
    if head != REV:
        raise SystemExit('Official evaluator changed. Recheck Final naming before testing Week09.')
    entry, result = run/'entry.csv',run/'result.csv'
    with entry.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['Name','Roll no.','Compression Target','GitHub URL','HuggingFace URL'])
        w.writerow(['Local verification','25M2111',f'{t}%',*urls])
    before = hashlib.sha256((course/'eval.sh').read_bytes()).hexdigest()
    helpers['pin_cuda_wheel'](course)
    if a.gpu=='auto':
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,memory.total','--format=csv,noheader,nounits'],text=True)
        cards=[tuple(map(int,line.split(','))) for line in raw.splitlines()]
        avail=[(free,index) for index,free,total in cards if free>total*.78]
        if not avail:raise SystemExit('No GPU has sufficient headroom. Rerun on a free card.')
        env['CUDA_VISIBLE_DEVICES']=str(max(avail)[1])
    print('Using GPU',env['CUDA_VISIBLE_DEVICES'],flush=True)
    print('Official weekly verification workspace:',run,flush=True)
    helpers['check_runtime'](course,env)
    rc=subprocess.run(['bash','eval.sh',str(entry),str(result),'--week','9','--interact'],cwd=course,env=env).returncode
    helpers['urls']=lambda _: urls
    receipt=helpers['read_result'](result,t)
    receipt['verified']=bool(receipt['verified'] and not rc and hashlib.sha256((course/'eval.sh').read_bytes()).hexdigest()==before)
    receipt.update(evaluator_commit=REV,scope='Published Week09 pair on weekly grader, not a final form receipt')
    (run/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    return 0 if receipt['verified'] else 1


if __name__=='__main__':
    raise SystemExit(main())
