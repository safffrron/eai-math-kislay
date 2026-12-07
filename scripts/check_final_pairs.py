"""Pandu: run both unmodified final verifier phases on the public sample in isolated scratch."""
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

repo=Path.cwd()
base=repo/'.work/final-release-nov23'
run=Path(tempfile.mkdtemp(prefix='ta-',dir=base))
print('Verification directory:',run,flush=True)
def call(args,**kw):return subprocess.run(args,check=True,**kw)
source=run/'upstream'
call(['git','clone','--quiet','--depth','1','https://github.com/lavinianongbri/cs6013.git',source])
rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
if rev!='ad04e9004eec2b488053f44a07e9aded119d1927':raise SystemExit('Review newly changed verifier')
course=source/'CS6013Fall_ProjectEvalFinalScript'
# Upstream does not include pyproject.toml or evaluation/ within its final subdirectory.
# Supply the official public-release scorer: the Final launcher passes five CLI
# overrides that the config-only scorer at the TA repository root doesn't accept.
prev=repo/'.work/week09-verification/compression20-dyho2t2w/course'
if subprocess.check_output(['git','rev-parse','HEAD'],cwd=prev,text=True).strip()!='31e1a8dc7da23ca8d0ce7b6b8f008bb6a5dbaa64':
    raise SystemExit('Review updated public-release scorer')
if not (course/'pyproject.toml').exists():shutil.copyfile(prev/'pyproject.toml',course/'pyproject.toml')
if not (course/'evaluation').exists():shutil.copytree(prev/'evaluation',course/'evaluation',ignore=shutil.ignore_patterns('__pycache__'))
conda=Path('/home/kislay/miniconda3')
env=dict(os.environ,PATH=str(conda/'envs/eai/bin')+':'+os.environ['PATH'],HF_HOME='/home/kislay/cache/huggingface',
         CONDA_BASE=str(conda),GITHUB_USERNAME='safffrron',GITHUB_TOKEN='use-git-helper',
         GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='url.https://github.com/safffrron/CS6013.insteadOf',
         GIT_CONFIG_VALUE_0='https://safffrron:use-git-helper@github.com/safffrron/CS6013',
         GIT_TERMINAL_PROMPT='0',SLACK_LOG='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
         LIMIT='2',MAX_NEW_TOKENS='32000',VLLM_GPU_MEMORY_UTILIZATION='0.55',VLLM_MAX_NUM_SEQS='16',
         DATASET='datasets/CS6013_sample_math_format_dataset')
for key in ('SLACK_WEBHOOK_URL','PYTHONPATH','VIRTUAL_ENV','UV_PROJECT_ENVIRONMENT'):env.pop(key,None)
entry=run/'entries.csv';res=run/'results.csv'
with entry.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['Name','Roll no.','Compression Target','GitHub URL','HuggingFace URL'])
    for t in (10,20):w.writerow(['Final check','25M2111',f'{t}%',f'https://github.com/safffrron/CS6013/tree/main/25M2111/Final/Compression_{t}/Submission01',f'https://huggingface.co/safffrron/25M2111-Final-Compression{t}-Submission01'])
serve=run/'serving-conda'
call([conda/'bin/conda','create','--offline','--no-default-packages','-yp',serve],env=env)
hook=serve/'etc/conda/activate.d';hook.mkdir(parents=True,exist_ok=True)
(hook/'serving.sh').write_text('export PATH="'+str(prev/'.venv/bin')+':$PATH"\n')
env.update(VLLM_CONDA_ENV=str(serve),EVAL_CONDA_ENV=str(serve))
with (run/'phase1.log').open('w') as log:call(['bash','phase1_fetch.sh',entry,res],cwd=course,env=env,stdout=log,stderr=subprocess.STDOUT)
cards=[tuple(map(int,s.split(','))) for s in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).splitlines()]
free=sorted([(f,i) for i,f,t in cards if f>t*.60],reverse=True)[:2]
if not free:raise RuntimeError('No free card for phase 2')
env['CUDA_VISIBLE_DEVICES']=','.join(str(i) for _,i in free)
print('Final naming and fetch passed; GPUs',env['CUDA_VISIBLE_DEVICES'],flush=True)
with (run/'phase2.log').open('w') as log:call(['bash','phase2_eval.sh',entry,res],cwd=course,env=env,stdout=log,stderr=subprocess.STDOUT)
with res.open() as f:rows=list(csv.DictReader(f))
print(json.dumps(rows,indent=2))
assert len(rows)==2 and {r['compression_target'].strip('%') for r in rows}=={'10','20'}
for r in rows:assert r['status']=='ok' and int(r['num_examples'])==2 and 0<float(r['size_frac'])<=int(r['compression_target'].strip('%'))/100
