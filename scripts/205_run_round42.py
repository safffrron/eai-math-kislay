#!/usr/bin/env python3
"""R42 two-wave GPU research run. Resume completed shards/stages; no submissions."""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from eaimath.frontier42 import *

CHILDREN=set()


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R42 stopped; completed stages and32-step optimizer checkpoints retained.')


class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):raise ValueError('Use unique physical GPU IDs, e.g.2,3')
        self.path=Path('.work/r42/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',VLLM_ENABLE_V1_MULTIPROCESSING='0',
            PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
        self.tasks=['setup','data']+[f'{act}_{n}' for n in RETAINED for act in ('package','restore')]
        self.tasks+=['rollout_parent_s4205','rollout_parent_s4206','rollout_hidden_s4205','assemble_initial','importance','budget_build']
        self.tasks+=['restore_'+n for n in B_ARMS]
        for s in SNAPSHOTS:
            self.tasks+=['train_'+n+f'_s{s}' for n in A_ARMS]
            for n in A_ARMS:
                self.tasks += [f'{act}_{n}_s{s}' for act in ('package','restore','dev')]
            if s==SNAPSHOTS[0]:self.tasks += ['rollout_'+n for n in A_ARMS]+['assemble_'+n for n in A_ARMS]
        self.tasks+=['dev_'+n for n in (*RETAINED,*B_ARMS)] + ['nominate']
        for n in ('bf16',*RETAINED,*A_ARMS,*B_ARMS,'a_selected'):
            self.tasks += [n+'_main',n+'_formal',n+'_audit_s4220',n+'_audit_s4230']
        self.tasks+=['collect','cleanup']
    def mark(self,key,value='done'):
        if key not in self.tasks:raise ValueError('Unknown stage '+key)
        self.state['done'][key]=value;atomic_json(self.path,self.state)
        print(f'[R42 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | {(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)
    def launch(self,key,argv,gpu=None):
        path=EVIDENCE/'logs'/f'{key}.log';path.parent.mkdir(parents=True,exist_ok=True)
        handle=path.open('a');handle.write(f'\nR42 {time.ctime()} GPU {gpu}: {list(map(str,argv))}\n');handle.flush()
        env=dict(self.env)
        if gpu is not None:env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[R42] {key}: {path}'+(f' GPU {gpu}' if gpu is not None else ''),flush=True)
        child=subprocess.Popen(list(map(str,argv)),stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        child.log_path=path;child.log_handle=handle;CHILDREN.add(child);return child
    def wait(self,jobs,mark=True):
        failed=[];last=time.monotonic()
        while jobs:
            for key,child in list(jobs.items()):
                if child.poll() is None:continue
                child.log_handle.close();CHILDREN.discard(child);del jobs[key]
                if child.returncode:
                    failed.append(key);print(f'[R42 FAILED NOW] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-35:]),flush=True)
                    print('Independent active jobs may finish; no later wave will start.',flush=True)
                elif mark:self.mark(key)
            if jobs:
                if time.monotonic()-last>=1800:
                    print('[R42 heartbeat] active: '+', '.join(jobs)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'; rerun the same command. No blind cleanup.')
    def run(self,key,argv,gpu=None):
        if key not in self.state['done']:self.wait({key:self.launch(key,argv,gpu)})
    def parallel(self,jobs):
        jobs=[j for j in jobs if j[0] not in self.state['done']]
        for i in range(0,len(jobs),len(self.gpus)):
            self.wait({key:self.launch(key,cmd,gpu) for (key,cmd),gpu in zip(jobs[i:i+len(self.gpus)],self.gpus)})
    def restore(self,name):self.run('restore_'+name,[sys.executable,'scripts/204_package_round42.py',name,'--restore'])
    def fits(self,name):return json.loads((EVIDENCE/f'package_{name}.json').read_text())['status']=='SIZE_PASS'
    def evaluate(self,key,name,dataset,seed=4210,ids=False):
        if key in self.state['done']:return
        model=SOURCE if name=='bf16' else ROOT/'restores'/name
        wanted=read_rows(DATA/dataset);count=min(len(wanted),len(self.gpus));base=EVIDENCE/'shards'/key/f'n{count}';jobs={}
        # If the dev-selected snapshot is the already tested final endpoint,
        # reuse that exact run, not an unnecessary stochastic duplicate.
        for previous in sorted(EVIDENCE.glob('*/summary.json')):
            receipt=json.loads(previous.read_text())
            if (receipt.get('model'),receipt.get('seed'),receipt.get('dataset'))!=(name,seed,dataset):continue
            rows=read_rows(previous.parent/'generations.jsonl')
            if len(rows)!=len(wanted) or {r['example_id'] for r in rows}!={r['example_id'] for r in wanted}:continue
            if ids and not all('generated_token_ids' in r for r in rows):continue
            write_rows(EVIDENCE/key/'generations.jsonl',rows)
            atomic_json(EVIDENCE/key/'summary.json',{**receipt,'reused_from':previous.parent.name})
            self.mark(key,'reused identical model/data/seed');return
        for i,gpu in enumerate(self.gpus[:count]):
            dest=base/f'shard{i}';expected={r['example_id'] for r in wanted[i::count]}
            if (dest/'generations.jsonl').exists():
                try:cached=read_rows(dest/'generations.jsonl')
                except (ValueError,KeyError):cached=[]
                if len(cached)==len(expected) and {r['example_id'] for r in cached}==expected and (not ids or all('generated_token_ids' in r for r in cached)):continue
            argv=[sys.executable,'scripts/188_eval_week5_budget.py','--model',model,'--examples',DATA/dataset,
                '--output',dest,'--shard',i,'--shards',count,'--seed',seed]
            if ids:argv+=['--save-token-ids']
            jobs[f'{key}_shard{i}']=self.launch(f'{key}_shard{i}',argv,gpu)
        self.wait(jobs,False);merged=[]
        for i in range(count):
            for r in read_rows(base/f'shard{i}/generations.jsonl'):
                row=dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],predicted=r['prediction'],
                    response=r['text'],correct=r['correct'],finished=r['finished'],num_generated_tokens=r['tokens'],
                    finish_reason=r.get('finish_reason'),stop_reason=r.get('stop_reason'))
                if ids:row.update(prompt_token_ids=r['prompt_token_ids'],generated_token_ids=r['generated_token_ids'])
                merged.append(row)
        if len(merged)!=len(wanted) or {r['example_id'] for r in merged}!={r['example_id'] for r in wanted}:raise RuntimeError('Incomplete merged evaluation '+key)
        write_rows(EVIDENCE/key/'generations.jsonl',merged)
        atomic_json(EVIDENCE/key/'summary.json',{**summary(merged),'model':name,'seed':seed,'dataset':dataset,
            'policy':'full-vocab BF16 TA-style32000, T1/p.95/k20/pp1.5/rp1; existing vLLM0.19.1, not official certification'})
        self.mark(key)
    def execute(self):
        py=sys.executable
        self.run('setup',['bash','scripts/setup_round42.sh']);self.run('data',[py,'scripts/201_prepare_round42.py','data'])
        for name in RETAINED:
            self.run('package_'+name,[py,'scripts/204_package_round42.py',name]);self.restore(name)
        for key,name,seed in [('rollout_parent_s4205','a_parent',4205),('rollout_parent_s4206','a_parent',4206),('rollout_hidden_s4205','a_hidden',4205)]:
            self.evaluate(key,name,'rollout512.jsonl',seed,True)
        self.run('assemble_initial',[py,'scripts/201_prepare_round42.py','assemble'])
        self.run('importance',[py,'scripts/203_budget_round42.py','capture'],self.gpus[0])
        self.run('budget_build',[py,'scripts/203_budget_round42.py','build'])
        for name in B_ARMS:
            if self.fits(name):self.restore(name)
            elif 'restore_'+name not in self.state['done']:self.mark('restore_'+name,'SKIPPED: measured SIZE_REJECTED')
        for s in SNAPSHOTS:
            self.parallel([(f'train_{n}_s{s}',[py,'scripts/202_train_round42.py',n,'--until',s]) for n in A_ARMS])
            for n in A_ARMS:
                key=f'{n}_s{s}';self.run('package_'+key,[py,'scripts/204_package_round42.py',key]);self.restore(key)
                self.evaluate('dev_'+key,key,'dev128.jsonl')
            if s==SNAPSHOTS[0]:
                for n in A_ARMS:self.evaluate('rollout_'+n,f'{n}_s{s}','rollout512.jsonl',4215,True)
                for n in A_ARMS:self.run('assemble_'+n,[py,'scripts/201_prepare_round42.py','assemble','--arm',n])
        for n in (*RETAINED,*B_ARMS):
            if n in B_ARMS and not self.fits(n):
                if 'dev_'+n not in self.state['done']:self.mark('dev_'+n,'SKIPPED: measured SIZE_REJECTED')
            else:self.evaluate('dev_'+n,n,'dev128.jsonl')
        selected={}
        for n in A_ARMS:
            candidates=[f'{n}_s{s}' for s in SNAPSHOTS if self.fits(f'{n}_s{s}')]
            selected[n]=min(candidates,key=lambda k:(-json.loads((EVIDENCE/('dev_'+k)/'summary.json').read_text())['accuracy'],k)) if candidates else None
        eligible=[k for k in selected.values() if k]
        winner=min(eligible,key=lambda k:(-json.loads((EVIDENCE/('dev_'+k)/'summary.json').read_text())['accuracy'],k)) if eligible else None
        nomination=dict(selected=selected,winner=winner,
            rule='Eligible midpoint/final selected per arm and globally by dev128/lexical tie. Additionally all final6144 endpoints tested for equal-step causal contrasts; oversize endpoints remain research only.')
        if 'nominate' in self.state['done']:
            if json.loads((EVIDENCE/'nomination.json').read_text())!=nomination:raise RuntimeError('Nomination changed')
        else:atomic_json(EVIDENCE/'nomination.json',nomination);self.mark('nominate')
        models={'bf16':'bf16',**{n:n for n in RETAINED},**{n:f'{n}_s{STEPS}' for n in A_ARMS},
            **{n:n if self.fits(n) else None for n in B_ARMS},'a_selected':winner}
        for key,name in models.items():
            for suffix,data,seed in [('_main','main.jsonl',4210),('_formal','formal_holdout.jsonl',4210),
                                     ('_audit_s4220','audit256.jsonl',4220),('_audit_s4230','audit256.jsonl',4230)]:
                stage=key+suffix
                if name:self.evaluate(stage,name,data,seed)
                elif stage not in self.state['done']:self.mark(stage,'SKIPPED: no size-eligible candidate')
        self.run('collect',[py,'scripts/206_collect_round42.py'])
        if 'cleanup' not in self.state['done']:
            if not self.args.keep_restores:
                for folder in ('restores','learning'):
                    path=ROOT/folder
                    if path.is_symlink():raise RuntimeError('Refuse cleanup through symlink')
                    if path.exists():shutil.rmtree(path)
                print('Removed completed R42 BF16 restores/optimizer states; all packed candidates/evidence retained.',flush=True)
            self.mark('cleanup','kept' if self.args.keep_restores else 'removed reproducible intermediates')
        print((EVIDENCE/'final-evidence.txt').read_text());print('ROUND 42 COMPLETE. No upload or automatic checkpoint.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpus');p.add_argument('traces',nargs='?',default='data/traces.jsonl')
    p.add_argument('--keep-restores',action='store_true');p.add_argument('--plan',action='store_true');a=p.parse_args()
    if a.plan:
        r=Runner(a)
        for i,name in enumerate(r.tasks,1):print(f'{i:3}/{len(r.tasks)} {name}')
    else:
        lock=Path('.work/r42/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('w') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
            Runner(a).execute()
