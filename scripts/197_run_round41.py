#!/usr/bin/env python3
"""Resumable R41 research suite; explicit skipped arms and30-minute heartbeats."""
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
from eaimath.frontier41 import *

CHILDREN=set()


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R41 stopped; completed stages and128-step training checkpoints retained')


class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):raise ValueError('Use unique physical GPU IDs, e.g.2,3')
        self.path=Path('.work/r41/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTORCH_ALLOC_CONF='expandable_segments:True')
        self.tasks=['setup','data']
        self.tasks += [f'{action}_{n}' for n in RETAINED for action in ('package','restore')]
        self.tasks += ['b_acquire','assemble']+['train_'+a for a in A_ARMS+B_ARMS]
        self.tasks += [f'{action}_{n}' for n in A_ARMS+B_ARMS for action in ('package','restore')]
        self.tasks += [f'legacy_{n}_s{s}' for n in ('r39_parent','r40_ce','r40_diverse') for s in (4010,4020)]
        self.tasks += [n+'_dev' for n in (*RETAINED,*A_ARMS,*B_ARMS)]
        self.tasks += ['nominate']
        for n in ('bf16','r39_parent','r40_ce','r40_hidden','a_nominee1','a_nominee2','x_gdn','r34','week5_b','b_nominee1','b_nominee2'):
            self.tasks += [n+'_main',*(f'{n}_audit_s{s}' for s in (4110,4120))]
        self.tasks+=['collect','cleanup']
    def mark(self,key,value='done'):
        self.state['done'][key]=value;atomic_json(self.path,self.state)
        print(f'[R41 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | {(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)
    def launch(self,key,argv,gpu=None):
        path=EVIDENCE/'logs'/f'{key}.log';path.parent.mkdir(parents=True,exist_ok=True)
        handle=path.open('a');handle.write(f'\nR41 {time.ctime()} GPU {gpu}: {list(map(str,argv))}\n');handle.flush()
        env=dict(self.env)
        if gpu is not None:env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[R41] {key}: {path}'+(f' GPU {gpu}' if gpu is not None else ''),flush=True)
        child=subprocess.Popen(list(map(str,argv)),stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        child.log_path=path;child.log_handle=handle;CHILDREN.add(child);return child
    def wait(self,jobs,mark=True):
        failed=[];last=time.monotonic()
        while jobs:
            for key,child in list(jobs.items()):
                if child.poll() is None:continue
                child.log_handle.close();CHILDREN.discard(child);del jobs[key]
                if child.returncode:
                    failed.append(key);print(f'[R41 FAILED NOW] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-30:]),flush=True)
                elif mark:self.mark(key)
            if jobs:
                if time.monotonic()-last>=1800:
                    print('[R41 heartbeat] active: '+', '.join(jobs)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'; rerun same command. No successful stages discarded.')
    def run(self,key,argv,gpu=None):
        if key not in self.state['done']:self.wait({key:self.launch(key,argv,gpu)})
    def parallel(self,jobs):
        jobs=[j for j in jobs if j[0] not in self.state['done']]
        for i in range(0,len(jobs),len(self.gpus)):
            self.wait({key:self.launch(key,cmd,gpu) for (key,cmd),gpu in zip(jobs[i:i+len(self.gpus)],self.gpus)})
    def restore(self,name):
        # Atomic complete-directory publication; oversized research stays explicitly labelled.
        self.run('restore_'+name,[sys.executable,'scripts/196_package_round41.py',name,'--restore'])
    def evaluate(self,key,name,dataset,seed=4108,legacy=False):
        if key in self.state['done']:return
        model=SOURCE if name=='bf16' else ROOT/'restores'/name
        data=DATA/dataset;wanted=read_rows(data);count=min(len(wanted),len(self.gpus));jobs={}
        base=EVIDENCE/'shards'/key/f'n{count}'
        for i,gpu in enumerate(self.gpus[:count]):
            dest=base/f'shard{i}';expected={r['example_id'] for r in wanted[i::count]}
            cached=(dest/key if count==1 else dest/f'{key}_shard{i}of{count}') if legacy else dest
            if (cached/'generations.jsonl').exists():
                try:rs=read_rows(cached/'generations.jsonl')
                except (ValueError,KeyError):rs=[]
                if len(rs)==len(expected) and {r['example_id'] for r in rs}==expected:continue
            if legacy:
                actual=dest/key if count==1 else dest/f'{key}_shard{i}of{count}'
                argv=[sys.executable,'scripts/02_baseline_eval.py','--model',model,'--examples-file',data,
                    '--output-dir',dest,'--run-name',key,'--backend','vllm','--max-new-tokens',32768,
                    '--temperature',1,'--top-p',1,'--top-k',-1,'--repetition-penalty',1,'--presence-penalty',0,
                    '--gpu-memory-utilization',.92,'--vllm-max-num-seqs',32,'--enable-thinking','--seed',seed,
                    '--vocab-keep-file',ROOT/'legacy-keep.json','--stop-token-id',248044,'--stop-token-id',248046,
                    '--num-shards',count,'--shard-index',i]
            else:
                argv=[sys.executable,'scripts/188_eval_week5_budget.py','--model',model,'--examples',data,
                    '--output',dest,'--shard',i,'--shards',count,'--seed',seed]
            jobs[f'{key}_shard{i}']=self.launch(f'{key}_shard{i}',argv,gpu)
        self.wait(jobs,False)
        merged=[]
        for i in range(count):
            dest=base/f'shard{i}'
            if legacy:
                actual=dest/key if count==1 else dest/f'{key}_shard{i}of{count}'
                rows=read_rows(actual/'generations.jsonl')
            else:
                rows=[dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],predicted=r['prediction'],
                    response=r['text'],correct=r['correct'],finished=r['finished'],num_generated_tokens=r['tokens'],
                    finish_reason=r.get('finish_reason'),stop_reason=r.get('stop_reason'),final_token_ids=r.get('final_token_ids'))
                    for r in read_rows(dest/'generations.jsonl')]
            merged+=rows
        if len(merged)!=len(wanted) or {r['example_id'] for r in merged}!={r['example_id'] for r in wanted}:raise RuntimeError('Incomplete merged eval '+key)
        write_rows(EVIDENCE/key/'generations.jsonl',merged)
        atomic_json(EVIDENCE/key/'summary.json',{**summary(merged),'model':name,'seed':seed,'dataset':dataset,
            'policy':'legacy neutral masked32768' if legacy else 'full-vocab TA-style32000; research vLLM0.19.1, not official certification'})
        self.mark(key)
    def execute(self):
        py=sys.executable
        self.run('setup',['bash','scripts/setup_round41.sh']);self.run('data',[py,'scripts/194_prepare_round41.py','data'])
        # Only retained input vocabulary for the explicit old-policy diagnostic.
        import torch
        old=torch.load(RETAINED['r39_parent'],map_location='cpu',weights_only=False)
        atomic_json(ROOT/'legacy-keep.json',old['keep_ids'].tolist());del old
        for name in RETAINED:
            self.run('package_'+name,[py,'scripts/196_package_round41.py',name]);self.restore(name)
        self.parallel([('train_'+a,[py,'scripts/195_train_round41.py',a]) for a in A_ARMS])
        self.evaluate('b_acquire','week5_b','b_pool.jsonl',4105)
        self.run('assemble',[py,'scripts/194_prepare_round41.py','assemble'])
        adequate=json.loads((EVIDENCE/'acquisition.json').read_text())['status']=='READY'
        enabled=B_ARMS if adequate else ()
        if not adequate:
            print('[R41 EXPLICIT SKIP] B data remains inadequate; no tiny-pool substitute.',flush=True)
            for a in B_ARMS:
                for key in ('train_'+a,'package_'+a,'restore_'+a,a+'_dev'):self.mark(key,'SKIPPED: acquisition below predeclared distinct-ID floors')
        self.parallel([('train_'+a,[py,'scripts/195_train_round41.py',a]) for a in enabled])
        for a in A_ARMS+enabled:
            self.run('package_'+a,[py,'scripts/196_package_round41.py',a]);self.restore(a)
        for name in ('r39_parent','r40_ce','r40_diverse'):
            for seed in (4010,4020):self.evaluate(f'legacy_{name}_s{seed}',name,'legacy300.jsonl',seed,True)
        for name in (*RETAINED,*A_ARMS,*enabled):self.evaluate(name+'_dev',name,'dev100.jsonl')
        def score(name):return json.loads((EVIDENCE/(name+'_dev')/'summary.json').read_text())['accuracy']
        selected=dict(a=sorted(A_ARMS,key=lambda a:(-score(a),a))[:2],b=sorted(enabled,key=lambda a:(-score(a),a))[:2],
            rule='New arms only; dev100 accuracy, lexical tie. Frozen before independent audit. Size labels reported separately, no automatic promotion.')
        if 'nominate' in self.state['done']:
            if json.loads((EVIDENCE/'nomination.json').read_text())!=selected:raise RuntimeError('Nomination changed')
        else:atomic_json(EVIDENCE/'nomination.json',selected);self.mark('nominate')
        models={n:n for n in ('bf16','r39_parent','r40_ce','r40_hidden','x_gdn','r34','week5_b')}
        for band in ('a','b'):
            for i in (1,2):
                key=f'{band}_nominee{i}'
                if len(selected[band])>=i:models[key]=selected[band][i-1]
                else:
                    for stage in [key+'_main',*(f'{key}_audit_s{s}' for s in (4110,4120))]:self.mark(stage,'SKIPPED: no adequately trained B arm')
        for key,name in models.items():
            self.evaluate(key+'_main',name,'main.jsonl')
            for seed in (4110,4120):self.evaluate(f'{key}_audit_s{seed}',name,'audit200.jsonl',seed)
        self.run('collect',[py,'scripts/198_collect_round41.py'])
        if 'cleanup' not in self.state['done']:
            if not self.args.keep_restores:
                for folder in ('restores','learning'):
                    path=ROOT/folder
                    if path.is_symlink():raise RuntimeError('Refuse cleanup through symlink')
                    if path.exists():shutil.rmtree(path)
                print('Removed reproducible R41 restores/optimizer state only; artifacts, packages and evidence retained.',flush=True)
            self.mark('cleanup','kept intermediates' if self.args.keep_restores else 'removed completed intermediates')
        print((EVIDENCE/'final-evidence.txt').read_text());print('ROUND 41 COMPLETE. No upload or automatic frontier/checkpoint claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpus');p.add_argument('traces',nargs='?',default='data/traces.jsonl');p.add_argument('--keep-restores',action='store_true');args=p.parse_args()
    lock=Path('.work/r41/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        Runner(args).execute()
