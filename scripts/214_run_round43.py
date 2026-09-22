#!/usr/bin/env python3
"""R43 six-treatment run, accepted-update pilots and independent transfer."""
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
from eaimath.frontier43 import *

CHILDREN=set()

def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R43 stopped; completed transactions/stages/shards retained.')

class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):raise ValueError('Use unique physical GPU IDs')
        self.path=Path('.work/r43/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',VLLM_ENABLE_V1_MULTIPROCESSING='0',
            PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
        self.tasks=['setup','data']
        self.tasks += [f'{act}_{n}' for n in RETAINED for act in ('package','restore')]
        self.tasks += ['dev_a_parent']
        for s in SNAPSHOTS:
            self.tasks += [f'{act}_{n}_s{s}' for n in A_ARMS for act in ('train','package','restore','dev')]
            if s==SNAPSHOTS[0]:self.tasks+=['pilot_decision']
        self.tasks += [f'{act}_{n}' for n in B_ARMS for act in ('train','package','restore','dev')]
        self.tasks += ['nominate']
        for n in ('bf16',*RETAINED,*A_ARMS,*B_ARMS):
            self.tasks += [n+s for s in ('_main','_formal','_gsm_s4320','_gsm_s4330','_audit_diagnostic')]
        self.tasks += ['collect','cleanup']
    def mark(self,key,value='done'):
        if key not in self.tasks:raise ValueError('Unknown stage '+key)
        self.state['done'][key]=value;atomic_json(self.path,self.state)
        print(f'[R43 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | {(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)
    def launch(self,key,argv,gpu=None):
        path=EVIDENCE/'logs'/f'{key}.log';path.parent.mkdir(parents=True,exist_ok=True)
        handle=path.open('a');handle.write(f'\nR43 {time.ctime()} GPU {gpu}: {list(map(str,argv))}\n');handle.flush()
        env=dict(self.env)
        if gpu is not None:env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[R43] {key}: {path}'+(f' GPU {gpu}' if gpu is not None else ''),flush=True)
        child=subprocess.Popen(list(map(str,argv)),stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        child.log_path=path;child.log_handle=handle;CHILDREN.add(child);return child
    def wait(self,jobs,mark=True):
        failed=[];last=time.monotonic()
        while jobs:
            for key,child in list(jobs.items()):
                if child.poll() is None:continue
                child.log_handle.close();CHILDREN.discard(child);del jobs[key]
                if child.returncode:
                    failed.append(key);print(f'[R43 FAILED NOW] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-35:]),flush=True)
                    print('Independent active jobs may finish; no later wave will start.',flush=True)
                elif mark:self.mark(key)
            if jobs:
                if time.monotonic()-last>=1800:
                    print('[R43 heartbeat] active: '+', '.join(jobs)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'; rerun the same command. No blind cleanup.')
    def run(self,key,argv,gpu=None):
        if key not in self.state['done']:self.wait({key:self.launch(key,argv,gpu)})
    def parallel(self,jobs):
        jobs=[j for j in jobs if j[0] not in self.state['done']]
        for i in range(0,len(jobs),len(self.gpus)):
            self.wait({key:self.launch(key,cmd,gpu) for (key,cmd),gpu in zip(jobs[i:i+len(self.gpus)],self.gpus)})
    def restore(self,name):self.run('restore_'+name,[sys.executable,'scripts/213_package_round43.py',name,'--restore'])
    def fits(self,name):return json.loads((EVIDENCE/f'package_{name}.json').read_text())['status']=='SIZE_PASS'
    def evaluate(self,key,name,dataset,seed=4310,ids=False):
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
    def skip(self,key,reason):
        if key not in self.state['done']:self.mark(key,'SKIPPED: '+reason)

    def execute(self):
        py=sys.executable
        self.run('setup',['bash','scripts/setup_round43.sh'])
        self.run('data',[py,'scripts/210_prepare_round43.py'])
        for n in RETAINED:
            self.run('package_'+n,[py,'scripts/213_package_round43.py',n]);self.restore(n)
        self.evaluate('dev_a_parent','a_parent','dev128.jsonl')
        for s in SNAPSHOTS:
            permitted=list(A_ARMS) if s==SNAPSHOTS[0] else json.loads((EVIDENCE/'pilot_decision.json').read_text())['continue']
            self.parallel([(f'train_{n}_s{s}',[py,'scripts/211_train_round43_a.py',n,'--until',s]) for n in permitted])
            for n in A_ARMS:
                key=f'{n}_s{s}'
                if n not in permitted:
                    for act in ('train','package','restore','dev'):self.skip(act+'_'+key,'pilot did not earn continuation')
                    continue
                self.run('package_'+key,[py,'scripts/213_package_round43.py',key])
                if self.fits(key):
                    self.restore(key);self.evaluate('dev_'+key,key,'dev128.jsonl')
                else:
                    self.skip('restore_'+key,'physical size rejected');self.skip('dev_'+key,'physical size rejected')
            if s==SNAPSHOTS[0]:
                parent=json.loads((EVIDENCE/'dev_a_parent/summary.json').read_text());decisions={}
                for n in A_ARMS:
                    key=f'{n}_s{s}';p=EVIDENCE/f'dev_{key}/summary.json'
                    r=json.loads(p.read_text()) if p.exists() else None
                    train=json.loads((EVIDENCE/f'train_{key}.json').read_text())
                    accepted=sum(h['accepted'] for h in train['history'])
                    go=bool(r and not train['stopped'] and accepted and
                        r['accuracy']>=parent['accuracy']-.08 and r['trunc']<=parent['trunc']+.15)
                    decisions[n]=dict(continue_training=go,accepted=accepted,dev=r,training_stopped=train['stopped'])
                report={'continue':[n for n,d in decisions.items() if d['continue_training']], 'decisions':decisions,
                    'rule':'At least one accepted transaction; no 15% loss-collapse stop; physical fit; dev within 8pp accuracy/15pp truncation of same-seed parent. This is a collapse gate, not significance.'}
                atomic_json(EVIDENCE/'pilot_decision.json',report)
                if 'pilot_decision' not in self.state['done']:self.mark('pilot_decision')
        self.parallel([('train_'+n,[py,'scripts/212_exchange_round43_b.py',n]) for n in B_ARMS])
        for n in B_ARMS:
            self.run('package_'+n,[py,'scripts/213_package_round43.py',n])
            if self.fits(n):
                self.restore(n);self.evaluate('dev_'+n,n,'dev128.jsonl')
            else:
                self.skip('restore_'+n,'physical size rejected');self.skip('dev_'+n,'physical size rejected')
        selected={}
        for n in A_ARMS:
            candidates=[f'{n}_s{s}' for s in SNAPSHOTS if (EVIDENCE/f'dev_{n}_s{s}/summary.json').exists()
                and not json.loads((EVIDENCE/f'train_{n}_s{s}.json').read_text())['stopped']
                and any(h['accepted'] for h in json.loads((EVIDENCE/f'train_{n}_s{s}.json').read_text())['history'])]
            parent=json.loads((EVIDENCE/'dev_a_parent/summary.json').read_text())
            candidates=[k for k in candidates if json.loads((EVIDENCE/f'dev_{k}/summary.json').read_text())['accuracy']>=parent['accuracy']-.08]
            selected[n]=min(candidates,key=lambda k:(-json.loads((EVIDENCE/f'dev_{k}/summary.json').read_text())['accuracy'],k)) if candidates else None
        report=dict(selected=selected,rule='Dev-selected eligible non-collapsed endpoint per A arm; no external results used to nominate.')
        if (EVIDENCE/'nomination.json').exists() and json.loads((EVIDENCE/'nomination.json').read_text())!=report:raise RuntimeError('Frozen nomination changed')
        atomic_json(EVIDENCE/'nomination.json',report)
        if 'nominate' not in self.state['done']:self.mark('nominate')
        roster={'bf16':'bf16',**{n:n for n in RETAINED},**selected,**{n:n if self.fits(n) else None for n in B_ARMS}}
        for key,model in roster.items():
            for suffix,data,seed in [('_main','main.jsonl',4310),('_formal','formal.jsonl',4310),
                ('_gsm_s4320','gsm.jsonl',4320),('_gsm_s4330','gsm.jsonl',4330),
                ('_audit_diagnostic','audit_diagnostic.jsonl',4310)]:
                if model:self.evaluate(key+suffix,model,data,seed)
                else:self.skip(key+suffix,'no eligible non-collapsed endpoint')
        self.run('collect',[py,'scripts/215_collect_round43.py'])
        if 'cleanup' not in self.state['done']:
            if not self.args.keep_restores:
                for folder in ('restores','learning'):
                    path=ROOT/folder
                    if path.is_symlink():raise RuntimeError('Refuse cleanup through symlink')
                    if path.exists():shutil.rmtree(path)
                print('Removed only reproducible R43 BF16 restores and optimizer/resume states. All packed artifacts, packages and evidence retained.')
            self.mark('cleanup','kept' if self.args.keep_restores else 'removed reproducible intermediates')
        print((EVIDENCE/'final-evidence.txt').read_text());print('ROUND 43 COMPLETE. No submission or narrative checkpoint.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpus');p.add_argument('traces',nargs='?',default='data/traces.jsonl')
    p.add_argument('--keep-restores',action='store_true');p.add_argument('--plan',action='store_true');a=p.parse_args()
    if a.plan:
        r=Runner(a)
        for i,n in enumerate(r.tasks,1):print(f'{i:3}/{len(r.tasks)} {n}')
    else:
        path=Path('.work/r43/runner.lock');path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
            Runner(a).execute()
