#!/usr/bin/env python3
"""R45 resumable B/C causal diagnostics and verified-repair suite."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from eaimath import frontier45 as f
from eaimath.frontier41 import summary

CHILDREN=set()
PANELS=(('main','main.jsonl',4510),('gsm','gsm.jsonl',4510),('contest','contest.jsonl',4510))


def tasks():
    stages=['setup','data','source']+['dev_'+n for n in ('b','c','short','original','c_short6')]
    stages+=['build_'+f.DIAGNOSTIC,'dev_'+f.DIAGNOSTIC,'lexical_decision']
    for name in f.CHEAP:stages+=['build_'+name,'dev_'+name]
    for band in f.PARENTS:
        stages += [f'rollout_{band}_s{s}' for s in (4501,4502)]+['mine_'+band]
    stages+=['train_'+n for n in f.ARMS]
    for name in f.ARMS:stages+=['package_'+name,'dev_'+name]
    stages+=['nominate']
    for name in ('b','c','short','original','b_winner','c_winner'):
        stages += [name+'_'+panel for panel,_,_ in PANELS]
    for name in ('b','c','b_winner','c_winner'):
        stages += [name+'_'+panel+'_s4520' for panel in ('gsm','contest')]
    return stages+['collect','cleanup']


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R45 stopped. Successful stages/shards and 64-step training snapshots retained.')


class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',');self.tasks=tasks()
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):
            raise ValueError('Use unique physical GPU IDs, e.g. 2,3')
        if not 0<args.gpu_memory_utilization<=1 or args.max_num_seqs<1:raise ValueError('Invalid GPU settings')
        self.path=Path('.work/r45/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
            VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
    def mark(self,key,value='done'):
        if key not in self.tasks:raise ValueError('Unknown stage '+key)
        self.state['done'][key]=value;f.atomic_json(self.path,self.state)
        print(f'[R45 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | '
              f'{(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)
    def skip(self,key,why):
        if key not in self.state['done']:self.mark(key,'SKIPPED: '+why)
    def launch(self,key,cmd,gpu=None):
        path=f.EVIDENCE/'logs'/f'{key}.log';path.parent.mkdir(parents=True,exist_ok=True)
        handle=path.open('a');handle.write(f'\nR45 {time.ctime()} GPU{gpu}: {cmd}\n');handle.flush()
        env=dict(self.env)
        if gpu is not None:env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[R45] {key}: {path}'+(f' GPU{gpu}' if gpu is not None else ''),flush=True)
        child=subprocess.Popen(list(map(str,cmd)),stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        child.log_path=path;child.log_handle=handle;CHILDREN.add(child);return child
    def wait(self,jobs,mark=True):
        failed=[];last=time.monotonic()
        while jobs:
            for key,child in list(jobs.items()):
                if child.poll() is None:continue
                child.log_handle.close();CHILDREN.discard(child);del jobs[key]
                if child.returncode:
                    failed.append(key)
                    print(f'[R45 FAILED NOW] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-40:]),flush=True)
                elif mark:self.mark(key)
            if jobs:
                if time.monotonic()-last>=1800:
                    print('[R45 heartbeat] active: '+', '.join(jobs)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'. Rerun the same command; successful work retained.')
    def run(self,key,cmd,gpu=None):
        if key not in self.state['done']:self.wait({key:self.launch(key,cmd,gpu)})
    def restore(self,name):
        if not (f.ROOT/'restores'/name).exists():
            self.wait({'restore_'+name:self.launch('restore_'+name,
                [sys.executable,'scripts/230_prepare_round45.py','restore',name])},False)
    def evict(self,name):
        if self.args.keep_restores or name in f.PARENTS or name in ('short','original'):return
        path=f.ROOT/'restores'/name
        if path.is_symlink() or path.resolve()!=path.absolute():raise ValueError('Unsafe restore path')
        if path.exists():shutil.rmtree(path)
    def fits(self,name):
        if name in f.PARENTS:return True
        if name=='c_short6':
            from eaimath.week5_container import CEILINGS
            return f.C6_SHORT.stat().st_size<=CEILINGS[40]
        path=f.EVIDENCE/f'package_{name}.json'
        return path.exists() and json.loads(path.read_text())['status']=='SIZE_PASS'
    def evaluate(self,key,name,dataset,seed=4510,ids=False):
        if key in self.state['done']:return
        wanted=f.read_rows(f.DATA/dataset);root=f.EVIDENCE/'shards'/key
        if not wanted:raise ValueError('Empty evaluation')
        plan_path=root/'plan.json'
        identity=(json.loads((f.EVIDENCE/'original_source.json').read_text())['revision'] if name=='original' else
                  'retained-short2500' if name=='short' else f.sha(f.package_path(name)))
        contract=dict(model=name,identity=identity,data_sha=f.sha(f.DATA/dataset),seed=seed,ids=ids)
        if plan_path.exists():
            plan=json.loads(plan_path.read_text())
            if plan['contract']!=contract:raise ValueError('Evaluation identity changed: '+key)
            count=plan['shards']
        else:
            count=min(len(wanted),len(self.gpus));f.atomic_json(plan_path,dict(contract=contract,shards=count))
        pending=[]
        for i in range(count):
            dest=root/f'shard{i}';path=dest/'generations.jsonl'
            complete=False
            if path.exists() and (dest/'summary.json').exists():
                try:
                    cached=f.read_rows(path);expected={r['example_id'] for r in wanted[i::count]}
                    complete=(len(cached)==len(expected) and {r['example_id'] for r in cached}==expected
                        and all({'correct','text','tokens','finished','expected','prediction','problem'}<=r.keys() for r in cached)
                        and (not ids or all('prompt_token_ids' in r and 'generated_token_ids' in r for r in cached)))
                except (ValueError,KeyError):pass
            if not complete:pending.append((i,dest))
        if pending:
            if name not in ('short','original'):self.restore(name)
            model=f.SOURCE if name=='short' else f.original_path() if name=='original' else f.ROOT/'restores'/name
            print(f'[R45 resume] {key}: {count-len(pending)}/{count} shards cached; GPUs '+','.join(self.gpus),flush=True)
            for start in range(0,len(pending),len(self.gpus)):
                jobs={}
                for (i,dest),gpu in zip(pending[start:start+len(self.gpus)],self.gpus):
                    cmd=[sys.executable,'scripts/188_eval_week5_budget.py','--model',model,
                         '--examples',f.DATA/dataset,'--output',dest,'--shard',i,'--shards',count,'--seed',seed,
                         '--gpu-memory-utilization',self.args.gpu_memory_utilization,'--max-num-seqs',self.args.max_num_seqs]
                    if ids:cmd+=['--save-token-ids']
                    jobs[f'{key}_shard{i}']=self.launch(f'{key}_shard{i}',cmd,gpu)
                self.wait(jobs,False)
        merged=[];runtime=[]
        for i in range(count):
            runtime.append(json.loads((root/f'shard{i}/summary.json').read_text()))
            for r in f.read_rows(root/f'shard{i}/generations.jsonl'):
                row=dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],predicted=r['prediction'],
                    response=r['text'],correct=r['correct'],finished=r['finished'],num_generated_tokens=r['tokens'],
                    finish_reason=r.get('finish_reason'))
                if ids:row.update(prompt_token_ids=r['prompt_token_ids'],generated_token_ids=r['generated_token_ids'])
                merged.append(row)
        if len(merged)!=len(wanted) or {r['example_id'] for r in merged}!={r['example_id'] for r in wanted}:
            raise ValueError('Incomplete merged IDs')
        f.write_rows(f.EVIDENCE/key/'generations.jsonl',merged)
        f.atomic_json(f.EVIDENCE/key/'summary.json',dict(**summary(merged),model=name,seed=seed,dataset=dataset,
            identity=identity,shard_runtime=runtime,eligible=name not in ('short','original',f.DIAGNOSTIC) and self.fits(name),
            policy='full-vocab BF16 thinking; T1 p.95 k20 pp1.5 rp1;32000/question; local vLLM, not official certification'))
        self.mark(key)
    def execute(self):
        py=sys.executable;prep='scripts/230_prepare_round45.py';train='scripts/231_train_round45.py'
        if 'cleanup' in self.state['done']:
            print((f.EVIDENCE/'final-evidence.txt').read_text());return
        for key,cmd in [('setup',['bash','scripts/setup_round45.sh']),('data',[py,prep,'data']),('source',[py,prep,'source'])]:
            self.run(key,cmd)
        for name in ('b','c','short','original','c_short6'):
            if 'dev_'+name in self.state['done']:continue
            self.evaluate('dev_'+name,name,'dev.jsonl');self.evict(name)
        self.run('build_'+f.DIAGNOSTIC,[py,prep,'build',f.DIAGNOSTIC])
        if 'dev_'+f.DIAGNOSTIC not in self.state['done']:
            self.evaluate('dev_'+f.DIAGNOSTIC,f.DIAGNOSTIC,'dev.jsonl');self.evict(f.DIAGNOSTIC)
        if 'lexical_decision' not in self.state['done']:
            baseline=json.loads((f.EVIDENCE/'dev_b/summary.json').read_text())
            diag=json.loads((f.EVIDENCE/f'dev_{f.DIAGNOSTIC}/summary.json').read_text())
            f.atomic_json(f.EVIDENCE/'lexical_decision.json',dict(promote=diag['correct']>=baseline['correct']+3,
                net_correct=diag['correct']-baseline['correct'],rule='>=3 extra correct on frozen dev; exploratory single seed, not significance'))
            self.mark('lexical_decision')
        promote=json.loads((f.EVIDENCE/'lexical_decision.json').read_text())['promote']
        for name in f.CHEAP:
            if 'dev_'+name in self.state['done']:continue
            if name=='b_token_rows' and not promote:
                for act in ('build','dev'):self.skip(act+'_'+name,'embedding diagnostic did not meet predeclared gate')
                continue
            self.run('build_'+name,[py,prep,'build',name])
            if self.fits(name):self.evaluate('dev_'+name,name,'dev.jsonl');self.evict(name)
            else:self.skip('dev_'+name,'physical size rejected')
        for band in f.PARENTS:
            for seed in (4501,4502):self.evaluate(f'rollout_{band}_s{seed}',band,'rollout.jsonl',seed,True)
            self.run('mine_'+band,[py,prep,'mine',band])
        pending=[n for n in f.ARMS if 'train_'+n not in self.state['done']]
        for start in range(0,len(pending),len(self.gpus)):
            batch=pending[start:start+len(self.gpus)]
            for band in dict.fromkeys(f.ARMS[n]['band'] for n in batch):self.restore(band)
            self.wait({'train_'+n:self.launch('train_'+n,[py,train,'train',n],gpu) for n,gpu in zip(batch,self.gpus)})
        for name in f.ARMS:
            if 'dev_'+name in self.state['done']:continue
            result=json.loads((f.EVIDENCE/f'train_{name}.json').read_text())
            if result['status']!='TRAINED':
                for act in ('package','dev'):self.skip(act+'_'+name,result['status'])
                continue
            self.run('package_'+name,[py,train,'package',name])
            if self.fits(name):self.evaluate('dev_'+name,name,'dev.jsonl');self.evict(name)
            else:self.skip('dev_'+name,'physical size rejected')
        if 'nominate' not in self.state['done']:
            scores={p.parent.name[4:]:json.loads(p.read_text()) for p in f.EVIDENCE.glob('dev_*/summary.json')}
            f.atomic_json(f.EVIDENCE/'nomination.json',dict(selected=f.choose_nominees(scores),
                rule='Dev-only best eligible candidate/band, within2pp accuracy and4pp truncation of parent. No guarantee of win.'))
            self.mark('nominate')
        chosen=json.loads((f.EVIDENCE/'nomination.json').read_text())['selected']
        roster=dict(b='b',c='c',short='short',original='original',b_winner=chosen['b'],c_winner=chosen['c'])
        for alias,name in roster.items():
            panels=list(PANELS)
            if alias in ('b','c','b_winner','c_winner'):
                panels += [(p+'_s4520',p+'.jsonl',4520) for p in ('gsm','contest')]
            if all(alias+'_'+suffix in self.state['done'] for suffix,_,_ in panels):continue
            for suffix,dataset,seed in panels:
                if name:self.evaluate(alias+'_'+suffix,name,dataset,seed)
                else:self.skip(alias+'_'+suffix,'no eligible nominee')
            if name:self.evict(name)
        self.run('collect',[py,'scripts/233_collect_round45.py'])
        if not self.args.keep_restores:
            path=f.ROOT/'restores'
            if path.is_symlink() or path.resolve()!=path.absolute():raise ValueError('Unsafe cleanup path')
            if path.exists():shutil.rmtree(path)
            for name in f.ARMS:
                path=f.ROOT/'learning'/name/'resume.pt'
                if path.is_file() and not path.is_symlink():path.unlink()
            print('Removed only R45 decoded copies and optimizer snapshots; compressed candidates/final factors/evidence retained.')
        self.mark('cleanup');print((f.EVIDENCE/'final-evidence.txt').read_text());print('ROUND 45 COMPLETE')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus')
    p.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Legacy positional argument; R45 uses frozen natural pool')
    p.add_argument('--gpu-memory-utilization',type=float,default=.92);p.add_argument('--max-num-seqs',type=int,default=32)
    p.add_argument('--keep-restores',action='store_true');p.add_argument('--plan',action='store_true');args=p.parse_args()
    runner=Runner(args)
    if args.plan:
        for i,key in enumerate(runner.tasks,1):print(f'{i}/{len(runner.tasks)} {key}')
    else:
        lock=Path('.work/r45/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
            runner.execute()
