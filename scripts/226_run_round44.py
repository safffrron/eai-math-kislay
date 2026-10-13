#!/usr/bin/env python3
"""Resumable R44, one independent worker per selected physical GPU."""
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
from pathlib import Path

from eaimath import frontier44 as f
from eaimath.frontier41 import summary

CHILDREN=set()


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError): os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R44 stopped; completed stages/shards and training resumes retained.')


def first(arm):
    return (arm.replace('refresh_jsd','static_jsd') if arm.endswith('refresh_jsd') else arm)+'_p1'


def tasks():
    result=['setup','data','c6']
    for name in (*f.PARENTS,'c_uniform6'):
        result += ['restore_'+name,'dev_'+name]
    for band in f.PARENTS: result += ['rollout_'+band,'assemble_'+band]
    for arm in f.ARMS:
        if arm.endswith('refresh_jsd'): continue
        result += [act+'_'+arm+'_p1' for act in ('train','package','restore','dev')]
    result+=['pilot']
    for arm in f.ARMS:
        if 'refresh' in arm: result+=['rollout_'+first(arm),'assemble_'+first(arm)]
        result += [act+'_'+arm+'_p2' for act in ('train','package','restore','dev')]
    result+=['nominate']
    for name in ('bf16',*f.PARENTS,'c_uniform6','a_winner1','a_winner2','b_winner1','b_winner2','c_winner1','c_winner2'):
        result += [name+'_'+panel for panel in ('main','gsm_s4410','gsm_s4420','contest_s4410','contest_s4420')]
    return result+['collect','cleanup']


class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):
            raise ValueError('Use unique physical GPU IDs, e.g. 2,3')
        self.tasks=tasks()
        if len(self.tasks)!=len(set(self.tasks)): raise ValueError('Duplicate stages')
        self.path=Path('.work/r44/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
            VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
    def mark(self,key,value='done'):
        if key not in self.tasks: raise ValueError('Unknown stage '+key)
        self.state['done'][key]=value;f.atomic_json(self.path,self.state)
        print(f'[R44 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | {(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)
    def launch(self,key,cmd,gpu=None):
        path=f.EVIDENCE/'logs'/f'{key}.log';path.parent.mkdir(parents=True,exist_ok=True)
        handle=path.open('a');handle.write(f'\nR44 {time.ctime()} GPU{gpu}: {list(map(str,cmd))}\n');handle.flush()
        env=dict(self.env)
        if gpu is not None: env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[R44] {key}: {path}'+(f' GPU{gpu}' if gpu is not None else ''),flush=True)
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
                    print(f'[R44 FAILED] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-40:]),flush=True)
                elif mark:self.mark(key)
            if jobs:
                if time.monotonic()-last>=1800:
                    print('[R44 heartbeat] active: '+', '.join(jobs)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'. Independent workers finished; rerun same command to resume.')
    def run(self,key,cmd,gpu=None):
        if key not in self.state['done']:self.wait({key:self.launch(key,cmd,gpu)})
    def parallel(self,jobs):
        jobs=[j for j in jobs if j[0] not in self.state['done']]
        for start in range(0,len(jobs),len(self.gpus)):
            self.wait({k:self.launch(k,c,g) for (k,c),g in zip(jobs[start:start+len(self.gpus)],self.gpus)})
    def skip(self,key,reason):
        if key not in self.state['done']:self.mark(key,'SKIPPED: '+reason)
    def fits(self,name):
        if name in f.PARENTS:return True
        path=f.EVIDENCE/f'package_{name}.json'
        return path.exists() and json.loads(path.read_text())['status']=='SIZE_PASS'
    def trained(self,name):
        path=f.EVIDENCE/f'train_{name}.json'
        return path.exists() and json.loads(path.read_text())['status']=='TRAINED'
    def restore(self,name):
        # Restores intentionally evicted between phases: recreate when needed,
        # without invalidating any completed generation stage or model identity.
        out=f.ROOT/'restores'/name
        if not out.exists() and 'restore_'+name in self.state['done']:
            self.wait({'recreate_'+name:self.launch('recreate_'+name,[sys.executable,'scripts/224_prepare_round44.py','restore',name])},False)
        else:self.run('restore_'+name,[sys.executable,'scripts/224_prepare_round44.py','restore',name])
    def evict(self,name):
        if self.args.keep_restores or name in f.PARENTS:return
        path=f.ROOT/'restores'/name
        if path.is_symlink() or path.resolve()!=path.absolute():raise ValueError('Unsafe restore path')
        if path.exists():shutil.rmtree(path)
    def evaluate(self,key,name,dataset,seed=4410,ids=False):
        if key in self.state['done']:return
        model=f.SOURCE if name=='bf16' else f.ROOT/'restores'/name
        wanted=f.read_rows(f.DATA/dataset);count=min(len(wanted),len(self.gpus))
        base=f.EVIDENCE/'shards'/key/f'n{count}';jobs={}
        for i,gpu in enumerate(self.gpus[:count]):
            dest=base/f'shard{i}';expected={r['example_id'] for r in wanted[i::count]}
            if (dest/'generations.jsonl').exists():
                try:cached=f.read_rows(dest/'generations.jsonl')
                except (ValueError,KeyError):cached=[]
                if len(cached)==len(expected) and {r['example_id'] for r in cached}==expected and (not ids or all('generated_token_ids' in r for r in cached)):continue
            cmd=[sys.executable,'scripts/188_eval_week5_budget.py','--model',model,'--examples',f.DATA/dataset,
                 '--output',dest,'--shard',i,'--shards',count,'--seed',seed]
            if ids:cmd+=['--save-token-ids']
            jobs[f'{key}_shard{i}']=self.launch(f'{key}_shard{i}',cmd,gpu)
        self.wait(jobs,False);merged=[]
        for i in range(count):
            for r in f.read_rows(base/f'shard{i}/generations.jsonl'):
                row=dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],predicted=r['prediction'],
                    response=r['text'],correct=r['correct'],finished=r['finished'],num_generated_tokens=r['tokens'],
                    finish_reason=r.get('finish_reason'),stop_reason=r.get('stop_reason'))
                if ids:row.update(prompt_token_ids=r['prompt_token_ids'],generated_token_ids=r['generated_token_ids'])
                merged.append(row)
        if len(merged)!=len(wanted) or {r['example_id'] for r in merged}!={r['example_id'] for r in wanted}:
            raise RuntimeError('Incomplete merged evaluation '+key)
        f.write_rows(f.EVIDENCE/key/'generations.jsonl',merged)
        f.atomic_json(f.EVIDENCE/key/'summary.json',dict(**summary(merged),model=name,seed=seed,dataset=dataset,
            source_sha256=f.sha(f.DATA/dataset),package_sha256=None if name=='bf16' else f.sha(f.package_path(name)),
            policy='full-vocab BF16 thinking T1/p.95/k20/pp1.5/rp1;32000 per question;vLLM0.19.1;NOT official certification'))
        self.mark(key)
    def endpoint(self,arm,phase):
        name=f.arm_name(arm,phase)
        if not self.trained(name):
            for action in ('package','restore','dev'):self.skip(action+'_'+name,'training collapse/rejection')
            return
        self.run('package_'+name,[sys.executable,'scripts/225_train_round44.py','package',arm,phase])
        if not self.fits(name):
            for action in ('restore','dev'):self.skip(action+'_'+name,'physical size rejected')
            return
        self.restore(name);self.evaluate('dev_'+name,name,'dev.jsonl');self.evict(name)
    def execute(self):
        if 'cleanup' in self.state['done']:
            print((f.EVIDENCE/'final-evidence.txt').read_text())
            print('R44 already complete; no models or experiments rebuilt.');return
        py=sys.executable
        self.run('setup',['bash','scripts/setup_round44.sh'])
        self.run('data',[py,'scripts/224_prepare_round44.py','data'])
        self.run('c6',[py,'scripts/224_prepare_round44.py','c6'])
        for n in (*f.PARENTS,'c_uniform6'):
            if self.fits(n):
                self.restore(n);self.evaluate('dev_'+n,n,'dev.jsonl');self.evict(n)
            else:
                self.skip('restore_'+n,'size rejected');self.skip('dev_'+n,'size rejected')
        for band in f.PARENTS:
            self.evaluate('rollout_'+band,band,'rollout.jsonl',4401,True)
            self.run('assemble_'+band,[py,'scripts/224_prepare_round44.py','assemble','rollout_'+band])
        self.parallel([('train_'+arm+'_p1',[py,'scripts/225_train_round44.py','train',arm,1])
                       for arm in f.ARMS if not arm.endswith('refresh_jsd')])
        for arm in f.ARMS:
            if not arm.endswith('refresh_jsd'):self.endpoint(arm,1)
        allowed={}
        for arm,spec in f.ARMS.items():
            parent=json.loads((f.EVIDENCE/f'dev_{spec["band"]}/summary.json').read_text())
            path=f.EVIDENCE/f'dev_{first(arm)}/summary.json'
            r=json.loads(path.read_text()) if path.exists() else None
            allowed[arm]=bool(r and r['accuracy']>=parent['accuracy']-(.08 if spec['band']=='a' else .04)
                              and r['trunc']<=parent['trunc']+.10)
        if 'pilot' not in self.state['done']:
            f.atomic_json(f.EVIDENCE/'pilot.json',dict(continue_training=allowed,rule='Within8pp A/4pp B,C dev accuracy and +10pp truncation; collapse guard only.'))
            self.mark('pilot')
        else:allowed=json.loads((f.EVIDENCE/'pilot.json').read_text())['continue_training']
        for arm in f.ARMS:
            if 'refresh' not in arm:continue
            name=first(arm)
            if allowed[arm]:
                self.restore(name);self.evaluate('rollout_'+name,name,'rollout.jsonl',4402,True)
                self.run('assemble_'+name,[py,'scripts/224_prepare_round44.py','assemble','rollout_'+name]);self.evict(name)
            else:
                self.skip('rollout_'+name,'pilot rejected');self.skip('assemble_'+name,'pilot rejected')
        self.parallel([('train_'+arm+'_p2',[py,'scripts/225_train_round44.py','train',arm,2])
                       for arm in f.ARMS if allowed[arm]])
        for arm in f.ARMS:
            if allowed[arm]:self.endpoint(arm,2)
            else:
                for action in ('train','package','restore','dev'):self.skip(action+'_'+arm+'_p2','pilot rejected')
        nomination={}
        for band in f.PARENTS:
            choices=[]
            for arm,spec in f.ARMS.items():
                if spec['band']!=band:continue
                names=sorted(set([first(arm),arm+'_p2']))
                candidates=[]
                for n in names:
                    p=f.EVIDENCE/f'dev_{n}/summary.json'
                    if p.exists() and self.fits(n):candidates.append((n,json.loads(p.read_text())))
                if candidates:
                    n,r=min(candidates,key=lambda x:(-x[1]['accuracy'],x[1]['trunc'],x[0]))
                    choices.append((n,r))
            unique={n:r for n,r in choices}
            parent=json.loads((f.EVIDENCE/f'dev_{band}/summary.json').read_text())
            # Nominate at most two non-collapsed alternatives, not a guaranteed win.
            chosen=sorted((n for n,r in unique.items() if r['accuracy']>=parent['accuracy']-(.08 if band=='a' else .04)),
                          key=lambda n:(-unique[n]['accuracy'],unique[n]['trunc'],n))[:2]
            for i in (1,2):nomination[f'{band}_winner{i}']=chosen[i-1] if len(chosen)>=i else None
        if 'nominate' not in self.state['done']:
            f.atomic_json(f.EVIDENCE/'nomination.json',dict(selected=nomination,rule='Dev-only best endpoint per treatment, deduplicated; top2 per bucket. No main/GSM/contest selection.'))
            self.mark('nominate')
        else:nomination=json.loads((f.EVIDENCE/'nomination.json').read_text())['selected']
        roster={'bf16':'bf16',**{n:n for n in f.PARENTS},'c_uniform6':'c_uniform6' if self.fits('c_uniform6') else None,**nomination}
        for key,name in roster.items():
            panels=[('main','main.jsonl',4410),('gsm_s4410','gsm.jsonl',4410),('gsm_s4420','gsm.jsonl',4420),
                    ('contest_s4410','contest.jsonl',4410),('contest_s4420','contest.jsonl',4420)]
            if name and name!='bf16':self.restore(name)
            for suffix,dataset,seed in panels:
                if name:self.evaluate(key+'_'+suffix,name,dataset,seed)
                else:self.skip(key+'_'+suffix,'no non-collapsed eligible nominee')
            if name and name!='bf16':self.evict(name)
        self.run('collect',[py,'scripts/227_collect_round44.py'])
        if 'cleanup' not in self.state['done']:
            if not self.args.keep_restores:
                for kind in ('restores','learning'):
                    path=f.ROOT/kind
                    if path.is_symlink() or path.resolve()!=path.absolute():raise ValueError('Unsafe cleanup path')
                    if path.exists():shutil.rmtree(path)
                print('Removed only R44 decoded copies and optimizer state; all packages and evidence retained.',flush=True)
            self.mark('cleanup','kept intermediates' if self.args.keep_restores else 'removed intermediates')
        print((f.EVIDENCE/'final-evidence.txt').read_text())
        print('ROUND 44 COMPLETE. No submission, no frontier claim until analysis.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus');p.add_argument('traces',nargs='?',default='data/traces.jsonl')
    p.add_argument('--plan',action='store_true');p.add_argument('--keep-restores',action='store_true');args=p.parse_args()
    runner=Runner(args)
    if args.plan:
        for i,name in enumerate(runner.tasks,1):print(f'{i}/{len(runner.tasks)} {name}')
    else:
        lock=Path('.work/r44/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
            runner.execute()
