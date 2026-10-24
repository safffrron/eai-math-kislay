#!/usr/bin/env python3
"""Three real policy refreshes, matched CE controls and all-finalist confirmation."""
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
from eaimath import frontier47 as f
from eaimath.frontier41 import summary
from eaimath.frontier46 import reusable_summary

PREP='scripts/242_prepare_round47.py'
CHILDREN=set()


def tasks():
    result=['setup','data']
    for wave in range(1,f.WAVES+1):
        result += [f'rollout_{b}_w{wave}' for b in f.PARENTS]
        for prefix in ('train_','package_','dev_'):
            result += [prefix+f.candidate(a,wave) for a in f.ARMS]
    for n in list(f.RETAINED)+[f.candidate(a,f.WAVES) for a in f.ARMS]:
        result += [n+'_'+p for p,_,_ in f.PANELS]
    return result+['collect','cleanup']


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R47 stopped. Completed batches, factors and cached restores retained. Rerun same command.')


class Runner:
    def __init__(self,args):
        self.args=args;self.gpus=args.gpus.split(',');self.tasks=tasks()
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):raise ValueError('Use distinct physical GPU IDs')
        if not 0<args.gpu_memory_utilization<=1 or args.max_num_seqs<1:raise ValueError('Invalid GPU generation settings')
        self.path=Path('.work/r47/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(done={},started=time.time())
        self.identities={}
        self.env=dict(os.environ);self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
            VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTORCH_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')

    def mark(self,key,value='done'):
        if key not in self.tasks:raise ValueError('Unknown stage '+key)
        self.state['done'][key]=value;f.atomic_json(self.path,self.state)
        print(f'[R47 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | '
              f'{(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}',flush=True)

    def parallel(self,jobs,cpu=False):
        queue=[(k,c) for k,c in jobs if k not in self.state['done']]
        slots=[None] if cpu else list(self.gpus);active={};failed=[];last=time.monotonic()
        while queue or active:
            while queue and slots and not failed:
                key,cmd=queue.pop(0);gpu=slots.pop(0)
                path=f.EVIDENCE/'logs'/(key+'.log');path.parent.mkdir(parents=True,exist_ok=True)
                log=path.open('a');log.write(f'\nR47 {time.ctime()} GPU{gpu}: {cmd}\n');log.flush()
                env=dict(self.env)
                if gpu is not None:env['CUDA_VISIBLE_DEVICES']=gpu
                child=subprocess.Popen(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                active[key]=(child,gpu,log,path);CHILDREN.add(child)
                print(f'[R47] {key}: {path}'+(f' GPU{gpu}' if gpu is not None else ''),flush=True)
            for key,(child,gpu,log,path) in list(active.items()):
                if child.poll() is None:continue
                log.close();CHILDREN.discard(child);del active[key];slots.append(gpu)
                if child.returncode:
                    failed.append(key)
                    print('[R47 FAILED NOW] '+key+'\n'+'\n'.join(path.read_text(errors='replace').splitlines()[-40:]),flush=True)
                else:self.mark(key)
            if failed and not active:break
            if active:
                if time.monotonic()-last>=1800:
                    print('[R47 heartbeat] active: '+', '.join(active)+'; failed: '+str(failed),flush=True);last=time.monotonic()
                time.sleep(2)
        if failed:raise RuntimeError('Failed '+', '.join(failed)+'. Successful work retained; rerun same command.')

    def run(self,key,cmd):self.parallel([(key,cmd)],cpu=True)

    def identity(self,name):
        if name not in self.identities:self.identities[name]=f.sha(f.package_path(name))
        return self.identities[name]

    def evict(self,name):
        if self.args.keep_restores:return
        path=f.ROOT/'restores'/name
        if path.is_symlink() or path.resolve()!=path.absolute():raise ValueError('Unsafe cache path')
        if path.exists():shutil.rmtree(path)

    def reuse(self,name,panel,dataset,seed):
        aliases={'b':'b','c':'c_short6','c_r18':'c','b_matched_ce':'b_matched_ce','c_r45_witness':'c_r45_witness'}
        if name not in aliases or panel=='fresh':return False
        key=name+'_'+panel;old=f.PREVIOUS/(aliases[name]+'_'+panel)
        if not (old/'summary.json').exists():return False
        report=json.loads((old/'summary.json').read_text());wanted=f.read_rows(f.DATA/dataset)
        if not reusable_summary(report,self.identity(name),seed,len(wanted),self.args.gpu_memory_utilization,self.args.max_num_seqs):return False
        if any(r.get('source_sha256')!=f.sha(f.DATA/dataset) for r in report['shard_runtime']):return False
        reuse=old/'reuse.json'
        generations=Path(json.loads(reuse.read_text())['generations']) if reuse.exists() else old/'generations.jsonl'
        if not generations.is_file():return False
        rows=f.read_rows(generations)
        if len(rows)!=len(wanted) or {r['example_id'] for r in rows}!={r['example_id'] for r in wanted}:return False
        f.atomic_json(f.EVIDENCE/key/'reuse.json',dict(generations=str(generations),sha256=f.sha(generations)))
        f.atomic_json(f.EVIDENCE/key/'summary.json',{**report,'model':name,'reused_from':str(old)})
        self.mark(key,'REUSED exact R46 policy/package/data');return True

    def evaluate(self,names,dev=False):
        panels=(('dev','dev.jsonl',4510),) if dev else f.PANELS
        # Run a complete panel on one GPU; parallelize candidates. Changing GPU
        # count never repartitions the statistical unit or changes request seeds.
        for start in range(0,len(names),len(self.gpus)):
            batch=names[start:start+len(self.gpus)]
            for panel,data,seed in panels:
                jobs=[];merge=[]
                for name in batch:
                    key='dev_'+name if dev else name+'_'+panel
                    if key in self.state['done']:continue
                    if not dev and self.reuse(name,panel,data,seed):continue
                    if name not in f.RETAINED:
                        r=json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
                        if r['status']!='SIZE_PASS':raise ValueError('Physical budget rejected: '+name)
                    dest=f.EVIDENCE/'shards'/key
                    jobs.append((key,[sys.executable,PREP,'ready',name,'--',sys.executable,'scripts/247_eval_round47.py',
                        '--model',f.ROOT/'restores'/name,'--examples',f.DATA/data,'--output',dest,
                        '--seed',seed,'--gpu-memory-utilization',self.args.gpu_memory_utilization,'--max-num-seqs',self.args.max_num_seqs]))
                    merge.append((key,name,dest,data,seed))
                self.parallel(jobs)
                for key,name,dest,data,seed in merge:
                    self.merge(key,name,dest,data,seed)
            for name in batch:
                if not dev or '_ce_' in name:self.evict(name)

    def merge(self,key,name,dest,data,seed):
        rows=f.read_rows(dest/'generations.jsonl');wanted=f.read_rows(f.DATA/data)
        if len(rows)!=len(wanted) or {r['example_id'] for r in rows}!={r['example_id'] for r in wanted}:raise ValueError('Incomplete evaluation')
        merged=[dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],predicted=r['prediction'],
            response=r['text'],correct=r['correct'],finished=r['finished'],num_generated_tokens=r['tokens']) for r in rows]
        f.write_rows(f.EVIDENCE/key/'generations.jsonl',merged)
        f.atomic_json(f.EVIDENCE/key/'summary.json',dict(**summary(merged),identity=self.identity(name),
            model=name,dataset=data,seed=seed,shard_runtime=[json.loads((dest/'summary.json').read_text())]))

    def execute(self):
        py=sys.executable
        if 'cleanup' in self.state['done']:
            print((f.EVIDENCE/'final-evidence.txt').read_text());return
        self.run('setup',['bash','scripts/setup_round47.sh']);self.run('data',[py,PREP,'data'])
        # Finish a merge interrupted after GPU completion without new generation.
        for key in list(self.state['done']):
            if (f.EVIDENCE/'shards'/key/'summary.json').exists() and not (f.EVIDENCE/key/'summary.json').exists():
                if key.startswith('dev_'):name=key[4:];data='dev.jsonl';seed=4510
                else:
                    panel=next(p for p,_,_ in sorted(f.PANELS,key=lambda x:-len(x[0])) if key.endswith('_'+p))
                    name=key[:-len(panel)-1];_,data,seed=next(x for x in f.PANELS if x[0]==panel)
                self.merge(key,name,f.EVIDENCE/'shards'/key,data,seed)
        for wave in range(1,f.WAVES+1):
            self.parallel([(f'rollout_{b}_w{wave}',[py,'scripts/243_rollout_round47.py',b,wave,
                '--gpu-memory-utilization',self.args.gpu_memory_utilization,'--max-num-seqs',self.args.max_num_seqs]) for b in f.PARENTS])
            if wave>1:
                for b in f.PARENTS:self.evict(f.candidate(b+'_rl',wave-1))
            self.parallel([('train_'+f.candidate(a,wave),[py,PREP,'ready',f.ARMS[a]['band'],'--',
                py,'scripts/244_train_round47.py',a,wave]) for a in f.ARMS])
            for a in f.ARMS:self.run('package_'+f.candidate(a,wave),[py,PREP,'package',f.candidate(a,wave)])
            self.evaluate([f.candidate(a,wave) for a in f.ARMS],dev=True)
        self.evaluate(list(f.RETAINED)+[f.candidate(a,f.WAVES) for a in f.ARMS])
        self.run('collect',[py,'scripts/246_collect_round47.py'])
        if not self.args.keep_restores:
            for name in list(f.RETAINED)+[f.candidate(a,w) for a in f.ARMS for w in range(1,f.WAVES+1)]:self.evict(name)
            # Only redundant resume checkpoints; final state and all packages kept.
            for p in (f.ROOT/'learning').glob('*/resume.pt'):
                if not p.is_symlink():p.unlink()
            print('Removed only R47 decoded caches and duplicate optimizer resumes; all exports, final states and evidence retained.')
        self.mark('cleanup');print((f.EVIDENCE/'final-evidence.txt').read_text());print('ROUND 47 COMPLETE')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus');p.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Legacy argument; training uses new frozen MATH/GSM TRAIN splits')
    p.add_argument('--gpu-memory-utilization',type=float,default=.92);p.add_argument('--max-num-seqs',type=int,default=32)
    p.add_argument('--keep-restores',action='store_true');p.add_argument('--plan',action='store_true')
    a=p.parse_args();runner=Runner(a)
    if a.plan:
        for i,k in enumerate(runner.tasks,1):print(f'{i}/{len(runner.tasks)} {k}')
    else:
        lock=Path('.work/r47/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop);runner.execute()
