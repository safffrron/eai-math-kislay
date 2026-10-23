#!/usr/bin/env python3
"""R46: immediate contender confirmation, verified repairs, five bounded training jobs."""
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
from eaimath import frontier46 as f
from eaimath.frontier41 import summary

CHILDREN = set()
PREP = 'scripts/235_prepare_round46.py'
TRAIN = 'scripts/237_train_round46.py'


def tasks():
    stages = ['setup', 'data']
    for name in f.RETAINED:
        stages += ['dev_'+name] + [name+'_'+p for p,_,_ in f.PANELS]
    stages += ['repairs_'+b for b in f.PARENTS] + ['mine_'+b for b in f.PARENTS]
    stages += ['train_'+name for name in f.ARMS]
    for name in f.ARMS:
        stages += ['package_'+name, 'dev_'+name] + [name+'_'+p for p,_,_ in f.PANELS]
    return stages + ['collect', 'cleanup']


def stop(signum, frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    raise KeyboardInterrupt('R46 stopped. Completed work, repair batches and training snapshots retained; rerun same command.')


class Runner:
    def __init__(self, args):
        self.args = args
        self.gpus = args.gpus.split(',')
        self.tasks = tasks()
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus)) != len(self.gpus):
            raise ValueError('Use unique physical GPU IDs, e.g. 2,3')
        if not 0 < args.gpu_memory_utilization <= 1 or args.max_num_seqs < 1:
            raise ValueError('Invalid generation memory/concurrency')
        self.path = Path('.work/r46/progress.json')
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(done={}, started=time.time())
        self.env = dict(os.environ)
        self.env.pop('CUDA_VISIBLE_DEVICES', None)
        self.env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
            VLLM_ENABLE_V1_MULTIPROCESSING='0', PYTORCH_ALLOC_CONF='expandable_segments:True', CUDA_DEVICE_ORDER='PCI_BUS_ID')
        self.identities = {}

    def mark(self, key, value='done'):
        if key not in self.tasks:
            raise ValueError('Unknown stage '+key)
        self.state['done'][key] = value
        f.atomic_json(self.path, self.state)
        print(f'[R46 PROGRESS] {len(self.state["done"])}/{len(self.tasks)} stages | '
              f'{(time.time()-self.state["started"])/3600:.1f}h | {key}: {value}', flush=True)

    def skip(self, key, reason):
        if key not in self.state['done']:
            self.mark(key, 'SKIPPED: '+reason)

    def launch(self, key, cmd, gpu=None):
        path = f.EVIDENCE/'logs'/f'{key}.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open('a')
        handle.write(f'\nR46 {time.ctime()} GPU{gpu}: {cmd}\n')
        handle.flush()
        env = dict(self.env)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = gpu
        print(f'[R46] {key}: {path}'+(f' GPU{gpu}' if gpu is not None else ''), flush=True)
        child = subprocess.Popen(list(map(str,cmd)), stdout=handle, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        child.log_path, child.log_handle = path, handle
        CHILDREN.add(child)
        return child

    def parallel(self, jobs, mark=True, cpu=False):
        """Keep available GPUs occupied; stop launching work as soon as one fails."""
        queue = [(k,c) for k,c in jobs if not mark or k not in self.state['done']]
        slots = [None] if cpu else list(self.gpus)
        active, failed, last = {}, [], time.monotonic()
        while queue or active:
            while queue and slots and not failed:
                key, cmd = queue.pop(0)
                gpu = slots.pop(0)
                active[key] = (self.launch(key,cmd,gpu),gpu)
            for key,(child,gpu) in list(active.items()):
                if child.poll() is None:
                    continue
                child.log_handle.close()
                CHILDREN.discard(child)
                del active[key]
                slots.append(gpu)
                if child.returncode:
                    failed.append(key)
                    print(f'[R46 FAILED NOW] {key}\n'+'\n'.join(child.log_path.read_text(errors='replace').splitlines()[-40:]), flush=True)
                elif mark:
                    self.mark(key)
            if failed and not active:
                break
            if active:
                if time.monotonic()-last >= 1800:
                    print('[R46 heartbeat] active: '+', '.join(active)+'; failed: '+str(failed), flush=True)
                    last = time.monotonic()
                time.sleep(2)
        if failed:
            raise RuntimeError('Failed '+', '.join(failed)+'. Successful work retained; rerun same command.')

    def run(self, key, cmd):
        self.parallel([(key,cmd)], cpu=True)

    def identity(self, name):
        if name not in self.identities:
            self.identities[name] = f.sha(f.package_path(name))
        return self.identities[name]

    def fits(self, name):
        if name in f.RETAINED:
            from eaimath.week5_container import CEILINGS
            return f.package_path(name).stat().st_size <= CEILINGS[20 if name.startswith('b') else 40]
        path = f.EVIDENCE/f'package_{name}.json'
        return path.exists() and json.loads(path.read_text())['status'] == 'SIZE_PASS'

    def restore(self, name):
        if not (f.ROOT/'restores'/name).exists():
            self.parallel([('restore_'+name,[sys.executable,PREP,'restore',name])], mark=False, cpu=True)

    def evict(self, name):
        if self.args.keep_restores or name in f.PARENTS:
            return
        path = f.ROOT/'restores'/name
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError('Unsafe decoded-copy cleanup path')
        if path.exists():
            shutil.rmtree(path)

    def reuse(self, key, name, dataset, seed, wanted):
        alias = f.REUSE_ALIASES.get(name)
        if alias is None:
            return False
        old_key = ('dev_'+('b_verified_ce' if name == 'b_r45_ce' else 'c_witness_jsd' if name == 'c_r45_witness' else name)
                   if key.startswith('dev_') else alias+'_'+key[len(name)+1:])
        old = f.PREVIOUS/old_key
        if not (old/'summary.json').exists() or not (old/'generations.jsonl').exists():
            return False
        record = json.loads((old/'summary.json').read_text())
        if not f.reusable_summary(record,self.identity(name),seed,len(wanted),
                                  self.args.gpu_memory_utilization,self.args.max_num_seqs):
            return False
        # Do not reuse a same-sized but changed panel.
        data_sha = f.sha(f.DATA/dataset)
        if not all(r.get('source_sha256') == data_sha for r in record['shard_runtime']):
            return False
        rows = f.read_rows(old/'generations.jsonl')
        if len(rows) != len(wanted) or {r['example_id'] for r in rows} != {r['example_id'] for r in wanted}:
            return False
        f.atomic_json(f.EVIDENCE/key/'reuse.json', dict(generations=str(old/'generations.jsonl'),
            source_sha=f.sha(old/'generations.jsonl'), summary=str(old/'summary.json')))
        f.atomic_json(f.EVIDENCE/key/'summary.json', {**record, 'model':name, 'reused_from':str(old)})
        self.mark(key, 'REUSED matching R45 evidence')
        return True

    def evaluate_batch(self, requests):
        # One logical shard per model, matching the supplied R45 controls.
        # Parallelize MODELS, not a changed prompt partition within a model.
        work, jobs = [], []
        for key,name,dataset,seed in requests:
            if key in self.state['done']:
                continue
            wanted = f.read_rows(f.DATA/dataset)
            if not wanted:
                raise ValueError('Empty evaluation panel')
            dest = f.EVIDENCE/'shards'/key/'shard0'
            contract = dict(model=name,identity=self.identity(name),data_sha=f.sha(f.DATA/dataset),seed=seed,shards=1)
            plan = dest.parent/'plan.json'
            if plan.exists() and json.loads(plan.read_text()) != contract:
                raise ValueError('Evaluation identity changed: '+key)
            f.atomic_json(plan,contract)
            complete = False
            if (dest/'generations.jsonl').exists() and (dest/'summary.json').exists():
                try:
                    rows = f.read_rows(dest/'generations.jsonl')
                    complete = (len(rows) == len(wanted) and {r['example_id'] for r in rows} == {r['example_id'] for r in wanted}
                        and all({'correct','text','tokens','finished','expected','prediction','problem'} <= r.keys() for r in rows))
                except (ValueError,KeyError):
                    pass
            if not complete:
                self.restore(name)
                jobs.append((key+'_shard0',[sys.executable,'scripts/188_eval_week5_budget.py',
                    '--model',f.ROOT/'restores'/name,'--examples',f.DATA/dataset,'--output',dest,
                    '--shard',0,'--shards',1,'--seed',seed,
                    '--gpu-memory-utilization',self.args.gpu_memory_utilization,'--max-num-seqs',self.args.max_num_seqs]))
            work.append((key,name,dataset,seed,wanted,dest))
        self.parallel(jobs,mark=False)
        for key,name,dataset,seed,wanted,dest in work:
            rows = f.read_rows(dest/'generations.jsonl')
            merged = [dict(example_id=r['example_id'],problem=r['problem'],gold=r['expected'],
                predicted=r['prediction'],response=r['text'],correct=r['correct'],finished=r['finished'],
                num_generated_tokens=r['tokens'],finish_reason=r.get('finish_reason')) for r in rows]
            if len(merged) != len(wanted) or {r['example_id'] for r in merged} != {r['example_id'] for r in wanted}:
                raise ValueError('Incomplete evaluation IDs')
            f.write_rows(f.EVIDENCE/key/'generations.jsonl',merged)
            runtime = [json.loads((dest/'summary.json').read_text())]
            f.atomic_json(f.EVIDENCE/key/'summary.json',dict(**summary(merged),model=name,seed=seed,dataset=dataset,
                identity=self.identity(name),shard_runtime=runtime,eligible=self.fits(name),
                policy='Full-vocab BF16 thinking, T1 p.95 k20 pp1.5 rp1, 32000/question. Local vLLM0.19.1.'))
            self.mark(key)

    def confirm_many(self,names):
        def requests(name):
            return [('dev_'+name,name,'dev.jsonl',4510)] + [(name+'_'+p,name,d,s) for p,d,s in f.PANELS]
        pending = []
        # Import cheap controls before grouping expensive work onto physical GPUs.
        for name in names:
            if not self.fits(name):
                for key,_,_,_ in requests(name):
                    self.skip(key,'physical size rejected')
                continue
            for key,_,dataset,seed in requests(name):
                if key not in self.state['done']:
                    self.reuse(key,name,dataset,seed,f.read_rows(f.DATA/dataset))
            if any(key not in self.state['done'] for key,_,_,_ in requests(name)):
                pending.append(name)
        for start in range(0,len(pending),len(self.gpus)):
            batch = pending[start:start+len(self.gpus)]
            for panel_index in range(1+len(f.PANELS)):
                self.evaluate_batch([requests(name)[panel_index] for name in batch])
            for name in batch:
                self.evict(name)

    def execute(self):
        py = sys.executable
        if 'cleanup' in self.state['done']:
            print((f.EVIDENCE/'final-evidence.txt').read_text())
            return
        self.run('setup',['bash','scripts/setup_round46.sh'])
        self.run('data',[py,PREP,'data'])
        # Get the untested R45 contenders' answers before spending on new training.
        self.confirm_many(list(f.RETAINED))
        self.parallel([('repairs_'+b,[py,'scripts/236_generate_round46_repairs.py',b,
            '--gpu-memory-utilization',self.args.gpu_memory_utilization,'--max-num-seqs',self.args.max_num_seqs]) for b in f.PARENTS])
        for band in f.PARENTS:
            self.run('mine_'+band,[py,PREP,'mine',band])
        pending = [n for n in f.ARMS if 'train_'+n not in self.state['done']]
        for band in dict.fromkeys(f.ARMS[n]['band'] for n in pending):
            self.restore(band)
        # Early C probe first; fill newly free GPUs without waiting for a whole wave.
        pending.sort(key=lambda n:n != 'c_ce256')
        self.parallel([('train_'+n,[py,TRAIN,n]) for n in pending])
        ready = []
        for name in f.ARMS:
            report = json.loads((f.EVIDENCE/f'train_{name}.json').read_text())
            if report['status'] != 'TRAINED':
                for key in ['package_'+name,'dev_'+name]+[name+'_'+p for p,_,_ in f.PANELS]:
                    self.skip(key,report['status'])
                continue
            self.run('package_'+name,[py,PREP,'package',name])
            ready.append(name)
        self.confirm_many(ready)
        self.run('collect',[py,'scripts/239_collect_round46.py'])
        if not self.args.keep_restores:
            path = f.ROOT/'restores'
            if path.is_symlink() or path.resolve() != path.absolute():
                raise ValueError('Unsafe R46 decoded-copy cleanup')
            if path.exists():
                shutil.rmtree(path)
            for name in f.ARMS:
                path = f.ROOT/'learning'/name/'resume.pt'
                if path.is_file() and not path.is_symlink():
                    path.unlink()
            print('Removed only R46 decoded copies/optimizer resumes; packages, best/final/early factors and evidence retained.')
        self.mark('cleanup')
        print((f.EVIDENCE/'final-evidence.txt').read_text())
        print('ROUND 46 COMPLETE')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpus')
    p.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Legacy argument; uses frozen R45 data')
    p.add_argument('--gpu-memory-utilization',type=float,default=.92)
    p.add_argument('--max-num-seqs',type=int,default=32)
    p.add_argument('--keep-restores',action='store_true')
    p.add_argument('--plan',action='store_true')
    args = p.parse_args()
    runner = Runner(args)
    if args.plan:
        for i,key in enumerate(runner.tasks,1):
            print(f'{i}/{len(runner.tasks)} {key}')
    else:
        lock = Path('.work/r46/runner.lock')
        lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,stop)
            signal.signal(signal.SIGTERM,stop)
            runner.execute()
