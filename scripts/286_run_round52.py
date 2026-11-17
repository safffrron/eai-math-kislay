#!/usr/bin/env python3
"""Final campaign scheduler. Resume is receipt-only until genuinely pending work."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from eaimath import frontier52 as f


def eval_command(name,panel,args,seed=None):
    cmd=[sys.executable,'scripts/285_eval_round52.py',name,panel,'--seed',str(seed or f.SEEDS[0]),
        '--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)]
    if name=='source4b':cmd+=['--model',str(f.SOURCE)]
    return cmd


def evict(name):
    path=f.ROOT/'restores'/name
    if path.is_dir() and not path.is_symlink() and (path/'r48-restore.json').is_file():
        shutil.rmtree(path)
        print('[R52] removed reproducible BF16 copy '+str(path),flush=True)


def early_decision(parent,child):
    if parent['n']!=child['n']:raise ValueError('Unmatched early screen')
    drop=parent['correct']-child['correct'];threshold=max(3,math.ceil(.2*parent['correct']))
    return dict(stop=drop>=threshold,drop=drop,threshold=threshold,
        reason='Severe regression safety stop on matched HMMT dev; not a statistical significance test')


def worker(args):
    name=args.worker;evalmod=f.script('285_eval_round52')
    def evaluate(candidate,panel='hmmt_dev',seed=f.SEEDS[0]):
        override=f.SOURCE if candidate=='source4b' else None
        if not evalmod.completed(candidate,panel,seed,override):subprocess.run(eval_command(candidate,panel,args,seed),check=True)
    if args.panel:
        evaluate(name,args.panel,args.seed);evict(name);return
    if name in f.controls() or name=='source4b':evaluate(name);evict(name);return
    if name in f.BUILDS:
        if not f.build_receipt(name):subprocess.run([sys.executable,'scripts/283_build_round52.py',name],check=True)
        report=f.build_receipt(name)
        if report is None:
            if f.read_decision(name).get('status')=='PHYSICAL_REJECTED':return
            raise RuntimeError('Missing build: '+name)
        if report['status']!='SIZE_PASS':f.decision(name,'SIZE_REJECTED');return
        evaluate(name);f.decision(name,'SCREENED');evict(name);return
    spec=f.TRAJECTORIES[name];source=f.resolve_parent(spec['parent'])
    if source is None:
        for step in spec['steps']:f.decision(f'{name}_s{step}','NOT_RUN_NO_VIABLE_PARENT')
        return
    gatepath=f.EVIDENCE/('early_'+name+'.json')
    if gatepath.exists() and json.loads(gatepath.read_text())['stop']:return
    for step in spec['steps']:
        candidate=f'{name}_s{step}'
        if not f.build_receipt(candidate):subprocess.run([sys.executable,'scripts/284_train_round52.py',name,'--until-step',str(step)],check=True)
        report=f.build_receipt(candidate)
        if report is None:raise RuntimeError('Missing training export '+candidate)
        if report['status']!='SIZE_PASS':
            f.decision(candidate,'SIZE_REJECTED')
            # More mask deletions/residual payload cannot rescue this exact
            # frozen representation's size. Do not spend the remaining steps.
            for later in spec['steps']:
                if later>step:f.decision(f'{name}_s{later}','NOT_RUN_PARENT_OVERSIZE')
            break
        evaluate(candidate);f.decision(candidate,'SCREENED');evict(candidate)
        if step==spec['steps'][0]:
            gate=early_decision(f.summary(source),f.summary(candidate));f.atomic_json(gatepath,gate)
            if gate['stop']:
                for later in spec['steps']:
                    if later>step:f.decision(f'{name}_s{later}','EARLY_STOP',gate=gate)
                break
    # Finished or deliberately stopped, never interrupted: optimizer is a
    # reproducible training-only cache, all exported models/history remain.
    state=f.ROOT/'learning'/name/'resume.pt'
    if state.exists():state.unlink();print('[R52] retired optimizer state '+str(state),flush=True)
    evict('train_'+name)


def choose_builds():
    path=f.EVIDENCE/'build-selection.json'
    if path.exists():return json.loads(path.read_text())
    selected={};ranking={}
    for band in 'ab':
        rows=[]
        for n in f.BUILDS:
            s=f.summary(n);r=f.build_receipt(n)
            if n[0]==band and s and r and r['status']=='SIZE_PASS' and f.BUILDS[n]['method']!='shrink':
                rows.append(dict(name=n,correct=s['correct'],bytes=r['charged_directory_bytes']))
        rows.sort(key=lambda r:(-r['correct'],r['bytes'],r['name']));ranking[band]=rows
        threshold=3 if band=='a' else max(3,f.summary('b_parent')['correct']-3)
        selected[band+'_selected']=rows[0]['name'] if rows and rows[0]['correct']>=threshold else None
    selected.update(ranking=ranking,rule='A new parent needs >=3/63; B new parent needs no worse than retained B minus3. Dev-only; no CE/confirmation tuning.')
    f.atomic_json(path,selected);return selected


def nominate():
    path=f.EVIDENCE/'nomination.json'
    if path.exists():return json.loads(path.read_text())
    selected=['a_parent','b_parent','b_sparse32'];ranking={}
    for band in 'ab':
        rows=[]
        for n in (*f.controls(),*f.BUILDS,*f.ARMS):
            if n[0]!=band or n in ('a_parent','b_parent','b_sparse32'):continue
            s=f.summary(n);r=f.build_receipt(n)
            if n in f.controls():
                if s:
                    size=sum(p.stat().st_size for p in f.package(n).rglob('*') if p.is_file() and '.cache' not in p.parts)
                    rows.append(dict(name=n,correct=s['correct'],family='retained_'+n,bytes=size))
            elif s and r and r['status']=='SIZE_PASS':
                family=f.recipe(n).get('trajectory',f.recipe(n)['method'])
                rows.append(dict(name=n,correct=s['correct'],family=family,bytes=r['charged_directory_bytes']))
        rows.sort(key=lambda r:(-r['correct'],r['bytes'],r['name']));ranking[band]=rows
        families=set()
        for row in rows:
            if row['family'] in families:continue
            selected.append(row['name']);families.add(row['family'])
            if len(families)==2:break
    result=dict(selected=selected,ranking=ranking,
        rule='Top2 additional distinct contenders per band on dev seed5101, including optional retained controls, plus retained A/B and sparse32. '
             'Then two additional dev seeds and Nov30/transfer128/new128. Confirmation selects nothing automatically; no pass@k.')
    f.atomic_json(path,result);return result


def run(args):
    if args.plan:
        print('R52: 8 full PTQ builds +2 B residual interpolations; 8 conditional recovery trajectories,18 learned snapshots; retained controls.')
        for n,s in f.BUILDS.items():print(n,s)
        for n,s in f.TRAJECTORIES.items():print(n,s)
        return
    gpus=args.gpus.split(',')
    if not all(g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus):raise ValueError('Use distinct physical GPU IDs')
    f.require_setup();f.script('282_prepare_round52').verify_data()
    lockpath=Path('.work/r52/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R52 already active; Ctrl-C its runner before resuming on another GPU list')
        active={};began=time.monotonic();logs=f.EVIDENCE/'logs';logs.mkdir(parents=True,exist_ok=True)
        def stop(signum=None,frame=None):
            for child,handle,key in active.values():
                if child.poll() is None:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for child,handle,key in active.values():
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                handle.close()
            raise KeyboardInterrupt('R52 stopped. Complete projections,8-update states and8-question batches retained.')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        def parallel(jobs):
            queue=list(jobs);failed=[];done=0;total=len(queue);heartbeat=time.monotonic()
            while queue or active:
                for gpu in gpus:
                    if gpu in active or not queue:continue
                    key,cmd=queue.pop(0);path=logs/(key+'.log');handle=path.open('a')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',PYTHONPATH='src',
                        PYTORCH_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='8')
                    child=subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                    active[gpu]=(child,handle,key);print(f'[R52] {key} on physical GPU{gpu}: {path}',flush=True)
                for gpu,(child,handle,key) in list(active.items()):
                    result=child.poll()
                    if result is None:continue
                    handle.close();del active[gpu];done+=1
                    if result:
                        failed.append(key)
                        print('[R52 FAILED NOW] '+key+'\n'+''.join((logs/(key+'.log')).read_text(errors='replace').splitlines(keepends=True)[-30:]),flush=True)
                    print(f'[R52 PROGRESS] {done}/{total} phase jobs; {(time.monotonic()-began)/3600:.1f}h; failures={failed}',flush=True)
                if time.monotonic()-heartbeat>=600:
                    print(f'[R52 heartbeat] active={[v[2] for v in active.values()]}; queued={len(queue)}',flush=True);heartbeat=time.monotonic()
                if queue or active:time.sleep(3)
            if failed:raise RuntimeError('Failed '+', '.join(failed)+'. Other independent work retained; rerun same command. No later phase launched.')
        ev=f.script('285_eval_round52')
        base=[sys.executable,'scripts/286_run_round52.py',args.gpus,'--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)]
        def screened(n):
            if f.read_decision(n).get('status') in ('PHYSICAL_REJECTED','SIZE_REJECTED'):return True
            return ev.completed(n,'hmmt_dev',model_override=f.SOURCE if n=='source4b' else None) if (n in f.controls() or n=='source4b' or f.build_receipt(n)) else False
        # Tiny REAL CUDA calls first, cached by setup identity and GPU model.
        smoke=Path('.work/r52/cuda-pass.json')
        if not smoke.exists() or json.loads(smoke.read_text()).get('code')!=f.code_identity():
            parallel([('cuda_smoke',[sys.executable,'scripts/288_smoke_round52.py','--cuda'])])
        print('R52 PHASE1: entropy representations and matched retained controls',flush=True)
        jobs=[(n,base+['--worker',n]) for n in (*f.controls(),'source4b',*f.BUILDS) if not screened(n)]
        parallel(jobs);choose_builds()
        print('R52 PHASE2: deletion masks / output recovery, early generation checks',flush=True)
        jobs=[]
        for n,spec in f.TRAJECTORIES.items():
            names=[f'{n}_s{s}' for s in spec['steps']]
            if all(f.read_decision(k) for k in names):continue
            jobs.append((n,base+['--worker',n]))
        parallel(jobs);nominated=nominate()['selected']
        print('R52 PHASE3: frozen finalists, paired seeds and hard confirmation: '+', '.join(nominated),flush=True)
        jobs=[]
        for n in nominated:
            for panel,seed in [('hmmt_dev',s) for s in f.SEEDS[1:]]+[(p,f.SEEDS[0]) for p in f.PANELS if p!='hmmt_dev']:
                if not ev.completed(n,panel,seed):jobs.append((f'{n}_{panel}_s{seed}',base+['--worker',n,'--panel',panel,'--seed',str(seed)]))
        # Same model's multiple panels must not race on its shared restore.
        # Group all panels for a candidate in one subprocess worker instead.
        grouped={}
        for key,cmd in jobs:grouped.setdefault(cmd[cmd.index('--worker')+1],[]).append(cmd)
        parallel([(n+'_confirm',[sys.executable,'scripts/286_run_round52.py',args.gpus,'--confirm',n,
            '--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)]) for n in grouped])
        subprocess.run([sys.executable,'scripts/287_collect_round52.py','--complete'],check=True)
        print('ROUND 52 COMPLETE — local research evidence, NOT a submission or TA-runtime certification',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpus',nargs='?',default='0');p.add_argument('--worker');p.add_argument('--confirm')
    p.add_argument('--panel',choices=f.PANELS);p.add_argument('--seed',type=int,default=f.SEEDS[0]);p.add_argument('--plan',action='store_true')
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=32);a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid memory/concurrency')
    if a.confirm:
        ev=f.script('285_eval_round52')
        for panel,seed in [('hmmt_dev',s) for s in f.SEEDS[1:]]+[(p,f.SEEDS[0]) for p in f.PANELS if p!='hmmt_dev']:
            if not ev.completed(a.confirm,panel,seed):subprocess.run(eval_command(a.confirm,panel,a,seed),check=True)
        evict(a.confirm)
    elif a.worker:worker(a)
    else:run(a)
