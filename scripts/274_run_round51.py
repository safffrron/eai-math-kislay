#!/usr/bin/env python3
"""A/B-only multi-day learning. Own processes/lock, batch/update-resumable."""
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
from eaimath import frontier51 as f


def evict(name):
    p=f.ROOT/'restores'/name
    if p.is_dir() and not p.is_symlink() and (p/'r48-restore.json').exists():shutil.rmtree(p)


def eval_command(name,panel,args,seed=f.SEEDS[0]):
    return [sys.executable,'scripts/273_eval_round51.py',name,panel,'--seed',str(seed),
        '--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)]


def decision(name,status,**details):f.atomic_json(f.EVIDENCE/('decision_'+name+'.json'),dict(status=status,**details))


def eval_complete(name,panel='hmmt_dev',seed=f.SEEDS[0]):
    return f.script('273_eval_round51').completed(name,panel,seed,
        model_override=str(f.SOURCE) if name=='source4b' else None)


def snapshot_complete(name):
    build=f.build_receipt(name)
    return bool(build and (build['status']=='SIZE_REJECTED' or eval_complete(name)))


def job_complete(key):
    """Derive completion from existing artifacts/receipts, including old runs."""
    if key.startswith('confirm_'):
        name=key.removeprefix('confirm_')
        return all(eval_complete(name,'hmmt_dev',s) for s in f.SEEDS) and all(
            eval_complete(name,p) for p in ('hmmt_nov','transfer'))
    if key=='source4b_hmmt':return eval_complete('source4b')
    if key.endswith('_parent'):return eval_complete(key)
    if key in f.BUILDS:return snapshot_complete(key)
    if key not in f.TRAJECTORIES:return False
    source=f.TRAJECTORIES[key]['parent'];steps=f.training_steps(key)
    if source in f.BUILDS:
        build=f.build_receipt(source)
        if build and build['status']=='SIZE_REJECTED':
            return all(read_decision(f'{key}_s{s}')=='PARENT_SIZE_REJECTED' for s in f.planned_steps())
    for s in set(f.planned_steps())-set(steps):
        if read_decision(f'{key}_s{s}')!='LEGACY_NOT_SCHEDULED':return False
    gatepath=f.EVIDENCE/('early_'+key+'.json')
    if f.EARLY_STEP in steps:
        early=f'{key}_s{f.EARLY_STEP}'
        if not snapshot_complete(early):return False
        build=f.build_receipt(early)
        if build['status']=='SIZE_PASS':
            if not gatepath.exists() or not eval_complete(source):return False
            gate=json.loads(gatepath.read_text())
            if gate!=early_decision(f.summary(source,'hmmt_dev'),f.summary(early,'hmmt_dev')):
                raise ValueError('Early decision no longer matches evidence: '+key)
            if gate['stop']:
                return read_decision(key)=='EARLY_REJECTED' and all(
                    read_decision(f'{key}_s{s}')=='EARLY_REJECTED_UNRUN' for s in steps if s>f.EARLY_STEP)
    return all(snapshot_complete(f'{key}_s{s}') for s in steps)


def read_decision(name):
    p=f.EVIDENCE/('decision_'+name+'.json')
    return json.loads(p.read_text()).get('status') if p.exists() else None


def pending_jobs(jobs):
    pending=[];reused=[]
    for key,cmd in jobs:
        if job_complete(key):reused.append(key)
        else:pending.append((key,cmd))
    return pending,reused


def verify_data(saved):
    """Hash changed files only; remember successful checks, not unchecked paths."""
    path=Path('.work/r51/data-verified.json')
    previous=json.loads(path.read_text()) if path.exists() else {}
    current={};hashed=0
    for name,digest in saved['files'].items():
        p=Path(name);s=p.stat()
        identity=dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,
            ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev,sha256=digest)
        if previous.get(name)!=identity:
            if f.sha(p)!=digest:raise ValueError('Data changed: '+name)
            hashed+=1
        current[name]=identity
    f.atomic_json(path,current)
    print(f'[R51 resume] frozen data: {len(current)-hashed} cached checks, {hashed} files hashed',flush=True)


def job_ready(key,active_keys):
    if key.endswith('_pv8k') and any(n.endswith('_pv8k') for n in active_keys):return False
    if key in f.TRAJECTORIES:
        source=f.TRAJECTORIES[key]['parent']
        if source.endswith('_parent') and f.summary(source,'hmmt_dev') is None:return False
    return True


def early_decision(parent,candidate):
    if parent['n']!=63 or candidate['n']!=63:raise ValueError('Early gate requires full matched HMMT63')
    loss=parent['correct']-candidate['correct']
    threshold=max(8,math.ceil(.4*parent['correct']))
    return dict(stop=loss>=threshold,lost_correct_count=loss,threshold=threshold,
        parent_correct=parent['correct'],candidate_correct=candidate['correct'],
        rule='Stop after32 only if loss >= max(8, ceil(0.4*parent_correct)) on HMMT63. '
             'Compute-futility rule, not a statistical test or proof later recovery is impossible.')


def record_early_stop(name,steps,gate):
    for step in steps:
        if step>f.EARLY_STEP:decision(f'{name}_s{step}','EARLY_REJECTED_UNRUN',gate=gate)
    decision(name,'EARLY_REJECTED',gate=gate)
    evict('train_'+name)
    if f.TRAJECTORIES[name]['method']=='pv':
        state=f.ROOT/'learning'/name/'resume.pt'
        if state.exists():
            state.unlink()
            print('[R51 retention] retired stopped PV optimizer; step32 package/history retained. '
                  'Reopening this rejected trajectory requires optimizer recomputation.',flush=True)


def worker(args):
    name=args.worker
    if job_complete(('confirm_' if args.confirm else '')+name):
        print('[R51 resume] already complete: '+name,flush=True);return
    if args.confirm:
        for seed in f.SEEDS[1:]:
            if not eval_complete(name,'hmmt_dev',seed):subprocess.run(eval_command(name,'hmmt_dev',args,seed),check=True)
        for panel in ('hmmt_nov','transfer'):
            if not eval_complete(name,panel):subprocess.run(eval_command(name,panel,args),check=True)
        decision(name,'CONFIRMED');evict(name);return
    if name.endswith('_parent'):
        subprocess.run(eval_command(name,'hmmt_dev',args),check=True);decision(name,'SCREENED');evict(name);return
    if name in f.BUILDS:
        builder='277_build_round51_aqlm.py' if f.BUILDS[name]['method']=='upstream_aqlm' else '278_build_round51_blocks.py'
        if not f.build_receipt(name):subprocess.run([sys.executable,'scripts/'+builder,name],check=True)
        build=f.build_receipt(name)
        if build['status']!='SIZE_PASS':decision(name,'SIZE_REJECTED');return
        subprocess.run(eval_command(name,'hmmt_dev',args),check=True);decision(name,'SCREENED');evict(name);return
    source=f.TRAJECTORIES[name]['parent']
    if source in f.BUILDS:
        build=f.build_receipt(source)
        if build is None:raise RuntimeError('Missing dependency build: '+source)
        if build['status']!='SIZE_PASS':
            decision(source,'SIZE_REJECTED')
            for step in f.planned_steps():decision(f'{name}_s{step}','PARENT_SIZE_REJECTED',parent=source)
            return
    steps=f.training_steps(name)
    for step in set(f.planned_steps())-set(steps):
        decision(f'{name}_s{step}','LEGACY_NOT_SCHEDULED',reason='Trajectory started under original128/384 contract; preserved')
    gatepath=f.EVIDENCE/('early_'+name+'.json')
    if gatepath.exists() and json.loads(gatepath.read_text())['stop']:
        record_early_stop(name,steps,json.loads(gatepath.read_text()));return
    # The baseline may be a just-built additive/block model. Do not compare
    # its learning to an unrelated retained source, or hide cold-A recovery.
    if f.EARLY_STEP in steps and f.summary(source,'hmmt_dev') is None:
        subprocess.run(eval_command(source,'hmmt_dev',args),check=True)
    for step in steps:
        if not f.build_receipt(f'{name}_s{step}'):
            subprocess.run([sys.executable,'scripts/272_train_round51.py',name,'--until-step',str(step)],check=True)
        candidate=f'{name}_s{step}';build=f.build_receipt(candidate)
        if not build:raise RuntimeError('Missing completed export: '+candidate)
        if build['status']!='SIZE_PASS':decision(candidate,'SIZE_REJECTED');continue
        if not eval_complete(candidate):subprocess.run(eval_command(candidate,'hmmt_dev',args),check=True)
        decision(candidate,'SCREENED');evict(candidate)
        if step==f.EARLY_STEP:
            gate=early_decision(f.summary(source,'hmmt_dev'),f.summary(candidate,'hmmt_dev'))
            f.atomic_json(gatepath,gate)
            print(f'[R51 early {name}] '+str(gate),flush=True)
            if gate['stop']:record_early_stop(name,steps,gate);return


def nominate():
    path=f.EVIDENCE/'nomination.json'
    if path.exists():return json.loads(path.read_text())
    ranking={b:[] for b in 'ab'}
    for trajectory in f.TRAJECTORIES:
        eligible=[]
        source=f.TRAJECTORIES[trajectory]['parent']
        snapshots=([(source,0)] if source in f.BUILDS else [])+[(f'{trajectory}_s{s}',s) for s in f.training_steps(trajectory)]
        for name,step in snapshots:
            s=f.summary(name,'hmmt_dev');build=f.build_receipt(name)
            if s and s['n']==63 and build and build['status']=='SIZE_PASS':
                eligible.append(dict(name=name,correct=s['correct'],bytes=build['charged_directory_bytes'],step=step))
        # One checkpoint per trajectory before top2, not two correlated snapshots
        # consuming both confirmation slots. Zero-correct A is NOT auto-failed.
        if eligible:
            best=min(eligible,key=lambda r:(-r['correct'],r['bytes'],r['step'],r['name']))
            ranking[trajectory[0]].append(best)
    selected=list(f.parents())
    for band,rows in ranking.items():
        rows.sort(key=lambda r:(-r['correct'],r['bytes'],r['step'],r['name']))
        # The same AQLM start belongs to both fixed-code and PV trajectories;
        # do not confirm it twice if both select their unchanged parent.
        for r in rows:
            if r['name'] not in selected:selected.append(r['name'])
            if sum(n.startswith(band+'_') and not n.endswith('_parent') for n in selected)==2:break
    result=dict(selected=selected,ranking=ranking,
        rule='HMMT dev63 seed5101 correct count only, then bytes/earlier step/name. Top2 distinct trajectories per band +parents. '
             'Two further dev seeds report mean single-attempt accuracy; Nov30/transfer128 select nothing.')
    f.atomic_json(path,result);return result


def run(args):
    if args.plan:
        for name,spec in f.TRAJECTORIES.items():print(name,spec,'exports',f.training_steps(name))
        print(f'{len(f.TRAJECTORIES)} trajectories /{len(f.ARMS)} learned packages +{len(f.BUILDS)} learned/PTQ starts; '
            '2 retained parents; new trajectories screen at32 and prune severe regressions; '
            'HMMT63 drives selection;top2/band +parents confirmation. PV jobs serialized for host RAM.')
        return
    gpus=args.gpus.split(',')
    if not all(g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus):raise ValueError('Use distinct physical GPU IDs')
    f.require_setup()
    if not (f.DATA/'manifest.json').exists() or not (f.DATA/'parents.json').exists():
        raise SystemExit('Do CPU work first: python scripts/271_prepare_round51.py cpu')
    saved=json.loads((f.DATA/'manifest.json').read_text())
    lockpath=Path('.work/r51/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R51 already active; stop its runner before changing GPU list')
        verify_data(saved)
        logs=f.EVIDENCE/'logs';logs.mkdir(parents=True,exist_ok=True)
        active={};began=time.monotonic()
        def stop(signum=None,frame=None):
            for child,handle,key in active.values():
                if child.poll() is None:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for child,handle,key in active.values():
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                handle.close()
            raise KeyboardInterrupt('R51 stopped; completed data/packages, last16-update states and8-question batches retained; R50 untouched')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        def parallel(jobs):
            queue,reused=pending_jobs(jobs)
            failed=[];done=len(reused);total=len(jobs);heartbeat=time.monotonic()
            print(f'[R51 resume] {len(reused)}/{total} jobs reused without subprocesses; {len(queue)} pending',flush=True)
            if queue:print('[R51 resume] next unfinished: '+queue[0][0],flush=True)
            while queue or active:
                for gpu in gpus:
                    if gpu in active or not queue or failed:continue
                    # PV uses ~60-90GB host RAM and a large resumable optimizer.
                    # Run at most one at once; other GPUs can run non-PV jobs.
                    ready=next((i for i,(key,_) in enumerate(queue)
                        if job_ready(key,[v[2] for v in active.values()])),None)
                    if ready is None:continue
                    key,command=queue.pop(ready);log=logs/(key+'.log');handle=log.open('a')
                    handle.write('\nR51 invocation '+time.ctime()+'\n');handle.flush()
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                        PYTORCH_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
                    active[gpu]=(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True),handle,key)
                    print(f'[R51] {key} on GPU{gpu}: {log}',flush=True)
                for gpu,(child,handle,key) in list(active.items()):
                    if child.poll() is None:continue
                    handle.close();del active[gpu]
                    if child.returncode:
                        failed.append(key)
                        print(f'[R51 FAILED NOW] {key}: exit{child.returncode}\n'+
                            '\n'.join((logs/(key+'.log')).read_text(errors='replace').splitlines()[-28:]),flush=True)
                    else:
                        done+=1;print(f'[R51 phase progress] {done}/{total} jobs; elapsed{(time.monotonic()-began)/3600:.1f}h; done {key}',flush=True)
                if time.monotonic()-heartbeat>1200:
                    print('[R51 heartbeat] active: '+', '.join(v[2] for v in active.values())+'; failed:'+str(failed),flush=True)
                    heartbeat=time.monotonic()
                if failed and not active:break
                # A parent/PV may have finished in this poll. Recheck readiness
                # before calling it a deadlock; dispatch newly ready work next loop.
                if queue and not active and not any(job_ready(key,[]) for key,_ in queue):
                    raise RuntimeError('No runnable R51 job: required parent HMMT evidence missing')
                time.sleep(2)
            if failed:raise RuntimeError('Failed '+', '.join(failed)+'. Completed workers retained; rerun same command. No later phase launched.')
        base=[sys.executable,__file__,'--gpu-memory-utilization',str(args.gpu_memory_utilization),
            '--max-num-seqs',str(args.max_num_seqs)]
        print('R51 PHASE1/3: controls, new full-model representations and independent retained-parent learning',flush=True)
        diagnostic=eval_command('source4b','hmmt_dev',args)+['--model',str(f.SOURCE)]
        # Dense core is scheduled early; if limited by time we get substantive
        # contenders before completing the whole ablation matrix.
        order=('b_trust30k','a_trust30k','b_dense30k','a_dense30k','a_aqlm','b_aqlm','a_block1','b_block1','a_block4','b_block4',
               'b_trellis30k','a_joint30k','a_dense8k','b_dense8k','a_sparse30k','b_sparse30k')
        # No global CPU/parent-evaluation barrier: a free GPU takes the next job
        # while the other device may still be evaluating a control.
        parallel([(n,base+['--worker',n]) for n in f.parents()]+[('source4b_hmmt',diagnostic)]+
                 [(n,base+['--worker',n]) for n in order])
        print('R51 PHASE2/3: global PV/discrete learning and matched dense quantization-parameter training',flush=True)
        descendants=('a_pv8k','b_pv8k','a_aqlm_dense30k','b_aqlm_dense30k',
            'a_block1_dense30k','b_block1_dense30k','a_block4_dense30k','b_block4_dense30k',
            'a_aqlm_dense8k','b_aqlm_dense8k')
        if set(order+descendants)!=set(f.TRAJECTORIES)|set(f.BUILDS):raise ValueError('Unscheduled R51 experiment')
        parallel([(n,base+['--worker',n]) for n in descendants])
        print('R51 PHASE3: frozen nominees, repeated HMMT seeds and hard transfer',flush=True)
        nomination=nominate()
        parallel([('confirm_'+n,base+['--worker',n,'--confirm']) for n in nomination['selected']])
        subprocess.run([sys.executable,'scripts/275_collect_round51.py'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus',nargs='?',default='0')
    p.add_argument('--plan',action='store_true');p.add_argument('--worker');p.add_argument('--confirm',action='store_true')
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=32)
    a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid memory/concurrency')
    worker(a) if a.worker else run(a)
