#!/usr/bin/env python3
"""Independent resumable GPU workers. Failures visible; finished work never erased."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from eaimath import frontier50 as f


def decision(name,status,**details):
    f.atomic_json(f.EVIDENCE/('decision_'+name+'.json'),dict(status=status,**details))
    print(f'[R50 {name}] {status}: {details}',flush=True)


def evaluate(name,panel,args):
    references=dict(a_parent='control_a_r44',b_parent='b_qtip_out4',b_qtip='qtip_b',
        c_parent='hqq_c_w6e4',c_uniform='control_c_uniform6',c_qtip='qtip_c')
    dest=f.EVIDENCE/(name+'_'+panel)
    if name in references and panel in f.PANELS:
        source=f.old.panel_directory(references[name],panel)
        if (source/'summary.json').exists() and (source/'generations.jsonl').exists():
            value=json.loads((source/'summary.json').read_text());c=value.get('contract',{})
            from importlib.metadata import version
            p=f.package(name)/'model.safetensors';s=p.stat()
            expected=dict(package=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,
                examples=f.sha(f.DATA/(panel+'.jsonl')),seed=4520 if panel=='contest_s4520' else f.SEED,
                max_tokens=32000,temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5,
                repetition_penalty=1.,thinking=True,dtype='bfloat16',vllm=version('vllm'))
            if all(c.get(k)==v for k,v in expected.items()):
                f.atomic_json(dest/'reuse.json',dict(source=str(source),sha256=f.sha(source/'summary.json'),
                    reason='Same package stat, panel, seed, sampling and vLLM; original batching provenance retained'))
                print(f'[R50] REUSED {name}/{panel}',flush=True);return
    from types import SimpleNamespace
    f.evaluation_module().evaluate(SimpleNamespace(name=name,panel=panel,package=str(f.package(name)),
        gpu_memory_utilization=args.gpu_memory_utilization,max_num_seqs=args.max_num_seqs))


def evict(name):
    p=f.ROOT/'restores'/name
    if p.is_dir() and not p.is_symlink() and (p/'r48-restore.json').exists():
        shutil.rmtree(p)


def selected_checkpoint(name):
    eligible=[]
    for step in f.STEPS:
        candidate=f'{name}_s{step}';build=f.build_receipt(candidate);dev=f.summary(candidate,'dev')
        if build and build['status']=='SIZE_PASS' and dev and dev['n']==64 and dev['correct']>=2:
            eligible.append((dev['correct'],dev['parse'],-step,candidate))
    return max(eligible)[-1] if eligible else None


def worker(args):
    name=args.worker
    if args.confirm:
        evaluate(name,'fresh256',args);decision(name,'CONFIRMED');evict(name);return
    if name in f.CONTROLS:
        for panel in ('dev',*f.PANELS):evaluate(name,panel,args)
        decision(name,'PANELS_COMPLETE');evict(name);return
    subprocess.run([sys.executable,'scripts/267_train_round50.py',name],check=True)
    for step in f.STEPS:
        candidate=f'{name}_s{step}';build=f.build_receipt(candidate)
        if not build:raise RuntimeError('Training returned without physical checkpoint: '+candidate)
        if build['status']!='SIZE_PASS':
            decision(candidate,'SIZE_REJECTED');continue
        evaluate(candidate,'dev',args)
    chosen=selected_checkpoint(name)
    f.atomic_json(f.EVIDENCE/('selection_'+name+'.json'),dict(selected=chosen,
        rule='Best dev64 correct count, then parse, then earlier update. No teacher-KL veto; no test-panel selection.'))
    for step in f.STEPS:
        candidate=f'{name}_s{step}'
        if candidate!=chosen and f.build_receipt(candidate)['status']=='SIZE_PASS':
            decision(candidate,'DEV_NOT_SELECTED',selected=chosen)
            evict(candidate)
    if chosen:
        for panel in f.PANELS:evaluate(chosen,panel,args)
        decision(chosen,'PANELS_COMPLETE');evict(chosen)


def nominate():
    path=f.EVIDENCE/'nomination.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['fresh_sha256']!=f.sha(f.DATA/'fresh256.jsonl'):raise ValueError('Fresh confirmation changed')
        return saved
    ranking={b:[] for b in 'abc'}
    for name in f.ARMS:
        scores={p:f.summary(name,p) for p in f.PANELS}
        if not all(scores.values()):continue
        # Hard reasoning is primary, main/GSM preservation breaks ties.
        score=.5*(scores['contest']['accuracy']+scores['contest_s4520']['accuracy'])/2+\
              .25*scores['main']['accuracy']+.25*scores['gsm']['accuracy']
        ranking[f.band(name)].append(dict(name=name,score=score,bytes=f.build_receipt(name)['physical_bytes']))
    selected=[]
    for b,rows in ranking.items():
        rows.sort(key=lambda r:(-r['score'],r['bytes'],r['name']))
        selected.extend(r['name'] for r in rows[:1 if b=='a' else 2])
    selected.extend(f.CONTROLS)
    result=dict(selected=selected,ranking=ranking,fresh_sha256=f.sha(f.DATA/'fresh256.jsonl'),
        rule='Top1A/top2B/top2C on50% two-seed contest +25%main +25%GSM; six controls always. New hard fresh labels unused.')
    f.atomic_json(path,result);return result


def run(args):
    if args.plan:
        for name,spec in f.TRAJECTORIES.items():print(name,spec,'exports:',f.STEPS)
        print('8 trajectories,16 physical exports;6 controls;9B answer-checked teacher;30k horizon;hard fresh256.');return
    gpus=args.gpus.split(',')
    if not all(g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus):raise ValueError('Use distinct physical GPU IDs')
    f.require_setup()
    lockpath=Path('.work/r50/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R50 runner already active. Stop it before changing GPUs.')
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
            raise KeyboardInterrupt('R50 stopped; cached teacher jobs, optimizer states and responses retained.')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        def parallel(jobs):
            queue=list(jobs);failed=[];done=0;heartbeat=time.monotonic()
            while queue or active:
                for gpu in gpus:
                    if gpu in active or not queue or failed:continue
                    key,command=queue.pop(0);log=logs/(key+'.log');handle=log.open('a')
                    handle.write('\nR50 invocation '+time.ctime()+'\n');handle.flush()
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                        PYTORCH_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
                    active[gpu]=(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True),handle,key)
                    print(f'[R50] {key} on GPU{gpu}: {log}',flush=True)
                for gpu,(child,handle,key) in list(active.items()):
                    if child.poll() is None:continue
                    handle.close();del active[gpu]
                    if child.returncode:
                        failed.append(key)
                        print(f'[R50 FAILED NOW] {key}: exit{child.returncode}\n'+
                            '\n'.join((logs/(key+'.log')).read_text(errors='replace').splitlines()[-35:]),flush=True)
                    else:done+=1
                    print(f'[R50 PROGRESS] {done}/{len(jobs)} current-phase jobs; {(time.monotonic()-began)/3600:.1f}h; failed={failed}',flush=True)
                if failed and not active:break
                if time.monotonic()-heartbeat>=1800:
                    print(f'[R50 heartbeat] active={[v[2] for v in active.values()]};queued={len(queue)}',flush=True);heartbeat=time.monotonic()
                time.sleep(2)
            if failed:
                subprocess.run([sys.executable,'scripts/269_collect_round50.py'],check=True)
                raise SystemExit('Failed: '+', '.join(failed)+'. Completed work retained; rerun same command.')
        py=sys.executable
        for action in ('data','teacher','inputs'):
            subprocess.run([py,'scripts/265_prepare_round50.py',action],check=True)
        subprocess.run([py,'scripts/266_teacher_round50.py','--freeze-contract'],check=True)
        options=['--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)]
        print('R50 PHASE1: stronger teacher, two answer-checked30k draws per training question',flush=True)
        parallel([(f'teacher_shard{i}',[py,'scripts/266_teacher_round50.py','--shard',str(i),'--shards',str(len(gpus)),*options]) for i in range(len(gpus))])
        subprocess.run([py,'scripts/266_teacher_round50.py','--assemble'],check=True)
        parallel([(n+'_audit',[py,'scripts/266_teacher_round50.py','--audit',n,*options]) for n in ('teacher9b','source4b')])
        print('R50 PHASE2: physical learning and generation-selected checkpoints',flush=True)
        # High-value teacher arms first, matched controls follow, then replays.
        order=['b_teacher30k','c_teacher30k','a_teacher30k','b_canonical','c_canonical',
            'b_teacher8k','c_uniform_teacher30k','a_canonical',*f.CONTROLS]
        parallel([(n,[py,__file__,'--worker',n,*options]) for n in order])
        chosen=nominate()
        print('R50 PHASE3: frozen nominees on new hard fresh256: '+', '.join(chosen['selected']),flush=True)
        parallel([(n+'_fresh',[py,__file__,'--worker',n,'--confirm',*options]) for n in chosen['selected']])
        subprocess.run([py,'scripts/269_collect_round50.py'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus',nargs='?',default='0')
    p.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Compatibility only; frozen public TRAIN pool used')
    p.add_argument('--worker');p.add_argument('--confirm',action='store_true');p.add_argument('--plan',action='store_true')
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=32)
    a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid memory/concurrency')
    worker(a) if a.worker else run(a)
