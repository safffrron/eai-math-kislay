#!/usr/bin/env python3
"""Independent candidate workers; restart preserves built tensors and response batches."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from eaimath import frontier48 as f


def selection(value):
    names=value.split(',') if value else list(f.ARMS)
    if len(names)!=len(set(names)) or any(n not in f.ARMS for n in names):
        raise ValueError('Unknown or repeated candidate; see --plan')
    return names


def worker(name,args,package=None):
    def command(argv):subprocess.run([sys.executable,*argv],check=True)
    if package is None:
        command(['scripts/250_build_round48.py',name])
        report=json.loads((f.EVIDENCE/('build_'+name+'.json')).read_text())
        # New-build intermediates are reproducible from source; standalone
        # roundtripped package and evidence remain even when size-rejected.
        for dest in (f.ROOT/'parts'/name,f.ROOT/'native'/name):
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest);print(f'Evicted reproducible R48 build cache {dest}',flush=True)
        if report['status']=='SIZE_REJECTED':
            print(f'SIZE_REJECTED {name}: {report["physical_bytes"]:,}B; no nominal-bucket score',flush=True)
            return
        package=f.ROOT/'packages'/name
    for panel in (f.CONFIRM_PANELS if args.confirm_worker else f.PANELS):
        command(['scripts/251_eval_round48.py',name,panel,'--package',str(package),
                 '--gpu-memory-utilization',str(args.gpu_memory_utilization),'--max-num-seqs',str(args.max_num_seqs)])
        if json.loads((f.EVIDENCE/(name+'_'+panel)/'summary.json').read_text())['status']=='COLLAPSED_DEV32':
            print('Stopped this recipe: dev32 has zero parsed answers and >=29 truncations. Family stays open.',flush=True)
            break
    if not args.keep_restores:
        # Only this worker's regenerable R48 restore; compressed package stays.
        dest=f.ROOT/'restores'/name
        if dest.is_dir() and not dest.is_symlink() and (dest/'r48-restore.json').is_file():
            shutil.rmtree(dest);print(f'Evicted R48 BF16 cache {dest}; compressed model retained',flush=True)


def controls(values):
    output={}
    for v in values:
        name,sep,path=v.partition('=')
        if not sep or not re.fullmatch(r'control_[a-z0-9_]+',name) or name in output:
            raise ValueError('Controls use unique control_NAME=/path/to/package')
        p=Path(path)
        if not (p/'model.safetensors').is_file():raise FileNotFoundError(p)
        output[name]=str(p)
    return output


def run(args):
    names=selection(args.arms)
    if args.plan:
        print(f'R48 mega build: {len(f.ARMS)} configurations, 5 compressor cores + 2 author-trained sources')
        for n in names:print(n, f.ARMS[n])
        print('Each size-eligible model: dev/main/GSM/contest,32000 tokens/question. Three incumbent replays.')
        print('Then top2 new models/band + incumbents: second contest seed and reserved fresh1024.')
        print('Actual QTIP 3INST+full-Hessian LDLQ, no finetuning; QUASAR/Nota are attributed author weights.')
        print('YAQA/EXL3/AQLM/PV/new full-parameter training: NOT_IMPLEMENTED; not claimed exhausted.')
        return
    f.require_setup()
    extra={} if args.no_controls else controls([n+'='+str(p) for n,p in f.CONTROLS.items()])
    additional=controls(args.control)
    if extra.keys() & additional.keys():raise ValueError('Control names must not replace frozen incumbent names')
    extra.update(additional)
    gpus=args.gpus.split(',')
    if not all(g.isdigit() for g in gpus) or len(gpus)!=len(set(gpus)):raise ValueError('Use unique physical GPU IDs, e.g.2,3')
    f.EVIDENCE.mkdir(parents=True,exist_ok=True)
    lock_path=Path('.work/r48/runner.lock');lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another R48 runner is active. R47 is independent.')
        subprocess.run([sys.executable,'scripts/249_prepare_round48.py','data','--traces',args.traces],check=True)
        jobs=[(n,None) for n in names]+list(extra.items());active={};failed=[];completed=[]
        confirming=False;denominator=len(jobs)
        logs=f.EVIDENCE/'logs';logs.mkdir(exist_ok=True)
        started=last=time.monotonic()
        def stop(signum=None,frame=None):
            for child,handle,n in active.values():
                if child.poll() is None:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            for child,handle,n in active.values():
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
                handle.close()
            raise KeyboardInterrupt('R48 stopped; saved tensor entries and completed64-question batches retained. R47 untouched.')
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        while True:
            if not jobs and not active:
                if failed or confirming or args.no_confirm:break
                nomination=nominate(names,extra)
                if nomination is None:break
                jobs=list(nomination['packages'].items());confirming=True
                denominator+=len(jobs)
                print(f'[R48] Frozen confirmation: {list(nomination["packages"])}',flush=True)
            for gpu in gpus:
                if gpu in active or not jobs or failed:continue
                name,package=jobs.pop(0);log=logs/(name+'.log');handle=log.open('a')
                handle.write('\nR48 invocation '+time.ctime()+'\n');handle.flush()
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1',
                    PYTORCH_ALLOC_CONF='expandable_segments:True')
                cmd=[sys.executable,__file__,args.gpus,'--worker',name,'--gpu-memory-utilization',str(args.gpu_memory_utilization),
                    '--max-num-seqs',str(args.max_num_seqs)]
                if package:cmd+=['--worker-package',package]
                if confirming:cmd+=['--confirm-worker']
                if args.keep_restores:cmd+=['--keep-restores']
                child=subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                active[gpu]=(child,handle,name)
                print(f'[R48] {name} on physical GPU{gpu}: {log}',flush=True)
            for gpu,(child,handle,name) in list(active.items()):
                if child.poll() is None:continue
                handle.close();del active[gpu]
                if child.returncode:
                    failed.append(name)
                    print(f'[R48 FAILED] {name}, exit{child.returncode}; completed work retained',flush=True)
                    print('\n'.join((logs/(name+'.log')).read_text(errors='replace').splitlines()[-35:]),flush=True)
                else:completed.append(name)
                print(f'[R48] {len(completed)}/{denominator} candidate workers complete; '
                      f'elapsed{(time.monotonic()-started)/3600:.1f}h; failed={failed}',flush=True)
            if failed and not active:break
            if time.monotonic()-last>1800:
                print(f'[R48 heartbeat] active={[v[2] for v in active.values()]}; queued={len(jobs)}; failed={failed}',flush=True)
                last=time.monotonic()
            time.sleep(2)
        subprocess.run([sys.executable,'scripts/253_collect_round48.py'],check=True)
        if failed:raise SystemExit('Failed workers: '+', '.join(failed)+'. Rerun same command after correction.')


def nominate(names,controls_map):
    """Freeze picks before opening new confirmation. Never select on fresh scores."""
    if set(names)!=set(f.ARMS) or not f.CONTROLS.keys()<=controls_map.keys():
        print('[R48] Partial selection: automatic nomination deferred until all recipes/controls complete.',flush=True)
        return None
    path=f.EVIDENCE/'nomination.json'
    if path.exists():return json.loads(path.read_text())
    if not (f.DATA/'fresh1024.jsonl').is_file():
        print('[R48] Fresh confirmation blocked: see mega-manifest.json. No relaxed exclusions.',flush=True)
        return None
    ranking={b:[] for b in 'abc'}
    for name,r in f.ARMS.items():
        report=json.loads((f.EVIDENCE/('build_'+name+'.json')).read_text())
        if report['status']=='SIZE_REJECTED':continue
        dev=json.loads((f.EVIDENCE/(name+'_dev')/'summary.json').read_text())
        if dev['status']=='COLLAPSED_DEV32':continue
        scores={p:json.loads((f.EVIDENCE/(name+'_'+p)/'summary.json').read_text()) for p in f.PANELS}
        # Equal-panel macro score, not a noisy contest-only nomination.
        score=(scores['main']['accuracy']+scores['gsm']['accuracy'])/2
        ranking[r['band']].append(dict(name=name,score=score,contest=scores['contest']['accuracy'],
                                      bytes=report['physical_bytes'],sha256=report['sha256']))
    selected=[]
    for band in ranking:
        ranking[band].sort(key=lambda x:(-x['score'],-x['contest'],x['bytes'],x['name']))
        selected += [v['name'] for v in ranking[band][:2]]
    packages={n:str(f.ROOT/'packages'/n) for n in selected}
    packages.update({n:controls_map[n] for n in f.CONTROLS})
    result=dict(rule='Top2 NEW eligible/band: mean(main accuracy,GSM accuracy), contest tie, bytes tie. '
                     'Three fixed incumbents always confirmed. Fresh never used for selection.',
                ranking=ranking,packages=packages,fresh_sha256=f.sha(f.DATA/'fresh1024.jsonl'))
    f.atomic_json(path,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpus',nargs='?',default='0')
    p.add_argument('traces',nargs='?',default='data/traces.jsonl');p.add_argument('--arms')
    p.add_argument('--control',action='append',default=[]);p.add_argument('--plan',action='store_true')
    p.add_argument('--no-controls',action='store_true',help='Explicit partial/debug run; omit default three incumbent replays')
    p.add_argument('--gpu-memory-utilization',type=float,default=.9);p.add_argument('--max-num-seqs',type=int,default=32)
    p.add_argument('--keep-restores',action='store_true');p.add_argument('--worker');p.add_argument('--worker-package')
    p.add_argument('--confirm-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--no-confirm',action='store_true',help='Explicit partial run; do not open final-only fresh panel')
    a=p.parse_args()
    if not 0<a.gpu_memory_utilization<1 or a.max_num_seqs<1:p.error('Invalid memory/concurrency')
    if a.worker:
        if not re.fullmatch(r'[a-z0-9_]+',a.worker):p.error('Unsafe candidate name')
        worker(a.worker,a,a.worker_package)
    else:run(a)
