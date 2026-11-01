#!/usr/bin/env python3
"""Resumable independent model workers; failures visible, no silent skipped builds."""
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
from eaimath import frontier49 as f


def decision(name, status, **details):
    f.atomic_json(f.EVIDENCE/('decision_'+name+'.json'), dict(status=status, **details))
    print(f'[R49 {name}] {status}: {details}', flush=True)


def worker(name, args):
    def run(script, *extra):
        subprocess.run([sys.executable, 'scripts/'+script+'.py', *extra], check=True)
    if name in f.ARMS:
        spec = f.ARMS[name]
        script = '259_train_round49' if spec['method'] == 'gain' else '258_build_round49'
        run(script, name)
        report = f.build_receipt(name)
        if report is None:
            path = f.EVIDENCE/('decision_'+name+'.json')
            if path.exists() and json.loads(path.read_text())['status'] == 'BLOCKED_PARENT_SIZE':
                return
            raise RuntimeError('Worker has no physical package or explicit size-block decision')
        if report['status'] == 'SIZE_REJECTED':
            decision(name, 'SIZE_REJECTED', bytes=report['physical_bytes']); return
        if report.get('training', {}).get('changed_weight_elements') == 0:
            decision(name, 'IDENTITY_SELECTED', parent=spec['parent']); return
    panels = ('fresh1024',) if args.confirm_worker else (('dev', *f.PANELS) if name in f.ARMS else f.PANELS)
    for panel in panels:
        run('260_eval_round49', name, panel, '--gpu-memory-utilization', str(args.gpu_memory_utilization),
            '--max-num-seqs', str(args.max_num_seqs))
        if panel == 'dev' and not f.screen_pass(f.summary(name, 'dev')):
            decision(name, 'SCREEN_REJECTED', screen=f.summary(name, 'dev'),
                     rule='At least2 correct and16 parsed among32; bounded cold/recovered collapse probe')
            break
    else:
        decision(name, 'CONFIRMED' if args.confirm_worker else 'PANELS_COMPLETE')
    if not args.keep_restores:
        path = f.ROOT/'restores'/name
        if path.is_dir() and not path.is_symlink() and (path/'r48-restore.json').exists():
            shutil.rmtree(path)
            print(f'[R49] evicted own regenerable BF16 copy: {path}', flush=True)


def nomination(names):
    if set(names) != set(f.ARMS) | set(f.CONTROLS):
        print('[R49] Partial roster: no final nomination. Resume full command later.', flush=True)
        return None
    path = f.EVIDENCE/'nomination.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result['fresh_sha256'] != f.sha(f.DATA/'fresh1024.jsonl'):
            raise ValueError('Reserved confirmation changed')
        return result
    ranking = {b: [] for b in 'abc'}
    for name, spec in f.ARMS.items():
        scores = {p: f.summary(name, p) for p in f.PANELS}
        if not all(scores.values()):
            continue
        # Contest is a full third of selection, not a last-place tie-break.
        score = (scores['main']['accuracy']+scores['gsm']['accuracy']+
                 (scores['contest']['accuracy']+scores['contest_s4520']['accuracy'])/2)/3
        ranking[spec['band']].append(dict(name=name, score=score,
            contest=(scores['contest']['accuracy']+scores['contest_s4520']['accuracy'])/2,
            bytes=f.build_receipt(name)['physical_bytes']))
    selected = []
    for b, rows in ranking.items():
        rows.sort(key=lambda r: (-r['score'], r['bytes'], r['name']))
        selected += [r['name'] for r in rows[:1 if b == 'a' else 2]]
    selected += list(f.CONTROLS)
    result = dict(selected=selected, ranking=ranking, fresh_sha256=f.sha(f.DATA/'fresh1024.jsonl'),
        rule='Top1 A/top2 B/C among positive-screen, size-pass, full-panel candidates. '
             'Equal weight main/GSM/mean two contest seeds. Seven fixed controls always confirmed. '
             'Fresh labels never used for ranking. No slots filled by zero-accuracy collapsed models.')
    f.atomic_json(path, result)
    return result


def run(args):
    if args.plan:
        for n, recipe in f.ARMS.items():
            print(n, recipe)
        print('16 new arms (A4/B6/C6),7 retained controls. New positive screen32; main560/GSM400/contest63 twice.')
        print('At most5 new nominees +7 controls on NEW fresh1024. 32,000 tokens per question, thinking,T1.')
        return
    names = args.arms.split(',') if args.arms else list(f.ARMS)+list(f.CONTROLS)
    if len(names) != len(set(names)) or any(n not in f.ARMS and n not in f.CONTROLS for n in names):
        raise ValueError('Unknown/repeated arm; use --plan')
    gpus = args.gpus.split(',')
    if len(gpus) != len(set(gpus)) or not all(g.isdigit() for g in gpus):
        raise ValueError('Use distinct physical GPU IDs, e.g.2,3')
    f.require_setup()
    lockpath = Path('.work/r49/runner.lock'); lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another R49 runner is active; stop that runner before changing GPU list.')
        subprocess.run([sys.executable, 'scripts/257_prepare_round49.py', 'data'], check=True)
        logs = f.EVIDENCE/'logs'; logs.mkdir(parents=True, exist_ok=True)
        active, failed, completed = {}, [], []
        queue = list(names); confirming = False; denominator = len(queue)
        began = heartbeat = time.monotonic()
        def stop(signum=None, frame=None):
            for child, handle, name in active.values():
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for child, handle, name in active.values():
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()
                handle.close()
            raise KeyboardInterrupt('R49 stopped; completed packages, learning snapshots and response batches retained.')
        signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
        while True:
            if not queue and not active:
                if confirming or failed or args.no_confirm:
                    break
                chosen = nomination(names)
                if chosen is None:
                    break
                queue = list(chosen['selected']); confirming = True; denominator += len(queue)
                print('[R49] Frozen confirmation nominees: '+', '.join(queue), flush=True)
            for gpu in gpus:
                if gpu in active or not queue or failed:
                    continue
                name = queue.pop(0)
                logfile = logs/(name+('_confirmation' if confirming else '')+'.log')
                handle = logfile.open('a'); handle.write('\nR49 invocation '+time.ctime()+'\n'); handle.flush()
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', PYTHONUNBUFFERED='1',
                    PYTORCH_ALLOC_CONF='expandable_segments:True')
                command = [sys.executable, __file__, '--worker', name,
                    '--gpu-memory-utilization', str(args.gpu_memory_utilization),
                    '--max-num-seqs', str(args.max_num_seqs)]
                if confirming:
                    command += ['--confirm-worker']
                if args.keep_restores:
                    command += ['--keep-restores']
                child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                active[gpu] = child, handle, name
                print(f'[R49] {name} on physical GPU{gpu}: {logfile}', flush=True)
            for gpu, (child, handle, name) in list(active.items()):
                if child.poll() is None:
                    continue
                handle.close(); del active[gpu]
                if child.returncode:
                    failed.append(name)
                    suffix = '_confirmation' if confirming else ''
                    log = logs/(name+suffix+'.log')
                    print(f'[R49 FAILED NOW] {name}: exit{child.returncode}\n'+'\n'.join(log.read_text(errors='replace').splitlines()[-35:]), flush=True)
                else:
                    completed.append(name)
                print(f'[R49 PROGRESS] {len(completed)}/{denominator} candidate stages; '
                      f'{(time.monotonic()-began)/3600:.1f}h; failed={failed}', flush=True)
            if failed and not active:
                break
            if time.monotonic()-heartbeat >= 1800:
                print(f'[R49 heartbeat] active={[v[2] for v in active.values()]}; queued={len(queue)}; failed={failed}', flush=True)
                heartbeat = time.monotonic()
            time.sleep(2)
        subprocess.run([sys.executable, 'scripts/262_collect_round49.py'], check=True)
        if failed:
            raise SystemExit('Failed workers: '+', '.join(failed)+'. Other active work finished; rerun same command to resume.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpus', nargs='?', default='0')
    p.add_argument('traces', nargs='?', default='data/traces.jsonl', help='Compatibility argument; frozen R48 calibration is reused')
    p.add_argument('--arms'); p.add_argument('--plan', action='store_true')
    p.add_argument('--gpu-memory-utilization', type=float, default=.9)
    p.add_argument('--max-num-seqs', type=int, default=32)
    p.add_argument('--keep-restores', action='store_true'); p.add_argument('--no-confirm', action='store_true')
    p.add_argument('--worker'); p.add_argument('--confirm-worker', action='store_true')
    a = p.parse_args()
    if not 0 < a.gpu_memory_utilization < 1 or a.max_num_seqs < 1:
        p.error('Invalid memory/concurrency')
    worker(a.worker, a) if a.worker else run(a)
