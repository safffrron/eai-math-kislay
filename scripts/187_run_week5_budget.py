#!/usr/bin/env python3
"""Run the budget extension on explicitly selected GPUs, independently of R40."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from eaimath.week5_container import file_sha

ROOT = Path('checkpoints/week05-budget')
EVIDENCE = Path('experiments/weekly/week05/runtime/budget')
CHILDREN = set()


def stop(signum, frame):
    for child in CHILDREN:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    raise KeyboardInterrupt('Budget extension stopped. Main R40 was not touched.')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial'); tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(path)


@contextlib.contextmanager
def runner_locks(wait_for_round40=False):
    # Separate output trees mean R40 and this suite need not serialize. Protect
    # only against two budget runners writing the same artifacts/results.
    lock = Path('.work/week05-budget/runner.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context(lock.open('a'))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Week5 budget runner is active; do not launch a duplicate.') from None
        if wait_for_round40:
            old = Path('.work/r40/runner.lock'); old.parent.mkdir(parents=True, exist_ok=True)
            round40 = stack.enter_context(old.open('a'))
            print('Explicit --wait-for-round40: waiting for the main R40 runner.', flush=True)
            while True:
                try:
                    fcntl.flock(round40, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(30)
        yield


class Runner:
    def __init__(self, gpus):
        self.gpus = gpus
        self.env = dict(os.environ)
        self.env.pop('CUDA_VISIBLE_DEVICES', None)
        self.env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                        VLLM_ENABLE_V1_MULTIPROCESSING='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        self.progress = EVIDENCE/'progress.json'
        self.done = json.loads(self.progress.read_text()) if self.progress.exists() else {}

    def launch(self, name, argv, gpu=None):
        logs = EVIDENCE/'logs'; logs.mkdir(parents=True, exist_ok=True)
        path = logs/(name+'.log'); handle = path.open('a')
        env = dict(self.env)
        if gpu is not None: env['CUDA_VISIBLE_DEVICES'] = gpu
        print(f'[W5 BUDGET] {name}: {path}', flush=True)
        child = subprocess.Popen(list(map(str, argv)), stdout=handle, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        child.log, child.handle = path, handle; CHILDREN.add(child)
        return child

    def wait(self, jobs):
        failed = []; last = time.monotonic()
        while jobs:
            for name, child in list(jobs.items()):
                if child.poll() is None: continue
                child.handle.close(); CHILDREN.discard(child); del jobs[name]
                if child.returncode:
                    failed.append(name)
                    print(f'[FAILED] {name}\n'+'\n'.join(child.log.read_text(errors='replace').splitlines()[-30:]), flush=True)
            if jobs:
                time.sleep(2)
                if time.monotonic()-last >= 1800:
                    print('[W5 BUDGET active] '+', '.join(jobs), flush=True); last=time.monotonic()
        if failed: raise RuntimeError(f'Failed: {failed}. Rerun same command; completed work retained.')

    def run(self, name, argv):
        if name in self.done: return
        self.wait({name:self.launch(name, argv)})
        self.done[name] = 'done'; write(self.progress, self.done)

    def restore(self, name, source):
        out = ROOT/'restores'/name
        if 'restore_'+name not in self.done and out.exists() and any(out.iterdir()):
            out.rename(out.with_name(out.name+f'.interrupted-{time.time_ns()}'))
        self.run('restore_'+name, [sys.executable, 'scripts/184_restore_week5_candidate.py',
            '--checkpoint_path', source, '--output_path', out, '--report', EVIDENCE/(name+'_restore.json')])
        return out

    def evaluate(self, name, model, split):
        key = name+'_'+split; data = Path('data/r40')/(split+'.jsonl')
        rows = [json.loads(l) for l in data.read_text().splitlines() if l.strip()]
        jobs = {}; count = min(len(self.gpus), len(rows))
        for shard, gpu in enumerate(self.gpus[:count]):
            out = EVIDENCE/'eval'/key/f'{shard}of{count}'
            expected = {r['example_id'] for r in rows[shard::count]}
            if (out/'summary.json').exists() and (out/'generations.jsonl').exists():
                cached = [json.loads(l) for l in (out/'generations.jsonl').read_text().splitlines()]
                if len(cached)==len(expected) and {r['example_id'] for r in cached}==expected:
                    if json.loads((out/'summary.json').read_text())['source_sha256'] == file_sha(data): continue
            jobs[str(shard)] = self.launch(key+f'_{shard}of{count}', [sys.executable, 'scripts/188_eval_week5_budget.py',
                '--model', model, '--examples', data, '--output', out, '--shard', shard, '--shards', count], gpu)
        self.wait(jobs)
        results = []
        for i in range(count):
            results += [json.loads(l) for l in (EVIDENCE/'eval'/key/f'{i}of{count}'/'generations.jsonl').read_text().splitlines()]
        if len(results)!=len(rows) or {r['example_id'] for r in results}!={r['example_id'] for r in rows}:
            raise RuntimeError('Incomplete/duplicate evaluation results')
        report = dict(n=len(results), correct=sum(r['correct'] for r in results),
            accuracy=sum(r['correct'] for r in results)/len(results),
            truncation=sum(not r['finished'] for r in results)/len(results))
        write(EVIDENCE/'eval'/key/'summary.json', report)
        print(f'[W5 BUDGET] {key}: {report}', flush=True)
        return report

    def execute(self):
        inputs = [Path('checkpoints/week05-staging/b_ar200/model.safetensors'),
            Path('checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz'),
            Path('checkpoints/r18/adapters/b_postq_jsd_r8/adapter_model.safetensors'),
            Path('checkpoints/r18/adapters/b_postq_jsd_r8/adapter_config.json'),
            *(Path('data/r40')/(s+'.jsonl') for s in ('gate','dev','main'))]
        contract = dict(version=1, inputs={str(p):file_sha(p) for p in inputs},
            sampling='TA prompt,T1,p.95,k20,minp0,pp1.5,rp1,32000,seed42/full vocabulary/BF16; existing eai runtime')
        cp=EVIDENCE/'run-contract.json'
        if cp.exists() and json.loads(cp.read_text())!=contract:
            raise RuntimeError('Frozen comparison inputs changed')
        write(cp, contract)
        self.run('build', [sys.executable, 'scripts/186_build_week5_budget.py'])
        builds = json.loads((EVIDENCE/'builds.json').read_text())
        eligible = [k for k,v in builds.items() if k.startswith('b_budget_') and v['status']=='SIZE_PASS']
        if not eligible:
            write(EVIDENCE/'final-evidence.json', dict(status='NO_SIZE_PASS', builds=builds))
            print('No B hybrid fits. Submit neither a rejected file nor an unchanged Week2 model.'); return
        base = self.restore('week2_base_control', ROOT/'week2_base_control')
        control = ROOT/'restores/week2_control'
        if 'apply_week2' not in self.done and control.exists() and any(control.iterdir()):
            control.rename(control.with_name(control.name+f'.interrupted-{time.time_ns()}'))
        self.run('apply_week2', [sys.executable, 'scripts/56_apply_adapter.py', '--model', base,
            '--adapter', 'checkpoints/r18/adapters/b_postq_jsd_r8', '--keep-ids',
            'checkpoints/r13_short_b_m3l4a8e8_body_token_zlib.ptz.keep_ids.json', '--out', control, '--strict-fp32-merge'])
        # keep_ids.json is provenance only: evaluator never reads or masks it.
        models = {'week2_control':control}
        models.update({name:self.restore(name, ROOT/name) for name in eligible})
        reports = {name:{split:self.evaluate(name, model, split) for split in ('gate','dev')}
                   for name,model in models.items()}
        best = sorted(eligible, key=lambda n:(reports[n]['dev']['accuracy'], reports[n]['gate']['accuracy']), reverse=True)[:2]
        write(EVIDENCE/'nomination.json', dict(selected=best, rule='dev then gate, before main; exposed research selection'))
        for name in ('week2_control', *best):
            reports[name]['main'] = self.evaluate(name, models[name], 'main')
        report = dict(status='LOCAL_SCREEN_COMPLETE_NOT_SUBMITTED', builds=builds, results=reports, nominees=best,
            interpretation='No automatic winner/promotion. Main overlaps the old research gate; this is not a fresh holdout. TA0.22 validation remains separate.')
        write(EVIDENCE/'final-evidence.json', report)
        print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpus', help='Free physical GPU IDs, e.g. 0,1. Choose GPUs not assigned to the ongoing R40 run.')
    p.add_argument('--wait-for-round40', action='store_true', help='Optionally queue behind R40 when reusing its GPUs')
    args = p.parse_args(); gpus = args.gpus.split(',')
    if not gpus or any(not g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus): p.error('Use unique physical GPU IDs')
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    with runner_locks(args.wait_for_round40):
        print(f'[W5 BUDGET] physical GPUs {args.gpus}; independent output directory. '
              'CPU packing/restoration precedes GPU evaluation.', flush=True)
        Runner(gpus).execute()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nBudget extension stopped by user; completed work retained. Main R40 was not touched.', flush=True)
        sys.exit(130)
