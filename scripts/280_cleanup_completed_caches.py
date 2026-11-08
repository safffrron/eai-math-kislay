#!/usr/bin/env python3
"""Remove only completed R50 restore/teacher caches while R51 continues.

Stdlib only; preview by default. Never delete compressed packages, optimizer
states, R51 paths, source R14, datasets, results, submissions or home caches.
Do not launch a new R50 standalone worker while cleanup is applying.
"""
import argparse
import contextlib
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

spec=importlib.util.spec_from_file_location('retention',Path(__file__).with_name('218_cleanup_midsemester.py'))
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
TARGETS=('checkpoints/r50/restores','checkpoints/r50/teacher')


def read(path):return json.loads(path.read_text())


def inventory(root,verify=False):
    present=[p for p in TARGETS if (root/p).exists() or (root/p).is_symlink()]
    if not present:return []
    report=h.safe(root,'experiments/rounds/r50_stronger_teacher/runtime/evidence.json')
    if not report.is_file() or read(report).get('status')!='COMPLETE':
        raise ValueError('R50 runtime evidence is not COMPLETE; keep its caches')
    protected=[root/p for p in ('checkpoints/r51','checkpoints/r14_qwen3.5_short2500',
                               'data','experiments','submissions','.work/r51')]
    binding=h.safe(root,'data/r51/parents.json')
    if not binding.is_file():raise ValueError('Need frozen data/r51/parents.json to protect live R51 inputs')
    for row in read(binding).values():
        p=Path(row['path']);protected.append((p if p.is_absolute() else root/p).resolve())
    rows=[];verified=set()
    for relative in present:
        path=h.safe(root,relative)
        if not path.is_dir():raise ValueError('Expected cache directory: '+relative)
        if any(p==path or path in p.parents or p in path.parents for p in protected):
            raise ValueError('Cache overlaps protected R51 input: '+relative)
        if relative.endswith('/restores'):
            for child in sorted(path.iterdir()):
                marker=child/'r48-restore.json'
                if not child.is_dir() or not marker.is_file():
                    raise ValueError('Unknown/incomplete restore; leave untouched: '+str(child))
                receipt=read(marker);source=Path(receipt['source']['path'])
                if not source.is_absolute():source=root/source
                try:rel=source.relative_to(root)
                except ValueError:raise ValueError('Restore source is outside this repository')
                source=h.safe(root,rel)
                if source.name!='model.safetensors' or not source.is_file():
                    raise ValueError('Retained compressed original missing: '+str(source))
                if any(root/t in source.parents for t in TARGETS):
                    raise ValueError('Restore source cannot be another deleted cache')
                if source.stat().st_size!=receipt['source']['size']:
                    raise ValueError('Retained compressed original size changed: '+str(source))
                if not re.fullmatch('[0-9a-f]{64}',receipt.get('sha256','')):
                    raise ValueError('Restore has no valid source hash: '+str(marker))
                key=(source,receipt['sha256'])
                if verify and key not in verified:
                    if h.sha(source)!=receipt['sha256']:raise ValueError('Retained original hash changed: '+str(source))
                    verified.add(key)
            reason='completed R50 BF16 copies; retained compressed originals hash-checked on apply'
        else:
            pin=read(h.safe(root,'data/r50/teacher-revision.json'))
            if (pin.get('repo')!='Qwen/Qwen3.5-9B' or
                not re.fullmatch('[0-9a-f]{40}',pin.get('revision','')) or
                read(path/'r50-download.json')!=pin):
                raise ValueError('Teacher download does not match retained pinned revision')
            reason='downloaded R50 teacher only; exact revision/outputs retained; redownload needs internet'
        rows.append(dict(path=relative,bytes=h.size(path),reason=reason))
    return rows


def conflicting_workers(output):
    processes={}
    for line in output.splitlines():
        parts=line.strip().split(None,2)
        if len(parts)==3 and parts[0].isdigit() and parts[1].isdigit():
            processes[int(parts[0])]=(int(parts[1]),parts[2])
    allowed={pid for pid,(_,args) in processes.items() if re.search(r'(?:round|frontier)51(?:\b|[_\.])',args)}
    while True:
        descendants={pid for pid,(ppid,_) in processes.items() if ppid in allowed}
        if descendants<=allowed:break
        allowed|=descendants
    conflicts=[]
    for pid,(_,args) in processes.items():
        old=re.search(r'(?:round|frontier)50(?:\b|[_\.])',args)
        target=any(p in args for p in TARGETS)
        anonymous=re.search(r'vllm|VLLM::',args) and pid not in allowed
        if old or target or anonymous:
            conflicts.append(f'PID {pid}: old R50/cache consumer or unclassified inference worker')
    return conflicts


@contextlib.contextmanager
def idle_r50(root):
    # Deliberately do not acquire R51's runner lock or change its code/setup.
    lock=h.safe(root,'.work/r50/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('R50 is still running; nothing deleted')
        output=subprocess.run(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],
                              check=True,capture_output=True,text=True).stdout
        conflicts=conflicting_workers(output)
        if conflicts:raise ValueError('\n'.join(conflicts)+'\nNothing deleted; R51 was not stopped')
        yield


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');args=p.parse_args()
    root=Path.cwd().resolve()
    if not (root/'pyproject.toml').is_file() or not (root/'scripts/280_cleanup_completed_caches.py').is_file():
        p.error('Run from eai-math-kislay')
    try:
        with idle_r50(root) if args.apply else contextlib.nullcontext():
            if args.apply:print('Checking retained originals; R51 continues untouched...',flush=True)
            rows=inventory(root,verify=args.apply)
            for row in rows:print(f'{row["bytes"]/2**30:8.2f} GiB  {row["path"]} — {row["reason"]}')
            print(f'Eligible logical size: {sum(r["bytes"] for r in rows)/2**30:.2f} GiB; physical du savings can differ.')
            print('KEEP all R51/R14 inputs, every compressed package and training state, submissions, data and results.')
            if args.apply and rows:
                h.safe(root,'.work/retention')
                h.apply(root,rows,retention='Only completed R50 BF16/download caches removed; all learned models retained',
                    recovery_note='Not sent to trash. BF16 caches can be decoded again; teacher can be redownloaded at retained revision. '
                    'R50 rerun requires re-preparation. No R51 state or research environment was changed.')
            elif not args.apply:print('DRY RUN. Add --apply to remove only the printed caches. Do not start R50 during cleanup.')
    except (ValueError,KeyError,FileNotFoundError) as exc:p.exit(1,f'ABORT: {exc}\n')


if __name__=='__main__':main()
