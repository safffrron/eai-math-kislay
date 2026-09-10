#!/usr/bin/env python3
"""Dry-run-first removal of completed R34--38 intermediates; R39 untouched.

Stdlib only: works in base or eai. Packed models, adapters, source BF16,
datasets, raw generations and all historical submission payloads are retained.
Do not use while resuming any R34--38 computation.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path


TARGETS = (
    'r34/sources', 'r34/gptq', 'r34/restores',
    'r35/restores', 'r36/restores', 'r37/restores', 'r38/restores',
    'r38/learning',
)
REQUIRED = (
    'r14_qwen3.5_short2500/config.json',
    'r34/artifacts/mlp4_v24k.ptz', 'r34/artifacts/mlp4_v24k.ptz.keep_ids.json',
    'r36/artifacts/x_gdn.ptz', 'r36/artifacts/x_gdn.ptz.keep_ids.json',
    'r38/artifacts/a_direct.pt', 'r38/artifacts/a_direct.pt.json',
    'r38/artifacts/a_direct_local.pt', 'r38/artifacts/a_direct_local.pt.json',
    'r38/artifacts/a_progressive.pt', 'r38/artifacts/a_progressive.pt.json',
    'r38/artifacts/a_progressive_local.pt', 'r38/artifacts/a_progressive_local.pt.json',
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20), b''):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    checkpoints = root/'checkpoints'
    if checkpoints.is_symlink():
        raise ValueError('Refusing symlinked checkpoints root')
    found = []
    for name in TARGETS:
        path = checkpoints/name
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_dir() or path.resolve() != path.absolute():
            raise ValueError(f'Unsafe target or symlinked ancestor: {path}')
        entries = list(path.rglob('*'))
        if any(p.is_symlink() for p in entries):
            raise ValueError(f'Symlink inside cleanup target: {path}')
        found.append((path, sum(p.stat().st_size for p in entries if p.is_file())))
    return found


def validate_retained(root):
    missing = [p for p in REQUIRED if not (root/'checkpoints'/p).is_file()]
    if missing:
        raise ValueError('Retained models incomplete; nothing deleted:\n  '+'\n  '.join(missing))
    source = root/'checkpoints/r14_qwen3.5_short2500'
    if not (source/'model.safetensors').is_file():
        index = source/'model.safetensors.index.json'
        if not index.is_file():
            raise ValueError('R14 source weights missing')
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards or any(not (source/p).is_file() for p in shards):
            raise ValueError('R14 source has missing weight shards')
    # Final R38 exports contain learned centroids/assignments and group reports.
    # Validate all present exports before discarding any latent training masters.
    for artifact in sorted((root/'checkpoints/r38/artifacts').glob('*.pt')):
        report = Path(str(artifact)+'.json')
        if not report.is_file():
            raise ValueError(f'Unfinished/unreported A export: {artifact}; nothing deleted')
        meta = json.loads(report.read_text())
        if meta.get('disk_bytes') != artifact.stat().st_size or meta.get('sha256') != sha(artifact):
            raise ValueError(f'Final artifact hash/size mismatch: {artifact}; nothing deleted')


def active_old_workers():
    result = subprocess.run(['ps','-eo','args'],text=True,capture_output=True,check=True)
    matches = []
    for line in result.stdout.splitlines():
        try:
            words = shlex.split(line)
        except ValueError:
            continue
        # Match actual script arguments, not this cleanup script or R39.
        scripts = [Path(w).name for w in words if w.endswith(('.py','.sh')) and '\n' not in w]
        if any(re.search(r'(?:round|frontier)(?:34|35|36|37|38)(?:\D|$)', s) for s in scripts):
            matches.append(line)
    return matches


def apply_cleanup(root, rows, receipt):
    receipt.mkdir(parents=True,exist_ok=False)
    removed = []
    for path,size in rows:
        # Preserve lightweight build/progress metadata outside removed caches.
        for p in path.rglob('*.json'):
            if p.is_file() and p.stat().st_size <= 10_000_000:
                out = receipt/'metadata'/p.relative_to(root/'checkpoints')
                out.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,out)
        shutil.rmtree(path)
        removed.append({'path':str(path.relative_to(root)), 'logical_bytes':size})
        (receipt/'receipt.json').write_text(json.dumps({'removed':removed},indent=2)+'\n')
        print(f'REMOVED {path.relative_to(root)}',flush=True)
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--project-root',type=Path,default=Path('.'))
    args = parser.parse_args()
    root = args.project_root.resolve()
    if not (root/'pyproject.toml').is_file() or not (root/'.git').exists():
        raise SystemExit('Run from the eai-math-kislay repository')
    rows = inventory(root)
    print('COMPLETED-ROUND INTERMEDIATES ONLY — R39 and all packed candidates retained')
    for path,size in rows:
        print(f'  WOULD REMOVE {size/2**30:9.2f} GiB  {path.relative_to(root)}')
    print(f'Total logical size: {sum(size for _,size in rows)/2**30:.2f} GiB')
    print('Retains every artifacts/ and adapters/ directory, R13/R14/R18, plans/fields, data/, experiments/ and all of r39.')
    if not rows:
        print('Nothing on this allow-list remains.')
        return
    if not args.apply:
        print('DRY RUN. Final artifact hashes and active-process checks run with --apply.')
        print('Removing learning/ loses the old latent-weight snapshots; final compressed models survive, but exact training-stage resume will not.')
        return
    active = active_old_workers()
    if active:
        raise SystemExit('Old-round workers still present; stop/wait before cleanup:\n'+'\n'.join(active))
    # Coordinate with the R38 runner while checking/deleting its intermediates.
    lock = root/'.work/r38/runner.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('R38 is active; nothing deleted')
        validate_retained(root)
        fresh = inventory(root)
        if [(str(p),n) for p,n in fresh] != [(str(p),n) for p,n in rows]:
            raise SystemExit('Targets changed during validation; nothing deleted')
        receipt = root/'.work/retention'/time.strftime('completed-r34-r38-%Y%m%d-%H%M%S')
        apply_cleanup(root,rows,receipt)
    print(f'Cleanup complete; metadata and receipt: {receipt.relative_to(root)}')
    print('Deleted intermediates are not in trash. BF16 restores can be decoded again; latent training snapshots require recomputation.')


if __name__ == '__main__':
    main()
