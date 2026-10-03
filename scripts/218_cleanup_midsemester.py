#!/usr/bin/env python3
"""Dry-run-first midsemester cleanup; keep all packaged models and raw evidence.

Only completed R40--43 restores/learning directories and R42/R43 raw exports
with a hash-verified, exactly round-tripped replacement package are eligible.
Older source models, adapters, all packages, data and experiments are untouched.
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
import tempfile
from pathlib import Path

ROUNDS = {40: 'r40_assignment_data_frontier', 41: 'r41_solution_transfer',
          42: 'r42_constraint_codes', 43: 'r43_accepted_discrete'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def safe(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe relative path: {relative}')
    p = root/relative
    if p.is_symlink() or p.resolve() != p.absolute():
        raise ValueError(f'Symlink or redirected path: {p}')
    if p.is_dir() and any(q.is_symlink() for q in p.rglob('*')):
        raise ValueError(f'Symlink inside cleanup tree: {p}')
    return p


def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.is_dir() else path.stat().st_size


def completed(root, n):
    p = root/f'.work/r{n}/progress.json'
    if not p.is_file():
        return False
    return json.loads(p.read_text()).get('done', {}).get('collect') == 'done'


def reports(root, n):
    folder = root/'experiments/rounds'/ROUNDS[n]
    archived = folder/'reviewed-evidence.json'
    rows = {k: v for k, v in json.loads(archived.read_text()).items() if k.startswith('package_')} if archived.exists() else {}
    # Live reports are authoritative on the server; archives are a fallback.
    rows.update({p.name: json.loads(p.read_text()) for p in (folder/'runtime').glob('package_*.json')})
    return rows.values()


def inventory(root, verify=False):
    targets = {}; notes = []; verified = {}
    # The complete R43 model roster must survive before deleting any old state.
    for n in (41, 42, 43):
        for r in reports(root, n):
            p = safe(root, f'checkpoints/r{n}/packages/{r["candidate"]}/model.safetensors')
            if not p.is_file():
                if n == 43:
                    raise ValueError(f'Retained R43 package missing: {p}')
                continue
            if not r.get('exact_roundtrip'):
                raise ValueError(f'No exact roundtrip receipt: {p}')
            if p.stat().st_size != r['physical_bytes'] or (verify and sha(p) != r['sha256']):
                raise ValueError(f'Retained package size/hash mismatch: {p}')
            verified[n, r['candidate']] = (p, r)
    needed = ('a_hidden', 'a_parent', 'b_parent', 'b_tile', 'b_whole', 'b_exchange_kl', 'b_exchange_ce')
    if any((43, name) not in verified for name in needed):
        raise ValueError('R43 shortlist packages/receipts incomplete; nothing deleted')
    for n in ROUNDS:
        if not completed(root, n):
            notes.append(f'KEEP r{n}: no completed collect stage; no resume state removed')
            continue
        for kind in ('restores', 'learning'):
            relative = f'checkpoints/r{n}/{kind}'
            p = safe(root, relative)
            if p.exists():
                if not p.is_dir():
                    raise ValueError(f'Expected directory: {p}')
                targets[relative] = dict(path=relative, bytes=size(p), reason='completed expanded restore/training state')
        if n not in (42, 43):
            continue  # Do not remove older raw sources used by other recipes.
        for (round_n, _), (package, r) in verified.items():
            if round_n != n or not r.get('source'):
                continue
            rel = Path(r['source'])
            if rel.parent != Path(f'checkpoints/r{n}/artifacts') or rel.suffix != '.pt':
                continue
            source = safe(root, rel)
            if source.exists():
                if not source.is_file():
                    raise ValueError(f'Expected raw export file: {source}')
                if verify and sha(source) != r['source_sha256']:
                    raise ValueError(f'Raw source changed since packaging: {source}')
                targets[str(rel)] = dict(path=str(rel), bytes=size(source),
                    reason='raw export covered by exact packaged model', replacement=str(package.relative_to(root)),
                    replacement_sha256=r['sha256'], source_sha256=r['source_sha256'])
    return sorted(targets.values(), key=lambda r: r['path']), notes


def active_workers():
    lines = subprocess.run(['ps', '-eo', 'args'], text=True, capture_output=True, check=True).stdout.splitlines()
    found = []
    for line in lines:
        try:
            scripts = [Path(w).name for w in shlex.split(line) if w.endswith(('.py', '.sh')) and '\n' not in w]
        except ValueError:
            continue
        if any(re.search(r'(round(?:40|41|42|43)|(?:187|188|192|194|195|196|201|202|203|204|210|211|212|213|214)_).*\.(py|sh)$', s) for s in scripts):
            found.append(line)
    return found


def apply(root, rows):
    parent = root/'.work/retention'; parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='midsemester-', dir=parent))
    receipt = dict(planned=rows, removed=[], retention='All packages, older raw sources, adapters, data and experiments retained')
    for row in rows:
        p = safe(root, row['path'])
        if size(p) != row['bytes']:
            raise ValueError(f'Target changed after validation: {p}')
        if p.is_dir():
            for meta in p.rglob('*.json'):
                if meta.is_file() and meta.stat().st_size <= 10_000_000:
                    out = dest/'metadata'/meta.relative_to(root); out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(meta, out)
        (dest/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        receipt['removed'].append(row)
        (dest/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print('REMOVED', row['path'], flush=True)
    print('Receipt:', dest.relative_to(root))
    print('Not sent to trash. Models can be restored from retained packages; training-state resume needs recomputation.')
    print('Raw .pt serialization/metadata is not byte-identically recreated by decoding; learned model payload is retained.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args(); root = Path.cwd().resolve()
    if not (root/'pyproject.toml').is_file() or not (root/'.git').exists():
        raise SystemExit('Run in eai-math-kislay')
    with contextlib.ExitStack() as stack:
        for n in ROUNDS:
            lock = root/f'.work/r{n}/runner.lock'; lock.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f'R{n} runner active; nothing deleted')
        if active_workers():
            raise SystemExit('Relevant training/evaluation worker active; stop/wait before cleanup')
        rows, notes = inventory(root, verify=args.apply)
        for note in notes:
            print(note)
        for r in rows:
            print(f'  {r["bytes"]/2**30:8.2f} GiB  {r["path"]} — {r["reason"]}')
        print(f'Total reclaimable logical size: {sum(r["bytes"] for r in rows)/2**30:.2f} GiB')
        print('KEEP every packages/ folder, R13/R14/R18, older raw artifacts, adapters, data/, experiments/, submission workspaces.')
        if args.apply and rows:
            apply(root, rows)
        elif not args.apply:
            print('DRY RUN. Re-run with --apply to verify hashes and remove only these paths.')


if __name__ == '__main__':
    main()
