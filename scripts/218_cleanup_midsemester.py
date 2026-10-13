#!/usr/bin/env python3
"""Dry-run-first midsemester cleanup; keep all packaged models and raw evidence.

Only completed R40--43 restores/learning directories and R42/R43 raw exports
with a hash-verified, exactly round-tripped replacement package are eligible.
Older source models, adapters, all packages, data and experiments are untouched.
--week5-caches additionally removes old Week5 expanded restores and evaluator
.venv environments, never their logs/results/receipts or the research eai env.
--midsem-caches additionally removes only Midsem official-test .venvs.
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


def safe(root, relative, environment=False):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe relative path: {relative}')
    p = root/relative
    if p.is_symlink() or p.resolve() != p.absolute():
        raise ValueError(f'Symlink or redirected path: {p}')
    if environment:
        # venv/bin/python normally links outside the venv. rmtree unlinks
        # descendants without following them, but the target/ancestors may not
        # be symlinks. Restrict this exception to this exact scratch layout.
        if not re.fullmatch(r'\.work/(?:week05-official/compression(?:10|20)|midsem-official/compression(?:10|20|40))-[a-z0-9_]+/evaluator/\.venv', str(relative)):
            raise ValueError(f'Not a Week5 or Midsem scratch environment: {relative}')
        config = p/'pyvenv.cfg'
        if not config.is_file() or config.is_symlink():
            raise ValueError(f'No regular pyvenv.cfg in {p}')
    elif p.is_dir() and any(q.is_symlink() for q in p.rglob('*')):
        raise ValueError(f'Symlink inside cleanup tree: {p}')
    return p


def size(path):
    return sum(p.lstat().st_size for p in path.rglob('*') if p.is_file() or p.is_symlink()) if path.is_dir() else path.stat().st_size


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


def week5_inventory(root, verify=False):
    rows = []
    def check_package(path, report):
        p = safe(root, path/'model.safetensors')
        if not report.get('exact_roundtrip') or not p.is_file():
            raise ValueError(f'Week5 retained package/roundtrip missing: {p}')
        if p.stat().st_size != report['physical_bytes'] or (verify and sha(p) != report['sha256']):
            raise ValueError(f'Week5 retained package size/hash mismatch: {p}')
    for relative in ('checkpoints/week05-budget/restores', 'checkpoints/week05-staging/restores'):
        p = safe(root, relative)
        if not p.exists():
            continue
        if 'budget' in relative:
            live = root/'experiments/weekly/week05/runtime/budget/builds.json'
            archived = root/'docs/operations/week05-budget-evidence.json'
            builds = json.loads(live.read_text()) if live.exists() else json.loads(archived.read_text())['builds']
            for name in ('week2_base_control', 'b_budget_min_change', 'b_budget_protect_down', 'b_budget_spread_depth'):
                check_package(Path('checkpoints/week05-budget')/name, builds[name])
            # The Week2 control was an adapter merge over its compressed base.
            for name in ('adapter_model.safetensors', 'adapter_config.json'):
                if not safe(root, 'checkpoints/r18/adapters/b_postq_jsd_r8/'+name).is_file():
                    raise ValueError('Retain the Week2 adapter before removing its merged restore')
        else:
            for child in p.iterdir():
                if not child.is_dir():
                    raise ValueError(f'Unexpected staging restore entry: {child}')
                source = Path('checkpoints/week05-staging')/child.name
                check_package(source, json.loads(safe(root, source.with_suffix('.json')).read_text()))
        rows.append(dict(path=relative, bytes=size(p), reason='Week5 BF16 copies; compressed originals retained'))
    rows.extend(official_environments(root, 'week05'))
    return rows


def official_environments(root, period):
    if period not in ('week05', 'midsem'):
        raise ValueError(f'Unsupported evaluator period: {period}')
    rows = []
    # Only enumerate this parent; it is never a deletion target. Its children
    # may contain normal venv symlinks, checked separately below.
    parent = root/f'.work/{period}-official'
    if parent.is_symlink() or parent.resolve() != parent.absolute():
        raise ValueError(f'Symlink or redirected path: {parent}')
    if parent.exists():
        for run in sorted(parent.iterdir()):
            pattern = r'compression(?:10|20|40)-[a-z0-9_]+' if period == 'midsem' else r'compression(?:10|20)-[a-z0-9_]+'
            if not re.fullmatch(pattern, run.name):
                continue
            relative = str(run.relative_to(root)/'evaluator/.venv')
            env = root/relative
            if not env.exists() and not env.is_symlink():
                continue
            env = safe(root, relative, environment=True)
            rows.append(dict(path=relative, bytes=size(env), environment=True,
                             reason='recreatable uv environment only; evaluator logs/results/receipts retained'))
    return rows


def active_workers():
    lines = subprocess.run(['ps', '-eo', 'args'], text=True, capture_output=True, check=True).stdout.splitlines()
    found = []
    for line in lines:
        try:
            scripts = [Path(w).name for w in shlex.split(line) if w.endswith(('.py', '.sh')) and '\n' not in w]
        except ValueError:
            continue
        if any(re.search(r'(round(?:40|41|42|43)|(?:183|184|187|188|192|194|195|196|201|202|203|204|210|211|212|213|214)_).*\.(py|sh)$', s) for s in scripts):
            found.append(line)
        elif any(s in ('219_prepare_midsem.py', '221_upload_midsem.py', '222_verify_midsem_eval.py') for s in scripts):
            found.append(line)
        elif any(w in line for w in ('.work/week05-official/', '.work/midsem-official/', 'checkpoints/week05-budget/restores', 'checkpoints/week05-staging/restores')):
            found.append(line)
    return found


def apply(root, rows, *, retention='All packages, older raw sources, adapters, data and experiments retained', recovery_note=None):
    parent = root/'.work/retention'; parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='midsemester-', dir=parent))
    receipt = dict(planned=rows, removed=[], retention=retention)
    for row in rows:
        p = safe(root, row['path'], environment=row.get('environment', False))
        if size(p) != row['bytes']:
            raise ValueError(f'Target changed after validation: {p}')
        if row.get('environment'):
            out = dest/'metadata'/p.relative_to(root)/'pyvenv.cfg'
            out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p/'pyvenv.cfg', out)
        elif p.is_dir():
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
    if recovery_note is None:
        print('Not sent to trash. Models can be restored from retained packages; training-state resume needs recomputation.')
        print('Raw .pt serialization/metadata is not byte-identically recreated by decoding; learned model payload is retained.')
    else:
        print(recovery_note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true')
    p.add_argument('--week5-caches', action='store_true', help='Also remove old Week5 BF16 copies and official-test .venvs, retaining all evidence')
    p.add_argument('--midsem-caches', action='store_true', help='Also remove Midsem official-test .venvs only; keep evaluator code, logs, results and receipts')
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
        if args.week5_caches:
            lock = root/'.work/week05-budget/runner.lock'; lock.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('Week5 budget runner active; nothing deleted')
        if active_workers():
            raise SystemExit('Relevant training/evaluation worker active; stop/wait before cleanup')
        rows, notes = inventory(root, verify=args.apply)
        if args.week5_caches:
            rows += week5_inventory(root, verify=args.apply)
        if args.midsem_caches:
            rows += official_environments(root, 'midsem')
        for note in notes:
            print(note)
        for r in rows:
            print(f'  {r["bytes"]/2**30:8.2f} GiB  {r["path"]} — {r["reason"]}')
        print(f'Total candidate logical size: {sum(r["bytes"] for r in rows)/2**30:.2f} GiB (not guaranteed disk recovery; hardlinks may share storage)')
        print('KEEP every compressed package, R13/R14/R18, older raw artifacts, adapters, data/, experiments/, submission logs/results/receipts.')
        if args.apply and rows:
            apply(root, rows)
        elif not args.apply:
            print('DRY RUN. Re-run with --apply to verify hashes and remove only these paths.')


if __name__ == '__main__':
    main()
