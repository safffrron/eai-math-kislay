#!/usr/bin/env python3
"""Preview completed R51 scratch cleanup; optionally discard lower-ranked exports.

Stdlib only. Never touches home caches, other rounds, data, results, submissions,
or vendors. Run before R52, not alongside a worker in this repository.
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

spec = importlib.util.spec_from_file_location('retention', Path(__file__).with_name('218_cleanup_midsemester.py'))
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
ROUND = 'experiments/rounds/r51_dense_contest'
SCRATCH = tuple('checkpoints/r51/' + n for n in ('learning', 'additive', 'blocks'))
MANDATORY = 'b_sparse30k_s32'


def read(path):
    return json.loads(path.read_text())


def reviewed(root):
    archived = read(h.safe(root, ROUND + '/reviewed-evidence.json'))
    live = read(h.safe(root, ROUND + '/runtime/evidence.json'))
    if archived.get('status') != 'COMPLETE' or live.get('status') != 'COMPLETE':
        raise ValueError('Need COMPLETE reviewed and runtime R51 evidence')
    # A newly changed experiment must not be pruned using an old ranking.
    if live['candidates'] != archived['candidates'] or live['nomination'] != archived['nomination']:
        raise ValueError('Live R51 evidence differs from reviewed evidence; review before cleanup')
    for name, row in archived['candidates'].items():
        b = row.get('build')
        if b and (not re.fullmatch('[ab]_[a-z0-9_]+', name) or b['candidate'] != name
                  or b['status'] != 'SIZE_PASS' or not b['exact_roundtrip']
                  or not re.fullmatch('[0-9a-f]{64}', b['sha256'])):
            raise ValueError('Unexpected reviewed package: ' + name)
    return archived


def retained_names(evidence):
    """Rank on the same single dev seed, never on confirmation/transfer results."""
    keep = {MANDATORY, *evidence['nomination']['selected']}
    candidates = evidence['candidates']
    for band in 'ab':
        names = [n for n, v in candidates.items() if n.startswith(band + '_') and v.get('build')]
        for name in names:
            panel = candidates[name]['panels'].get('hmmt_dev_s5101', {})
            if panel.get('n') != 63 or not 0 <= panel.get('correct', -1) <= 63:
                raise ValueError('Missing matched dev63 result: ' + name)
        names.sort(key=lambda n: (-candidates[n]['panels']['hmmt_dev_s5101']['correct'],
                                  candidates[n]['build']['charged_directory_bytes'], n))
        keep.update(names[:10])
    return keep


def protected_paths(root):
    paths = [root / p for p in ('checkpoints/r52', 'checkpoints/r14_qwen3.5_short2500',
                              'data', 'experiments', 'submissions', '.work')]
    for n in (51, 52):
        binding = h.safe(root, f'data/r{n}/parents.json')
        if n == 51 and not binding.is_file():
            raise ValueError('Need frozen data/r51/parents.json')
        if binding.is_file():
            for row in read(binding).values():
                p = Path(row['path'])
                paths.append((p if p.is_absolute() else root / p).resolve())
    return paths


def overlaps(path, protected):
    return any(path == p or path in p.parents or p in path.parents for p in protected)


def inventory(root, prune=False, verify=False):
    evidence = reviewed(root)
    keep = retained_names(evidence)
    protected = protected_paths(root)
    builds = {n: v['build'] for n, v in evidence['candidates'].items() if v.get('build')}
    if MANDATORY not in builds:
        raise ValueError('R52 sparse32 input absent from review')
    scratch = [rel for rel in SCRATCH if (root / rel).exists() or (root / rel).is_symlink()]
    rows = []
    for name, build in sorted(builds.items()):
        folder = h.safe(root, f'checkpoints/r51/packages/{name}')
        if overlaps(folder, protected):
            keep.add(name)
        model = folder / 'model.safetensors'
        if not model.exists():
            if name in keep or (scratch and not prune):
                raise ValueError('Retained export missing: ' + str(model))
            continue  # Already-pruned losing package; metadata stays on disk.
        if not model.is_file() or read(folder / 'r51-build.json') != build:
            raise ValueError('Export receipt changed: ' + name)
        if model.stat().st_size != build['physical_bytes']:
            raise ValueError('Export size changed: ' + name)
        if verify:
            print('Hash-checking R51 export: ' + name, flush=True)
            if h.sha(model) != build['sha256']:
                raise ValueError('Export hash changed: ' + name)
        if prune and name not in keep:
            rows.append(dict(path=str(model.relative_to(root)), bytes=h.size(model),
                             reason='discard lower-ranked R51 weights; all scores/configs retained',
                             sha256=build['sha256']))
    # Verify the entire plan before deleting anything. Scratch contracts are
    # backed up by the existing receipt writer; no torch/pickle loading needed.
    for relative in scratch:
        path = h.safe(root, relative)
        if not path.is_dir() or overlaps(path, protected):
            raise ValueError('Scratch overlaps protected input or is not a directory: ' + relative)
        kind = path.name
        for child in path.iterdir():
            if not child.is_dir():
                raise ValueError('Unknown R51 scratch entry: ' + str(child))
            if kind == 'learning':
                related = [b for b in builds.values() if b['recipe'].get('trajectory') == child.name]
            else:
                related = [builds[child.name]] if child.name in builds else []
            if not related:
                raise ValueError('Scratch has no reviewed export: ' + str(child))
        rows.insert(0, dict(path=relative, bytes=h.size(path),
                            reason='completed R51 build/optimizer state; direct training resume sacrificed'))
    return rows, sorted(n for n in keep if n in builds)


def conflicting_workers(output, root, cwd_of, own_pid):
    conflicts = []
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3 or not parts[0].isdigit() or int(parts[0]) == own_pid:
            continue
        pid, _, args = parts
        explicit = re.search(r'(?:round|frontier)(?:51|52)(?:\b|[_\.])', args)
        explicit = explicit or any(p in args for p in ('checkpoints/r51', 'checkpoints/r52'))
        compute = re.search(r'python|vllm|VLLM::|ray::|torchrun|pt_elastic', args)
        if explicit:
            conflicts.append(f'PID {pid}: R51/R52 worker or input reference')
        elif compute:
            try:
                cwd = cwd_of(int(pid))
            except ProcessLookupError:
                continue
            if cwd is None or cwd == root or root in cwd.parents:
                conflicts.append(f'PID {pid}: compute worker in this repo or unreadable working directory')
    return conflicts


def proc_cwd(pid):
    try:
        return Path(os.readlink(f'/proc/{pid}/cwd')).resolve()
    except FileNotFoundError:
        if not Path(f'/proc/{pid}').exists():
            raise ProcessLookupError(pid)
        return None
    except PermissionError:
        return None


@contextlib.contextmanager
def idle(root):
    if not Path('/proc/self').exists():
        raise ValueError('--apply is intended for Linux Pandu; cannot check worker working directories here')
    with contextlib.ExitStack() as stack:
        for n in (51, 52):
            path = h.safe(root, f'.work/r{n}/runner.lock')
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f'R{n} runner is active; nothing deleted')
        def check():
            output = subprocess.run(['ps', '-u', str(os.getuid()), '-o', 'pid=,ppid=,args='],
                                    check=True, capture_output=True, text=True).stdout
            conflicts = conflicting_workers(output, root, proc_cwd, os.getpid())
            if conflicts:
                raise ValueError('\n'.join(conflicts) + '\nNothing deleted; no workers were stopped')
        check()
        yield check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true')
    p.add_argument('--prune-r51', action='store_true', help='also permanently discard lower-ranked R51 weights')
    args = p.parse_args()
    root = Path.cwd().resolve()
    if not (root / 'scripts/289_cleanup_completed_r51.py').is_file() or not (root / 'pyproject.toml').is_file():
        p.error('Run from eai-math-kislay')
    try:
        with idle(root) if args.apply else contextlib.nullcontext(None) as check:
            rows, keep = inventory(root, prune=args.prune_r51, verify=args.apply)
            for row in rows:
                print(f'{row["bytes"] / 2**30:8.2f} GiB  {row["path"]} — {row["reason"]}')
            print(f'Eligible logical size: {sum(r["bytes"] for r in rows) / 2**30:.2f} GiB; du savings may differ.')
            print('Protected R51 shortlist: ' + ', '.join(keep))
            print('KEEP all other rounds, R52 inputs, submissions, data, results, vendors and ALL home caches.')
            if args.apply and rows:
                check()  # Hashing can take minutes; recheck before any deletion.
                h.safe(root, '.work/retention')
                h.apply(root, rows, retention='Top10 R51 per band + nominees + bound inputs retained; all other rounds untouched',
                        recovery_note='Not sent to trash. Removed training state requires recomputation. '
                        'Pruned model weights, if requested, are NOT recoverable from JSON/evaluation results. '
                        'R51 is archived: do not rerun its full suite after pruning. R52 inputs are preserved.')
            elif not args.apply:
                print('DRY RUN. Add --apply to delete only this plan. Do not start repo workers during cleanup.')
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f'ABORT: {exc}\n')


if __name__ == '__main__':
    main()
