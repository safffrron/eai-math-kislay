#!/usr/bin/env python3
"""Preview-first R48 cache cleanup; optional finite-list losing-weight pruning.

Default keeps EVERY packaged experiment model. --drop-rejected additionally discards
13 failed/poor R48 recipes, R47 waves 1/2 and final CE arms, and R47 training
state. Keep the final R47 RL arms, all R48 C models, QTIP/GPTQ/GPTAQ B controls,
all submissions, R49 inputs, and every generation/report. --while-round49 lets
R49 and its descendant vLLM workers continue; older conflicting runs still block
--apply. No torch/CUDA imports and no ripgrep requirement.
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


spec = importlib.util.spec_from_file_location('retention_helpers', Path(__file__).with_name('218_cleanup_midsemester.py'))
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
ROUNDS = {47: 'r47_outcome_learning', 48: 'r48_canonical_frontier'}
CACHES = (
    'checkpoints/r48/downloads/nota', 'checkpoints/r48/downloads/quasar',
    'checkpoints/r48/sources/quasar', 'checkpoints/r48/hessians/quasar',
)
REJECTED48 = (
    'hqq_a_binary', 'hqq_a_mixed', 'sinq_a_mixed', 'hqq_a_quasar', 'qtip_a_quasar',
    'hqq_b', 'sinq_b', 'hqq_b_g64', 'sinq_b_g64', 'hqq_b_gdn4', 'sinq_b_gdn4',
    'hqq_b_quasar', 'sinq_b_quasar',
)
REJECTED47 = tuple(f'{arm}_w{wave}' for arm in ('b_ce', 'b_rl', 'c_ce', 'c_rl')
                   for wave in (1, 2)) + ('b_ce_w3', 'c_ce_w3')
# Immutable R49 parents. Do not infer deletability from age, size or directory name.
R49_PACKAGES = (
    'checkpoints/r43/packages/b_tile', 'checkpoints/r44/packages/a_offline_jsd_p2',
    'checkpoints/r44/packages/c_uniform6',
    *(f'checkpoints/r48/packages/{name}' for name in (
        'qtip_a_mlp1_gdn2', 'qtip_b', 'qtip_c', 'hqq_c_w6e4', 'gptaq_c')),
)
PROTECTED = tuple(Path(p) for p in (
    *R49_PACKAGES, 'checkpoints/r49', 'checkpoints/r14_qwen3.5_short2500',
    'checkpoints/r48/hessians/short2500', '.work/r48', '.work/r49',
    'checkpoints/midsem', 'checkpoints/week05-staging', 'checkpoints/week05-budget',
    'checkpoints/r18', 'data', 'experiments', 'submissions',
))


def read(path):
    return json.loads(path.read_text())


def evidence(root, number):
    folder = root / 'experiments/rounds' / ROUNDS[number]
    if number == 48:
        # Frozen reviewed hashes identify the actual completed experiment, not
        # a newly rebuilt same-name model. Runtime status catches partial reruns.
        reviewed = read(folder / 'reviewed-metrics.json')
        live = folder / 'runtime/evidence.json'
        if reviewed.get('status') != 'MEGA_COMPLETE' or (live.exists() and read(live).get('status') != 'MEGA_COMPLETE'):
            raise ValueError('R48 is not recorded complete; finish/review it before pruning')
        return {name: r['build'] for name, r in reviewed['candidates'].items() if r.get('build')}
    reviewed = read(folder / 'reviewed-evidence.json')
    return {key.removeprefix('package_'): value for key, value in reviewed['metadata'].items()
            if key.startswith('package_')}


def inventory(root, drop_rejected=False, verify=False):
    rows = []
    reports = {}
    verified = set()

    def package(number, name):
        path = h.safe(root, f'checkpoints/r{number}/packages/{name}/model.safetensors')
        if (number, name) in verified:
            return path
        if number not in reports:
            reports[number] = evidence(root, number)
        report = reports[number].get(name, {})
        if (not path.is_file() or report.get('physical_bytes') != path.stat().st_size
                or not re.fullmatch('[0-9a-f]{64}', report.get('sha256', ''))):
            raise ValueError(f'Missing/changed package or reviewed receipt: {path}')
        if verify and h.sha(path) != report['sha256']:
            raise ValueError(f'Hash mismatch; nothing deleted: {path}')
        verified.add((number, name))
        return path

    def add(relative, reason):
        rel = Path(relative)
        if any(rel == p or p in rel.parents or rel in p.parents for p in PROTECTED):
            raise ValueError(f'Protected path overlap: {relative}')
        path = h.safe(root, rel)
        rows.append(dict(path=str(rel), bytes=h.size(path), reason=reason))

    present_caches = [p for p in CACHES if (root / p).exists() or (root / p).is_symlink()]
    if present_caches:
        for name in ('nota_c', 'quasar_c'):
            package(48, name)
        for path in present_caches:
            add(path, 'unused R48 author cache; standalone Nota/QUASAR C models retained; regenerable')
    if drop_rejected:
        for number, names in ((48, REJECTED48), (47, REJECTED47)):
            for name in names:
                rel = f'checkpoints/r{number}/packages/{name}/model.safetensors'
                if (root / rel).exists() or (root / rel).is_symlink():
                    if number == 47:
                        for final in ('b_rl_w3', 'c_rl_w3'):
                            package(47, final)
                    package(number, name)
                    add(rel, 'DISCARD learned model; evaluation/JSON retained; exact regeneration NOT guaranteed')
        learning = 'checkpoints/r47/learning'
        if (root / learning).exists() or (root / learning).is_symlink():
            for name in ('b_rl_w3', 'c_rl_w3'):
                package(47, name)
            add(learning, 'DISCARD old training state; final RL packages retained; no historical training resume')
    if rows:
        # Cheap presence checks, not an expensive reload of all R49 parents.
        for rel in R49_PACKAGES:
            if not h.safe(root, rel + '/model.safetensors').is_file():
                raise ValueError(f'R49 retained parent missing: {rel}; nothing deleted')
        source = h.safe(root, 'checkpoints/r14_qwen3.5_short2500')
        if not any(source.glob('*.safetensors')):
            raise ValueError('R14 source weights missing; nothing deleted')
        if not h.safe(root, 'checkpoints/r48/hessians/short2500').is_dir():
            raise ValueError('R49 short2500 Hessian cache missing; nothing deleted')
    return rows


def conflicting_workers(output, while_round49=False):
    processes = {}
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            processes[int(parts[0])] = (int(parts[1]), parts[2], line.strip())
    allowed = {pid for pid, (_, args, _) in processes.items()
               if re.search(r'(?:round|frontier)49(?:\b|[_\.])', args)} if while_round49 else set()
    # vLLM process titles often omit the model/round. Follow PPIDs instead of
    # treating every anonymous EngineCore as safe or blocking every GPU process.
    while True:
        descendants = {pid for pid, (parent, _, _) in processes.items() if parent in allowed}
        expanded = allowed | descendants
        if expanded == allowed:
            break
        allowed = expanded
    targets = (*CACHES, 'checkpoints/r47/learning',
               *(f'checkpoints/r48/packages/{n}/' for n in REJECTED48),
               *(f'checkpoints/r47/packages/{n}/' for n in REJECTED47))
    conflicts = []
    for pid, (_, args, line) in processes.items():
        old_run = re.search(r'(?:round|frontier)4[4-8](?:\b|[_\.])', args)
        mentions_target = any(p in args for p in targets)
        research = re.search(r'(?:round|frontier)4[4-9](?:\b|[_\.])|vllm|VLLM::', args)
        if old_run or mentions_target or (research and pid not in allowed):
            conflicts.append(line)
    return conflicts


def active_workers(while_round49=False):
    # Own processes only; no installations and no interference with labmates.
    output = subprocess.run(['ps', '-u', str(os.getuid()), '-o', 'pid=,ppid=,args='],
                            check=True, capture_output=True, text=True).stdout
    return conflicting_workers(output, while_round49)


@contextlib.contextmanager
def idle(root, while_round49=False):
    with contextlib.ExitStack() as stack:
        # Lock only possible writers/consumers of deleted paths in concurrent
        # mode. Never acquire or modify the active R49 runner's lock/state.
        for number in range(44, 49 if while_round49 else 50):
            lock = h.safe(root, f'.work/r{number}/runner.lock')
            lock.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f'R{number} is running. Pause/wait before cleanup; nothing deleted')
        workers = active_workers(while_round49=True) if while_round49 else active_workers()
        if workers:
            raise ValueError('Conflicting or unclassified workers active; nothing deleted:\n' + '\n'.join(workers))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drop-rejected', action='store_true', help='Also permanently discard the documented R47/R48 weights/training state')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--while-round49', action='store_true', help='Allow the audited R49 runner and its workers to continue; still refuse old/conflicting workers')
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root / 'pyproject.toml').is_file() or not (root / 'scripts/264_cleanup_after48.py').is_file():
        parser.error('Run from the eai-math-kislay repository root')
    try:
        with idle(root, args.while_round49) if args.apply else contextlib.nullcontext():
            if args.apply:
                print('Verifying reviewed package hashes before any deletion...', flush=True)
            rows = inventory(root, args.drop_rejected, verify=args.apply)
            for row in rows:
                print(f'{row["bytes"]/2**30:8.2f} GiB  {row["path"]} — {row["reason"]}')
            print(f'Total eligible logical size: {sum(r["bytes"] for r in rows)/2**30:.2f} GiB; actual du saving can differ.')
            print('KEEP submissions, all R49 inputs/outputs, short2500 Hessians, all R48 C models, strong B/A alternatives, data and all evaluation evidence.')
            if args.apply and rows:
                h.safe(root, '.work/retention')
                h.apply(root, rows, retention='R49 inputs, submissions, shortlisted alternatives and all data/evaluation evidence retained',
                        recovery_note='No trash copy. Author caches can be regenerated. Pruned learned weights/training state require recomputation, NOT guaranteed byte-identical. Do not blindly resume R47/R48 after pruning.')
            elif not args.apply:
                print('DRY RUN. --apply verifies hashes then removes only these paths. Use --while-round49 to keep R49 running.')
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f'ABORT: {exc}\n')


if __name__ == '__main__':
    main()
