#!/usr/bin/env python3
"""Freeze stronger-teacher training and new hard confirmation; no test-label training."""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from eaimath import frontier50 as f


def setup():
    marker = Path('.work/r50/setup-pass.json'); marker.unlink(missing_ok=True)
    from transformers import Qwen3_5ForConditionalGeneration
    import vllm
    from eaimath.week5_container import CEILINGS
    f.old.old.resolve_safetensor_files(f.old.SOURCE)
    missing = [str(p/'model.safetensors') for p in f.PARENTS.values() if not (p/'model.safetensors').is_file()]
    for panel in (*f.PANELS, 'train', 'validation'):
        if not (f.old.DATA/(panel+'.jsonl')).exists():
            missing.append(str(f.old.DATA/(panel+'.jsonl')))
    if missing:
        raise FileNotFoundError('Retain these inputs; no older round is rerun:\n'+'\n'.join(missing))
    subprocess.run([sys.executable, 'scripts/270_smoke_round50.py'], check=True)
    f.atomic_json(marker, f.code_identity())
    print('R50 setup PASS. No package upgrades. Native tiny-model test only; full4B CUDA not certified.', flush=True)


def prepare_teacher():
    from huggingface_hub import HfApi, snapshot_download
    pin = f.DATA/'teacher-revision.json'
    if not pin.exists():
        f.atomic_json(pin, dict(repo=f.TEACHER_ID, revision=HfApi().model_info(f.TEACHER_ID).sha))
    saved = json.loads(pin.read_text())
    if saved['repo'] != f.TEACHER_ID:
        raise ValueError('Teacher pin changed')
    marker = f.TEACHER/'r50-download.json'
    if marker.exists():
        if json.loads(marker.read_text())!=saved:raise ValueError('Cached teacher revision changed')
        f.old.old.resolve_safetensor_files(f.TEACHER)
        return
    snapshot_download(f.TEACHER_ID, revision=saved['revision'], local_dir=f.TEACHER,
        allow_patterns=['*.safetensors', '*.json', '*.jinja', 'merges.txt', 'vocab.json', 'LICENSE'])
    f.old.old.resolve_safetensor_files(f.TEACHER)
    f.atomic_json(marker, saved)


def source_row(record, source, key):
    from eaimath.answers import extract_boxed
    if source == 'gsm':
        row = f.script('242_prepare_round47').source_row(record, source, key)
        if row:
            row['example_id'] = row['example_id'].replace('r47:', 'r50:')
        return row
    problem, solution = record['problem'].strip(), record['solution'].strip()
    # Unlike earlier rounds, symbolic/non-integer answers are retained. Missing
    # visual inputs and proof-only tasks are excluded explicitly.
    if re.search(r'\[asy\]|diagram|figure|prove\b|show that', problem, re.I):
        return None
    answer = extract_boxed(solution)
    if answer is None:
        return None
    return dict(example_id='r50:math:'+key, source='math', source_split='train',
        problem=problem, solution=solution, answer=answer, level=record.get('level', ''))


def partition(pools, all_seen, evaluation_seen, qhash):
    rng = random.Random(f.TRAIN_SEED)
    hard = [r for r in pools['math'] if r['level'] in ('Level 4', 'Level 5') and qhash(r['problem']) not in all_seen]
    rng.shuffle(hard)
    if len(hard) < 304:
        raise ValueError(f'Only{len(hard)} unused hard MATH questions; need304 for fresh256+dev48. Do not reuse exposed labels.')
    fresh, dev = hard[:256], hard[256:304]
    gsm = [r for r in pools['gsm'] if qhash(r['problem']) not in all_seen]
    rng.shuffle(gsm)
    if len(gsm) < 16:
        raise ValueError('Need16 unused GSM development questions')
    dev += gsm[:16]
    reserved = {qhash(r['problem']) for r in fresh+dev} | evaluation_seen
    train = []
    for source, count in (('math',768), ('gsm',256)):
        rows = [r for r in pools[source] if qhash(r['problem']) not in reserved]
        rng.shuffle(rows)
        if source == 'math':
            rows.sort(key=lambda r: r['level'] not in ('Level 4','Level 5'))
        if len(rows) < count:
            raise ValueError(f'Only{len(rows)} eligible {source} training questions, need{count}')
        train += rows[:count]
    rng.shuffle(train)
    return train, dev, fresh


def data():
    manifest = f.DATA/'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        for path, digest in saved['files'].items():
            if f.sha(path) != digest:
                raise ValueError('Frozen R50 data changed: '+path)
        print('[R50 data] frozen inputs reused; no historical rescan.', flush=True)
        return
    from datasets import load_dataset
    helper = f.script('249_prepare_round48')
    all_seen, evaluations, inputs = set(), set(), {}
    pattern = re.compile(r'audit|dev|gate|holdout|fresh|contest|checkpoint|main|gsm|rimo|formal|confirmation|signal', re.I)
    paths = [p for p in sorted(Path('data').rglob('*.jsonl')) if not p.is_relative_to(f.DATA)]
    for i, path in enumerate(paths, 1):
        cached = None
        stat = path.stat(); identity = dict(path=str(path.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        for root in (f.DATA, f.old.DATA, f.old.old.DATA):
            cache = root/'.exclusion-cache'/(f.old.old.fingerprint(str(path.resolve()))+'.json')
            if cache.exists():
                candidate = json.loads(cache.read_text())
                if candidate['identity'] == identity:
                    cached = candidate; break
        if cached is None:
            cached, _ = helper.scan_questions(path, f.DATA/'.exclusion-cache')
        all_seen.update(cached['questions'])
        if pattern.search(path.stem):
            evaluations.update(cached['questions'])
        inputs[str(path)] = cached['sha256']
        if i % 40 == 0 or i == len(paths):
            print(f'[R50 data] historical exclusions {i}/{len(paths)}', flush=True)
    revisions = json.loads(Path('data/r47/source-revisions.json').read_text())
    configs = dict(math=('EleutherAI/hendrycks_math', ('algebra','counting_and_probability','geometry',
        'intermediate_algebra','number_theory','prealgebra','precalculus')), gsm=('openai/gsm8k',('main',)))
    pools = {}
    for source, (repo, names) in configs.items():
        rows, seen = [], set()
        for config in names:
            for i, record in enumerate(load_dataset(repo, config, split='train', revision=revisions[repo])):
                row = source_row(record, source, f'{config}:{i}')
                if row and helper.question_hash(row['problem']) not in seen:
                    rows.append(row); seen.add(helper.question_hash(row['problem']))
        pools[source] = rows
    train, dev, fresh = partition(pools, all_seen, evaluations, helper.question_hash)
    f.write_rows(f.DATA/'pool.jsonl', train)
    for name, rows in (('dev',dev), ('fresh256',fresh)):
        f.write_rows(f.DATA/(name+'.jsonl'), [{k:r[k] for k in ('example_id','problem','answer','source')} for r in rows])
    for panel in f.PANELS:
        f.write_rows(f.DATA/(panel+'.jsonl'), f.read_rows(f.old.DATA/(panel+'.jsonl')))
    f.atomic_json(manifest, dict(version=f.VERSION, revisions=revisions, files={str(p):f.sha(p) for p in f.DATA.glob('*.jsonl')},
        exclusion_inputs=inputs, training=1024, dev=64, fresh_hard=256,
        note='Public TRAIN only; train excludes recorded eval questions. New dev/fresh exclude all indexed history. '
             'Symbolic MATH allowed; exact normalized exclusions, not semantic/pretraining-clean certification.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=('setup','data','teacher'))
    a = p.parse_args()
    {'setup':setup,'data':data,'teacher':prepare_teacher}[a.action]()
