#!/usr/bin/env python3
"""Check the existing environment and freeze R49 train/validation/confirmation."""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from eaimath import frontier49 as f


def setup():
    f.SETUP_RECEIPT.unlink(missing_ok=True)
    f.old.require_setup()
    f.old.resolve_safetensor_files(f.SOURCE)
    required = [f.package(n)/'model.safetensors' for n in f.CONTROLS]
    required += [f.package('qtip_a_mlp1_gdn2')/'model.safetensors',
                 f.old.ROOT/'hessians/short2500/complete.json']
    required += [f.old.DATA/(n+'.jsonl') for n in (*f.old.PANELS, 'fresh1024', 'calibration')]
    required += [f.old.DATA/'manifest.json', f.old.DATA/'mega-manifest.json',
                 Path('data/r47/source-revisions.json')]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Keep these R48 inputs; no old experiment is automatically rerun:\n'+'\n'.join(missing))
    hessian = json.loads((f.old.ROOT/'hessians/short2500/complete.json').read_text())
    expected = dict(source=f.old.source_identity(f.SOURCE),
        calibration=f.sha(f.old.DATA/'calibration.jsonl'),
        statistic='uncentered X.T X / positions; all input positions')
    if hessian['contract'] != expected or hessian['projections'] != 200:
        raise ValueError('Retained QTIP Hessians do not match the current source/calibration')
    # Real installed constructor, including regex application to native names.
    for name in ('c_gptaq_gdn8_e8', 'c_gptaq_mlp8_e8'):
        config = f.gptaq_config(f.ARMS[name])
        print(f'[R49 setup] native GPTAQ mixed4/8 PASS: {name}, {config.dynamic}', flush=True)
    subprocess.run([sys.executable, 'scripts/263_smoke_round49.py'], check=True)
    f.atomic_json(f.SETUP_RECEIPT, f.code_identity())
    print('R49 setup PASS. Existing eai/CUDA packages unchanged. No full4B CUDA capacity claim.', flush=True)


def tokenize(row, tok):
    from eaimath.frontier35 import single_sequence_ids
    instruction = f.script('188_eval_week5_budget').INSTRUCTION
    prompt = single_sequence_ids(tok.apply_chat_template(
        [dict(role='user', content=instruction+'\n\nProblem:\n'+row['problem'])],
        tokenize=True, add_generation_prompt=True, enable_thinking=True))
    # Complete canonical solutions only: never turn a truncated prefix into EOS.
    completion = tok.encode(row['solution']+'\n</think>\n\\boxed{'+row['answer']+'}<|im_end|>',
                            add_special_tokens=False)
    if not completion or len(prompt)+len(completion) > f.CONTEXT:
        return None
    return {**row, 'ids': prompt+completion, 'prompt_length': len(prompt)}


def partition(pool, all_seen, evaluation_seen, qhash, seed=4901):
    """Fresh/validation cannot have appeared in ANY recorded data; training may
    reuse known public TRAIN examples but never recorded evaluation questions.
    """
    unseen = [r for r in pool if qhash(r['problem']) not in all_seen]
    random.Random(seed).shuffle(unseen)
    if len(unseen) < 576:
        raise ValueError(f'Need576 unseen examples per source (64 validation+512 fresh); got{len(unseen)}')
    validation, fresh = unseen[:64], unseen[64:576]
    reserved = {qhash(r['problem']) for r in validation+fresh}
    train = [r for r in pool if qhash(r['problem']) not in reserved | evaluation_seen]
    random.Random(seed+1).shuffle(train)
    if len(train) < 512:
        raise ValueError(f'Need512 complete non-evaluation training examples per source; got{len(train)}')
    return train[:512], validation, fresh


def data():
    receipt = f.DATA/'manifest.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        for path, digest in saved['files'].items():
            if f.sha(path) != digest:
                raise ValueError('Frozen R49 data changed: '+path)
        print('[R49 data] reused frozen panels/train/validation/fresh; no historical rescan.', flush=True)
        return
    from transformers import AutoTokenizer
    from datasets import load_dataset
    helpers = f.script('249_prepare_round48')
    source_row = f.script('242_prepare_round47').source_row
    f.DATA.mkdir(parents=True, exist_ok=True)
    all_seen, evaluation_seen = set(), set()
    inputs = {}
    paths = [p for p in sorted(Path('data').rglob('*.jsonl')) if not p.is_relative_to(f.DATA)]
    evaluation_name = re.compile(r'audit|dev|gate|holdout|fresh|contest|checkpoint|main|gsm|rimo|formal|confirmation|signal', re.I)
    for i, path in enumerate(paths, 1):
        # Read valid R48 question-index caches without touching its frozen files.
        cached = f.old.DATA/'.exclusion-cache'/(f.old.fingerprint(str(path.resolve()))+'.json')
        saved = json.loads(cached.read_text()) if cached.exists() else None
        stat = path.stat()
        identity = dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if saved is None or saved['identity'] != identity:
            saved, _ = helpers.scan_questions(path, f.DATA/'.exclusion-cache')
        all_seen.update(saved['questions'])
        if evaluation_name.search(path.stem):
            evaluation_seen.update(saved['questions'])
        inputs[str(path)] = saved['sha256']
        if i % 30 == 0 or i == len(paths):
            print(f'[R49 data] exclusion index {i}/{len(paths)} (R48 caches reused)', flush=True)
    for panel in f.PANELS:
        parent = 'contest' if panel == 'contest_s4520' else panel
        f.write_rows(f.DATA/(panel+'.jsonl'), f.read_rows(f.old.DATA/(parent+'.jsonl')))
    f.write_rows(f.DATA/'dev.jsonl', f.read_rows(f.old.DATA/'dev.jsonl')[:32])
    # Builder's R48 facade needs source fingerprints + unchanged calibration.
    f.write_rows(f.DATA/'calibration.jsonl', f.read_rows(f.old.DATA/'calibration.jsonl'))
    f.atomic_json(f.DATA/'source-manifest.json', json.loads((f.old.DATA/'manifest.json').read_text()))
    revisions = json.loads(Path('data/r47/source-revisions.json').read_text())
    configs = {'math': ('EleutherAI/hendrycks_math', ('algebra', 'counting_and_probability', 'geometry',
        'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus')),
        'gsm': ('openai/gsm8k', ('main',))}
    tok = AutoTokenizer.from_pretrained(f.SOURCE, local_files_only=True)
    train, validation, fresh = [], [], []
    for source, (repo, names) in configs.items():
        pool, seen = [], set()
        for config in names:
            for i, record in enumerate(load_dataset(repo, config, split='train', revision=revisions[repo])):
                row = source_row(record, source, f'{config}:{i}')
                if row is None:
                    continue
                h = helpers.question_hash(row['problem'])
                if h in seen:
                    continue
                row['example_id'] = row['example_id'].replace('r47:', 'r49:')
                row = tokenize(row, tok)
                if row is not None:
                    pool.append(row); seen.add(h)
        a, b, c = partition(pool, all_seen, evaluation_seen, helpers.question_hash)
        train.extend(a); validation.extend(b); fresh.extend(c)
        print(f'[R49 data] {source}: 512 train +64 validation +512 reserved confirmation', flush=True)
    random.Random(f.TRAIN_SEED).shuffle(train)
    f.write_rows(f.DATA/'train.jsonl', train)
    f.write_rows(f.DATA/'validation.jsonl', validation)
    f.write_rows(f.DATA/'fresh1024.jsonl', [{k: r[k] for k in ('example_id', 'problem', 'answer', 'source')} for r in fresh])
    f.atomic_json(receipt, dict(version=f.VERSION, source_sha256=json.loads((f.DATA/'source-manifest.json').read_text())['source_sha256'],
        files={str(p): f.sha(p) for p in f.DATA.glob('*.jsonl')}, revisions=revisions,
        exclusion_inputs=inputs, train=1024, validation=128, fresh=1024, context=f.CONTEXT,
        note='TRAIN canonical complete solutions; validation/fresh exclude ALL recorded questions. '
             'Training excludes recorded evaluation questions, may reuse older TRAIN examples. '
             'Numeric/no-diagram subset; no near-duplicate/pretraining-clean claim. R48 fresh is exposed, not reused as new confirmation.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('setup', 'data'))
    args = p.parse_args()
    setup() if args.action == 'setup' else data()
