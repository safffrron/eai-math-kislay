#!/usr/bin/env python3
"""Freeze stronger-teacher training and new hard confirmation; no test-label training."""
import argparse
import json
import os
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


def input_cache():
    """CPU-only teacher prompts plus student prompts/canonical token sequences.

    Future teacher completion text cannot be tokenized until it is generated.
    These cached inputs preserve the original prompt/answer math and IDs.
    """
    identity=dict(pool=f.sha(f.DATA/'pool.jsonl'),teacher_pin=f.sha(f.DATA/'teacher-revision.json'),
        instruction=f.old.old.fingerprint(f.script('188_eval_week5_budget').INSTRUCTION),
        tokenizer_files={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
            for root in (f.TEACHER,f.old.SOURCE)
            for p in sorted(root.iterdir()) if p.name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','config.json')})
    path=f.DATA/'input-cache.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['identity']!=identity:raise ValueError('Cached R50 inputs changed; inspect inputs before rebuilding')
        return saved
    from transformers import AutoTokenizer
    from eaimath.frontier35 import single_sequence_ids
    teacher=AutoTokenizer.from_pretrained(f.TEACHER,local_files_only=True)
    student=AutoTokenizer.from_pretrained(f.old.SOURCE,local_files_only=True)
    instruction=f.script('188_eval_week5_budget').INSTRUCTION
    rows={}
    for row in f.read_rows(f.DATA/'pool.jsonl'):
        messages=[dict(role='user',content=instruction+'\n\nProblem:\n'+row['problem'])]
        prompt=teacher.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        if len(teacher.encode(prompt,add_special_tokens=False))>2768:
            raise ValueError('Teacher prompt too long for30k output: '+row['example_id'])
        ids=single_sequence_ids(student.apply_chat_template(messages,tokenize=True,
            add_generation_prompt=True,enable_thinking=True))
        if len(ids)>=8000:raise ValueError('Student prompt leaves no8k completion: '+row['example_id'])
        canonical=ids+student.encode(row['solution']+'\n</think>\n\\boxed{'+row['answer']+'}',
            add_special_tokens=False)+[student.eos_token_id]
        rows[row['example_id']]=dict(teacher_prompt=prompt,student_prompt_ids=ids,canonical_ids=canonical)
    saved=dict(identity=identity,rows=rows)
    f.atomic_json(path,saved)
    print(f'[R50 CPU] cached{len(rows)} teacher/student prompts and canonical sequences',flush=True)
    return saved


def cpu_prepare(skip_restores=False):
    import fcntl
    # Also protect direct Python invocation; the shell wrapper hides CUDA before
    # importing torch/vLLM. No teacher.generate/train/evaluation is called here.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    lockpath=Path('.work/r50/runner.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('R50 already running; CPU preparation cannot change active inputs.')
        print('[R50 CPU] GPU visibility disabled. Preparing without GPU allocation.',flush=True)
        setup();data();prepare_teacher()
        f.script('266_teacher_round50').freeze_contract(write=True)
        input_cache()
        restored=[]
        if not skip_restores:
            import torch
            torch.set_num_threads(8)
            print('[R50 CPU] preparing six shared BF16 parents (~50GiB extra disk, one at a time)',flush=True)
            evaluation=f.evaluation_module()
            for i,(name,path) in enumerate(f.PARENTS.items(),1):
                print(f'[R50 CPU] parent{i}/{len(f.PARENTS)}: {name}',flush=True)
                model,digest=evaluation.ready('parent_'+name,path)
                restored.append(dict(name=name,path=str(model),package_sha256=digest))
        f.atomic_json(Path('.work/r50/cpu-prepared.json'),dict(status='CPU_PREPARED',restores=restored,
            data_sha=f.sha(f.DATA/'manifest.json'),input_sha=f.sha(f.DATA/'input-cache.json'),
            note='Not GPU/runtime certification. Teacher outputs and new trained-model exports still require later processing.'))
        print('[R50 CPU] COMPLETE. Later run ./scripts/run_round50.sh with free physical GPUs; cached work is reused.',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=('setup','data','teacher','inputs','cpu'))
    p.add_argument('--skip-restores',action='store_true',help='CPU prep without the ~50GiB BF16 cache')
    a = p.parse_args()
    if a.action=='cpu':cpu_prepare(a.skip_restores)
    else:{'setup':setup,'data':data,'teacher':prepare_teacher,'inputs':input_cache}[a.action]()
