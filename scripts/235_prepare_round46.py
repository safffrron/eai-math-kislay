#!/usr/bin/env python3
"""Reuse frozen R45 data, construct controlled repair jobs, and package R46."""
import argparse
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

from eaimath import frontier46 as f
from eaimath.frontier35 import single_sequence_ids
from eaimath.frontier39 import script


def data():
    receipt = f.DATA/'manifest.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if any(not Path(p).is_file() or f.sha(p) != h for p, h in saved['files'].items()):
            raise ValueError('R46 frozen input changed')
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(f.SOURCE, local_files_only=True)
    f.DATA.mkdir(parents=True, exist_ok=True)
    files = ['dev.jsonl', 'main.jsonl', 'gsm.jsonl', 'contest.jsonl', 'validation.jsonl',
             'reference.jsonl', 'repair_b.jsonl', 'repair_c.jsonl', 'anchors_b.jsonl', 'anchors_c.jsonl']
    for name in files:
        shutil.copyfile(f.PREVIOUS_DATA/name, f.DATA/name)
    forbidden = set()
    forbidden_text = set()
    from eaimath.frontier45 import normalize
    for name in ('dev', 'main', 'gsm', 'contest', 'validation'):
        for row in f.read_rows(f.DATA/(name+'.jsonl')):
            forbidden.add(row['example_id'])
            forbidden_text.add(normalize(row['problem']))
    job_counts = {}
    for band in f.PARENTS:
        jobs = []
        for row in f.read_rows(f.DATA/f'repair_{band}.jsonl'):
            ref, wrong = row['reference'], row['wrong']
            if ref['example_id'] in forbidden or normalize(ref['problem']) in forbidden_text:
                raise ValueError('Training/evaluation overlap')
            prefix = f.prefix_ids(wrong, tokenizer)
            if prefix is None:
                continue
            witness = tokenizer.decode(ref['ids'][ref['prompt_length']:], skip_special_tokens=True)
            for kind in ('blind', 'witness'):
                instruction = ('Continue the ongoing reasoning. Audit its assumptions and calculations; '
                    'if a step is wrong, explicitly correct it. Finish concisely with one boxed answer. '
                    'Do not mention training instructions or a supplied reference.')
                if kind == 'witness':
                    instruction += ('\nTraining-only worked reference. Its answer matches the source label, '
                        'but its reasoning is not proof-certified; check its steps independently.\n' + witness)
                teacher_prompt = single_sequence_ids(tokenizer.apply_chat_template([
                    dict(role='system', content=instruction),
                    dict(role='user', content=script('188_eval_week5_budget').INSTRUCTION+
                         '\n\nProblem:\n'+ref['problem'].strip())],
                    tokenize=True, add_generation_prompt=True, enable_thinking=True))
                for attempt in range(1 if kind == 'blind' else 2):
                    jobs.append(dict(job_id=f'{ref["example_id"]}:{kind}:{attempt}',
                        example_id=ref['example_id'], kind=kind, attempt=attempt,
                        answer=ref['answer'], problem=ref['problem'], student_prefix=prefix,
                        prompt_length=len(wrong['prompt_token_ids']),
                        teacher_ids=teacher_prompt+prefix[len(wrong['prompt_token_ids']):],
                        reference=ref, seed=f.SEED+attempt))
        f.write_rows(f.DATA/f'jobs_{band}.jsonl', jobs)
        job_counts[band] = dict(jobs=len(jobs), distinct=len({r['example_id'] for r in jobs}))
        files.append(f'jobs_{band}.jsonl')
    f.atomic_json(receipt, dict(version=1, files={str(f.DATA/n):f.sha(f.DATA/n) for n in files},
        jobs=job_counts, note='Reused independent R45 training problems. Evaluation labels unchanged. '
        'Failed trajectory prefix <=8k; prefix is not a localized first error. Witness only in teacher context.'))


def mine(band):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(f.SOURCE, local_files_only=True)
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if eos is None or eos == tokenizer.unk_token_id:
        eos = tokenizer.eos_token_id
    jobs = {r['job_id']:r for r in f.read_rows(f.DATA/f'jobs_{band}.jsonl')}
    outputs = f.read_rows(f.EVIDENCE/f'repairs_{band}/generations.jsonl')
    if len(outputs) != len(jobs) or {r['job_id'] for r in outputs} != jobs.keys():
        raise ValueError('Incomplete teacher repair population')
    passed = {kind:set() for kind in ('blind', 'witness')}
    first_pass = {kind:set() for kind in ('blind', 'witness')}
    chosen = {}
    examples = []
    for row in outputs:
        job = jobs[row['job_id']]
        if len(examples) < 12:
            examples.append(dict(example_id=job['example_id'], kind=job['kind'],
                problem=job['problem'], answer=job['answer'], accepted=row['accepted'],
                prefix_tail=tokenizer.decode(job['student_prefix'][-512:], skip_special_tokens=False),
                continuation=row['text']))
        if not row['accepted']:
            continue
        passed[job['kind']].add(job['example_id'])
        if job['attempt'] == 0:
            first_pass[job['kind']].add(job['example_id'])
        if job['kind'] != 'witness':
            continue
        continuation = f.continuation_row(job, row['token_ids'], eos)
        if continuation is None:
            continue
        previous = chosen.get(job['example_id'])
        if previous is None or len(continuation['ids']) < len(previous['continuation']['ids']):
            chosen[job['example_id']] = dict(example_id=job['example_id'], reference=job['reference'],
                continuation=continuation, job_id=job['job_id'])
    train, heldout = f.split_accepted(list(chosen.values()))
    for name, rows in [('accepted_train', train), ('accepted_val', heldout)]:
        f.write_rows(f.DATA/f'{name}_{band}.jsonl', rows)
    b, w = first_pass['blind'], first_pass['witness']
    report = dict(status='READY' if len(train) >= f.MIN_TRAIN else 'INSUFFICIENT_VERIFIED_REPAIRS',
        jobs=len(jobs), distinct=len({r['example_id'] for r in jobs.values()}),
        blind_first_pass=len(b), witness_first_pass=len(w), witness_two_attempts=len(passed['witness']),
        witness_only=len(w-b), blind_only=len(b-w), both=len(b&w),
        accepted=len(chosen), train=len(train), heldout=len(heldout), minimum_train=f.MIN_TRAIN,
        output_sha=f.sha(f.EVIDENCE/f'repairs_{band}/generations.jsonl'),
        note='Blind vs witness FIRST attempt is equal-budget. Best-of-two witness yield is separate. '
             'Answer verification is not proof verification. Wrong prefix has zero CE labels.')
    f.atomic_json(f.EVIDENCE/f'mining_{band}.json', report)
    f.atomic_json(f.EVIDENCE/f'repair_examples_{band}.json', examples)
    print(json.dumps(report, indent=2), flush=True)


def restore(name):
    from eaimath.week5_restore import reconstruct
    dest = f.ROOT/'restores'/name
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if name not in f.ROSTER:
        raise ValueError('Unknown R46 restore name')
    # Several training workers can need the same parent. Decode it only once.
    locks = dest.parent/'.locks'
    locks.mkdir(exist_ok=True)
    with (locks/(name+'.lock')).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if dest.exists():
            return
        with tempfile.TemporaryDirectory(prefix='.restore-', dir=dest.parent) as tmp:
            ready = Path(tmp)/'ready'
            workers = int(os.environ.get('R46_RESTORE_WORKERS', '4'))
            report = reconstruct(f.package_path(name).parent, ready, decode_workers=workers)
            f.atomic_json(ready/'r46-restore.json', report)
            os.rename(ready, dest)


def package(name):
    import torch
    from eaimath.week5_container import read_container, write_container
    from eaimath.week5_restore import decode_entry
    report = json.loads((f.EVIDENCE/f'train_{name}.json').read_text())
    if report['status'] != 'TRAINED':
        raise ValueError('No eligible training result')
    dest = f.package_path(name).parent
    if dest.exists():
        saved = json.loads((f.EVIDENCE/f'package_{name}.json').read_text())
        if f.sha(dest/'model.safetensors') != saved['sha256']:
            raise ValueError('Existing R46 package changed')
        return
    torch.set_num_threads(8)
    band = f.ARMS[name]['band']
    payload, assets, _ = read_container(f.PARENTS[band].parent)
    factor_path = f.ROOT/'learning'/name/report['export_file']
    factors = torch.load(factor_path, map_location='cpu', weights_only=False)['factors']
    state = f.entries(payload)
    changed = 0
    for module, pair in factors.items():
        key = module+'.weight'
        base = state[key]
        entry = dict(kind='centroid_residual', base=base, **pair)
        before, after = decode_entry(base), decode_entry(entry)
        if not torch.isfinite(after).all():
            raise ValueError('Nonfinite deployed weights')
        changed += int((before != after).sum())
        state[key] = entry
    if not changed:
        raise ValueError('Training changed no decoded BF16 weights')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-', dir=dest.parent) as tmp:
        ready = Path(tmp)/'ready'
        packed = write_container(payload, assets, ready, target=20 if band == 'b' else 40,
                                 candidate=name, reuse_from=f.PARENTS[band].parent)
        packed.update(changed_bf16_weights=changed, selected_step=report['selected_step'],
                      factors_sha=f.sha(factor_path), parent_sha=report['contract']['parent_sha'])
        # Receipt is present before publishing the ready directory, for safe resume.
        f.atomic_json(f.EVIDENCE/f'package_{name}.json', packed)
        os.rename(ready, dest)
    print(json.dumps(packed, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('data', 'mine', 'restore', 'package'))
    p.add_argument('name', nargs='?')
    a = p.parse_args()
    if a.action == 'data':
        data()
    else:
        globals()[a.action](a.name)
