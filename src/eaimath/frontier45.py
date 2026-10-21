"""R45: source/lexical causal tests and answer-verified privileged repair.

Not outcome RL, proof verification, or a faithful implementation of SSOPD.
Only the teacher sees the witness; the deployed student receives the normal prompt.
"""
from pathlib import Path
from eaimath.frontier44 import (SOURCE, entries, eligible, residual_linear, divergence,
                                atomic_json, atomic_torch, read_rows, write_rows, sha)

ROOT = Path('checkpoints/r45')
DATA = Path('data/r45')
EVIDENCE = Path('experiments/rounds/r45_verified_repair/runtime')
ORIGINAL_ID = 'Qwen/Qwen3.5-4B'
PARENTS = {
    'b': Path('checkpoints/r43/packages/b_tile/model.safetensors'),
    'c': Path('checkpoints/midsem/packages/c_r18_tail/model.safetensors'),
}
R44_B = Path('checkpoints/r44/packages/b_offline_jsd_p2/model.safetensors')
C6_SHORT = Path('checkpoints/r44/packages/c_uniform6/model.safetensors')
TARGETS = {'b': 20, 'c': 40}
ARMS = {f'{b}_{mode}': dict(band=b, mode=mode, rank=2 if b == 'b' else 16)
        for b in PARENTS for mode in ('verified_ce', 'witness_jsd')}
CHEAP = ('c_original6', 'b_scale25', 'b_scale50', 'b_token_rows')
DIAGNOSTIC = 'b_full_embedding'
SEED = 4501
STEPS = 1024
CONTEXT = 16384
POSITIONS = 64
MIN_REPAIRS = 128


def package_path(name):
    if name == 'c_short6':
        return C6_SHORT
    return PARENTS[name] if name in PARENTS else ROOT/'packages'/name/'model.safetensors'


def original_path():
    import json
    return Path(json.loads((EVIDENCE/'original_source.json').read_text())['path'])


def normalize(text):
    import re
    return re.sub(r'\s+', '', text).casefold()


def select_repairs(references, rollouts):
    """One failed trajectory per distinct training question, not per sample.

    Prioritize finished errors before truncated ones. Answer verification is
    a necessary filter, not proof of a valid chain of reasoning.
    """
    refs = {r['example_id']: r for r in references}
    failures = {}; successes = set()
    for row in rollouts:
        key = row['example_id']
        if key not in refs:
            raise ValueError('Rollout outside frozen training population')
        if row['correct']:
            successes.add(key)
            continue
        if not row.get('generated_token_ids') or not row.get('prompt_token_ids'):
            raise ValueError('Repair requires exact rollout token IDs')
        previous = failures.get(key)
        score = (not row['finished'], len(row['generated_token_ids']))
        if previous is None or score < (not previous['finished'], len(previous['generated_token_ids'])):
            failures[key] = row
    pairs = []
    for key, row in sorted(failures.items()):
        pairs.append(dict(reference=refs[key], rollout=row))
    return pairs, dict(distinct_failed=len(pairs), mixed_student_outcomes=len(successes & failures.keys()),
                       student_successes=len(successes), total_questions=len(refs))


def repair_view(row, step, context=CONTEXT, positions=POSITIONS):
    """Keep all preceding context. Alternate early and late prefix endpoints.

    Distillation sites only: wrong rollout tokens NEVER become CE labels.
    Late mode trains the final 2k positions of a full <=16k prefix.
    """
    import torch
    prompt = len(row['prompt_token_ids'])
    ids = row['prompt_token_ids'] + row['generated_token_ids']
    end = min(len(ids), context)
    if end <= prompt + 1:
        raise ValueError('No trainable completion')
    if step % 2 == 0:
        end = min(end, max(prompt + 2, 4096))
    start = max(prompt - 1, end - 2048) if step % 2 else prompt - 1
    sites = torch.linspace(start, end - 2, min(positions, end - 1 - start)).long().unique()
    return ids[:end], sites


def aligned_teacher(student_ids, student_prompt_length, teacher_prompt, sites):
    """Same completion prefix, shifted prediction positions, no answer leakage to student."""
    offset = len(teacher_prompt) - student_prompt_length
    return teacher_prompt + student_ids[student_prompt_length:], sites + offset


def choose_nominees(scores):
    """Dev only. One eligible contender per band; never promote the oversized diagnostic."""
    chosen = {}
    for band in PARENTS:
        baseline = scores[band]
        options = [name for name, r in scores.items() if name.startswith(band + '_')
                   and name != DIAGNOSTIC and r.get('eligible', False)
                   and r['accuracy'] >= baseline['accuracy'] - .02
                   and r['trunc'] <= baseline['trunc'] + .04]
        chosen[band] = min(options, key=lambda n: (-scores[n]['accuracy'], scores[n]['trunc'], n)) if options else None
    return chosen
