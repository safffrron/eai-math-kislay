#!/usr/bin/env python3
"""Retained training split, fresh numeric-answer audit, no exposed failure training."""
import json
import re
from pathlib import Path
from eaimath.frontier39 import *


def main():
    from datasets import load_dataset
    path = DATA / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        assert all(sha(p) == h for p,h in manifest['files'].items()), 'R39 frozen data changed'
        print('R39 frozen data verified')
        return
    prep = script('161_prepare_round38')
    exclusion = prep.Exclusion()
    history = {}
    for p in sorted(Path('data').rglob('*.jsonl')):
        if DATA in p.parents or p.stat().st_size > 100_000_000:
            continue
        for row in read_rows(p):
            problem = row.get('problem', row.get('question'))
            if problem:
                exclusion.add(problem)
        history[str(p)] = sha(p)
    revision = json.loads(Path('data/r38/source-revisions.json').read_text())['martheballon/Omni-MATH-2']
    source = load_dataset('martheballon/Omni-MATH-2', revision=revision, split='train')
    pool = []
    for row in source:
        answer = str(row['answer']).strip()
        # Pre-outcome answer-type rule excludes witness/proof/multipart scoring.
        # This deliberately narrower population is NOT all of Omni-MATH.
        if not re.fullmatch(r'-?\d+(?:/\d+)?', answer):
            continue
        if row.get('tags') or re.search(r'aime|hmmt|math.?500', str(row.get('source','')), re.I):
            continue
        if exclusion.contains(row['problem']):
            continue
        pool.append({'example_id': f"omni2:{row['id']}", 'problem': row['problem'], 'answer': answer,
            'source': 'Omni-MATH-2 numeric-only',
            'metadata': {'difficulty': float(row['difficulty']), 'topic': str(row['domain']), 'revision': revision}})
    # Balance a larger pool then eliminate duplicates between selected questions.
    candidates = prep.balanced(pool, min(len(pool),3000), 3901)
    chosen = []
    for row in candidates:
        if exclusion.contains(row['problem']):
            continue
        exclusion.add(row['problem'])
        chosen.append(row)
        if len(chosen) == 300:
            break
    if len(chosen) < 300:
        raise RuntimeError(f'Only {len(chosen)} eligible new numeric audit questions; do not silently reuse old audit')
    files = {'audit300.jsonl': chosen,
             'a_train.jsonl': read_rows('data/r38/a_train512.jsonl'),
             'a_val.jsonl': read_rows('data/r38/a_val64.jsonl'),
             'gate.jsonl': read_rows('data/r27_reset/gate.jsonl'),
             'main.jsonl': read_rows('data/r27_reset/checkpoint.jsonl'),
             'dev.jsonl': read_rows('data/r38/omni_dev100.jsonl')}
    for name,rows in files.items():
        write_rows(DATA/name, rows)
    atomic_json(path, {'files': {str(DATA/n):sha(DATA/n) for n in files}, 'history':history,
        'revision':revision, 'audit_answer_rule':r'-?\d+(?:/\d+)?',
        'note':'Reused training/dev/main explicitly exposed. New numeric-only audit300; lexical exclusion is not pretraining decontamination or prompt-quality certification.'})
    print('R39: retained A training; fresh numeric-only audit300 frozen; no inspected evaluation examples enter training.')


if __name__ == '__main__':
    main()
