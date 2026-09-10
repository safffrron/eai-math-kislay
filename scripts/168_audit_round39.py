#!/usr/bin/env python3
"""Read-only full-response audit. Suggestions are NOT corrected accuracy labels."""
import argparse
import json
from collections import Counter
from pathlib import Path
from eaimath.frontier39 import EVIDENCE, OLD, atomic_json, read_rows


def flags(row):
    response = row.get('response', '')
    predicted = row.get('predicted')
    gold = str(row.get('gold', ''))
    found = []
    if '\x08oxed' in response:
        found.append('backspace_box')
    if response.count('\\boxed') + response.count('\\fbox') > 1:
        found.append('multiple_boxes_review_not_automatic_match')
    if str(predicted).strip().lower() in ('yes','no','true','false') and len(gold) > 12:
        found.append('truth_value_vs_expression')
    if predicted is None and row.get('finished'):
        found.append('finished_unparsed')
    return found


def main():
    from eaimath.answers import answers_match, extract_answer
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=OLD)
    args = parser.parse_args()
    report = {'mode': 'diagnostic_only_original_scores_unchanged', 'runs': {}}
    for path in sorted(args.root.glob('*/generations.jsonl')):
        if '_shard' in path.parent.name:
            continue
        counts, examples = Counter(), []
        n = correct = 0
        for row in read_rows(path):
            n += 1
            correct += bool(row['correct'])
            reasons = flags(row)
            counts.update(reasons)
            proposal = None
            if 'backspace_box' in reasons:
                proposed = extract_answer(row['response'].replace('\x08oxed', '\\boxed'))
                proposal = {'prediction': proposed, 'matches_reference': answers_match(proposed, row['gold']),
                            'accepted': False}
                counts['box_normalization_proposed_recovery'] += bool(proposal['matches_reference'] and not row['correct'])
            if reasons:
                examples.append({'example_id': row['example_id'], 'flags': reasons, 'original_correct': row['correct'],
                    'gold': row['gold'], 'predicted': row.get('predicted'), 'proposal': proposal,
                    'response_tail': row['response'][-2400:]})
        report['runs'][path.parent.name] = {'n': n, 'original_correct': correct, 'flags': dict(counts), 'examples': examples}
    if not report['runs']:
        raise SystemExit('No R38 full generation files found; retain them for this audit')
    atomic_json(EVIDENCE / 'verifier-audit.json', report)
    print(json.dumps({k: {x:v[x] for x in ('n','original_correct','flags')} for k,v in report['runs'].items()}, indent=2))
    print('Flags need adjudication; not corrected scores, proof checking, or automatic training labels.')


if __name__ == '__main__':
    main()
