#!/usr/bin/env python3
"""Read-only R40 review: paired question clusters, accounting and excerpt provenance.

Prints JSON; does not change raw scores, runtime files, models or submissions.
Uses NumPy (an existing project dependency) for a reproducible cluster bootstrap.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def cluster_delta(evidence, band, who):
    """Two seeds on the same 300 questions: one average difference per question."""
    delta = Counter()
    for seed in (4010, 4020):
        row = evidence[f'{band}_{who}_audit_s{seed}']
        ref = evidence[row['paired']['reference']]
        assert row['n'] == ref['n'] == 300
        lost, won = row['paired']['lost_ids'], row['paired']['won_ids']
        assert len(set(lost)) == len(lost) and len(set(won)) == len(won)
        assert not set(lost) & set(won)
        assert len(won) - len(lost) == row['correct'] - ref['correct']
        for key in lost:
            delta[key] -= .5
        for key in won:
            delta[key] += .5
    assert len(delta) <= 300
    return delta


def interval(delta):
    counts = Counter(delta.values())
    counts[0.] += 300 - len(delta)
    values = np.array(sorted(counts))
    probabilities = np.array([counts[v] for v in values]) / 300
    draws = np.random.default_rng(4040).multinomial(300, probabilities, size=50000)
    means = (draws @ values) / 300
    return {'mean_difference': sum(delta.values()) / 300,
            'question_bootstrap_95': np.quantile(means, [.025, .975]).tolist(),
            'per_question_delta_counts': dict(sorted(counts.items()))}


def mcnemar(lost, won):
    n = lost + won
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(lost, won) + 1)) / 2**n)


def summarize(evidence):
    runs = {k: v for k, v in evidence.items() if isinstance(v, dict) and 'n' in v and 'accuracy' in v}
    for name, row in runs.items():
        assert row['correct'] + sum(row['wrong_taxonomy'].values()) == row['n'], name
        assert abs(row['accuracy'] - row['correct']/row['n']) < 1e-12, name
        assert round(row['trunc']*row['n']) == row['wrong_taxonomy'].get('budget_exhausted', 0) + row['correct_truncated'], name
    result = {'evaluation_runs': len(runs), 'response_rows': sum(r['n'] for r in runs.values()),
              'generated_tokens': round(sum(r['mean_tokens']*r['n'] for r in runs.values())),
              'training_status': {k: v['status'] for k, v in evidence.items() if k.endswith('_training.json')},
              'method': 'Frozen scores; two paired seeds averaged within each of 300 questions. 50,000 question-cluster percentile bootstrap draws, NumPy RNG4040 independently per comparison. Intervals condition on these two seeds and this dataset; not a general seed-distribution or clean-benchmark certificate. No pooled-independent-600 inference.',
              'audit': {}, 'paired': {}}
    deltas = {}
    for band, names in [('a', ['reference', 'r39_short', 'r39_answer', 'nominee1', 'nominee2']),
                        ('b', ['reference', 'prior', 'nominee1', 'nominee2'])]:
        for who in names:
            key = f'{band}_{who}'
            rows = [runs[f'{key}_audit_s{s}'] for s in (4010, 4020)]
            taxonomy = Counter()
            for r in rows:
                taxonomy.update(r['wrong_taxonomy'])
            result['audit'][key] = {'correct_by_seed': [r['correct'] for r in rows],
                'mean_accuracy': sum(r['accuracy'] for r in rows)/2,
                'mean_truncation': sum(r['trunc'] for r in rows)/2,
                'mean_tokens': sum(r['mean_tokens'] for r in rows)/2,
                'wrong_taxonomy_response_counts': dict(taxonomy),
                'correct_truncated_response_count': sum(r['correct_truncated'] for r in rows)}
            if who == 'reference':
                continue
            delta = cluster_delta(evidence, band, who)
            deltas[key] = delta
            stats = interval(delta)
            stats['per_seed_exact_mcnemar_p'] = [mcnemar(len(r['paired']['lost_ids']), len(r['paired']['won_ids'])) for r in rows]
            transitions = Counter()
            for r in rows:
                transitions.update(r['paired']['transitions'])
            stats['transitions_response_counts'] = dict(transitions)
            result['paired'][key] = stats
    left, right = deltas['a_nominee1'], deltas['a_nominee2']
    result['paired']['a_nominee1_minus_nominee2'] = interval({i: left[i]-right[i] for i in left.keys() | right.keys()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--failures', type=Path)
    parser.add_argument('--provenance', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text())
    metrics = summarize(evidence)
    paths = [args.evidence, *args.provenance] + ([args.failures] if args.failures else [])
    metrics['source_files'] = [{'name': p.name, 'bytes': p.stat().st_size,
        'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    selected = []
    if args.failures:
        failures = json.loads(args.failures.read_text())
        wanted = {'deepmath:'+i for i in ['2255', '62068', '9792', '65208', '12180', '60931',
            '49102', '14895', '26235', '40762', '90497', '19643', '3285']}
        for run, report in sorted(failures.items()):
            if 'audit' not in run or not any(x in run for x in ('nominee1', 'nominee2')):
                continue
            for row in report['examples']:
                if row['example_id'] in wanted:
                    selected.append({'run': run, 'kind': 'stratified_failure', 'row': row})
            for pair in report.get('paired_examples', []):
                if pair['candidate']['example_id'] in wanted:
                    selected.append({'run': run, 'kind': 'paired_'+pair['direction'], **pair})
    print(json.dumps({'metrics': metrics, 'selected_excerpts': {
        'warning': 'Purposefully selected from supplied stratified excerpts; not full trajectories or a prevalence sample. Frozen grades preserved; mathematical review is separate.',
        'examples': selected}}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
