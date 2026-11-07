import copy
import json
import math
from pathlib import Path
import runpy

import pytest


ROUND = Path('experiments/rounds/r50_stronger_teacher')
REVIEW = runpy.run_path('scripts/279_review_round50.py')


def inputs():
    evidence = json.loads((ROUND/'reviewed-evidence.json').read_text())
    metrics = json.loads((ROUND/'reviewed-metrics.json').read_text())
    # Full raw failures remain on Pandu; use archived census fields here.
    failures = {key: dict(total=row['total_wrong'], truncated=row['truncated'],
        examples=[dict(correct=False)]*row['supplied_excerpts'])
        for key, row in metrics['failure_samples'].items()}
    return evidence, failures, metrics


def test_review_counts_and_training_claims_reproduce():
    evidence, failures, expected = inputs()
    actual = REVIEW['derive'](evidence, failures)
    assert actual == expected
    assert (actual['new_exports'], actual['measured_panels'],
            actual['supplied_failure_excerpts']) == (16, 89, 691)
    long = actual['training']['b_teacher30k']
    assert long['max_prefix'] == 29949
    assert long['direct_label_upper_bound'] == 98304
    assert long['updates_with_prefix_over']['8192'] == 309
    assert actual['panel_totals']['b_parent']['fresh_correct'] == 242
    assert actual['panel_totals']['b_teacher8k_s384']['fresh_correct'] == 54
    assert actual['panel_totals']['c_qtip']['unique_contest_questions'] == 63


def test_review_rejects_count_flip_and_history_mismatch():
    evidence, failures, _ = inputs()
    bad = copy.deepcopy(evidence)
    bad['candidates']['b_parent']['panels']['fresh256']['correct'] += 1
    with pytest.raises(ValueError, match='Panel count/accuracy mismatch'):
        REVIEW['derive'](bad, failures)
    bad = copy.deepcopy(evidence)
    bad['paired_flips']['b_teacher8k_s384_fresh256']['new_only'] += 1
    with pytest.raises(ValueError, match='Paired flip mismatch'):
        REVIEW['derive'](bad, failures)
    bad = copy.deepcopy(evidence)
    bad['candidates']['b_teacher8k_s384']['build']['training']['history'][0]['step'] = 2
    with pytest.raises(ValueError, match='Noncontiguous optimizer history'):
        REVIEW['derive'](bad, failures)


def test_selected_failure_evidence_preserves_labels_and_independent_math():
    excerpts = json.loads((ROUND/'reviewed-failure-excerpts.json').read_text())
    assert sum(map(len, excerpts.values())) == 19
    assert all(not row['correct'] for rows in excerpts.values() for row in rows)
    by_id = {r['example_id']: r for r in excerpts['c_qtip_fresh256']}
    choice = by_id['r50:math:counting_and_probability:582']
    assert choice['prediction'] == 'C' and choice['expected'] == '0.20'
    assert 'Type the letter' in choice['problem']
    assert min([.10, .15, .20, .25, .30],
               key=lambda x: abs(x-math.comb(12, 5)/2**12)) == .20
    residues = [1, 3]
    for _ in range(98):
        residues.append(sum(residues[-2:]) % 8)
    assert residues[99] == 7
    assert residues[:2] == residues[12:14]
    assert residues[:88] == residues[12:]
    assert (10*85-70-76)/8 == 88
