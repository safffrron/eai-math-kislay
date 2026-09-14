"""Small regression checks for the read-only statistical review, not GPU tests."""
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
REVIEW = runpy.run_path(str(ROOT / 'scripts/193_review_round40.py'))


def test_seed_reversals_cancel_within_question():
    evidence = {}
    for seed, lost, won in [(4010, [], ['q']), (4020, ['q'], [])]:
        ref = f'a_reference_audit_s{seed}'
        evidence[ref] = {'n': 300, 'correct': 100}
        evidence[f'a_nominee1_audit_s{seed}'] = {
            'n': 300, 'correct': 100+len(won)-len(lost),
            'paired': {'reference': ref, 'lost_ids': lost, 'won_ids': won}}
    delta = REVIEW['cluster_delta'](evidence, 'a', 'nominee1')
    result = REVIEW['interval'](delta)
    assert result['per_question_delta_counts'] == {0.: 300}
    assert result['question_bootstrap_95'] == [0., 0.]


def test_exact_mcnemar_edges():
    assert REVIEW['mcnemar'](0, 0) == 1
    assert REVIEW['mcnemar'](2, 2) == 1
    assert REVIEW['mcnemar'](0, 5) == pytest.approx(.0625)


def test_review_matches_archived_results():
    folder = ROOT / 'experiments/rounds/r40_assignment_data_frontier'
    evidence = json.loads((folder/'reviewed-evidence.json').read_text())
    actual = json.loads(json.dumps(REVIEW['summarize'](evidence)))
    saved = json.loads((folder/'reviewed-response-metrics.json').read_text())
    assert all(actual[key] == saved[key] for key in actual)
    assert actual['evaluation_runs'] == 49
    assert actual['response_rows'] == 12640
    assert actual['generated_tokens'] == 214472678
    assert actual['paired']['a_nominee1']['mean_difference'] == pytest.approx(1/6)
    assert actual['paired']['a_nominee1_minus_nominee2']['question_bootstrap_95'][0] < 0
