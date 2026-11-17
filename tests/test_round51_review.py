import json
import math
from pathlib import Path
import runpy

import pytest

REVIEW = runpy.run_path('scripts/281_review_round51.py')
ROUND = Path('experiments/rounds/r51_dense_contest')


def test_retained_metrics_and_exposures():
    m = json.loads((ROUND/'reviewed-metrics.json').read_text())
    assert (m['new_exports'],m['measured_panels'],m['supplied_excerpts']) == (64,91,910)
    assert len(m['training']) == 20
    assert m['training']['b_trellis30k']['steps'] == 32
    assert m['training']['b_dense30k']['direct_labels'] == 12030793
    assert m['training']['b_dense30k']['max_context'] == 19478
    assert m['training']['b_dense30k']['contexts_over']['24576'] == 0
    assert m['calibration']['b_aqlm']['final_worse_than_initial'] == 27
    assert m['confirmation']['b_parent']['hmmt_dev_correct'] == 93
    assert m['confirmation']['b_sparse30k_s32']['hmmt_dev_correct'] == 93
    assert m['confirmation']['b_parent']['dev_wrong_truncated'] == 73


def test_clustered_interval_does_not_inflate_question_count():
    e = json.loads((ROUND/'reviewed-evidence.json').read_text())['candidates']
    result = REVIEW['paired_interval'](e['b_parent']['hmmt_question_means'],e['b_sparse30k_s32']['hmmt_question_means'])
    assert result['unique_questions'] == 63
    assert abs(result['delta']) < 1e-12
    assert result['question_cluster_bootstrap_95'][0] < 0 < result['question_cluster_bootstrap_95'][1]
    assert result['better_questions'] == 9 and result['worse_questions'] == 10
    with pytest.raises(ValueError,match='Question identity'):
        REVIEW['paired_interval']({'x':0},{'y':1})


def test_archive_rejects_traversal_without_extraction(tmp_path):
    import io
    import tarfile
    path = tmp_path/'bad.tar.gz'
    with tarfile.open(path,'w:gz') as tar:
        info=tarfile.TarInfo('../outside.json');info.size=2
        tar.addfile(info,io.BytesIO(b'{}'))
    with pytest.raises(ValueError,match='Unexpected archive member'):
        REVIEW['read_archive'](path)
    assert not (tmp_path.parent/'outside.json').exists()


def test_independent_math_and_two_box_failure_stays_frozen():
    n = math.factorial(9)
    divisors = [d for d in range(1,n+1) if n%d==0 and d%10==1]
    assert divisors == [1,21,81] and sum(divisors) == 103
    a=1;total=1
    for _ in range(2026):
        a=a*pow((a+1)**2,-1,397)%397;total+=a
    assert a==9 and total%397==279
    assert sum(k*math.comb(2*k,k)*pow(2,k,2027) for k in range(2027))%2027 == 289
    samples=json.loads((ROUND/'reviewed-failure-excerpts.json').read_text())
    r=next(r for r in samples['b_dense30k_s384_hmmt_dev_s5101'] if r['example_id']=='MathArena/hmmt_feb_2025:10')
    assert not r['correct']
    assert r['prediction'] == r'\frac{-1 - \sqrt{17}}{2}'
    assert r'\boxed{\frac{-1 + \sqrt{17}}{2}}' in r['text_suffix']
    assert r'\boxed{\frac{-1 - \sqrt{17}}{2}}' in r['text_suffix']
