import copy
import json
import runpy
from pathlib import Path

import pytest


def inputs():
    e = json.loads(Path('experiments/rounds/r43_accepted_discrete/reviewed-evidence.json').read_text())
    return e, {k: {'taxonomy': v['wrong_taxonomy']} for k, v in e.items() if isinstance(v, dict) and 'accuracy' in v}


def test_counts_actual_accepted_edits_and_b_precision_changes():
    m = runpy.run_path('scripts/217_review_round43.py'); e, f = inputs()
    r = m['review'](e, f)
    assert (r['executed_generation_runs'], r['response_rows'], r['generated_tokens']) == (65, 19617, 157654930)
    assert r['training']['train_a_codes_mlp_s768.json']['step'] == 288
    assert r['training']['train_a_codes_mlp_s768.json']['stopped']
    assert r['training']['train_b_exchange_kl.json']['net_changed_matrices'] == 24
    assert r['training']['train_b_exchange_ce.json']['precision_exchanges'] == 69
    assert .28 < r['paired']['a_hidden_main_vs_a_parent']['mcnemar_exact_two_sided'] < .29
    assert r['paired']['b_tile_main_vs_b_parent']['dataset_nets'] == {'aime25': 0, 'hmmt_feb25': -1, 'math500': 13}


def test_review_rejects_inconsistent_count_pair_or_training_receipt():
    m = runpy.run_path('scripts/217_review_round43.py'); e, f = inputs()
    bad = copy.deepcopy(e); bad['a_hidden_main']['correct'] += 1
    with pytest.raises(AssertionError): m['review'](bad, f)
    bad = copy.deepcopy(e); bad['b_tile_main']['paired']['b_parent']['net'] += 1
    with pytest.raises(AssertionError): m['review'](bad, f)
    bad = copy.deepcopy(e)
    h = next(r for r in bad['train_b_exchange_kl.json']['history'] if r['commit'])
    h['commit']['after'] = [100.] * 4
    with pytest.raises(AssertionError): m['review'](bad, f)


def test_coin_failure_gold_with_independent_exhaustive_dp():
    best = [0] + [1001] * 1000
    for n in range(1, 1001):
        best[n] = 1 + min(best[n-c] for c in (1, 10, 25) if c <= n)
    assert sum(best[n] == n//25 + (n%25)//10 + n%25%10 for n in range(1, 1001)) == 610
