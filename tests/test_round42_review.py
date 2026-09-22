import copy
import json
import runpy
from pathlib import Path
import pytest


def inputs():
    e=json.loads(Path('experiments/rounds/r42_constraint_codes/reviewed-evidence.json').read_text())
    f={k:{'taxonomy':v['wrong_taxonomy']} for k,v in e.items() if isinstance(v,dict) and 'accuracy' in v}
    return e,f,'[R42 PROGRESS] 121/121 stages | 102.3h\nROUND 42 COMPLETE'


def test_r42_archived_counts_paired_statistics_and_alias_exclusion():
    ns=runpy.run_path('scripts/208_review_round42.py');e,f,log=inputs()
    r=ns['review'](e,f,log)
    assert (r['reported_runs'],r['executed_generation_runs'],r['response_rows'])==(74,70,19904)
    assert r['generated_tokens']==273998667 and r['reused_rows']==1200
    b=r['main_paired']['b_whole_weight_main']
    assert (b['won'],b['lost'])==(18,10)
    assert b['question_bootstrap95'][0]<0<b['question_bootstrap95'][1]
    assert .18<b['mcnemar_exact_two_sided']<.19
    assert r['training']['a_move']['final_validation']>2


def test_r42_review_rejects_mismatched_summary_or_alias():
    ns=runpy.run_path('scripts/208_review_round42.py');e,f,log=inputs()
    wrong=copy.deepcopy(e);wrong['b_whole_weight_main']['correct']+=1
    with pytest.raises(AssertionError):ns['review'](wrong,f,log)
    wrong=copy.deepcopy(e);wrong['a_selected_main']['mean_tokens']+=1
    with pytest.raises(AssertionError):ns['review'](wrong,f,log)
