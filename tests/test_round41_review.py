import json
from pathlib import Path


def evidence():
    return json.loads((Path(__file__).parents[1]/'experiments/rounds/r41_solution_transfer/reviewed-terminal-evidence.json').read_text())


def test_round41_accounting():
    d=evidence()
    assert d['completed_stages']==91 and d['evaluation_runs']==53
    assert d['response_rows']==15708 and len(d['training'])==6
    assert sum(p['status']=='SIZE_PASS' for p in d['packages'].values())==11
    for r in d['runs'].values():
        if 'paired' in r:
            p=r['paired'];ref=d['runs'][p['reference']]
            assert p['won']-p['lost']==p['net']==r['correct_inferred']-ref['correct_inferred']


def test_no_false_frontier_or_size_promotion():
    d=evidence()
    assert d['packages']['x_gdn']['margin_bytes']==-68857816
    assert d['packages']['r34']['margin_bytes']==-42638860
    for key in ('a_nominee1','a_nominee2','b_nominee1','b_nominee2'):
        interval=d['clusters_reported'][key+'_audit_s4110']['question_bootstrap_95']
        assert interval[0]<0<interval[1]
    assert d['acquisition']['counts']['train']['hard']==506
    assert d['nominees_inferred']['a_nominee2']=='a_ce16'


def test_training_summary_matches_history():
    for r in evidence()['training'].values():
        val=[x['validation'] for x in r['history'] if 'validation' in x]
        assert r['initial_validation']==val[0] and r['final_validation']==val[-1]
        assert r['relative_validation_reduction']>0.22
