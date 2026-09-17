import json
import math
import random
import runpy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from eaimath.frontier42 import (constraint_set,constraint_problem,crop_gptq,mixed_rows,budget_select,
                               make_persistent_linear,A_ARMS,B_ARMS,SNAPSHOTS)
from eaimath.frontier38 import make_qlinear,make_centroid_linear
from eaimath.week5_restore import decode_entry
from eaimath.pack import pack_bits


def test_replacement_audit_reserved_before_training_without_reusing_history():
    from eaimath.frontier42 import script
    prep=script('201_prepare_round42');ordering=script('161_prepare_round38')
    class Exclusion:
        def __init__(self):self.seen={'old question'}
        def contains(self,q):return q in self.seen
        def add(self,q):self.seen.add(q)
    ex=Exclusion()
    rows=[dict(example_id=f'deepmath:{i}',problem='old question' if i==0 else f'question {i}',
        answer='2/3',solutions=['must not enter audit'],source='DeepMath-103K',
        metadata=dict(topic='algebra',difficulty=7.)) for i in range(310)]
    rows += [{**rows[1],'example_id':'duplicate'},
             {**rows[2],'example_id':'non-numeric','problem':'non numeric','answer':'sqrt(2)'},
             {**rows[3],'example_id':'too-easy','problem':'too easy','metadata':dict(topic='algebra',difficulty=5.5)}]
    audit,report=prep.reserve_audit(rows,ex,ordering)
    assert len(audit)==len({r['problem'] for r in audit})==256
    assert not {'old question','non numeric','too easy'} & {r['problem'] for r in audit}
    assert all('solutions' not in r and ex.contains(r['problem']) for r in audit)
    remaining=[r for r in rows if not ex.contains(r['problem'])]
    assert not {r['example_id'] for r in audit} & {r['example_id'] for r in remaining}
    assert report['source']=='DeepMath-103K' and report['selected']==256


def test_audit_shortage_reports_pool_instead_of_reusing_old_questions():
    import pytest
    from eaimath.frontier42 import script
    prep=script('201_prepare_round42');ordering=script('161_prepare_round38')
    with pytest.raises(RuntimeError,match='numeric pool=0'):
        prep.reserve_audit([],ordering.Exclusion(),ordering)


def test_distinct_symbolic_families_and_exact_certificates():
    train=constraint_set(2048,4203);held=constraint_set(128,4204,heldout=True)
    assert len({r['example_id'] for r in train})==2048
    assert not {r['family'] for r in train}&{r['family'] for r in held}
    assert all(Fraction(r['certificate']['valid'])!=Fraction(r['certificate']['invalid']) for r in train+held)
    assert all(r['good']!=r['bad'] and r['answer']==r['certificate']['answer'] for r in train+held)


def gptq(bits=4,outs=11):
    ins=16;group=4;rng=np.random.default_rng(42+bits)
    code=rng.integers(0,2**bits,(ins,outs),dtype=np.uint8)
    zeros=rng.integers(0,2**bits,(ins//group,outs),dtype=np.uint8)
    return dict(kind='gptq_codes',bits=bits,group=group,code_shape=(ins,outs),
        packed=torch.from_numpy(pack_bits(code.reshape(-1),bits).copy()),
        scale=torch.rand(ins//group,outs).bfloat16(),zero_packed=torch.from_numpy(pack_bits(zeros.reshape(-1),bits).copy()),
        zero_shape=zeros.shape,g_idx=torch.arange(ins).div(group,rounding_mode='floor').flip(0))


def test_gptq_row_slices_and_mixtures_exact():
    hi,lo=gptq(),gptq(3);a,b=decode_entry(hi),decode_entry(lo)
    for start,end in ((0,1),(1,8),(8,11)):
        assert torch.equal(decode_entry(crop_gptq(hi,start,end)),a[start:end])
    mixed=mixed_rows(hi,lo,{0,2},tile=4);expected=a.clone();expected[:4]=b[:4];expected[8:]=b[8:]
    assert torch.equal(decode_entry(mixed),expected)
    assert mixed_rows(hi,lo,set()) is hi
    hi['zero_value']=8
    assert torch.equal(decode_entry(crop_gptq(hi,1,9)),decode_entry(hi)[1:9])


def test_budget_ranking_and_no_silent_overbudget():
    rows=[dict(name='gate',tile=0,down=False,weight=1.,activation=4.,saving=10),
          dict(name='gate',tile=1,down=False,weight=2.,activation=1.,saving=10),
          dict(name='down',tile=0,down=True,weight=.01,activation=.01,saving=30)]
    assert budget_select(rows,10,'b_tile_weight')[0]['tile']==0
    assert budget_select(rows,10,'b_tile_activation')[0]['tile']==1
    import pytest
    with pytest.raises(ValueError):budget_select(rows,51,'b_tile_weight')


def test_persistent_assignment_commit_and_revisit():
    torch.manual_seed(42);base=torch.nn.Linear(16,8,bias=False).bfloat16()
    frozen=make_centroid_linear(base,make_qlinear(base,3,16).entry())
    q=make_persistent_linear(frozen)
    with torch.no_grad():q.master.add_(.4)
    x=torch.randn(4,16).bfloat16();expected=q(x)
    offsets,report=q.commit();assert report['changed']>0
    assert torch.equal(frozen(x),expected)
    assert torch.equal(make_persistent_linear(frozen,offsets)(x),expected)
    assert torch.equal(torch.nn.functional.linear(x,decode_entry(frozen.entry())),expected)


def test_plan_contains_both_waves_and_all_matched_evaluations(tmp_path,monkeypatch):
    root=Path.cwd();ns=runpy.run_path(str(root/'scripts/205_run_round42.py'));monkeypatch.chdir(tmp_path)
    runner=ns['Runner'](SimpleNamespace(gpus='2,3',keep_restores=False))
    assert len(runner.tasks)==len(set(runner.tasks))
    for arm in A_ARMS:
        for s in SNAPSHOTS:
            assert f'train_{arm}_s{s}' in runner.tasks and f'dev_{arm}_s{s}' in runner.tasks
        assert 'rollout_'+arm in runner.tasks and arm+'_audit_s4230' in runner.tasks
    for arm in B_ARMS:assert arm+'_audit_s4220' in runner.tasks
    assert 'bf16_main' in runner.tasks and 'a_parent_formal' in runner.tasks
    assert len(runner.tasks)==121 and 'a_selected_main' in runner.tasks


def test_collector_small_matching_population(tmp_path,monkeypatch):
    from eaimath.frontier42 import script,write_rows
    module=script('206_collect_round42');monkeypatch.setattr(module,'EVIDENCE',tmp_path)
    for name,correct in [('a_parent_main',False),('a_fixed_main',True),('a_selected_main',True)]:
        write_rows(tmp_path/name/'generations.jsonl',[dict(example_id='x',problem='test',gold='1',predicted='1',
            response='answer',correct=correct,finished=True,num_generated_tokens=1)])
    (tmp_path/'a_selected_main'/'summary.json').write_text(json.dumps(dict(reused_from='a_fixed_main',model='a_fixed_s6144')))
    module.main();e=json.loads((tmp_path/'evidence.json').read_text())
    assert e['a_fixed_main']['paired']['won_ids']==['x']
    assert e['total_responses']==2 and e['reported_rows_including_reused']==3
    assert e['generated_tokens']==2 and e['a_selected_main']['reused_from']=='a_fixed_main'


def test_entire_runner_plan_is_executable_with_fake_workers(tmp_path,monkeypatch):
    root=Path.cwd();ns=runpy.run_path(str(root/'scripts/205_run_round42.py'));monkeypatch.chdir(tmp_path)
    runner=ns['Runner'](SimpleNamespace(gpus='2,3',keep_restores=True))
    evidence=ns['EVIDENCE'];evidence.mkdir(parents=True)
    def package(name):
        (evidence/f'package_{name}.json').write_text(json.dumps(dict(status='SIZE_PASS')))
    def run(key,argv,gpu=None):
        if key in runner.state['done']:return
        if key.startswith('package_'):package(key[len('package_'):])
        if key=='budget_build':
            for n in B_ARMS:package(n)
        if key=='collect':(evidence/'final-evidence.txt').write_text('simulated')
        runner.mark(key)
    def evaluate(key,name,dataset,seed=4210,ids=False):
        p=evidence/key;p.mkdir(parents=True,exist_ok=True)
        (p/'summary.json').write_text(json.dumps(dict(accuracy=.5,model=name,seed=seed,dataset=dataset)))
        runner.mark(key)
    monkeypatch.setattr(runner,'run',run)
    monkeypatch.setattr(runner,'parallel',lambda jobs:[run(k,cmd) for k,cmd in jobs])
    monkeypatch.setattr(runner,'evaluate',evaluate)
    runner.execute()
    assert set(runner.state['done'])==set(runner.tasks)
    for a in A_ARMS:
        assert json.loads((evidence/f'{a}_main/summary.json').read_text())['model']==a+'_s6144'
    # Midpoint wins lexical ties; selected model still gets independent reporting.
    assert json.loads((evidence/'a_selected_main/summary.json').read_text())['model'].endswith('s3072')


def test_wrong_student_completion_is_not_used_as_gold_ce():
    root=Path.cwd();ns=runpy.run_path(str(root/'scripts/202_train_round42.py'))
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embed=torch.nn.Embedding(128,16);self.head=torch.nn.Linear(16,128)
        def forward(self,input_ids,use_cache,logits_to_keep):
            return SimpleNamespace(logits=self.head(self.embed(input_ids))[:,logits_to_keep])
    student,teacher=Toy(),Toy();teacher.requires_grad_(False)
    row=dict(ids=list(range(8,80)),prompt_length=16,ce_ok=False)
    loss,stats=ns['loss_for'](student,teacher,row,'cpu')
    assert stats['ce']==0 and stats['ce_enabled'] is False
    loss.backward();assert student.head.weight.grad.abs().sum()>0
