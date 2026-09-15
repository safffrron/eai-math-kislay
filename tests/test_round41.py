import json
import runpy
import torch
from eaimath.frontier41 import quality_flags,relational_loss,training_order,SPECS,A_ARMS,B_ARMS,summary


def test_relational_loss_preserves_geometry_and_has_gradient():
    teacher=torch.randn(12,8);q,_=torch.linalg.qr(torch.randn(8,8))
    assert relational_loss(teacher@q,teacher)<1e-10
    student=torch.randn(12,8,requires_grad=True);loss=relational_loss(student,teacher);loss.backward()
    assert loss>0 and student.grad.abs().sum()>0


def test_quality_hygiene_is_explicit():
    assert 'answer_marker_in_question' in quality_flags('Find a number. \\boxed{4}','4')
    assert 'missing_visual_risk' in quality_flags('Use the diagram to determine the requested value in this geometry question.','4')


def test_sampler_has_real_distinct_exposure():
    rows=[dict(example_id=str(i),region='hard' if i<256 else 'anchor') for i in range(1024)]
    uniform=training_order(rows,1024);balanced=training_order(rows,1024,True)
    assert len(set(uniform))==1024 and len(set(balanced[::2]))==256
    assert sum(rows[i]['region']=='hard' for i in balanced)==512


def test_round_plan_unique_and_has_all_scientific_stages(tmp_path,monkeypatch):
    from pathlib import Path
    root=Path.cwd();runner=runpy.run_path(str(root/'scripts/197_run_round41.py'))
    monkeypatch.chdir(tmp_path)
    from types import SimpleNamespace
    r=runner['Runner'](SimpleNamespace(gpus='2,3',keep_restores=False))
    assert len(r.tasks)==len(set(r.tasks))
    assert all('train_'+a in r.tasks for a in A_ARMS+B_ARMS)
    assert 'legacy_r40_diverse_s4010' in r.tasks and 'bf16_audit_s4120' in r.tasks
    assert 'nominate' in r.tasks and SPECS['a_ce16']['context']==16384
    assert len(r.tasks)==91 and 'week5_b_main' in r.tasks


def test_taxonomy_does_not_call_correct_truncation_failure():
    rows=[dict(correct=True,finished=False,predicted='1',num_generated_tokens=32000)]
    result=summary(rows)
    assert result['accuracy']==1 and result['trunc']==1 and result['wrong_taxonomy']=={}


def test_small_b_pool_is_explicitly_underpowered(tmp_path,monkeypatch):
    from eaimath.frontier41 import script,write_rows
    module=script('194_prepare_round41')
    monkeypatch.setattr(module,'DATA',tmp_path/'data')
    monkeypatch.setattr(module,'EVIDENCE',tmp_path/'evidence')
    rows=[dict(example_id=str(i),ids=[1,2],prompt_length=1) for i in range(20)]
    write_rows(module.DATA/'b_pool_encoded.jsonl',rows)
    write_rows(module.EVIDENCE/'b_acquire/generations.jsonl',[dict(example_id=r['example_id'],correct=False) for r in rows])
    module.assemble_b()
    assert json.loads((module.EVIDENCE/'acquisition.json').read_text())['status']=='UNDERPOWERED_NOT_TRAINED'


def test_default_submission_decoder_still_rejects_oversize():
    import inspect
    from eaimath.week5_restore import reconstruct
    assert inspect.signature(reconstruct).parameters['allow_oversized_research'].default is False
