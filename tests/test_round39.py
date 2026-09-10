import argparse
import json
from pathlib import Path
import pytest
import torch
from eaimath.frontier39 import script,supervision,selected_positions,trainable_linear,unpack
from eaimath.frontier38 import make_qlinear


@pytest.mark.parametrize('levels',[3,8])
def test_merged_residual_export_and_gradients(levels):
    torch.manual_seed(39)
    linear=torch.nn.Linear(32,16,bias=False).bfloat16()
    entry=make_qlinear(linear,levels,group=16).entry()
    layer=trainable_linear(linear,entry,4)
    with torch.no_grad():
        layer.left.normal_(std=.01)
    x=torch.randn(4,32).bfloat16()
    assert torch.equal(layer(x),torch.nn.functional.linear(x,unpack(layer.entry())))
    layer(x).float().square().mean().backward()
    for p in (layer.left,layer.right,layer.base.centers):
        assert p.grad is not None and p.grad.abs().sum()>0


def test_complete_trajectory_labels_not_failed_prefix_or_truncated():
    row=supervision([1,2,3],list(range(4,404)),set(range(500)),256,500)
    assert len(row['targets'])==256 and row['targets'][-1]==403
    assert row['ids']==list(range(1,404))
    assert all(row['ids'][p+1]==t for p,t in zip(row['positions'],row['targets']))
    assert row['positions'][0]>=2
    assert supervision([1]*100,[2]*450,{2},256,500) is None
    assert supervision([1],[2]*50,{2}) is None


def test_selected_positions_cover_complete_causal_tail():
    p=selected_positions(1000,100,256)
    assert len(p)==256 and p.min()==99 and p.max()==998
    assert len(selected_positions(10,11))==0


def test_a_encode_normalized_ids_and_explicit_thought_termination():
    seen=[]
    class Tokenizer:
        def apply_chat_template(self,*args,**kwargs):
            return {'input_ids':[[1,2,3]]}
        def encode(self,text,**kwargs):
            seen.append(text)
            return [4,5,6]
    row={'example_id':'one','problem':'1+1','answer':'2','solutions':[r'\boxed{2}']}
    result=script('170_train_round39_a').encode(Tokenizer(),[row])
    assert result[0]['ids']==[1,2,3,4,5,6,248046]
    assert '</think>' in seen[0] and result[0]['prompt_length']==3


def test_audit_never_overwrites_correctness():
    worker=script('168_audit_round39')
    row={'response':'\x08oxed{2}','correct':False,'predicted':None,'gold':'2','finished':True}
    assert 'backspace_box' in worker.flags(row)
    assert row['correct'] is False


def test_runner_unique_plan_and_arbitrary_gpu_count(tmp_path,monkeypatch):
    module=script('173_run_round39')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    runner=module.Runner(argparse.Namespace(gpus='1,2,3',keep_restores=False))
    assert len(runner.tasks)==len(set(runner.tasks))
    assert runner.env.get('CUDA_VISIBLE_DEVICES') is None
    assert 'a_nominee_audit_s3920' in runner.tasks
    with pytest.raises(ValueError):
        module.Runner(argparse.Namespace(gpus='2,2'))


def test_failure_taxonomy_correct_truncated_not_double_counted():
    rows=[{'correct':True,'finished':False,'predicted':'1','num_generated_tokens':32},
          {'correct':False,'finished':False,'predicted':None,'num_generated_tokens':32},
          {'correct':False,'finished':True,'predicted':'2','num_generated_tokens':4}]
    result=script('174_collect_round39').summarize(rows)
    assert result['correct_truncated']==1 and result['wrong_taxonomy']=={'budget_exhausted':1,'finished_wrong':1}


def test_repair_assembly_matched_disjoint_anchors_not_capped_by_pairs(tmp_path,monkeypatch):
    worker=script('171_repairs_round39')
    monkeypatch.setattr(worker,'DATA',tmp_path/'data')
    monkeypatch.setattr(worker,'OLD',tmp_path/'old')
    monkeypatch.setattr(worker,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setattr(worker,'XGDN',tmp_path/'base')
    (tmp_path/'base.keep_ids.json').write_text(json.dumps(list(range(1000))))
    for i in range(40):
        worker.atomic_json(worker.EVIDENCE/'repairs'/f'{i}.json',{'example_id':f'p{i}','attempts':[
            {'cut':cut,'correct':True,'finished':True,'prefix_ids':[1]*(cut+10),
             'continuation_ids':list(range(20,600))} for cut in (0,2048)]})
    worker.write_rows(worker.OLD/'student_rollouts/generations.jsonl',[
        {'example_id':f'anchor{i}','correct':True,'finished':True,'prompt_token_ids':[1,2],
         'generated_token_ids':list(range(20,600))} for i in range(400)])
    worker.assemble()
    report=json.loads((worker.EVIDENCE/'repair-yield.json').read_text())
    assert report['anchor_train']==336 and report['matched_pairs']==40
    assert report['repair_contrast_enabled'] and not report['adequately_populated_repair_test']
    full=worker.read_rows(worker.DATA/'b_full_train.jsonl')
    repair=worker.read_rows(worker.DATA/'b_repair_train.jsonl')
    assert [r['example_id'] for r in full]==[r['example_id'] for r in repair]
    assert [len(r['targets']) for r in full]==[len(r['targets']) for r in repair]
    val=worker.read_rows(worker.DATA/'b_full_val.jsonl')
    assert not {r['example_id'] for r in full}&{r['example_id'] for r in val}
