import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from eaimath import frontier51 as f
from eaimath.learning51 import parent_kl_loss,parent_hidden,compare_initialization


def test_parent_kl_matches_full_vocab_value_and_gradient():
    torch.manual_seed(51)
    for dtype in (torch.float32,torch.bfloat16):
        h=torch.randn(19,11,dtype=dtype,requires_grad=True)
        head=torch.randn(79,11,dtype=dtype);pos=torch.arange(3,18)
        ref=torch.randn(len(pos),11,dtype=dtype)
        loss=parent_kl_loss(h,head,ref,pos,chunk=4);loss.backward()
        h2=h.detach().clone().requires_grad_()
        lp=F.log_softmax(F.linear(ref,head).float(),-1)
        lq=F.log_softmax(F.linear(h2[pos],head).float(),-1)
        expected=(lp.exp()*(lp-lq)).sum(-1).mean();expected.backward()
        torch.testing.assert_close(loss,expected,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(h.grad,h2.grad,atol=.003 if dtype==torch.bfloat16 else 1e-6,
            rtol=.03 if dtype==torch.bfloat16 else 1e-5)
        assert not ref.requires_grad and torch.equal(h.grad[:3],torch.zeros_like(h.grad[:3]))


def test_functional_parent_does_not_mutate_parameters_or_gradients():
    class Language(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embed=torch.nn.Embedding(20,7);self.proj=torch.nn.Linear(7,7)
        def forward(self,input_ids,use_cache=False):
            return SimpleNamespace(last_hidden_state=self.proj(self.embed(input_ids)))
    model=Language();model.embed.requires_grad_(False)
    reference={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    ids=torch.tensor([1,2,3,4]);pos=torch.tensor([1,3])
    before=parent_hidden(model,reference,ids,pos)
    with torch.no_grad():model.proj.weight.add_(.2)
    current=copy.deepcopy(model.state_dict())
    again=parent_hidden(model,reference,ids,pos)
    assert torch.equal(before,again) and model.training
    assert all(torch.equal(v,current[n]) for n,v in model.state_dict().items())
    model(ids[None]).last_hidden_state.sum().backward()
    assert model.proj.weight.grad is not None


def test_initial_probe_tolerates_rounding_not_changed_parent():
    before=dict(hidden=torch.ones(5,3),log_probs=torch.zeros(2,4).log_softmax(-1))
    after=dict(hidden=before['hidden']+1e-5,log_probs=before['log_probs'])
    assert compare_initialization(before,after)['hidden_relative_rmse']<.001
    with pytest.raises(RuntimeError,match='differs'):
        compare_initialization(before,dict(after,hidden=before['hidden']*2))


def test_trust_is_matched_to_dense_control():
    for b in 'ab':
        trust=f.TRAJECTORIES[b+'_trust30k']
        assert {k:v for k,v in trust.items() if k not in ('parent_kl','anchor_positions')}==f.TRAJECTORIES[b+'_dense30k']
        assert trust['parent_kl']==1 and trust['anchor_positions']==64


def test_started_schedule_and_aqlm_build_contract_are_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'ROOT',tmp_path)
    assert f.training_steps('b_dense30k')==(32,128,384)
    f.atomic_json(tmp_path/'learning/b_dense30k/contract.json',dict(steps=[128,384]))
    assert f.training_steps('b_dense30k')==(128,384)
    assert 'parent_kl' not in f.BUILDS['b_aqlm'] and f.VERSION==1


def test_futility_only_prunes_severe_regression_not_cold_a():
    runner=f.script('274_run_round51')
    assert runner.early_decision(dict(n=63,correct=35),dict(n=63,correct=21))['stop']
    assert not runner.early_decision(dict(n=63,correct=35),dict(n=63,correct=22))['stop']
    assert not runner.early_decision(dict(n=63,correct=3),dict(n=63,correct=0))['stop']
    assert not runner.early_decision(dict(n=63,correct=0),dict(n=63,correct=0))['stop']
    with pytest.raises(ValueError):runner.early_decision(dict(n=32,correct=20),dict(n=63,correct=0))


def test_scheduler_rechecks_finished_parent_and_pv(monkeypatch):
    runner=f.script('274_run_round51');finished=set()
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=63,correct=20) if n in finished else None)
    assert not runner.job_ready('b_trust30k',[])
    assert runner.job_ready('b_aqlm',['b_parent'])
    finished.add('b_parent')
    assert runner.job_ready('b_trust30k',[])
    assert not runner.job_ready('b_pv8k',['a_pv8k'])
    assert runner.job_ready('b_pv8k',[])


def test_worker_keeps_started_128_384_schedule(tmp_path,monkeypatch):
    runner=f.script('274_run_round51');monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    f.atomic_json(f.ROOT/'learning/b_dense30k/contract.json',dict(steps=[128,384]))
    calls=[];builds={}
    def execute(cmd,**kw):
        calls.append(cmd)
        if '--until-step' in cmd:builds['b_dense30k_s'+cmd[-1]]=dict(status='SIZE_PASS')
    monkeypatch.setattr(runner.subprocess,'run',execute)
    monkeypatch.setattr(f,'build_receipt',lambda n:builds.get(n))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=63,correct=1))
    runner.worker(SimpleNamespace(worker='b_dense30k',confirm=False,gpu_memory_utilization=.9,max_num_seqs=32))
    assert [cmd[-1] for cmd in calls if '--until-step' in cmd]==['128','384']
    assert json.loads((f.EVIDENCE/'decision_b_dense30k_s32.json').read_text())['status']=='LEGACY_NOT_SCHEDULED'


def test_worker_stops_after_measured32_and_reuses_gate(tmp_path,monkeypatch):
    runner=f.script('274_run_round51');monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    calls=[];builds={}
    def execute(cmd,**kw):
        calls.append(cmd)
        if '--until-step' in cmd:builds['b_dense30k_s'+cmd[-1]]=dict(status='SIZE_PASS')
    monkeypatch.setattr(runner.subprocess,'run',execute)
    monkeypatch.setattr(f,'build_receipt',lambda n:builds.get(n))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=63,correct=35 if n=='b_parent' else 10))
    args=SimpleNamespace(worker='b_dense30k',confirm=False,gpu_memory_utilization=.9,max_num_seqs=32)
    runner.worker(args)
    assert any('--until-step' in cmd and cmd[-1]=='32' for cmd in calls)
    assert not any('--until-step' in cmd and cmd[-1]=='128' for cmd in calls)
    assert json.loads((f.EVIDENCE/'decision_b_dense30k_s128.json').read_text())['status']=='EARLY_REJECTED_UNRUN'
    count=len(calls);runner.worker(args);assert len(calls)==count


def test_eval_replays_saved_batch_without_gpu_after_grader_error(tmp_path,monkeypatch):
    import sys
    from transformers import AutoTokenizer
    from eaimath import answers
    evaluator=f.script('273_eval_round51')
    monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints');monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    model=tmp_path/'model';model.mkdir();weights=model/'model.safetensors';weights.write_bytes(b'fake')
    monkeypatch.setattr(f.old.old.old,'resolve_safetensor_files',lambda path:[weights])
    monkeypatch.setattr(evaluator.md,'version',lambda name:'test')
    f.write_rows(f.DATA/'hmmt_dev.jsonl',[dict(example_id='q1',problem='One plus two?',answer='3',source='hmmt')])
    tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**k:'prompt',encode=lambda *a,**k:[1,2])
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**k:tokenizer)
    calls=[]
    class LLM:
        def __init__(self,**kwargs):calls.append(kwargs)
        def generate(self,prompts,params):
            return [SimpleNamespace(outputs=[SimpleNamespace(text='</think>\\boxed{3}',finish_reason='stop',
                stop_reason=None,token_ids=[3,4])])]
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(LLM=LLM,SamplingParams=lambda **kw:kw))
    original=answers.answers_match
    def fail(*args):raise ValueError('temporary grader failure')
    monkeypatch.setattr(answers,'answers_match',fail)
    with pytest.raises(ValueError,match='grader'):
        evaluator.evaluate('source4b','hmmt_dev',5101,model_override=str(model))
    dest=f.result_path('source4b','hmmt_dev',5101)
    assert (dest/'pending-generations.jsonl').exists()
    monkeypatch.setattr(answers,'answers_match',original)
    evaluator.evaluate('source4b','hmmt_dev',5101,model_override=str(model))
    assert len(calls)==1 and not (dest/'pending-generations.jsonl').exists()
    assert json.loads((dest/'summary.json').read_text())['correct']==1
