import json
from types import SimpleNamespace

import pytest
import torch

from eaimath import frontier51 as f
from eaimath.learning51 import (audit_trellis_initialization,check_trellis_roundoff,
    compare_initialization,trellis_linear)


def trellis_entry():
    # Real non-power-of-two +/-1 Hadamard factor, unlike a power-of-two-only
    # smoke. Paley order20 is representative of Qwen's width2560 factor.
    h=torch.ones(20,20,dtype=torch.int8)
    for i in range(19):
        for j in range(19):h[i+1,j+1]=-1 if i==j or pow((i-j)%19,9,19)!=1 else 1
    assert torch.equal(h.float()@h.float().T,20*torch.eye(20))
    return dict(kind='r48_qtip',shape=[320,160],bits=3,window=16,
        packed=torch.randint(-32768,32767,(200,48),dtype=torch.int16),scale=torch.tensor(.02),
        su=torch.ones(160,dtype=torch.int8),sv=torch.ones(320,dtype=torch.int8),had_left=h,had_right=h)


def test_real_factor_audit_checks_cpu_parent_and_detects_changed_codes():
    e=trellis_entry();layer=torch.nn.Linear(160,320,bias=False).bfloat16()
    with torch.no_grad():layer.weight.copy_(f.decode_entry(e))
    module=trellis_linear(layer,e)
    report=audit_trellis_initialization(module,layer.weight)
    assert report['verified_roundoff'] and report['cpu_matches_parent_exactly']
    assert report['bf16_changed_values']==0
    with torch.no_grad():module.table.add_(.1)
    assert not audit_trellis_initialization(module,layer.weight)['verified_roundoff']


def test_bf16_boundary_roundoff_requires_exact_cpu_parent_and_tight_float_error():
    cpu=torch.ones(100,100);cpu[0,0]=1.00390625
    other=cpu.clone();other[0,0]+=torch.finfo(torch.float32).eps
    report=check_trellis_roundoff(cpu.bfloat16(),cpu,other,True)
    assert report['verified_roundoff'] and report['bf16_changed_values']==1
    assert not check_trellis_roundoff(cpu.bfloat16()+.25,cpu,other,True)['verified_roundoff']
    assert not check_trellis_roundoff(cpu.bfloat16(),cpu,other+.01,True)['verified_roundoff']
    assert not check_trellis_roundoff(cpu.bfloat16(),cpu,other,False)['verified_roundoff']
    other[0,0]=float('nan')
    assert not check_trellis_roundoff(cpu.bfloat16(),cpu,other,True)['verified_roundoff']


def test_probe_exception_needs_all200_verified_weights_and_small_kl():
    before=dict(hidden=torch.ones(5,3),log_probs=torch.zeros(2,2).log_softmax(-1))
    after=dict(hidden=before['hidden']*1.02412367,
        log_probs=torch.tensor([[.021,-.021]]).expand(2,-1).log_softmax(-1))
    with pytest.raises(RuntimeError):compare_initialization(before,after)
    audit={str(i):dict(verified_roundoff=True,bf16_relative_rmse=.00001) for i in range(200)}
    assert compare_initialization(before,after,audit)['acceptance']=='VERIFIED_TRELLIS_ROUNDOFF'
    with pytest.raises(RuntimeError):compare_initialization(before,after,dict(list(audit.items())[:199]))
    with pytest.raises(RuntimeError):compare_initialization(before,dict(after,hidden=before['hidden']*1.06),audit)
    with pytest.raises(RuntimeError):compare_initialization(before,dict(after,log_probs=torch.tensor([[.2,-.2]]).log_softmax(-1)),audit)
    audit['0']['verified_roundoff']=False
    with pytest.raises(RuntimeError):compare_initialization(before,after,audit)


@pytest.fixture
def runner(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints')
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    return f.script('274_run_round51')


def test_resume_queue_skips_completed_without_subprocesses(runner,monkeypatch):
    monkeypatch.setattr(runner,'job_complete',lambda n:n in ('a_parent','b_parent','b_dense30k'))
    jobs=[(n,['worker',n]) for n in ('a_parent','b_parent','b_dense30k','b_trellis30k','a_joint30k')]
    pending,reused=runner.pending_jobs(jobs)
    assert [n for n,_ in pending]==['b_trellis30k','a_joint30k']
    assert reused==['a_parent','b_parent','b_dense30k']
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**kw:pytest.fail('No completed worker should launch'))
    runner.worker(SimpleNamespace(worker='b_dense30k',confirm=False))


def test_complete_trajectory_uses_all_exports_and_early_decision(runner,monkeypatch):
    builds={f'b_dense30k_s{s}':dict(status='SIZE_PASS') for s in (32,128,384)}
    monkeypatch.setattr(f,'build_receipt',lambda n:builds.get(n))
    monkeypatch.setattr(runner,'eval_complete',lambda *a,**kw:True)
    monkeypatch.setattr(f,'summary',lambda *a,**kw:dict(n=63,correct=30))
    assert not runner.job_complete('b_dense30k')  # measured32 still needs its decision
    gate=runner.early_decision(dict(n=63,correct=30),dict(n=63,correct=30))
    f.atomic_json(f.EVIDENCE/'early_b_dense30k.json',gate)
    assert runner.job_complete('b_dense30k')
    del builds['b_dense30k_s384']
    assert not runner.job_complete('b_dense30k')
    f.atomic_json(f.EVIDENCE/'early_b_dense30k.json',dict(gate,stop=True))
    with pytest.raises(ValueError,match='no longer matches'):runner.job_complete('b_dense30k')


def test_partial_trajectory_skips_old_training_and_evaluation(runner,monkeypatch):
    f.atomic_json(f.ROOT/'learning/b_dense30k/contract.json',dict(steps=[128,384]))
    builds={'b_dense30k_s128':dict(status='SIZE_PASS')};evaluated={'b_dense30k_s128'};calls=[]
    monkeypatch.setattr(f,'build_receipt',lambda n:builds.get(n))
    monkeypatch.setattr(runner,'eval_complete',lambda n,*a,**kw:n in evaluated)
    def execute(cmd,**kw):
        calls.append(cmd)
        if '--until-step' in cmd:builds['b_dense30k_s'+cmd[-1]]=dict(status='SIZE_PASS')
    monkeypatch.setattr(runner.subprocess,'run',execute)
    runner.worker(SimpleNamespace(worker='b_dense30k',confirm=False,gpu_memory_utilization=.9,max_num_seqs=32))
    assert len(calls)==2 and calls[0][-1]=='384'
    assert calls[1][2]=='b_dense30k_s384'


def test_early_rejected_trajectory_does_not_need_unrun_packages(runner,monkeypatch):
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS') if n.endswith('_s32') else None)
    monkeypatch.setattr(runner,'eval_complete',lambda *a,**kw:True)
    monkeypatch.setattr(f,'summary',lambda n,*a,**kw:dict(n=63,correct=35 if n=='b_parent' else 10))
    gate=runner.early_decision(f.summary('b_parent'),f.summary('b_dense30k_s32'))
    f.atomic_json(f.EVIDENCE/'early_b_dense30k.json',gate)
    runner.record_early_stop('b_dense30k',(32,128,384),gate)
    assert runner.job_complete('b_dense30k')


def test_cached_data_hashes_recheck_changed_metadata(runner,monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    f.write_rows(f.DATA/'train.jsonl',[dict(ids=[1,2,3])])
    path=f.DATA/'train.jsonl';saved=dict(files={str(path):f.sha(path)})
    original=f.sha;calls=[]
    def hashed(p):calls.append(p);return original(p)
    monkeypatch.setattr(f,'sha',hashed)
    runner.verify_data(saved);runner.verify_data(saved)
    assert len(calls)==1
    f.write_rows(path,[dict(ids=[1,2,4])])
    with pytest.raises(ValueError,match='Data changed'):runner.verify_data(saved)
    assert len(calls)==2


def test_complete_eval_reads_receipts_not_raw_generations_or_weights(runner,monkeypatch,tmp_path):
    evaluator=f.script('273_eval_round51');model=tmp_path/'model';model.mkdir()
    (model/'model.safetensors').write_bytes(b'weights')
    monkeypatch.setattr(evaluator.md,'version',lambda n:'test')
    monkeypatch.setattr(f,'package',lambda n:model)
    f.write_rows(f.DATA/'hmmt_dev.jsonl',[dict(example_id='q1')])
    dest=f.result_path('b_parent','hmmt_dev',5101)
    contract=evaluator.evaluation_contract('b_parent','hmmt_dev',5101)
    f.atomic_json(dest/'contract.json',contract)
    f.write_rows(dest/'generations.jsonl',[dict(example_id='q1')])
    f.atomic_json(dest/'summary.json',dict(status='COMPLETE_LOCAL_NOT_TA_CERTIFIED',n=1,expected_n=1,contract=contract))
    monkeypatch.setattr(f,'read_rows',lambda *a:pytest.fail('Fast completion must not scan raw JSONL'))
    original=f.sha
    monkeypatch.setattr(f,'sha',lambda p:original(p) if p.name=='hmmt_dev.jsonl' else pytest.fail('No weight hashing'))
    assert evaluator.completed('b_parent','hmmt_dev',5101)
    evaluator.evaluate('b_parent','hmmt_dev',5101)
    f.write_rows(dest/'pending-generations.jsonl',[dict(example_id='q1')])
    assert not evaluator.completed('b_parent','hmmt_dev',5101)
    (dest/'pending-generations.jsonl').unlink()
    (model/'model.safetensors').write_bytes(b'changed weights')
    with pytest.raises(ValueError,match='contract changed'):evaluator.completed('b_parent','hmmt_dev',5101)
