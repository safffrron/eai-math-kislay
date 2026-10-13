import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from eaimath import frontier44 as f
from eaimath.week5_restore import decode_entry


def script(name):
    spec=importlib.util.spec_from_file_location(name,Path('scripts')/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_roster_and_shared_first_pass():
    run=script('226_run_round44')
    assert len(f.ARMS)==12 and set(s['band'] for s in f.ARMS.values())=={'a','b','c'}
    stages=run.tasks()
    assert len(stages)==len(set(stages))
    assert 'c_uniform6_contest_s4420' in stages and 'c_winner2_gsm_s4420' in stages
    assert 'train_a_refresh_jsd_p1' not in stages
    assert run.first('a_refresh_jsd')=='a_static_jsd_p1'
    runner=run.Runner(SimpleNamespace(gpus='2,3',keep_restores=False))
    assert 'CUDA_VISIBLE_DEVICES' not in runner.env
    with pytest.raises(ValueError):run.Runner(SimpleNamespace(gpus='2,2'))


def test_distillation_losses_and_gradients():
    torch.manual_seed(1)
    teacher=torch.randn(3,11)
    for mode in ('jsd','refresh_rkl'):
        logits=torch.randn(3,11,requires_grad=True)
        loss=f.divergence(logits,teacher,mode)
        assert loss>=0
        loss.backward();assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
        assert abs(float(f.divergence(teacher,teacher,mode)))<1e-6


def test_merged_residual_matches_deployed_bf16_not_output_lora():
    torch.manual_seed(1)
    m=f.residual_linear(torch.nn.Linear(16,12,bias=False).bfloat16(),2)
    assert torch.equal(m.base,m.effective())
    with torch.no_grad():m.left.normal_(std=.01)
    entry=dict(kind='centroid_residual',base=dict(kind='raw',data=m.base),**m.factors())
    assert torch.equal(decode_entry(entry),m.effective())
    m(torch.randn(3,16).bfloat16()).float().square().mean().backward()
    assert m.left.grad.abs().sum()>0 and m.right.grad.abs().sum()>0
    assert m.base.grad is None


def test_prefix_and_wrong_rollout_not_gold():
    r=dict(ids=list(range(100)),prompt_length=10)
    ids,pos=f.prefix_view(r,1,context=64,positions=20)
    assert len(ids)==64 and pos.min()==9 and pos.max()==62
    expected=[dict(example_id='x',problem='q',answer='1')]
    generated=[dict(example_id='x',prompt_token_ids=[1,2],generated_token_ids=[3,4],correct=False,finished=True)]
    rows=f.assemble_rollouts(expected,generated)
    assert not rows[0]['rollout_correct'] and 'ce_ok' not in rows[0]
    with pytest.raises(ValueError):f.assemble_rollouts(expected,[])


def test_training_dataset_and_continuation_pairing():
    trainer=script('225_train_round44')
    assert trainer.input_file('a_offline_jsd',2).name=='offline.jsonl'
    assert trainer.input_file('b_static_jsd',2).name=='rollout_b.jsonl'
    assert trainer.input_file('c_refresh_jsd',2).name=='rollout_c_static_jsd_p1.jsonl'
    assert trainer.input_file('a_refresh_rkl',2).name=='rollout_a_refresh_rkl_p1.jsonl'


def test_native_smoke():
    smoke=script('229_smoke_round44')
    with smoke.script('145_smoke_round35').cpu_qwen35_kernels():smoke.smoke()


@pytest.mark.parametrize('collapse',[False,True])
def test_entire_runner_stage_graph_without_gpu(tmp_path,monkeypatch,collapse):
    run=script('226_run_round44')
    monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints/r44')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    runner=run.Runner(SimpleNamespace(gpus='2,3',keep_restores=True))
    runner.path=tmp_path/'progress.json';runner.state={'done':{},'started':0}
    def execute(key,cmd,gpu=None):
        if key in runner.state['done']:return
        if key.startswith('train_'):
            f.atomic_json(f.EVIDENCE/(key+'.json'),{'status':'COLLAPSE_STOP' if collapse else 'TRAINED'})
        if key=='c6' or key.startswith('package_'):
            f.atomic_json(f.EVIDENCE/(('package_c_uniform6' if key=='c6' else key)+'.json'),{'status':'SIZE_PASS'})
        if key=='collect':(f.EVIDENCE/'final-evidence.txt').write_text('test complete')
        runner.mark(key)
    def evaluate(key,name,dataset,seed=4410,ids=False):
        f.atomic_json(f.EVIDENCE/key/'summary.json',{'accuracy':.8,'trunc':.1})
        runner.mark(key)
    monkeypatch.setattr(runner,'run',execute)
    monkeypatch.setattr(runner,'parallel',lambda jobs:[execute(key,cmd) for key,cmd in jobs])
    monkeypatch.setattr(runner,'restore',lambda name:runner.mark('restore_'+name))
    monkeypatch.setattr(runner,'evaluate',evaluate)
    runner.execute()
    assert set(runner.state['done'])==set(run.tasks())
    selected=json.loads((f.EVIDENCE/'nomination.json').read_text())['selected']
    assert all(v is None for v in selected.values()) if collapse else all(selected.values())
    # Completed restart does not recreate models or rerun any experiment.
    monkeypatch.setattr(runner,'run',lambda *a,**kw:pytest.fail('restarted completed work'))
    runner.execute()
