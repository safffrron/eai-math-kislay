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
        if key in runner.state['done']:return
        if name!='bf16':runner.restore(name)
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
    if not collapse:
        completed=list(runner.state['done'].items())
        # Reproduce Pandu's late-p2 interruption, then a late-confirmation
        # interruption. No completed/evicted earlier model may be recreated.
        for interrupted,expected in [('dev_b_refresh_rkl_p2','b_refresh_rkl_p2'),
                                     ('c_winner2_gsm_s4410',selected['c_winner2'])]:
            index=next(i for i,(key,_) in enumerate(completed) if key==interrupted)
            runner.state['done']=dict(completed[:index]);restored=[]
            def restore(name):
                restored.append(name);runner.mark('restore_'+name)
            monkeypatch.setattr(runner,'restore',restore)
            runner.execute()
            assert restored[0]==expected
            assert set(runner.state['done'])==set(run.tasks())
    # Completed restart does not recreate models or rerun any experiment.
    monkeypatch.setattr(runner,'run',lambda *a,**kw:pytest.fail('restarted completed work'))
    runner.execute()


@pytest.mark.parametrize('cached_shards',[0,1,2])
def test_evaluation_preserves_two_logical_shards_on_one_gpu(tmp_path,monkeypatch,cached_shards):
    run=script('226_run_round44')
    monkeypatch.setattr(f,'ROOT',tmp_path/'weights')
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    package=tmp_path/'parent/model.safetensors';package.parent.mkdir();package.write_bytes(b'parent')
    monkeypatch.setattr(f,'PARENTS',{'a':package})
    rows=[dict(example_id=str(i),problem='problem'+str(i),answer='1') for i in range(4)]
    f.write_rows(f.DATA/'dev.jsonl',rows)
    runner=run.Runner(SimpleNamespace(gpus='3',keep_restores=False,gpu_memory_utilization=.7,max_num_seqs=8))
    runner.path=tmp_path/'progress.json';runner.state={'done':{'restore_a':'done'},'started':0}
    base=f.EVIDENCE/'shards/dev_a'
    def output(i):
        return [dict(example_id=r['example_id'],problem=r['problem'],expected='1',prediction='1',
                     text='answer',correct=True,finished=True,tokens=3) for r in rows[i::2]]
    for i in range(cached_shards):f.write_rows(base/f'n2/shard{i}/generations.jsonl',output(i))
    if cached_shards==0:
        # New fixed plan with no completed shards yet; both must run serially.
        f.atomic_json(base/'plan.json',dict(shards=2,contract=dict(model='a',dataset='dev.jsonl',
            source_sha256=f.sha(f.DATA/'dev.jsonl'),seed=4410,token_ids=False)))
    launches=[];restores=[]
    monkeypatch.setattr(runner,'restore',lambda name:restores.append(name))
    def launch(key,cmd,gpu):
        i=int(cmd[cmd.index('--shard')+1]);n=int(cmd[cmd.index('--shards')+1])
        assert n==2
        assert cmd[cmd.index('--gpu-memory-utilization')+1]==.7
        assert cmd[cmd.index('--max-num-seqs')+1]==8
        launches.append((i,gpu))
        f.write_rows(Path(cmd[cmd.index('--output')+1])/'generations.jsonl',output(i))
        return object()
    monkeypatch.setattr(runner,'launch',launch)
    monkeypatch.setattr(runner,'wait',lambda jobs,mark:None)
    runner.evaluate('dev_a','a','dev.jsonl')
    assert launches==[(i,'3') for i in range(cached_shards,2)]
    assert restores==(['a'] if cached_shards<2 else [])
    assert json.loads((base/'plan.json').read_text())['shards']==2
    assert json.loads((f.EVIDENCE/'dev_a/summary.json').read_text())['n']==4
    runner.evaluate('dev_a','a','dev.jsonl')
    assert len(launches)==2-cached_shards
