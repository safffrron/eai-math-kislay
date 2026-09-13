import argparse
import json
import torch
import pytest
from eaimath.frontier40 import *
from eaimath.frontier38 import make_qlinear,make_centroid_linear,unpack_entry


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_chunked_assignment_matches_original_including_ties(dtype):
    from eaimath.frontier38 import nearest
    torch.manual_seed(4000)
    x=torch.randn(73,64).to(dtype);c=torch.randn(73,8).to(dtype)
    c[:,1]=c[:,0]  # first center must win an equal-distance tie
    best=(x-c[:,:1]).abs();expected=torch.zeros_like(x,dtype=torch.long)
    for i in range(1,c.shape[1]):
        distance=(x-c[:,i:i+1]).abs()
        expected=torch.where(distance<best,i,expected);best=torch.minimum(best,distance)
    assert torch.equal(nearest(x,c,max_chunk_elements=128),expected)


def test_saved_tensor_offload_preserves_qat_gradients():
    import copy
    linear=torch.nn.Linear(32,16,bias=False).bfloat16()
    original=make_centroid_linear(linear,make_qlinear(linear,3,group=16).entry())
    regular=begin_block(original);offloaded=copy.deepcopy(regular)
    x=torch.randn(4,32).bfloat16()
    regular(x).float().square().sum().backward()
    with torch.autograd.graph.save_on_cpu():
        loss=offloaded(x).float().square().sum()
    loss.backward()
    assert torch.equal(regular.master.grad,offloaded.master.grad)
    assert torch.equal(regular.centers.grad,offloaded.centers.grad)


def test_full_only_and_repair_only_are_not_discarded():
    a={'correct':True,'finished':True,'prefix_ids':[1,2],'continuation_ids':[3]*200,'cut':0}
    pools,c=choose_independent([a],{3});assert set(pools)=={'full'}
    pools,c=choose_independent([{**a,'cut':128}],{3});assert set(pools)=={'repair'}
    pools,c=choose_independent([{**a,'continuation_ids':[3]*17000},{**a,'continuation_ids':[3]*20}],{3})
    assert not pools and c=={'over_16384':1,'empty_or_under128_labels':1}


def test_sampler_identical_steps_but_hard_balance():
    rows=[{'region':'hard'}]*20+[{'region':'anchor'}]*512
    uniform=training_order(rows,False);balanced=training_order(rows,True)
    assert len(uniform)==len(balanced)==160
    assert sum(rows[i]['region']=='hard' for i in balanced)==80
    assert len(set(balanced[::2]))==20
    assert sum(rows[i]['region']=='hard' for i in uniform)<30
    assert heldout('one')==heldout('one')


def test_open_master_is_exact_and_optimizer_identity_preserved():
    for levels in (3,8):
        linear=torch.nn.Linear(32,16,bias=False).bfloat16()
        original=make_centroid_linear(linear,make_qlinear(linear,levels,group=16).entry())
        opened=begin_block(original);x=torch.randn(4,32).bfloat16()
        assert opened.centers is original.centers
        assert torch.equal(original(x),opened(x))
        opened(x).float().square().mean().backward()
        assert opened.master.grad.abs().sum()>0
        with torch.no_grad():opened.master.add_(.3)
        closed,fraction=end_block(opened,original)
        assert fraction>0 and closed.centers is original.centers
        assert torch.equal(closed(x),torch.nn.functional.linear(x,unpack_entry(closed.entry())))


def test_runner(tmp_path,monkeypatch):
    m=script('180_run_round40');monkeypatch.chdir(tmp_path);monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    r=m.Runner(argparse.Namespace(gpus='1,2,3',keep_restores=False))
    assert len(r.tasks)==len(set(r.tasks)) and r.env.get('CUDA_VISIBLE_DEVICES') is None
    assert 'train_a_block_qat' in r.tasks and 'b_nominee2_audit_s4020' in r.tasks
    assert r.path.as_posix()=='.work/r40/progress.json'


def test_assembly_independent_ids_and_split(tmp_path,monkeypatch):
    m=script('177_prepare_round40');monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m,'XGDN',tmp_path/'base');atomic_json(tmp_path/'base.keep_ids.json',list(range(1000)))
    for i in range(80):
        atomic_json(m.OLD/'repairs'/f'{i}.json',{'example_id':f'p{i}','attempts':[{'correct':True,'finished':True,
            'cut':0 if i<40 else 2048,'prefix_ids':[1,2],'continuation_ids':list(range(3,500))}]})
    write_rows('experiments/rounds/r38_learned_representation/runtime/student_rollouts/generations.jsonl',[
        {'example_id':f'anchor{i}','correct':True,'finished':True,'prompt_token_ids':[1,2],'generated_token_ids':list(range(3,500))} for i in range(600)])
    m.assemble_b();report=json.loads((m.EVIDENCE/'acquisition.json').read_text())
    assert report['distinct_populations']=={'full':40,'repair':40}
    a=read_rows(m.DATA/'b_full_uniform_train.jsonl');b=read_rows(m.DATA/'b_full_balanced_train.jsonl')
    assert a==b
    for arm in B_ARMS:
        tr=read_rows(m.DATA/f'b_{arm}_train.jsonl');val=read_rows(m.DATA/f'b_{arm}_val.jsonl')
        assert not {r['example_id'] for r in tr}&{r['example_id'] for r in val}


@pytest.mark.parametrize('enabled',[True,False])
def test_full_runner_stage_graph_without_gpu(tmp_path,monkeypatch,enabled):
    m=script('180_run_round40');monkeypatch.chdir(tmp_path)
    for p in [m.A_PARENT,m.XGDN,Path(str(m.XGDN)+'.keep_ids.json'),
        Path('checkpoints/r39/artifacts/a_short_kd.pt'),Path('checkpoints/r39/artifacts/a_long_answer.pt'),
        Path('checkpoints/r39/adapters/full/adapter_model.safetensors'),Path('checkpoints/r39/adapters/full/adapter_config.json'),
        *(m.ROOT/'artifacts'/f'a_{a}.pt' for a in m.A_ARMS)]:
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
    atomic_json(m.DATA/'manifest.json',{})
    atomic_json(m.EVIDENCE/'acquisition.json',{'arms':{a:{'enabled':enabled} for a in m.B_ARMS}})
    (m.EVIDENCE/'final-evidence.txt').write_text('test evidence')
    class Simulated(m.Runner):
        def run(self,key,argv,gpu=None):self.mark(key)
        def restore(self,key,argv,out):self.mark(key)
        def parallel(self,jobs):
            for key,argv in jobs:self.mark(key)
        def evaluate(self,key,*args,**kwargs):self.mark(key)
        def score(self,key):return .5
    r=Simulated(argparse.Namespace(gpus='2,3',keep_restores=True));r.execute()
    assert len(r.tasks)==78 and set(r.tasks)==set(r.state['done'])
