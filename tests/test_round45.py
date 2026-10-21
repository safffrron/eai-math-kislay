import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from eaimath import frontier45 as f


def script(name):
    spec=importlib.util.spec_from_file_location(name,Path('scripts')/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_distinct_mining_and_wrong_not_supervised():
    refs=[dict(example_id=str(i),ids=[1,2,3],prompt_length=1) for i in range(2)]
    def row(i,correct,finished=True,length=5):
        return dict(example_id=str(i),correct=correct,finished=finished,prompt_token_ids=[1],generated_token_ids=[2]*length)
    pairs,report=f.select_repairs(refs,[row(0,False,False),row(0,False),row(0,True),row(1,True)])
    assert len(pairs)==1 and report['mixed_student_outcomes']==1
    assert pairs[0]['rollout']['finished'] and pairs[0]['reference']['ids']==[1,2,3]
    with pytest.raises(ValueError):f.select_repairs(refs,[row(3,False)])


def test_full_prefix_and_privileged_position_alignment():
    row=dict(prompt_token_ids=list(range(10)),generated_token_ids=list(range(10,20000)))
    ids,pos=f.repair_view(row,1)
    assert len(ids)==16384 and ids[:10]==row['prompt_token_ids']
    assert pos.min()>=14336 and pos.max()==16382
    teacher,tp=f.aligned_teacher(ids,10,[99]*30,pos)
    assert len(teacher)==len(ids)+20
    for p,t in zip(pos.tolist(),tp.tolist()):assert ids[:p+1][10:]==teacher[:t+1][30:]
    assert ids[0]==0 and teacher[0]==99


def test_nomination_excludes_diagnostic_and_size_rejections():
    scores={b:dict(accuracy=.8,trunc=.1) for b in ('b','c')}
    scores.update(b_full_embedding=dict(accuracy=1.,trunc=0.,eligible=True),
                  b_good=dict(accuracy=.85,trunc=.09,eligible=True),
                  c_oversize=dict(accuracy=1.,trunc=0.,eligible=False),
                  c_bad=dict(accuracy=.9,trunc=.2,eligible=True))
    assert f.choose_nominees(scores)=={'b':'b_good','c':None}


def test_ce_sites_include_answer_and_eos():
    trainer=script('231_train_round45')
    ids,pos=trainer.ce_view(dict(ids=list(range(100)),prompt_length=10),positions=16)
    assert pos[0]==9 and pos[-1]==98 and len(pos)<=16
    assert ids[int(pos[-1])+1]==99


def test_native_training_export():
    smoke=script('234_smoke_round45')
    from eaimath.week5_container import read_container
    smoke.real_read=read_container
    with smoke.script('145_smoke_round35').cpu_qwen35_kernels():smoke.smoke()


@pytest.mark.parametrize('reject',[False,True])
def test_entire_stage_graph_and_completed_resume(tmp_path,monkeypatch,reject):
    run=script('232_run_round45')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'ROOT',tmp_path/'weights');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    runner=run.Runner(SimpleNamespace(gpus='2,3',keep_restores=True,gpu_memory_utilization=.7,max_num_seqs=8))
    def execute(key,cmd,gpu=None):
        if key in runner.state['done']:return
        if key.startswith('train_'):f.atomic_json(f.EVIDENCE/(key+'.json'),dict(status='INSUFFICIENT_DISTINCT_FAILURES' if reject else 'TRAINED'))
        if key.startswith(('build_','package_')):
            name=key.split('_',1)[1];f.atomic_json(f.EVIDENCE/f'package_{name}.json',dict(status='SIZE_PASS'))
        if key=='collect':(f.EVIDENCE/'final-evidence.txt').write_text('complete')
        runner.mark(key)
    def evaluate(key,name,dataset,seed=4510,ids=False):
        if key in runner.state['done']:return
        f.atomic_json(f.EVIDENCE/key/'summary.json',dict(accuracy=.8,trunc=.1,correct=100 if name!=f.DIAGNOSTIC or reject else 104,
            eligible=name not in ('short','original',f.DIAGNOSTIC)))
        runner.mark(key)
    monkeypatch.setattr(runner,'run',execute);monkeypatch.setattr(runner,'evaluate',evaluate)
    monkeypatch.setattr(runner,'restore',lambda name:None)
    monkeypatch.setattr(runner,'launch',lambda key,cmd,gpu=None:execute(key,cmd,gpu))
    monkeypatch.setattr(runner,'wait',lambda jobs,mark=True:None)
    runner.execute()
    assert len(runner.tasks)==len(set(runner.tasks))
    assert set(runner.state['done'])==set(runner.tasks)
    # A late interrupted nominee keeps its decoded copy: completed earlier
    # dev stages must not evict it again before the pending GPU evaluation.
    completed=list(runner.state['done'].items())
    index=next(i for i,(key,_) in enumerate(completed) if key=='b_winner_gsm')
    runner.state['done']=dict(completed[:index]);evictions=[]
    monkeypatch.setattr(runner,'evict',lambda name:evictions.append(name))
    selected=json.loads((f.EVIDENCE/'nomination.json').read_text())['selected']
    runner.execute()
    assert evictions[0]==selected['b']
    assert set(runner.state['done'])==set(runner.tasks)
    monkeypatch.setattr(runner,'run',lambda *a,**kw:pytest.fail('Reran completed run'))
    runner.execute()


def test_two_logical_shards_resume_on_one_gpu(tmp_path,monkeypatch):
    run=script('232_run_round45');monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'DATA',tmp_path/'data');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    parent=tmp_path/'parent';parent.write_bytes(b'weights');monkeypatch.setattr(f,'PARENTS',{'b':parent})
    rows=[dict(example_id=str(i),problem='q',answer='1') for i in range(4)];f.write_rows(f.DATA/'dev.jsonl',rows)
    runner=run.Runner(SimpleNamespace(gpus='3',keep_restores=False,gpu_memory_utilization=.7,max_num_seqs=8))
    root=f.EVIDENCE/'shards/dev_b'
    f.atomic_json(root/'plan.json',dict(shards=2,contract=dict(model='b',identity=f.sha(parent),data_sha=f.sha(f.DATA/'dev.jsonl'),seed=4510,ids=False)))
    def output(i):
        f.write_rows(root/f'shard{i}/generations.jsonl',[dict(example_id=r['example_id'],problem='q',expected='1',prediction='1',text='1',correct=True,finished=True,tokens=1) for r in rows[i::2]])
        f.atomic_json(root/f'shard{i}/summary.json',dict(gpu_memory_utilization=.7,max_num_seqs=8))
    output(0);launched=[];restored=[]
    monkeypatch.setattr(runner,'restore',lambda n:restored.append(n))
    def launch(key,cmd,gpu):
        i=int(cmd[cmd.index('--shard')+1]);assert i==1 and gpu=='3'
        assert cmd[cmd.index('--gpu-memory-utilization')+1]==.7
        launched.append(i);output(i)
    monkeypatch.setattr(runner,'launch',launch);monkeypatch.setattr(runner,'wait',lambda jobs,mark:None)
    runner.evaluate('dev_b','b','dev.jsonl');runner.evaluate('dev_b','b','dev.jsonl')
    assert launched==[1] and restored==['b']
    assert json.loads((f.EVIDENCE/'dev_b/summary.json').read_text())['n']==4
