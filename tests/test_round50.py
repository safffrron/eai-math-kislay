import copy
import json
from pathlib import Path
import pytest
import torch
from eaimath import frontier50 as f


def test_design_is_matched_not_gain_sweep():
    assert len(f.TRAJECTORIES)==8 and len(f.ARMS)==16
    for band in ('a','b','c'):
        a=f.TRAJECTORIES[band+'_canonical'];b=f.TRAJECTORIES[band+'_teacher30k']
        assert {k:v for k,v in a.items() if k!='target'}=={k:v for k,v in b.items() if k!='target'}
    a=f.TRAJECTORIES['b_teacher8k'];b=f.TRAJECTORIES['b_teacher30k']
    assert {k:v for k,v in a.items() if k!='context'}=={k:v for k,v in b.items() if k!='context'}
    assert f.STEPS==(128,384)


def test_training_prefix_preserves_context_and_never_invents_eos():
    row=dict(ids=list(range(12000)),prompt_length=200)
    ids,pos=f.training_view(row,8192,1)
    assert ids==row['ids'][:8192]
    assert pos.min()>=199 and pos.max()<=8190 and len(pos)==64
    ids2,pos2=f.training_view(row,30720,1)
    assert ids2==row['ids'] and pos2.max()>8192
    assert torch.equal(pos,f.training_view(row,8192,1)[1])
    with pytest.raises(ValueError):f.training_view(dict(ids=[1],prompt_length=1),8192,1)


def test_teacher_selection_not_shortest_and_no_truncated_targets():
    base=dict(correct=True,finished=True,text='long reasoning</think>answer')
    assert f.choose_teacher([dict(base,draw=1),dict(base,draw=0)])['draw']==0
    assert f.choose_teacher([dict(base,draw=0,finished=False),dict(base,draw=1)])['draw']==1
    assert not f.accepted_response(dict(base,text='still thinking'))
    assert f.choose_teacher([dict(base,draw=0,correct=False)]) is None


def test_teacher_sharding_stable_and_disjoint():
    helper=f.script('266_teacher_round50');rows=[dict(example_id=str(i)) for i in range(17)]
    jobs=[(r['example_id'],d) for s in range(3) for r,d in helper.jobs_for_shard(rows,s,3)]
    assert len(jobs)==len(set(jobs))==34
    assert set(jobs)=={(r['example_id'],d) for r,d in helper.jobs_for_shard(rows,0,1)}


def test_a_nested_codebook_preserves_parent_and_updates_real_values():
    from eaimath.frontier38 import make_qlinear
    layer=torch.nn.Linear(16,12,bias=False).bfloat16().requires_grad_(False)
    entry=make_qlinear(layer,3,group=16).entry()
    for _ in range(2):entry=dict(kind='centroid_residual',base=entry,left=torch.randn(12,2).bfloat16()*.01,right=torch.randn(2,16).bfloat16()*.01)
    wrapped=f.adaptive_entry_linear(layer,entry)
    assert torch.equal(wrapped.weight(),f.old.decode_entry(entry))
    x=torch.randn(8,16).bfloat16();wrapped(x).float().square().mean().backward()
    assert all(p.grad is not None for p in wrapped.parameters())
    torch.optim.SGD(wrapped.parameters(),lr=.01).step()
    assert torch.equal(wrapped.weight(),f.old.decode_entry(wrapped.entry()))
    assert not torch.equal(wrapped.weight(),f.old.decode_entry(entry))


def test_partition_reserves_hard_questions_and_excludes_eval():
    prepare=f.script('265_prepare_round50')
    math=[dict(problem='m'+str(i),level='Level 5') for i in range(1600)]
    gsm=[dict(problem='g'+str(i)) for i in range(600)]
    seen={'m'+str(i) for i in range(200)};evaluation={'g'+str(i) for i in range(20)}
    train,dev,fresh=prepare.partition(dict(math=math,gsm=gsm),seen|evaluation,evaluation,str)
    sets=[{r['problem'] for r in rows} for rows in (train,dev,fresh)]
    assert list(map(len,sets))==[1024,64,256]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert not sets[0]&evaluation and not (sets[1]|sets[2])&(seen|evaluation)
    assert all(r['level']=='Level 5' for r in fresh)


def test_generation_selection_does_not_consult_training_loss(monkeypatch):
    run=f.script('268_run_round50')
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS',training=dict(kl=100 if '384' in n else 0)))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=64,correct=20 if '384' in n else 15,parse=.8))
    assert run.selected_checkpoint('b_teacher30k')=='b_teacher30k_s384'
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=64,correct=0,parse=.8))
    assert run.selected_checkpoint('b_teacher30k') is None


def test_facade_leaves_earlier_rounds_untouched():
    old=f.old.evaluation_module();new=f.evaluation_module()
    assert old.f.ROOT!=new.f.ROOT
    assert new.f.restore is f.old.restore


def test_symbolic_math_no_longer_filtered_as_nonnumeric():
    prepare=f.script('265_prepare_round50')
    row=prepare.source_row(dict(problem='Find the interval.',solution='It is \\boxed{(3,4]}.',level='Level 4'),'math','test')
    assert row['answer']=='(3,4]'
    assert prepare.source_row(dict(problem='See the diagram.',solution='\\boxed{1}'),'math','test') is None


def test_nested_residual_on_qtip_is_portable_without_vendor():
    entry=dict(kind='r48_qtip',shape=[16,128],bits=3,window=16,
        packed=torch.zeros(8,48,dtype=torch.int16),scale=torch.tensor(.02),
        su=torch.ones(128,dtype=torch.int8),sv=torch.ones(16,dtype=torch.int8),had_left=None,had_right=None)
    expected=f.old.decode_entry(entry)
    left=torch.randn(16,2).bfloat16();right=torch.randn(2,128).bfloat16()
    wrapped=dict(kind='centroid_residual',base=entry,left=left,right=right)
    assert torch.equal(f.decode_entry(wrapped),(expected.float()+left.float()@right.float()).bfloat16())


def test_publish_charges_entire_directory_and_preserves_parent(tmp_path,monkeypatch):
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container,read_container
    parent=tmp_path/'parent'
    payload=dict(entries={'x':pack_tensor(torch.ones(16,16).bfloat16(),bits=16)},aliases={})
    write_container(payload,{},parent,target=20,candidate='parent',effort='fast')
    old_sha=f.sha(parent/'model.safetensors')
    monkeypatch.setattr(f,'ROOT',tmp_path/'r50');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setitem(f.PARENTS,'b_parent',parent)
    name='b_teacher30k_s128'
    report=f.publish(name,payload,{},dict(changed_weight_elements=0,history=[]))
    assert report['charged_directory_bytes']==sum(p.stat().st_size for p in f.package(name).rglob('*') if p.is_file())
    assert f.sha(parent/'model.safetensors')==old_sha
    assert f.build_receipt(name)['status']=='SIZE_PASS'
    with pytest.raises(FileExistsError):f.publish(name,payload,{},dict())


def test_generation_selection_rejects_partial_and_size_overflow(monkeypatch):
    run=f.script('268_run_round50')
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS' if '128' in n else 'SIZE_REJECTED'))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=32,correct=20,parse=1.))
    assert run.selected_checkpoint('a_canonical') is None


def test_cpu_warmed_parent_shared_across_training_and_controls(tmp_path,monkeypatch):
    parent=tmp_path/'parent';parent.mkdir();(parent/'model.safetensors').write_bytes(b'compressed')
    monkeypatch.setattr(f,'ROOT',tmp_path/'r50');monkeypatch.setattr(f,'PARENTS',{'b_parent':parent})
    calls=[]
    def restore(source,dest):
        calls.append(source);dest.mkdir();(dest/'model.safetensors').write_bytes(b'decoded')
        return dict(reference_model_loaded=False)
    monkeypatch.setattr(f.old,'restore',restore)
    module=f.evaluation_module()
    path,digest=module.ready('parent_b_parent',parent)
    assert f.is_shared_restore(path)
    for name in ('train_b_teacher30k','train_b_canonical','train_b_teacher8k','b_parent'):
        assert module.ready(name,parent)==(path,digest)
    assert len(calls)==1
    # Normal training/evaluation eviction targets must not delete shared cache.
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    f.script('268_run_round50').evict('b_parent')
    assert path.is_dir()
    (parent/'model.safetensors').write_bytes(b'changed compressed parent')
    with pytest.raises(ValueError,match='parent changed'):module.ready('train_b_teacher30k',parent)


def test_without_prewarming_per_worker_cache_remains_bounded(tmp_path,monkeypatch):
    parent=tmp_path/'parent';parent.mkdir();(parent/'model.safetensors').write_bytes(b'compressed')
    monkeypatch.setattr(f,'ROOT',tmp_path/'r50');monkeypatch.setattr(f,'PARENTS',{'b_parent':parent})
    def restore(source,dest):dest.mkdir();return {}
    monkeypatch.setattr(f.old,'restore',restore)
    path,_=f.evaluation_module().ready('train_b_canonical',parent)
    assert path.name=='train_b_canonical' and not f.is_shared_restore(path)


def test_input_cache_matches_original_tokenization_and_reuses(tmp_path,monkeypatch):
    from transformers import AutoTokenizer
    prepare=f.script('265_prepare_round50')
    monkeypatch.setattr(f,'DATA',tmp_path/'data');monkeypatch.setattr(f,'TEACHER',tmp_path/'teacher')
    monkeypatch.setattr(f.old,'SOURCE',tmp_path/'source')
    for path in (f.TEACHER,f.old.SOURCE):
        path.mkdir();(path/'tokenizer.json').write_text('{}')
    rows=[dict(example_id='q',problem='What is two plus two?',solution='Add two and two.',answer='4',source='math')]
    f.write_rows(f.DATA/'pool.jsonl',rows);f.atomic_json(f.DATA/'teacher-revision.json',dict(revision='pinned'))
    class Tokenizer:
        eos_token_id=7
        def apply_chat_template(self,messages,tokenize,**kwargs):
            text=messages[0]['content']+'<think>'
            return self.encode(text) if tokenize else text
        def encode(self,text,**kwargs):return [ord(c) for c in text]
    tok=Tokenizer();monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw:tok)
    cache=prepare.input_cache()
    row=cache['rows']['q'];instruction=f.script('188_eval_week5_budget').INSTRUCTION
    text=instruction+'\n\nProblem:\n'+rows[0]['problem']+'<think>'
    assert row['teacher_prompt']==text and row['student_prompt_ids']==tok.encode(text)
    assert row['canonical_ids']==tok.encode(text)+tok.encode('Add two and two.\n</think>\n\\boxed{4}')+[7]
    def fail(*a,**kw):raise AssertionError('Completed input cache must not reload tokenizers')
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',fail)
    assert prepare.input_cache()==cache


def test_cpu_preparation_hides_gpus_and_never_launches_teacher(tmp_path,monkeypatch):
    import os
    from types import SimpleNamespace
    prepare=f.script('265_prepare_round50');calls=[]
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(f,'DATA',tmp_path/'data')
    f.atomic_json(f.DATA/'manifest.json',{});f.atomic_json(f.DATA/'input-cache.json',{})
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','2,3')
    for name in ('setup','data','prepare_teacher','input_cache'):
        def record(n=name):
            assert os.environ['CUDA_VISIBLE_DEVICES']=='';calls.append(n)
        monkeypatch.setattr(prepare,name,record)
    monkeypatch.setattr(f,'script',lambda name:SimpleNamespace(freeze_contract=lambda **kw:calls.append('freeze')))
    prepare.cpu_prepare(skip_restores=True)
    assert calls==['setup','data','prepare_teacher','freeze','input_cache']
    assert json.loads(Path('.work/r50/cpu-prepared.json').read_text())['status']=='CPU_PREPARED'
