"""Small scientific-contract checks; no GPU or downloaded model required."""
import copy
import json
import math
from pathlib import Path
import numpy as np
import pytest
import torch
from eaimath import frontier43 as f
from eaimath.frontier38 import make_qlinear
from eaimath.week5_restore import decode_entry


@pytest.mark.parametrize('levels',[2,3,4,8])
def test_proposal_is_sparse_and_keeps_physical_grid(levels):
    torch.manual_seed(43)
    linear=torch.nn.Linear(32,32,bias=False)
    entry=make_qlinear(linear,levels,group=16).entry();original=copy.deepcopy(entry)
    gradient=torch.randn(32,32)
    p=f.code_proposal(entry,gradient,.02)
    changed,n=f.apply_proposal(entry,p,1.)
    assert n<=math.floor(1024*.02)
    assert torch.equal(entry['codes'],original['codes'])
    assert torch.equal(changed['centers'],entry['centers'])
    assert changed['codes'].numel()==entry['codes'].numel()
    delta=decode_entry(changed).float()-decode_entry(entry).float()
    assert (gradient*delta).sum()<0
    assert int((delta!=0).sum())==n
    small,k=f.apply_proposal(entry,p,.25)
    assert k<=n and torch.all((decode_entry(small)!=decode_entry(entry))<=(decode_entry(changed)!=decode_entry(entry)))


def test_zero_gradient_has_no_code_changes():
    e=make_qlinear(torch.nn.Linear(8,8,bias=False),3,group=8).entry()
    p=f.code_proposal(e,torch.zeros(8,8));new,n=f.apply_proposal(e,p,1.)
    assert n==0 and torch.equal(new['codes'],e['codes'])


def test_acceptance_requires_mean_and_individual_guard():
    assert f.accept([1.,2.],[.9,1.99])
    for after in ([1.,2.],[.1,2.1],[float('nan'),1.],[float('inf'),1.]):assert not f.accept([1.,2.],after)
    assert not f.accept([],[]) and not f.accept([1.],[0.,0.])


def test_center_update_unchanged_assignments_bounded_range():
    e=make_qlinear(torch.nn.Linear(16,16,bias=False),3,group=16).entry()
    new,_=f.center_proposal(e,torch.randn(16,16),1.)
    assert torch.equal(new['codes'],e['codes'])
    radius=(e['centers'].float().max(1).values-e['centers'].float().min(1).values)[:,None]
    # BF16 rounding allows small extra error beyond the FP32 proposal bound.
    assert torch.all((new['centers'].float()-e['centers'].float()).abs()<=radius*.03+1e-4)


def test_gsm_group_exclusion_and_scalar_answers():
    class Exclusion:
        def contains(self,text):return text=='exposed'
    good=[dict(id=0,instance=i,question=f'q{i}',answer='work\n#### 1,200.5',original_id=12,original_question='original') for i in range(4)]
    bad=[{**r,'id':1,'original_question':'exposed'} for r in good]
    rows,n=f.disjoint_gsm_selection({'main':good+bad},Exclusion())
    assert n==1 and len(rows)==4 and {r['answer'] for r in rows}=={'1200.5'}
    assert all(r['family']=='12' and 'original_answer' not in r for r in rows)


def test_full_audit_ledger_and_original_scores_untouched():
    audit=json.loads(Path('experiments/rounds/r42_constraint_codes/reviewed-question-audit.json').read_text())
    assert audit['reviewed']==len(audit['rows'])==256
    assert sum(audit['counts'].values())==256
    rows={r['example_id']:r for r in audit['rows']}
    assert rows['deepmath:4699']['answer']=='3'
    assert rows['deepmath:4699']['review']['status']=='suspect_gold'
    assert rows['deepmath:13936']['review']['status']=='missing_premise'
    b=audit['posthoc_paired_diagnostics']['b_whole_weight']
    assert b['original_net_across_two_seeds']==-14 and b['unflagged_net_across_two_seeds']==-2
    assert b['unflagged_questions']==179 and b['flagged_net']==-12
    module=f.script('209_audit_round42_questions')
    assert len(module.audit(audit['rows']))==256
    with pytest.raises(ValueError):module.audit(audit['rows'][::-1])


def test_cluster_unit_is_family_not_variant_or_seed():
    mod=f.script('215_collect_round43')
    groups={'a':[1.]*16,'b':[-1.]*16}
    result=mod.cluster_interval(groups)
    assert result['families']==2 and result['family_mean_delta']==0
    assert result['bootstrap95']==[-1.,1.]


def test_runner_roster_and_stage_uniqueness():
    from types import SimpleNamespace
    module=f.script('214_run_round43')
    r=module.Runner(SimpleNamespace(gpus='2,3',keep_restores=False))
    assert len(r.tasks)==len(set(r.tasks))==117
    assert r.gpus==['2','3']
    assert 'CUDA_VISIBLE_DEVICES' not in r.env
    assert 'train_a_codes_gdn_s768' in r.tasks and 'b_parent_gsm_s4330' in r.tasks
    with pytest.raises(ValueError):module.Runner(SimpleNamespace(gpus='2,2',keep_restores=False))


def test_scalar_ids_not_retained_model_labels():
    assert set(f.RETAINED)=={'a_parent','a_hidden','b_parent','b_whole','b_tile'}
    assert all(p.suffix=='.safetensors' for p in f.RETAINED.values())
    assert len(f.A_ARMS)==4 and len(f.B_ARMS)==2


def test_b_exchange_pipeline_preserves_protected_entries(tmp_path,monkeypatch):
    """Exercise proposal/commit/size/export plumbing without a4B GPU model."""
    from types import SimpleNamespace
    module=f.script('212_exchange_round43_b')
    monkeypatch.chdir(tmp_path)
    names=[f'model.language_model.layers.{i}.mlp.{p}.weight' for i in range(32) for p in ('gate_proj','up_proj')]
    high={'state_dict':{n:dict(bits=4,value=1.) for n in names}}
    protected='model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
    high['state_dict'][protected]=dict(bits=8,value=3.)
    low={'state_dict':{n:dict(bits=3,value=0.) for n in names}}
    base=copy.deepcopy(high)
    for n in names[:32]:base['state_dict'][n]=copy.deepcopy(low['state_dict'][n])
    monkeypatch.setattr(module,'B_STEPS',2)
    monkeypatch.setattr(module,'read_container',lambda p:(copy.deepcopy(base if 'b_whole' in str(p) else high),{},{}))
    monkeypatch.setattr(module,'load_artifact',lambda p:low)
    monkeypatch.setattr(module,'script',lambda n:SimpleNamespace(deploy_payload=lambda p,n:p))
    monkeypatch.setattr(module,'sha',lambda p:'fixture')
    model={n:e['value'] for n,e in base['state_dict'].items()}
    monkeypatch.setattr(module,'models',lambda p,d:(model,None))
    monkeypatch.setattr(module,'copy_entry',lambda m,n,e:m.update({n:e['value']}))
    # Prefer restoring lower-index matrices, so accepted swaps are possible.
    monkeypatch.setattr(module,'values',lambda m,t,rs,d,c:[1.+sum((64-i)*(1-m[n]) for i,n in enumerate(names))/10000 for _ in rs])
    for n in names:f.atomic_json(Path('experiments/rounds/r42_constraint_codes/runtime/budget-options')/(n+'.json'),dict(whole=dict(name=n,saving=100)))
    f.atomic_json(Path('experiments/rounds/r42_constraint_codes/runtime/package_b_whole_weight.json'),dict(physical_bytes=1_716_000_000))
    for name in ('accept.jsonl','validation.jsonl'):f.write_rows(module.DATA/name,[dict(example_id=str(i)) for i in range(8)])
    monkeypatch.setattr(module,'write_container',lambda *a,**k:dict(physical_bytes=1_716_000_000,status='SIZE_PASS'))
    module.run('b_exchange_kl','cpu')
    report=json.loads((module.EVIDENCE/'train_b_exchange_kl.json').read_text())
    assert len(report['history'])==2 and report['accepted']>0
    result=torch.load(module.ROOT/'artifacts/b_exchange_kl.pt',weights_only=False)
    assert result['state_dict'][protected]==high['state_dict'][protected]
    assert sum(e['bits']==3 for e in result['state_dict'].values())==32
