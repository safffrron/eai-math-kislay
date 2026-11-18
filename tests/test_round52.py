import pytest
import torch
import torch.nn.functional as F
from eaimath import frontier52 as f
from eaimath.entropy52 import encode_integers,decode_integers,decode
from eaimath.learning52 import CrossHeadKL,SoftDeletedWeight,training_view


def test_ans_roundtrip_and_reject_nonintegers():
    pytest.importorskip('constriction')
    for x in (torch.zeros(32,64),torch.randint(-1000,1000,(37,89)),torch.tensor([[-2**30,2**30]])):
        assert torch.equal(decode_integers(encode_integers(x)),x.int())
    for x in (torch.tensor([.5]),torch.tensor([float('nan')]),torch.tensor([2.**32])):
        with pytest.raises(ValueError):encode_integers(x)


@pytest.mark.parametrize('layout', ['matrix','transposed','strided','3d','scalar','constant'])
def test_ans_flat_stream_preserves_shape_and_legacy_bytes(layout,monkeypatch):
    constriction=pytest.importorskip('constriction')
    import numpy as np
    from eaimath import entropy52
    x=torch.arange(72,dtype=torch.int32).reshape(8,9)%7-3
    x={'matrix':x,'transposed':x.T,'strided':x[::2,::3],
       '3d':x.reshape(2,4,9),'scalar':torch.tensor(-4,dtype=torch.int32),
       'constant':torch.zeros(3,4,dtype=torch.int32)}[layout]
    # Reference byte stream matches pre-fix NumPy-1 flattening semantics.
    unique=np.unique
    symbols,inverse,counts=unique(x.numpy().reshape(-1),return_inverse=True,return_counts=True)
    probs=(counts/counts.sum()).astype(np.float64)
    if len(symbols)>1:
        coder=constriction.stream.stack.AnsCoder()
        coder.encode_reverse(inverse.astype(np.int32),constriction.stream.model.Categorical(probs,perfect=False))
        expected=torch.from_numpy(coder.get_compressed().view(np.uint8).copy())
    else:expected=torch.empty(0,dtype=torch.uint8)
    def checked_unique(values,*args,**kwargs):
        assert values.ndim==1 and values.dtype==np.int32 and values.flags.c_contiguous
        return unique(values,*args,**kwargs)
    monkeypatch.setattr(entropy52.np,'unique',checked_unique)
    entry=encode_integers(x)
    assert entry['shape']==list(x.shape)
    assert torch.equal(entry['words'],expected)
    assert torch.equal(decode_integers(entry),x)


def test_setup_identity_records_numpy(monkeypatch):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata,'version',lambda name:name+'-test')
    assert f.code_identity()['versions']['numpy']=='numpy-test'


def test_entropy_nested_mask_residual_and_dead_columns():
    pytest.importorskip('constriction')
    e=dict(kind='r52_water',shape=[8,16],integers=encode_integers(torch.randint(-3,4,(8,15))),
        t=torch.randn(8),alpha=torch.rand(15),g=torch.rand(15),live_columns=torch.arange(1,16).int())
    w=decode(e);assert torch.equal(w[:,0],torch.zeros(8,dtype=torch.bfloat16))
    e=dict(kind='centroid_residual',base=e,left=torch.randn(8,2).bfloat16(),right=torch.randn(2,16).bfloat16())
    before=f.decode_entry(e)
    masked=f.decode_entry(dict(kind='r52_delete',base=e,deleted=torch.tensor([1,21,46],dtype=torch.int32)))
    expected=before.clone();expected.view(-1)[[1,21,46]]=0
    assert torch.equal(masked,expected)


@pytest.mark.parametrize('parent_kind', ['raw','qtip','qtip_residual'])
def test_deletion_on_strided_parent_matches_training_mask(parent_kind):
    # QTIP's inverse transform yields a transposed BF16 weight. Gate IDs in
    # the existing step-32 exports refer to row-major (out, in) positions.
    m,n=16,32
    if parent_kind=='raw':
        base=dict(kind='raw',data=torch.arange(1,m*n+1).reshape(n,m).T.bfloat16())
    else:
        rng=torch.Generator().manual_seed(52)
        base=dict(kind='r48_qtip',shape=[m,n],bits=3,window=12,
            packed=torch.randint(-32768,32767,(m*n//256,48),dtype=torch.int16,generator=rng),
            scale=torch.tensor(.02),su=torch.ones(n),sv=torch.ones(m),had_left=None,had_right=None)
        if parent_kind=='qtip_residual':
            base=dict(kind='centroid_residual',base=base,left=torch.ones(m,1),right=torch.ones(1,n))
    parent=f.decode_entry(base)
    assert not parent.is_contiguous()
    before=parent.clone()
    ids=torch.tensor([1,n-1,n,3*n+7,m*n-1],dtype=torch.int32)
    keep=torch.ones((m,n),dtype=torch.bool)
    keep[ids.long()//n,ids.long()%n]=False
    assert (before[~keep]!=0).all()
    result=f.decode_entry(dict(kind='r52_delete',base=base,deleted=ids))
    assert result.dtype==parent.dtype and torch.equal(result,before*keep)
    assert torch.equal(f.decode_entry(base),before)  # Never mutate the parent.


def test_cross_head_kl_different_heads_gradient():
    for dtype in (torch.float32,torch.bfloat16):
        torch.manual_seed(1)
        h=torch.randn(13,8,dtype=dtype,requires_grad=True);head=torch.randn(103,8,dtype=dtype)
        ref=torch.randn(7,8,dtype=dtype);teacher_head=torch.randn(103,8,dtype=dtype);pos=torch.arange(2,9)
        loss=CrossHeadKL.apply(h,head,ref,teacher_head,pos,3);loss.backward()
        h2=h.detach().clone().requires_grad_();lp=F.log_softmax(F.linear(ref,teacher_head).float(),-1)
        expected=(lp.exp()*(lp-F.log_softmax(F.linear(h2[pos],head).float(),-1))).sum(-1).mean();expected.backward()
        torch.testing.assert_close(loss,expected,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(h.grad,h2.grad,rtol=.03 if dtype==torch.bfloat16 else 1e-5,atol=.004 if dtype==torch.bfloat16 else 1e-6)


def test_soft_deletion_exact_author_arithmetic_gradient():
    for dtype in (torch.float32,torch.bfloat16):
        torch.manual_seed(2);weight=torch.randn(8,16,dtype=dtype);gate=(torch.randn(128)*.01).requires_grad_();up=torch.randn_like(weight)
        value=SoftDeletedWeight.apply(gate,weight,100.)
        (value*up).float().sum().backward();g=gate.grad.clone()
        other=gate.detach().clone().requires_grad_();expected=weight*torch.sigmoid(other*100).reshape_as(weight).to(dtype)
        (expected*up).float().sum().backward()
        assert torch.equal(value,expected)
        torch.testing.assert_close(g,other.grad,rtol=1e-5,atol=1e-5)


def test_training_labels_uniform_and_no_fabricated_eos():
    row=dict(ids=list(range(1000)),prompt_length=10)
    ids,pos=training_view(row,context=800,sites=64)
    assert len(ids)==800 and len(pos)==64 and pos[0]==9 and pos[-1]==798
    assert len(set(pos.tolist()))==64 and ids[-1]==799


def test_early_gate_and_recipe_scope():
    runner=f.script('286_run_round52')
    assert runner.early_decision(dict(n=63,correct=30),dict(n=63,correct=24))['stop']
    assert not runner.early_decision(dict(n=63,correct=30),dict(n=63,correct=27))['stop']
    assert len(f.BUILDS)==10 and len(f.TRAJECTORIES)==8 and len(f.ARMS)==18
    assert all(n[0] in 'ab' for n in (*f.BUILDS,*f.ARMS))
    assert f.TRAJECTORIES['b_output_kl1']['parent']==f.TRAJECTORIES['b_output_hidden1']['parent']


def test_nomination_never_reads_confirmation(tmp_path,monkeypatch):
    runner=f.script('286_run_round52');monkeypatch.setattr(f,'EVIDENCE',tmp_path)
    monkeypatch.setattr(f,'controls',lambda:dict(a_parent=tmp_path/'a',b_parent=tmp_path/'b',b_sparse32=tmp_path/'s'))
    def summary(n,panel='hmmt_dev',seed=5101):
        assert panel=='hmmt_dev' and seed==5101
        return dict(correct=4 if n.startswith('a_') else 30,n=63)
    monkeypatch.setattr(f,'summary',summary)
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS',charged_directory_bytes=100))
    nomination=runner.nominate()
    assert len(nomination['selected'])==7
    for band in 'ab':
        selected=[n for n in nomination['selected'] if n in f.ARMS or n in f.BUILDS]
        assert len([n for n in selected if n[0]==band])==2


def test_reuse_exact_contract_and_changed_policy_rejected(tmp_path,monkeypatch):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata,'version',lambda n:'test-version')
    monkeypatch.setattr(f,'DATA',tmp_path/'data');f.DATA.mkdir()
    (f.DATA/'hmmt_dev.jsonl').write_text('{"problem":"x"}\n')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'new')
    monkeypatch.setattr(f.old,'EVIDENCE',tmp_path/'old')
    package=tmp_path/'package';package.mkdir();(package/'model.safetensors').write_bytes(b'unchanged')
    monkeypatch.setattr(f,'controls',lambda:dict(b_parent=package))
    ev=f.script('285_eval_round52');contract=ev.evaluation_contract('b_parent','hmmt_dev',5101)
    old=f.old.result_path('b_parent','hmmt_dev',5101);old.mkdir(parents=True)
    raw=old/'generations.jsonl';raw.write_text('{"correct":true}\n')
    stat=raw.stat()
    summary=dict(contract=contract,status='COMPLETE_LOCAL_NOT_TA_CERTIFIED',n=1,expected_n=1,
        generations_stat=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
    f.atomic_json(old/'contract.json',contract);f.atomic_json(old/'summary.json',summary)
    assert ev.reuse('b_parent','hmmt_dev',5101)
    assert ev.completed('b_parent','hmmt_dev',5101)
    assert (f.result_path('b_parent','hmmt_dev',5101)/'generations.jsonl').is_symlink()
    (package/'model.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError,match='contract changed'):ev.completed('b_parent','hmmt_dev',5101)


def test_retained_control_can_win_finalist_slot(tmp_path,monkeypatch):
    runner=f.script('286_run_round52');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    control=tmp_path/'control';control.mkdir();(control/'model.safetensors').write_bytes(b'model')
    monkeypatch.setattr(f,'controls',lambda:dict(a_parent=control,b_parent=control,b_sparse32=control,b_submitted=control))
    monkeypatch.setattr(f,'summary',lambda n,*args:dict(n=63,correct=50 if n=='b_submitted' else 2))
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS',charged_directory_bytes=100))
    assert 'b_submitted' in runner.nominate()['selected']


def test_water_author_cross_covariance_and_dead_column():
    pytest.importorskip('constriction')
    from eaimath import vendor52
    if not (vendor52.ROOT/'water').exists():pytest.skip('Pinned WaterSIC source not installed')
    from eaimath.entropy52 import water_fit
    torch.manual_seed(4);x=torch.randn(90,16);x[:,0]=0
    y=x+.01*torch.randn_like(x);y[:,0]=0
    e,r=water_fit(torch.randn(8,16),x.T@x/len(x),2.,student_h=y.T@y/len(y),cross=x.T@y/len(x))
    assert r['qronos'] and torch.isfinite(decode(e)).all() and torch.equal(decode(e)[:,0],torch.zeros(8,dtype=torch.bfloat16))


def test_entropy_budget_adapts_to_real_stream_bytes(monkeypatch):
    builder=f.script('283_build_round52');rates=[]
    def fit(w,h,rate,**kw):
        rates.append(rate)
        return dict(codes=torch.zeros(15000 if len(rates)==1 else 1000,dtype=torch.int32)),{}
    monkeypatch.setattr(builder,'water_fit',fit)
    entry,report=builder.entropy_fit(torch.zeros(1000,1000),torch.eye(1000),'water',50000)
    assert len(rates)==2 and rates[1]<rates[0]
    assert len(report['attempts'])==2
