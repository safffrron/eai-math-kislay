import copy
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from eaimath import frontier51 as f
from eaimath.learning51 import completion_loss,trellis_states,trellis_linear,tiled_values,inverse,adjoint
from eaimath.trellis48 import states_from_packed,lut3inst,decode


def entry(m=32,n=128):
    return dict(kind='r48_qtip',shape=[m,n],bits=3,window=16,
        packed=torch.randint(-32768,32767,(m*n//256,48),dtype=torch.int16),
        scale=torch.tensor(.02),su=torch.randn(n).sign().byte().view(torch.int8),
        sv=torch.ones(m,dtype=torch.int8),had_left=None,had_right=None)


def test_dense_ce_all_labels_matches_reference_gradient():
    torch.manual_seed(1)
    for dtype in (torch.float32,torch.bfloat16):
        h=torch.randn(17,12,dtype=dtype,requires_grad=True);head=torch.randn(101,12,dtype=dtype)
        ids=torch.randint(0,101,(17,));pos=torch.arange(3,16)
        loss=completion_loss(h,head,ids,pos,chunk=3);loss.backward();g=h.grad.clone()
        h2=h.detach().clone().requires_grad_()
        ref=F.cross_entropy(F.linear(h2[pos],head).float(),ids[pos+1]);ref.backward()
        torch.testing.assert_close(loss,ref,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(g,h2.grad,atol=.002 if dtype==torch.bfloat16 else 1e-6,rtol=.02 if dtype==torch.bfloat16 else 1e-5)
        assert torch.equal(g[:3],torch.zeros_like(g[:3]))
    with pytest.raises(ValueError):completion_loss(h,head.requires_grad_(),ids,pos)


def test_vectorized_trellis_matches_original_and_circular_boundary():
    for bits in (1,2,3,4):
        for window in (12,16):
            p=torch.randint(-32768,32767,(9,256*bits//16),dtype=torch.int16)
            assert torch.equal(trellis_states(p,bits,window),states_from_packed(p,bits,window))


def test_trellis_initial_identity_export_and_analytic_gradient():
    torch.manual_seed(2);e=entry();layer=torch.nn.Linear(128,32,bias=False).bfloat16().requires_grad_(False)
    w=trellis_linear(layer,e)
    assert torch.equal(w.weight(),decode(e))
    assert w.weight().is_contiguous() and w.weight().stride()==layer.weight.stride()
    upstream=torch.randn(32,128).bfloat16()
    (w.weight()*upstream).float().sum().backward()
    table=w.table.detach().clone().requires_grad_();su=w.su.detach().clone().requires_grad_();sv=w.sv.detach().clone().requires_grad_()
    rotated=tiled_values(e['packed'],table.bfloat16(),3,16,e['shape']).float()*e['scale']
    expected=(inverse(rotated,None,None)*su.bfloat16().float()[None,:]*sv.bfloat16().float()[:,None]).bfloat16()
    (expected*upstream).float().sum().backward()
    for a,b in ((w.table.grad,table.grad),(w.su.grad,su.grad),(w.sv.grad,sv.grad)):
        torch.testing.assert_close(a,b,rtol=.01,atol=.002)
    opt=torch.optim.SGD(w.parameters(),lr=.05);opt.step()
    assert not torch.equal(w.weight(),decode(e))
    assert torch.equal(w.weight(),f.decode_entry(w.entry()))
    assert w.entry()['kind']=='r51_trellis_lut'


def test_hadamard_adjoint_non_power_two_factor():
    # Nonsymmetric orthogonal factor catches a missing transpose in backward.
    h=torch.tensor([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])*3**.5
    x=torch.randn(24,24);y=torch.randn(24,24)
    torch.testing.assert_close((inverse(x,h,h)*y).sum(),(x*adjoint(y,h,h)).sum(),rtol=2e-5,atol=2e-5)


def test_trellis_preserves_nested_r50_residual():
    e=entry();layer=torch.nn.Linear(128,32,bias=False).bfloat16().requires_grad_(False)
    e=dict(kind='centroid_residual',base=e,left=torch.randn(32,2).bfloat16(),right=torch.randn(2,128).bfloat16())
    wrapped=trellis_linear(layer,e)
    assert torch.equal(wrapped.weight(),f.decode_entry(e))
    assert wrapped.weight().is_contiguous()
    wrapped(torch.randn(4,128).bfloat16()).float().square().mean().backward()
    assert all(p.grad is not None for p in wrapped.parameters())


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('residual',[False,True])
def test_trellis_linear_uses_restored_layout_and_same_gemm(device,residual):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA not available locally')
    torch.manual_seed(5101)
    e=entry(m=256,n=128)
    if residual:
        e=dict(kind='centroid_residual',base=e,left=torch.randn(256,2).bfloat16()*.001,
            right=torch.randn(2,128).bfloat16()*.001)
    layer=torch.nn.Linear(128,256,bias=True).to(device=device,dtype=torch.bfloat16).requires_grad_(False)
    with torch.no_grad():layer.weight.copy_(f.decode_entry(e).to(device))
    wrapped=trellis_linear(layer,e)
    x=torch.randn(512,128,device=device,dtype=torch.bfloat16)
    with torch.no_grad():
        weight=wrapped.weight()
        assert weight.is_contiguous() and weight.stride()==layer.weight.stride()
        # Isolate GEMM layout from CPU/GPU decode roundoff (especially for a
        # residual matmul). The same values must take the same dense path.
        layer.weight.copy_(weight)
        assert torch.equal(layer(x),wrapped(x))
    wrapped(x[:8]).float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapped.parameters())


def test_real_dense_labels_curriculum_and_matched_controls():
    row=dict(ids=list(range(31000)),prompt_length=200)
    for band in 'ab':
        for step,context in ((0,8192),(40,16384),(128,30720)):
            dense=f.TRAJECTORIES[band+'_dense30k'];sparse=f.TRAJECTORIES[band+'_sparse30k']
            ids,pos=f.training_view(row,dense,step);ids2,p2=f.training_view(row,sparse,step)
            assert ids==ids2==row['ids'][:context]
            assert len(pos)==context-200 and len(p2)==64
            assert set(p2.tolist())<=set(pos.tolist())
        a=f.TRAJECTORIES[band+'_dense8k'];b=f.TRAJECTORIES[band+'_dense30k']
        assert {k:v for k,v in a.items() if k!='context'}=={k:v for k,v in b.items() if k!='context'}
    assert len(f.TRAJECTORIES)==20 and len(f.ARMS)==60 and len(f.BUILDS)==6
    assert set(n[0] for n in f.TRAJECTORIES)==set('ab')


def test_teacher_data_requires_complete_matched_answer_no_fake_eos():
    prep=f.script('271_prepare_round51')
    raw=dict(problem='Compute the integer.',expected_answer='42',generated_solution='<think>reason</think>\\boxed{42}',
        inference_mode='cot',problem_type='has_answer_extracted',problem_source='aops_c6_high_school_olympiads',pass_rate_72b_tir=.25,
        generation_model='DeepSeek-R1')
    row,error=prep.teacher_record(raw)
    assert error is None and row['solution']=='reason</think>\\boxed{42}'
    assert prep.teacher_record(dict(raw,generated_solution='<think>unfinished'))[0] is None
    assert prep.teacher_record(dict(raw,generated_solution='reason</think>\\boxed{41}'))[0] is None
    assert prep.teacher_record(dict(raw,inference_mode='tir'))[0] is None


def test_hmmt_only_nomination_and_distinct_trajectories(monkeypatch,tmp_path):
    runner=f.script('274_run_round51');monkeypatch.setattr(f,'EVIDENCE',tmp_path)
    monkeypatch.setattr(f,'parents',lambda:dict(a_parent=Path('a'),b_parent=Path('b')))
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS',charged_directory_bytes=1))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=63,correct=30 if 'trellis' in n else 10))
    result=runner.nominate();assert 'b_trellis30k_s32' in result['selected']
    assert len(result['selected'])==6
    for b in 'ab':
        names=[n.rsplit('_s',1)[0] for n in result['selected'] if n.startswith(b+'_') and not n.endswith('_parent')]
        assert len(names)==len(set(names))==2


def test_round50_and_submission_decoders_unchanged():
    from eaimath import week5_restore
    original=week5_restore.decode_entry
    assert f.ROOT!=f.old.ROOT and f.DATA!=f.old.DATA
    assert f.restorer().f.restore is f.restore
    assert week5_restore.decode_entry is original


def test_parent_changes_blocked_after_learning(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'DATA',tmp_path/'data');monkeypatch.setattr(f,'ROOT',tmp_path/'checkpoints')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    work=f.ROOT/'learning'/'b_dense30k';work.mkdir(parents=True);(work/'contract.json').write_text('{}')
    with pytest.raises(ValueError,match='already started'):f.script('271_prepare_round51').bind_parents(b='new')


def test_additive_exact_export_and_backward():
    from eaimath.additive51 import additive_linear,decode,values
    torch.manual_seed(51)
    e=dict(kind='r51_aqlm',shape=[32,64],group=16,
        codes=torch.randint(0,256,(32,4,3),dtype=torch.uint8),codebooks=torch.randn(3,256,16).bfloat16(),
        scales=torch.rand(32).bfloat16())
    layer=additive_linear(torch.nn.Linear(64,32,bias=False).bfloat16(),e)
    assert torch.equal(layer.weight(),decode(e))
    g=torch.randn(32,64).bfloat16();(layer.weight()*g).sum().backward()
    books=layer.codebooks.detach().clone().requires_grad_();scales=layer.scales.detach().clone().requires_grad_()
    ref=(values(e['codes'],books.bfloat16())*scales.bfloat16().float()[:,None]).bfloat16()
    (ref*g).sum().backward()
    torch.testing.assert_close(layer.codebooks.grad,books.grad,rtol=.01,atol=.04)
    torch.testing.assert_close(layer.scales.grad,scales.grad,rtol=.01,atol=.04)
    torch.optim.SGD(layer.parameters(),lr=.1).step()
    assert torch.equal(layer.weight(),decode(layer.entry()))
    assert not torch.equal(layer.weight(),decode(e))


def test_additive_full_xtx_capture_stops_after_layer():
    from types import SimpleNamespace
    builder=f.script('277_build_round51_aqlm')
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embed=torch.nn.Embedding(40,16);self.layer=torch.nn.Linear(16,8)
        def forward(self,input_ids,use_cache):
            self.layer(self.embed(input_ids));raise AssertionError('Should have stopped before downstream')
    language=Tiny();model=SimpleNamespace(model=SimpleNamespace(language_model=language))
    rows=[dict(ids=[1,2,3]),dict(ids=[4,5,6])]
    h,c=builder.capture(model,language.layer,{'p':language.layer},rows,'cpu')
    x=language.embed(torch.tensor([1,2,3,4,5,6])).detach()
    torch.testing.assert_close(h['p'],x.T@x/6)
    assert c=={'p':6} and not language.layer._forward_hooks and not language.layer._forward_pre_hooks


def test_additive_branch_budget_and_identity():
    assert f.BUILDS['a_aqlm']['body_books']*8/f.BUILDS['a_aqlm']['group']==1.5
    assert f.BUILDS['b_aqlm']['body_books']*8/f.BUILDS['b_aqlm']['group']==3
    assert f.TRAJECTORIES['a_aqlm_dense30k']['parent']=='a_aqlm'
    assert f.package('a_aqlm')==f.ROOT/'packages/a_aqlm'


def test_pv_and_fixed_code_controls_share_training_contract():
    for band in 'ab':
        p=f.TRAJECTORIES[band+'_pv8k'];c=f.TRAJECTORIES[band+'_aqlm_dense8k']
        assert {k:v for k,v in p.items() if k!='method'}=={k:v for k,v in c.items() if k!='method'}
        assert p['context']==8192 and not p['sparse']
        for window in (1,4):
            s=f.BUILDS[f'{band}_block{window}']
            assert 32%s['window']==0 and s['train_examples']*s['epochs']==256


def test_affine_qp_export_and_gradients_no_vendor_needed():
    from eaimath.block51 import affine_linear,affine_decode
    from eaimath.pack import pack_bits
    import numpy as np
    codes=np.arange(32*128,dtype=np.uint8)%8
    e=dict(kind='r51_affine',shape=[32,128],group=128,bits=3,
        codes=torch.from_numpy(pack_bits(codes,3).copy()),scale=torch.full((32,1),.02,dtype=torch.bfloat16),
        zero=torch.ones(32,1,dtype=torch.int16)*4)
    model=affine_linear(torch.nn.Linear(128,32,bias=False).bfloat16(),entry=e,full=False)
    assert torch.equal(model.quantized(),f.decode_entry(e))
    model(torch.randn(5,128).bfloat16()).float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    torch.optim.SGD(model.parameters(),lr=.001).step()
    assert torch.equal(model.quantized(),affine_decode(model.entry()))


def test_full_centroid_tree_opening_keeps_parent_and_trains_masters():
    from eaimath.block51 import centroid_tree
    from eaimath.frontier38 import make_qlinear
    torch.manual_seed(12);linear=torch.nn.Linear(128,32,bias=False).bfloat16()
    e=make_qlinear(linear,3,128).entry()
    e=dict(kind='centroid_residual',base=e,left=torch.randn(32,2).bfloat16()*.01,right=torch.randn(2,128).bfloat16()*.01)
    model=centroid_tree(linear,e)
    assert torch.equal(model.weight(),f.decode_entry(e))
    model(torch.randn(7,128).bfloat16()).float().square().mean().backward()
    assert any('master' in n and p.grad is not None for n,p in model.named_parameters())
    assert all(p.grad is not None for p in model.parameters())
    torch.optim.AdamW(model.parameters(),lr=.01).step()
    assert torch.equal(model.weight(),f.decode_entry(model.entry()))


def test_nominations_deduplicate_shared_aqlm_starts(monkeypatch,tmp_path):
    monkeypatch.setattr(f,'EVIDENCE',tmp_path)
    monkeypatch.setattr(f,'parents',lambda:dict(a_parent=Path('a'),b_parent=Path('b')))
    monkeypatch.setattr(f,'build_receipt',lambda n:dict(status='SIZE_PASS',charged_directory_bytes=1))
    monkeypatch.setattr(f,'summary',lambda n,p:dict(n=63,correct=60 if n.endswith('_aqlm') else 30))
    result=f.script('274_run_round51').nominate()
    assert len(result['selected'])==len(set(result['selected']))==6
    assert 'a_aqlm' in result['selected'] and 'b_aqlm' in result['selected']
