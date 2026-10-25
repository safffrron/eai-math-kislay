import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from eaimath import frontier48 as f
from eaimath.frontier39 import script


def test_scope_includes_all_large_hybrid_linears_not_small_gates():
    assert f.tensor_role('model.language_model.layers.0.linear_attn.in_proj_qkv.weight')=='gdn'
    assert f.tensor_role('model.language_model.layers.0.linear_attn.in_proj_a.weight')=='protected'
    assert f.tensor_role('model.language_model.layers.3.self_attn.q_proj.weight')=='attention'
    assert f.tensor_role('model.visual.blocks.0.mlp.fc1.weight')=='excluded'
    assert f.tensor_role('lm_head.weight')=='embed'
    assert len(f.ARMS)==12
    assert f.width(f.ARMS['hqq_a_mixed'],'mlp')==1.58
    assert f.width(f.ARMS['hqq_a_mixed'],'gdn')==1
    assert f.width(f.ARMS['hqq_a_mixed'],'attention')==2
    assert all(f.width(r,'protected')==16 for r in f.ARMS.values())


@pytest.mark.parametrize('bits,levels',[(1,2),(1.58,3),(2,4),(3,8),(4,16)])
def test_exact_code_export_including_ternary_padding_and_bfloat16(bits,levels):
    codes=torch.arange(2*128).remainder(levels).reshape(2,128).bfloat16()
    entry=dict(kind='r48_upstream',method='hqq',bits=bits,shape=[4,64],qshape=list(codes.shape),
        packed=f.encode_codes(codes,bits),scale=torch.tensor([[.13],[.23]],dtype=torch.bfloat16),
        zero=torch.tensor([[.33],[1.125]],dtype=torch.bfloat16),scale2=None)
    assert torch.equal(f.decode_upstream(entry),((codes-entry['zero'])*entry['scale']).reshape(4,64))


def test_sinq_second_scale_and_mixed_metadata_arithmetic():
    codes=torch.arange(256).remainder(8).reshape(2,128).bfloat16()
    e=dict(bits=3,shape=[2,128],qshape=[2,128],packed=f.encode_codes(codes,3),
        scale=torch.tensor([[.12],[.23]],dtype=torch.float16),zero=torch.tensor([[2.2],[3.1]],dtype=torch.float16),
        scale2=torch.linspace(.5,1.5,128).half().reshape(1,128))
    assert torch.equal(f.decode_upstream(e),((codes-e['zero'])*e['scale']*e['scale2']).bfloat16())


def test_actual_gptaq_algorithm_option_not_file_format():
    class Config:
        def __init__(self,bits=4,gptaq=None):pass
    got=f.gptaq_kwargs(Config,SimpleNamespace(GPTAQConfig=lambda **kw:kw))
    assert got=={'gptaq':{'alpha':.25,'device':'cpu'}}
    class Old:
        def __init__(self,bits=4,v2=False):pass
    assert f.gptaq_kwargs(Old,SimpleNamespace())=={'v2':True}
    class SerializationOnly:
        def __init__(self,bits=4,format='GPTQ_V2'):pass
    with pytest.raises(RuntimeError,match='no GPTAQ'):f.gptaq_kwargs(SerializationOnly,SimpleNamespace())


def test_batch_resume_and_reordered_ids_rejected(tmp_path):
    ev=script('251_eval_round48');rows=[dict(example_id=str(i)) for i in range(176)]
    ev.atomic_rows(tmp_path/'gen.jsonl',rows[:64])
    assert ev.resumable(rows,f.read_rows(tmp_path/'gen.jsonl'))==64
    with pytest.raises(ValueError):ev.resumable(rows,list(reversed(rows[:64])))
    with pytest.raises(ValueError):ev.resumable(rows,rows+[dict(example_id='bad')])


def test_plan_and_control_paths_cannot_name_previous_round_worker(tmp_path,capsys):
    run=script('252_run_round48')
    assert len(run.selection(None))==12
    with pytest.raises(ValueError):run.selection('hqq_b,hqq_b')
    with pytest.raises(ValueError):run.controls(['../r47=x'])
    (tmp_path/'model.safetensors').write_bytes(b'package')
    assert run.controls(['control_r47_b='+str(tmp_path)])=={'control_r47_b':str(tmp_path)}
    run.run(SimpleNamespace(arms=None,control=[],plan=True))
    assert 'NOT_IMPLEMENTED' in capsys.readouterr().out


def test_container_retains_upstream_metadata_and_exact_values(tmp_path):
    from eaimath.week5_container import write_container,read_container
    q=torch.arange(256).remainder(3).reshape(2,128)
    entry=dict(kind='r48_upstream',bits=1.58,shape=[2,128],qshape=[2,128],packed=f.encode_codes(q,1.58),
        scale=torch.ones(2,1,dtype=torch.bfloat16),zero=torch.ones(2,1,dtype=torch.bfloat16),scale2=None)
    payload=dict(entries={'weight':entry},aliases={})
    report=write_container(payload,{'config.json':b'{}'},tmp_path/'package',target=10,candidate='tiny',effort='fast')
    recovered,assets,_=read_container(tmp_path/'package')
    assert report['exact_roundtrip'] and assets['config.json']==b'{}'
    assert torch.equal(f.decode_upstream(recovered['entries']['weight']),f.decode_upstream(entry))


def test_collection_distinguishes_oversize_absent_and_paired_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'EVIDENCE',tmp_path)
    f.atomic_json(tmp_path/'build_hqq_b.json',dict(status='SIZE_REJECTED',physical_bytes=1_800_000_000,margin_bytes=-72_000_000,projections=200))
    for n,good in [('gptq_c',[True,False]),('hqq_c',[False,True])]:
        summary=dict(n=2,correct=1,accuracy=.5,parse=1.,truncation=0.)
        f.atomic_json(tmp_path/(n+'_main')/'summary.json',summary)
        f.write_rows(tmp_path/(n+'_main')/'generations.jsonl',[dict(example_id=str(i),correct=v,prediction='1',finished=True) for i,v in enumerate(good)])
    script('253_collect_round48').collect()
    result=json.loads((tmp_path/'evidence.json').read_text())
    assert result['candidates']['hqq_b']['panels']=={}
    assert result['candidates']['gptaq_b']['build'] is None
    assert result['paired_flips']['hqq_c_main']['new_only']==1
    assert result['paired_flips']['hqq_c_main']['baseline_only']==1


def test_pinned_upstream_optional_integration(monkeypatch):
    # Enabled in setup and in local source-parity checks; unit suite needs no network.
    import os
    if not os.environ.get('R48_TEST_VENDOR'):pytest.skip('Pinned sources not requested')
    monkeypatch.setattr(f,'VENDOR',Path(os.environ['R48_TEST_VENDOR']))
    torch.set_num_threads(4)
    for method in f.PINS:
        for bits in ((1,1.58,3,4) if method=='hqq' else (3,4)):
            for shape in ((32,256),(256,128)):
                weight=torch.randn(shape,generator=torch.Generator().manual_seed(4801)).bfloat16()
                entry,report=f.quantize_upstream(weight,method,bits,128,'cpu')
                assert report['upstream_bf16_max_error']==0 and torch.isfinite(f.decode_upstream(entry)).all()


def test_evaluation_restart_retains_completed_batches_and_token_budget(tmp_path,monkeypatch):
    import sys
    ev=script('251_eval_round48')
    monkeypatch.setattr(f,'DATA',tmp_path/'data');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    rows=[dict(example_id=str(i),problem='1+1?',answer='2') for i in range(130)]
    f.write_rows(f.DATA/'main.jsonl',rows)
    pkg=tmp_path/'package';pkg.mkdir();(pkg/'model.safetensors').write_bytes(b'tiny test identity')
    monkeypatch.setattr(ev,'ready',lambda *args:(tmp_path/'restored','sha123'))
    monkeypatch.setattr(ev.md,'version',lambda name:'0.19.1')
    class Tokenizer:
        def apply_chat_template(self,*args,**kw):return 'prompt'
        def __call__(self,*args,**kw):return {'input_ids':[1,2]}
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:Tokenizer())))
    calls=[];interrupt=[True]
    class LLM:
        def __init__(self,**kw):assert kw['dtype']=='bfloat16'
        def generate(self,prompts,params):
            calls.append(len(prompts))
            assert all(p['max_tokens']==32000 and p['temperature']==1. and p['presence_penalty']==1.5 for p in params)
            if len(calls)==2 and interrupt[0]:raise RuntimeError('simulated interruption')
            return [SimpleNamespace(outputs=[SimpleNamespace(text='</think>\\boxed{2}',token_ids=[3,4],finish_reason='stop',stop_reason=None)]) for _ in prompts]
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(LLM=LLM,SamplingParams=lambda **kw:kw))
    args=SimpleNamespace(name='hqq_b',panel='main',package=pkg,gpu_memory_utilization=.9,max_num_seqs=32)
    with pytest.raises(RuntimeError,match='simulated'):ev.evaluate(args)
    output=f.EVIDENCE/'hqq_b_main'
    assert len(f.read_rows(output/'generations.jsonl'))==64
    interrupt[0]=False;args.gpu_memory_utilization=.65
    ev.evaluate(args);before=len(calls);ev.evaluate(args)
    assert len(calls)==before and calls==[64,64,64,2]
    report=json.loads((output/'summary.json').read_text())
    assert report['n']==130 and report['correct']==130
    raw=f.read_rows(output/'generations.jsonl')
    assert raw[0]['runtime']['memory_fraction']==.9 and raw[-1]['runtime']['memory_fraction']==.65
