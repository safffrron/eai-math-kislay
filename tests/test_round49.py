import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from eaimath import frontier49 as f


def test_scope_and_budget_interventions():
    from collections import Counter
    assert len(f.ARMS) == 16
    assert Counter(r['band'] for r in f.ARMS.values()) == dict(a=4, b=6, c=6)
    assert len(f.CONTROLS) == 7
    key = 'model.language_model.layers.0.linear_attn.out_proj.weight'
    assert f.selects(key, 'gdn_out') and f.selects(key, 'out_attention')
    assert not f.selects(key, 'mlp')
    assert f.selects('model.language_model.layers.3.self_attn.q_proj.weight', 'out_attention')
    assert not f.selects('model.language_model.layers.0.linear_attn.in_proj_a.weight', 'gdn')
    assert f.selects('model.language_model.layers.2.mlp.down_proj.weight', 'down')
    assert not f.selects('model.language_model.layers.2.mlp.up_proj.weight', 'down')
    assert f.ARMS['b_qtip_gain_kd']['parent'] == f.ARMS['b_qtip_gain_ce']['parent']


def test_gain_identity_gradients_and_decoder_exact_forward():
    from eaimath.pack import pack_tensor
    torch.manual_seed(5)
    layer = torch.nn.Linear(16, 12, bias=False).bfloat16().requires_grad_(False)
    gain = f.gain_linear(layer)
    x = torch.randn(5, 16).bfloat16()
    assert torch.equal(gain(x), layer(x))
    loss = gain(x).float().square().mean(); loss.backward()
    assert torch.isfinite(gain.log_in.grad).all() and gain.log_in.grad.abs().sum() > 0
    torch.optim.SGD(gain.parameters(), lr=.1).step()
    entry = dict(kind='r49_gain', base=pack_tensor(layer.weight, bits=16),
        log_in=gain.log_in.detach(), log_out=gain.log_out.detach())
    weight = f.decode_entry(entry)
    assert not torch.equal(weight, layer.weight)
    assert torch.equal(gain(x), torch.nn.functional.linear(x, weight))


def test_gain_bounds_and_checkpointed_backward():
    from torch.utils.checkpoint import checkpoint
    layer = torch.nn.Linear(16, 12, bias=False).bfloat16().requires_grad_(False)
    gain = f.gain_linear(layer)
    x = torch.randn(8, 16).bfloat16()
    checkpoint(gain, x, use_reentrant=False).float().square().mean().backward()
    assert gain.log_out.grad is not None
    assert torch.equal(f.effective_weight(layer.weight, torch.ones(16), -torch.ones(12)),
                       f.effective_weight(layer.weight, torch.full((16,), .2), torch.full((12,), -.2)))


def test_completion_sites_cover_only_real_targets():
    training = f.script('259_train_round49')
    row = dict(ids=list(range(1000)), prompt_length=200)
    pos = training.sites(row, 1)
    assert len(pos) == f.POSITIONS and int(pos.min()) >= 199 and int(pos.max()) <= 998
    assert torch.equal(pos, training.sites(row, 1))
    assert not torch.equal(pos, training.sites(row, 2))
    with pytest.raises(ValueError):
        training.sites(dict(ids=[1, 2], prompt_length=2), 1)


def test_ce_kl_identity_and_nonzero_gradient():
    training = f.script('259_train_round49')
    logits = torch.randn(5, 20, requires_grad=True)
    ce, kl = training.distillation(logits, logits.detach().clone(), torch.arange(5))
    assert abs(float(kl.detach())) < 1e-6
    (.1*ce+kl).backward()
    assert logits.grad.abs().sum() > 0


def test_partition_keeps_train_validation_confirmation_disjoint():
    prepare = f.script('257_prepare_round49')
    rows = [dict(problem=str(i)) for i in range(2000)]
    train, val, fresh = prepare.partition(rows, set(map(str, range(300))), set(map(str, range(500))), str)
    sets = [{r['problem'] for r in part} for part in (train, val, fresh)]
    assert tuple(map(len, sets)) == (512, 64, 512)
    assert all(not (sets[i] & sets[j]) for i in range(3) for j in range(i))
    assert not sets[0] & set(map(str, range(500)))
    assert not (sets[1] | sets[2]) & set(map(str, range(300)))
    with pytest.raises(ValueError, match='unseen'):
        prepare.partition(rows, set(map(str, range(1500))), set(), str)


def test_positive_screen_does_not_pass_fluent_zero_accuracy():
    assert not f.screen_pass(dict(n=32, correct=0, parse=1.))
    assert not f.screen_pass(dict(n=32, correct=2, parse=.49))
    assert not f.screen_pass(dict(n=12, correct=2, parse=1.))
    assert f.screen_pass(dict(n=32, correct=2, parse=.5))


def test_evaluator_facade_does_not_mutate_round48():
    root, data, restore = f.old.ROOT, f.old.DATA, f.old.restore
    evaluation = f.evaluation_module()
    assert evaluation.f.ROOT == f.ROOT and evaluation.f.restore is f.restore
    assert f.old.ROOT == root and f.old.DATA == data and f.old.restore is restore


def test_committed_build_recovers_missing_runtime_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(f, 'ROOT', tmp_path/'weights')
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path/'evidence')
    name = 'b_qtip_out4'; dest = f.package(name); dest.mkdir(parents=True)
    (dest/'model.safetensors').write_bytes(b'12345')
    report = dict(version=1, recipe=f.ARMS[name], physical_bytes=5, status='SIZE_PASS')
    f.atomic_json(dest/'r49-build.json', report)
    assert f.build_receipt(name) == report
    assert (f.EVIDENCE/('build_'+name+'.json')).exists()
    (dest/'model.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError, match='length'):
        f.build_receipt(name)


def test_nomination_does_not_fill_a_with_collapsed_zero_models(tmp_path, monkeypatch):
    run = f.script('261_run_round49')
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path/'evidence')
    monkeypatch.setattr(f, 'DATA', tmp_path/'data')
    f.write_rows(f.DATA/'fresh1024.jsonl', [dict(example_id='new')])
    monkeypatch.setattr(f, 'summary', lambda n, p: None if f.band(n) == 'a' else dict(accuracy=.9))
    monkeypatch.setattr(f, 'build_receipt', lambda n: dict(physical_bytes=100))
    result = run.nomination([*f.ARMS, *f.CONTROLS])
    assert len([n for n in result['selected'] if n in f.ARMS]) == 4
    assert not any(n in f.ARMS and f.band(n) == 'a' for n in result['selected'])
    assert set(f.CONTROLS) <= set(result['selected'])
    assert run.nomination([*f.ARMS, *f.CONTROLS]) == result


def test_nomination_weights_contest_not_only_main(tmp_path, monkeypatch):
    run = f.script('261_run_round49')
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path/'evidence')
    monkeypatch.setattr(f, 'DATA', tmp_path/'data')
    f.write_rows(f.DATA/'fresh1024.jsonl', [])
    def score(n, p):
        if n not in ('b_qtip_out4', 'b_qtip_attn4'):
            return None
        return dict(accuracy=(.5 if n.endswith('out4') else .8) if p.startswith('contest') else .9)
    monkeypatch.setattr(f, 'summary', score)
    monkeypatch.setattr(f, 'build_receipt', lambda n: dict(physical_bytes=100))
    result = run.nomination([*f.ARMS, *f.CONTROLS])
    assert result['ranking']['b'][0]['name'] == 'b_qtip_attn4'


def test_control_reuse_rejects_policy_or_runtime_changes(tmp_path, monkeypatch):
    import importlib.metadata as md
    evaluator = f.script('260_eval_round49')
    monkeypatch.setattr(f, 'DATA', tmp_path/'data')
    parent = tmp_path/'parent'; parent.mkdir(); (parent/'model.safetensors').write_bytes(b'weights')
    monkeypatch.setattr(f, 'CONTROLS', {'qtip_b': parent})
    monkeypatch.setattr(md, 'version', lambda n: '0.19.1')
    f.write_rows(f.DATA/'main.jsonl', [dict(example_id='one')])
    stat = (parent/'model.safetensors').stat()
    contract = dict(package=str((parent/'model.safetensors').resolve()), bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns, examples=f.sha(f.DATA/'main.jsonl'), seed=4510, max_tokens=32000,
        temperature=1., top_p=.95, top_k=20, presence_penalty=1.5, repetition_penalty=1.,
        thinking=True, dtype='bfloat16', vllm='0.19.1', batch='dev32_then64; other64')
    s = dict(n=1, contract=contract, gpu_memory_utilization=.9, max_num_seqs=32)
    assert evaluator.reusable(s, 'qtip_b', 'main', .9, 32)
    assert not evaluator.reusable(s, 'qtip_b', 'main', .8, 32)
    contract['temperature'] = .6
    assert not evaluator.reusable(s, 'qtip_b', 'main', .9, 32)


def test_collector_partial_reports_partial_not_complete(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path/'evidence')
    f.script('262_collect_round49').collect()
    result = json.loads((f.EVIDENCE/'evidence.json').read_text())
    assert result['status'] == 'PARTIAL'


def test_splice_changes_only_selected_entries_and_reuses_package(tmp_path, monkeypatch):
    from eaimath.pack import pack_tensor
    from eaimath.week5_container import write_container, read_container
    builder = f.script('258_build_round49')
    monkeypatch.setattr(f, 'ROOT', tmp_path/'r49')
    monkeypatch.setattr(f.old, 'ROOT', tmp_path/'r48')
    monkeypatch.setattr(f, 'CONTROLS', {})
    monkeypatch.setattr(f, 'EVIDENCE', tmp_path/'evidence')
    a = 'model.language_model.layers.0.linear_attn.out_proj.weight'
    b = 'model.language_model.layers.0.mlp.up_proj.weight'
    for name, value in [('qtip_b', 1.), ('qtip_c', 2.)]:
        payload = dict(entries={k: pack_tensor(torch.full((16, 128), value).bfloat16(), bits=8) for k in (a, b)},
                       aliases={}, contract=dict(source='same'))
        write_container(payload, {}, f.package(name), target=40, candidate=name, effort='fast')
    report = builder.build('b_qtip_out4')
    payload, _, _ = read_container(f.package('b_qtip_out4'))
    assert torch.all(f.decode_entry(payload['entries'][a]) == 2)
    assert torch.all(f.decode_entry(payload['entries'][b]) == 1)
    assert report['changed_tensors'] == [a]
    monkeypatch.setattr(builder, 'read_container', lambda *a, **k: pytest.fail('Completed build decoded weights again'))
    assert builder.build('b_qtip_out4') == report


def test_exact_gptq732_dynamic_constructor_optional(monkeypatch):
    import importlib
    import os
    import sys
    import types
    source_path = os.environ.get('R48_TEST_GPTQ_SOURCE')
    if not source_path:
        pytest.skip('Exact installed GPTQModel source integration not requested')
    root = Path(source_path)/'gptqmodel'
    for suffix in ('', 'quantization', 'adapter', 'utils'):
        name = '_r49_gptq732'+('.'+suffix if suffix else '')
        package = types.ModuleType(name); package.__path__ = [str(root/suffix)]
        monkeypatch.setitem(sys.modules, name, package)
    config = importlib.import_module('_r49_gptq732.quantization.config')
    monkeypatch.setitem(sys.modules, 'gptqmodel', SimpleNamespace(GPTQConfig=config.GPTQConfig))
    monkeypatch.setitem(sys.modules, 'gptqmodel.quantization', SimpleNamespace(config=config))
    for n in ('c_gptaq_gdn8_e8', 'c_gptaq_mlp8_e8'):
        actual = f.gptaq_config(f.ARMS[n])
        assert actual.bits == 4 and actual.gptaq.alpha == .25 and actual.dynamic
