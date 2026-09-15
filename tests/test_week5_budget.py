import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from eaimath.pack import pack_bits
from eaimath.week5_budget import select, hybrid, measure_options
from eaimath.week5_container import write_container, read_container, assert_exact
from eaimath.week5_restore import decode_entry


def row(name, layer, down, priority, saving=10):
    return dict(name=name, layer=layer, down=down, priority=priority, saving=saving, nmse=priority*saving)


def test_policy_and_budget():
    rows = [row('down0',0,True,1),row('gate0',0,False,2),row('gate1',1,False,3)]
    assert select(rows,20,'min_change') == ['down0','gate0']
    assert select(rows,20,'protect_down') == ['gate0','gate1']
    assert select(rows,20,'spread_depth') == ['down0','gate1']
    with pytest.raises(ValueError, match='All MLP'):
        select(rows,31,'min_change')


def entry(bits):
    codes = np.arange(128*32,dtype=np.uint32).reshape(128,32) % (2**bits)
    return dict(kind='gptq_codes', packed=torch.from_numpy(pack_bits(codes,bits)),
        bits=bits, group=128, scale=torch.ones(1,32,dtype=torch.bfloat16)*.125,
        shape=(32,128), code_shape=(128,32), zero_value=2**(bits-1))


def test_hybrid_exact_grids_and_protected_state(tmp_path):
    name='model.language_model.layers.0.mlp.gate_proj.weight'
    other='model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
    high=dict(state_dict={name:entry(4), other:entry(4)}, keep_ids=torch.arange(5), aliases={})
    low=dict(state_dict={name:entry(3)})
    before=copy.deepcopy(high)
    opts=measure_options(high['state_dict'],low['state_dict'])
    assert len(opts)==1 and opts[0]['nmse']>0
    output=hybrid(high,low,[name])
    assert_exact(high,before)
    assert_exact(output['state_dict'][other],high['state_dict'][other])
    assert torch.equal(decode_entry(output['state_dict'][name]),decode_entry(low['state_dict'][name]))
    write_container(output,{},tmp_path/'hf',target=20,candidate='test',effort='fast')
    reopened,_,_=read_container(tmp_path/'hf'); assert_exact(output,reopened)
    with pytest.raises(ValueError,match='Forbidden'):
        hybrid(high,dict(state_dict={other:entry(3)}),[other])


def test_negative_savings_excluded():
    rows=[row('a',0,False,1,-10),row('b',1,False,2,10)]
    assert select(rows,9,'min_change')==['b']


def test_screen_no_research_mask_or_oversized_token_budget():
    source=(Path(__file__).parents[1]/'scripts/188_eval_week5_budget.py').read_text()
    assert 'allowed_token_ids' not in source and 'vocab-keep-file' not in source
    assert 'max_tokens=32000, seed=args.seed' in source
    assert "p.add_argument('--seed', type=int, default=42)" in source
    assert "dtype='bfloat16'" in source


def test_import_entrypoints_without_vllm():
    root=Path(__file__).parents[1]
    for name in ('186_build_week5_budget','187_run_week5_budget','188_eval_week5_budget'):
        spec=importlib.util.spec_from_file_location(name,root/'scripts'/f'{name}.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def budget_runner():
    path=Path(__file__).parents[1]/'scripts/187_run_week5_budget.py'
    spec=importlib.util.spec_from_file_location('budget_runner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_budget_can_run_while_round40_locked(tmp_path,monkeypatch):
    import fcntl
    monkeypatch.chdir(tmp_path)
    module=budget_runner()
    old=tmp_path/'.work/r40/runner.lock';old.parent.mkdir(parents=True)
    with old.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with module.runner_locks():
            with pytest.raises(RuntimeError,match='Another Week5'):
                with module.runner_locks():pass
    with module.runner_locks():pass  # Own lock released on exit.


def test_optional_round40_wait_and_interrupt_releases_lock(tmp_path,monkeypatch):
    import fcntl
    monkeypatch.chdir(tmp_path)
    module=budget_runner()
    old=tmp_path/'.work/r40/runner.lock';old.parent.mkdir(parents=True)
    sleeps=[]
    def interrupt(seconds):
        sleeps.append(seconds)
        raise KeyboardInterrupt
    monkeypatch.setattr(module.time,'sleep',interrupt)
    with old.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(KeyboardInterrupt):
            with module.runner_locks(True):pass
        with module.runner_locks():pass
    assert sleeps==[30]
