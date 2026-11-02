import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def cleanup(tmp_path):
    spec = importlib.util.spec_from_file_location('cleanup_after48', 'scripts/264_cleanup_after48.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for rel in m.R49_PACKAGES:
        put(tmp_path / rel / 'model.safetensors', b'retained')
    put(tmp_path / 'checkpoints/r14_qwen3.5_short2500/model.safetensors', b'source')
    (tmp_path / 'checkpoints/r48/hessians/short2500').mkdir(parents=True)
    return m


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)


def package(m, root, number, name):
    p = root / f'checkpoints/r{number}/packages/{name}/model.safetensors'
    put(p, name.encode())
    put(p.parent / 'container.json', b'{}')
    report = dict(physical_bytes=p.stat().st_size, sha256=m.h.sha(p))
    folder = root / 'experiments/rounds' / m.ROUNDS[number]
    path = folder / ('reviewed-metrics.json' if number == 48 else 'reviewed-evidence.json')
    content = json.loads(path.read_text()) if path.exists() else (
        dict(status='MEGA_COMPLETE', candidates={}) if number == 48 else dict(metadata={}))
    if number == 48:
        content['candidates'][name] = dict(build=report)
    else:
        content['metadata']['package_' + name] = report
    put(path, json.dumps(content).encode())
    return p


def cache_fixture(m, root):
    for name in ('nota_c', 'quasar_c'):
        package(m, root, 48, name)
    for rel in m.CACHES:
        put(root / rel / 'blob', b'cache')


def test_default_exact_cache_scope_and_idempotency(tmp_path, cleanup):
    m = cleanup
    cache_fixture(m, tmp_path)
    rejected = package(m, tmp_path, 48, 'hqq_b')
    rows = m.inventory(tmp_path, verify=True)
    assert {r['path'] for r in rows} == set(m.CACHES)
    m.h.apply(tmp_path, rows)
    assert rejected.exists()
    assert m.inventory(tmp_path, verify=True) == []
    for rel in m.R49_PACKAGES:
        assert (tmp_path / rel / 'model.safetensors').exists()


def test_pruning_is_opt_in_keeps_metadata_and_rl_finals(tmp_path, cleanup):
    m = cleanup
    for name in ('b_rl_w3', 'c_rl_w3', 'b_ce_w1', 'c_ce_w3'):
        package(m, tmp_path, 47, name)
    rejected = package(m, tmp_path, 48, 'hqq_a_binary')
    extra = package(m, tmp_path, 48, 'unknown_future_contender')
    put(tmp_path / 'checkpoints/r47/learning/b_ce/checkpoint.pt', b'optimizer')
    put(tmp_path / 'checkpoints/r47/learning/b_ce/recipe.json', b'{"seed": 47}')
    assert m.inventory(tmp_path) == []
    rows = m.inventory(tmp_path, drop_rejected=True, verify=True)
    assert len(rows) == 4
    m.h.apply(tmp_path, rows)
    assert not rejected.exists()
    assert rejected.with_name('container.json').exists()
    assert extra.exists()
    assert (tmp_path / 'checkpoints/r47/packages/b_rl_w3/model.safetensors').exists()
    assert list((tmp_path / '.work/retention').rglob('recipe.json'))
    assert m.inventory(tmp_path, drop_rejected=True) == []


def test_hash_mismatch_aborts_before_deletion(tmp_path, cleanup):
    m = cleanup
    cache_fixture(m, tmp_path)
    bad = tmp_path / 'checkpoints/r48/packages/nota_c/model.safetensors'
    bad.write_bytes(b'badbad')  # Same size, different hash.
    with pytest.raises(ValueError, match='Hash mismatch'):
        m.inventory(tmp_path, verify=True)
    assert all((tmp_path / p).exists() for p in m.CACHES)


def test_missing_r49_parent_stops_cleanup(tmp_path, cleanup):
    m = cleanup
    cache_fixture(m, tmp_path)
    (tmp_path / m.R49_PACKAGES[0] / 'model.safetensors').unlink()
    with pytest.raises(ValueError, match='R49 retained parent missing'):
        m.inventory(tmp_path)


def test_missing_r47_final_stops_pruning(tmp_path, cleanup):
    m = cleanup
    package(m, tmp_path, 47, 'b_ce_w1')
    with pytest.raises(ValueError, match='Missing/changed package'):
        m.inventory(tmp_path, drop_rejected=True)


def test_partial_r48_blocks_cache_cleanup(tmp_path, cleanup):
    m = cleanup
    cache_fixture(m, tmp_path)
    put(tmp_path / 'experiments/rounds' / m.ROUNDS[48] / 'runtime/evidence.json',
        b'{"status": "PARTIAL_CAMPAIGN"}')
    with pytest.raises(ValueError, match='not recorded complete'):
        m.inventory(tmp_path)


def test_symlink_not_followed(tmp_path, cleanup):
    m = cleanup
    cache_fixture(m, tmp_path)
    path = tmp_path / m.CACHES[0] / 'blob'
    path.unlink()
    path.symlink_to(tmp_path / m.R49_PACKAGES[0] / 'model.safetensors')
    with pytest.raises(ValueError, match='Symlink'):
        m.inventory(tmp_path)


def test_optional_targets_never_overlap_required_or_c_models(cleanup):
    m = cleanup
    assert not any('_c' in name for name in m.REJECTED48)
    assert 'qtip_a_mlp1_gdn2' not in m.REJECTED48
    for number, names in ((47, m.REJECTED47), (48, m.REJECTED48)):
        for name in names:
            target = Path(f'checkpoints/r{number}/packages/{name}/model.safetensors')
            assert not any(p == target or p in target.parents or target in p.parents for p in m.PROTECTED)


def test_idle_blocks_running_runner(tmp_path, cleanup, monkeypatch):
    m = cleanup
    lock = tmp_path / '.work/r49/runner.lock'
    put(lock, b'')
    monkeypatch.setattr(m, 'active_workers', lambda: [])
    with lock.open('a') as handle:
        m.fcntl.flock(handle, m.fcntl.LOCK_EX | m.fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='R49 is running'):
            with m.idle(tmp_path):
                pytest.fail('must not enter cleanup')


def test_process_check_uses_ps_not_ripgrep(cleanup, monkeypatch):
    m = cleanup
    lines = '11 1 python scripts/259_train_round49.py a_gain\n12 11 VLLM::EngineCore\n13 1 python unrelated.py\n'
    monkeypatch.setattr(m.subprocess, 'run', lambda cmd, **kw: SimpleNamespace(stdout=lines))
    assert len(m.active_workers()) == 2


def test_idle_blocks_orphan_worker(tmp_path, cleanup, monkeypatch):
    monkeypatch.setattr(cleanup, 'active_workers', lambda: ['123 VLLM::EngineCore'])
    with pytest.raises(ValueError, match='workers active'):
        with cleanup.idle(tmp_path):
            pytest.fail('must not enter cleanup')


def test_live_mode_allows_r49_process_tree_only(cleanup):
    text = ('10 1 python scripts/261_run_round49.py 2,3\n'
            '11 10 python scripts/261_run_round49.py --worker qtip_b\n'
            '12 11 python scripts/260_eval_round49.py qtip_b main\n'
            '13 12 VLLM::EngineCore\n14 13 VLLM::Worker_TP0\n'
            '20 1 python scripts/252_run_round48.py --worker hqq_b\n'
            '21 20 VLLM::EngineCore\n30 1 VLLM::EngineCore\n')
    conflicts = cleanup.conflicting_workers(text, while_round49=True)
    assert [int(line.split()[0]) for line in conflicts] == [20, 21, 30]


def test_live_mode_does_not_lock_or_change_r49(tmp_path, cleanup, monkeypatch):
    m = cleanup
    lock = tmp_path / '.work/r49/runner.lock'
    put(lock, b'active')
    monkeypatch.setattr(m, 'active_workers', lambda **kwargs: [])
    with lock.open('a') as handle:
        m.fcntl.flock(handle, m.fcntl.LOCK_EX | m.fcntl.LOCK_NB)
        with m.idle(tmp_path, while_round49=True):
            assert lock.read_bytes() == b'active'


def test_live_mode_still_blocks_old_lock(tmp_path, cleanup, monkeypatch):
    m = cleanup
    lock = tmp_path / '.work/r48/runner.lock'
    put(lock, b'')
    monkeypatch.setattr(m, 'active_workers', lambda **kwargs: [])
    with lock.open('a') as handle:
        m.fcntl.flock(handle, m.fcntl.LOCK_EX | m.fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='R48 is running'):
            with m.idle(tmp_path, while_round49=True):
                pytest.fail('must not enter cleanup')


def test_live_mode_blocks_explicit_target_consumer_even_under_r49(cleanup):
    text = ('10 1 python scripts/261_run_round49.py 2,3\n'
            '11 10 python custom.py checkpoints/r48/packages/hqq_b/model.safetensors\n')
    assert cleanup.conflicting_workers(text, while_round49=True) == [text.splitlines()[1]]


def test_live_prune_leaves_r49_parent_bytes_and_mtimes_unchanged(tmp_path, cleanup, monkeypatch):
    m = cleanup
    cache_fixture(m, tmp_path)
    package(m, tmp_path, 48, 'hqq_b')
    parents = [tmp_path / p / 'model.safetensors' for p in m.R49_PACKAGES]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in parents]
    monkeypatch.setattr(m, 'active_workers', lambda **kwargs: [])
    with m.idle(tmp_path, while_round49=True):
        rows = m.inventory(tmp_path, drop_rejected=True, verify=True)
        m.h.apply(tmp_path, rows)
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in parents] == before
