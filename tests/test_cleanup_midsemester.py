import json
import runpy

import pytest


def fixture(root):
    m = runpy.run_path('scripts/218_cleanup_midsemester.py')
    evidence = root/'experiments/rounds/r43_accepted_discrete/runtime'
    evidence.mkdir(parents=True)
    names = ('a_hidden', 'a_parent', 'b_parent', 'b_tile', 'b_whole', 'b_exchange_kl', 'b_exchange_ce')
    for name in names:
        package = root/f'checkpoints/r43/packages/{name}/model.safetensors'
        package.parent.mkdir(parents=True); package.write_bytes(b'container')
        r = dict(candidate=name, exact_roundtrip=True, physical_bytes=9, sha256=m['sha'](package))
        if name == 'b_exchange_kl':
            raw = root/f'checkpoints/r43/artifacts/{name}.pt'
            raw.parent.mkdir(parents=True); raw.write_bytes(b'raw model')
            r.update(source=str(raw.relative_to(root)), source_sha256=m['sha'](raw))
        (evidence/f'package_{name}.json').write_text(json.dumps(r))
    progress = root/'.work/r43/progress.json'; progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps({'done': {'collect': 'done'}}))
    for folder in ('r43/restores', 'r43/learning', 'r42/learning', 'r40/artifacts', 'r14_qwen3.5_short2500'):
        p = root/'checkpoints'/folder; p.mkdir(parents=True); (p/'weights.pt').write_bytes(b'weights')
    (root/'checkpoints/r43/learning/state.json').write_text('{}')
    return m


def test_only_completed_caches_and_verified_duplicate_raw_exports(tmp_path):
    m = fixture(tmp_path); rows, notes = m['inventory'](tmp_path, verify=True)
    assert {r['path'] for r in rows} == {'checkpoints/r43/restores', 'checkpoints/r43/learning', 'checkpoints/r43/artifacts/b_exchange_kl.pt'}
    m['apply'](tmp_path, rows)
    assert (tmp_path/'checkpoints/r43/packages/b_exchange_kl/model.safetensors').is_file()
    assert (tmp_path/'checkpoints/r42/learning/weights.pt').is_file()  # No completion receipt.
    assert (tmp_path/'checkpoints/r40/artifacts/weights.pt').is_file()
    assert (tmp_path/'checkpoints/r14_qwen3.5_short2500/weights.pt').is_file()
    assert list((tmp_path/'.work/retention').glob('*/metadata/checkpoints/r43/learning/state.json'))


def test_hash_or_missing_shortlist_aborts_before_deleting(tmp_path):
    m = fixture(tmp_path)
    package = tmp_path/'checkpoints/r43/packages/a_hidden/model.safetensors'
    package.write_bytes(b'bad data!')
    with pytest.raises(ValueError, match='size/hash mismatch'): m['inventory'](tmp_path, verify=True)
    assert (tmp_path/'checkpoints/r43/restores/weights.pt').exists()
    package.unlink()
    with pytest.raises(ValueError, match='package missing'): m['inventory'](tmp_path, verify=True)


def test_symlink_and_traversal_rejected(tmp_path):
    m = fixture(tmp_path)
    outside = tmp_path/'outside'; outside.mkdir()
    (tmp_path/'link').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink'): m['safe'](tmp_path, 'link/foo')
    with pytest.raises(ValueError, match='Unsafe'): m['safe'](tmp_path, '../outside')


def test_changed_raw_source_is_not_deleted(tmp_path):
    m = fixture(tmp_path)
    raw = tmp_path/'checkpoints/r43/artifacts/b_exchange_kl.pt'; raw.write_bytes(b'modified')
    with pytest.raises(ValueError, match='Raw source changed'): m['inventory'](tmp_path, verify=True)
    assert raw.exists()


def week5_fixture(root, m):
    builds = {}
    names = ('week2_base_control', 'b_budget_min_change', 'b_budget_protect_down', 'b_budget_spread_depth')
    for name in names:
        package = root/'checkpoints/week05-budget'/name/'model.safetensors'
        package.parent.mkdir(parents=True); package.write_bytes(b'container')
        builds[name] = dict(exact_roundtrip=True, physical_bytes=9, sha256=m['sha'](package))
    report = root/'docs/operations/week05-budget-evidence.json'; report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'builds': builds}))
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        p = root/'checkpoints/r18/adapters/b_postq_jsd_r8'/name
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'adapter')
    restored = root/'checkpoints/week05-budget/restores/week2_control'
    restored.mkdir(parents=True); (restored/'model.safetensors').write_bytes(b'dense copy')
    source = root/'checkpoints/week05-staging/a_long_kd'; source.mkdir(parents=True)
    (source/'model.safetensors').write_bytes(b'container')
    source.with_suffix('.json').write_text(json.dumps(dict(exact_roundtrip=True, physical_bytes=9, sha256=m['sha'](source/'model.safetensors'))))
    restored = root/'checkpoints/week05-staging/restores/a_long_kd'; restored.mkdir(parents=True)
    (restored/'model.safetensors').write_bytes(b'dense copy')
    run = root/'.work/week05-official/compression10-test123'
    env = run/'evaluator/.venv'; (env/'bin').mkdir(parents=True)
    (env/'pyvenv.cfg').write_text('home=/usr/bin\n')
    outside = root/'external-python'; outside.write_bytes(b'do not delete')
    (env/'bin/python').symlink_to(outside)
    (run/'receipt.json').write_text('{"verified":true}')
    return run, outside


def test_week5_removes_copies_and_env_but_keeps_payloads_results_and_link_target(tmp_path):
    m = fixture(tmp_path); run, outside = week5_fixture(tmp_path, m)
    rows = m['week5_inventory'](tmp_path, verify=True)
    assert len(rows) == 3
    m['apply'](tmp_path, rows)
    assert outside.read_bytes() == b'do not delete'
    assert (run/'receipt.json').is_file()
    assert not (run/'evaluator/.venv').exists()
    assert (tmp_path/'checkpoints/week05-staging/a_long_kd/model.safetensors').is_file()
    assert (tmp_path/'checkpoints/week05-budget/b_budget_protect_down/model.safetensors').is_file()
    assert (tmp_path/'checkpoints/r18/adapters/b_postq_jsd_r8/adapter_model.safetensors').is_file()


def test_week5_missing_package_or_arbitrary_env_path_is_rejected(tmp_path):
    m = fixture(tmp_path); week5_fixture(tmp_path, m)
    (tmp_path/'checkpoints/week05-budget/b_budget_protect_down/model.safetensors').unlink()
    with pytest.raises(ValueError, match='package/roundtrip missing'):
        m['week5_inventory'](tmp_path, verify=True)
    with pytest.raises(ValueError, match='Not a Week5 or Midsem scratch environment'):
        m['safe'](tmp_path, 'eai', environment=True)


@pytest.mark.parametrize('target', [10, 20, 40])
def test_midsem_env_cleanup_preserves_receipts_models_and_symlink_targets(tmp_path, target):
    m = fixture(tmp_path)
    run = tmp_path/f'.work/midsem-official/compression{target}-test123'
    env = run/'evaluator/.venv'
    (env/'bin').mkdir(parents=True)
    (env/'pyvenv.cfg').write_text('home=/usr/bin\n')
    outside = tmp_path/'python'; outside.write_bytes(b'keep')
    (env/'bin/python').symlink_to(outside)
    for name in ('receipt.json', 'evaluator/logs/run.log', 'evaluator/Week08.results.csv',
                 'evaluator/decoded/model.safetensors'):
        path = run/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'keep')
    rows = m['official_environments'](tmp_path, 'midsem')
    assert [r['path'] for r in rows] == [str(env.relative_to(tmp_path))]
    m['apply'](tmp_path, rows)
    assert not env.exists() and outside.read_bytes() == b'keep'
    for name in ('receipt.json', 'evaluator/logs/run.log', 'evaluator/Week08.results.csv',
                 'evaluator/decoded/model.safetensors'):
        assert (run/name).read_bytes() == b'keep'


def test_midsem_env_requires_real_venv_and_rejects_redirected_parent(tmp_path):
    m = fixture(tmp_path)
    parent = tmp_path/'.work/midsem-official'
    env = parent/'compression20-test123/evaluator/.venv'
    env.mkdir(parents=True)
    with pytest.raises(ValueError, match='pyvenv.cfg'):
        m['official_environments'](tmp_path, 'midsem')
    (env/'pyvenv.cfg').write_text('home=/usr/bin\n')
    moved = tmp_path/'keep'; parent.rename(moved)
    parent.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink or redirected'):
        m['official_environments'](tmp_path, 'midsem')


def test_week5_environment_root_symlink_is_rejected(tmp_path):
    m = fixture(tmp_path); run, _ = week5_fixture(tmp_path, m)
    env = run/'evaluator/.venv'
    moved = tmp_path/'retained-environment'
    env.rename(moved)
    env.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink or redirected path'):
        m['week5_inventory'](tmp_path, verify=True)
    assert (moved/'pyvenv.cfg').exists()


def test_week5_official_parent_symlink_is_rejected(tmp_path):
    m = fixture(tmp_path); week5_fixture(tmp_path, m)
    parent = tmp_path/'.work/week05-official'
    moved = tmp_path/'retained-official'
    parent.rename(moved)
    parent.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink or redirected path'):
        m['week5_inventory'](tmp_path, verify=True)
