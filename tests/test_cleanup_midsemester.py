import json
import runpy
from pathlib import Path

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
