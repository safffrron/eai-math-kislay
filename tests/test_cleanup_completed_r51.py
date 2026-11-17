import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('cleanup_r51', Path(__file__).parents[1] / 'scripts/289_cleanup_completed_r51.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    candidates = {}
    names = [f'{band}_test{i:02d}_s32' for band in 'ab' for i in range(12)]
    names += [m.MANDATORY, 'a_aqlm', 'b_block1']
    for i, name in enumerate(names):
        folder = root / 'checkpoints/r51/packages' / name
        folder.mkdir(parents=True)
        model = folder / 'model.safetensors'
        model.write_bytes(name.encode())
        recipe = dict(trajectory=name.removesuffix('_s32'), step=32) if name.endswith('_s32') else {}
        build = dict(candidate=name, status='SIZE_PASS', exact_roundtrip=True, physical_bytes=model.stat().st_size,
                     charged_directory_bytes=1000+i, sha256=m.h.sha(model), recipe=recipe)
        write(folder / 'r51-build.json', build)
        # All scores matched seed5101; other seeds must not affect retention.
        candidates[name] = dict(build=build, panels=dict(hmmt_dev_s5101=dict(n=63, correct=i % 12),
                                                        hmmt_dev_s5102=dict(n=63, correct=63)))
    evidence = dict(status='COMPLETE', candidates=candidates, nomination=dict(selected=['a_test00_s32']))
    write(root / m.ROUND / 'reviewed-evidence.json', evidence)
    write(root / m.ROUND / 'runtime/evidence.json', evidence)
    write(root / 'data/r51/parents.json', dict(a_parent=dict(path='checkpoints/r44/packages/a_offline_jsd_p2')))
    for rel, child in (('learning', 'b_test01'), ('additive', 'a_aqlm'), ('blocks', 'b_block1')):
        path = root / 'checkpoints/r51' / rel / child
        write(path / 'contract.json', dict(steps=[32]))
        (path / 'resume.pt').write_bytes(b'state')
    for rel in ('checkpoints/r52/learning/saved.pt', 'checkpoints/r49/packages/b_qtip_out4/model.safetensors',
                'submissions/frozen.txt', 'data/r51/train.jsonl', '.work/r51/vendor/core.py'):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'untouched')
    return evidence


def test_default_only_scratch_and_dry_run_does_not_mutate(tmp_path):
    fixture(tmp_path)
    rows, keep = m.inventory(tmp_path, verify=True)
    assert {r['path'] for r in rows} == set(m.SCRATCH)
    assert not (tmp_path / '.work/retention').exists()
    m.h.apply(tmp_path, rows)
    assert len(list((tmp_path / 'checkpoints/r51/packages').glob('*/model.safetensors'))) == 27
    assert (tmp_path / '.work/r51/vendor/core.py').read_bytes() == b'untouched'
    assert list((tmp_path / '.work/retention').glob('*/metadata/checkpoints/r51/learning/*/contract.json'))
    assert m.inventory(tmp_path, verify=True)[0] == []


def test_opt_in_preserves_top10_finalists_bound_inputs_and_metadata(tmp_path):
    fixture(tmp_path)
    protected = 'checkpoints/r51/packages/b_test00_s32'
    write(tmp_path / 'data/r52/parents.json', dict(extra=dict(path=str(tmp_path / protected))))
    rows, keep = m.inventory(tmp_path, prune=True, verify=True)
    assert m.MANDATORY in keep and 'a_test00_s32' in keep and 'b_test00_s32' in keep
    assert sum(n.startswith('a_') for n in keep) >= 10
    assert sum(n.startswith('b_') for n in keep) >= 10
    assert any(r['path'].endswith('model.safetensors') for r in rows)
    m.h.apply(tmp_path, rows)
    assert m.inventory(tmp_path, prune=True, verify=True)[0] == []
    assert (tmp_path / protected / 'model.safetensors').is_file()
    assert (tmp_path / 'checkpoints/r52/learning/saved.pt').is_file()
    assert (tmp_path / 'checkpoints/r49/packages/b_qtip_out4/model.safetensors').is_file()
    assert (tmp_path / 'submissions/frozen.txt').is_file()
    assert (tmp_path / 'data/r51/train.jsonl').is_file()
    assert len(list((tmp_path / 'checkpoints/r51/packages').glob('*/r51-build.json'))) == 27
    assert not any(tmp_path / p in (tmp_path / r['path']).parents for r in rows for p in ('data', 'experiments', '.work'))


def test_actual_review_keeps_sparse32_and_confirmed_candidates():
    root = Path(__file__).parents[1]
    evidence = m.read(root / m.ROUND / 'reviewed-evidence.json')
    keep = m.retained_names(evidence)
    assert m.MANDATORY in keep
    assert set(evidence['nomination']['selected']) <= keep
    assert len([n for n in keep if n in evidence['candidates'] and evidence['candidates'][n].get('build')]) == 20
    removed = [v['build']['physical_bytes'] for n, v in evidence['candidates'].items() if v.get('build') and n not in keep]
    assert len(removed) == 44 and 50 < sum(removed) / 2**30 < 51


@pytest.mark.parametrize('change', ['partial', 'new_score', 'hash', 'missing', 'receipt'])
def test_drift_or_missing_kept_export_refused_before_deleting(tmp_path, change):
    evidence = fixture(tmp_path)
    model = tmp_path / 'checkpoints/r51/packages' / m.MANDATORY / 'model.safetensors'
    if change == 'partial':
        evidence['status'] = 'PARTIAL'
    elif change == 'new_score':
        evidence['candidates'][m.MANDATORY]['panels']['hmmt_dev_s5101']['correct'] = 62
    elif change == 'hash':
        model.write_bytes(b'x' * model.stat().st_size)
    elif change == 'missing':
        model.unlink()
    else:
        write(model.parent / 'r51-build.json', dict(sha256='bad'))
    write(tmp_path / m.ROUND / 'runtime/evidence.json', evidence)
    with pytest.raises(ValueError):
        m.inventory(tmp_path, prune=True, verify=True)
    assert (tmp_path / 'checkpoints/r51/learning/b_test01/resume.pt').is_file()


def test_scratch_bound_as_parent_or_unknown_work_is_refused(tmp_path):
    fixture(tmp_path)
    write(tmp_path / 'data/r52/parents.json', dict(special=dict(path='checkpoints/r51/learning/b_test01')))
    with pytest.raises(ValueError, match='protected'):
        m.inventory(tmp_path)
    (tmp_path / 'data/r52/parents.json').unlink()
    (tmp_path / 'checkpoints/r51/learning/new_unreviewed').mkdir()
    with pytest.raises(ValueError, match='no reviewed export'):
        m.inventory(tmp_path)


def test_symlink_cannot_escape_cleanup(tmp_path):
    fixture(tmp_path)
    outside = tmp_path / 'external'
    outside.write_bytes(b'keep')
    (tmp_path / 'checkpoints/r51/learning/b_test01/link').symlink_to(outside)
    with pytest.raises(ValueError, match='Symlink'):
        m.inventory(tmp_path, prune=True)
    assert outside.read_bytes() == b'keep'


def test_process_check_allows_other_projects_not_this_repo_or_unknown(tmp_path):
    output = ('1 0 python scripts/289_cleanup_completed_r51.py\n'
              '10 2 VLLM::EngineCore\n11 2 ray::PPOTrainer\n12 2 python3\n')
    cwd = lambda pid: tmp_path.parent / 'other-project'
    assert m.conflicting_workers(output, tmp_path, cwd, 1) == []
    assert len(m.conflicting_workers(output, tmp_path, lambda pid: tmp_path, 1)) == 3
    assert len(m.conflicting_workers(output, tmp_path, lambda pid: None, 1)) == 3
    for command in ('scripts/274_run_round51.py', 'scripts/286_run_round52.py',
                    '--model checkpoints/r51/packages/b_sparse30k_s32'):
        assert m.conflicting_workers('3 2 python ' + command, tmp_path, cwd, 1)
    def gone(pid):
        raise ProcessLookupError(pid)
    assert m.conflicting_workers(output, tmp_path, gone, 1) == []
