import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('cleanup176',Path(__file__).parents[1]/'scripts/176_cleanup_completed_training.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_only_exact_intermediates_and_keep_small_metadata(tmp_path):
    for name in ('r34/restores','r38/learning','r38/artifacts','r38/adapters','r39/restores','r14_qwen3.5_short2500'):
        p=tmp_path/'checkpoints'/name
        p.mkdir(parents=True)
        (p/'test.pt').write_bytes(b'weights')
    (tmp_path/'checkpoints/r38/learning/progress.json').write_text('{"done":true}')
    rows=m.inventory(tmp_path)
    assert {str(p.relative_to(tmp_path/'checkpoints')) for p,_ in rows}=={'r34/restores','r38/learning'}
    receipt=tmp_path/'receipt'
    m.apply_cleanup(tmp_path,rows,receipt)
    assert (receipt/'metadata/r38/learning/progress.json').is_file()
    assert not (tmp_path/'checkpoints/r38/learning').exists()
    for name in ('r38/artifacts','r38/adapters','r39/restores','r14_qwen3.5_short2500'):
        assert (tmp_path/'checkpoints'/name/'test.pt').is_file()


def test_refuse_symlinked_ancestor(tmp_path):
    (tmp_path/'checkpoints').mkdir()
    outside=tmp_path/'elsewhere'
    (outside/'restores').mkdir(parents=True)
    (tmp_path/'checkpoints/r34').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError,match='symlinked ancestor'):
        m.inventory(tmp_path)


def test_missing_inputs_do_not_delete(tmp_path):
    target=tmp_path/'checkpoints/r38/learning'
    target.mkdir(parents=True)
    with pytest.raises(ValueError,match='incomplete'):
        m.validate_retained(tmp_path)
    assert target.is_dir()
