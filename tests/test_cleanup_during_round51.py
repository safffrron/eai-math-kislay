import importlib.util
import json
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('cleanup51',Path(__file__).parents[1]/'scripts/280_cleanup_completed_caches.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def fixture(root):
    write(root/'experiments/rounds/r50_stronger_teacher/runtime/evidence.json',dict(status='COMPLETE'))
    write(root/'data/r51/parents.json',dict(b_parent=dict(path='checkpoints/r49/packages/b_qtip_out4')))
    package=root/'checkpoints/r49/packages/b_qtip_out4/model.safetensors'
    package.parent.mkdir(parents=True);package.write_bytes(b'compressed')
    restore=root/'checkpoints/r50/restores/parent_b_parent'
    write(restore/'r48-restore.json',dict(source=dict(path=str(package),size=package.stat().st_size),sha256=m.h.sha(package)))
    (restore/'model.safetensors').write_bytes(b'expanded')
    pin=dict(repo='Qwen/Qwen3.5-9B',revision='a'*40)
    write(root/'data/r50/teacher-revision.json',pin)
    write(root/'checkpoints/r50/teacher/r50-download.json',pin)
    (root/'checkpoints/r50/teacher/model.safetensors').write_bytes(b'teacher')
    return package,restore


def test_only_caches_keep_every_live_input_and_model(tmp_path):
    package,restore=fixture(tmp_path)
    keep=tmp_path/'checkpoints/r51/learning/resume.pt';keep.parent.mkdir(parents=True);keep.write_bytes(b'state')
    rows=m.inventory(tmp_path,verify=True)
    assert {r['path'] for r in rows}==set(m.TARGETS)
    m.h.apply(tmp_path,rows)
    assert package.read_bytes()==b'compressed' and keep.read_bytes()==b'state'
    assert not restore.exists()
    assert (tmp_path/'data/r50/teacher-revision.json').exists()
    assert list((tmp_path/'.work/retention').glob('*/metadata/checkpoints/r50/teacher/r50-download.json'))
    assert m.inventory(tmp_path,verify=True)==[]


def test_bad_original_or_partial_round_aborts(tmp_path):
    package,_=fixture(tmp_path);package.write_bytes(b'XXXXXXXXXX')
    with pytest.raises(ValueError,match='hash'):m.inventory(tmp_path,verify=True)
    write(tmp_path/'experiments/rounds/r50_stronger_teacher/runtime/evidence.json',dict(status='PARTIAL'))
    with pytest.raises(ValueError,match='COMPLETE'):m.inventory(tmp_path)


def test_no_alias_or_live_parent_overlap(tmp_path):
    _,restore=fixture(tmp_path)
    write(tmp_path/'data/r51/parents.json',dict(b_parent=dict(path=str(restore))))
    with pytest.raises(ValueError,match='protected'):m.inventory(tmp_path)
    write(tmp_path/'data/r51/parents.json',dict(b_parent=dict(path='checkpoints/r49/packages/b_qtip_out4')))
    (restore/'link').symlink_to(tmp_path/'checkpoints/r51')
    with pytest.raises(ValueError,match='Symlink'):m.inventory(tmp_path)


def test_incomplete_restore_and_teacher_pin_refused(tmp_path):
    _,restore=fixture(tmp_path);(restore/'r48-restore.json').unlink()
    with pytest.raises(ValueError,match='incomplete'):m.inventory(tmp_path)
    (restore/'model.safetensors').unlink()
    restore.rmdir()
    write(tmp_path/'checkpoints/r50/teacher/r50-download.json',dict(repo='other'))
    with pytest.raises(ValueError,match='revision'):m.inventory(tmp_path)


def test_r51_continues_but_old_or_unknown_gpu_workers_refused():
    processes='10 1 python scripts/274_run_round51.py 3\n11 10 python scripts/273_eval_round51.py b_parent hmmt_dev\n12 11 VLLM::EngineCore\n'
    assert m.conflicting_workers(processes)==[]
    assert m.conflicting_workers(processes+'13 1 python scripts/266_teacher_round50.py\n')
    assert m.conflicting_workers(processes+'13 1 VLLM::EngineCore\n')
    assert m.conflicting_workers(processes+'13 10 python scripts/273_eval_round51.py --model checkpoints/r50/restores/parent_b_parent\n')
