import importlib.util
import json
from pathlib import Path

import pytest
import torch
from eaimath.week5_container import write_container


def fixture(root, monkeypatch):
    spec=importlib.util.spec_from_file_location('cleanup44','scripts/228_cleanup_postmidterm.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.PARENTS={'a':Path('checkpoints/r43/packages/a_hidden/model.safetensors')}
    m.SOURCE=Path('checkpoints/r14_qwen3.5_short2500')
    source=root/m.SOURCE;source.mkdir(parents=True);(source/'model.safetensors').write_bytes(b'keep source')
    payload={'entries':{'weight':{'kind':'raw','data':torch.ones(3,4)}}}
    keep=root/m.PARENTS['a'].parent
    report=write_container(payload,{},keep,target=10,candidate='a_hidden')
    old=root/'checkpoints/r41/packages/a_hidden8'
    write_container(payload,{},old,target=10,candidate='a_hidden8')
    selection=root/'submissions/midsem/selection.json';selection.parent.mkdir(parents=True)
    selection.write_text(json.dumps({'10':report}))
    monkeypatch.setattr(m.helpers,'reports',lambda root,n:[])
    return m,payload


def test_duplicate_removed_only_when_payload_equal_and_finalists_kept(tmp_path,monkeypatch):
    m,_=fixture(tmp_path,monkeypatch)
    rows,notes=m.inventory(tmp_path,verify=True)
    assert not notes and len(rows)==1 and rows[0]['replacement']==str(m.PARENTS['a'])
    m.helpers.apply(tmp_path,rows,retention='Test finalist retained',recovery_note='Test exact replacement retained')
    assert (tmp_path/m.PARENTS['a']).is_file()
    assert not (tmp_path/'checkpoints/r41/packages/a_hidden8/model.safetensors').exists()
    assert (tmp_path/m.SOURCE/'model.safetensors').is_file()


def test_nonidentical_package_is_not_discarded_and_rejected_is_opt_in(tmp_path,monkeypatch):
    m,_=fixture(tmp_path,monkeypatch)
    m.DUPLICATES={'r41/packages/a_hidden8':'r43/packages/a_hidden'}
    import eaimath.week5_container as codec
    actual=codec.assert_exact
    monkeypatch.setattr(codec,'assert_exact',lambda *args:(_ for _ in ()).throw(ValueError('different')))
    rejected=tmp_path/'checkpoints/r40/artifacts/a_block_qat.pt';rejected.parent.mkdir(parents=True);rejected.write_bytes(b'loser')
    r44=tmp_path/'checkpoints/r44/packages/new/model.safetensors';r44.parent.mkdir(parents=True);r44.write_bytes(b'new')
    rows,notes=m.inventory(tmp_path,verify=True)
    assert rows==[] and 'nonidentical' in notes[0]
    rows,_=m.inventory(tmp_path,verify=True,drop_rejected=True)
    assert [r['path'] for r in rows]==['checkpoints/r40/artifacts/a_block_qat.pt']
    assert r44.is_file()
    monkeypatch.setattr(codec,'assert_exact',actual)
    (tmp_path/m.PARENTS['a']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='finalist hash'):m.inventory(tmp_path,verify=True,drop_rejected=True)
    assert rejected.exists()


def test_raw_replacement_follows_duplicate_chain(tmp_path,monkeypatch):
    m,_=fixture(tmp_path,monkeypatch)
    raw=tmp_path/'checkpoints/r34/artifacts/source.ptz';raw.parent.mkdir(parents=True);raw.write_bytes(b'raw')
    package=tmp_path/'checkpoints/r41/packages/a_hidden8/model.safetensors'
    report=dict(candidate='a_hidden8',source=str(raw.relative_to(tmp_path)),exact_roundtrip=True,
                source_sha256=m.helpers.sha(raw),sha256=m.helpers.sha(package),physical_bytes=package.stat().st_size)
    monkeypatch.setattr(m.helpers,'reports',lambda root,n:[report] if n==41 else [])
    rows,_=m.inventory(tmp_path,verify=True)
    assert len(rows)==2 and all(r['replacement']==str(m.PARENTS['a']) for r in rows)
    assert all('discarded' not in r['reason'] for r in rows)


def test_symlink_candidate_aborts(tmp_path,monkeypatch):
    m,_=fixture(tmp_path,monkeypatch)
    path=tmp_path/'checkpoints/r40/artifacts/a_block_qat.pt';path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path/m.PARENTS['a'])
    with pytest.raises(ValueError,match='Symlink'):m.inventory(tmp_path,verify=True,drop_rejected=True)
    assert (tmp_path/m.PARENTS['a']).exists()
