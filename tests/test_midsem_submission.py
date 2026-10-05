import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest
import torch

ROOT=Path(__file__).parents[1]


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


@pytest.mark.parametrize('target',[10,20,40])
def test_export_complete_and_offline_import(target,tmp_path):
    exporter=load(ROOT/'scripts/220_export_midsem_code.py','exporter')
    dest=exporter.export(target,tmp_path/'Submission01')
    config=tomllib.loads((dest/'pyproject.toml').read_text())
    assert config['project']['name']==f'cs6013-week08-compression{target}'
    assert 'auto-round==0.14.2' in config['project']['optional-dependencies']['quant']
    for entry in ('compress.py','decompress.py'):
        r=subprocess.run([sys.executable,str(dest/entry),'--help'],cwd=tmp_path,capture_output=True,text=True)
        assert r.returncode==0,r.stderr
        assert '--model_name' in r.stdout and '--checkpoint_path' in r.stdout
    import hashlib
    files=json.loads((dest/'source-manifest.json').read_text())['files']
    assert all(hashlib.sha256((dest/k).read_bytes()).hexdigest()==v for k,v in files.items())
    code=f'''import sys
sys.path.insert(0,{str(dest)!r})
from decompression.restore import reconstruct
from compression.pipeline import load_script
sys.path.insert(0,{str(dest/'compression/vendor')!r})
from eaimath.frontier39 import script
script('170_train_round39_a')
[load_script(n) for n in {exporter.TRAINING!r}]
'''
    r=subprocess.run([sys.executable,'-c',code],cwd=tmp_path,capture_output=True,text=True)
    assert r.returncode==0,r.stderr


def test_c_row_codec_preserves_old_decoder(tmp_path):
    from eaimath.pack import pack_tensor
    from eaimath.adaptive_artifact import _store_entry,unpack_block_adaptive_state
    from eaimath.week5_restore import decode_entry
    from eaimath.week5_container import write_container,read_container
    pipeline=load(ROOT/'submissions/midsem/compression/pipeline.py','pipeline')
    tensors={'selector':torch.tensor([4,8,4],dtype=torch.uint8)}
    x=torch.randn(6,8).bfloat16();groups={}
    for bits,ids in ((4,[0,1,4,5]),(8,[2,3])):
        entry=pack_tensor(x[ids],bits,group_size=8)
        groups[str(bits)]=dict(rows=len(ids),entry=_store_entry(entry,tensors,f'b{bits}'))
    raw=dict(format='eaimath-block-adaptive-c-v1',state_dict=tensors,aliases={},
             entries={'weight':dict(kind='adaptive_rows',shape=[6,8],block=2,selector_key='selector',groups=groups)})
    converted=pipeline.adaptive_payload(raw)
    expected=unpack_block_adaptive_state(raw)['weight']
    assert torch.equal(expected.view(torch.int16),decode_entry(converted['entries']['weight']).view(torch.int16))
    r=write_container(converted,{},tmp_path/'model',target=40,candidate='c',effort='fast')
    decoded,_,_=read_container(tmp_path/'model')
    assert r['exact_roundtrip'] and torch.equal(expected,decode_entry(decoded['entries']['weight']))
    bad=converted['entries']['weight'].copy();bad['groups']={'4':bad['groups']['4']}
    with pytest.raises(ValueError,match='Uncovered'):decode_entry(bad)


def test_selection_and_midsem_urls():
    selected=json.loads((ROOT/'submissions/midsem/selection.json').read_text())
    assert selected['10']['bytes']==847700737
    assert selected['20']['bytes']==1715523380
    verify=load(ROOT/'scripts/222_verify_midsem_eval.py','verify')
    assert '/25M2111/Week08/Compression_40/Submission01' in verify.urls(40)[0]
    assert '25M2111-Week08-Compression10-Submission01' in verify.urls(10)[1]
    assert not hasattr(verify, 'adapt_midsem_names')
    c=selected['40']
    assert c['candidate']=='c_r18_tail'
    assert c['original_bytes']==3359426040
    assert c['original_sha256']=='fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0'


def test_c_reproduction_uses_nested_tail_recipe(monkeypatch,tmp_path):
    pipeline=load(ROOT/'submissions/midsem/compression/pipeline.py','c_pipeline')
    calls=[]
    monkeypatch.setattr(pipeline,'load_script',lambda name:name)
    monkeypatch.setattr(pipeline,'invoke',lambda module,argv:calls.append((module,argv)))
    monkeypatch.setattr(torch,'load',lambda *a,**k:{'test':True})
    pipeline.train_c(tmp_path/'source',tmp_path/'data',tmp_path/'work','cuda:0')
    assert [m for m,_ in calls]==['30_capture_sensitivity','33_build_block_adaptive_c',
        '51_capture_fisher_sensitivity','33_build_block_adaptive_c','36_pack_block_adaptive_c']
    base=calls[1][1];tail=calls[2][1];nested=calls[3][1]
    assert base[base.index('--budget')+1]==3350000000
    assert tail[tail.index('--seed')+1]==1801 and tail[tail.index('--tail-tokens')+1]==128
    assert nested[nested.index('--budget')+1]==3359000000
    assert nested[nested.index('--base-allocation')+1]==tmp_path/'work/base-allocation/block_adaptive_report.json'


def test_c_prepare_is_repackage_not_retraining():
    source=(ROOT/'scripts/219_prepare_midsem.py').read_text()
    assert "'--learned_artifact', str(original)" in source
    assert "CUDA_VISIBLE_DEVICES=''" in source
    assert "'--calibration_dir'" not in source and "'--work_dir'" not in source
