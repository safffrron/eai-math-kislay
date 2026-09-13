import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def test_exported_package(tmp_path):
    root=Path(__file__).parents[1]
    package=tmp_path/'Submission01'
    subprocess.run([sys.executable,str(root/'scripts/189_prepare_week5_submission.py'),'--output',str(package)],check=True)
    for name in ('compress.py','decompress.py'):
        result=subprocess.run([sys.executable,str(package/name),'--help'],cwd=tmp_path,capture_output=True,text=True,check=True)
        assert '--model_name' in result.stdout and '--checkpoint_path' in result.stdout and '--output_path' in result.stdout
    assert (package/'compression/vendor/eaimath/frontier38.py').is_file()
    assert (package/'compression/training/170_train_round39_a.py').is_file()
    manifest=json.loads((package/'source-manifest.json').read_text())
    assert manifest['expected_checkpoint_bytes']==847371973
    import hashlib
    for name,expected in manifest['files'].items():
        assert hashlib.sha256((package/name).read_bytes()).hexdigest()==expected
    result=subprocess.run([sys.executable,'-c',
        'from decompression.restore import reconstruct; from compression.pipeline import load_script; '
        'import sys; sys.path.insert(0,"compression/vendor"); '
        '[load_script(x) for x in ("09_brevity_sft","162_learn_round38_a","170_train_round39_a")]'],
        cwd=package,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_upload_lfs_field_helper():
    from types import SimpleNamespace
    path=Path(__file__).parents[1]/'scripts/190_upload_week5_hf.py'
    spec=importlib.util.spec_from_file_location('upload_week5',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.field({'sha256':'x'},'sha256')=='x'
    assert module.field(SimpleNamespace(sha256='y'),'sha256')=='y'
    assert module.BYTES<864000000 and 'Compression10' in module.REPO
    assert module.B_BYTES==1709568267 and module.B_BYTES<1728000000


def test_exported_budget_package(tmp_path):
    root=Path(__file__).parents[1];package=tmp_path/'B'
    subprocess.run([sys.executable,str(root/'scripts/189_prepare_week5_submission.py'),
                    '--target','20','--output',str(package)],check=True)
    for name in ('compress.py','decompress.py'):
        result=subprocess.run([sys.executable,str(package/name),'--help'],capture_output=True,text=True,check=True)
        assert '--checkpoint_path' in result.stdout
    manifest=json.loads((package/'source-manifest.json').read_text())
    assert manifest['expected_checkpoint_bytes']==1709568267
    selection=json.loads((package/'compression/selection.json').read_text())['selected']
    assert len(set(selection))==51 and all('.down_proj.' not in name for name in selection)
    result=subprocess.run([sys.executable,'-c',
        'from decompression.restore import reconstruct; from compression.pipeline import load_script; '
        'import sys; sys.path.insert(0,"compression/vendor"); '
        '[load_script(x) for x in ("09_brevity_sft","07_make_checkpoint","10_build_gptq","14_pack_submission","140_build_round35")]'],
        cwd=package,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    source=(package/'compression/training/140_build_round35.py').read_text()
    assert 'CALIBRATION.read_text()' in source
    assert 'Path("data/r35/gold.jsonl").read_text()' not in source
