import csv
import importlib.util
from pathlib import Path
import subprocess
import sys


def module():
    path=Path(__file__).parents[1]/'scripts/192_verify_week5_eval.py'
    spec=importlib.util.spec_from_file_location('week5_official',path)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
    return loaded


def test_help():
    result=subprocess.run([sys.executable,module().__file__,'--help'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '90%' in result.stdout


def test_environment_does_not_inherit_research_policy(monkeypatch):
    for name in ('HF_HUB_OFFLINE','CONFIG','DATASET','WORK_ROOT','SLACK_WEBHOOK_URL',
                 'UV_PROJECT_ENVIRONMENT','PYTHONPATH'):
        monkeypatch.setenv(name,'unwanted')
    env=module().evaluation_env(3,'not-a-real-token')
    assert env['CUDA_VISIBLE_DEVICES']=='3'
    assert env['MAX_NEW_TOKENS']=='32000'
    assert env['VLLM_GPU_MEMORY_UTILIZATION']=='0.90'
    assert env['GITHUB_TOKEN']=='not-a-real-token'
    assert not any(k in env for k in ('HF_HUB_OFFLINE','CONFIG','DATASET','WORK_ROOT',
                                     'SLACK_WEBHOOK_URL','UV_PROJECT_ENVIRONMENT','PYTHONPATH'))


def test_official_success_requires_complete_correct_bucket(tmp_path):
    m=module();path=tmp_path/'result.csv'
    assert not m.read_result(path,20)['verified']
    gh,hf=m.urls(20)
    row=dict(status='ok',roll='25M2111',num_examples='30',size_frac='.197568',github_url=gh,huggingface_url=hf)
    def write():
        with path.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    write();assert m.read_result(path,20)['verified']
    row['size_frac']='.2001';write();assert not m.read_result(path,20)['verified']
    row['size_frac']='.197568';row['status']='fail';write();assert not m.read_result(path,20)['verified']
    row['status']='ok';row['num_examples']='0';write();assert not m.read_result(path,20)['verified']
    row['num_examples']='30';row['size_frac']='nan';write();assert not m.read_result(path,20)['verified']
    row['size_frac']='.197568';row['github_url']='different';write();assert not m.read_result(path,20)['verified']
