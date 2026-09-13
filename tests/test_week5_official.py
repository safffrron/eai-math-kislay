import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tomllib
import pytest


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


def test_cuda_source_changes_no_evaluator_or_sampling(tmp_path):
    m=module();course=tmp_path/'evaluator';course.mkdir()
    original='[project]\nname="test"\ndependencies=["vllm==0.22.0"]\n[tool.uv.sources]\ntorch={index="cu129"}\n'
    (course/'pyproject.toml').write_text(original)
    (course/'eval.sh').write_text('official script unchanged\n')
    result=m.pin_cuda_wheel(course)
    parsed=tomllib.loads((course/'pyproject.toml').read_text())
    assert parsed['project']['dependencies']==['vllm==0.22.0']
    assert parsed['tool']['uv']['sources']['vllm']=={'url':m.VLLM_CU129}
    assert parsed['tool']['uv']['sources']['torch']=={'index':'cu129'}
    assert (course/'eval.sh').read_text()=='official script unchanged\n'
    assert result['official_pyproject_sha256']!=result['local_pyproject_sha256']
    (course/'pyproject.toml').write_text('[project]\nname="unexpected"')
    with pytest.raises(ValueError,match='Unexpected'):m.pin_cuda_wheel(course)


def test_server_import_preflight_uses_only_course_environment(tmp_path,monkeypatch):
    m=module();calls=[];course=tmp_path/'evaluator';course.mkdir()
    def run(argv,**kwargs):
        calls.append((argv,kwargs))
        return subprocess.CompletedProcess(argv,0)
    monkeypatch.setattr(m.subprocess,'run',run)
    m.check_runtime(course,{'CUDA_VISIBLE_DEVICES':'1'})
    assert calls[0][0]==['uv','sync','--extra','cuda129']
    assert calls[1][0][0]==str(course/'.venv/bin/python')
    assert 'import vllm._C' in calls[1][0][2]
    assert 'api_server' in calls[1][0][2]
    assert calls[1][1]['env']=={'CUDA_VISIBLE_DEVICES':'1'}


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
