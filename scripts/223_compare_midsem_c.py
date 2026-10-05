#!/usr/bin/env python3
"""Compare rebuilt C against the frozen Week2 model on the same TA-style main.

This is a local scientific comparison, not official eval.sh certification.
One physical GPU, two sequential560-question runs; no new calibration/search.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    selected=json.loads((ROOT/'submissions/midsem/selection.json').read_text())['40']
    if selected['candidate'] != 'c_seed1501_raw':
        raise SystemExit('C selection is now the exact Week2 model; no comparison is needed. Use scripts/219_prepare_midsem.py 40, then upload and scripts/222_verify_midsem_eval.py 40 GPU.')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpu',type=int);a=p.parse_args()
    if a.gpu<0:p.error('Use a nonnegative physical GPU ID')
    os.chdir(ROOT)
    import torch
    from eaimath.week5_container import file_sha,write_container
    from eaimath.week5_restore import reconstruct
    torch.set_num_threads(8)
    original=ROOT/'checkpoints/r18/artifacts/c_nested_tail.pt'
    if file_sha(original)!='fce48abc65e13f86308f6886417c640fb72ea6b48389818b75574221f5717dd0':
        raise ValueError('Week2 control artifact changed')
    prepared=json.loads((ROOT/'experiments/midsem/runtime/prepared-40.json').read_text())
    candidate=ROOT/prepared['source']
    if file_sha(candidate)!=prepared['sha256']:raise ValueError('C candidate changed since preparation')
    packages=ROOT/'checkpoints/midsem/packages';control=packages/'c_week2_control'
    if not control.exists():
        pipeline=module(ROOT/'submissions/midsem/compression/pipeline.py','midsem_pipeline')
        prep=module(ROOT/'scripts/183_prepare_week5_candidates.py','prep')
        payload=pipeline.adaptive_payload(torch.load(original,map_location='cpu',weights_only=True))
        with tempfile.TemporaryDirectory(prefix='.control-',dir=packages) as tmp:
            write_container(payload,prep.runtime_assets(ROOT/'checkpoints/r14_qwen3.5_short2500'),
                            Path(tmp)/'ready',target=40,candidate='c_week2_control')
            os.rename(Path(tmp)/'ready',control)
        del payload
    examples=ROOT/'data/r43/main.jsonl'
    if not examples.is_file():raise FileNotFoundError(examples)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             VLLM_ENABLE_V1_MULTIPROCESSING='0',PYTHONUNBUFFERED='1')
    evidence=ROOT/'experiments/midsem/runtime/c-comparison';evidence.mkdir(parents=True,exist_ok=True)
    for name,package in (('r16_candidate',candidate.parent),('week2_control',control)):
        restored=ROOT/'checkpoints/midsem/restores'/name;receipt=restored/'restore-receipt.json'
        if not restored.exists():
            restored.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.restoring-',dir=restored.parent) as tmp:
                r=reconstruct(package,Path(tmp)/'ready')
                (Path(tmp)/'ready/restore-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
                os.rename(Path(tmp)/'ready',restored)
        if json.loads(receipt.read_text())['compressed_sha256']!=file_sha(package/'model.safetensors'):
            raise ValueError('Restore/package identity mismatch')
        print(f'[Midsem C] {name}:560 main questions; physical GPU {a.gpu}; see {evidence/name}',flush=True)
        subprocess.run([sys.executable,'scripts/188_eval_week5_budget.py','--model',str(restored),
            '--examples',str(examples),'--output',str(evidence/name),'--shard','0','--shards','1'],env=env,check=True)
    rows={name:[json.loads(line) for line in (evidence/name/'generations.jsonl').read_text().splitlines() if line.strip()]
          for name in ('r16_candidate','week2_control')}
    expected={json.loads(line)['example_id'] for line in examples.read_text().splitlines() if line.strip()}
    indexed={name:{r['example_id']:r for r in values} for name,values in rows.items()}
    if len(expected)!=560 or any(len(values)!=560 for values in rows.values()) or any(set(v)!=expected for v in indexed.values()):
        raise ValueError('Incomplete/duplicate comparison')
    candidate_only=sum(indexed['r16_candidate'][k]['correct'] and not indexed['week2_control'][k]['correct'] for k in expected)
    control_only=sum(indexed['week2_control'][k]['correct'] and not indexed['r16_candidate'][k]['correct'] for k in expected)
    report=dict(results={name:dict(correct=sum(r['correct'] for r in values),n=len(values),
                    accuracy=sum(r['correct'] for r in values)/len(values)) for name,values in rows.items()},
        candidate_only=candidate_only,week2_only=control_only,candidate_sha256=prepared['sha256'],
        examples_sha256=file_sha(examples),status='LOCAL_COMPARISON_ONLY; review before selecting C; no upload/form')
    (evidence/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
