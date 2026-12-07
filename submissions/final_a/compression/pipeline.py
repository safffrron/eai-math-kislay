import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import torch
from safetensors.torch import load_file
from decompression.week5_container import file_sha, read_container, write_container
from decompression.week5_restore import reconstruct

HERE=Path(__file__).resolve().parent
PARENT='53291b40e522f6d4b4dd8f646a310049939cdb30c8ff0025712215c6dcba9105'

def compress(parent,out,teacher=None):
    if file_sha(parent/'model.safetensors')!=PARENT:
        raise ValueError('Expected the published Week08 Compression10 Submission01 parent.')
    if out==parent or parent in out.parents or out in parent.parents or (out.exists() and any(out.iterdir())):
        raise ValueError('Choose a separate, empty output directory.')
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if teacher is None:
        raw,assets,_=read_container(parent,workers=4)
        entries=raw.get('entries') or raw['state_dict']
        factors=load_file(str(HERE/'fitted.safetensors'))
        keys={k.rsplit('.',1)[0] for k in factors}
        if not keys or set(factors)!={k+'.'+d for k in keys for d in ('left','right')}:raise ValueError('Invalid fitted factors')
        for k in keys:
            entries[k]=dict(kind='centroid_residual',base=entries[k],left=factors[k+'.left'],right=factors[k+'.right'])
        report=write_container(raw,assets,out,target=10,candidate='a_offline_jsd_p2')
        if report['status']!='SIZE_PASS':raise ValueError('Size limit exceeded')
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        w=Path(t)
        def link(dest,src):
            dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(src,target_is_directory=True)
        link(w/'checkpoints/r43/packages/a_hidden',parent)
        link(w/'checkpoints/r14_qwen3.5_short2500',teacher)
        data=w/'data/r44';data.mkdir(parents=True)
        for name in ('manifest.json','offline.jsonl','validation.jsonl'):
            with gzip.open(HERE/'calibration'/(name+'.gz'),'rb') as src,(data/name).open('xb') as dst:shutil.copyfileobj(src,dst)
        reconstruct(parent,w/'checkpoints/r44/restores/a',expected_target=10,decode_workers=4)
        env=dict(os.environ,PYTHONPATH=str(HERE/'src'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
        for phase in (1,2):
            subprocess.run([sys.executable,str(HERE/'train44.py'),'train','a_offline_jsd',str(phase)],env=env,cwd=w,check=True)
        subprocess.run([sys.executable,str(HERE/'train44.py'),'package','a_offline_jsd','2'],env=env,cwd=w,check=True)
        out.mkdir(exist_ok=True)
        shutil.copyfile(w/'checkpoints/r44/packages/a_offline_jsd_p2/model.safetensors',out/'model.safetensors')
