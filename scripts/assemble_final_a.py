"""Build only the authorized Final A source tree in a new private staging folder."""
from pathlib import Path
import gzip,shutil,subprocess,sys
import torch
from safetensors.torch import save_file

def build(repo,template,dest):
    dest.mkdir(parents=True,exist_ok=False)
    staged=repo/'.work/final-private/rehearsal.d9g425ZB/entries/Compression_10'
    shutil.copytree(staged/'Submission01',dest,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(template,dest,dirs_exist_ok=True)
    b=repo/'.work/final-private/encoder-drafts/Compression_20/Submission01'
    (dest/'pyproject.toml').write_text((b/'pyproject.toml').read_text().replace('compression20','compression10'))
    (dest/'uv.lock').write_text((b/'uv.lock').read_text().replace('cs6013-final-compression20','cs6013-final-compression10'))
    c=dest/'compression';src=c/'src/eaimath';src.mkdir(parents=True)
    def archive(p):return subprocess.check_output(['git','show','298a9c5455571aba7882b95fdfc51e1457af2a1f:'+p],cwd=repo)
    for n in ('frontier38','frontier44','model'):
        (src/(n+'.py')).write_bytes(archive('src/eaimath/'+n+'.py'))
    shutil.copytree(dest/'decompression',src,dirs_exist_ok=True)
    (c/'train44.py').write_bytes(archive('scripts/225_train_round44.py'))
    data=c/'calibration';data.mkdir()
    for n in ('offline.jsonl','validation.jsonl','manifest.json'):
        with (repo/'data/r44'/n).open('rb') as i,(data/(n+'.gz')).open('xb') as o:
            with gzip.GzipFile(fileobj=o,mode='wb',mtime=0) as z:shutil.copyfileobj(i,z)
    sys.path.insert(0,str(dest))
    from decompression.week5_container import read_container,file_sha
    assert file_sha(staged/'hf/model.safetensors')=='86aed58da1cbcdc6c800780390a02c3f26c755464728bb04702c09871ad781ee'
    torch.set_num_threads(4)
    payload,_,_=read_container(staged/'hf',workers=4)
    entries=payload.get('entries') or payload['state_dict']
    factors={k+'.'+d:e[d].clone().contiguous() for k,e in entries.items() if e['kind']=='centroid_residual' for d in ('left','right')}
    assert factors and all(x.dtype==torch.bfloat16 and x.ndim==2 for x in factors.values())
    save_file(factors,str(c/'fitted.safetensors'))
    print('Fitted factors:',len(factors),'bytes:',(c/'fitted.safetensors').stat().st_size)
if __name__=='__main__':build(*[Path(x).resolve() for x in sys.argv[1:]])
