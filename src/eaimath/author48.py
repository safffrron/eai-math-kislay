"""Attributed Qwen3.5 author checkpoints: exact text-code preservation, no retraining.

Decoding follows compressed-tensors' NVFP4 and signed INT4 semantics. Dropping
vision/MTP is our text-only packaging adaptation, not an author performance claim.
"""
import fcntl
import json
import os
from pathlib import Path
import tempfile
import torch
from safetensors import safe_open
from . import frontier48 as f


def decode(entry):
    p=entry['packed'];m,n=entry['shape']
    if entry['kind']=='r48_nvfp4':
        ids=torch.stack((p&15,p>>4),-1).reshape(m,n).long()
        lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.bfloat16)
        q=lut[ids]
        # CT converts E4M3 to output BF16, then divides by global FP32 scale.
        scale=entry['scale_bytes'].view(torch.float8_e4m3fn).bfloat16()/entry['global_scale']
    elif entry['kind']=='r48_ct_int4':
        shifts=torch.arange(0,32,4,dtype=torch.int32)
        q=((p[...,None]>>shifts)&15).reshape(m,-1)[:,:n].to(torch.int8)-8
        scale=entry['scale']
    else:raise ValueError(entry['kind'])
    out=q.reshape(m,-1,entry['group']).to(scale.dtype)*scale[:,:,None]
    return out.reshape(m,n).bfloat16()


def download(name):
    from huggingface_hub import snapshot_download
    info=f.EXTERNAL[name];path=f.ROOT/'downloads'/name
    # Pinned public weights; no remote Python, no dependency installation.
    return Path(snapshot_download(info['repo'],revision=info['revision'],local_dir=path,
        allow_patterns=['*.safetensors','*.json','*.txt','*.jinja','LICENSE','README.md'],
        ignore_patterns=['.eval_results/*']))


def package(name):
    from .pack import pack_tensor
    from .week5_container import write_container
    dest=f.ROOT/'packages'/(name+'_c');receipt=f.EVIDENCE/('build_'+name+'_c.json')
    locks=f.ROOT/'locks';locks.mkdir(parents=True,exist_ok=True)
    with (locks/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists():
            if not receipt.exists():raise ValueError('Author package without receipt')
            if json.loads(receipt.read_text())['source']!=f.EXTERNAL[name]:raise ValueError('Author pin changed')
            return dest
        source=download(name);entries={};consumed=set();quantized=0
        config=json.loads((source/'config.json').read_text());qc=config.pop('quantization_config')
        group=qc['config_groups']['group_0']['weights']['group_size']
        codec=f.EXTERNAL[name]['codec']
        expected='nvfp4-pack-quantized' if codec=='nvfp4' else 'pack-quantized'
        if qc['format']!=expected:raise ValueError('Author format changed')
        # These two pinned author checkpoints use a single safetensors file.
        with safe_open(source/'model.safetensors',framework='pt',device='cpu') as sf:
            keys=set(sf.keys())
            for key in sorted(keys):
                if not key.endswith('.weight_packed') or f.tensor_role(key.replace('.weight_packed','.weight'))=='excluded':continue
                stem=key[:-len('.weight_packed')];p=sf.get_tensor(key);s=sf.get_tensor(stem+'.weight_scale')
                consumed|={key,stem+'.weight_scale'}
                if codec=='nvfp4':
                    g=sf.get_tensor(stem+'.weight_global_scale');consumed.add(stem+'.weight_global_scale')
                    if p.dtype!=torch.uint8 or s.dtype!=torch.float8_e4m3fn or group!=16:raise ValueError('Unexpected NVFP4 layout')
                    e=dict(kind='r48_nvfp4',packed=p,scale_bytes=s.view(torch.uint8),global_scale=g,
                           shape=[p.shape[0],p.shape[1]*2],group=16)
                else:
                    shape=sf.get_tensor(stem+'.weight_shape').tolist();consumed.add(stem+'.weight_shape')
                    if p.dtype!=torch.int32 or group!=32 or not qc['config_groups']['group_0']['weights']['symmetric']:
                        raise ValueError('Unexpected symmetric INT4 layout')
                    e=dict(kind='r48_ct_int4',packed=p,scale=s,shape=shape,group=32)
                if f.tensor_role(stem+'.weight') not in ('mlp','gdn','attention'):raise ValueError('Unexpected author quantization scope: '+stem)
                if not torch.isfinite(decode(e)).all():raise ValueError('Nonfinite author decode '+stem)
                entries[stem+'.weight']=e;quantized+=1
            for key in sorted(keys-consumed):
                if f.tensor_role(key)=='excluded':continue
                if not key.endswith(('.weight','.bias','.A_log','.dt_bias')):raise ValueError('Unaccounted author parameter: '+key)
                entries[key]=pack_tensor(sf.get_tensor(key),bits=16,group_size=128)
        if quantized!=200:raise ValueError(f'Author coverage {quantized}/200')
        aliases={}
        if config.get('tie_word_embeddings',False):
            embed='model.language_model.embed_tokens.weight'
            if 'lm_head.weight' in entries:
                from .week5_restore import decode_entry
                if not torch.equal(decode_entry(entries['lm_head.weight']),decode_entry(entries[embed])):raise ValueError('False author embedding tie')
                del entries['lm_head.weight']
            aliases['lm_head.weight']=embed
        # Local runtime assets; remove only the now-decoded quantization configuration.
        names=('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json',
               'vocab.json','merges.txt','generation_config.json','chat_template.jinja',
               'preprocessor_config.json','processor_config.json','video_preprocessor_config.json')
        assets={n:(source/n).read_bytes() for n in names if (source/n).is_file()}
        assets['config.json']=json.dumps(config,indent=2).encode()
        payload=dict(entries=entries,aliases=aliases,author=f.EXTERNAL[name],original_quantization_config=qc)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.author-',dir=dest.parent) as tmp:
            ready=Path(tmp)/'ready'
            report=write_container(payload,assets,ready,target=40,candidate=name+'_c',effort='fast')
            report.update(source=f.EXTERNAL[name],source_weight_sha256=f.sha(source/'model.safetensors'),
                projections=quantized,attribution='External author-trained model; our exact text-only container. No own training/novelty claim.')
            f.atomic_json(receipt,report);os.rename(ready,dest)
        return dest


def restored_source(name):
    pkg=package(name);dest=f.ROOT/'sources'/name
    locks=f.ROOT/'locks';locks.mkdir(parents=True,exist_ok=True)
    with (locks/(name+'-source.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        identity=dict(source=f.EXTERNAL[name],package_sha256=json.loads((f.EVIDENCE/('build_'+name+'_c.json')).read_text())['sha256'])
        marker=dest/'r48-author-source.json'
        if marker.exists():
            if json.loads(marker.read_text())!=identity:raise ValueError('Author source changed')
            return dest
        if dest.exists():raise ValueError('Incomplete author source '+str(dest))
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.author-source-',dir=dest.parent) as tmp:
            ready=Path(tmp)/'ready';f.restore(pkg,ready,allow_oversized_research=True)
            f.atomic_json(ready/'r48-author-source.json',identity);os.rename(ready,dest)
        return dest
