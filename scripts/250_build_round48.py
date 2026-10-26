#!/usr/bin/env python3
"""Actual upstream quantization -> lossless packed codes -> offline BF16 export."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import importlib.metadata as md
import subprocess
import sys
import torch
from safetensors import safe_open
from eaimath import frontier48 as f
from eaimath.pack import pack_tensor
from eaimath.week5_container import write_container


def build_gptq(name,recipe,contract):
    from gptqmodel import GPTQModel, GPTQConfig
    from gptqmodel.quantization import config
    path=f.ROOT/'native'/name
    marker=path/'r48-native.json'
    if marker.exists():
        if json.loads(marker.read_text())!=contract:raise ValueError('Native build contract changed')
        return path
    if path.exists():raise FileExistsError(f'Uncommitted native output: {path}; preserve and inspect before retry')
    kw=f.gptaq_kwargs(GPTQConfig,config) if recipe['method']=='gptaq' else {}
    qcfg=GPTQConfig(bits=recipe['bits'],group_size=recipe['group'],sym=True,
        desc_act=True,act_group_aware=False,device='cuda:0',**kw)
    # Native Qwen3.5 walker covers all200 large linears, protects small GDN gates.
    # Full-vocabulary embedding compression is shared and performed AFTER calibration.
    model=GPTQModel.load(str(f.SOURCE),qcfg)
    model.quantize(f.read_rows(f.DATA/recipe.get('calibration','calibration.jsonl')),batch_size=1)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.native-',dir=path.parent) as tmp:
        ready=Path(tmp)/'ready';model.save(ready)
        # Keep GPTQModel's quantization_config; supply any missing local processor/tokenizer assets.
        for asset,data in f.assets_from(f.SOURCE).items():
            if asset!='config.json' and not (ready/asset).exists():(ready/asset).write_bytes(data)
        f.atomic_json(ready/'r48-native.json',contract);os.rename(ready,path)
    return path


def source_tensors(source):
    seen=set()
    for path in f.resolve_safetensor_files(source):
        with safe_open(path,framework='pt',device='cpu') as handle:
            for key in sorted(handle.keys()):
                if key in seen:raise ValueError('Duplicate source tensor: '+key)
                seen.add(key)
                if f.tensor_role(key)!='excluded':yield key,handle.get_tensor(key)


def main(name):
    torch.set_num_threads(8)
    recipe=f.ARMS[name]
    source=f.SOURCE
    if recipe['method']=='author':
        from eaimath.author48 import package
        package(recipe['source']);return
    if recipe.get('source'):
        from eaimath.author48 import restored_source
        source=restored_source(recipe['source'])
    source_manifest=json.loads((f.DATA/'manifest.json').read_text())
    contract=dict(version=f.VERSION,recipe=recipe,source=source_manifest['source_sha256'],
        calibration=f.sha(f.DATA/recipe.get('calibration','calibration.jsonl')) if recipe['method'] in ('gptq','gptaq','qtip') else None,
        upstream=f.PINS.get(recipe['method']),embedding_codec='common symmetric RTN128 BF16-source/FP16-scale')
    if recipe.get('source'):contract['source']=json.loads((source/'r48-author-source.json').read_text())
    if recipe['method']=='qtip':
        from eaimath.trellis48 import PIN
        contract['upstream']=PIN
    if recipe['method'] in ('gptq','gptaq'):
        contract['gptqmodel_version']=md.version('gptqmodel')
        from gptqmodel.quantization import config as native_config
        contract['gptq_config_sha256']=f.sha(native_config.__file__)
    # JSON-normalized equality (pins contain tuples before serialization).
    contract=json.loads(json.dumps(contract))
    parts=f.ROOT/'parts'/name;parts.mkdir(parents=True,exist_ok=True)
    marker=parts/'contract.json'
    if marker.exists() and json.loads(marker.read_text())!=contract:raise ValueError('Cached tensor contract changed')
    f.atomic_json(marker,contract)
    destination=f.ROOT/'packages'/name
    receipt=f.EVIDENCE/('build_'+name+'.json')
    if destination.exists():
        if not receipt.exists() or json.loads(receipt.read_text())['contract']!=contract:
            raise ValueError('Existing package has no matching receipt')
        return
    started=time.monotonic();exact={};owners=None;errors=[];entries={};roles={};count=0
    if recipe['method'] in ('gptq','gptaq'):
        from eaimath.artifact import dequantize_gptq_model
        path=build_gptq(name,recipe,contract)
        # Disable *only* optional dequantizer compilation in this child process.
        # Native TorchLinear arithmetic/codes are unchanged; no minutes-long CPU JIT.
        from gptqmodel.nn_modules.qlinear.torch import TorchLinear
        TorchLinear.optimize=lambda self,*a,**kw:None
        owners,model,n,exact,error=dequantize_gptq_model(path)
        if error!=0:raise ValueError(f'GPTQ code export discrepancy: {error}')
        if n!=200:raise ValueError(f'Native GPTQ coverage {n}/200; do not treat partial quantization as a matched comparison')
        # Unquantized entries are taken from source; no second model state copy.
        del model
    if recipe['method']=='qtip':
        source_name=recipe.get('source','short2500')
        subprocess.run([sys.executable,'scripts/256_capture_round48_hessians.py',str(source),source_name],check=True)
    for index,(key,weight) in enumerate(source_tensors(source),1):
        role=f.tensor_role(key);bits=f.width(recipe,role)
        part=parts/(f.fingerprint(key)+'.pt')
        if part.exists():
            cached=torch.load(part,map_location='cpu',weights_only=False)
            if cached['name']!=key:raise ValueError('Cached tensor name mismatch')
            entry,err=cached['entry'],cached['error']
        else:
            if role in ('mlp','gdn','attention'):
                if recipe['method'] in ('gptq','gptaq'):
                    if key not in exact:raise ValueError('Missing calibrated projection: '+key)
                    entry=exact.pop(key);err=dict(upstream_bf16_max_error=0.)
                elif recipe['method']=='qtip':
                    from eaimath.trellis48 import quantize
                    hessian=torch.load(f.ROOT/'hessians'/source_name/(f.fingerprint(key)+'.pt'),weights_only=True,map_location='cpu')
                    entry,err=quantize(weight,hessian,bits,recipe['window'],4801+index,'cuda:0')
                    del hessian
                else:entry,err=f.quantize_upstream(weight,recipe['method'],bits,recipe['group'],'cuda:0')
            else:
                entry=pack_tensor(weight,bits=int(bits),group_size=128)
                err=None
            f.atomic_torch(part,dict(name=key,entry=entry,error=err))
        entries[key]=entry;roles[role]=roles.get(role,0)+1
        if err is not None:errors.append(dict(tensor=key,**err));count+=1
        if index%25==0:print(f'[R48 {name}] {index} text tensors ready; {count}/200 projections',flush=True)
    del owners
    if count!=200:raise ValueError(f'Expected200 quantized native projections, got{count}')
    assets=f.assets_from(source);cfg=json.loads(assets['config.json']);aliases={}
    # Conditional-generation tying is controlled by the top-level configuration.
    if cfg.get('tie_word_embeddings',cfg.get('text_config',{}).get('tie_word_embeddings',False)):
        embed='model.language_model.embed_tokens.weight'
        if embed not in entries:raise ValueError('Missing tied embedding')
        # HF usually omits lm_head; if source contains it, require exact original tie.
        if 'lm_head.weight' in entries:
            from eaimath.week5_restore import decode_entry
            if not torch.equal(decode_entry(entries['lm_head.weight']),decode_entry(entries[embed])):
                raise ValueError('Configuration claims tied but stored embeddings differ')
            del entries['lm_head.weight']
        aliases['lm_head.weight']=embed
    payload=dict(format='eaimath-r48-upstream-v1',entries=entries,aliases=aliases,contract=contract)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.package-',dir=destination.parent) as tmp:
        ready=Path(tmp)/'ready'
        report=write_container(payload,assets,ready,target=f.TARGET[recipe['band']],candidate=name,effort='fast')
        report.update(contract=contract,coverage=roles,projections=count,errors=errors,
                      elapsed_seconds=time.monotonic()-started,calibration_free=recipe['method'] in f.PINS,
                      note='Upstream numerical compressor, native Qwen tensor scope, dense exact-code export. '
                           'Common RTN embeddings; HQQ ternary uses lossless base3 packing. '
                           'SINQ keeps upstream kurtosis>5 RTN gate, not an integration fallback.')
        f.atomic_json(receipt,report);os.rename(ready,destination)
    print(json.dumps({k:v for k,v in report.items() if k not in ('errors','contract')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name',choices=f.ARMS)
    main(p.parse_args().name)
