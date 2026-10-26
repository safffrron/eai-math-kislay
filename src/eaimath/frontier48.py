"""R48 mega suite: upstream PTQ, attributed sources, physical export, no R47 writes."""
from pathlib import Path
import hashlib
import importlib
import json
import math
import sys

from .frontier36 import resolve_safetensor_files, SOURCE
from .frontier38 import atomic_json, atomic_torch, read_rows, write_rows, sha

ROOT = Path('checkpoints/r48')
DATA = Path('data/r48')
EVIDENCE = Path('experiments/rounds/r48_canonical_frontier/runtime')
VENDOR = Path('.work/r48/vendor')
PINS = {
    'hqq': ('https://github.com/dropbox/hqq.git', 'd88a488ec8aa2d58362ef2038a52bca862db2e74'),
    'sinq': ('https://github.com/huawei-csl/SINQ.git', '42ca83edf8fe1afc48c40fca6acc973c5d2bb59f'),
}
ARMS = {
    f'{method}_{band}': dict(method=method, band=band, bits=3 if band=='b' else 4,
                            embed=4 if band=='b' else 16, group=128)
    for method in ('hqq','sinq','gptq','gptaq') for band in ('b','c')
}
ARMS.update({
    'hqq_a_binary': dict(method='hqq',band='a',bits=1,embed=2,group=128),
    'hqq_a_mixed': dict(method='hqq',band='a',bits=1.58,embed=2,group=256),
    'hqq_b_g64': dict(method='hqq',band='b',bits=3,embed=4,group=64),
    'sinq_b_g64': dict(method='sinq',band='b',bits=3,embed=4,group=64),
})
# New identities preserve every first-tranche recipe, including partial runs.
for method in ('hqq','sinq'):
    for bits,embed in ((5,8),(6,4)):
        ARMS[f'{method}_c_w{bits}e{embed}']=dict(method=method,band='c',bits=bits,embed=embed,group=128)
    ARMS[f'{method}_b_gdn4']=dict(method=method,band='b',bits=3,embed=3,group=128,
                                overrides=dict(gdn=4,attention=4))
ARMS['sinq_a_mixed']=dict(ARMS['hqq_a_mixed'],method='sinq')
for name,band,bits,embed,window,overrides in (
    ('qtip_a_mlp1_gdn2','a',1,2,16,dict(gdn=2,attention=2)),
    ('qtip_b','b',3,4,16,{}),('qtip_c','c',4,16,16,{}),
    ('qtip_b_l12','b',3,4,12,{})):
    ARMS[name]=dict(method='qtip',band=band,bits=bits,embed=embed,group=128,
                    window=window,overrides=overrides)
for method in ('gptq','gptaq'):
    for band in ('b','c'):
        ARMS[f'{method}_{band}_long']=dict(ARMS[f'{method}_{band}'],calibration='calibration-long.jsonl')
# Attributed author checkpoints, plus new recompressions of their learned source.
EXTERNAL={
    'quasar':dict(repo='QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4',revision='e75e3cb55447ad2e3b6a47d50083bf60e605e3a3',codec='nvfp4'),
    'nota':dict(repo='nota-ai/Qwen3.5-4B-QAD-W4A16',revision='a67b0fedb2b39cb057da6114e656b76b52d321b4',codec='int4'),
}
for name in EXTERNAL:
    ARMS[name+'_c']=dict(method='author',band='c',bits=4,embed=16,group=16 if name=='quasar' else 32,source=name)
for method in ('hqq','sinq'):
    ARMS[method+'_b_quasar']=dict(ARMS[method+'_b'],source='quasar')
ARMS['hqq_a_quasar']=dict(ARMS['hqq_a_mixed'],source='quasar')
ARMS['qtip_a_quasar']=dict(ARMS['qtip_a_mlp1_gdn2'],source='quasar')
TARGET = {'a':10,'b':20,'c':40}
PANELS = ('dev','main','gsm','contest')
CONFIRM_PANELS = ('contest_s4520','fresh1024')
SEED = 4510  # Matches retained R45–47 comparison policy.
VERSION = 1
SETUP_RECEIPT = Path('.work/r48/setup-pass.json')
CONTROLS = {
    'control_a_r44': Path('checkpoints/r44/packages/a_offline_jsd_p2'),
    'control_b_tile': Path('checkpoints/r43/packages/b_tile'),
    'control_c_uniform6': Path('checkpoints/r44/packages/c_uniform6'),
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def source_identity(source):
    paths=resolve_safetensor_files(source)+[Path(source)/'config.json',Path(source)/'tokenizer.json',
                                           Path(source)/'tokenizer_config.json']
    return {str(p):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}


def tensor_role(name):
    if any(x in name.split('.') for x in ('visual','vision','vision_tower','vision_model','mtp')):
        return 'excluded'
    if 'embed_tokens' in name or name=='lm_head.weight':return 'embed'
    if not name.endswith('.weight') or any(x in name for x in ('norm','conv1d','in_proj_a.','in_proj_b.')):
        return 'protected'
    for token,role in (('.mlp.','mlp'),('.linear_attn.','gdn'),('.self_attn.','attention')):
        if token in name:return role
    return 'protected'


def width(recipe, role):
    if role=='embed':return recipe['embed']
    if role=='protected':return 16
    if role in recipe.get('overrides',{}):return recipe['overrides'][role]
    if recipe['band']=='a' and recipe['bits']==1.58:
        return dict(mlp=1.58,gdn=1,attention=2)[role]
    return recipe['bits']


def upstream(method):
    """Only pinned source roots, not pip-installed similarly named packages."""
    root=(VENDOR/method).resolve()
    if not root.is_dir():raise FileNotFoundError(f'Run setup_round48.sh: missing {root}')
    sys.path.insert(0,str(root))
    module=importlib.import_module('hqq.core.quantize' if method=='hqq' else 'sinq.quantizer')
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f'{method} was imported from a different installation')
    return module.Quantizer


def encode_codes(codes, bits):
    import numpy as np
    import torch
    from .pack import pack_bits
    codes=codes.detach().to(device='cpu',dtype=torch.int32).numpy().astype(np.uint32).reshape(-1)
    if bits==1.58:
        if (codes>2).any():raise ValueError('Ternary code out of range')
        padded=np.pad(codes,(0,(-len(codes))%5)).reshape(-1,5)
        return torch.from_numpy((padded*np.array([1,3,9,27,81])).sum(1).astype(np.uint8))
    return torch.from_numpy(pack_bits(codes,int(bits)))


def decode_upstream(entry):
    """Same operation order/dtypes as pinned HQQ/SINQ dequantize, axis=1 only."""
    import numpy as np
    import torch
    from .pack import unpack_bits
    count=math.prod(entry['shape'])
    if entry['bits']==1.58:
        p=entry['packed'].numpy().astype(np.uint16)
        ids=((p[:,None]//np.array([1,3,9,27,81]))%3).reshape(-1)[:count]
    else:ids=unpack_bits(entry['packed'].numpy(),int(entry['bits']),count)
    q=torch.from_numpy(ids.astype(np.int16)).reshape(entry['qshape']).to(torch.bfloat16)
    value=((q-entry['zero'])*entry['scale']).reshape(entry['shape'])
    if entry.get('scale2') is not None:value=value*entry['scale2']
    return value.bfloat16()


def quantize_upstream(weight, method, bits, group, device):
    import torch
    quantizer=upstream(method)
    kw=dict(nbits=bits,group_size=group,axis=1,bitpack=False,compute_dtype=torch.bfloat16,device=device)
    if method=='sinq':kw.update(layer_activations=None,tiling_mode='1D',method='sinq')
    with torch.inference_mode():
        q,meta=quantizer.quantize(weight.to(device=device,dtype=torch.bfloat16),**kw)
        if method=='hqq':
            # HQQLinear.to_inplace stores metadata in the requested inference dtype.
            meta['compute_dtype']=torch.bfloat16
            q,meta=quantizer.to_inplace(q,meta,device)
        reference=quantizer.dequantize(q,meta).bfloat16().cpu()
    entry=dict(kind='r48_upstream',method=method,bits=bits,group=group,shape=list(weight.shape),
               qshape=list(q.shape),packed=encode_codes(q,bits),
               scale=meta['scale'].cpu(),zero=meta['zero'].cpu(),
               scale2=meta.get('scale2').cpu() if meta.get('scale2') is not None else None)
    restored=decode_upstream(entry)
    if not torch.isfinite(restored).all() or not torch.equal(reference,restored):
        raise ValueError(f'{method}: nonfinite or non-exact upstream BF16 export')
    delta=restored.float()-weight.float().cpu()
    report=dict(upstream_bf16_max_error=0.,relative_weight_error=float(
        delta.norm()/weight.float().cpu().norm().clamp_min(1e-12)))
    if method=='sinq':
        # Mirror the pinned optimizer's dtype then kurtosis definition for auditing
        # its intentional gate. This does not choose or replace the quantizer.
        values=weight.to(device=device,dtype=torch.float32 if device=='cpu' else torch.float16).float()
        centered=values-values.mean();variance=centered.square().mean().clamp_min(1e-12)
        kurtosis=float(centered.pow(4).mean()/(variance*variance))
        report.update(kurtosis=kurtosis,upstream_kurtosis_rtn_gate=kurtosis>5.)
    return entry,report


def assets_from(source):
    names=('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
           'added_tokens.json','vocab.json','merges.txt','generation_config.json','chat_template.jinja',
           'preprocessor_config.json','video_preprocessor_config.json')
    assets={n:(Path(source)/n).read_bytes() for n in names if (Path(source)/n).is_file()}
    if not {'config.json','tokenizer.json','tokenizer_config.json'}<=assets.keys():
        raise ValueError('Missing offline config/tokenizer assets')
    config=json.loads(assets['config.json'])
    if config.get('quantization_config'):raise ValueError('R48 needs the unquantized short2500 source')
    return assets


def gptaq_kwargs(config_cls, namespace):
    """Algorithm selection, never FORMAT.GPTQ_V2. No silent GPTQ fallback."""
    import dataclasses
    import inspect
    # GPTQModel7.3.2's metaclass exposes (*args, **kwargs) for the class even
    # though its generated dataclass __init__ accepts gptaq. Inspect the actual
    # fields/initializer, not only the factory wrapper signature.
    fields=set(inspect.signature(config_cls.__init__).parameters)
    fields.update(inspect.signature(config_cls).parameters)
    if dataclasses.is_dataclass(config_cls):
        fields.update(v.name for v in dataclasses.fields(config_cls) if v.init)
    if 'gptaq' in fields and hasattr(namespace,'GPTAQConfig'):
        return {'gptaq':namespace.GPTAQConfig(alpha=.25,device='cpu')}
    if 'v2' in fields:
        return {'v2':True}
    raise RuntimeError('Installed GPTQModel has no GPTAQ algorithm option; leave this arm blocked, do not upgrade eai blindly')


def gptq_config(recipe):
    """Construct and verify the SAME real config in setup and the builder."""
    from gptqmodel import GPTQConfig
    from gptqmodel.quantization import config
    options=gptaq_kwargs(GPTQConfig,config) if recipe['method']=='gptaq' else {}
    result=GPTQConfig(bits=recipe['bits'],group_size=recipe['group'],sym=True,
        desc_act=True,act_group_aware=False,device='cuda:0',**options)
    if recipe['method']=='gptaq':
        if 'gptaq' in options:
            actual=getattr(result,'gptaq',None)
            if actual is None or actual.alpha!=.25 or str(actual.device)!='cpu':
                raise RuntimeError('GPTAQ constructor did not preserve the requested algorithm')
        elif not getattr(result,'v2',False):raise RuntimeError('GPTAQ legacy option was dropped')
    elif getattr(result,'gptaq',None) is not None or getattr(result,'v2',False):
        raise RuntimeError('GPTQ control unexpectedly enabled asymmetric calibration')
    return result


def setup_identity():
    import importlib.metadata as md
    import subprocess
    files=['scripts/249_prepare_round48.py','scripts/250_build_round48.py',
        'scripts/251_eval_round48.py','scripts/252_run_round48.py','scripts/254_smoke_round48.py',
        'scripts/256_capture_round48_hessians.py','src/eaimath/frontier48.py',
        'src/eaimath/trellis48.py','src/eaimath/author48.py']
    config=md.distribution('gptqmodel').locate_file('gptqmodel/quantization/config.py')
    return dict(python=sys.executable,files={p:sha(p) for p in files},
        versions={n:md.version(n) for n in ('torch','transformers','vllm','gptqmodel','termcolor')},
        gptq_config_sha256=sha(config),
        sources={n:subprocess.check_output(['git','-C',str(VENDOR/n),'rev-parse','HEAD'],text=True).strip()
                 for n in ('hqq','sinq','qtip')})


def require_setup():
    if not SETUP_RECEIPT.is_file():
        raise SystemExit('R48 setup has not passed. Run ./scripts/setup_round48.sh first; no data scan or workers started.')
    if json.loads(SETUP_RECEIPT.read_text())!=setup_identity():
        raise SystemExit('R48 setup is stale after code/environment changes. Run ./scripts/setup_round48.sh; completed experiments are retained.')


def restore(package, destination, *, allow_oversized_research=False):
    """Reuse validated offline writer; extend its decoder only in this process."""
    from . import week5_restore as decoder
    original=decoder.decode_entry
    def decode(entry):
        if entry['kind']=='r48_upstream':return decode_upstream(entry)
        if entry['kind']=='r48_qtip':
            from .trellis48 import decode as trellis_decode
            return trellis_decode(entry)
        if entry['kind'] in ('r48_nvfp4','r48_ct_int4'):
            from .author48 import decode as author_decode
            return author_decode(entry)
        return original(entry)
    decoder.decode_entry=decode
    try:return decoder.reconstruct(package,destination,decode_workers=4,allow_oversized_research=allow_oversized_research)
    finally:decoder.decode_entry=original
