"""Pinned QTIP numerical core with native Qwen Hessians and portable inverse.

This is the 3INST/V=1, no-finetuning QTIP variant. Tensor discovery differs
from upstream Llama scripts; LDLQ, tail-biting Viterbi and Hadamards do not.
Only mathematical definitions are loaded: inference CUDA kernels and the
upstream Llama model imports are deliberately not required for BF16 export.
"""
import ast
import math
from functools import cache
from types import SimpleNamespace
import numpy as np
import torch
from . import frontier48 as f

PIN=('https://github.com/Cornell-RelaxML/qtip.git','e90c6688c8dfae326a3a81b5eb032db7c6680ec0')


@cache
def core():
    from tqdm import tqdm
    root=f.VENDOR/'qtip'
    ns=dict(torch=torch,np=np,math=math,cache=cache,tqdm=tqdm,
            utils=SimpleNamespace(clean=lambda:None))
    specs=[('lib/utils/matmul_had.py',lambda n:n.startswith('get_had') or n in ('is_pow2','matmul_hadU','matmul_hadUt')),
           ('lib/utils/math_utils.py',lambda n:n in ('block_LDL','regularize_H')),
           ('lib/codebook/bitshift.py',lambda n:n.startswith('decode_') or n=='bitshift_codebook'),
           ('lib/algo/ldlq.py',lambda n:n=='LDLQ')]
    ns['nn']=torch.nn
    for relative,keep in specs:
        path=root/relative
        tree=ast.parse(path.read_text(),filename=str(path))
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and keep(n.name)]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    # for_kernel=False never evaluates the CUDA tile permutation globals.
    return SimpleNamespace(**ns)


def hadamard(x, small, transpose=False):
    """Portable upstream matmul_hadU arithmetic; small non-power-of-two factor stored."""
    n=x.shape[-1];k=1 if small is None else len(small)
    v=x.clone().reshape(-1,n,1)
    while v.shape[1]>k:
        p=v.reshape(v.shape[0],v.shape[1]//2,2,v.shape[2])
        v=torch.stack((p[:,:,0]+p[:,:,1],p[:,:,0]-p[:,:,1]),dim=2).reshape(v.shape[0],v.shape[1]//2,-1)
    if k>1:
        h=small.T if transpose else small
        v=torch.bmm(h.to(v).expand(len(v),-1,-1),v)
    return v.reshape(x.shape)/math.sqrt(n)


def lut3inst(window):
    # Exact upstream fixed codebook; no learned table or downloaded dependency.
    x=np.arange(1<<window,dtype=np.uint64)
    x=(x*89226354+64248484)&np.uint64((1<<32)-1)
    mask=(1<<15)+((1<<12)-1);mask=(mask<<16)+mask
    res=(x&np.uint64(mask))^np.uint64(996162400)
    top=(res>>16).astype(np.uint16).view(np.float16)
    bottom=(res&65535).astype(np.uint16).view(np.float16)
    return torch.from_numpy((top+bottom).astype(np.float32)).bfloat16()


def states_from_packed(packed,bits,window,tile=256):
    p=packed.view(torch.uint16).to(torch.int32)
    shifts=torch.arange(15,-1,-1,dtype=torch.int32)
    bf=((p[...,None]>>shifts)&1).reshape(len(p),-1)[:,:tile*bits]
    bf=torch.cat((bf,bf[:,:window-bits]),1)
    state=(bf[:,:window]*(2**torch.arange(window-1,-1,-1))).sum(1)
    values=[state]
    for i in range(1,tile):
        extra=(bf[:,window+(i-1)*bits:window+i*bits]*(2**torch.arange(bits-1,-1,-1))).sum(1)
        state=((state<<bits)&((1<<window)-1))+extra;values.append(state)
    return torch.stack(values,1)


def decode(entry):
    m,n=entry['shape'];tiles=[];lut=lut3inst(entry['window'])
    # Bound unpacked state memory even for largest projection.
    for p in entry['packed'].split(1024):
        tiles.append(lut[states_from_packed(p,entry['bits'],entry['window'])])
    wr=torch.cat(tiles).reshape(m//16,n//16,16,16).transpose(1,2).reshape(m,n).float()
    wr*=entry['scale'].float()
    # Forward: H_right^T Dv W Du H_left. Invert both basis changes.
    w=hadamard(hadamard(wr,entry['had_left']).T,entry['had_right']).T
    return (w*entry['su'].float()[None,:]*entry['sv'].float()[:,None]).bfloat16()


def quantize(weight,hessian,bits,window,seed,device):
    c=core();torch.manual_seed(seed)
    m,n=weight.shape
    if m%16 or n%128:raise ValueError('QTIP tile/LDLQ shape unsupported')
    su=torch.randn(n,device=device).sign();sv=torch.randn(m,device=device).sign()
    su[su==0]=1;sv[sv==0]=1
    left,_=c.get_hadK(n);right,_=c.get_hadK(m)
    w=weight.to(device=device,dtype=torch.float32)
    h=c.regularize_H(hessian.to(device=device,dtype=torch.float32).clone(),.01)
    # Upstream's CPU-safe Hadamard also runs on CUDA, no FHT extension needed.
    wr=c.matmul_hadUt(c.matmul_hadUt(w.T*sv).T*su)
    hr=c.matmul_hadUt(c.matmul_hadUt(h*su).T*su)
    cb=c.bitshift_codebook(L=window,K=int(bits),V=1,decode_mode='3inst').to(device).bfloat16()
    scale=wr.square().mean().sqrt()/cb.lut.double().square().mean().sqrt().float()
    wr/=scale
    factor=c.block_LDL(hr,16)
    if factor is None:raise ValueError('QTIP damped Hessian Cholesky failed; no fallback quantizer')
    lower,_=factor;lower.diagonal().zero_()
    args=SimpleNamespace(td_x=16,td_y=16,V=1)
    recon,states=c.LDLQ(wr,lower,cb,args,for_kernel=False)
    tiles=states.reshape(m//16,16,n//16,16).transpose(1,2).reshape(-1,256)
    packed=cb.pack_trellis(tiles).view(torch.int16).cpu()
    # Exact fixed-codebook and circular path reconstruction before inverse basis.
    decoded=states_from_packed(packed,int(bits),window).to(device)
    if not torch.equal(decoded,tiles.long()):raise ValueError('QTIP circular trellis packing mismatch')
    if not torch.equal(lut3inst(window),cb.lut[0].cpu()):raise ValueError('QTIP fixed codebook mismatch')
    expected=cb.recons(tiles).squeeze(0).reshape(m//16,n//16,16,16).transpose(1,2).reshape(m,n)
    if not torch.equal(expected,recon):raise ValueError('QTIP LDLQ layout mismatch')
    entry=dict(kind='r48_qtip',bits=int(bits),window=window,shape=[m,n],packed=packed,
               su=su.to('cpu',torch.int8),sv=sv.to('cpu',torch.int8),scale=scale.cpu(),
               had_left=None if left is None else left.to(torch.int8),
               had_right=None if right is None else right.to(torch.int8))
    restored=decode(entry)
    delta=restored.float()-weight.float().cpu()
    error=float(delta.norm()/weight.float().cpu().norm().clamp_min(1e-12))
    return entry,dict(relative_weight_error=error,exact_trellis_roundtrip=True,
                     algorithm='QTIP 3INST/V1 + full-Hessian LDLQ, no SU/SV finetuning')
