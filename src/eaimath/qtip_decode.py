"""CPU-only QTIP inverse used by the 20% finalist; no training/vendor imports."""
import math

import numpy as np
import torch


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
