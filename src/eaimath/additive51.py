"""Pinned AQLM numerical core + portable, BF16-exact additive representation.

Native Qwen calibration/export is our adapter. This is NOT PV-Tuning: beam
search changes integer codes during PTQ; end-to-end CE then freezes those codes.
"""
import importlib
from pathlib import Path
import random
import subprocess
import sys
import torch
import torch.nn.functional as F

REVISION='e79a896ed6656fe4ed06193d42d004e7d0bbdbb2'
REPOSITORY='https://github.com/Vahe1994/AQLM.git'
VENDOR=Path('.work/r51/vendor/aqlm')


def upstream(root=None,install=False):
    root=Path(root or VENDOR).resolve()
    if not root.exists() and install:
        root.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone',REPOSITORY,str(root)],check=True)
        subprocess.run(['git','-C',str(root),'checkout','--detach',REVISION],check=True)
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:raise ValueError('AQLM source revision differs from frozen R51 pin')
    if subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('AQLM tracked numerical source is modified')
    sys.path.insert(0,str(root))
    module=importlib.import_module('src.aq')
    if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('AQLM src namespace collision')
    return module.QuantizedWeight


def values(codes,books):
    # Explicit FP32 sum order on CPU/CUDA; no runtime/vendor dependency on load.
    out=torch.zeros((*codes.shape[:2],books.shape[-1]),device=books.device,dtype=torch.float32)
    for i in range(len(books)):out.add_(F.embedding(codes[:,:,i].long(),books[i].float()))
    return out.flatten(1)


def decode(entry):
    return (values(entry['codes'],entry['codebooks'])*entry['scales'].float()[:,None]).bfloat16()


class AdditiveWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx,books,scales,codes):
        ctx.save_for_backward(books,scales,codes)
        return (values(codes,books.bfloat16())*scales.bfloat16().float()[:,None]).bfloat16()

    @staticmethod
    def backward(ctx,gradient):
        books,scales,codes=ctx.saved_tensors;g=gradient.float()
        gs=(g*values(codes,books.bfloat16())).sum(1)
        blocks=(g*scales.bfloat16().float()[:,None]).reshape(-1,books.shape[-1])
        gb=torch.zeros_like(books)
        for i in range(len(books)):gb[i].index_add_(0,codes[:,:,i].flatten().long(),blocks)
        return gb,gs,None


def additive_linear(linear,entry):
    device=linear.weight.device
    class AdditiveLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.codebooks=torch.nn.Parameter(entry['codebooks'].float().to(device))
            self.scales=torch.nn.Parameter(entry['scales'].float().to(device))
            self.register_buffer('codes',entry['codes'].to(device))
            self.register_buffer('bias',None if linear.bias is None else linear.bias.detach().clone())
        def weight(self):return AdditiveWeight.apply(self.codebooks,self.scales,self.codes)
        def forward(self,x):return F.linear(x,self.weight(),self.bias)
        def entry(self):
            return dict(entry,codebooks=self.codebooks.detach().bfloat16().cpu(),
                scales=self.scales.detach().bfloat16().cpu(),codes=self.codes.cpu())
    return AdditiveLinear()


def fit(weight,xtx,books,*,seed=5101,epochs=2,steps=12,beam=4,group=16,
        nbits=8,kmeans_steps=20,points=256,root=None):
    """Actual upstream residual k-means + full-XTX codebook/scale fit + beam.

    Each projection fits independently; no diagonal Hessian substitution.
    Final BF16 codebook rounding is charged and measured, not called lossless.
    """
    QuantizedWeight=upstream(root)
    torch.manual_seed(seed);reference=weight.detach().float()
    q=QuantizedWeight(reference_weight=reference,in_group_size=group,out_group_size=1,
        num_codebooks=books,nbits_per_codebook=nbits,codebook_value_nbits=16,scale_nbits=0,
        max_iter=kmeans_steps,max_points_per_centroid=points,devices=[weight.device],
        block_size_vals=2**24,verbose=False,use_faiss=False)
    opt=torch.optim.Adam([p for p in q.parameters() if p.requires_grad],lr=1e-3,betas=(0.,.95))
    def mse(w):
        delta=w.float()-reference
        return ((delta@xtx)*delta).sum()/reference.shape[0]
    history=[];initial=float(mse(q()).detach())
    for epoch in range(epochs):
        for _ in range(steps):
            opt.zero_grad(set_to_none=True);loss=mse(q())
            if not torch.isfinite(loss):raise ValueError('Nonfinite AQLM calibration objective')
            loss.backward();opt.step()
        before=float(mse(q()).detach());old=q.get_codes().detach().clone()
        if weight.numel()>1000000:print(f'[AQLM] epoch{epoch+1}/{epochs} continuous MSE{before:.6g}; starting beam{beam}',flush=True)
        q.beam_search_update_codes_(XTX=xtx,reference_weight=reference,beam_size=beam,
            dim_rng=random.Random(seed+epoch),verbose=False)
        history.append(dict(epoch=epoch+1,before_beam=before,after_beam=float(mse(q()).detach()),
            changed_codes=int((old!=q.get_codes()).sum())))
        if weight.numel()>1000000:print(f'[AQLM] beam complete MSE{history[-1]["after_beam"]:.6g}; changed{history[-1]["changed_codes"]:,}codes',flush=True)
    entry=dict(kind='r51_aqlm',shape=list(weight.shape),group=group,
        codes=q.get_codes().detach().byte().cpu(),codebooks=q.get_codebooks().detach().squeeze(2).bfloat16().cpu(),
        scales=q.get_scales().detach().reshape(-1).bfloat16().cpu())
    gpu_entry={k:v.to(weight.device) if isinstance(v,torch.Tensor) else v for k,v in entry.items()}
    with torch.no_grad():final=float(mse(decode(gpu_entry)))
    return entry,dict(upstream_revision=REVISION,num_codebooks=books,nbits_per_codebook=nbits,
        group=group,epochs=epochs,continuous_steps=steps,beam=beam,initial_mse=initial,
        exported_bf16_mse=final,history=history)


def smoke(root=None):
    torch.manual_seed(5101)
    weight=torch.randn(16,32).bfloat16();x=torch.randn(80,32);h=x.T@x/len(x)
    e,r=fit(weight,h,2,epochs=1,steps=2,beam=2,group=8,nbits=3,kmeans_steps=3,points=8,root=root)
    assert r['history'][0]['after_beam']<=r['history'][0]['before_beam']+1e-4
    assert r['history'][0]['changed_codes']>0
    layer=additive_linear(torch.nn.Linear(32,16,bias=False).bfloat16(),e)
    assert torch.equal(layer.weight(),decode(e))
    layer(x.bfloat16()).float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    print('[R51 AQLM] pinned upstream k-means/full-XTX beam, changed codes, BF16 export/backward PASS',flush=True)
