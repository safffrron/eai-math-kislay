"""All-weight native-block QAT, then frozen-assignment end-to-end QP.

B uses the pinned EfficientQAT UniformAffineQuantizer numerical core. A adapts
Block-AP to the retained ternary/binary centroid tree (NOT vanilla EfficientQAT).
Four-layer windows add GDN/attention boundary reconstruction, not SliderQuant's
paper-identical rolling scheduler. All 32 decoder layers are covered.
"""
import importlib.util
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace
import torch
import torch.nn.functional as F

REVISION='39f37f3b6053681c9b1cd4c9dcaf692d8999459e'
VENDOR=Path('.work/r51/vendor/efficientqat')


def upstream(root=None,install=False):
    root=Path(root or VENDOR).resolve()
    if not root.exists() and install:
        root.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','https://github.com/OpenGVLab/EfficientQAT.git',str(root)],check=True)
        subprocess.run(['git','-C',str(root),'checkout','--detach',REVISION],check=True)
    if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=REVISION:
        raise ValueError('EfficientQAT revision differs')
    if subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('EfficientQAT tracked source is modified')
    spec=importlib.util.spec_from_file_location('r51_author_affine',root/'quantize/quantizer.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.UniformAffineQuantizer


def ste_bf16(x):return x+(x.bfloat16().float()-x).detach()
def ste_round(x):return x+(x.round()-x).detach()
def ste_clamp(x,lo,hi):return x+(x.clamp(lo,hi)-x).detach()


def affine_decode(entry):
    import numpy as np
    from .pack import unpack_bits
    count=math.prod(entry['shape'])
    ids=torch.from_numpy(unpack_bits(entry['codes'].numpy(),entry['bits'],count).astype(np.int64)).reshape(-1,entry['group'])
    return ((ids.float()-entry['zero'].float())*entry['scale'].float()).reshape(entry['shape']).bfloat16()


def affine_linear(linear,*,bits=3,group=128,entry=None,full=True,root=None):
    """FP32 latent weight and quantizer; BF16 simulated scale/decode arithmetic."""
    from .pack import pack_bits,unpack_bits
    import numpy as np
    device=linear.weight.device
    class AffineLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shape=tuple(linear.weight.shape);self.group=group;self.bits=bits;self.full=full
            self.register_buffer('bias',None if linear.bias is None else linear.bias.detach().clone())
            if full:
                self.master=torch.nn.Parameter(linear.weight.detach().float().clone())
                self.quantizer=upstream(root)(n_bits=bits,group_size=group,weight=self.master)
            else:
                self.scale=torch.nn.Parameter(entry['scale'].float().to(device))
                self.zero=torch.nn.Parameter(entry['zero'].float().to(device))
                ids=unpack_bits(entry['codes'].numpy(),bits,math.prod(self.shape)).astype(np.uint8)
                self.register_buffer('codes',torch.from_numpy(ids.copy()).reshape(-1,group).to(device))
        def quantized(self):
            if self.full:
                # Run the author core, only simulating our stored BF16 scales.
                scale=ste_bf16(ste_clamp(self.quantizer.scale,1e-4,1e4))
                return torch.func.functional_call(self.quantizer,{'scale':scale},(self.master,)).bfloat16()
            scale=ste_bf16(ste_clamp(self.scale,1e-4,1e4))
            zero=ste_clamp(ste_round(self.zero),0,2**self.bits-1)
            return ((self.codes.float()-zero)*scale).reshape(self.shape).bfloat16()
        def forward(self,x):return F.linear(x,self.quantized(),self.bias)
        def entry(self):
            with torch.no_grad():
                s=(self.quantizer.scale if self.full else self.scale).clamp(1e-4,1e4).bfloat16().cpu()
                z=(self.quantizer.zero_point if self.full else self.zero).round().clamp(0,2**bits-1).short().cpu()
                q=((self.master.detach().float().cpu().reshape(-1,group)/s.float()).round()+z).clamp(0,2**bits-1) if self.full else self.codes.cpu()
                packed=torch.from_numpy(pack_bits(q.byte().numpy().reshape(-1),bits).copy())
            return dict(kind='r51_affine',shape=list(self.shape),bits=bits,group=group,codes=packed,scale=s,zero=z)
    return AffineLinear()


def centroid_tree(linear,entry):
    """Open every scalar assignment without flattening nested BF16 residuals."""
    from .frontier38 import make_qlinear,unpack_entry
    device=linear.weight.device
    class Tree(torch.nn.Module):
        def __init__(self,e):
            super().__init__();self.kind=e['kind']
            if self.kind=='centroid_residual':
                self.base=Tree(e['base'])
                self.left=torch.nn.Parameter(e['left'].float().to(device))
                self.right=torch.nn.Parameter(e['right'].float().to(device))
            elif self.kind=='learned_centroids':
                weight=unpack_entry(e).to(device)
                dummy=SimpleNamespace(weight=weight,bias=None,in_features=weight.shape[1],out_features=weight.shape[0])
                self.codebook=make_qlinear(dummy,e['levels'],e['group'],master=weight,centers=e['centers'])
            else:raise ValueError('Block-A needs the retained centroid tree, got '+self.kind)
        def weight(self):
            if self.kind=='centroid_residual':
                return (self.base.weight().float()+self.left.bfloat16().float()@self.right.bfloat16().float()).bfloat16()
            return self.codebook.quantized()
        def forward(self,x):return F.linear(x,self.weight(),linear.bias)
        def entry(self):
            if self.kind=='centroid_residual':
                return dict(kind=self.kind,base=self.base.entry(),left=self.left.detach().bfloat16().cpu(),right=self.right.detach().bfloat16().cpu())
            return self.codebook.entry()
    return Tree(entry)


def protect(layer,entries,prefix):
    """FP32 masters for all small native block parameters, BF16 forwards."""
    from torch.nn.utils import parametrize
    from . import frontier51 as f
    class BF16(torch.nn.Module):
        def forward(self,x):return x.bfloat16()
    masters={}
    for n,p in list(layer.named_parameters()):
        key=prefix+n
        if key not in entries or f.old.old.old.tensor_role(key)!='protected':continue
        path,_,field=n.rpartition('.');owner=layer.get_submodule(path)
        parametrize.register_parametrization(owner,field,BF16(),unsafe=True)
        master=getattr(owner.parametrizations,field).original
        master.data=master.data.float();master.requires_grad_(True);masters[key]=(owner,field,master)
    return masters


def smoke(root=None):
    from .frontier38 import make_qlinear
    from . import frontier51 as f
    torch.manual_seed(51);layer=torch.nn.Linear(128,32,bias=False).bfloat16()
    for bits in (2,3,4):
        full=affine_linear(layer,bits=bits,root=root)
        assert torch.equal(full.quantized(),affine_decode(full.entry()))
        x=torch.randn(16,128).bfloat16();full(x).float().square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in full.parameters())
        torch.optim.AdamW(full.parameters(),lr=.001).step()
        e=full.entry();qp=affine_linear(layer,bits=bits,entry=e,full=False)
        assert torch.equal(full.quantized(),qp.quantized()) and torch.equal(qp.quantized(),affine_decode(e))
        qp(x).float().square().mean().backward()
        assert all(p.grad is not None for p in qp.parameters())
    e=make_qlinear(layer,3,128).entry()
    e=dict(kind='centroid_residual',base=e,left=torch.randn(32,2).bfloat16()*.01,right=torch.randn(2,128).bfloat16()*.01)
    tree=centroid_tree(layer,e);assert torch.equal(tree.weight(),f.decode_entry(e))
    tree(x).float().square().mean().backward()
    assert all(p.grad is not None for p in tree.parameters())
    print('[R51 Block-QAT] author affine core and native centroid-tree full-master gradients; exact BF16 export PASS',flush=True)
