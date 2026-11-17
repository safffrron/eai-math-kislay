"""Deletion Tuning masks and output-space recovery. Native-Qwen adaptations.

The deletion mechanism/schedule use the pinned author class. Weight norm
regularization and Wanda prior follow the author recipe; data, sparse label
coverage, length, and optimizer schedule are explicit experimental changes.
"""
import torch
import torch.nn.functional as F
from .vendor52 import numerical


class SoftDeletedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, weight, sharpness):
        ctx.save_for_backward(gate, weight);ctx.sharpness=sharpness
        # Author casts the sigmoid mask to the weight dtype before multiplying.
        mask=torch.sigmoid(gate*sharpness).reshape_as(weight).to(weight.dtype)
        return weight*mask

    @staticmethod
    def backward(ctx, grad):
        gate,weight=ctx.saved_tensors;s=ctx.sharpness
        mask=torch.sigmoid(gate*s)
        # Match the BF16 product's backward rounding, then sigmoid FP32 gradient.
        g=(grad*weight).flatten().float()*s*mask*(1-mask)
        return g,None,None


class DeletedLinear(torch.nn.Module):
    def __init__(self, linear, norm, total_steps):
        super().__init__()
        self.register_buffer('base',linear.weight.detach())
        self.register_buffer('bias',None if linear.bias is None else linear.bias.detach())
        self.mask=numerical('deletion').DifferentiableMask(self.base,[100.,1000.],total_steps,self.base.device)
        self.bypass=False
        with torch.no_grad():
            scores=(self.base.float().abs()*norm.to(self.base.device)[None,:]).flatten()
            cutoff=scores.kthvalue(max(1,int(scores.numel()/2048))).values
            sign=torch.where(scores<cutoff,-1.,1.)
            self.mask.gate.add_(sign*self.mask.gate.std()*3.)

    def effective(self):
        if self.bypass:return self.base
        if not self.training:return self.base*(self.mask.gate>0).reshape_as(self.base)
        sharp=100.+900.*self.mask.progress
        return SoftDeletedWeight.apply(self.mask.gate,self.base,sharp)

    def forward(self,x):return F.linear(x,self.effective(),self.bias)

    def entry(self,base):
        return dict(kind='r52_delete',base=base,deleted=(self.mask.gate.detach().cpu()<=0).nonzero().flatten().int())

    @torch.no_grad()
    def regularize(self,coefficient):
        # Gradient of -coefficient*||W*sigmoid(s*g)||^2. Chunked to avoid
        # retaining another model-sized graph. Applied once per optimizer step.
        if self.mask.gate.grad is None:raise RuntimeError('Missing deletion gradient')
        s=100.+900.*self.mask.progress
        for g,w,dg in zip(self.mask.gate.split(262144),self.base.flatten().split(262144),self.mask.gate.grad.split(262144)):
            m=torch.sigmoid(g*s)
            dg.add_(-2*coefficient*w.float().square()*m.square()*(1-m)*s)


class CrossHeadKL(torch.autograd.Function):
    """Full-vocabulary KL with DIFFERENT frozen source/student heads."""
    @staticmethod
    def forward(ctx,hidden,head,reference,teacher_head,positions,chunk):
        if head.requires_grad or teacher_head.requires_grad or reference.requires_grad:
            raise ValueError('CrossHeadKL requires frozen heads/reference')
        if len(positions)!=len(reference) or not len(positions):raise ValueError('Invalid KL sites')
        gradient=torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        total=hidden.new_zeros((),dtype=torch.float32)
        for pos,ref in zip(positions.split(chunk),reference.split(chunk)):
            lp=F.log_softmax(F.linear(ref,teacher_head).float(),-1)
            lq=F.log_softmax(F.linear(hidden[pos],head).float(),-1)
            p=lp.exp();total+=(p*(lp-lq)).sum()
            if gradient is not None:
                gradient.index_add_(0,pos,(((lq.exp()-p)/len(positions)).to(head.dtype)@head).to(hidden.dtype))
        ctx.save_for_backward(gradient)
        return total/len(positions)

    @staticmethod
    def backward(ctx,g):return ctx.saved_tensors[0]*g,None,None,None,None,None


def training_view(row,context=16384,sites=256):
    ids=row['ids'][:context];start=max(0,row['prompt_length']-1)
    if len(ids)-1<=start:raise ValueError('Training prefix has no completion')
    positions=torch.arange(start,len(ids)-1)
    if len(positions)>sites:positions=positions[torch.linspace(0,len(positions)-1,sites).long()]
    return ids,positions


def wanda_norms(model,modules,rows,device,length=2048):
    norms={n:torch.zeros(m.in_features,device=device) for n,m in modules.items()};handles=[]
    def hook(n):
        def capture(module,inputs):
            x=inputs[0].detach().reshape(-1,inputs[0].shape[-1]).float()
            norms[n].add_(x.square().sum(0).sqrt())
        return capture
    for n,m in modules.items():handles.append(m.register_forward_pre_hook(hook(n)))
    try:
        with torch.no_grad():
            for row in rows:model.model.language_model(input_ids=torch.tensor(row['ids'][:length],device=device)[None],use_cache=False)
    finally:
        for handle in handles:handle.remove()
    return norms
