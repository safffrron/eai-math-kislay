"""Dense completion CE and trainable trellis tables, without CUDA extensions.

The LUT experiment starts at EXACT retained QTIP weights. It learns a full
per-projection state table and input/output factors with fixed trellis paths.
This is our expanded-LUT adaptation, NOT the published HYB/PV/YAQA pipeline.
"""
import torch
import torch.nn.functional as F
from .trellis48 import hadamard, lut3inst


class FrozenHeadCE(torch.autograd.Function):
    """Exact full-vocabulary CE with a frozen head, bounded logit workspace.

All requested next-token labels contribute. Save only dLoss/dHidden; never
retain a context_length x vocabulary graph. No sampled-softmax approximation.
First-order differentiation only (training does not request higher derivatives).
"""
    @staticmethod
    def forward(ctx, hidden, head, targets, positions, chunk):
        if head.requires_grad:
            raise ValueError('FrozenHeadCE cannot silently discard head gradients')
        if hidden.ndim != 2 or len(targets) != len(positions) or not len(targets):
            raise ValueError('Expected nonempty aligned next-token targets')
        gradient = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for pos, gold in zip(positions.split(chunk), targets.split(chunk)):
            logits = F.linear(hidden.index_select(0, pos), head).float()
            total += F.cross_entropy(logits, gold, reduction='sum')
            if gradient is not None:
                probs = logits.softmax(-1)
                probs[torch.arange(len(gold), device=gold.device), gold] -= 1
                probs /= len(targets)
                dh = probs.to(head.dtype) @ head
                gradient.index_add_(0, pos, dh.to(hidden.dtype))
        ctx.save_for_backward(gradient)
        return total / len(targets)

    @staticmethod
    def backward(ctx, grad):
        return ctx.saved_tensors[0] * grad, None, None, None, None


def completion_loss(hidden, head, ids, positions, chunk=128):
    return FrozenHeadCE.apply(hidden, head, ids[positions+1], positions, chunk)


def trellis_states(packed, bits, window):
    """Vectorized circular states, compatible with R48's big-endian int16 pack.

One/two packed words per state; no 16x expanded bit tensor or CUDA launch per
weight position. Call on bounded tile chunks during decoding and backward.
"""
    if not 1 <= window <= 16 or 256*bits % 16 or packed.shape[1] != 256*bits//16:
        raise ValueError('Unsupported circular trellis layout')
    p = packed.to(torch.int64) & 65535
    p = torch.cat((p, p[:, :2]), 1)
    start = torch.arange(256, device=p.device) * bits
    i, shift = start//16, 32-start%16-window
    return (((p[:, i] << 16) | p[:, i+1]) >> shift) & ((1 << window)-1)


def tiled_values(packed, table, bits, window, shape):
    tiles = torch.cat([table[trellis_states(p, bits, window)] for p in packed.split(1024)])
    m,n = shape
    return tiles.reshape(m//16, n//16, 16, 16).transpose(1,2).reshape(m,n)


def inverse(values, left, right):
    return hadamard(hadamard(values, left).T, right).T


def adjoint(values, left, right):
    return hadamard(hadamard(values, left, transpose=True).T, right, transpose=True).T


class LearnedTrellisWeight(torch.autograd.Function):
    """Exact BF16 export forward; analytic STE avoids storing Hadamard graphs."""
    @staticmethod
    def forward(ctx, table, su, sv, packed, scale, left, right, bits, window, shape):
        ctx.args = bits, window, shape
        ctx.save_for_backward(table, su, sv, packed, scale, left, right)
        rotated = tiled_values(packed, table.bfloat16(), bits, window, shape).float() * scale.float()
        weight = inverse(rotated, left, right)
        return (weight * su.bfloat16().float()[None,:] * sv.bfloat16().float()[:,None]).bfloat16()

    @staticmethod
    def backward(ctx, gradient):
        table,su,sv,packed,scale,left,right = ctx.saved_tensors
        bits,window,shape = ctx.args
        u,v = su.bfloat16().float(),sv.bfloat16().float()
        g = gradient.float()
        rotated = tiled_values(packed, table.bfloat16(), bits, window, shape).float()*scale.float()
        weight = inverse(rotated, left, right)
        gu = (g*weight*v[:,None]).sum(0)
        gv = (g*weight*u[None,:]).sum(1)
        gr = adjoint(g*u[None,:]*v[:,None],left,right)*scale.float()
        m,n = shape
        tiles = gr.reshape(m//16,16,n//16,16).transpose(1,2).reshape(-1,256)
        gt = torch.zeros_like(table)
        for p,t in zip(packed.split(1024),tiles.split(1024)):
            gt.scatter_add_(0,trellis_states(p,bits,window).flatten(),t.flatten())
        return gt,gu,gv,None,None,None,None,None,None,None


def trellis_linear(linear, entry):
    """Also preserve any nested R50 residual BF16 boundaries when rebasing."""
    device = linear.weight.device
    shape = tuple(linear.weight.shape)
    class Tree(torch.nn.Module):
        def __init__(self, e):
            super().__init__(); self.template=e; self.kind=e['kind']
            if self.kind == 'centroid_residual':
                self.base=Tree(e['base'])
                self.register_buffer('left',e['left'].to(device))
                self.register_buffer('right',e['right'].to(device))
            elif self.kind in ('r48_qtip','r51_trellis_lut'):
                self.table=torch.nn.Parameter(e.get('table',lut3inst(e['window'])).float().to(device))
                self.su=torch.nn.Parameter(e['su'].float().to(device))
                self.sv=torch.nn.Parameter(e['sv'].float().to(device))
                for name in ('packed','scale','had_left','had_right'):
                    value=e[name]
                    self.register_buffer(name,None if value is None else value.to(device))
            else:
                raise ValueError('Learned-trellis parent must contain QTIP paths, got '+self.kind)

        def weight(self):
            if self.kind=='centroid_residual':
                return (self.base.weight().float()+self.left.float()@self.right.float()).bfloat16()
            return LearnedTrellisWeight.apply(self.table,self.su,self.sv,self.packed,self.scale,
                self.had_left,self.had_right,self.template['bits'],self.template['window'],shape)

        def entry(self):
            if self.kind=='centroid_residual':
                return dict(kind=self.kind,base=self.base.entry(),left=self.left.cpu(),right=self.right.cpu())
            return dict(self.template,kind='r51_trellis_lut',table=self.table.detach().bfloat16().cpu(),
                su=self.su.detach().bfloat16().cpu(),sv=self.sv.detach().bfloat16().cpu())

        def forward(self,x):
            return F.linear(x,self.weight().to(x.dtype),linear.bias)
    # Do not capture the full original Linear (and its several-GB aggregate
    # weights) in a closure after replacement; preserve only a frozen bias.
    result=Tree(entry)
    bias=None if linear.bias is None else linear.bias.detach()
    result.register_buffer('bias',bias)
    Tree.forward=lambda self,x:F.linear(x,self.weight().to(x.dtype),self.bias)
    return result


def decode_trellis(entry):
    table=entry['table'].bfloat16()
    rotated=tiled_values(entry['packed'],table,entry['bits'],entry['window'],entry['shape']).float()*entry['scale'].float()
    weight=inverse(rotated,entry['had_left'],entry['had_right'])
    return (weight*entry['su'].float()[None,:]*entry['sv'].float()[:,None]).bfloat16()
