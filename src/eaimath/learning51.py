"""Dense completion CE and trainable trellis tables, without CUDA extensions.

The LUT experiment starts at retained QTIP codes and quantization parameters.
CPU exports reproduce the parent's BF16 weights; device roundoff is audited.
It learns a full per-projection table and input/output factors with fixed paths.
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


class FrozenHeadKL(torch.autograd.Function):
    """Full-vocabulary KL(parent || student) at bounded, uniform completion sites."""
    @staticmethod
    def forward(ctx, hidden, head, reference, positions, chunk):
        if head.requires_grad or reference.requires_grad or len(reference)!=len(positions) or not len(positions):
            raise ValueError('Frozen head/reference and nonempty aligned KL sites required')
        gradient=torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        total=torch.zeros((),device=hidden.device,dtype=torch.float32)
        for pos,ref in zip(positions.split(chunk),reference.split(chunk)):
            lp=F.log_softmax(F.linear(ref,head).float(),-1)
            lq=F.log_softmax(F.linear(hidden[pos],head).float(),-1)
            prob=lp.exp();total+=(prob*(lp-lq)).sum()
            if gradient is not None:
                g=((lq.exp()-prob)/len(positions)).to(head.dtype)@head
                gradient.index_add_(0,pos,g.to(hidden.dtype))
        ctx.save_for_backward(gradient)
        return total/len(positions)

    @staticmethod
    def backward(ctx,grad):return ctx.saved_tensors[0]*grad,None,None,None,None,None


def parent_kl_loss(hidden,head,reference,positions,chunk=32):
    return FrozenHeadKL.apply(hidden,head,reference,positions,chunk)


def parent_hidden(language,reference,ids,positions):
    """Reuse frozen base buffers; swap only initial trainables for a no-grad pass.

    No second 4B model and no mutation of optimizer parameters. Keys preserve
    parametrizations when present. Teacher runs BEFORE the student's graph.
    """
    from torch.func import functional_call
    training=language.training
    try:
        language.eval()
        with torch.no_grad():
            return functional_call(language,reference,(),dict(input_ids=ids[None],use_cache=False),
                strict=False).last_hidden_state[0,positions].detach()
    finally:language.train(training)


def initialization_probe(language,head,ids):
    """Small real-model probe, not a claim of vLLM parity or CUDA capacity."""
    with torch.no_grad():
        h=language(input_ids=ids[None],use_cache=False).last_hidden_state[0]
        positions=torch.linspace(0,len(ids)-1,min(8,len(ids)),device=ids.device).long()
        return dict(hidden=h.float(),log_probs=F.log_softmax(F.linear(h[positions],head).float(),-1))


def compare_initialization(before,after,weight_audit=None):
    rel=float((after['hidden']-before['hidden']).square().mean().sqrt()/
        before['hidden'].square().mean().sqrt().clamp_min(1e-8))
    kl=float((before['log_probs'].exp()*(before['log_probs']-after['log_probs'])).sum(-1).mean())
    report=dict(hidden_relative_rmse=rel,parent_to_wrapped_kl=kl,
        scope='512-token HF source versus installed training representation; NOT HF/vLLM parity')
    # Hidden-state RMSE alone is not a weight-parity test for a recurrent BF16
    # model. A narrowly bounded exception needs independent evidence from ALL
    # 200 projections, not just a small KL or a larger unconditional threshold.
    verified=bool(weight_audit and len(weight_audit)==200 and
        all(r.get('verified_roundoff',False) for r in weight_audit.values()))
    rounding=verified and rel<=.05 and -1e-5<=kl<=.001
    if weight_audit is not None:
        report['weight_audit']=dict(projections=len(weight_audit),verified_roundoff=verified,
            worst=sorted(weight_audit.items(),key=lambda x:(not x[1].get('verified_roundoff',False),
                x[1].get('bf16_relative_rmse',float('inf'))),reverse=True)[:5])
    if not math_isfinite(rel,kl) or kl< -1e-5 or kl>.02 or (rel>.02 and not rounding) or (weight_audit is not None and not verified):
        raise RuntimeError('R51 initial representation differs from restored parent: '+str(report))
    report['acceptance']='VERIFIED_TRELLIS_ROUNDOFF' if rel>.02 else 'STANDARD_PROBE'
    return report


def math_isfinite(*values):
    import math
    return all(math.isfinite(v) for v in values)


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


def trellis_float(table,su,sv,packed,scale,left,right,bits,window,shape):
    rotated=tiled_values(packed,table.bfloat16(),bits,window,shape).float()*scale.float()
    return inverse(rotated,left,right)*su.bfloat16().float()[None,:]*sv.bfloat16().float()[:,None]


def check_trellis_roundoff(reference,cpu_float,device_float,contiguous):
    """One projection, no persistent dense copy. The CPU decoder is authoritative.

    First prove CPU BF16 reconstruction equals the loaded parent bit-for-bit.
    Then bound device differences BEFORE BF16 rounding, as well as after it.
    A changed code/scale/table is not excused merely because output KL is small.
    """
    reference=reference.detach().cpu();cpu_float=cpu_float.detach().cpu();device_float=device_float.detach().cpu()
    if reference.shape!=cpu_float.shape or reference.shape!=device_float.shape:
        return dict(verified_roundoff=False,reason='shape mismatch')
    finite=bool(torch.isfinite(cpu_float).all() and torch.isfinite(device_float).all() and torch.isfinite(reference).all())
    if not finite:return dict(verified_roundoff=False,reason='nonfinite weights')
    delta=device_float-cpu_float
    rel=float(delta.norm()/cpu_float.norm().clamp_min(1e-12))
    max_error=float(delta.abs().max());limit=1e-5*float(cpu_float.abs().max())+1e-10
    bf16=device_float.bfloat16();bfrel=float((bf16.float()-reference.float()).norm()/reference.float().norm().clamp_min(1e-12))
    exact=bool(torch.equal(cpu_float.bfloat16(),reference))
    return dict(verified_roundoff=bool(exact and contiguous and rel<=1e-5 and max_error<=limit and bfrel<=.001),
        cpu_matches_parent_exactly=exact,contiguous=bool(contiguous),fp32_relative_rmse=rel,
        fp32_max_abs_error=max_error,fp32_max_abs_limit=limit,bf16_relative_rmse=bfrel,
        bf16_changed_values=int((bf16!=reference).sum()),weight_values=reference.numel())


def audit_trellis_initialization(module,reference):
    """Executed once before a new trellis trajectory, never on every update."""
    if module.kind not in ('r48_qtip','r51_trellis_lut'):
        # Nested residuals have additional rounding boundaries. Do not extend
        # this exception to them without a separate numerical audit.
        return dict(verified_roundoff=False,reason='roundoff exception requires a pure trellis parent')
    with torch.no_grad():
        args=[module.table,module.su,module.sv,module.packed,module.scale,module.had_left,module.had_right]
        tail=[module.template['bits'],module.template['window'],module.template['shape']]
        cpu=trellis_float(*[None if t is None else t.detach().cpu() for t in args],*tail)
        gpu=trellis_float(*args,*tail)
        return check_trellis_roundoff(reference,cpu,gpu,module.weight().is_contiguous())


class LearnedTrellisWeight(torch.autograd.Function):
    """BF16 export arithmetic; CPU/CUDA rounding may differ. Analytic STE."""
    @staticmethod
    def forward(ctx, table, su, sv, packed, scale, left, right, bits, window, shape):
        ctx.args = bits, window, shape
        ctx.save_for_backward(table, su, sv, packed, scale, left, right)
        # inverse() ends in a transpose. Preserve the row-major layout of the
        # offline BF16 restore, not just its values: F.linear can select a
        # different GEMM/reduction for column-major weights even with TF32 off.
        # Small BF16 differences then propagate through the recurrent layers.
        return trellis_float(table,su,sv,packed,scale,left,right,bits,window,shape).bfloat16().contiguous()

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
                return (self.base.weight().float()+self.left.float()@self.right.float()).bfloat16().contiguous()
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
