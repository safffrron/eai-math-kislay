"""Pinned PV-Tuning optimizer with a native-Qwen, portable-BF16 AQ adapter.

Full-model completion gradients update the latent weights, codebooks, scales,
and integer assignments. This is not the PTQ beam search in additive51.
CPU latent masters/moments bound GPU memory; the forwards/backwards and discrete
beam search run on GPU. We do not reproduce the paper's dataset/hyperparameters.
"""
import importlib
import math
import random
import torch
from .additive51 import upstream, AdditiveWeight


def quantized(entry, device, *, seed=5101, root=None):
    Base=upstream(root)
    class PortableWeight(Base):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.out_features,self.in_features=entry['shape']
            self.out_group_size=1;self.in_group_size=entry['group']
            self.num_codebooks=len(entry['codebooks']);self.codebook_size=entry['codebooks'].shape[1]
            self.nbits_per_codebook=int(math.log2(self.codebook_size))
            self.codebook_value_nbits=16;self.codebook_value_num_groups=1
            self.scale_nbits=0;self.scales_are_lossless=True;self.straight_through_gradient=False
            self.codes_storage=None
            self.codes=torch.nn.Parameter(entry['codes'].to(device).clone(),requires_grad=False)
            self.codebooks=torch.nn.Parameter(entry['codebooks'].float().to(device)[:,:,None,:])
            self.scales=torch.nn.Parameter(entry['scales'].float().to(device)[:,None,None,None])
            self.register_buffer('beam_iteration',torch.tensor(0,dtype=torch.long,device=device))
            self.changed_codes=0
        def get_codebooks(self):return self.codebooks.bfloat16().float()
        def get_scales(self):return self.scales.bfloat16().float()
        def forward(self,selection=...):
            return AdditiveWeight.apply(self.codebooks[:,:,0,:],self.scales[selection].reshape(-1),self.codes[selection])
        @torch.no_grad()
        def beam_search_update_codes_(self,*,reference_weight,**kwargs):
            # Upstream defaults to Random(None); bind it to a persisted update
            # number so an interrupted PV trajectory actually resumes its RNG.
            kwargs['dim_rng']=random.Random(seed+int(self.beam_iteration))
            before=self.codes.clone()
            result=super().beam_search_update_codes_(reference_weight=reference_weight.to(self.codes.device),**kwargs)
            self.changed_codes=int((before!=self.codes).sum());self.beam_iteration.add_(1)
            return result
        def entry(self):
            return dict(entry,codes=self.codes.detach().cpu().clone(),
                codebooks=self.codebooks.detach()[:,:,0,:].bfloat16().cpu(),
                scales=self.scales.detach().reshape(-1).bfloat16().cpu())
    return PortableWeight()


def optimizer(weights,quantized_weights,lr,*,cpu_masters=True,beam=2,max_change=.01):
    """Use the author's optimizer, not a homemade approximation of its step."""
    Optimizer=importlib.import_module('src.pv_optimizer').StraightThroughAdamW
    opt=Optimizer(weights,quantized_weights,update_non_quantized_parameters=None,
        update_codebooks_and_scales=dict(lr=lr,base_lr=lr),update_codes=dict(lr=lr,base_lr=lr),
        delta_decay=0.,beam_size=beam,max_code_change_per_step=max_change,
        straight_through_buffer_dtype=torch.float32,weight_decay=0.,eps=1e-8,compute_dtype=torch.float32,
        exp_avg_dtype=torch.float32,exp_avg_sq_dtype=torch.float32,verbose=False)
    if cpu_masters:
        # Parameter identity is preserved: upstream name mappings and Adam
        # groups still point to the same objects. delta_decay=0 avoids mixing
        # device locations; only one reference matrix is staged for each beam.
        for p in opt.straight_through_buffer_by_name.values():p.data=p.data.cpu()
    return opt


def install(model,payload,lr,*,root=None,expected=200):
    from . import frontier51 as f
    model.requires_grad_(False);weights={};modules={}
    entries=payload.get('entries',payload.get('state_dict'))
    for name,layer in model.named_modules():
        if isinstance(layer,torch.nn.Linear) and f.old.old.old.tensor_role(name+'.weight') in ('mlp','gdn','attention'):
            entry=entries[name+'.weight']
            if entry['kind']!='r51_aqlm':raise ValueError('PV needs a physical AQLM parent')
            q=quantized(entry,layer.weight.device,seed=f.TRAIN_SEED+len(modules)*10000,root=root)
            with torch.no_grad():
                if not torch.equal(q(),layer.weight):raise ValueError('PV parent decode mismatch: '+name)
            layer.weight.requires_grad_(True);weights[name+'.weight']=layer.weight;modules[name]=q
    if len(modules)!=expected:raise ValueError(f'PV expected {expected} projections, found {len(modules)}')
    opt=optimizer(weights,{n+'.weight':q for n,q in modules.items()},lr)
    return modules,opt


def smoke(root=None):
    from .additive51 import decode
    torch.manual_seed(51)
    e=dict(kind='r51_aqlm',shape=[8,16],group=4,codes=torch.randint(0,8,(8,4,2),dtype=torch.uint8),
        codebooks=(torch.randn(2,8,4)*.1).bfloat16(),scales=torch.ones(8).bfloat16())
    q=quantized(e,'cpu',root=root);w=torch.nn.Parameter(decode(e));opt=optimizer({'w':w},{'w':q},.15,max_change=1.)
    assert torch.equal(q(),w)
    for _ in range(2):
        opt.zero_grad();(w.float()-1).square().mean().backward();opt.step()
        assert torch.equal(w,decode(q.entry()))
    assert q.changed_codes>0
    # Actual upstream state restore, including code search order and CPU master.
    import copy
    state=copy.deepcopy(opt.state_dict());q2=quantized(e,'cpu',root=root)
    w2=torch.nn.Parameter(decode(e));opt2=optimizer({'w':w2},{'w':q2},.15,max_change=1.)
    opt2.load_state_dict(state);opt2._update_dequantized_weights()
    for o,p in ((opt,w),(opt2,w2)):
        o.zero_grad();p.float().square().mean().backward();o.step()
    assert torch.equal(w,w2) and torch.equal(q.codes,q2.codes)
    print('[R51 PV] author optimizer, full gradients, changed integer codes, exact BF16 export/resume PASS',flush=True)
