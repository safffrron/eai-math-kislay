"""Bounded calibration and best-BF16-iterate AQLM, without old-run mutation."""
import random
import torch
from .additive51 import upstream,decode,REVISION


class LayerCaptured(Exception):pass


def capture(model,layer,modules,rows,device,length=4096,positions=256):
    values={n:[] for n in modules};handles=[]
    def hook(n):
        def take(module,inputs):
            x=inputs[0].detach().reshape(-1,inputs[0].shape[-1])
            idx=torch.linspace(0,len(x)-1,min(positions,len(x)),device=x.device).long()
            values[n].append(x[idx].cpu())
        return take
    def stop(*args):raise LayerCaptured()
    for n,m in modules.items():handles.append(m.register_forward_pre_hook(hook(n)))
    handles.append(layer.register_forward_hook(stop))
    try:
        with torch.no_grad():
            for row in rows:
                try:model.model.language_model(input_ids=torch.tensor(row['ids'][:length],device=device)[None],use_cache=False)
                except LayerCaptured:pass
                else:raise RuntimeError('Calibration missed layer')
    finally:
        for handle in handles:handle.remove()
    return {n:torch.cat(xs) for n,xs in values.items()}


def covariance(x,y=None,device='cpu'):
    y=x if y is None else y
    if len(x)!=len(y):raise ValueError('Unpaired teacher/student calibration')
    result=torch.zeros((x.shape[1],y.shape[1]),device=device)
    for a,b in zip(x.split(512),y.split(512)):
        result.addmm_(a.to(device).float().T,b.to(device).float())
    return result/len(x)


@torch.no_grad()
def deployed_error(reference,decoded,teacher_inputs,student_inputs=None):
    """Bounded actual BF16-weight error on calibration sites, not held-out score."""
    student_inputs=teacher_inputs if student_inputs is None else student_inputs
    positions=torch.linspace(0,len(teacher_inputs)-1,min(512,len(teacher_inputs))).long()
    decoded=decoded.to(reference.device).float();ref=reference.detach().float()
    numerator=denominator=0.
    for ids in positions.split(128):
        target=teacher_inputs[ids].to(reference.device).float()@ref.T
        actual=student_inputs[ids].to(reference.device).float()@decoded.T
        numerator+=float((actual-target).square().sum());denominator+=float(target.square().sum())
    return dict(calibration_output_nmse=numerator/max(denominator,1e-20),diagnostic_positions=len(positions),
        bf16_relative_weight_rmse=float((decoded-ref).norm()/ref.norm().clamp_min(1e-20)),
        diagnostic_scope='actual decoded BF16 weights on bounded TRAIN calibration positions; not held-out accuracy')


def fit_best(weight,h,books,seed=5201,epochs=2,steps=12,beam=4,group=16,nbits=8,kmeans_steps=20,points=256):
    torch.manual_seed(seed);reference=weight.detach().float()
    q=upstream()(reference_weight=reference,in_group_size=group,out_group_size=1,num_codebooks=books,
        nbits_per_codebook=nbits,codebook_value_nbits=16,scale_nbits=0,max_iter=kmeans_steps,
        max_points_per_centroid=points,devices=[weight.device],block_size_vals=2**24,verbose=False,use_faiss=False)
    optimizer=torch.optim.Adam([p for p in q.parameters() if p.requires_grad],lr=1e-4,betas=(0.,.95))
    def mse(w):
        d=w.float()-reference
        return ((d@h)*d).sum()/len(reference)
    def entry():
        return dict(kind='r51_aqlm',shape=list(weight.shape),group=group,codes=q.get_codes().detach().byte().cpu(),
            codebooks=q.get_codebooks().detach().squeeze(2).bfloat16().cpu(),scales=q.get_scales().detach().flatten().bfloat16().cpu())
    best=None;best_loss=float('inf');history=[];chosen=None
    def consider(label):
        nonlocal best,best_loss,chosen
        e=entry();gpu={k:v.to(weight.device) if isinstance(v,torch.Tensor) else v for k,v in e.items()}
        with torch.no_grad():loss=float(mse(decode(gpu)))
        if not torch.isfinite(torch.tensor(loss)):raise ValueError('Nonfinite BF16 AQLM reconstruction')
        history.append(dict(stage=label,bf16_mse=loss))
        if loss<best_loss:best,best_loss,chosen=e,loss,label
    consider('initial')
    for epoch in range(epochs):
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True);loss=mse(q())
            if not torch.isfinite(loss):raise ValueError('Nonfinite AQLM objective')
            loss.backward();optimizer.step();consider(f'epoch{epoch+1}_continuous{step+1}')
        q.beam_search_update_codes_(XTX=h,reference_weight=reference,beam_size=beam,dim_rng=random.Random(seed+epoch),verbose=False)
        consider(f'epoch{epoch+1}_beam')
    return best,dict(upstream=REVISION,initial_bf16_mse=history[0]['bf16_mse'],exported_bf16_mse=best_loss,
        selected_stage=chosen,history=history,lr=1e-4,num_codebooks=books,
        note='Best actual BF16 iterate including initialization; calibration-only selection, not task accuracy')
