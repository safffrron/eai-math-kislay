"""R43 accepted discrete updates: project-native, PV-inspired, not PV replication.

Neither low calibration loss nor an accepted transaction implies better math.
Unseen generation remains the test. Inference uses the existing exact codec.
"""
from pathlib import Path
import math
import json
import random
from eaimath.frontier42 import A_PARENT, selected_positions, script, summary
from eaimath.frontier38 import SOURCE, R13, XGDN, atomic_json, atomic_torch, read_rows, write_rows, sha

ROOT=Path('checkpoints/r43')
DATA=Path('data/r43')
EVIDENCE=Path('experiments/rounds/r43_accepted_discrete/runtime')
RETAINED={
    'a_parent':Path('checkpoints/r42/packages/a_parent/model.safetensors'),
    'a_hidden':Path('checkpoints/r42/packages/a_hidden/model.safetensors'),
    'b_parent':Path('checkpoints/r42/packages/b_parent/model.safetensors'),
    'b_whole':Path('checkpoints/r42/packages/b_whole_weight/model.safetensors'),
    'b_tile':Path('checkpoints/r42/packages/b_tile_weight/model.safetensors'),
}
A_ARMS=('a_codes_all','a_codes_mlp','a_codes_gdn','a_centers')
B_ARMS=('b_exchange_kl','b_exchange_ce')
SNAPSHOTS=(192,768)
B_STEPS=96
FRACTION=.001
BACKTRACK=(1.,.25,.0625)
B_TARGET=1_720_000_000


def unpack_codes(entry):
    import torch
    from eaimath.pack import unpack_bits
    from eaimath.a_promotion import _unpack_trits
    n=math.prod(entry['shape'])
    if entry['levels']==3:return _unpack_trits(entry['codes'],n).byte().reshape(-1,entry['group'])
    return torch.from_numpy(unpack_bits(entry['codes'].numpy(),int(math.log2(entry['levels'])),n).copy()).byte().reshape(-1,entry['group'])


def packed_codes(entry,codes):
    import torch
    from eaimath.pack import pack_bits
    from eaimath.a_promotion import _pack_trits
    raw=codes.cpu().byte().numpy().reshape(-1)
    p=_pack_trits(raw) if entry['levels']==3 else torch.from_numpy(pack_bits(raw,int(math.log2(entry['levels']))).copy())
    return {**entry,'codes':p}


def code_proposal(entry,gradient,fraction=FRACTION):
    """Rank real BF16 center moves by g*delta + scaled quadratic trust cost.

    Only chunk-local scratch; no full weights x levels allocation. The curvature
    is a heuristic trust penalty, NOT a Fisher/Hessian estimate. Exact loss later
    decides whether a proposed small set is committed.
    """
    import torch
    if not 0<fraction<=1:raise ValueError('Invalid change fraction')
    grad=gradient.detach().float().reshape(-1,entry['group'])
    codes=unpack_codes(entry);centers=entry['centers'].bfloat16().float()
    limit=max(1,int(codes.numel()*fraction));indices=[];values=[];scores=[]
    for begin in range(0,len(codes),1024):
        c=centers[begin:begin+1024].to(grad.device);old=codes[begin:begin+1024].long().to(grad.device)
        g=grad[begin:begin+len(c)];w=c.gather(1,old)
        curve=.1*g.abs().mean()/w.abs().mean().clamp_min(1e-8)
        best=torch.zeros_like(g);new=old.clone()
        for j in range(c.shape[1]):
            delta=c[:,j:j+1]-w;cost=g*delta+.5*curve*delta.square()
            hit=cost<best;new.masked_fill_(hit,j);best=torch.minimum(best,cost)
        v,ix=torch.topk(best.flatten(),min(limit,best.numel()),largest=False)
        valid=v<0;ix=ix[valid]
        indices.append((ix+begin*entry['group']).cpu());values.append(new.flatten()[ix].byte().cpu());scores.append(v[valid].cpu())
    ix=torch.cat(indices);val=torch.cat(values);score=torch.cat(scores)
    order=torch.argsort(score,stable=True)[:limit]
    return dict(indices=ix[order],values=val[order],scores=score[order],weights=codes.numel())


def apply_proposal(entry,proposal,scale):
    codes=unpack_codes(entry).clone();k=min(len(proposal['indices']),max(1,int(len(proposal['indices'])*scale)))
    codes.view(-1)[proposal['indices'][:k]]=proposal['values'][:k]
    return packed_codes(entry,codes),k


def center_proposal(entry,gradient,scale):
    """Fixed-assignment bounded center control, using the same native gradient."""
    import torch
    codes=unpack_codes(entry).long().to(gradient.device)
    g=gradient.detach().float().reshape(codes.shape)
    c=entry['centers'].float().to(g.device)
    total=torch.zeros_like(c).scatter_add_(1,codes,g)
    norm=torch.zeros_like(c).scatter_add_(1,codes,g.abs())
    # At most 2% of this group's center range; no latent master/momentum drift.
    radius=(c.max(1).values-c.min(1).values).clamp_min(1e-8)[:,None]
    new=(c-.02*scale*radius*total/norm.clamp_min(1e-20)).bfloat16().cpu()
    return {**entry,'centers':new},int((new!=entry['centers'].bfloat16()).sum())


def accept(before,after):
    import math
    return (len(before)==len(after)>0 and all(math.isfinite(x) for x in before+after)
        and sum(after)<sum(before)-1e-6*len(before)
        and all(b<=a+max(1e-5,.01*abs(a)) for a,b in zip(before,after)))


def loss_for(student,teacher,row,device,ce_weight=.5,context=8192):
    import torch
    import torch.nn.functional as F
    ids=torch.tensor(row['ids'][:context],device=device)
    pos=selected_positions(len(ids),row['prompt_length'],64).to(device)
    if not len(pos):raise ValueError('Empty completion supervision')
    with torch.no_grad():
        target=teacher(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float().softmax(-1)
    logits=student(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float()
    kl=F.kl_div(logits.log_softmax(-1),target,reduction='batchmean')
    complete=len(row['ids'])<=context and row.get('ce_ok',True)
    ce=F.cross_entropy(logits,ids[pos+1]) if complete else logits.sum()*0
    return kl+ce_weight*ce


def values(student,teacher,rows,device,ce_weight=.5):
    import torch
    with torch.no_grad():return [float(loss_for(student,teacher,r,device,ce_weight)) for r in rows]


def models(restore,device):
    import torch
    from eaimath.model import load_model
    student=load_model(str(restore),device=device,multimodal=True)
    teacher=load_model(str(SOURCE),device=device,multimodal=True)
    for m in (student,teacher):
        m.requires_grad_(False);m.eval()
        for n,module in m.named_modules():
            if n.split('.')[-1] in ('visual','vision_tower'):module.to('cpu');break
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return student,teacher


def copy_entry(model,name,entry):
    import torch
    from eaimath.week5_restore import decode_entry
    with torch.no_grad():model.get_parameter(name).copy_(decode_entry(entry).to(model.get_parameter(name).device))


def disjoint_gsm_selection(sources,exclusion):
    """Four fixed instances per complete template in each variant, no rewriting."""
    import re
    grouped={};output=[];rejected=0
    for variant,rows in sources.items():
        for r in rows:
            if int(r['instance']) not in (0,1,2,3):continue
            grouped.setdefault((variant,str(r['id'])),[]).append(r)
    for (variant,template),rows in sorted(grouped.items()):
        if len(rows)!=4 or len({r['instance'] for r in rows})!=4:continue
        if any(exclusion.contains(r['question']) or exclusion.contains(r['original_question']) for r in rows):
            rejected+=1;continue
        for r in sorted(rows,key=lambda r:r['instance']):
            gold=r['answer'].rsplit('####',1)
            if len(gold)!=2 or not re.fullmatch(r'-?\d+(?:\.\d+)?',gold[-1].strip().replace(',','')):
                raise ValueError('Unexpected official GSM answer schema')
            output.append(dict(example_id=f'gsm43:{variant}:{template}:{r["instance"]}',problem=r['question'],
                answer=gold[-1].strip().replace(',',''),family=str(r['original_id']),variant=variant,
                template_id=template,instance=int(r['instance']),source='apple/GSM-Symbolic'))
    if not output:raise ValueError('No unexposed GSM template groups; do not substitute exposed data')
    return output,rejected
