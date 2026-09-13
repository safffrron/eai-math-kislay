#!/usr/bin/env python3
"""Whole-model KD with rotating latent-weight QAT or hidden-state supervision."""
import argparse
from contextlib import nullcontext
import json
import random
import re
import time
import torch
import torch.nn.functional as F
from eaimath.frontier40 import *
from eaimath.frontier38 import set_module,make_centroid_linear,recursive_bytes,language
from eaimath.model import load_model,load_tokenizer


def loss_for(student,teacher,row,keep,arm,device):
    ids=torch.tensor(row['ids'][:8192],device=device)
    pos=selected_positions(len(ids),row['prompt_length'],256).to(device)
    if not len(pos):raise ValueError('Prompt leaves no completion labels')
    states={}; handles=[]
    def hook(key):
        def capture(module,inputs,output):
            tensor=output[0] if isinstance(output,(tuple,list)) else output
            states[key]=tensor[0,pos].float()
        return capture
    if arm=='hidden_kd':
        # Final decoder norm is outside the per-layer checkpoint region. A
        # layer hook removed before backward would change recomputation saves.
        handles=[language(teacher).norm.register_forward_hook(hook('teacher')),
                 language(student).norm.register_forward_hook(hook('student'))]
    try:
        with torch.no_grad():
            target=teacher(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0][:,keep].float().softmax(-1)
        logits=student(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0][:,keep].float()
        kl=F.kl_div(logits.log_softmax(-1),target,reduction='batchmean')
        hidden=logits.sum()*0.;ce=logits.sum()*0.
        if arm=='hidden_kd':
            hidden=(1-F.cosine_similarity(states['student'],states['teacher'].detach(),dim=-1)).mean()
        complete=len(row['ids'])<=8192
        if arm=='diverse_answer' and complete:
            labels=ids[pos+1];mapped=torch.searchsorted(keep,labels)
            mask=(mapped<len(keep))&(keep[mapped.clamp_max(len(keep)-1)]==labels)
            if mask.any():ce=F.cross_entropy(logits[mask],mapped[mask])
        return kl+.1*hidden+.5*ce,{'kl':float(kl.detach()),'hidden_cosine_loss':float(hidden.detach()),
            'ce':float(ce.detach()),'complete':complete,'positions':len(pos),'context_tokens':len(ids)}
    finally:
        for h in handles:h.remove()


def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=A_ARMS);p.add_argument('--steps',type=int,default=2048);p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if args.steps%64:raise ValueError('Use complete64-step blocks for resumable assignment commits')
    torch.set_num_threads(8);torch.manual_seed(4003)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    tokenizer=load_tokenizer(str(SOURCE));encode=script('170_train_round39_a').encode
    train=encode(tokenizer,read_rows(DATA/('a_repeat.jsonl' if args.arm=='repeat_kd' else 'a_train.jsonl')))
    val=encode(tokenizer,read_rows(DATA/'a_val.jsonl'))
    train=[r for r in train if r['prompt_length']<1400];val=[r for r in val if r['prompt_length']<1400]
    if len(train)<256 or len(val)<64:raise RuntimeError('Insufficient encoded source train/val')
    work=ROOT/'learning'/('a_'+args.arm);work.mkdir(parents=True,exist_ok=True)
    contract={'parent':sha(A_PARENT),'data':sha(DATA/'manifest.json'),'arm':args.arm,'steps':args.steps,'version':1,
        'context':8192,'positions':256,'centroid_lr':1e-5,'master_lr':1e-4,'master_block_steps':64,
        'hidden_weight':.1 if args.arm=='hidden_kd' else 0.,'ce_weight':.5 if args.arm=='diverse_answer' else 0.,'seed':4003}
    saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False) if (work/'resume.pt').exists() else None
    if saved and saved['contract']!=contract:raise RuntimeError('R40 A resume contract changed')
    payload=saved['payload'] if saved else torch.load(A_PARENT,map_location='cpu',weights_only=False)
    student=load_model(str(SOURCE),device=args.device,multimodal=True);install_payload(student,payload,tokenizer);student.requires_grad_(False)
    names=[]
    for key,entry in payload['entries'].items():
        if entry['kind']=='learned_centroids':
            name=key.removesuffix('.weight');set_module(student,name,make_centroid_linear(student.get_submodule(name),entry));names.append(name)
    params=[student.get_submodule(n).centers for n in names]
    if saved:
        # Deployment codebooks are BF16; retain FP32 optimizer iterates for an
        # exact training resume rather than repeatedly rounding them on restart.
        with torch.no_grad():
            for n in names:student.get_submodule(n).centers.copy_(saved['centroids'][n])
    optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.,foreach=False)
    if saved:optimizer.load_state_dict(saved['optimizer'])
    start=saved['step'] if saved else 0;history=saved['history'] if saved else [];best=saved['best'] if saved else float('inf');best_step=saved['best_step'] if saved else 0
    del saved
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    teacher=load_model(str(SOURCE),device=args.device,multimodal=True);teacher.requires_grad_(False);teacher.eval()
    if args.arm=='block_qat':
        # Text-only training never executes either vision tower. Keep the
        # architecture intact but do not reserve CUDA memory for these weights.
        for model in (student,teacher):
            for name,module in model.named_modules():
                if name.split('.')[-1] in ('visual','vision_tower'):
                    module.to('cpu')
                    break
        if str(args.device).startswith('cuda'):torch.cuda.empty_cache()
        print('[R40 block_qat] bounded nearest-center scratch; inactive vision on CPU; '
              'saved backward tensors offloaded to CPU. Same 8192-token objective, '
              '64-step blocks and optimizer settings.',flush=True)
    keep=payload['keep_ids'].long().sort().values.to(args.device)
    layers=sorted(set(int(re.search(r'\.layers\.(\d+)\.',n)[1]) for n in names))
    order=[]
    for epoch in range(1+args.steps//len(train)):
        ix=list(range(len(train)));random.Random(4004+epoch).shuffle(ix);order+=ix
    def snapshot():
        return {**payload,'entries':{**payload['entries'],**{n+'.weight':student.get_submodule(n).entry() for n in names}}}
    def validate(step):
        nonlocal best,best_step
        student.eval()
        with torch.no_grad():
            values=[loss_for(student,teacher,r,keep,'diverse_answer',args.device)[1] for r in val]
        # Common selector across all arms, separate KL/CE evidence retained.
        report={'step':step,**{k:sum(r[k] for r in values)/len(values) for k in ('kl','ce','complete')}}
        metric=report['kl']+.5*report['ce'];report['common_val']=metric;history.append(report)
        if metric<best:best,best_step=metric,step;atomic_torch(work/'best.pt',snapshot())
        student.train();print(f'[R40 A {args.arm}] validation {json.dumps(report)} best={best_step}',flush=True)
    if not start:validate(0)
    started=time.time()
    for block_start in range(start,args.steps,64):
        originals={};master_opt=None
        if args.arm=='block_qat':
            layer=layers[(block_start//64)%len(layers)]
            for n in names:
                if f'.layers.{layer}.' in n:
                    originals[n]=student.get_submodule(n);set_module(student,n,begin_block(originals[n]))
            masters=[student.get_submodule(n).master for n in originals]
            master_opt=torch.optim.AdamW(masters,lr=1e-4,weight_decay=0.,foreach=False)
        recent=[]
        for step in range(block_start,block_start+64):
            optimizer.zero_grad(set_to_none=True)
            if master_opt:master_opt.zero_grad(set_to_none=True)
            # Offload autograd-saved tensors, not model parameters or precision.
            # This supplies headroom for latent weights/Adam state on a 48GiB
            # card without shortening the scientific context or changing loss.
            offload=torch.autograd.graph.save_on_cpu(pin_memory=True) if args.arm=='block_qat' else nullcontext()
            with offload:
                loss,stats=loss_for(student,teacher,train[order[step]],keep,args.arm,args.device)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite A loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.)
            if master_opt:torch.nn.utils.clip_grad_norm_(masters,1.)
            optimizer.step()
            if master_opt:master_opt.step()
            recent.append(stats)
        changes={}
        for n,old in originals.items():
            frozen,fraction=end_block(student.get_submodule(n),old);set_module(student,n,frozen);changes[n]=fraction
        del master_opt,originals
        if args.arm=='block_qat':del masters
        report={'step':block_start+64,'train':{k:sum(r[k] for r in recent)/len(recent) for k in recent[0]},'assignment_changes':changes}
        history.append(report)
        if (block_start+64)%512==0 or block_start+64==args.steps:validate(block_start+64)
        atomic_torch(work/'resume.pt',{'contract':contract,'payload':snapshot(),'optimizer':optimizer.state_dict(),
            'centroids':{n:student.get_submodule(n).centers.detach().cpu().clone() for n in names},
            'step':block_start+64,'history':history,'best':best,'best_step':best_step})
        atomic_json(EVIDENCE/f'a_{args.arm}_training.json',{'status':'training','history':history})
        print(f'[R40 A {args.arm}] {block_start+64}/{args.steps} | {(time.time()-started)/3600:.2f}h | code change mean={sum(changes.values())/max(1,len(changes)):.6f}',flush=True)
    exported=torch.load(work/'best.pt',map_location='cpu',weights_only=False)
    exported['training']={**contract,'best_step':best_step,'unique_train':len(train),'unique_val':len(val),
        'memory_policy':'chunked_assignment_cpu_saved_tensors_vision_cpu' if args.arm=='block_qat' else 'unchanged'}
    artifact=ROOT/'artifacts'/f'a_{args.arm}.pt';atomic_torch(artifact,exported)
    report={**exported['training'],'history':history,'status':'complete','disk_bytes':artifact.stat().st_size,
        'tensor_bytes':recursive_bytes(exported),'margin_bytes':A_CEILING-artifact.stat().st_size,'sha256':sha(artifact)}
    atomic_json(EVIDENCE/f'a_{args.arm}_training.json',report);atomic_json(Path(str(artifact)+'.json'),report)
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)

if __name__=='__main__':main()
