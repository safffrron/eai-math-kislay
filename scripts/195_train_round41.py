#!/usr/bin/env python3
"""Full-vocabulary solution KD/CE with matched hidden/relational/horizon arms."""
import argparse
import json
import time
import torch
import torch.nn.functional as F
from eaimath.frontier41 import *
from eaimath.frontier38 import language,set_module,make_centroid_linear
from eaimath.model import load_model,load_tokenizer


def loss_for(student,teacher,row,spec,device,validation=False):
    length=16384 if validation else spec['context']
    ids=torch.tensor(row['ids'][:length],device=device)
    pos=selected_positions(len(ids),row['prompt_length'],128).to(device)
    if not len(pos):raise ValueError('No supervised completion positions')
    states={};handles=[]
    def hook(key):
        def capture(module,inputs,output):states[key]=output[0,pos].float()
        return capture
    if spec['hidden'] or spec['relation']:
        handles=[language(teacher).norm.register_forward_hook(hook('teacher')),
                 language(student).norm.register_forward_hook(hook('student'))]
    try:
        with torch.no_grad():
            target=teacher(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float().softmax(-1)
        logits=student(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float()
        kl=F.kl_div(logits.log_softmax(-1),target,reduction='batchmean')
        complete=len(row['ids'])<=length
        ce=F.cross_entropy(logits,ids[pos+1]) if complete else logits.sum()*0
        hidden=logits.sum()*0;relation=logits.sum()*0
        if spec['hidden']:hidden=(1-F.cosine_similarity(states['student'],states['teacher'].detach(),dim=-1)).mean()
        if spec['relation']:relation=relational_loss(states['student'],states['teacher'])
        total=kl+.5*ce+spec['hidden']*hidden+spec['relation']*relation
        return total,dict(kl=float(kl.detach()),ce=float(ce.detach()),hidden=float(hidden.detach()),
            relation=float(relation.detach()),complete=complete,positions=len(pos),context_tokens=len(ids))
    finally:
        for h in handles:h.remove()


def export_lora_payload(student,payload):
    # R39/A uses entries; the physical Week5 B source uses state_dict.
    entries=payload.get('entries',payload.get('state_dict'))
    if not entries:raise ValueError('Missing compressed source entries')
    changed=0
    for n,m in student.base_model.model.named_modules():
        if not hasattr(m,'lora_A') or 'default' not in m.lora_A:continue
        key=n+'.weight'
        if key not in entries:raise KeyError(f'Uncharged LoRA target {key}')
        entries[key]=dict(kind='centroid_residual',base=entries[key],
            left=(m.lora_B['default'].weight.detach().float()*m.scaling['default']).cpu(),
            right=m.lora_A['default'].weight.detach().float().cpu())
        changed+=1
    if not changed:raise RuntimeError('No adapter matrices exported')
    return payload


def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=A_ARMS+B_ARMS);p.add_argument('--device',default='cuda:0');args=p.parse_args()
    arm=args.arm;spec=SPECS[arm];is_a=arm in A_ARMS
    torch.set_num_threads(8);torch.manual_seed(4103)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    train=read_rows(DATA/('a_train.jsonl' if is_a else 'b_train.jsonl'))
    val=read_rows(DATA/('a_val.jsonl' if is_a else 'b_val.jsonl'))
    if not is_a and json.loads((EVIDENCE/'acquisition.json').read_text())['status']!='READY':
        raise RuntimeError('B acquisition inadequate: runner must explicitly skip, not train tiny pool')
    work=ROOT/'learning'/arm;work.mkdir(parents=True,exist_ok=True)
    parent=A_PARENT if is_a else B_PARENT
    contract=dict(version=1,arm=arm,spec=spec,parent=sha(parent),data=sha(DATA/'manifest.json'),
        train=sha(DATA/('a_train.jsonl' if is_a else 'b_train.jsonl')),
        val=sha(DATA/('a_val.jsonl' if is_a else 'b_val.jsonl')),positions=128,vocabulary='full',seed=4103,lr=1e-5,
        adapter_rank=None if is_a else B_RANK)
    saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False) if (work/'resume.pt').exists() else None
    if saved and saved['contract']!=contract:raise RuntimeError('Frozen R41 training contract changed')
    names=[];payload=None
    student=load_model(str(SOURCE if is_a else ROOT/'restores/week5_b'),device=args.device,multimodal=True)
    if is_a:
        payload=torch.load(A_PARENT,map_location='cpu',weights_only=False)
        install_payload(student,payload,load_tokenizer(str(SOURCE)));student.requires_grad_(False)
        for key,entry in payload['entries'].items():
            if entry['kind']=='learned_centroids':
                name=key.removesuffix('.weight');set_module(student,name,make_centroid_linear(student.get_submodule(name),entry));names.append(name)
    else:
        from peft import LoraConfig,get_peft_model
        from eaimath.peft_compat import prepare_dense_lora_dispatch
        from eaimath.frontier37 import target_modules
        prepare_dense_lora_dispatch(student)
        student=get_peft_model(student,LoraConfig(r=B_RANK,lora_alpha=B_RANK,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
            target_modules=target_modules('all'),exclude_modules=r'.*(visual|mtp).*'))
    named={n:v for n,v in student.named_parameters() if v.requires_grad}
    if not named:raise RuntimeError('No trainable parameters')
    optimizer=torch.optim.AdamW(named.values(),lr=1e-5,weight_decay=0.,foreach=False)
    def snapshot():return {n:v.detach().cpu().clone() for n,v in named.items()}
    def apply(values):
        with torch.no_grad():
            for n,v in named.items():v.copy_(values[n])
    start=0;history=[];best=float('inf');best_step=0
    if saved:
        apply(saved['parameters']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['step'];history=saved['history'];best=saved['best'];best_step=saved['best_step']
    del saved
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    teacher=load_model(str(SOURCE),device=args.device,multimodal=True);teacher.requires_grad_(False);teacher.eval()
    for model in (student,teacher):
        for n,m in model.named_modules():
            if n.split('.')[-1] in ('visual','vision_tower'):m.to('cpu');break
    if str(args.device).startswith('cuda'):torch.cuda.empty_cache()
    order=training_order(train,spec['steps'],arm=='b_balanced')
    def validate(step):
        nonlocal best,best_step
        student.eval();groups={}
        with torch.no_grad():
            for row in val:
                _,stats=loss_for(student,teacher,row,spec,args.device,True)
                groups.setdefault(row.get('region','all'),[]).append(stats)
        means={k:sum(x['kl']+.5*x['ce'] for x in values)/len(values) for k,values in groups.items()}
        metric=sum(means.values())/len(means)
        report=dict(step=step,validation=metric,strata=means,validation_rows={k:len(v) for k,v in groups.items()})
        history.append(report)
        if metric<best:best,best_step=metric,step;atomic_torch(work/'best.pt',snapshot())
        student.train();print(f'[R41 {arm}] {json.dumps(report)} best={best_step}',flush=True)
    if not start:validate(0)
    started=time.time();recent=[]
    for step in range(start,spec['steps']):
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu(pin_memory=str(args.device).startswith('cuda')):
            loss,stats=loss_for(student,teacher,train[order[step]],spec,args.device)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite R41 training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(named.values(),1.);optimizer.step();recent.append(stats)
        if (step+1)%512==0 or step+1==spec['steps']:validate(step+1)
        if (step+1)%128==0 or step+1==spec['steps']:
            history.append(dict(step=step+1,train={k:sum(r[k] for r in recent)/len(recent) for k in recent[0]}));recent=[]
            atomic_torch(work/'resume.pt',dict(contract=contract,step=step+1,parameters=snapshot(),optimizer=optimizer.state_dict(),history=history,best=best,best_step=best_step))
            print(f'[R41 {arm}] {step+1}/{spec["steps"]}, {(time.time()-started)/3600:.1f}h',flush=True)
    apply(torch.load(work/'best.pt',map_location='cpu',weights_only=False))
    if is_a:
        payload={**payload,'entries':{**payload['entries'],**{n+'.weight':student.get_submodule(n).entry() for n in names}}}
    else:
        from eaimath.week5_container import read_container
        payload=export_lora_payload(student,read_container(B_PARENT.parent)[0])
    artifact=ROOT/'artifacts'/f'{arm}.pt';atomic_torch(artifact,payload)
    visits=order[:best_step]
    report=dict(status='complete',contract=contract,history=history,best_step=best_step,raw_bytes=artifact.stat().st_size,sha256=sha(artifact),
        trainable_parameters=sum(p.numel() for p in named.values()),trainable_dtypes=sorted({str(p.dtype) for p in named.values()}),
        pool_unique=len({r['example_id'] for r in train}),visited_unique=len({train[i]['example_id'] for i in visits}),
        hard_visited_unique=len({train[i]['example_id'] for i in visits if train[i].get('region')=='hard'}),
        hard_updates=sum(train[i].get('region')=='hard' for i in visits),
        memory='checkpointing + saved-tensor CPU offload + inactive vision CPU; no changed loss/context on OOM',
        export='A exact BF16 codebooks; B FP32 factors with BF16(base + B@A), charged inside payload')
    atomic_json(EVIDENCE/f'{arm}_training.json',report)


if __name__=='__main__':main()
