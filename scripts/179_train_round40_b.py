#!/usr/bin/env python3
"""Independent full/repair pools and controlled hard/anchor sampling."""
import argparse
import json
import random
import torch
from eaimath.frontier40 import *


def main():
    from peft import LoraConfig,get_peft_model
    from eaimath.model import load_model
    from eaimath.peft_compat import prepare_dense_lora_dispatch
    from eaimath.frontier37 import target_modules
    loss_fn = script('164_train_round38_b').record_loss
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=B_ARMS)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(4007)
    model=load_model(str(ROOT/'restores/x_gdn'),device=args.device,multimodal=True)
    prepare_dense_lora_dispatch(model)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=8,lora_dropout=0.,bias='none',
        task_type='CAUSAL_LM',target_modules=target_modules('all'),exclude_modules=r'.*(visual|mtp).*'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    model.r38_keep=torch.tensor(sorted(json.loads(Path(str(XGDN)+'.keep_ids.json').read_text())),device=args.device)
    train=read_rows(DATA/f'b_{args.arm}_train.jsonl')
    val=read_rows(DATA/f'b_{args.arm}_val.jsonl')
    assert not {r['example_id'] for r in train}&{r['example_id'] for r in val}
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(named.values(),lr=1e-5,weight_decay=0.,foreach=False)
    order=training_order(train,args.arm!='full_uniform')
    if len({r['example_id'] for r in train if r['region']=='hard'})<8:
        raise RuntimeError('This arm has insufficient hard examples; runner must report an explicit skip')
    work=ROOT/'learning'/f'b_{args.arm}'
    work.mkdir(parents=True,exist_ok=True)
    resume=work/'resume.pt'
    contract={'base':sha(XGDN),'train':sha(DATA/f'b_{args.arm}_train.jsonl'),'val':sha(DATA/f'b_{args.arm}_val.jsonl'),'steps':len(order),'version':1}
    def snapshot():
        return {n:p.detach().cpu().clone() for n,p in named.items()}
    def apply(state):
        with torch.no_grad():
            for n,p in named.items():
                p.copy_(state[n])
    start,best,best_step,history=0,float('inf'),0,[]
    if resume.exists():
        saved=torch.load(resume,map_location=args.device,weights_only=False)
        assert saved['contract']==contract,'B training contract changed'
        apply(saved['parameters'])
        optimizer.load_state_dict(saved['optimizer'])
        start,best,best_step,history=saved['step'],saved['best'],saved['best_step'],saved['history']
        del saved
    def validate(step):
        nonlocal best,best_step
        model.eval()
        with torch.no_grad():
            values=[float(loss_fn(model,r,args.device)) for r in val]
        grouped={key:[v for v,r in zip(values,val) if r['region']==key] for key in ('hard','anchor')}
        if not all(grouped.values()):raise RuntimeError('Need hard and anchor validation strata')
        means={k:sum(v)/len(v) for k,v in grouped.items()}
        ce=.5*(means['hard']+means['anchor'])
        history.append({'step':step,'val_macro_ce':ce,'hard_ce':means['hard'],'anchor_ce':means['anchor'],
                        'hard_val_n':len(grouped['hard'])})
        if ce<best:
            best,best_step=ce,step
            atomic_torch(work/'best.pt',snapshot())
        model.train()
        print(f'[R40 B {args.arm}] step{step}/{len(order)} validation CE={ce:.5f}; best={best_step}',flush=True)
    if start==0:
        validate(0)
    recent=[]
    for step in range(start,len(order)):
        optimizer.zero_grad(set_to_none=True)
        loss=loss_fn(model,train[order[step]],args.device)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite B CE')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(named.values(),1.)
        optimizer.step()
        recent.append(float(loss.detach()))
        if (step+1)%max(64,64*(len(order)//256))==0 or step+1==len(order):
            validate(step+1)
        if (step+1)%128==0 or step+1==len(order):
            history.append({'step':step+1,'train_ce':sum(recent)/len(recent)})
            recent=[]
            atomic_torch(resume,{'contract':contract,'parameters':snapshot(),'optimizer':optimizer.state_dict(),
                'step':step+1,'best':best,'best_step':best_step,'history':history})
            atomic_json(EVIDENCE/f'b_{args.arm}_training.json',{'status':'training','history':history,'step':step+1})
            print(f'[R40 B {args.arm}] {step+1}/{len(order)}',flush=True)
    apply(torch.load(work/'best.pt',map_location='cpu',weights_only=False))
    model.save_pretrained(ROOT/'adapters'/args.arm,safe_serialization=True,save_embedding_layers=False)
    atomic_json(EVIDENCE/f'b_{args.arm}_training.json',{'status':'complete','history':history,'best_step':best_step,
        'unique_train':len(train),'unique_val':len(val),'steps':len(order),
        'target_modules':target_modules('all'),'target_scope':'MLP plus GDN projections; full-attention linears excluded',
        'trainable_parameters':sum(p.numel() for p in named.values()),
        'supervised_tokens':sum(len(train[i]['targets']) for i in order),
        'hard_unique':sum(r['region']=='hard' for r in train),'hard_updates':sum(train[i]['region']=='hard' for i in order),
        'selection':'equal hard/anchor validation CE, including step0','contract':contract})


if __name__=='__main__':
    main()
