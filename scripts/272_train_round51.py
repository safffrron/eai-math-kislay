#!/usr/bin/env python3
"""Dense full-vocab teacher CE, exact exports, one frozen parent per trajectory."""
import argparse
import gc
import json
import math
import time
import torch
from eaimath import frontier51 as f
from eaimath.learning51 import completion_loss
from eaimath.frontier38 import cpu_tree
from eaimath.model import load_model
from eaimath.week5_container import read_container


def train(name,device='cuda:0'):
    spec=f.TRAJECTORIES[name]
    if all(f.build_receipt(f'{name}_s{s}') for s in f.STEPS):
        if spec['method']=='pv':(f.ROOT/'learning'/name/'resume.pt').unlink(missing_ok=True)
        return
    torch.set_num_threads(8);torch.manual_seed(f.TRAIN_SEED)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    parent=f.package(spec['parent']);digest=f.sha(parent/'model.safetensors')
    bound=(dict(sha256=f.build_receipt(spec['parent'])['sha256']) if spec['parent'] in f.BUILDS
        else json.loads((f.DATA/'parents.json').read_text())[spec['parent']])
    if digest!=bound['sha256']:raise ValueError('Frozen parent changed')
    work=f.ROOT/'learning'/name;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=f.VERSION,recipe=spec,parent_sha=digest,data=f.sha(f.DATA/'manifest.json'),
        steps=f.STEPS,accum=f.ACCUM,seed=f.TRAIN_SEED,head_chunk=128,
        objective='sequence-mean full-vocabulary CE on real completion labels; prompt masked; sparse control64positions')
    cp=work/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=json.loads(json.dumps(contract)):raise ValueError('Training contract changed')
    f.atomic_json(cp,contract)
    cached=f.ROOT/'restores'/('parent_'+digest[:12])
    restore_name=cached.name if cached.exists() else 'train_'+name
    model_path,_=f.restorer().ready(restore_name,parent)
    model=load_model(str(model_path),device='cpu',multimodal=True)
    model.model.language_model.to(device);model.lm_head.to(device);model.tie_weights()
    model.model.language_model.set_attn_implementation('sdpa');model.config.use_cache=False
    payload,assets,_=read_container(parent,workers=4)
    pv=spec['method']=='pv'
    if pv:
        from eaimath.pv51 import install
        modules,optimizer=install(model,payload,spec['lr']);protected={}
    else:modules,protected=f.install(model,spec,payload)
    del payload,assets
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    initial={n:p.detach().bfloat16().cpu().clone() for n,p in parameters.items()}
    protected_ids={id(p) for p in protected.values()}
    groups=[dict(params=[p for p in parameters.values() if id(p) not in protected_ids],base_lr=spec['lr'])]
    if protected:groups.append(dict(params=list(protected.values()),base_lr=spec['protected_lr']))
    if not pv:optimizer=torch.optim.AdamW(groups,lr=spec['lr'],weight_decay=0.,foreach=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    rows=f.read_rows(f.DATA/'train.jsonl')
    if len(rows)!=max(f.STEPS)*f.ACCUM:raise ValueError('Expected one complete1536-example epoch')
    state_path=work/'resume.pt';start=0;history=[];validation_history=[];direct_labels=0;prefix_tokens=0
    if state_path.exists():
        saved=torch.load(state_path,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Resume contract changed')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer'])
        if pv:optimizer._update_dequantized_weights()
        start=saved['step'];history=saved['history']
        direct_labels=saved['direct_labels'];prefix_tokens=saved['prefix_tokens']
        validation_history=saved['validation_history']
        torch.set_rng_state(saved['rng'])
        if device.startswith('cuda'):torch.cuda.set_rng_state(saved['cuda_rng'],device)
        del saved
    def save(step):
        f.atomic_torch(state_path,dict(contract=contract,step=step,history=history,
            parameters={n:p.detach().cpu().clone() for n,p in parameters.items()},optimizer=cpu_tree(optimizer.state_dict()),
            direct_labels=direct_labels,prefix_tokens=prefix_tokens,rng=torch.get_rng_state(),
            validation_history=validation_history,
            cuda_rng=torch.cuda.get_rng_state(device) if device.startswith('cuda') else None))
    def validate(step):
        if any(r['step']==step for r in validation_history):return
        model.eval();values=[]
        # Fixed8 held-out examples,8k full-label CE at every snapshot. Diagnostic
        # only: never selects a checkpoint or vetoes HMMT generation.
        with torch.no_grad():
            for row in f.read_rows(f.DATA/'validation.jsonl')[:8]:
                ids,pos=f.training_view(row,dict(spec,context=8192,sparse=False),0)
                ids=torch.tensor(ids,device=device,dtype=torch.long);pos=pos.to(device)
                hidden=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
                values.append(float(completion_loss(hidden,model.lm_head.weight,ids,pos)))
        validation_history.append(dict(step=step,n=len(values),context=8192,ce=sum(values)/len(values)))
        print(f'[R51 {name}] diagnostic validation8 CE{sum(values)/len(values):.4f} at{step}; NOT a selector',flush=True)
        model.train()
    def export(step):
        candidate=f'{name}_s{step}'
        if f.build_receipt(candidate):return
        payload,assets,_=read_container(parent,workers=4)
        report=dict(contract=contract,step=step,history=history,direct_supervised_labels=direct_labels,
            validation_history=validation_history,
            bf16_trainable_values_changed=sum(int((p.detach().bfloat16().cpu()!=initial[n]).sum()) for n,p in parameters.items()),
            prefix_tokens=prefix_tokens,trainable_parameters=sum(p.numel() for p in parameters.values()),
            protected_tensors=len(protected),max_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None)
        if pv:
            report.update(discrete_updates=sum(int(q.beam_iteration) for q in modules.values()),
                last_step_changed_codes=history[-1].get('changed_codes',0) if history else 0,
                cpu_latent_master_parameters=sum(p.numel() for p in optimizer.straight_through_buffer_by_name.values()),
                algorithm='Pinned author PV optimizer; all200 full-model weight gradients; CPU FP32 latent masters/moments; GPU beam')
        payload=f.export_entries(payload,modules,protected,spec)
        result=f.publish(candidate,payload,assets,report)
        print(f'[R51 export] {candidate} {result["status"]}; {result["charged_directory_bytes"]:,}bytes; labels{direct_labels:,}',flush=True)
    if start==0:validate(0)
    if start in f.STEPS:
        validate(start);save(start);export(start)
    began=time.monotonic();model.train()
    for step in range(start,max(f.STEPS)):
        optimizer.zero_grad(set_to_none=True)
        # Linear16-update warmup then cosine; both ablation sides identical.
        factor=min(1.,(step+1)/16)*(.1+.9*.5*(1+math.cos(math.pi*step/max(f.STEPS))))
        lr=spec['lr']*factor
        for group in optimizer.param_groups:group['lr']=group['base_lr']*factor
        losses=[];labels=0;tokens=0;lengths=[]
        for micro in range(f.ACCUM):
            row=rows[step*f.ACCUM+micro]
            ids,pos=f.training_view(row,spec,step)
            ids=torch.tensor(ids,device=device,dtype=torch.long);pos=pos.to(device)
            hidden=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
            loss=completion_loss(hidden,model.lm_head.weight,ids,pos,chunk=128)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite CE; no skipped updates')
            (loss/f.ACCUM).backward()
            losses.append(float(loss.detach()));labels+=len(pos);tokens+=len(ids);lengths.append(len(ids))
            del hidden,loss,ids,pos
        norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
        optimizer.step();direct_labels+=labels;prefix_tokens+=tokens
        history.append(dict(step=step+1,ce=sum(losses)/len(losses),lr=lr,grad_norm=float(norm),
            direct_labels=labels,prefix_tokens=tokens,max_context=max(lengths),group_lrs=[g['lr'] for g in optimizer.param_groups]))
        if pv:history[-1]['changed_codes']=sum(q.changed_codes for q in modules.values())
        if (step+1)%16==0 or step==start:
            save(step+1)
            elapsed=time.monotonic()-began
            print(f'[R51 {name}] {step+1}/{max(f.STEPS)} updates; CE{history[-1]["ce"]:.4f}; '
                f'labels{direct_labels:,}; prefix{max(lengths)}; {elapsed/3600:.2f}h; '
                f'ETA~{elapsed/(step+1-start)*(max(f.STEPS)-step-1)/3600:.2f}h (observed rate, curriculum may slow)',flush=True)
        if step+1 in f.STEPS:
            validate(step+1);save(step+1);export(step+1)
    f.atomic_json(f.EVIDENCE/('train_'+name+'.json'),dict(status='TRAINED',contract=contract,
        direct_labels=direct_labels,prefix_tokens=prefix_tokens,history=history,validation_history=validation_history))
    if pv and all(f.build_receipt(f'{name}_s{s}') for s in f.STEPS):
        # Completed trajectory needs no ~50GB optimizer state. Both physical
        # model snapshots and the full learning history remain. Interrupted
        # trajectories keep their exact state; no blanket cleanup of old runs.
        state_path.unlink(missing_ok=True)
        print('[R51 PV] completed optimizer cache removed; both compressed snapshots retained',flush=True)
    # Remove only this worker's own reproducible BF16 copy, never shared parents.
    model=modules=protected=parameters=optimizer=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    if restore_name=='train_'+name:
        import shutil
        if model_path.is_dir() and not model_path.is_symlink() and (model_path/'r48-restore.json').exists():shutil.rmtree(model_path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=f.TRAJECTORIES);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();train(a.name,a.device)
