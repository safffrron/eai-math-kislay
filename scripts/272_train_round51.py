#!/usr/bin/env python3
"""Dense full-vocab teacher CE, exact exports, one frozen parent per trajectory."""
import argparse
import gc
import json
import math
import time
import torch
from eaimath import frontier51 as f
from eaimath.learning51 import (completion_loss,parent_hidden,parent_kl_loss,
    initialization_probe,compare_initialization)
from eaimath.frontier38 import cpu_tree
from eaimath.model import load_model
from eaimath.week5_container import read_container


def train(name,device='cuda:0',until_step=None):
    spec=f.TRAJECTORIES[name]
    steps=f.training_steps(name);target=max(steps) if until_step is None else until_step
    if target not in steps:raise ValueError('Requested stop is not in the frozen export schedule')
    if all(f.build_receipt(f'{name}_s{s}') for s in steps if s<=target):
        if spec['method']=='pv' and target==max(steps):(f.ROOT/'learning'/name/'resume.pt').unlink(missing_ok=True)
        return
    torch.set_num_threads(8);torch.manual_seed(f.TRAIN_SEED)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    parent=f.package(spec['parent']);digest=f.sha(parent/'model.safetensors')
    bound=(dict(sha256=f.build_receipt(spec['parent'])['sha256']) if spec['parent'] in f.BUILDS
        else json.loads((f.DATA/'parents.json').read_text())[spec['parent']])
    if digest!=bound['sha256']:raise ValueError('Frozen parent changed')
    work=f.ROOT/'learning'/name;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=f.VERSION,recipe=spec,parent_sha=digest,data=f.sha(f.DATA/'manifest.json'),
        steps=steps,accum=f.ACCUM,seed=f.TRAIN_SEED,head_chunk=128,
        objective='sequence-mean full-vocabulary CE on real completion labels; prompt masked; sparse control64positions')
    if spec.get('parent_kl',0):
        contract['objective']+='; plus parent-to-student full-vocabulary KL at uniform completion sites'
    cp=work/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=json.loads(json.dumps(contract)):raise ValueError('Training contract changed')
    f.atomic_json(cp,contract)
    state_path=work/'resume.pt'
    cached=f.ROOT/'restores'/('parent_'+digest[:12])
    restore_name=cached.name if cached.exists() else 'train_'+name
    model_path,_=f.restorer().ready(restore_name,parent)
    model=load_model(str(model_path),device='cpu',multimodal=True)
    model.model.language_model.to(device);model.lm_head.to(device);model.tie_weights()
    model.model.language_model.set_attn_implementation('sdpa');model.config.use_cache=False
    model.eval();initialization=None
    probe_ids=torch.tensor(f.read_rows(f.DATA/'validation.jsonl')[0]['ids'][:512],device=device,dtype=torch.long)
    before=initialization_probe(model.model.language_model,model.lm_head.weight,probe_ids) if not state_path.exists() else None
    payload,assets,_=read_container(parent,workers=4)
    pv=spec['method']=='pv'
    weight_audit={} if before is not None and spec['method']=='trellis' else None
    if pv:
        from eaimath.pv51 import install
        modules,optimizer=install(model,payload,spec['lr']);protected={}
    else:modules,protected=f.install(model,spec,payload,weight_audit=weight_audit)
    del payload,assets
    if weight_audit is not None:
        f.atomic_json(work/'initialization-weights.json',weight_audit)
    if before is not None:
        initialization=compare_initialization(before,initialization_probe(model.model.language_model,model.lm_head.weight,probe_ids),weight_audit)
        f.atomic_json(work/'initialization.json',initialization)
        print(f'[R51 {name}] native initial HF representation probe: '+str(initialization),flush=True)
    del before,probe_ids
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    initial={n:p.detach().bfloat16().cpu().clone() for n,p in parameters.items()}
    reference={}
    if spec.get('parent_kl',0):
        prefix='model.language_model.'
        if any(not n.startswith(prefix) for n in parameters):raise ValueError('Anchor expects only native text trainables')
        reference={n.removeprefix(prefix):p.detach().clone() for n,p in parameters.items()}
    protected_ids={id(p) for p in protected.values()}
    groups=[dict(params=[p for p in parameters.values() if id(p) not in protected_ids],base_lr=spec['lr'])]
    if protected:groups.append(dict(params=list(protected.values()),base_lr=spec['protected_lr']))
    if not pv:optimizer=torch.optim.AdamW(groups,lr=spec['lr'],weight_decay=0.,foreach=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    rows=f.read_rows(f.DATA/'train.jsonl')
    if len(rows)!=max(f.STEPS)*f.ACCUM:raise ValueError('Expected one complete1536-example epoch')
    start=0;history=[];validation_history=[];direct_labels=0;prefix_tokens=0;anchor_labels=0
    if state_path.exists():
        saved=torch.load(state_path,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:raise ValueError('Resume contract changed')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(saved['parameters'][n])
        optimizer.load_state_dict(saved['optimizer'])
        if pv:optimizer._update_dequantized_weights()
        start=saved['step'];history=saved['history']
        direct_labels=saved['direct_labels'];prefix_tokens=saved['prefix_tokens']
        anchor_labels=saved.get('anchor_labels',0);initialization=saved.get('initialization')
        validation_history=saved['validation_history']
        torch.set_rng_state(saved['rng'])
        if device.startswith('cuda'):torch.cuda.set_rng_state(saved['cuda_rng'],device)
        del saved
    def save(step):
        f.atomic_torch(state_path,dict(contract=contract,step=step,history=history,
            parameters={n:p.detach().cpu().clone() for n,p in parameters.items()},optimizer=cpu_tree(optimizer.state_dict()),
            direct_labels=direct_labels,prefix_tokens=prefix_tokens,rng=torch.get_rng_state(),
            validation_history=validation_history,anchor_labels=anchor_labels,initialization=initialization,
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
            prefix_tokens=prefix_tokens,parent_anchor_labels=anchor_labels,initialization=initialization,
            trainable_parameters=sum(p.numel() for p in parameters.values()),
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
    if start in steps:
        validate(start);save(start);export(start)
    began=time.monotonic();model.train()
    if start>target:raise ValueError('Cannot reconstruct a missed early export from a later training state')
    for step in range(start,target):
        optimizer.zero_grad(set_to_none=True)
        # Linear16-update warmup then cosine; both ablation sides identical.
        factor=min(1.,(step+1)/16)*(.1+.9*.5*(1+math.cos(math.pi*step/max(steps))))
        lr=spec['lr']*factor
        for group in optimizer.param_groups:group['lr']=group['base_lr']*factor
        losses=[];kls=[];labels=0;tokens=0;lengths=[];anchors=0
        for micro in range(f.ACCUM):
            row=rows[step*f.ACCUM+micro]
            ids,pos=f.training_view(row,spec,step)
            ids=torch.tensor(ids,device=device,dtype=torch.long);pos=pos.to(device)
            if reference:
                # Uniform coverage, not the ending-biased R50 sampling. This
                # regularizes this parent's policy on TRAIN prefixes only.
                ap=pos[torch.linspace(0,len(pos)-1,min(len(pos),spec['anchor_positions']),device=device).long()]
                ref=parent_hidden(model.model.language_model,reference,ids,ap)
            hidden=model.model.language_model(input_ids=ids[None],use_cache=False).last_hidden_state[0]
            ce=completion_loss(hidden,model.lm_head.weight,ids,pos,chunk=128)
            kl=parent_kl_loss(hidden,model.lm_head.weight,ref,ap) if reference else ce.new_zeros(())
            loss=ce+spec.get('parent_kl',0)*kl
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite CE; no skipped updates')
            (loss/f.ACCUM).backward()
            losses.append(float(ce.detach()));kls.append(float(kl.detach()));labels+=len(pos);tokens+=len(ids);lengths.append(len(ids))
            if reference:anchors+=len(ap);del ref,ap
            del hidden,loss,ce,kl,ids,pos
        norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
        optimizer.step();direct_labels+=labels;prefix_tokens+=tokens;anchor_labels+=anchors
        history.append(dict(step=step+1,ce=sum(losses)/len(losses),lr=lr,grad_norm=float(norm),
            parent_kl=sum(kls)/len(kls),anchor_labels=anchors,
            direct_labels=labels,prefix_tokens=tokens,max_context=max(lengths),group_lrs=[g['lr'] for g in optimizer.param_groups]))
        if pv:history[-1]['changed_codes']=sum(q.changed_codes for q in modules.values())
        if (step+1)%16==0 or step==start:
            save(step+1)
            elapsed=time.monotonic()-began
            print(f'[R51 {name}] {step+1}/{max(steps)} updates; CE{history[-1]["ce"]:.4f}; KL{history[-1]["parent_kl"]:.4f}; '
                f'labels{direct_labels:,}; prefix{max(lengths)}; {elapsed/3600:.2f}h; '
                f'ETA~{elapsed/(step+1-start)*(target-step-1)/3600:.2f}h to this stage (curriculum may slow)',flush=True)
        if step+1 in steps:
            validate(step+1);save(step+1);export(step+1)
    f.atomic_json(f.EVIDENCE/('train_'+name+'.json'),dict(status='TRAINED' if target==max(steps) else 'STAGED',contract=contract,
        direct_labels=direct_labels,prefix_tokens=prefix_tokens,parent_anchor_labels=anchor_labels,
        history=history,validation_history=validation_history,initialization=initialization))
    if pv and all(f.build_receipt(f'{name}_s{s}') for s in steps):
        # Completed trajectory needs no ~50GB optimizer state. All scheduled
        # model snapshots and the full learning history remain. Interrupted
        # trajectories keep their exact state; no blanket cleanup of old runs.
        state_path.unlink(missing_ok=True)
        print('[R51 PV] completed optimizer cache removed; scheduled compressed snapshots retained',flush=True)
    # Remove only this worker's own reproducible BF16 copy, never shared parents.
    model=modules=protected=parameters=optimizer=reference=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    if restore_name=='train_'+name and target==max(steps):
        import shutil
        if model_path.is_dir() and not model_path.is_symlink() and (model_path/'r48-restore.json').exists():shutil.rmtree(model_path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=f.TRAJECTORIES);p.add_argument('--device',default='cuda:0')
    p.add_argument('--until-step',type=int)
    a=p.parse_args();train(a.name,a.device,a.until_step)
