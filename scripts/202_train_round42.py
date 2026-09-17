#!/usr/bin/env python3
"""Two-wave A causal matrix. Persistent latent/moment state, physical mid/final exports."""
import argparse
import json
import time
import torch
import torch.nn.functional as F
from eaimath.frontier42 import *
from eaimath.frontier38 import language,set_module,make_centroid_linear,cpu_tree
from eaimath.frontier39 import install_payload
from eaimath.model import load_model,load_tokenizer


def sequence_score(model,ids,prompt_length,device):
    ids=torch.tensor(ids,device=device);pos=torch.arange(prompt_length-1,len(ids)-1,device=device)
    if not len(pos):raise ValueError('Empty contrast continuation')
    logits=model(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float()
    return -F.cross_entropy(logits,ids[pos+1])


def loss_for(student,teacher,row,device,contrast=False):
    ids=torch.tensor(row['ids'][:16384],device=device)
    pos=selected_positions(len(ids),row['prompt_length'],128).to(device)
    if not len(pos):raise ValueError('Empty completion')
    with torch.no_grad():target=teacher(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float().softmax(-1)
    logits=student(input_ids=ids[None],use_cache=False,logits_to_keep=pos).logits[0].float()
    kl=F.kl_div(logits.log_softmax(-1),target,reduction='batchmean')
    complete=len(row['ids'])<=16384
    ce=F.cross_entropy(logits,ids[pos+1]) if complete and row.get('ce_ok',True) else logits.sum()*0
    loss=kl+.5*ce;margin=logits.sum()*0;gap=logits.sum()*0
    if 'good_ids' in row:
        # All arms have identical positive examples. Only the contrast arms get
        # gradients from negative alternatives; controls still measure their gap.
        with torch.set_grad_enabled(contrast and torch.is_grad_enabled()):
            good=sequence_score(student,row['good_ids'],row['prompt_length'],device)
            bad=sequence_score(student,row['bad_ids'],row['prompt_length'],device)
            gap=good-bad;margin=F.softplus(.2-gap)
        if contrast:loss=loss+.25*margin
    return loss,dict(kl=float(kl.detach()),ce=float(ce.detach()),contrast=float(margin.detach()),
        valid_minus_invalid=float(gap.detach()),complete=complete,ce_enabled=complete and row.get('ce_ok',True),
        context_tokens=len(ids),positions=len(pos))


def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=A_ARMS);p.add_argument('--until',type=int,choices=SNAPSHOTS,required=True)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    arm=args.arm;move=arm.startswith('a_move');contrast=arm.endswith('_constraint')
    torch.set_num_threads(8);torch.manual_seed(4207)
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    work=ROOT/'learning'/arm;work.mkdir(parents=True,exist_ok=True)
    contract=dict(version=1,arm=arm,parent=sha(A_PARENT),data=sha(DATA/'manifest.json'),steps=STEPS,
        block=BLOCK,context=16384,positions=128,centroid_lr=1e-5,master_lr=3e-4,
        margin=.2,contrast_weight=.25,seed=4207,move=move,contrast=contrast)
    saved=torch.load(work/'resume.pt',map_location='cpu',weights_only=False) if (work/'resume.pt').exists() else None
    if saved and saved['contract']!=contract:raise RuntimeError('R42 immutable training contract changed')
    start=saved['step'] if saved else 0
    artifact=ROOT/'artifacts'/f'{arm}_s{args.until}.pt'
    if start>=args.until:
        if not artifact.exists():raise RuntimeError('Committed stage lacks its exported artifact')
        rp=EVIDENCE/f'train_{arm}_s{args.until}.json'
        if not rp.exists():
            atomic_json(rp,training_report(saved,artifact,args.until,0.))
        print('Completed training stage retained');return
    payload=torch.load(A_PARENT,map_location='cpu',weights_only=False)
    student=load_model(str(SOURCE),device=args.device,multimodal=True)
    install_payload(student,payload,load_tokenizer(str(SOURCE)));student.requires_grad_(False)
    names=[]
    for key,entry in payload['entries'].items():
        if entry['kind']=='learned_centroids':
            name=key.removesuffix('.weight');e={**entry}
            if saved and name in saved['codes']:e['codes']=saved['codes'][name]
            set_module(student,name,make_centroid_linear(student.get_submodule(name),e));names.append(name)
    names.sort();originals={n:student.get_submodule(n) for n in names}
    params={n:m.centers for n,m in originals.items()}
    opt=torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=0.,foreach=False)
    history=saved['history'] if saved else [];state_files=saved['state_files'] if saved else {}
    exposures=saved['exposures'] if saved else {'natural':[],'student':[],'constraint':[]}
    total_changes=saved['total_changes'] if saved else dict(changed=0,count=0,decoded_changed=0,absolute_change=0.)
    rollout_hashes=saved['rollout_hashes'] if saved else {}
    recent=saved.get('recent',[]) if saved else []
    if saved:
        with torch.no_grad():
            for n,v in params.items():v.copy_(saved['centers'][n])
        opt.load_state_dict(saved['optimizer'])
    del saved
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});student.train()
    teacher=load_model(str(SOURCE),device=args.device,multimodal=True);teacher.requires_grad_(False);teacher.eval()
    for model in (student,teacher):
        for n,m in model.named_modules():
            if n.split('.')[-1] in ('visual','vision_tower'):m.to('cpu');break
    if str(args.device).startswith('cuda'):torch.cuda.empty_cache()
    natural=read_rows(DATA/'natural_train.jsonl');formal=read_rows(DATA/'constraints.jsonl')
    val=read_rows(DATA/'natural_val.jsonl')
    layers=sorted({int(n.split('.layers.')[1].split('.')[0]) for n in names})
    began=time.time();phase=-1
    for begin in range(start,args.until,BLOCK):
        current_phase=begin//SNAPSHOTS[0]
        if current_phase!=phase:
            phase=current_phase;rp=DATA/f'onpolicy_{arm if phase else "initial"}.jsonl';digest=sha(rp)
            if str(rp) in rollout_hashes and rollout_hashes[str(rp)]!=digest:raise RuntimeError('Training rollout changed')
            rollout_hashes[str(rp)]=digest
            onpolicy=read_rows(rp);pool=[{**r,'exposure':'natural'} for r in natural]+[{**r,'exposure':'student'} for r in onpolicy]
            order=list(range(len(pool)));random.Random(4207+phase).shuffle(order)
            formal_order=list(range(len(formal)));random.Random(4217+phase).shuffle(formal_order)
        layer=layers[(begin//BLOCK)%len(layers)];active={};master_opt=None;prior_file=state_files.get(str(layer))
        if move:
            state=torch.load(prior_file,map_location='cpu',weights_only=False) if prior_file else None
            for n,m in originals.items():
                if int(n.split('.layers.')[1].split('.')[0])==layer:
                    active[n]=make_persistent_linear(m,None if state is None else state['offsets'][n]);set_module(student,n,active[n])
            master_opt=torch.optim.AdamW([m.master for m in active.values()],lr=3e-4,weight_decay=0.,foreach=False)
            if state:master_opt.load_state_dict(state['optimizer'])
            del state
        for step in range(begin,begin+BLOCK):
            j=(step-phase*SNAPSHOTS[0])//2
            row=pool[order[j%len(order)]] if step%2==0 else formal[formal_order[j%len(formal_order)]]
            opt.zero_grad(set_to_none=True)
            if master_opt:master_opt.zero_grad(set_to_none=True)
            with torch.autograd.graph.save_on_cpu(pin_memory=str(args.device).startswith('cuda')):
                loss,stats=loss_for(student,teacher,row,args.device,contrast)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite R42 loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),1.)
            if master_opt:torch.nn.utils.clip_grad_norm_([m.master for m in active.values()],1.)
            opt.step()
            if master_opt:master_opt.step()
            recent.append(stats);exposures[row.get('exposure','constraint')].append(row['example_id'])
        block_changes={'changed':0,'count':0,'decoded_changed':0,'absolute_change':0.};new_file=None
        if move:
            offsets={}
            for n,m in active.items():
                offsets[n],changes=m.commit()
                for k in block_changes:block_changes[k]+=changes[k]
                set_module(student,n,originals[n])
            new_file=work/f'layer_{layer:02d}_step_{begin+BLOCK:05d}.pt'
            atomic_torch(new_file,dict(offsets=offsets,optimizer=cpu_tree(master_opt.state_dict())))
            state_files[str(layer)]=str(new_file)
            for k in total_changes:total_changes[k]+=block_changes[k]
            del offsets,master_opt,active
        if (begin+BLOCK)%256==0:
            student.eval();validation=[]
            with torch.no_grad():
                for r in val[:16]:
                    loss,stats=loss_for(student,teacher,r,args.device);validation.append(float(loss))
            student.train()
            row=dict(step=begin+BLOCK,train={k:sum(r[k] for r in recent)/len(recent) for k in recent[0]},
                teacher_forced_validation=sum(validation)/len(validation),cumulative_code_changes=total_changes.copy())
            history.append(row);recent=[];print(f'[R42 {arm}] '+json.dumps(row),flush=True)
        end=begin+BLOCK
        if end in SNAPSHOTS:
            exported={**payload,'entries':{**payload['entries'],**{n+'.weight':m.entry() for n,m in originals.items()}}}
            atomic_torch(ROOT/'artifacts'/f'{arm}_s{end}.pt',exported);del exported
        # Publish layer state first and reference it only after the global atomic
        # resume is durable. Old state removed only after that commit succeeds.
        resume=dict(contract=contract,step=end,
            centers={n:v.detach().cpu().clone() for n,v in params.items()},
            codes={n:m.entry_template['codes'] for n,m in originals.items()} if move else {},
            optimizer=cpu_tree(opt.state_dict()),history=history,state_files=state_files,
            exposures=exposures,total_changes=total_changes,rollout_hashes=rollout_hashes,recent=recent)
        atomic_torch(work/'resume.pt',resume)
        del resume
        if prior_file and new_file and Path(prior_file)!=new_file:
            old=Path(prior_file)
            if old.parent!=work or old.is_symlink():raise RuntimeError('Unsafe obsolete optimizer path')
            old.unlink(missing_ok=True)
    report=training_report(dict(contract=contract,history=history,exposures=exposures,total_changes=total_changes),artifact,args.until,(time.time()-began)/3600)
    atomic_json(EVIDENCE/f'train_{arm}_s{args.until}.json',report);print(json.dumps(report,indent=2))


def training_report(state,artifact,until,hours):
    changes=state['total_changes']
    return dict(status='complete',arm=state['contract']['arm'],until=until,contract=state['contract'],history=state['history'],
        exposures={k:dict(updates=len(v),unique=len(set(v))) for k,v in state['exposures'].items()},
        code_changes=changes,parameter_weighted_change=changes['changed']/max(1,changes['count']),
        raw_bytes=artifact.stat().st_size,sha256=sha(artifact),elapsed_invocation_hours=hours,
        selection='Physical midpoint and final exported. Generation selects; no teacher-loss best-step selection.',
        memory='One active native layer of FP32 masters/moments on GPU; per-layer state persists on CPU/disk. Centroids globally updated.')


if __name__=='__main__':main()
