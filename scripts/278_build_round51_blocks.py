#!/usr/bin/env python3
"""Full coverage native Block-AP, one/four layers; per-window restart state."""
import argparse
import gc
import json
import random
import time
import torch
from eaimath import frontier51 as f
from eaimath import block51 as b
from eaimath.frontier38 import capture_group,group_loss,cpu_tree,set_module
from eaimath.model import load_model
from eaimath.week5_container import read_container


def apply_entries(model,entries):
    """Copy learned tensors into the unwrapped native model without recoding."""
    with torch.no_grad():
        for name,e in entries.items():
            p=model.get_parameter(name);p.copy_(f.decode_entry(e).to(p.device))


def fit_window(student,teacher,entries,rows,validation,start,stop,spec,work,device):
    from torch.nn.utils import parametrize
    from eaimath.pack import pack_tensor
    layers=student.model.language_model.layers
    part=work/f'window_{start:02d}.pt'
    if part.exists():
        saved=torch.load(part,map_location='cpu',weights_only=False)
        apply_entries(student,saved['entries']);return saved
    torch.manual_seed(f.TRAIN_SEED+start)
    records=[];vrecords=[]
    for dest,collection in ((records,rows),(vrecords,validation)):
        for row in collection:
            ids=torch.tensor(row['ids'][:spec['context']],device=device)
            record=capture_group(teacher,ids,start,stop)
            record['student_input']=capture_group(student,ids,start,stop,targets=False)['input']
            dest.append(record)
    modules={};protected={};initial_entries={}
    for i in range(start,stop):
        prefix=f'model.language_model.layers.{i}.'
        protected.update(b.protect(layers[i],entries,prefix))
        for local,linear in list(layers[i].named_modules()):
            name=prefix+local;role=f.old.old.old.tensor_role(name+'.weight')
            if not isinstance(linear,torch.nn.Linear) or role not in ('mlp','gdn','attention'):continue
            if spec['numerical_core']=='native_centroid_tree':wrapped=b.centroid_tree(linear,entries[name+'.weight'])
            else:
                # Standard block-QAT starts from source full-precision weights,
                # not from an already lossy QTIP decode. Prior windows use the
                # trained quantized prefix when collecting student inputs.
                with torch.no_grad():linear.weight.copy_(teacher.get_parameter(name+'.weight'))
                wrapped=b.affine_linear(linear,bits=4 if role=='attention' else 3,group=spec['group'])
            set_module(student,name,wrapped);modules[name]=wrapped
            initial_entries[name]=wrapped.entry()
    active=[p for layer in layers[start:stop] for p in layer.parameters() if p.requires_grad]
    masters=[p for n,m in modules.items() for key,p in m.named_parameters() if key.endswith('master')]
    master_ids={id(p) for p in masters}
    opt=torch.optim.AdamW([dict(params=masters,lr=spec['weight_lr']),
        dict(params=[p for p in active if id(p) not in master_ids],lr=spec['quantizer_lr'])],weight_decay=0.,foreach=False)
    state=work/'active.pt';step=0;history=[]
    named={f'{i}.{n}':p for i in range(start,stop) for n,p in layers[i].named_parameters() if p.requires_grad}
    if state.exists():
        saved=torch.load(state,map_location='cpu',weights_only=False)
        if saved['start']<start and (work/f"window_{saved['start']:02d}.pt").exists():
            # Interrupted after committing a completed window but before
            # removing its optimizer. Its learned payload has been replayed.
            state.unlink()
        else:
            if saved['start']!=start:raise ValueError('Block resume window differs')
            with torch.no_grad():
                for n,p in named.items():p.copy_(saved['parameters'][n])
            opt.load_state_dict(saved['optimizer']);step=saved['step'];history=saved['history']
        del saved
    def save(step):
        f.atomic_torch(state,dict(start=start,step=step,history=history,
            parameters={n:p.detach().cpu().clone() for n,p in named.items()},optimizer=cpu_tree(opt.state_dict())))
    def score():
        with torch.no_grad():return sum(float(group_loss(layers[start:stop],r,device)) for r in vrecords)/len(vrecords)
    initial=score();order=[]
    for epoch in range(spec['epochs']):
        indices=list(range(len(records)));random.Random(f.TRAIN_SEED+start+epoch).shuffle(indices);order+=indices
    began=time.monotonic()
    for update in range(step,len(order)):
        opt.zero_grad(set_to_none=True)
        loss=group_loss(layers[start:stop],records[order[update]],device)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite block reconstruction; no skipped updates')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True);opt.step()
        history.append(dict(step=update+1,nmse=float(loss.detach()),grad_norm=float(norm)))
        if (update+1)%16==0 or update==step:
            save(update+1)
            print(f'[R51 block] layers{start}:{stop} {update+1}/{len(order)} updates; NMSE{float(loss.detach()):.5g}; '
                f'{(time.monotonic()-began)/60:.1f}min',flush=True)
    final=score();learned={name+'.weight':m.entry() for name,m in modules.items()}
    def changed_codes(a,c):
        if a['kind']=='centroid_residual':return changed_codes(a['base'],c['base'])
        # Count packed byte changes explicitly, not pretend they are individual
        # assignment counts (a byte may hold several ternary/integer codes).
        return int((a['codes']!=c['codes']).sum())
    code_changes={name:changed_codes(initial_entries[name],learned[name+'.weight']) for name in modules}
    for key,(owner,field,master) in protected.items():
        learned[key]=pack_tensor(master.detach().bfloat16().cpu(),bits=16)
        parametrize.remove_parametrizations(owner,field,leave_parametrized=False)
        getattr(owner,field).data=getattr(owner,field).data.bfloat16()
    # Return to dense frozen native modules: downstream input capture must see
    # exactly the exported BF16 model, not retained FP32 latent masters.
    for name,module in modules.items():
        weight=f.decode_entry(learned[name+'.weight']).to(device)
        layer=torch.nn.Linear(weight.shape[1],weight.shape[0],bias=False,device=device,dtype=torch.bfloat16)
        with torch.no_grad():layer.weight.copy_(weight)
        # Qwen3.5's 200 compressed projections have no biases. Never silently
        # drop a future architecture's bias.
        original_bias=teacher.get_submodule(name).bias
        if original_bias is not None:raise ValueError('Unexpected compressed projection bias: '+name)
        layer.requires_grad_(False);set_module(student,name,layer)
    student.requires_grad_(False)
    saved=dict(entries=learned,report=dict(start=start,stop=stop,updates=len(order),history=history,
        validation_nmse_before_or_resume=initial,validation_nmse_after=final,validation_selects_nothing=True,
        train_examples=len(records),validation_examples=len(vrecords),compressed_projections=len(modules),
        trained_full_weight_parameters=sum(p.numel() for p in masters),protected_tensors=len(protected)))
    saved['report']['changed_packed_code_bytes']=code_changes
    f.atomic_torch(part,saved);state.unlink(missing_ok=True)
    return saved


def build(name,device='cuda:0'):
    if f.build_receipt(name):return
    spec=f.BUILDS[name];parent=f.package(spec['parent'])
    bound=json.loads((f.DATA/'parents.json').read_text())[spec['parent']]
    if f.sha(parent/'model.safetensors')!=bound['sha256']:raise ValueError('Frozen parent changed')
    work=f.ROOT/'blocks'/name;work.mkdir(parents=True,exist_ok=True)
    contract=dict(recipe=spec,parent_sha=bound['sha256'],train_sha=f.sha(f.DATA/'train.jsonl'),
        validation_sha=f.sha(f.DATA/'validation.jsonl'),source={str(p):f.sha(p) for p in f.old.old.old.resolve_safetensor_files(f.SOURCE)},
        efficientqat_revision=b.REVISION,seed=f.TRAIN_SEED)
    cp=work/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Block-QAT contract changed')
    f.atomic_json(cp,contract);torch.set_num_threads(8)
    if device.startswith('cuda'):torch.backends.cuda.matmul.allow_tf32=False
    model_path,_=f.restorer().ready('build_'+name,parent)
    student=load_model(str(model_path),device='cpu',multimodal=True).eval().requires_grad_(False)
    teacher=load_model(str(f.SOURCE),device='cpu',multimodal=True).eval().requires_grad_(False)
    for model in (student,teacher):
        model.model.language_model.to(device);model.model.language_model.set_attn_implementation('sdpa')
        model.config.use_cache=False
    payload,assets,_=read_container(parent,workers=4);entries=payload.get('entries',payload.get('state_dict'))
    rows=f.read_rows(f.DATA/'train.jsonl')[:spec['train_examples']]
    validation=f.read_rows(f.DATA/'validation.jsonl')[:spec['validation_examples']]
    reports=[]
    for start in range(0,32,spec['window']):
        result=fit_window(student,teacher,entries,rows,validation,start,min(start+spec['window'],32),spec,work,device)
        entries.update(result['entries']);reports.append(result['report']);gc.collect()
    if sum(r['compressed_projections'] for r in reports)!=200:raise ValueError('Incomplete block coverage')
    f.publish(name,payload,assets,dict(contract=contract,windows=reports,direct_supervised_labels=0,
        prefix_tokens=sum(len(r['ids'][:spec['context']]) for r in rows)*32*spec['epochs'],
        trainable_parameters=sum(r['trained_full_weight_parameters'] for r in reports),
        note='Every32 decoder layers/all200 projections trained; native block-output NMSE then separate dense E2E-QP'))
    student=teacher=None;gc.collect()
    if device.startswith('cuda'):torch.cuda.empty_cache()
    import shutil
    if model_path.is_dir() and not model_path.is_symlink() and (model_path/'r48-restore.json').exists():shutil.rmtree(model_path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name',choices=[n for n,s in f.BUILDS.items() if s['method']=='block_qat'])
    p.add_argument('--device',default='cuda:0');a=p.parse_args();build(a.name,a.device)
